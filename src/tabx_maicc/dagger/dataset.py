"""Atomic raw/labelled episodes, separate from the immutable offline Records."""

import json
from collections import defaultdict
from functools import lru_cache

import h5py
import numpy as np

from .context import restore, trajectory

SCHEMA = "tabx-dagger-v1"


def episode_path(root, r, task, number):
    return root / "rounds" / f"round-{r:03d}" / "collection" / f"task-{task}" / f"ep-{number:03d}.h5"


def validate(data):
    meta = data["meta"]
    ep = trajectory(data)
    n = meta["episode_length"]
    done = data["transitions/done"]
    timeout = data["transitions/timeout"]
    if (
        n <= 0
        or not np.array_equal(done, np.arange(n) == n - 1)
        or (timeout & ~done).any()
        or not np.array_equal(ep.terminated, done & ~timeout)
    ):
        raise ValueError("Invalid episode termination")
    total = float(ep.rewards.sum(dtype=np.float64))
    if not ((ep.rewards >= 0).all() and (total == 2 if meta["is_win"] else total <= 1)):
        raise ValueError("Invalid positive_alive_v1 return")
    valid = data["teacher/valid"]
    legal = data["frames/avail_actions"]
    if (
        not np.array_equal(valid, ep.alive & data["frames/present"])
        or not np.array_equal(valid, ep.alive)
        or not np.isfinite(data["student/logits"]).all()
        or not np.isfinite(ep.obs).all()
        or not np.isfinite(data["frames/obs_raw"]).all()
    ):
        raise ValueError("Invalid valid mask or observation")
    prior = np.r_[np.float32(0), ep.rewards[:-1].cumsum(dtype=np.float32)]
    if not np.allclose(
        data["student/rtg"][valid], np.broadcast_to((2 - prior)[:, None], valid.shape)[valid], rtol=0, atol=1e-6
    ):
        raise ValueError("Invalid rollout RTG")
    for key, actions in (("teacher", ep.labels), ("student", ep.actions)):
        probs = data[key + "/probabilities"]
        if (
            actions.shape != (n, 10)
            or not ((actions >= 0) & (actions < 8)).all()
            or (actions[~valid] != 7).any()
            or not np.take_along_axis(legal, actions[..., None], axis=-1).all()
            or not np.isfinite(probs).all()
            or not np.allclose(probs.sum(-1), 1)
            or (probs[~legal] != 0).any()
            or (probs < 0).any()
            or (key == "teacher" and not np.array_equal(probs.argmax(-1), actions))
            or (
                key == "student"
                and not np.array_equal(np.where(legal, data["student/logits"], -np.inf).argmax(-1), actions)
            )
        ):
            raise ValueError(f"Invalid {key} labels/probabilities")
    hit = data["retrieval/valid"]
    online = data["retrieval/online"]
    src = data["retrieval/source"]
    if (
        (hit & ~valid[..., None]).any()
        or not np.array_equal(src >= 0, hit)
        or (online & (src >= meta["episode_id"] - 1)).any()
    ):
        raise ValueError("Invalid retrieval source")


def write_episode(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with h5py.File(tmp, "w") as h:
        h.attrs["schema"] = SCHEMA
        for name, value in data["meta"].items():
            h["meta/" + name] = value
        h["retrieval/episode_keys"] = json.dumps(data["keys"])
        for name, x in data.items():
            if "/" in name:
                h.create_dataset(name, data=x, compression="lzf", shuffle=True)
    tmp.replace(path)


def read_episode(path, expected=None, training=False):
    with h5py.File(path) as h:
        if h.attrs["schema"] != SCHEMA:
            raise ValueError(f"Wrong schema: {path}")
        meta = {}
        for k, v in h["meta"].items():
            x = v[()]
            meta[k] = x.decode() if isinstance(x, bytes) else x.item()
        for k, v in (expected or {}).items():
            if meta[k] != v:
                raise ValueError(f"{path}: inconsistent {k}")
        data = {"meta": meta, "keys": json.loads(h["retrieval/episode_keys"][()])}
        for group in ("frames", "transitions", "retrieval", "student", "teacher"):
            for k, v in h.get(group, {}).items():
                if k == "episode_keys" or (
                    training
                    and (
                        k in ("probabilities", "logits")
                        or (group == "frames" and k not in ("alive", "obs_model"))
                    )
                ):
                    continue
                data[group + "/" + k] = v[:]
    return data


class DAggerDataset:
    def __init__(self, root, memory):
        self.root = root
        self.memory = memory
        self.by_task = defaultdict(list)
        self.paths = {}
        self.load = lru_cache(maxsize=48)(self._load)

    def add_round(self, r, entries):
        for entry in entries:
            task, num = entry["task_id"], entry["episode_id"]
            key = r, task, num
            if key in self.paths:
                raise ValueError(f"Duplicate episode {key}")
            path = episode_path(self.root, *key)
            data = read_episode(path, entry)
            validate(data)
            if data["teacher/valid"].any():
                self.by_task[task].append(key)
            self.paths[key] = (path, entry)
        if any(not self.by_task[e["task_id"]] for e in entries):
            raise ValueError("A task has no valid supervision")

    def _load(self, key):
        path, entry = self.paths[key]
        return read_episode(path, entry, training=True)

    def item(self, key, t, a):
        r, task, num = key

        def online(src):
            if not 0 <= src < num - 1:
                raise ValueError("Future online context")
            return trajectory(self.load((r, task, src + 1)))

        return restore(self.load(key), t, a, self.memory, online)

    def sample(self, rng):
        pool = self.by_task[str(rng.choice(sorted(self.by_task)))]
        key = pool[int(rng.integers(len(pool)))]
        indices = np.argwhere(self.load(key)["teacher/valid"])
        t, a = map(int, indices[rng.integers(len(indices))])
        return self.item(key, t, a)
