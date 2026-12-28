"""Replay expert data and annotate complete student episodes."""

import h5py
import numpy as np

from ..h5_records import verify_h5_shard


def verify_coach(registry, task, device, count, env=None):
    actor = registry.load(task, device)
    checked = 0
    for shard in registry.high[task]:
        verify_h5_shard(shard)
        with h5py.File(shard.path) as h:
            for i, length in enumerate(h["episodes/length"][:]):
                f, s = int(h["episodes/frame_offsets"][i]), int(h["episodes/step_offsets"][i])
                frames = slice(f, f + int(length))
                obs = h["frames/obs"][frames]
                legal = h["frames/avail_actions"][frames].astype(bool)
                valid = h["frames/alive"][frames].astype(bool) & h["frames/present"][frames].astype(bool)
                behavior = h["transitions/actions"][s : s + int(length), :, 0]
                seed = int(h["episodes/seed"][i])
                if env is not None and not checked:
                    from .rollout import raw_observation

                    env.reset(task, seed)
                    _, available, active = env.observe()
                    if not (
                        np.array_equal(active, valid[0])
                        and np.array_equal(legal[0, active], available[active])
                        and np.allclose(raw_observation(env)[active], obs[0, active], atol=1e-5)
                    ):
                        raise ValueError(f"Task {task} seed={seed} High/TABX initial layout differs")
                labels, p = actor.label_episode(obs, legal, valid, behavior)
                mismatch = valid & (behavior != labels)
                if mismatch.any():
                    t, a = np.argwhere(mismatch)[0]
                    top = np.sort(p[t, a])[-2:]
                    raise ValueError(
                        f"High replay task={task} seed={seed} t={t} agent={a} "
                        f"expected={behavior[t, a]} actual={labels[t, a]} legal={legal[t, a]} margin={top[1] - top[0]}"
                    )
                checked += 1
                if checked == count:
                    print(f"[OK] High Coach task={task} replayed={count}", flush=True)
                    return actor
    raise ValueError(f"Task {task} expected {count} High episodes, found {checked}")


def relabel(actor, data):
    valid = data["frames/alive"] & data["frames/present"]
    legal = data["frames/avail_actions"]
    labels, probs = actor.label_episode(
        data["frames/obs_raw"], legal, valid, data["transitions/actions_behavior"]
    )
    if not np.take_along_axis(legal, labels[..., None], axis=-1).all() or (labels[~valid] != 7).any():
        raise ValueError("Invalid expert action")
    data.update({"teacher/actions_reference": labels, "teacher/probabilities": probs, "teacher/valid": valid})
