"""One bounded CPU writer. A task marker is published only after its last write."""

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from uuid import uuid4

import numpy as np

from ..metrics import Metrics, append_json
from .fields import fill_value
from .options import selected
from .replay import verify
from .trace import SCHEMA, metadata
from .trace_checks import PRNGCompatibilityError, expected_keys


def publish(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(data)
    tmp.replace(path)


def save(path, obj):
    publish(path, json.dumps(obj, allow_nan=False, indent=2))


def columns(group, rows):
    templates = {k: v for row in rows for k, v in row.items()}
    for key, sample in templates.items():
        sample = np.asarray(sample)
        default = np.full_like(sample, fill_value(sample.dtype))
        data = np.stack([r.get(key, default) for r in rows])
        group.create_dataset(
            key, data=data, chunks=(min(32, len(rows)), *data.shape[1:]), compression="lzf", shuffle=True
        )


def write_episode(path, meta, frames, steps, events, contexts, shard, inputs=None, keys=None):
    import h5py

    start = perf_counter()
    required = {
        "rng/step_key",
        "rng/enemy_keys",
        "decisions/actions",
        "decisions/active",
        "retrieval/query/valid",
        "transitions/reward",
    }
    for t, row in enumerate(steps):
        if missing := required - row.keys():
            raise ValueError(f"t={t} missing {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    shard.parent.mkdir(parents=True, exist_ok=True)
    previous = shard.stat().st_size if shard.exists() else 0
    with h5py.File(shard, "a") as db:
        for key, values in contexts.items():
            g = db.create_group(key)
            for name, value in values.items():
                g.create_dataset(name, data=value, compression="lzf", shuffle=True)
    tmp = path.with_suffix(".h5.partial")
    with h5py.File(tmp, "w") as h:
        h.attrs["schema"] = SCHEMA
        h.create_dataset("meta/json", data=json.dumps(meta, allow_nan=False))
        h["rng/reset_key"] = np.array(meta["reset_key"], np.uint32)
        for key in ("task", "task_episode", "seed", "episode_length", "optimizer_step"):
            h["meta/" + key] = meta["row"][key]
        columns(h.create_group("frames"), frames)
        columns(h, steps)
        h["events"] = np.array(
            events, dtype=[("t", "i4"), ("kind", "S24"), ("unit", "i4"), ("target", "i4"), ("value", "f8")]
        )
        h["events"].attrs["evidence"] = json.dumps(
            {
                "contact": "frames/visible",
                "attackable": "frames/attackable",
                "attack": "decisions/actions",
                "death": "units/status/is_alive",
                "hit": "is_attacking & pre.attackable[target]",
                "heal": "hit & attack_type=1",
                "zone_enter": "derived in_zone",
                "timeout": "info/truncation",
                "done": "dones",
            }
        )
        h["frames/native_state"].attrs["packed"] = json.dumps(
            {"state/unit_*": "frames/units", "state/zone_*": "frames/zones"}
        )
        parts = h.create_group("transitions/reward_parts")
        for k, v in h["transitions/info"].items():
            if k.endswith("reward") or k in ("alive_fraction", "hp_fraction", "deaths"):
                parts[k] = v
    read_start = perf_counter()
    with h5py.File(tmp) as h, h5py.File(shard) as db:
        verify(h, meta["row"], db, inputs=inputs, keys=keys, check_keys="required")
    read_seconds = perf_counter() - read_start
    tmp.replace(path)
    return (
        perf_counter() - start,
        path.stat().st_size,
        shard.stat().st_size - previous,
        len(contexts),
        read_seconds,
    )


class Writer:
    def __init__(self, directory, protocol, opts, root=None, resume=False):
        self.dir = directory
        self.root = root or directory
        self.opts = opts
        self.key_seconds = self.read_seconds = 0.0
        source = self.root / "eval_inputs.json"
        self.inputs = json.loads(source.read_text()) if source.is_file() else {"protocol": protocol}
        columns_path = self.root / "source_columns.json"
        if columns_path.exists():
            self.inputs["source_columns"] = json.loads(columns_path.read_text())
        self.protocol = protocol
        self.completed = {}
        self.pending = deque()
        self.wait = self.elapsed = self.size = self.context_bytes = self.unique = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.restarted = []
        for case in protocol["tasks"]:
            task = case["task"]
            if "/" in task or "\\" in task:
                raise ValueError("Unsafe task ID")
            folder = self.folder(task)
            if resume and (folder / "complete.json").exists():
                try:
                    self.completed[task] = self.restore(case)
                    continue
                except PRNGCompatibilityError:
                    raise
                except (ValueError, KeyError, OSError, IndexError, TypeError, RuntimeError) as exc:
                    print(f"Rebuilding task {task}: {exc}")
            if resume:
                self.restarted.append(task)
                quarantine = self.dir / "incomplete" / uuid4().hex
                for old in (folder, self.dir / "traces" / folder.name):
                    if old.exists():
                        quarantine.mkdir(parents=True, exist_ok=True)
                        old.rename(quarantine / old.parent.name)
            folder.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        self.progress([])
        return self

    def __exit__(self, kind, error, tb):
        self.pool.shutdown(wait=True)
        if error is not None:
            self.progress([], "failed")

    def folder(self, task):
        return self.dir / "tasks" / f"task-{task}"

    def progress(self, slots, status="running"):
        active = [(s.task, s.number) for s in slots]
        count = sum(len(c["rows"]) for c in self.completed.values()) + sum(len(s.rows) for s in slots)
        cases = self.protocol["tasks"]
        total = sum(len(c["seeds"]) for c in cases)
        print(
            f"{status} tasks {len(self.completed)}/{len(cases)} episodes {count}/{total} active {len(slots)} {active}",
            flush=True,
        )
        append_json(
            self.dir / "schedule.jsonl",
            {
                "status": status,
                "active": active,
                "episodes": count,
                "completed": list(self.completed),
                "restarted": self.restarted,
            },
        )
        save(
            self.root / "progress.json",
            {
                "directory": str(self.dir.relative_to(self.root)),
                "status": status,
                "completed": list(self.completed),
                "active": active,
                "episodes": count,
                "restarted": self.restarted,
            },
        )

    def check(self, drain=False):
        while self.pending and (drain or len(self.pending) >= 2 or self.pending[0].done()):
            start = perf_counter()
            elapsed, size, extra, n, read_seconds = self.pending.popleft().result()
            self.read_seconds += read_seconds
            self.wait += perf_counter() - start
            self.elapsed += elapsed
            self.size += size
            self.context_bytes += extra
            self.unique += n

    def performance(self):
        return {
            "writer_seconds": self.elapsed,
            "trace_verify_seconds": self.read_seconds,
            "key_reconstruction_seconds": self.key_seconds,
            "queue_wait_seconds": self.wait,
            "trace_bytes": self.size,
            "context_bytes": self.context_bytes,
            "unique_task_contexts": self.unique,
            "writer_bytes_per_second": (self.size + self.context_bytes) / self.elapsed
            if self.elapsed
            else None,
        }

    def episode(self, s, row):
        row["trace_path"] = None
        if not s.detail:
            return
        self.check()
        rel = f"traces/task-{s.task}/ep-{s.number:03d}-seed-{s.seed}.h5"
        row["trace_path"] = rel
        meta = dict(metadata(s), row=row, run_id=self.dir.name)
        start = perf_counter()
        keys = expected_keys(meta)
        self.key_seconds += perf_counter() - start
        self.pending.append(
            self.pool.submit(
                write_episode,
                self.dir / rel,
                meta,
                s.frames,
                s.steps,
                s.events,
                s.contexts,
                self.folder(s.task) / "contexts.h5",
                self.inputs,
                keys,
            )
        )

    def index(self, row):
        path = row["trace_path"]
        return {
            "task": row["task"],
            "task_episode": row["task_episode"],
            "seed": row["seed"],
            "selected": bool(path),
            "path": path,
            "bytes": (self.dir / path).stat().st_size if path else 0,
            "frames": row["episode_length"] + 1,
            "steps": row["episode_length"],
            "schema": SCHEMA if path else None,
            "complete": True,
        }

    def commit(self, s):
        self.check(True)
        if [r["seed"] for r in s.rows] != s.seeds:
            raise ValueError("Missing task episodes")
        self.validate_rows(s.rows)
        folder = self.folder(s.task)
        shard = folder / "contexts.h5"
        result = {
            "task": s.task,
            "seeds": s.seeds,
            "episodes": len(s.rows),
            "rows": s.rows,
            "metrics": dict(s.metrics.values),
            "traces": [self.index(r) for r in s.rows],
            "contexts": str(shard.relative_to(self.dir)) if shard.exists() else None,
        }
        result["frames"] = sum(entry["frames"] for entry in result["traces"])
        result["files"] = sum(entry["selected"] for entry in result["traces"])
        save(folder / "complete.json", result)
        self.completed[s.task] = result

    def validate_rows(self, rows):
        from .report import POSITIVE_ALIVE, attack_summary, check_combat

        attack_summary(rows)

        for row in rows:
            if row["action_mode"] != self.opts["action_mode"] or row["seed_mode"] != self.opts["seed_mode"]:
                raise ValueError("Inconsistent evaluation modes")
            if row["reward_mode"] == POSITIVE_ALIVE:
                check_combat([row])
            if (
                row["valid_hits"] != row["online_hits"] + row["offline_hits"]
                or row["requested_slots"] != row["valid_hits"] + row["padding"]
            ):
                raise ValueError("Invalid retrieval counts")

    def restore(self, case):
        task = case["task"]
        result = json.loads((self.folder(task) / "complete.json").read_text())
        rows = result["rows"]
        self.validate_rows(rows)
        if any(len(pair) != 2 or not np.isfinite(pair).all() for pair in result["metrics"].values()):
            raise ValueError("Invalid task metrics")
        if (
            result["task"] != task
            or result["seeds"] != case["seeds"]
            or result["episodes"] != len(rows)
            or len(rows) != len(case["seeds"])
            or len(result["traces"]) != len(rows)
        ):
            raise ValueError("Incomplete task or reordered seeds")
        for n, (r, seed, entry) in enumerate(zip(rows, case["seeds"], result["traces"]), 1):
            path = f"traces/task-{task}/ep-{n:03d}-seed-{seed}.h5" if selected(self.opts, task, n) else None
            if (
                (r["task"], r["task_episode"], r["seed"], r["trace_path"]) != (task, n, seed, path)
                or not 0 < r["episode_length"] <= 512
                or entry != self.index(r)
            ):
                raise ValueError(f"Invalid episode {n}")
            if path:
                import h5py

                shard = self.folder(task) / "contexts.h5"
                if result["contexts"] != str(shard.relative_to(self.dir)):
                    raise ValueError("Wrong context shard")
                with h5py.File(self.dir / path) as h, h5py.File(shard) as db:
                    start = perf_counter()
                    verify(h, r, db, inputs=self.inputs, check_keys="required")
                    self.read_seconds += perf_counter() - start
        frames = sum(entry["frames"] for entry in result["traces"])
        files = sum(entry["selected"] for entry in result["traces"])
        if result.get("frames", frames) != frames or result.get("files", files) != files:
            raise ValueError("Invalid task file counts")
        return result

    def merge(self):
        rows, entries = [], []
        metrics = Metrics()
        shards = []
        for c in self.protocol["tasks"]:
            result = self.completed[c["task"]]
            rows.extend(result["rows"])
            entries.extend(result["traces"])
            for k, v in result["metrics"].items():
                metrics.add(k, *v)
            if result["contexts"]:
                shards.append(self.dir / result["contexts"])
        if [(r["task"], r["task_episode"], r["seed"]) for r in rows] != [
            (c["task"], n, seed) for c in self.protocol["tasks"] for n, seed in enumerate(c["seeds"], 1)
        ]:
            raise ValueError("Incomplete evaluation")
        if shards:
            import h5py

            tmp = self.dir / "contexts.h5.partial"
            with h5py.File(tmp, "w") as db:
                for shard in shards:
                    with h5py.File(shard) as source:
                        for name in source:
                            if name not in db:
                                source.copy(name, db)
            tmp.replace(self.dir / "contexts.h5")
        for name, table in (("episodes", rows), ("trace_index", entries)):
            publish(self.dir / f"{name}.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in table))
        return rows, metrics
