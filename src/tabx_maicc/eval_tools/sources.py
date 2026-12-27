"""Resolve compact source IDs only against the owning evaluation run."""

import json
from pathlib import Path

from .fields import context_name


def task_seeds(inputs, task):
    for case in inputs.get("protocol", {}).get("tasks", []):
        if str(case["task"]) == str(task):
            return case["seeds"]
    return []


def read_run_inputs(file, m, root=None):
    file = Path(file).resolve()
    root = Path(root).resolve() if root is not None else None
    if root is not None and not file.is_relative_to(root):
        raise ValueError("Trace file is outside the selected run")
    parents = (root,) if root and (root / "eval_inputs.json").is_file() else file.parents
    row = m["row"]
    for parent in parents:
        path = parent / "eval_inputs.json"
        if not path.is_file():
            continue
        progress = parent / "progress.json"
        if progress.is_file():
            run = (parent / json.loads(progress.read_text())["directory"]).resolve()
            owned = run.is_relative_to(parent) and file.is_relative_to(run) and run.name == m.get("run_id")
        else:
            owned = any(p.name == m.get("run_id") and p.is_relative_to(parent) for p in file.parents)
        if owned:
            obj = json.loads(path.read_text())
            seeds = task_seeds(obj, row["task"])
            idx = row["task_episode"] - 1
            if 0 <= idx < len(seeds) and seeds[idx] == row["seed"]:
                columns = parent / "source_columns.json"
                if columns.is_file():
                    obj["source_columns"] = json.loads(columns.read_text())
                return obj
        if root is not None:
            raise ValueError(f"Source table does not match trace: {path}")
        break
    return None


def describe_source(inputs, row, online, source, agent):
    source, agent = int(source), int(agent)
    if source < 0:
        return None
    if not 0 <= agent < 10:
        raise ValueError(f"Invalid source agent {agent}")
    task = str(row["task"])
    detail = {
        "source": source,
        "agent": agent,
        "online": bool(online),
        "context_key": context_name(task, online, source, agent),
    }
    if online:
        number = source + 1
        if number >= row["task_episode"]:
            raise ValueError(f"Future online source {number}")
        detail.update(task=task, task_episode=number, episode_key=f"task-{task}/ep-{number}")
        if inputs and "protocol" in inputs:
            seeds = task_seeds(inputs, task)
            if source >= len(seeds):
                raise ValueError("Online source outside protocol")
            detail["seed"] = seeds[source]
        return detail
    if not inputs or "episodes" not in inputs:
        detail.update(episode_key=None, reason="missing_source_table")
        return detail
    if source >= len(inputs["episodes"]):
        raise ValueError(f"Offline source {source} out of range")
    key = inputs["episodes"][source]
    detail["episode_key"] = key
    if "source_columns" in inputs:
        columns = inputs["source_columns"]
        if source >= len(columns) or agent >= len(columns[source]):
            raise ValueError(f"Invalid source column {source}/{agent}")
        detail["original_slot"] = columns[source][agent]
    parts = key.split("/")
    if len(parts) == 5 and parts[0] == "h5" and parts[4].startswith("seed-") and parts[4][5:].isdecimal():
        detail.update(task=parts[1], tier=parts[2], coach=parts[3], seed=int(parts[4][5:]))
    return detail


def annotate_sources(entries, query, inputs, row, *, hits):
    count = int(query["candidates"])
    sources = entries.get("source", [])
    if not hits and not 0 <= count <= len(sources):
        raise ValueError("Invalid candidate count")
    details = []
    for i, src in enumerate(sources):
        valid = entries["valid"][i] if hits else i < count
        if not valid:
            details.append(None)
            continue
        online = entries["online"][i] if hits else query["online"]
        detail = describe_source(inputs, row, online, src, entries["agent"][i])
        if detail is None:
            raise ValueError(f"Negative source at valid rank {i}")
        if hits and entries["seed"][i] >= 0:
            detail.setdefault("seed", int(entries["seed"][i]))
        details.append(detail)
    entries["sources_detail"] = details
    entries["episode_key"] = [v["episode_key"] if v else None for v in details]
