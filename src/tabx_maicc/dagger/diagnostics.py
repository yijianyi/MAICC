"""Aggregate student/teacher comparisons over valid actions only."""

import csv
from collections import Counter, defaultdict

import numpy as np

from .config import save
from .dataset import episode_path, read_episode


def ratio(x, y):
    return float(x / y) if y else None


def summarize(c):
    return {
        "counts": dict(c),
        "expert_agreement": ratio(c["agree"], c["n"]),
        "expert_action_nll": ratio(c["nll"], c["n"]),
        "attack_recall": ratio(c["tp"], c["positive"]),
        "attack_false_positive_rate": ratio(c["fp"], c["negative"]),
        "opportunity_attack_recall": ratio(c["opp_tp"], c["opp_positive"]),
        "attack_opportunity_rate": ratio(c["attempt"], c["opp"]),
        "attack_miss_rate": ratio(c["miss"], c["attack"]),
        "turn_left_rate": ratio(c["left"], c["n"]),
        "turn_right_rate": ratio(c["right"], c["n"]),
        "consecutive_rotation": ratio(c["left"] + c["right"], c["runs"]),
        "online_hit_ratio": ratio(c["online"], c["hits"]),
    }


def measure(data, groups, confusion):
    a = data["transitions/actions_behavior"]
    b = data["teacher/actions_reference"]
    valid = data["teacher/valid"]
    tp = (a == 4) & (b == 4)
    attacker = data["frames/attack_type"] != 1
    opp = (data["frames/visible"] & data["frames/attackable"]).any(-1) & data["frames/avail_actions"][..., 4]
    rot = valid & ((a == 5) | (a == 6))
    prev = np.zeros_like(rot)
    prev[1:] = rot[:-1]
    prob = np.take_along_axis(data["student/probabilities"], b[..., None], axis=-1)[..., 0]
    hits = data["retrieval/valid"]
    values = {
        "agree": a == b,
        "nll": -np.log(prob.astype(float).clip(1e-300)),
        "attack": attacker & (a == 4),
        "positive": attacker & (b == 4),
        "negative": attacker & (b != 4),
        "tp": attacker & tp,
        "fp": attacker & (a == 4) & (b != 4),
        "opp": attacker & opp,
        "opp_tp": attacker & opp & tp,
        "opp_positive": attacker & opp & (b == 4),
        "attempt": attacker & opp & (a == 4),
        "miss": attacker & (a == 4) & ~data["transitions/hit"],
        "left": a == 6,
        "right": a == 5,
        "runs": rot & ~prev,
        "online": (hits & data["retrieval/online"]).sum(-1),
        "hits": hits.sum(-1),
    }
    np.add.at(confusion, (b[valid], a[valid]), 1)

    def add(group, mask):
        c = Counter(n=int(mask.sum()))
        c.update({k: x[mask].sum().item() for k, x in values.items()})
        groups[group].update(c)
        return c

    total = add("all", valid)
    add("task/" + data["meta"]["task_id"], valid)
    unit = data["frames/unit_id"]
    for kind in np.unique(unit[valid]):
        add(f"unit/{kind}", valid & (unit == kind))
    steps = np.arange(len(a))[:, None] + 1
    for lo, hi in ((1, 32), (33, 64), (65, 128), (129, 256), (257, 512)):
        add(f"step/{lo}-{hi}", valid & (steps >= lo) & (steps <= hi))
    return summarize(total)


def diagnostics(root, folder, entries):
    groups = defaultdict(Counter)
    confusion = np.zeros((8, 8), int)
    rows = []
    for m in entries:
        path = episode_path(root, m["round_id"], m["task_id"], m["episode_id"])
        data = read_episode(path, m)
        stats = measure(data, groups, confusion)
        stats.pop("counts")
        rows.append(dict(m, **stats))
    save(
        folder / "diagnostics.json",
        {"teacher_by_student": confusion.tolist(), "groups": {k: summarize(c) for k, c in groups.items()}},
    )
    save(
        folder / "summary.json",
        dict(
            episodes=len(rows),
            win_rate=float(np.mean([r["is_win"] for r in rows])),
            episode_length=float(np.mean([r["episode_length"] for r in rows])),
            ally_alive_ratio=float(np.mean([r["ally_alive_ratio"] for r in rows])),
            **summarize(groups["all"]),
        ),
    )
    with (folder / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixed_predictions(source, output, trainer, step, coaches):
    """Score the same held-out states at each round boundary without changing their history."""
    import json

    import torch

    from .config import seeds
    from .context import live_batch
    from .dataset import DAggerDataset

    cfg = trainer.cfg
    reserved = range(cfg["rollout_seed_start"], seeds(cfg, cfg["rounds"] * cfg["collection_groups"]).stop)
    dataset = DAggerDataset(source, trainer.memory)
    entries = json.loads((source / "rounds/round-001/manifest.json").read_text())
    if not entries:
        raise ValueError("Empty diagnostic set")
    for m in entries:
        if (
            m["round_id"] != 1
            or m["seed"] in reserved
            or m["train_version"] != trainer.memory.records.version
            or m["index_version"] != trainer.memory.version
            or m["task_id"] not in cfg["tasks"]
            or (coaches and m["coach_checkpoint"] != coaches[m["task_id"]]["checkpoint"])
        ):
            raise ValueError(f"Incompatible or overlapping diagnostic episode: {m}")
    dataset.add_round(1, entries)
    groups = defaultdict(Counter)
    confusion = np.zeros((8, 8), int)
    trainer.model.eval()
    with torch.no_grad():
        for key in dataset.paths:
            data = read_episode(episode_path(source, *key))
            valid = data["teacher/valid"]
            actions = data["transitions/actions_behavior"].copy()
            prob = data["student/probabilities"].copy()
            # dataset.item always reads unmodified behavior and the original context IDs.
            for t in np.flatnonzero(valid.any(-1)):
                agents = np.flatnonzero(valid[t])
                items = [dataset.item(key, t, a) for a in agents]
                _, args = live_batch(items, trainer.memory.config, trainer.device)
                scores = trainer.model("dt", *args)
                legal = torch.as_tensor(data["frames/avail_actions"][t, agents], device=scores.device)
                masked = scores.masked_fill(~legal, -torch.inf)
                actions[t, agents] = masked.argmax(-1).cpu().numpy()
                prob[t, agents] = masked.softmax(-1).cpu().numpy()
            data["transitions/actions_behavior"] = actions
            data["student/probabilities"] = prob
            measure(data, groups, confusion)
    # Simulated alternatives have no observed hits, returns or outcomes.
    fields = (
        "expert_agreement",
        "expert_action_nll",
        "attack_recall",
        "attack_false_positive_rate",
        "opportunity_attack_recall",
        "attack_opportunity_rate",
    )
    scores = {
        k: {name: value for name, value in summarize(c).items() if name in fields} for k, c in groups.items()
    }
    save(
        output / "fixed_diagnostics" / f"{step:08d}.json",
        {
            "source": str(source),
            "optimizer_step": step,
            "teacher_by_student": confusion.tolist(),
            "groups": scores,
        },
    )
