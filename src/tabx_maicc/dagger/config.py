"""Strict experiment options. Network and retrieval settings come from the DT."""

import argparse
import json
import math
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "config/algs/MAICC_TABX_DAGGER.yaml"


def read(path):
    return Path(path).read_text(encoding="utf-8")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str))
    tmp.replace(path)


def options(path=DEFAULT, **overrides):
    defaults = yaml.safe_load(read(DEFAULT))
    custom = yaml.safe_load(read(path))
    cfg = {**defaults, **custom, **{k: v for k, v in overrides.items() if v is not None}}
    if cfg.keys() != defaults.keys():
        raise ValueError(f"Unknown options {cfg.keys() - defaults.keys()}")
    # Enforce invariants even when users edit the bundled YAML in place.
    fixed = {
        "rollout_action_mode": "greedy",
        "enemy_policy": "medium",
        "expert_execution_probability": 0.0,
        "coach_tier": "high",
        "coach_action_mode": "greedy",
        "dagger_sampling": "uniform_task",
        "dagger_rtg_mode": "rollout",
        "dagger_context_mode": "recorded",
    }
    for key in defaults:
        v = cfg[key]
        if key in (
            "rounds",
            "updates_per_round",
            "checkpoint_interval",
            "validation_interval",
            "episodes_per_task",
            "collection_groups",
            "rollout_seed_start",
            "dagger_queries_per_update",
            "dagger_microbatch_queries",
        ):
            if type(v) is not int or v < 1:
                raise ValueError(f"Invalid {key}")
        elif key in ("label_smoothing", "dagger_loss_weight", "finetune_lr"):
            if (
                type(v) not in (float, int)
                or not math.isfinite(v)
                or not 0 <= v <= 1
                or (key == "finetune_lr" and not v)
            ):
                raise ValueError(f"Invalid {key}")
        elif key == "coach_device":
            if v not in ("cpu", "cuda"):
                raise ValueError("Invalid coach_device")
        elif key not in ("tasks", "coach_overrides", "validate_at_round_end") and (
            type(v) != type(fixed.get(key, True)) or fixed.get(key, True) != v
        ):
            raise ValueError(f"Unsupported {key}={v}")
    if type(cfg["validate_at_round_end"]) is not bool or not isinstance(cfg["coach_overrides"], dict):
        raise ValueError("Invalid validation or Coach options")
    if not isinstance(cfg["tasks"], list):
        raise TypeError("Expected a task list")
    tasks = cfg["tasks"] = list(map(str, cfg["tasks"]))
    if not tasks or len(set(tasks)) != len(tasks) or not all(t.isdecimal() for t in tasks):
        raise ValueError("Invalid tasks")
    cfg["coach_overrides"] = {str(k): str(Path(v).resolve()) for k, v in cfg["coach_overrides"].items()}
    return cfg


def seeds(cfg, round_id):
    size = cfg["episodes_per_task"]
    start = cfg["rollout_seed_start"] + (round_id - 1) * size
    return range(start, start + size)


def check_seeds(cfg, *records):
    end = seeds(cfg, cfg["rounds"] * cfg["collection_groups"]).stop
    if end > 2**32:
        raise ValueError("Seed exceeds uint32")
    used = range(cfg["rollout_seed_start"], end)
    reserved = set(range(101, 125)) | set(range(30001, 30101))
    for data in records:
        reserved.update(int(key.rsplit("seed-", 1)[1]) for key in data.metadata["episodes"])
    overlap = sorted(s for s in reserved if s in used)
    if overlap:
        raise ValueError(f"Rollout seeds overlap training, validation or evaluation: {overlap[:10]}")


def arguments():
    parser = argparse.ArgumentParser(description="Fine-tune MAICC DT with High MAPPO labels")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("verify-coach", "preflight", "run", "resume"):
        p = sub.add_parser(name)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cpu" if name == "verify-coach" else "cuda")
        if name == "resume":
            p.add_argument("--resume-dagger", type=Path, required=True)
            continue
        p.add_argument("--config", type=Path, default=DEFAULT)
        p.add_argument("--tasks", nargs="+", type=str)
        p.add_argument("--episodes-per-task", type=int, default=10 if name == "verify-coach" else None)
        p.add_argument("--train-records", nargs="+", type=Path, required=True)
        p.add_argument("--task-bank", type=Path, required=True)
        p.add_argument("--coach-run-root", type=Path, required=True)
        if name == "verify-coach":
            continue
        p.add_argument("--base-dt", type=Path, required=True)
        p.add_argument("--validation-records", nargs="+", type=Path, required=True)
        p.add_argument("--index-root", type=Path, required=True)
        for key in (
            "rounds",
            "collection-groups",
            "updates-per-round",
            "rollout-seed-start",
            "checkpoint-interval",
            "dagger-queries-per-update",
            "dagger-microbatch-queries",
        ):
            p.add_argument("--" + key, type=int)
        p.add_argument("--dagger-loss-weight", type=float)
        p.add_argument("--finetune-lr", type=float)
        if name == "run":
            p.add_argument("--results", type=Path, required=True)
            p.add_argument("--diagnostic-run", type=Path)
    args = parser.parse_args()
    if args.command == "resume":
        root = args.resume_dagger.resolve()
        saved = json.loads(read(root / "dagger_config.json"))
        if saved["arguments"]["results"] != str(root):
            parser.error("Resume directory differs from original run")
        return argparse.Namespace(**{**saved["arguments"], **vars(args)}), options(DEFAULT, **saved["options"])
    keys = yaml.safe_load(read(DEFAULT))
    cfg = options(args.config, **{k: vars(args).pop(k) for k in keys if hasattr(args, k)})
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, str(v.resolve()))
        elif isinstance(v, list):
            setattr(args, k, [str(p.resolve()) for p in v])
    return args, cfg
