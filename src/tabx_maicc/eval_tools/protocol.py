import json
import random
from collections import Counter, defaultdict
from types import SimpleNamespace

from .options import options, subset

FULL_TASKS = (
    "23",
    "25",
    "130",
    "147",
    "173",
    "208",
    "329",
    "357",
    "373",
    "382",
    "383",
    "396",
    "403",
    "419",
    "426",
    "492",
    "520",
    "523",
    "651",
    "657",
    "1340",
    "2583",
    "2619",
    "3068",
    "4303",
    "4714",
    "5030",
    "5110",
    "5869",
    "6481",
)
HELDOUT_TASKS = ("275", "647")
SMOKE_TASKS = ("23",)
FULL_SEEDS = tuple(range(101, 121))
SMOKE_SEEDS = tuple(range(121, 125))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_full_tasks(split, name):
    counts = split["episodes_per_task"]
    expected, actual = set(FULL_TASKS), set(counts)
    if actual != expected:
        raise SystemExit(
            f"{name} 与原始 1206 评估任务不一致。缺少任务 {sorted(expected - actual)}，"
            f"额外任务 {sorted(actual - expected)}。"
        )
    for task, count in counts.items():
        if type(count) is not int or count <= 0:
            raise SystemExit(f"{name} 任务 {task} 没有有效轨迹。")

    # The 1206 HDF5 keys encode h5/<task>/<tier>/<checkpoint>/seed-<seed>.
    observed = Counter()
    for key in split["episodes"]:
        parts = key.split("/") if isinstance(key, str) else []
        if (
            len(parts) != 5
            or parts[0] != "h5"
            or not parts[4].startswith("seed-")
            or not parts[4][5:].isdecimal()
        ):
            raise SystemExit(f"{name} 中的 HDF5 轨迹编号无效 {key!r}。")
        observed[parts[1]] += 1
    if observed != counts:
        different = sorted(task for task in expected | observed.keys() if observed[task] != counts.get(task))
        raise SystemExit(f"{name} 的 episodes 与 episodes_per_task 计数不一致，涉及任务 {different}。")


def build_eval_plan(run, mode, revision, args):
    train = read(run / "train_split.json")
    val = read(run / "validation_split.json")
    seen = set(train["episodes_per_task"])
    if mode == "full":
        validate_full_tasks(train, "train")
        validate_full_tasks(val, "validation")
        ids, seeds = FULL_TASKS, FULL_SEEDS
    elif mode == "smoke":
        if not set(SMOKE_TASKS).issubset(seen):
            raise SystemExit("训练清单中没有预定的试跑任务 23，请核对 checkpoint。")
        ids, seeds = SMOKE_TASKS, SMOKE_SEEDS
    elif mode == "heldout":
        overlap = set(HELDOUT_TASKS) & (seen | set(val["episodes_per_task"]))
        if overlap:
            raise SystemExit(f"未见任务出现在训练或验证数据中 {sorted(overlap)}。")
        ids, seeds = HELDOUT_TASKS, FULL_SEEDS
    else:
        raise ValueError(f"Unknown evaluation mode {mode}")

    seed_mode = getattr(args, "seed_mode", "standard")
    start = getattr(args, "seed_start", None)
    selection = getattr(args, "selection_seed", 1220)
    requested = getattr(args, "task_ids", None)
    subset(requested, ids, "task IDs")
    diagnostic = seed_mode == "train"
    if seed_mode not in ("standard", "train") or diagnostic and (mode != "full" or start is not None):
        raise ValueError("train requires full without --seed-start")
    pools = []
    for split in (train, val):
        pool = defaultdict(list)
        keys = split["episodes"]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate episode keys")
        for key in keys:
            if key.startswith("h5/"):
                _, task, tier, coach, suffix = key.split("/")
                if (
                    not tier
                    or not coach
                    or not suffix.startswith("seed-")
                    or not suffix[5:].isdecimal()
                    or int(suffix[5:]) >= 2**32
                ):
                    raise ValueError(f"Invalid episode key {key}")
                pool[task, int(suffix[5:])].append(key)
        pools.append(pool)
    training, validation = pools
    if start is not None:
        seeds = range(start, start + len(seeds))
    if not 0 <= seeds[0] <= seeds[-1] < 2**32:
        raise ValueError("Seeds must be uint32")
    if not diagnostic:
        overlap = {s for p in pools for t, s in p}.intersection(seeds)
        if overlap:
            raise SystemExit(f"评估种子与原数据重叠 {sorted(overlap)}，请检查数据划分。")
    conflicts = training.keys() & validation.keys()
    if conflicts and mode == "full":
        raise ValueError(f"Train and validation overlap: {min(conflicts)}")
    rng = random.Random(selection)
    tasks = []
    sources = []
    counts = {}
    for task in ids:
        available = sorted(seed for t, seed in training if task == t)
        counts[task] = len(available)
        if diagnostic and len(available) < 20:
            raise ValueError(f"Task {task} has only {len(available)} seeds")
        chosen = rng.sample(available, 20) if diagnostic else list(seeds)
        if not requested or task in requested:
            tasks.append({"task": task, "seeds": chosen})
            sources.extend(
                {"task": task, "seed": seed, "keys": training.get((task, seed), [])} for seed in chosen
            )
    plan = {"tabx_revision": revision, "physics": "default", "tasks": tasks}
    options(args, plan)
    manifest = {
        "mode": mode,
        "seed_mode": seed_mode,
        "train_seed_diagnostic": diagnostic,
        "seed_start": start,
        "selection_seed": selection,
        "algorithm": "sorted-random-sample-v1" if diagnostic else "range",
        "task_ids": requested,
        "task_order": list(ids),
        "available": counts,
        "sources": sources,
        "splits": [str((run / f"{name}_split.json").resolve()) for name in ("train", "validation")],
    }
    return plan, manifest


def protocol(run, mode, revision):
    return build_eval_plan(run, mode, revision, SimpleNamespace())[0]


def verify_manifest(run, plan, path):
    if not path:
        return {"seed_mode": "custom"}
    if run is None:
        raise ValueError("Seed manifest requires a training run with split files")
    manifest = read(path)
    expected, meta = build_eval_plan(run, manifest["mode"], plan["tabx_revision"], SimpleNamespace(**manifest))
    if plan != expected or manifest != meta:
        raise ValueError("Protocol or seed manifest differs from training splits")
    return meta
