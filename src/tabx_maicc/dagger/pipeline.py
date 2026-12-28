"""One ordered online memory per task, then synchronized DT optimization."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from src.tabx_reward.spec import POSITIVE_ALIVE

from ..__main__ import load_checkpoint, training_records
from ..evaluate import MAICC_ROOT, TABXRollout
from ..metrics import append_json
from ..train import validate_actions
from .checkpoint import gather, load_base_checkpoint, metadata, publish, restore
from .coach import CoachRegistry
from .config import check_seeds, save, seeds
from .dataset import DAggerDataset
from .diagnostics import diagnostics, fixed_predictions
from .relabel import verify_coach
from .rollout import DAggerCollector
from .trainer import Trainer


def barrier():
    if dist.is_initialized():
        dist.barrier()


def initialize_run(root, args, cfg, world, meta, coaches, train, val, step):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use a new results directory or resume: {root}")
    save(root / "run.json", dict(meta, mode="train", arguments=vars(args), world_size=world, dagger=True))
    save(root / "coach_registry.json", coaches)
    save(root / "train_split.json", train.metadata)
    save(root / "validation_split.json", val.metadata)
    save(root / "dagger_config.json", {"arguments": vars(args), "options": cfg})
    (root / "dt").mkdir()
    save(
        root / "dagger_state.json",
        {
            "phase": "collection",
            "base_optimizer_step": step,
            "round": 1,
            "round_step": 0,
            "dagger_step": 0,
            "attempts": 0,
            "dataset_manifests": [],
            "aggregated_episodes": 0,
        },
    )


def read(path):
    return json.loads(path.read_text())


def check_manifest(entries, r, cfg, step, coaches, memory):
    expected = [(task, num, seed) for task in cfg["tasks"] for num, seed in enumerate(seeds(cfg, r), 1)]
    if [(e["task_id"], e["episode_id"], e["seed"]) for e in entries] != expected:
        raise ValueError(f"Unexpected or duplicate episodes in round {r}")
    for e in entries:
        if (
            e["round_id"] != r
            or e["checkpoint_step"] != step
            or e["train_version"] != memory.records.version
            or e["index_version"] != memory.version
            or e["coach_checkpoint"] != coaches[e["task_id"]]["checkpoint"]
        ):
            raise ValueError(f"Round {r} incompatible episode: {e}")


def collect(root, r, trainer, collector, actors, coaches, step):
    cfg = trainer.cfg
    local = {}
    for task, actor in actors.items():
        local[task] = collector.collect_task(r, task, seeds(cfg, r), step, actor, coaches[task])
    groups = gather(local, trainer.world)
    entries = [entry for i, task in enumerate(cfg["tasks"]) for entry in groups[i % trainer.world][task]]
    check_manifest(entries, r, cfg, step, coaches, trainer.memory)
    folder = root / "rounds" / f"round-{r:03d}"
    manifest = folder / "manifest.json"
    if not trainer.rank:
        diagnostics(root, folder, entries)
        save(manifest, entries)
    barrier()
    return str(manifest.relative_to(root)), entries


def validate(root, trainer, val, step):
    ids = range(trainer.rank, len(val.episodes), trainer.world)
    local = SimpleNamespace(episodes=[val.episodes[i] for i in ids], load=lambda i: val.load(ids[i]))
    metrics = validate_actions(trainer.model, local, trainer.memory, trainer.memory.config, trainer.device)
    metrics.reduce(trainer.device)
    if not trainer.rank:
        trim_updates(root, step - 1, "validation")
        append_json(root / "dt/validation.jsonl", dict(optimizer_step=step, **metrics.scalars()))
    barrier()


def trim_updates(root, step, name="updates"):
    # Discard only uncheckpointed log entries from the interrupted attempt.
    path = root / "dt" / f"{name}.jsonl"
    if path.exists():
        tmp = path.with_suffix(".tmp")
        with path.open() as src, tmp.open("w") as out:
            for line in src:
                if not line.endswith("\n") or json.loads(line)["optimizer_step"] > step:
                    break
                out.write(line)
        tmp.replace(path)


def train_round(root, trainer, meta, progress, coaches, dataset, val):
    cfg = trainer.cfg
    skipped = 0
    end = cfg["updates_per_round"]
    while progress["round_step"] < end:
        progress["attempts"] += 1
        metrics = trainer.update(dataset, progress["attempts"])
        if metrics is None:
            skipped += 1
            if skipped >= 50:
                raise RuntimeError("50 consecutive non-finite or empty updates")
            continue
        skipped = 0
        progress["dagger_step"] += 1
        progress["round_step"] += 1
        step = progress["base_optimizer_step"] + progress["dagger_step"]
        final = progress["round_step"] == end
        if not trainer.rank:
            append_json(
                root / "dt/updates.jsonl",
                dict(
                    optimizer_step=step,
                    round=progress["round"],
                    dagger_step=progress["dagger_step"],
                    attempts=progress["attempts"],
                    **metrics,
                ),
            )
            if final or progress["round_step"] % 50 == 0:
                print(f"step={step} loss={metrics['total_loss']:.6f}", flush=True)
        if final or progress["dagger_step"] % cfg["checkpoint_interval"] == 0:
            progress["phase"] = "round_complete" if final else "training"
            publish(root, trainer, meta, progress, coaches)
            barrier()
        if not final and progress["dagger_step"] % cfg["validation_interval"] == 0:
            validate(root, trainer, val, step)


def run(args, cfg, device, rank, world):
    tasks = cfg["tasks"]
    assigned = tasks[rank::world]
    registry = CoachRegistry(args.train_records, args.coach_run_root, args.task_bank, cfg["coach_overrides"])
    if args.command == "verify-coach":
        for task in assigned:
            verify_coach(registry, task, device, cfg["episodes_per_task"])
        return
    base = load_checkpoint(args.base_dt)
    config = base["config"]
    if config["batch_episodes"] % world or (
        cfg["dagger_loss_weight"] and cfg["dagger_queries_per_update"] < world
    ):
        raise ValueError("batch_episodes must divide across ranks and each rank needs a DAgger query")
    train, val = training_records(args, config["episode_limit"], "behavior", rank, world, config=config)
    check_seeds(cfg, train, val)
    if registry.bank not in train.bank_hashes or not set(tasks) <= set(train.by_task):
        raise ValueError("Task bank or tasks differ from training")
    model, memory = load_base_checkpoint(base, train, val, args.index_root, device)
    step = base["state"]["optimizer_step"]
    if not rank:
        print(
            f"[OK] DT step={step} DT parameters={sum(p.numel() for p in model.parameters() if p.requires_grad)} "
            f"train={len(train.episodes)} validation={len(val.episodes)} index={memory.path}",
            flush=True,
        )
    meta = metadata(base, args, cfg)
    groups = cfg["collection_groups"] if cfg["dagger_loss_weight"] else 0
    env, coaches, actors = None, {}, {}
    if groups:
        protocol = {
            "physics": "default",
            "tabx_revision": base["reward_audit"]["tabx_revision"],
            "tasks": [{"task": t} for t in tasks],
        }
        env = TABXRollout(
            MAICC_ROOT / "TABX",
            args.task_bank,
            protocol,
            train.schema,
            config["episode_limit"],
            train.observation_scale,
            reward_mode=POSITIVE_ALIVE,
        )
        coaches = {task: registry.validate(task) for task in tasks}
        actors = {task: verify_coach(registry, task, cfg["coach_device"], 1, env) for task in assigned}
    barrier()
    if args.command == "preflight":
        if not rank:
            print("[OK] Frozen EM and seed isolation. Verified Coaches", coaches)
        return
    root = Path(args.results)
    if not rank and args.command == "run":
        initialize_run(root, args, cfg, world, meta, coaches, train, val, step)
    barrier()
    original = read(root / "run.json")
    if (
        original["world_size"] != world
        or original["arguments"]["device"] != args.device
        or read(root / "coach_registry.json") != coaches
        or original["index_version"] != memory.version
        or original["train_version"] != train.version
        or original["validation_version"] != val.version
    ):
        raise ValueError("Resume requires original world size, device, Coaches, index and splits")
    state = root / "dagger_state.json"
    progress = read(state)
    r = progress["round"]
    offset = progress["round_step"]
    collecting = progress["phase"] == "collection"
    if (
        not 1 <= r <= cfg["rounds"]
        or not 0 <= offset <= cfg["updates_per_round"]
        or progress["dagger_step"] != (r - 1) * cfg["updates_per_round"] + offset
        or len(progress["dataset_manifests"]) != (r - int(collecting)) * groups
        or (collecting and offset)
        or (progress["phase"] in ("complete", "round_complete") and offset != cfg["updates_per_round"])
    ):
        raise ValueError("Inconsistent DAgger round progress")
    if progress["base_optimizer_step"] != step:
        raise ValueError("Base DT step changed")
    torch.manual_seed(config["seed"] + rank)
    trainer = Trainer(model, memory, cfg, rank, world)
    restore(root, trainer, base, progress, coaches)
    if not rank and args.command == "resume":
        trim_updates(root, step + progress["dagger_step"])
    dataset = DAggerDataset(root, memory)
    for i, path in enumerate(progress["dataset_manifests"]):
        entries = read(root / path)
        check_manifest(entries, i + 1, cfg, step + (i // groups) * cfg["updates_per_round"], coaches, memory)
        dataset.add_round(i + 1, entries)
    if len(dataset.paths) != progress["aggregated_episodes"]:
        raise ValueError("Resume episode count mismatch")
    collector = DAggerCollector(model, memory, env, root)
    fixed = getattr(args, "diagnostic_run", None)
    if fixed and not progress["dagger_step"]:
        if not rank:
            fixed_predictions(Path(fixed), root, trainer, step, coaches)
        barrier()
    while progress["phase"] != "complete":
        r = progress["round"]
        if progress["phase"] == "collection":
            # Fixed-policy control collects several independent seed groups before any update.
            for group in range((r - 1) * groups + 1, r * groups + 1):
                path, entries = collect(
                    root, group, trainer, collector, actors, coaches, step + progress["dagger_step"]
                )
                dataset.add_round(group, entries)
                progress["dataset_manifests"].append(path)
            progress.update(phase="training", aggregated_episodes=len(dataset.paths))
            if not rank:
                save(state, progress)
        if progress["phase"] == "training":
            train_round(root, trainer, meta, progress, coaches, dataset, val)
        if progress["phase"] != "round_complete":
            raise ValueError("Invalid phase")
        if cfg["validate_at_round_end"] or progress["dagger_step"] % cfg["validation_interval"] == 0:
            validate(root, trainer, val, step + progress["dagger_step"])
        if fixed:
            if not rank:
                fixed_predictions(Path(fixed), root, trainer, step + progress["dagger_step"], coaches)
            barrier()
        if r == cfg["rounds"]:
            progress["phase"] = "complete"
            if not rank:
                original.update(final_checkpoint=str(root / progress["checkpoint"]))
                save(root / "run.json", original)
        else:
            progress.update(phase="collection", round=r + 1, round_step=0)
        if not rank:
            save(state, progress)
        barrier()
    if not rank:
        print("Complete", root / progress["checkpoint"])
