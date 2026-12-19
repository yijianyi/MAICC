"""Train or evaluate TABX MAICC: python -m src.tabx_maicc --help."""

import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import random
import sys
from uuid import uuid4

import numpy as np
import torch as th
import torch.distributed as dist
import yaml

from src.utils.logging import Logger, get_logger
from .ablation import EVAL_VARIANTS, check_baseline_metadata, get_rtg_targets, rerank_metadata, rtg_metadata
from .data import Records, digest, fit_observation_scale
from .evaluate import TABXRollout, load_protocol, load_unit_types, rollouts
from .h5_records import discover_h5_inputs, file_digest, verify_h5_shard
from .memory import Memory, retrieval_preflight
from .metrics import append_json
from .model import TABXAgent
from .train import run_training


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/algs/MAICC_TABX.yaml"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Training config (defaults to MAICC_TABX.yaml)")
    parser.add_argument("--train-records", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-records", type=Path, nargs="+")
    parser.add_argument("--action-labels", choices=("behavior", "reference"))
    parser.add_argument("--task-bank", type=Path)
    parser.add_argument("--eval-protocol", type=Path)
    parser.add_argument("--tabx-repo", type=Path, default=Path(__file__).resolve().parents[2] / "TABX",
                        help="TABX checkout matching the MAICC gitlink (default: repository TABX submodule)")
    parser.add_argument("--results", type=Path, default=Path("results/tabx_maicc"))
    parser.add_argument("--index-root", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--em-updates", type=int, default=0)
    parser.add_argument("--dt-updates", type=int, default=0)
    parser.add_argument("--encoder-checkpoint", type=Path)
    parser.add_argument("--resume-dt", type=Path, help="Resume a DT checkpoint up to the total --dt-updates")
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument("--eval-variant", choices=EVAL_VARIANTS, help="Evaluation ablation variant (default: A)")
    parser.add_argument("--eval-baseline-run", type=Path, help="Validate evaluation inputs against a baseline run.json")
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()
    if args.evaluate_checkpoint:
        args.eval_variant = args.eval_variant or "A"
        if args.em_updates or args.dt_updates or args.encoder_checkpoint or args.resume_dt:
            parser.error("--evaluate-checkpoint is an evaluation-only run")
        if not (args.task_bank and args.eval_protocol):
            parser.error("Evaluation requires --task-bank and --eval-protocol")
        if any(value is not None for value in (args.config, args.seed, args.action_labels, args.validation_records)):
            parser.error("Evaluation uses checkpoint config, seed and labels and takes no --validation-records")
        if int(os.environ.get("WORLD_SIZE", 1)) != 1:
            parser.error("Run --evaluate-checkpoint in a single process")
    else:
        if args.eval_variant is not None or args.eval_baseline_run is not None:
            parser.error("--eval-variant and --eval-baseline-run require --evaluate-checkpoint")
        if min(args.em_updates, args.dt_updates) < 0 or (args.seed is not None and args.seed < 0):
            parser.error("Training requires nonnegative update budgets and seed")
        if args.seed is None and not args.resume_dt:
            parser.error("Training requires --seed without --resume-dt")
        if not (args.em_updates or args.dt_updates):
            parser.error("Training requires --em-updates or --dt-updates")
        if not args.validation_records:
            parser.error("Training requires --validation-records")
        if args.task_bank or args.eval_protocol:
            parser.error("--task-bank and --eval-protocol are for --evaluate-checkpoint")
        if args.dt_updates and not (args.em_updates or args.encoder_checkpoint or args.resume_dt):
            parser.error("DT needs --em-updates, --encoder-checkpoint or --resume-dt")
        if args.encoder_checkpoint and (args.em_updates or not args.dt_updates):
            parser.error("--encoder-checkpoint initializes a DT-only training run")
        if args.resume_dt and (args.em_updates or args.encoder_checkpoint or not args.dt_updates):
            parser.error("--resume-dt requires --dt-updates and excludes --em-updates and --encoder-checkpoint")
    return args


def initialize(device_name):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    th.set_num_threads(1)
    device = th.device(device_name)
    if device_name == "cuda":
        if not th.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Run on a CUDA host or use --device cpu for a smoke test.")
        device = th.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        th.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=12))
    return device, rank, world


def load_checkpoint(path):
    return th.load(path, map_location="cpu", weights_only=True)


def check_model(checkpoint, schema, config):
    keys = ("n_embd", "n_head", "n_layer", "hidden_dim", "episode_limit", "min_return", "max_return")
    if tuple(checkpoint["schema"]) != schema or any(checkpoint["config"][key] != config[key] for key in keys):
        raise ValueError("Checkpoint and current data/model/reward schema do not match")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def start_run(args, config, rank, world):
    token = [uuid4().hex[:10] if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(token)
    run_dir = (args.results / f"width-{config['n_embd']}_layers-{config['n_layer']}_heads-{config['n_head']}"
               / f"k-{config['k']}" / f"seed-{config['seed']}-{token[0]}").resolve()
    logger = Logger(get_logger())
    logger.console_logger.setLevel(logging.INFO)
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
        logger.console_logger.info("TABX MAICC run directory %s", run_dir)
        if args.tensorboard:
            logger.setup_tb(str(run_dir / "tensorboard"))
        logger.setup_jsonl(run_dir / "curves.jsonl", history=5)
    return run_dir, logger


def main():
    args = arguments()
    device, rank, world = initialize(args.device)
    try:
        if args.evaluate_checkpoint:
            evaluate_checkpoint(args, device)
        else:
            train_offline(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def training_records(args, limit, labels, rank, world):
    verified_h5 = None
    if world > 1:
        preflight = [(None, None)]
        if rank == 0:
            try:
                shards = discover_h5_inputs([*args.train_records, *args.validation_records])
                preflight[0] = ({path: verify_h5_shard(shards[path]) for path in sorted(shards)}, None)
            except (OSError, ValueError) as exc:
                preflight[0] = (None, str(exc))
        dist.broadcast_object_list(preflight)
        verified_h5, failure = preflight[0]
        if failure is not None:
            raise ValueError(f"Training HDF5 verification failed: {failure}")

    failure = None
    try:
        train = Records(args.train_records, limit, labels, verified_h5=verified_h5)
        validation = Records(args.validation_records, limit, labels, schema=train.schema, verified_h5=verified_h5)
    except (OSError, ValueError) as exc:
        if world == 1:
            raise
        failure = str(exc)
    if world > 1:
        # A rank may need to re-verify a shard if its local file state differs.
        failures = [None] * world
        dist.all_gather_object(failures, failure)
        for peer, message in enumerate(failures):
            if message is not None:
                raise ValueError(f"Training data load failed on rank {peer}: {message}")
    return train, validation


def train_offline(args, device, rank, world):
    config_path = args.config or DEFAULT_CONFIG
    overrides = yaml.safe_load(args.config.read_text()) if args.config else {}
    resume = load_checkpoint(args.resume_dt) if args.resume_dt else None
    start_step = 0
    if resume is None:
        config = yaml.safe_load(DEFAULT_CONFIG.read_text()) | overrides
        config["seed"] = args.seed
        labels = args.action_labels or "behavior"
    else:
        if (resume.get("semantics_version") != 2 or resume.get("stage") != "dt"
                or not resume.get("index_version") or not {"optimizer", "scaler"} <= resume.keys()):
            raise ValueError("--resume-dt requires a DT training checkpoint with optimizer, scaler and DEM index state")
        start_step = resume["state"]["optimizer_step"]
        if args.dt_updates <= start_step:
            raise ValueError(f"--dt-updates must exceed the checkpoint's completed step {start_step}")
        labels = resume["action_labels"]
        saved_config = resume["config"]
        if args.seed not in (None, saved_config["seed"]) or args.action_labels not in (None, labels):
            raise ValueError("DT resume requires the checkpoint's seed and action labels")
        changed = sorted(
            key for key, value in overrides.items()
            if key not in (
                "microbatch_episodes",
                "dt_microbatch_queries",
                "validation_interval",
            )
            and (key not in saved_config or value != saved_config[key])
        )
        if changed:
            raise ValueError(f"DT resume cannot change these settings: {', '.join(changed)}")
        config = saved_config | overrides
    positive = ("n_embd", "n_layer", "n_head", "hidden_dim", "episode_limit", "batch_episodes",
                "microbatch_episodes", "index_batch_episodes", "validation_interval", "checkpoint_interval",
                "profile_interval", "k", "n_candidates", "lr", "retrieval_preflight_episodes")
    if (any(config[key] <= 0 for key in positive) or config["episode_limit"] > 512
            or config["n_embd"] % config["n_head"] or config["n_candidates"] < config["k"]
            or config["min_return"] >= config["max_return"]
            or config["exclude_query_episode"] not in (None, True, False)
            or (config["dt_microbatch_queries"] is not None and config["dt_microbatch_queries"] <= 0)
            or (config.get("grad_norm_clip") is not None and config["grad_norm_clip"] <= 0)):
        raise ValueError(f"Invalid TABX MAICC configuration: {config_path}")

    seed = config["seed"]
    np.random.seed(seed)
    th.manual_seed(seed)
    random.seed(seed)
    train, validation = training_records(args, config["episode_limit"], labels, rank, world)
    overlap = set(train.records) & set(validation.records)
    if overlap:
        raise ValueError(f"Train and validation splits share original TABX records: {sorted(overlap)[:5]}")
    overlap = train.episode_keys & validation.episode_keys
    if overlap:
        raise ValueError(f"Train and validation splits share original TABX episodes: {sorted(overlap)[:5]}")
    if resume is None:
        scaling = [fit_observation_scale(train) if rank == 0 and config["normalize_observations"] else None]
        if world > 1:
            dist.broadcast_object_list(scaling)
        config["observation_scaling"] = scaling[0]
    else:
        check_model(resume, train.schema, config)
        if resume["train_version"] != train.version or resume["validation_version"] != validation.version:
            raise ValueError("DT resume requires the checkpoint's training and validation records")
    train.observation_scale = validation.observation_scale = config["observation_scaling"]
    model = TABXAgent(config, train.schema).to(device)
    if resume is not None:
        model.load_state_dict(resume["model"])
    th.manual_seed(seed + rank)

    run_dir, logger = start_run(args, config, rank, world)
    metadata = {
        "semantics_version": 2, "config": config, "schema": train.schema, "train_version": train.version,
        "encoder_data_version": train.encoder_version, "validation_version": validation.version,
        "reward": {"mode": "shared_team_0", "offline": "reward_team[:,0]",
                   "return": "sum of undiscounted team rewards"},
        "action_labels": labels, "index_version": None,
    }
    run = {**metadata, "mode": "train", "arguments": vars(args), "world_size": world, "command": sys.argv}
    if rank == 0:
        if resume is not None:
            run.update(resume_checkpoint=str(args.resume_dt.resolve()), resumed_optimizer_step=start_step)
            logger.console_logger.info("Resuming DT at optimizer_step=%d/%d", start_step, args.dt_updates)
        for kind, split in (("train", train), ("validation", validation)):
            for bucket, counts in split.metadata["buckets"].items():
                for counter, value in counts.items():
                    logger.log_stat(f"data/{kind}/{bucket}/{counter}", value, 0)
            write_json(run_dir / f"{kind}_split.json", split.metadata)
        write_json(run_dir / "run.json", run)

    em_checkpoint = None
    if args.em_updates:
        em_checkpoint = run_training(model, train, validation, None, config, "em", args.em_updates,
                                     run_dir / "em", logger, device, rank, world, dict(metadata, stage="em"))
    if not args.dt_updates:
        return

    if args.encoder_checkpoint:
        state = load_checkpoint(args.encoder_checkpoint)
        check_model(state, train.schema, config)
        if (state.get("semantics_version") != 2 or state["stage"] != "em"
                or state["encoder_data_version"] != train.encoder_version
                or state["config"]["observation_scaling"] != config["observation_scaling"]):
            raise ValueError("Train a corrected encoder with the same behavior data and observation scales")
        encoder = {key: value for key, value in state["model"].items() if not key.startswith("DT")}
        missing, unexpected = model.load_state_dict(encoder, strict=False)
        if unexpected or any(not key.startswith("DT") for key in missing):
            raise ValueError("Incomplete MAICC encoder checkpoint")
    model.eval()
    index_root = args.index_root or args.results / "indices"
    if resume is not None and args.index_root is None:
        index_root = Path(resume["index_root"])
    index_root = index_root.resolve()
    memory = Memory(model, train, config, index_root, device)
    if resume is not None and resume["index_version"] != memory.version:
        raise ValueError("DT resume requires the checkpoint's DEM index version")
    if rank == 0:
        logger.console_logger.info("Opening/building DEM index %s", memory.path)
        memory.build(model)
    if world > 1:
        dist.barrier()
    memory.open()
    metadata.update(index_version=memory.version, index_root=str(index_root))
    if resume is None:
        preflight = [retrieval_preflight(model, memory, config) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(preflight)
        report = preflight[0]
        hit = report["metrics"].get("self_supervised_action_hits", 0) > 0
        config["exclude_query_episode"] = hit or config["exclude_query_episode"] is True
        if rank == 0:
            report.update(index_version=memory.version, exclude_query_episode=config["exclude_query_episode"])
            append_json(run_dir / "retrieval_preflight.jsonl", report)
            logger.console_logger.info("Unfiltered same-unit hit rate %.4f; exclude query episode=%s",
                                       report["metrics"].get("self_supervised_action_query_ratio", 0),
                                       config["exclude_query_episode"])
    if rank == 0:
        encoder_source = args.resume_dt or args.encoder_checkpoint or em_checkpoint
        run.update(config=config, index_version=memory.version, index_root=str(index_root),
                   index_path=str(memory.path), index_encoder_source=str(encoder_source))
        write_json(run_dir / "run.json", run)
        append_json(run_dir / "index.jsonl", dict(optimizer_step=start_step, index_version=memory.version,
                                                candidates=memory.counts(), encoder_source=str(encoder_source)))
        for bucket, values in memory.counts().items():
            logger.log_stat(f"index/{bucket}/valid_candidates", values["candidates"], start_step)

    final_checkpoint = run_training(model, train, validation, memory, config, "dt", args.dt_updates,
                                    run_dir / "dt", logger, device, rank, world, dict(metadata, stage="dt"),
                                    resume=resume)
    if rank == 0:
        run["final_checkpoint"] = str(final_checkpoint)
        write_json(run_dir / "run.json", run)
        logger.console_logger.info("Final DT checkpoint %s", final_checkpoint)


def evaluate_checkpoint(args, device):
    settings = EVAL_VARIANTS[args.eval_variant]
    checkpoint_path = args.evaluate_checkpoint.resolve()
    state = load_checkpoint(checkpoint_path)
    if state.get("semantics_version") != 2 or state["stage"] != "dt" or not state.get("index_version"):
        raise ValueError("Evaluation requires a DT checkpoint with a saved DEM index version")
    config = state["config"]
    labels = state["action_labels"]
    train = Records(args.train_records, config["episode_limit"], labels)
    if tuple(state["schema"]) != train.schema or state["train_version"] != train.version:
        raise ValueError("Evaluation requires the checkpoint's training records and model schema")
    train.observation_scale = config["observation_scaling"]

    model = TABXAgent(config, train.schema).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    index_root = args.index_root or Path(state.get("index_root", args.results / "indices"))
    memory = Memory(model, train, config, index_root, device)
    if state["index_version"] != memory.version:
        raise ValueError("Checkpoint index version does not match its frozen encoder or training data")

    protocol = load_protocol(args.eval_protocol)
    rtg_targets = get_rtg_targets(args.eval_variant, protocol, train.version)
    rtg_info = rtg_metadata(args.eval_variant, rtg_targets, config["max_return"])
    rerank_info = rerank_metadata(args.eval_variant, config)
    unit_types = None
    if rerank_info:
        tasks = set(train.by_task) | {case["task"] for case in protocol["tasks"]}
        unit_types = load_unit_types(args.task_bank, tasks)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    env = TABXRollout(args.tabx_repo, args.task_bank, protocol, train.schema,
                      config["episode_limit"], train.observation_scale)
    metadata = {
        "mode": "evaluation", "eval_variant": args.eval_variant, **asdict(settings), **rtg_info, **rerank_info,
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": file_digest(checkpoint_path),
        "optimizer_step": state["state"]["optimizer_step"],
        "config": config, "schema": list(train.schema), "train_version": train.version, "action_labels": labels,
        "index_version": memory.version, "index_path": str(memory.path.resolve()), "enemy_policy": env.enemy_policy,
        "task_bank_sha256": file_digest(args.task_bank), "eval_protocol_version": digest(protocol),
        "tabx_revision": env.provenance["revision"], "tabx_source": env.provenance,
    }
    if args.eval_baseline_run is not None:
        baseline = json.loads(args.eval_baseline_run.read_text(encoding="utf-8"))
        check_baseline_metadata(baseline, metadata)
    run_dir, logger = start_run(args, config, rank=0, world=1)
    logger.console_logger.info("TABX environment %s at %s, enemy policy %s",
                               env.provenance["environment_module"], env.provenance["revision"], env.enemy_policy)
    if settings.offline_memory:
        logger.console_logger.info("Opening/building DEM index %s", memory.path)
        memory.build(model)
        memory.open()
    write_json(run_dir / "run.json", {**metadata, "arguments": vars(args), "command": sys.argv})
    write_json(run_dir / "eval_protocol.json", protocol)

    step = state["state"]["optimizer_step"]
    summary, latency, retrieval = rollouts(model, memory, config, env, protocol, device,
                                           checkpoint_path, step, run_dir, variant=args.eval_variant,
                                           rtg_targets=rtg_targets, unit_types=unit_types)
    write_json(run_dir / "eval_summary.json", {
        **summary, **rtg_info, **rerank_info, "eval_variant": args.eval_variant, "checkpoint": str(checkpoint_path),
        "enemy_policy": env.enemy_policy,
        "latency": latency, "retrieval": retrieval.scalars(),
    })
    logger.log_stat("eval/win_rate", summary["win_rate"], step)
    logger.console_logger.info("MAICC vs TABX Medium: %d/%d wins (%.2f%%)",
                               summary["wins"], summary["episodes"], 100 * summary["win_rate"])


if __name__ == "__main__":
    main()
