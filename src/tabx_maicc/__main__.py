"""Train or evaluate TABX MAICC: python -m src.tabx_maicc --help."""

import argparse
from datetime import timedelta
from hashlib import sha256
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
from .data import Records, digest, fit_observation_scale
from .evaluate import TABXRollout, load_protocol, rollouts, validate_actions
from .memory import Memory, retrieval_preflight
from .metrics import append_json
from .model import TABXAgent
from .train import run_training


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/algs/MAICC_TABX.yaml"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-records", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-records", type=Path, nargs="+", required=True)
    parser.add_argument("--action-labels", choices=("behavior", "reference"), default="behavior")
    parser.add_argument("--task-bank", type=Path)
    parser.add_argument("--validation-protocol", type=Path)
    parser.add_argument("--tabx-repo", type=Path, default=Path(__file__).resolve().parents[2] / "TABX",
                        help="TABX checkout matching the MAICC gitlink (default: repository TABX submodule)")
    parser.add_argument("--results", type=Path, default=Path("results/tabx_maicc"))
    parser.add_argument("--index-root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--em-updates", type=int, default=0)
    parser.add_argument("--dt-updates", type=int, default=0)
    parser.add_argument("--encoder-checkpoint", type=Path)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--legacy-smoke", action="store_true", help="Evaluate old weights with the corrected pipeline for smoke testing")
    args = parser.parse_args()
    if min(args.em_updates, args.dt_updates, args.seed) < 0:
        parser.error("Training budgets and seed must be nonnegative")
    if not (args.em_updates or args.dt_updates or args.evaluate_checkpoint):
        parser.error("Set --em-updates, --dt-updates or --evaluate-checkpoint")
    if args.legacy_smoke and not args.evaluate_checkpoint:
        parser.error("--legacy-smoke requires --evaluate-checkpoint")
    if args.evaluate_checkpoint and (args.em_updates or args.dt_updates or args.encoder_checkpoint):
        parser.error("--evaluate-checkpoint is an evaluation-only run")
    if args.dt_updates and not (args.em_updates or args.encoder_checkpoint):
        parser.error("DT needs --em-updates or --encoder-checkpoint")
    if args.encoder_checkpoint and (args.em_updates or not args.dt_updates):
        parser.error("--encoder-checkpoint initializes a DT-only training run")
    if (args.dt_updates or args.evaluate_checkpoint) and not (
            args.task_bank and args.validation_protocol):
        parser.error("DT and online evaluation require --task-bank and --validation-protocol")
    return args


def file_digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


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


def main():
    args = arguments()
    device, rank, world = initialize(args.device)
    try:
        experiment(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def experiment(args, device, rank, world):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text()) | yaml.safe_load(args.config.read_text())
    config["seed"] = args.seed
    positive = ("n_embd", "n_layer", "n_head", "hidden_dim", "episode_limit", "batch_episodes",
                "microbatch_episodes", "index_batch_episodes", "validation_interval", "checkpoint_interval",
                "profile_interval", "k", "n_candidates", "lr", "retrieval_preflight_episodes")
    if (any(config[key] <= 0 for key in positive) or config["episode_limit"] > 512
            or config["n_embd"] % config["n_head"] or config["n_candidates"] < config["k"]
            or config["min_return"] >= config["max_return"]
            or config["exclude_query_episode"] not in (None, True, False)
            or (config["dt_microbatch_queries"] is not None and config["dt_microbatch_queries"] <= 0)
            or (config.get("grad_norm_clip") is not None and config["grad_norm_clip"] <= 0)):
        raise ValueError(f"Invalid TABX MAICC configuration: {args.config}")

    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    random.seed(args.seed)
    train = Records(args.train_records, config["episode_limit"], args.action_labels)
    validation = Records(args.validation_records, config["episode_limit"], args.action_labels, schema=train.schema)
    overlap = set(train.records) & set(validation.records)
    if overlap:
        raise ValueError(f"Train and validation splits share original TABX records: {sorted(overlap)[:5]}")
    scaling = [fit_observation_scale(train) if rank == 0 and config["normalize_observations"] else None]
    if world > 1:
        dist.broadcast_object_list(scaling)
    train.observation_scale = validation.observation_scale = scaling[0]
    config["observation_scaling"] = scaling[0]
    model = TABXAgent(config, train.schema).to(device)
    th.manual_seed(args.seed + rank)

    token = [uuid4().hex[:10] if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(token)
    run_dir = (args.results / f"width-{config['n_embd']}_layers-{config['n_layer']}_heads-{config['n_head']}"
               / f"k-{config['k']}" / f"seed-{args.seed}-{token[0]}").resolve()
    logger = Logger(get_logger())
    logger.console_logger.setLevel(logging.INFO)
    protocol, env = None, None
    if args.dt_updates or args.evaluate_checkpoint:
        protocol = load_protocol(args.validation_protocol, train.schema[0], config["episode_limit"])
        if rank == 0:
            # Keep training GPU memory measurements and JAX's allocator independent.
            os.environ.setdefault("JAX_PLATFORMS", "cpu")
            env = TABXRollout(args.tabx_repo, args.task_bank, protocol, train.schema, config["episode_limit"], scaling[0])

    metadata = {
        "semantics_version": 2, "config": config, "schema": train.schema, "train_version": train.version,
        "encoder_data_version": train.encoder_version,
        "validation_version": validation.version, "validation_protocol_version": digest(protocol) if protocol else None,
        "task_bank_sha256": file_digest(args.task_bank) if args.task_bank and rank == 0 else None,
        "reward": {"mode": "shared_team_0", "offline": "reward_team[:,0]", "eval": "TABX.step rewards[0]",
                   "return": "sum of undiscounted team rewards", "timeout": "TABX truncation or runner cap"},
        "action_labels": args.action_labels, "index_version": None,
        "tabx_source": env.provenance if env is not None else None,
    }
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
        logger.console_logger.info("TABX MAICC run directory %s", run_dir)
        if env is not None:
            logger.console_logger.info("TABX environment %s at %s",
                                       env.provenance["environment_module"], env.provenance["revision"])
        if args.tensorboard:
            logger.setup_tb(str(run_dir / "tensorboard"))
        logger.setup_jsonl(run_dir / "curves.jsonl", history=5)
        for kind, split in (("train", train), ("validation", validation)):
            for bucket, counts in split.metadata["buckets"].items():
                for counter, value in counts.items():
                    logger.log_stat(f"data/{kind}/{bucket}/{counter}", value, 0)
        for name, value in {
            "run": {**metadata, "arguments": vars(args), "world_size": world, "command": sys.argv},
            "train_split": train.metadata, "validation_split": validation.metadata,
            "validation_protocol": protocol,
        }.items():
            (run_dir / f"{name}.json").write_text(json.dumps(value, indent=2, default=str) + "\n")

    if args.em_updates:
        run_training(model, train, validation, None, None, None, config, "em", args.em_updates,
                     run_dir / "em", logger, device, rank, world, dict(metadata, stage="em"))
    if not (args.dt_updates or args.evaluate_checkpoint):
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
    if args.evaluate_checkpoint:
        state = load_checkpoint(args.evaluate_checkpoint)
        check_model(state, train.schema, config)
        if state["stage"] != "dt" or state["config"]["k"] != config["k"]:
            raise ValueError("Evaluation requires a matching DT checkpoint")
        if not args.legacy_smoke and (state.get("semantics_version") != 2
                or state["config"]["observation_scaling"] != config["observation_scaling"]
                or state["train_version"] != train.version or
                state["action_labels"] != args.action_labels
                or state["validation_version"] != validation.version
                or state["validation_protocol_version"] != metadata["validation_protocol_version"]
                or (rank == 0 and state["task_bank_sha256"] != metadata["task_bank_sha256"])):
            raise ValueError("Evaluation checkpoint does not match the configured DT or train split")
        model.load_state_dict(state["model"])

    model.eval()
    memory = Memory(model, train, config, args.index_root or args.results / "indices", device)
    if args.evaluate_checkpoint and not args.legacy_smoke and state["index_version"] != memory.version:
        raise ValueError("Checkpoint index version does not match the current frozen encoder or data")
    if rank == 0:
        logger.console_logger.info("Opening/building DEM index %s", memory.path)
        memory.build(model)
    if world > 1:
        dist.barrier()
    memory.open()
    metadata["index_version"] = memory.version
    if args.dt_updates:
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
    encoder_source = args.encoder_checkpoint or (run_dir / "em" / "checkpoints" / f"{args.em_updates:08d}.pt"
                                                if args.em_updates else args.evaluate_checkpoint)
    if rank == 0:
        run_file = run_dir / "run.json"
        run = json.loads(run_file.read_text())
        run.update(config=config, index_version=memory.version, index_path=str(memory.path.resolve()),
                   index_encoder_source=str(encoder_source))
        run_file.write_text(json.dumps(run, indent=2) + "\n")
        append_json(run_dir / "index.jsonl", dict(optimizer_step=0, index_version=memory.version,
                                                candidates=memory.counts(), encoder_source=str(encoder_source)))
        for bucket, values in memory.counts().items():
            logger.log_stat(f"index/{bucket}/valid_candidates", values["candidates"], 0)
    if args.dt_updates:
        run_training(model, train, validation, memory, env, protocol, config, "dt", args.dt_updates,
                     run_dir / "dt", logger, device, rank, world, dict(metadata, stage="dt"))
    if args.evaluate_checkpoint and rank == 0:
        step = state["state"]["optimizer_step"]
        metrics = validate_actions(model, validation, memory, config, device)
        metrics.log(logger, "validation", step)
        summary, latency, retrieval = rollouts(model, memory, config, env, protocol, device,
                                                args.evaluate_checkpoint.resolve(), step, run_dir)
        append_json(run_dir / "validation.jsonl", dict(optimizer_step=step, checkpoint=str(args.evaluate_checkpoint),
                    index_version=memory.version, offline=metrics.scalars(), win_rates=summary, latency=latency,
                    retrieval=retrieval.scalars()))


if __name__ == "__main__":
    main()
