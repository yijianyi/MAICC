"""Train or evaluate TABX MAICC: python -m src.tabx_maicc --help."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch as th
import torch.distributed as dist
import yaml

from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, resolve_spec, reward_identity, validate_reward_identity
from src.utils.logging import Logger, get_logger
from .data import Records, fit_observation_scale
from .evaluate import TABXRollout, load_protocol
from .eval_tools.options import DEFAULTS, add_options
from .h5_records import discover_h5_inputs, file_digest, verify_h5_shard
from .memory import Memory, retrieval_preflight
from .metrics import append_json

# Transformers otherwise imports jax.numpy via its optional image/Flax backend.
# TABX evaluation loads JAX and Flax directly, independently of Transformers.
os.environ.setdefault("USE_FLAX", "0")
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
    parser.add_argument("--em-updates", type=int, default=0, help="Total target EM optimizer steps")
    parser.add_argument("--dt-updates", type=int, default=0, help="Total target DT optimizer steps")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--encoder-checkpoint", type=Path, help="Start DT with a frozen EM checkpoint")
    source.add_argument("--resume-em", type=Path,
                        help="Continue EM to --em-updates, then optionally build the index and start DT")
    source.add_argument("--resume-dt", type=Path, help="Resume a DT checkpoint up to the total --dt-updates")
    source.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument("--tensorboard", action="store_true")
    add_options(parser)
    args = parser.parse_args()
    if args.evaluate_checkpoint:
        if args.em_updates or args.dt_updates:
            parser.error("--evaluate-checkpoint is an evaluation-only run")
        if not (args.task_bank and args.eval_protocol):
            parser.error("Evaluation requires --task-bank and --eval-protocol")
        if any(value is not None for value in (args.config, args.seed, args.action_labels, args.validation_records)):
            parser.error("Evaluation uses checkpoint config, seed and labels and takes no --validation-records")
        if int(os.environ.get("WORLD_SIZE", 1)) != 1:
            parser.error("Run --evaluate-checkpoint in a single process")
    else:
        for key in (*DEFAULTS, "seed_manifest", "resume_eval"):
            if vars(args).pop(key) is not None:
                parser.error("Evaluation options require --evaluate-checkpoint")
        if min(args.em_updates, args.dt_updates) < 0 or (args.seed is not None and args.seed < 0):
            parser.error("Training requires nonnegative update budgets and seed")
        if args.seed is None and not (args.resume_em or args.resume_dt):
            parser.error("Training requires --seed unless resuming EM or DT")
        if args.resume_em and not args.em_updates:
            parser.error("--resume-em requires --em-updates with the total target step")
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
        if args.resume_dt and (args.em_updates or not args.dt_updates):
            parser.error("--resume-dt requires --dt-updates and excludes --em-updates")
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


def checkpoint_reward(checkpoint, source="checkpoint"):
    mode = checkpoint["config"].get("tabx_reward_mode", LEGACY)
    if "tabx_reward" not in checkpoint and mode == LEGACY:
        return reward_identity(LEGACY)
    identity = validate_reward_identity(checkpoint.get("tabx_reward"), mode, source=source)
    if mode == POSITIVE_ALIVE and (checkpoint.get("action_labels") != "behavior"
                                   or checkpoint.get("reward", {}).get("mode") != "shared_team_0"):
        raise ValueError(f"{source}: {mode} requires shared_team_0 behavior data")
    return identity


def check_model(checkpoint, schema, config):
    validate_reward_identity(checkpoint_reward(checkpoint), config.get("tabx_reward_mode", LEGACY),
                             source="checkpoint vs current configuration")
    keys = ("n_embd", "n_head", "n_layer", "hidden_dim", "episode_limit", "min_return", "max_return")
    if tuple(checkpoint["schema"]) != schema or any(checkpoint["config"][key] != config[key] for key in keys):
        raise ValueError("Checkpoint and current data/model/reward schema do not match")


def check_reward_data(config, labels, train, validation=None):
    mode = config.get("tabx_reward_mode", LEGACY)
    spec = resolve_spec(mode)
    for name, records in (("train", train), ("validation", validation)):
        if records is None:
            continue
        validate_reward_identity(records.reward_identity, mode, source=f"{name} records")
        if mode == POSITIVE_ALIVE:
            capped = records.counts.get("capped", 0)
            if capped:
                raise ValueError(f"{name} contains {capped} truncated episodes. "
                                 f"{mode} requires complete trajectories including terminal rewards.")
            if labels != "behavior" or any(r.get("format") != "tabx-hdf5-2" for r in records.records.values()):
                raise ValueError(f"{mode} requires behavior labels and HDF5 v2 records")
            if any(config[key] != spec[key] for key in ("min_return", "max_return")):
                raise ValueError(f"{mode} requires min_return=0 and max_return=2")
            if len(records.bank_hashes) != 1 or None in records.bank_hashes or records.bank_hashes != train.bank_hashes:
                raise ValueError(f"{name} records require a single matching bank_hash")
    return mode


def reward_audit(mode):
    root = DEFAULT_CONFIG.parents[3]

    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            return ""

    pin = git("ls-tree", "HEAD", "--", "TABX").split()
    audit = {
        "maicc_commit": git("rev-parse", "HEAD") or None,
        "tabx_revision": pin[2] if len(pin) == 4 else None,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "spec": resolve_spec(mode),
    }
    if mode == POSITIVE_ALIVE:
        wrapper = Path(__file__).with_name("reward_wrapper.py")
        audit.update(wrapper=str(wrapper.relative_to(root)), wrapper_sha256=file_digest(wrapper),
                     offline_outcome="EPyMARL is_win, post-action elimination and raw HP timeout",
                     online_outcome="Pinned TABX is_win, cached team_dones and four-decimal HP")
    return audit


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


def training_records(args, limit, labels, rank, world, *, config=None):
    verified_h5 = None
    if world > 1:
        preflight = [(None, None)]
        if rank == 0:
            try:
                shards = discover_h5_inputs([*args.train_records, *args.validation_records])
                preflight[0] = ({path: verify_h5_shard(shards[path]) for path in sorted(shards)}, None)
            except Exception as exc:
                preflight[0] = (None, str(exc))
        dist.broadcast_object_list(preflight)
        verified_h5, failure = preflight[0]
        if failure is not None:
            raise ValueError(f"Training HDF5 verification failed: {failure}")

    failure = None
    try:
        train = Records(args.train_records, limit, labels, verified_h5=verified_h5)
        validation = Records(args.validation_records, limit, labels, schema=train.schema, verified_h5=verified_h5)
        validate_reward_identity(validation.reward_identity, train.reward_identity["mode"],
                                 source="train vs validation")
        if config is not None:
            check_reward_data(config, labels, train, validation)
        overlap = set(train.records) & set(validation.records)
        if overlap:
            raise ValueError(f"Train and validation splits share original TABX records: {sorted(overlap)[:5]}")
        overlap = train.episode_keys & validation.episode_keys
        if overlap:
            raise ValueError(f"Train and validation splits share original TABX episodes: {sorted(overlap)[:5]}")
    except Exception as exc:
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


def resume_settings(checkpoint, stage, target, overrides, seed, action_labels):
    flag = f"--resume-{stage}"
    required = {"action_labels", "schema", "train_version", "validation_version"}
    mappings = ("model", "optimizer", "scaler", "state", "config")
    if (not isinstance(checkpoint, dict) or checkpoint.get("semantics_version") != 2
            or checkpoint.get("stage") != stage or not required <= checkpoint.keys()
            or any(not isinstance(checkpoint.get(key), dict) for key in mappings)
            or not checkpoint["optimizer"].get("state") or not checkpoint["optimizer"].get("param_groups")):
        raise ValueError(f"{flag} requires a complete {stage.upper()} training checkpoint with optimizer, scaler and state")
    if stage == "dt" and not checkpoint.get("index_version"):
        raise ValueError("--resume-dt requires a saved DEM index version")
    if stage == "em" and checkpoint.get("index_version") is not None:
        raise ValueError("--resume-em requires an EM checkpoint without a DEM index")

    state = checkpoint["state"]
    step, attempts = state.get("optimizer_step"), state.get("attempted_updates")
    if type(step) is not int or type(attempts) is not int or not 0 < step <= attempts:
        raise ValueError(f"{flag} requires valid optimizer_step and attempted_updates counters")
    if target <= step:
        raise ValueError(f"--{stage}-updates must exceed the checkpoint's completed step {step}")
    labels, saved = checkpoint["action_labels"], checkpoint["config"]
    if seed not in (None, saved["seed"]) or action_labels not in (None, labels):
        raise ValueError(f"{flag} requires the checkpoint's seed and action labels")
    adjustable = {"microbatch_episodes", "dt_microbatch_queries", "validation_interval"}
    changed = sorted(key for key, value in overrides.items()
                     if key not in adjustable and (key not in saved or value != saved[key]))
    if changed:
        raise ValueError(f"{flag} cannot change these settings: {', '.join(changed)}")
    return saved | overrides, labels, step


def train_offline(args, device, rank, world):
    config_path = args.config or DEFAULT_CONFIG
    overrides = yaml.safe_load(args.config.read_text()) if args.config else {}
    em_path = getattr(args, "resume_em", None)
    resume_path = em_path or args.resume_dt
    resume = None
    start_step = 0
    if resume_path is None:
        config = yaml.safe_load(DEFAULT_CONFIG.read_text()) | overrides
        config["seed"] = args.seed
        labels = args.action_labels or "behavior"
    else:
        resume = load_checkpoint(resume_path)
        resume_stage = "em" if em_path else "dt"
        target = args.em_updates if em_path else args.dt_updates
        config, labels, start_step = resume_settings(
            resume, resume_stage, target, overrides, args.seed, args.action_labels)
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
    train, validation = training_records(args, config["episode_limit"], labels, rank, world, config=config)
    mode = train.reward_identity["mode"]
    encoder_state = None
    if args.encoder_checkpoint:
        encoder_state = load_checkpoint(args.encoder_checkpoint)
        check_model(encoder_state, train.schema, config)
        if (encoder_state.get("semantics_version") != 2 or encoder_state["stage"] != "em"
                or encoder_state["encoder_data_version"] != train.encoder_version):
            raise ValueError("Train a corrected encoder with the same behavior data")
    if resume is None:
        scaling = [fit_observation_scale(train) if rank == 0 and config["normalize_observations"] else None]
        if world > 1:
            dist.broadcast_object_list(scaling)
        config["observation_scaling"] = scaling[0]
        if encoder_state is not None and encoder_state["config"]["observation_scaling"] != scaling[0]:
            raise ValueError("Encoder observation scales do not match the training records")
    else:
        check_model(resume, train.schema, config)
        if (resume["train_version"] != train.version or resume["validation_version"] != validation.version
                or (em_path and resume.get("encoder_data_version") != train.encoder_version)):
            raise ValueError(f"--resume-{resume_stage} requires the checkpoint's training and validation records")
    train.observation_scale = validation.observation_scale = config["observation_scaling"]
    model = TABXAgent(config, train.schema).to(device)
    if resume is not None:
        model.load_state_dict(resume["model"])
    th.manual_seed(seed + rank)

    run_dir, logger = start_run(args, config, rank, world)
    metadata = {
        "semantics_version": 2, "config": config, "schema": train.schema, "train_version": train.version,
        "encoder_data_version": train.encoder_version, "validation_version": validation.version,
        "tabx_reward": train.reward_identity, "reward_audit": reward_audit(mode),
        "reward": {"mode": "shared_team_0",
                   "offline": "transitions/reward[:,0]" if mode == POSITIVE_ALIVE else "reward_team[:,0]",
                   "return": "sum of undiscounted team rewards"},
        "action_labels": labels, "index_version": None,
    }
    run = {**metadata, "mode": "train", "arguments": vars(args), "world_size": world, "command": sys.argv}
    if rank == 0:
        if resume is not None:
            run.update(resume_checkpoint=str(resume_path.resolve()), resume_stage=resume_stage,
                       resumed_optimizer_step=start_step)
            logger.console_logger.info("Resuming %s at optimizer_step=%d/%d", resume_stage.upper(), start_step, target)
        for kind, split in (("train", train), ("validation", validation)):
            for bucket, counts in split.metadata["buckets"].items():
                for counter, value in counts.items():
                    logger.log_stat(f"data/{kind}/{bucket}/{counter}", value, 0)
            write_json(run_dir / f"{kind}_split.json", split.metadata)
        write_json(run_dir / "run.json", run)

    em_checkpoint = None
    if args.em_updates:
        em_checkpoint = run_training(model, train, validation, None, config, "em", args.em_updates,
                                     run_dir / "em", logger, device, rank, world, dict(metadata, stage="em"),
                                     resume=resume)
        # Only the trained model crosses the EM/DT boundary. DT needs a fresh
        # optimizer, sampling stream, retrieval preflight and index provenance.
        resume, start_step = None, 0
    if not args.dt_updates:
        if rank == 0:
            logger.jsonl.close()
        return

    if encoder_state is not None:
        encoder = {key: value for key, value in encoder_state["model"].items() if not key.startswith("DT")}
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
        logger.jsonl.close()


def evaluate_checkpoint(args, device):
    from importlib.metadata import PackageNotFoundError, version
    from time import perf_counter

    import faiss

    from .eval_tools.inputs import EvalMemory, EvalRecords, read_eval_checkpoint, training_revision
    from .eval_tools.options import options
    from .eval_tools.protocol import read, verify_manifest
    from .eval_tools.scheduler import run_evaluation
    from .eval_tools.trace import parameters
    from .eval_tools.writer import Writer

    start = perf_counter()
    checkpoint = args.evaluate_checkpoint.resolve()
    state, mode, run, training = read_eval_checkpoint(checkpoint, load_checkpoint)
    config, labels = state["config"], state["action_labels"]
    train = EvalRecords(args.train_records, config, labels, mode)
    data_seconds = perf_counter() - start
    if tuple(state["schema"]) != train.schema:
        raise ValueError("Invalid evaluation schema")
    split = run / "train_split.json" if run else None
    ordered = bool(split and split.is_file())
    if ordered and read(split)["episodes"] != train.metadata["episodes"]:
        raise ValueError(f"Training episode order differs from {split}")
    protocol = load_protocol(args.eval_protocol)
    manifest = verify_manifest(run, protocol, getattr(args, "seed_manifest", None))
    opts = dict(options(args, protocol), seed_mode=manifest["seed_mode"])
    model = TABXAgent(config, train.schema).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    env = TABXRollout(args.tabx_repo, args.task_bank, protocol, train.schema,
                      config["episode_limit"], train.observation_scale, reward_mode=mode)
    resume = getattr(args, "resume_eval", None)
    root = (resume or args.results).resolve()
    if not resume and root.is_dir() and any(root.iterdir()) and not (
            getattr(args, "seed_manifest", None) and args.seed_manifest.resolve() == root / "seed_manifest.json"
            and args.eval_protocol.resolve() == root / "protocol.json" and not (root / "eval_inputs.json").exists()):
        root = root / f"eval-{uuid4().hex[:10]}"
    args.results = root
    index_root = args.index_root or state.get("index_root") or training.get("index_root") or root / "indices"
    saved = (state.get("index_version") or training.get("index_version")) if ordered else None
    memory = EvalMemory(train, config, device, index_root, saved, root / "cache/index")
    step = state["state"]["optimizer_step"]
    keys = ("n_embd", "n_layer", "n_head", "hidden_dim", "episode_limit", "k", "seed", "min_return",
            "max_return", "return_weight", "individual_return_weight", "n_candidates", "max_similarity",
            "observation_scaling", "normalize_observations", "tabx_reward_mode", "amp", "dropout")
    inputs = dict(checkpoint=str(checkpoint), optimizer_step=step, config={k: config[k] for k in keys if k in config},
                  schema=list(train.schema), action_labels=labels, task_bank=str(args.task_bank.resolve()),
                  tabx_revision=env.provenance["revision"], enemy_policy=env.enemy_policy, device=str(device),
                  eval_options=opts, parameters=parameters(env), protocol=protocol, seed_manifest=manifest,
                  tabx_reward={"mode": mode}, reward_spec=resolve_spec(mode), index_source=memory.index_source,
                  index_path=str(memory.path), index_width=memory.width, candidates=int(train.steps.sum()),
                  training_episodes=len(train.episodes), train_split=str(split) if ordered else None,
                  train_records=[str(p.resolve()) for p in args.train_records])
    snapshot = dict(inputs, episodes=train.metadata["episodes"], records=train.records)
    snapshot = json.loads(json.dumps(snapshot, allow_nan=False))
    if resume:
        prior = read(root / "eval_inputs.json")
        mismatch = sorted(k for k in prior.keys() | snapshot.keys() if prior.get(k) != snapshot.get(k))
        if mismatch:
            raise ValueError(f"Resume inputs differ: {mismatch}")
        for name, frozen in (("protocol", protocol), ("seed_manifest", manifest)):
            if read(root / f"{name}.json") != frozen:
                raise ValueError(f"Resume mismatch in {name}")
        run_dir = (root / read(root / "progress.json")["directory"]).resolve()
        if not run_dir.is_relative_to(root) or not run_dir.is_dir():
            raise ValueError("Invalid resume directory")
        logger = Logger(get_logger())
        logger.console_logger.setLevel(logging.INFO)
        logger.setup_jsonl(run_dir / "curves.jsonl", history=5)
    else:
        run_dir, logger = start_run(args, config, rank=0, world=1)
        write_json(root / "eval_inputs.json", snapshot)
        write_json(root / "source_columns.json", [list(map(int, ep.columns)) for ep in train.episodes])
        write_json(root / "protocol.json", protocol)
        write_json(root / "seed_manifest.json", manifest)
    print("评估目录", root, flush=True)
    libraries = {}
    for name in ("torch", "numpy", "jax", "jaxlib", "flax", "chex", "faiss-cpu", "faiss-gpu", "h5py"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            pass
    libraries["faiss"] = faiss.__version__
    metadata = dict(inputs, mode="evaluation", tabx_source=env.provenance,
                    eval_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                    training_run=str(run) if run else None,
                    libraries=libraries, python=sys.version, precision=str(next(model.parameters()).dtype),
                    prng=str(env.jax.config.jax_default_prng_impl) if hasattr(env, "jax") else None,
                    wrapper="src/tabx_maicc/reward_wrapper.py" if mode == POSITIVE_ALIVE else None,
                    outcome="Pinned TABX is_win including timeout", arguments=vars(args), command=sys.argv)
    metadata.update(training_revision(training, state))
    try:
        with Writer(run_dir, protocol, opts, root, bool(resume)) as writer:
            if resume and (run_dir / "run.json").exists():
                previous = read(run_dir / "run.json")
                append_json(run_dir / "prior_runs.jsonl", previous)
            write_json(run_dir / "run.json", metadata)
            write_json(run_dir / "eval_protocol.json", protocol)
            if memory.index_source == "cache":
                memory.build(model)
            memory.open()
            startup = perf_counter() - start
            summary, latency, retrieval = run_evaluation(model, memory, config, env, protocol, opts, writer,
                                                         device, checkpoint, step)
            latency["performance"].update(startup_seconds=startup, data_seconds=data_seconds,
                                          total_seconds=perf_counter()-start)
            write_json(run_dir / "eval_summary.json", {
                **summary, "checkpoint": str(checkpoint), "enemy_policy": env.enemy_policy,
                "tabx_reward": inputs["tabx_reward"], "reward_spec": inputs["reward_spec"],
                "eval_options": opts, "latency": latency, "retrieval": retrieval.scalars(),
            })
            logger.log_stat("eval/win_rate", summary["win_rate"], step)
            from .eval_tools.report import report
            report(root, protocol)
            writer.progress([], "complete")
    finally:
        logger.jsonl.close()


if __name__ == "__main__":
    main()
