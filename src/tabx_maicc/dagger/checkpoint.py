"""Read an existing DT/index and publish eval-compatible fine-tuning checkpoints."""

import numpy as np
import torch
import torch.distributed as dist

from src.tabx_reward.spec import POSITIVE_ALIVE

from ..__main__ import check_model, check_reward_data, load_checkpoint, reward_audit
from ..memory import Memory
from ..model import TABXAgent
from ..train import checkpoint, torch_rng_by_rank
from .config import save


def load_base_checkpoint(base, train, validation, index_root, device):
    cfg = base["config"]
    if base.get("stage") != "dt" or base.get("semantics_version") != 2 or not base.get("index_version"):
        raise ValueError("Expected a semantics v2 DT checkpoint with a frozen index")
    check_model(base, train.schema, cfg)
    if check_reward_data(cfg, base["action_labels"], train, validation) != POSITIVE_ALIVE:
        raise ValueError("DAgger requires positive_alive_v1")
    for key, value in (
        ("train_version", train.version),
        ("validation_version", validation.version),
        ("encoder_data_version", train.encoder_version),
    ):
        if base[key] != value:
            raise ValueError(f"Base checkpoint mismatch: {key}")
    scale = cfg["observation_scaling"]
    if cfg["normalize_observations"] and scale is None:
        raise ValueError("Missing observation scale")
    if scale is not None:
        values = np.asarray(scale["scale"])
        if values.shape != (378,) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid observation scale")
    train.observation_scale = validation.observation_scale = scale
    model = TABXAgent(cfg, train.schema).to(device)
    model.load_state_dict(base["model"], strict=True)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("DT"))
    model.eval()
    memory = Memory(model, train, cfg, index_root, device)
    if memory.version != base["index_version"] or not memory.path.is_dir():
        raise ValueError(f"Missing or mismatched frozen index: {memory.path}")
    memory.open()
    return model, memory


def metadata(base, args, cfg):
    result = {
        k: base[k]
        for k in (
            "stage",
            "semantics_version",
            "schema",
            "train_version",
            "validation_version",
            "encoder_data_version",
            "index_version",
            "action_labels",
            "tabx_reward",
            "reward",
        )
    }
    result.update(
        config=dict(base["config"], lr=cfg["finetune_lr"]),
        index_root=args.index_root,
        reward_audit=reward_audit(POSITIVE_ALIVE),
        base_checkpoint=args.base_dt,
        base_commit=base.get("reward_audit", {}).get("maicc_commit"),
    )
    return result


def gather(value, world):
    if world == 1:
        return [value]
    results = [None] * world
    dist.all_gather_object(results, value)
    return results


def publish(root, trainer, meta, progress, coaches):
    rng = torch_rng_by_rank(trainer.device, trainer.world)
    samples = gather(trainer.sampling(), trainer.world)
    if trainer.rank:
        return
    cfg = trainer.cfg
    dagger = dict(
        progress,
        enabled=True,
        label_source="high_coach" if cfg["dagger_loss_weight"] else "behavior",
        sampling_state=samples,
        learning_rate=cfg["finetune_lr"],
        loss_weight=cfg["dagger_loss_weight"],
        rounds=cfg["rounds"],
        updates_per_round=cfg["updates_per_round"],
        coach_registry=coaches,
        options=cfg,
    )
    step = progress["base_optimizer_step"] + progress["dagger_step"]
    dagger["checkpoint"] = f"dt/checkpoints/{step:08d}.pt"
    state = {
        "optimizer_step": step,
        "attempted_updates": progress["attempts"],
        "abnormal_updates": progress["attempts"] - progress["dagger_step"],
    }
    path = checkpoint(
        trainer.model,
        trainer.optimizer,
        trainer.scaler,
        state,
        root / "dt",
        dict(meta, torch_rng_by_rank=rng, dagger=dagger),
    )
    progress["checkpoint"] = str(path.relative_to(root))
    save(root / "dagger_state.json", progress)


def restore(root, trainer, base, progress, coaches):
    path = progress.get("checkpoint")
    if not path:
        if progress["dagger_step"]:
            raise ValueError("Missing resume checkpoint")
        return
    saved = load_checkpoint(root / path)
    d = saved["dagger"]
    if (
        d["coach_registry"] != coaches
        or d["options"] != trainer.cfg
        or d["base_optimizer_step"] != base["state"]["optimizer_step"]
        or d["dagger_step"] != progress["dagger_step"]
        or d["attempts"] != progress["attempts"]
        or saved["state"]["optimizer_step"] != d["base_optimizer_step"] + d["dagger_step"]
        or len(d["sampling_state"]) != trainer.world
        or len(saved["torch_rng_by_rank"]) != trainer.world
    ):
        raise ValueError("Incompatible DAgger resume state")
    for field in (
        "index_version",
        "train_version",
        "validation_version",
        "encoder_data_version",
        "tabx_reward",
    ):
        if saved[field] != base[field]:
            raise ValueError(f"Resume differs from base: {field}")
    for name, p in base["model"].items():
        if not name.startswith("DT") and not torch.equal(p, saved["model"][name]):
            raise ValueError(f"Frozen parameter differs: {name}")
    trainer.model.load_state_dict(saved["model"], strict=True)
    trainer.optimizer.load_state_dict(saved["optimizer"])
    trainer.scaler.load_state_dict(saved["scaler"])
    streams = d["sampling_state"][trainer.rank]
    trainer.offline.bit_generator.state = streams["offline"]
    trainer.live.bit_generator.state = streams["live"]
    rng = saved["torch_rng_by_rank"][trainer.rank]
    torch.set_rng_state(rng["cpu"])
    if trainer.device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], trainer.device)
