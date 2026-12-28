"""DT-only mixed updates with global per-source, per-agent normalization."""

from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.functional import cross_entropy
from torch.nn.parallel import DistributedDataParallel

from ..memory import Query, decision_batch
from ..metrics import Metrics
from ..train import draw_update, dt_work
from .context import live_batch


def set_dagger_train_mode(model):
    model.eval()
    for name, module in model.named_children():
        if name.startswith("DT"):
            module.train()


def reduce_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def slot_weights(counts):
    # Mean over nonempty slots, restoring the original ten-slot loss scale separately.
    return counts.shape[-1] / ((counts > 0).sum(1, keepdim=True).clamp_min(1) * counts.clamp_min(1))


class Trainer:
    def __init__(self, model, memory, cfg, rank, world):
        self.model = model
        self.memory = memory
        self.cfg = cfg
        self.rank, self.world = rank, world
        self.device = memory.device
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("DT"))
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=cfg["finetune_lr"])
        ids = [self.device.index] if self.device.type == "cuda" else None
        self.wrapped = (
            DistributedDataParallel(model, device_ids=ids, broadcast_buffers=False) if world > 1 else model
        )
        self.amp = memory.config["amp"] and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        seed = memory.config["seed"]
        self.offline = np.random.default_rng(seed)
        self.live = np.random.default_rng([seed, rank, 1])

    def sampling(self):
        return {"offline": self.offline.bit_generator.state, "live": self.live.bit_generator.state}

    def update(self, dataset, attempt):
        set_dagger_train_mode(self.model)
        memory = self.memory
        config, cfg = memory.config, self.cfg
        batch = config["batch_episodes"]
        train = memory.records
        # Identical offline RNG on all ranks. Local DAgger draws use separate generators.
        task, sample, steps = draw_update(train, self.offline, batch, 10)
        episodes = [
            (s, train.load(s), attempt * batch + i) for i, s in enumerate(sample) if i % self.world == self.rank
        ]
        episodes.sort(key=lambda x: x[1].length)
        metrics = Metrics()
        offline = dt_work(self.model, episodes, steps, memory, config, metrics, None)
        weight = cfg["dagger_loss_weight"]
        live = (
            [dataset.sample(self.live) for _ in range(self.rank, cfg["dagger_queries_per_update"], self.world)]
            if weight
            else []
        )
        chunk = cfg["dagger_microbatch_queries"]
        jobs = [(0, (queries, keys), slots) for queries, keys, slots in offline if weight < 1]
        for i in range(0, len(live), chunk):
            part = live[i : i + chunk]
            jobs.append((1, part, [q.agent for q, _, _ in part]))
        counts = reduce_sum(
            torch.tensor(
                np.stack(
                    [
                        np.bincount([s for kind, _, group in jobs if kind == k for s in group], minlength=10)
                        for k in range(2)
                    ]
                ),
                device=self.device,
            )
        )
        if (weight < 1 and not counts[0].any()) or (weight and not counts[1].any()):
            return None
        factors = slot_weights(counts)
        totals = torch.zeros(2, device=self.device)
        self.optimizer.zero_grad(set_to_none=True)
        if not jobs:
            # With offline-only updates a rank can have no valid slots. Still join DDP backward.
            ep = episodes[0][1]
            t, a = map(int, np.argwhere(ep.alive)[0])
            jobs = [(0, ([Query(ep, a, t)], []), [])]
        for i, (kind, job, slots) in enumerate(jobs):
            if kind:
                queries, args = live_batch(job, config, self.device)
            else:
                queries, keys = job
                contexts = memory.retrieve(queries, keys, metrics) if slots else [[]]
                args, _, _ = decision_batch(queries, contexts, config, self.device)
            labels = torch.tensor([q.trajectory.labels[q.t, q.agent] for q in queries], device=self.device)
            sync = self.world == 1 or i == len(jobs) - 1
            with nullcontext() if sync else self.wrapped.no_sync():
                with torch.autocast(self.device.type, enabled=self.amp):
                    logits = self.wrapped("dt", *args)
                values = cross_entropy(
                    logits.float(), labels, label_smoothing=cfg["label_smoothing"], reduction="none"
                )
                loss = (values * factors[kind, slots]).sum() if slots else values.sum() * 0
                totals[kind] += loss.detach()
                self.scaler.scale(loss * self.world * (weight if kind else 1 - weight)).backward()
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params, config.get("grad_norm_clip") or float("inf"))
        totals = reduce_sum(totals)
        if reduce_sum((~(norm.isfinite() & totals.isfinite().all())).int()).item():
            if self.amp:
                self.scaler.update(new_scale=self.scaler.get_scale() * 0.5)
            return None
        self.scaler.step(self.optimizer)
        self.scaler.update()
        off, dag = totals.tolist()
        return {
            "offline_loss": off,
            "dagger_loss": dag,
            "total_loss": (1 - weight) * off + weight * dag,
            "slot_counts": counts.tolist(),
            "grad_norm": norm.item(),
            "offline_task": task,
        }
