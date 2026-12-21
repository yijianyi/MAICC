"""Optimizer-step training loop for the TABX MAICC experiment."""

from collections import Counter
from contextlib import nullcontext
import numpy as np
import torch as th
import torch.distributed as dist
from torch.nn.functional import cross_entropy

from .data import BUCKETS, buckets, collate
from .memory import Query, decision_batch
from .metrics import Metrics, UpdateProfile, append_json
from .model import EM_TERMS


def temporal_counts(episodes):
    result = np.zeros((3, max(ep.length for ep in episodes)), dtype=np.int64)
    for ep in episodes:
        result[0, :ep.length] += ep.alive.sum(axis=1)
        result[1, :ep.length] += 1
        result[2, 1:ep.length] += (ep.alive[1:] & ep.alive[:-1]).sum(axis=1)
    alive, transition, adjacent = result
    return np.stack((alive, transition, adjacent, alive, adjacent, alive, alive, alive))


def record_em(metrics, numerator, denominator, names):
    for i, name in enumerate(BUCKETS):
        selection = slice(i * 128, (i + 1) * 128)
        for key, total, count in zip(names, numerator[:, selection].sum(axis=1),
                                     denominator[:, selection].sum(axis=1)):
            if count:
                metrics.add(f"{name}/{key}", total, count)
                metrics.add(key, total, count)


def record_tokens(metrics, module, length, tokens, valid):
    for i, name in enumerate(BUCKETS):
        select = buckets(length) == i
        if select.any():
            metrics.add(f"tokens/{module}/{name}/input", np.broadcast_to(tokens, select.shape)[select].sum())
            metrics.add(f"tokens/{module}/{name}/valid", np.asarray(valid)[select].sum())


@th.inference_mode()
def validate_em(model, records, device):
    metrics = Metrics()
    model.eval()
    for i in range(len(records.episodes)):
        ep = records.load(i)
        counts = temporal_counts([ep])[[0, 0, 0, 0]]
        result = model("em", *collate([ep], device), True).cpu().numpy()
        record_em(metrics, result, counts, ("CEM_action_nll", "CEM_action_accuracy",
                                            "DEM_action_nll", "DEM_action_accuracy"))
    return metrics


def validate_actions(model, records, memory, config, device):
    result = Metrics()
    model.eval()
    with th.inference_mode():
        for i, row in enumerate(records.episodes):
            ep = records.load(i)
            keys, _ = memory.encode_episodes(model, [ep])
            for t in range(row.length):
                agents = np.flatnonzero(ep.alive[t])
                if not len(agents):
                    continue
                queries = [Query(ep, int(agent), t) for agent in agents]
                contexts = memory.retrieve(queries, keys[0, t, agents], result)
                target = th.as_tensor(ep.labels[t, agents], device=device)
                prefix = BUCKETS[t // 128]
                for ablated in (False, True):
                    args, _, _ = decision_batch(queries, contexts, config, device, no_context=ablated)
                    logits = model("dt", *args)
                    scope = f"{prefix}/{'no_context' if ablated else 'with_context'}"
                    result.add(scope + "/action_nll", cross_entropy(logits, target, reduction="sum"), len(agents))
                    result.add(scope + "/action_accuracy", (logits.argmax(-1) == target).sum(), len(agents))
                result.add(prefix + "/actions", len(agents))
    return result


def checkpoint(model, optimizer, scaler, state, directory, metadata):
    path = directory / "checkpoints" / f"{state['optimizer_step']:08d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    th.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict(), "state": state, **metadata}, temporary)
    temporary.replace(path)
    return path


def torch_rng_by_rank(device, world):
    # Dropout uses a different generator on each DDP worker.
    local = {"cpu": th.get_rng_state()}
    if device.type == "cuda":
        local["cuda"] = th.cuda.get_rng_state(device)
    if world == 1:
        return [local]
    states = [None] * world
    dist.all_gather_object(states, local)
    return states


def restore_torch_rng(resume, device, rank, world, logger):
    states = resume.get("torch_rng_by_rank")
    if not states or len(states) != world or ("cuda" in states[rank]) != (device.type == "cuda"):
        if rank == 0:
            logger.console_logger.warning(
                "No matching per-rank Torch RNG state in checkpoint. Using seeded generators, "
                "so dropout may differ from an uninterrupted run.")
        return
    th.set_rng_state(states[rank]["cpu"])
    if device.type == "cuda":
        th.cuda.set_rng_state(states[rank]["cuda"], device)


def draw_update(train, rng, size, n_agents):
    task = rng.choice(sorted(train.by_task)).item()
    pool = train.by_task[task]
    sample = rng.choice(pool, size, replace=len(pool) < size).tolist()
    length = max(train.episodes[i].length for i in sample)
    return task, sample, rng.integers(length, size=n_agents).tolist()


def sample_update(train, rng, size, n_agents, rank, world):
    plan = [draw_update(train, rng, size, n_agents) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(plan)
    return plan[0]


def dt_work(model, episodes, steps, memory, config, metrics, profile):
    batch_size = config["microbatch_episodes"]
    chunk = config.get("dt_microbatch_queries") or batch_size * model.n_agents
    jobs = []
    for start in range(0, len(episodes), batch_size):
        micro = episodes[start:start + batch_size]
        selected = []
        for i, (source, ep, occurrence) in enumerate(micro):
            for agent, slot in enumerate(ep.slots):
                t = steps[slot]
                if t < ep.length and ep.alive[t, agent]:
                    seed = np.random.SeedSequence([config["seed"], occurrence, slot])
                    selected.append((i, slot, Query(ep, agent, t, source, seed)))
        if selected:
            batch = [ep for _, ep, _ in micro]
            with profile.measure("retrieval_dem") if profile and start + batch_size >= len(episodes) else nullcontext():
                encoded, _ = memory.encode_episodes(model, batch)
            lengths = np.array([ep.length for ep in batch])
            record_tokens(metrics, "retrieval_dem", lengths,
                          lengths.max() * max(ep.alive.shape[1] for ep in batch) * 3,
                          [ep.alive.sum() * 3 for ep in batch])
            for begin in range(0, len(selected), chunk):
                items = selected[begin:begin + chunk]
                jobs.append(([q for _, _, q in items], [encoded[i, q.t, q.agent] for i, _, q in items],
                             [slot for _, slot, _ in items]))
    return jobs


def run_training(model, train, validation, memory, config, stage, updates,
                 run_dir, logger, device, rank, world, metadata, *, resume=None):
    stage_name = stage
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=False)
    model.train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("DT") == (stage == "dt"))
    wrapped = (th.nn.parallel.DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False) if world > 1 else model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = th.optim.Adam(params, lr=config["lr"])
    amp = device.type == "cuda" and config["amp"]
    scaler = th.amp.GradScaler("cuda", enabled=amp)
    batch_size = config["batch_episodes"]
    micro_size = config["microbatch_episodes"]
    if batch_size % world:
        raise ValueError(f"batch_episodes={batch_size} must divide across {world} ranks")
    local = batch_size // world
    sampler = np.random.default_rng(config["seed"])
    task_draws = Counter()
    task_duplicates = Counter()
    state = dict(optimizer_step=0, attempted_updates=0, training_episodes=0, valid_transitions=0,
                 abnormal_updates=0, empty_dt_updates=0)
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        state.update(resume["state"])
        restore_torch_rng(resume, device, rank, world, logger)
        if rank == 0 and "sampling" in resume:
            sampling = resume["sampling"]
            sampler.bit_generator.state = sampling["rng"]
            task_draws.update(sampling["task_draws"])
            task_duplicates.update(sampling["task_duplicates"])
        elif rank == 0:
            # Replay draws, including skipped attempts, without loading any episodes.
            for _ in range(state["attempted_updates"]):
                task, sample, _ = draw_update(train, sampler, batch_size, model.n_agents)
                task_draws[task] += len(sample)
                task_duplicates[task] += len(sample) - len(set(sample))
    first_attempt = state["attempted_updates"] + 1
    consecutive_skips = 0
    final_checkpoint = None
    while state["optimizer_step"] < updates:
        state["attempted_updates"] += 1
        profile = UpdateProfile(device)
        task, sample, steps = sample_update(train, sampler, batch_size, model.n_agents, rank, world)
        repeated = len(sample) - len(set(sample))
        task_draws[task] += len(sample)
        task_duplicates[task] += repeated
        start = rank * local
        draw_base = state["attempted_updates"] * batch_size + start
        episodes = [(source, train.load(source), draw_base + i)
                    for i, source in enumerate(sample[start:start + local])]
        episodes.sort(key=lambda pair: pair[1].length)
        metrics = Metrics()
        sample_profile = (state["attempted_updates"] - 1) % config["profile_interval"] == 0
        counts = temporal_counts([ep for _, ep, _ in episodes])
        if stage == "dt":
            jobs = dt_work(model, episodes, steps, memory, config, metrics, profile if sample_profile else None)
            slots = [slot for _, _, group in jobs for slot in group]
            denominator = th.as_tensor(np.bincount(slots, minlength=model.n_agents), device=device)
        else:
            denominator = th.as_tensor(counts.sum(axis=1), device=device)
            jobs = [[ep for _, ep, _ in episodes[i:i + micro_size]] for i in range(0, local, micro_size)]
        if world > 1:
            dist.all_reduce(denominator)
        empty_dt = stage == "dt" and not bool(denominator.any())
        denominator = denominator.clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        finite = th.ones((), dtype=th.bool, device=device)
        if stage == "dt" and not jobs:
            # DDP still needs one forward/backward on ranks with no valid labels.
            ep = episodes[0][1]
            t, agent = map(int, np.argwhere(ep.alive)[0])
            jobs = [([Query(ep, agent, t)], [], [])]
        for i, job in enumerate(jobs):
            last = i + 1 == len(jobs)
            model.profile = profile if sample_profile and last else None
            with wrapped.no_sync() if world > 1 and not last else nullcontext():
                if stage == "em":
                    with th.autocast(device.type, enabled=amp):
                        values = wrapped(stage, *collate(job, device))
                    active = [0, 1, 2, 5, 6, 7]
                    loss = (values.sum(dim=1)[active] / denominator[active]).sum() * world
                    record_em(metrics, values.detach().cpu().numpy(), temporal_counts(job), EM_TERMS)
                    times = np.array([ep.length for ep in job])
                    agents = max(ep.alive.shape[1] for ep in job)
                    valid_steps = np.array([ep.alive.sum() for ep in job])
                    record_tokens(metrics, "cem", times, times.max() * (2 * agents + 1), 2 * valid_steps + times)
                    record_tokens(metrics, "dem", times, times.max() * agents * 3, 3 * valid_steps)
                else:
                    queries, keys, slots = job
                    contexts = memory.retrieve(queries, keys, metrics) if slots else [[]]
                    inputs, tokens, valid = decision_batch(queries, contexts, config, device)
                    target = th.tensor([q.trajectory.labels[q.t, q.agent] for q in queries], device=device)
                    with th.autocast(device.type, enabled=amp):
                        logits = wrapped(stage, *inputs)
                    values = cross_entropy(logits, target, label_smoothing=0.1, reduction="none")
                    loss = (values / denominator[slots]).sum() * world if slots else values.sum() * 0
                    if slots:
                        times = np.array([q.t + 1 for q in queries])
                        record_tokens(metrics, "dt", times, tokens, valid)
                        metrics.add("DT_slot_sum_loss", loss.detach().item() / world)
                        values = values.detach().cpu().numpy()
                        metrics.add("DT_action_loss", values.sum(), len(queries))
                        metrics.add("supervised_actions", len(queries))
                        for i, name in enumerate(BUCKETS):
                            selected = buckets(times) == i
                            metrics.add(f"{name}/supervised_actions", selected.sum())
                            if selected.any():
                                metrics.add(f"{name}/DT_action_loss", values[selected].sum(), selected.sum())
                finite &= loss.detach().isfinite()
                scaler.scale(loss).backward()
            model.profile = None

        scaler.unscale_(optimizer)
        clip = config.get("grad_norm_clip")
        grad_norm = th.nn.utils.clip_grad_norm_(params, clip if clip is not None else float("inf"))
        abnormal = (~(finite & grad_norm.isfinite())).to(th.int32)
        if world > 1:
            dist.all_reduce(abnormal, op=dist.ReduceOp.MAX)
        bad = bool(abnormal.item())
        skipped = bad or empty_dt
        if bad:
            consecutive_skips += 1
            state["abnormal_updates"] += 1
            if amp:
                scaler.update(new_scale=scaler.get_scale() * 0.5)
        elif empty_dt:
            consecutive_skips = 0
            state["empty_dt_updates"] += 1
            scaler.update()
        else:
            consecutive_skips = 0
            scaler.step(optimizer)
            scaler.update()
            state["optimizer_step"] += 1

        profile_data = profile.finish()
        devices = [profile_data]
        if world > 1:
            devices = [None] * world
            dist.all_gather_object(devices, profile_data)
        for i, name in enumerate(BUCKETS):
            if stage == "dt":
                metrics.add(f"{name}/supervised_actions", 0)
            metrics.add(f"{name}/valid_transitions", counts[1, i * 128:(i + 1) * 128].sum())
            metrics.add(f"{name}/available_actions_in_batch", counts[0, i * 128:(i + 1) * 128].sum())
        metrics.add("valid_transitions", counts[1].sum())
        metrics.add("training_episodes", len(episodes))
        metrics.reduce(device)
        state["training_episodes"] += int(metrics.values["training_episodes"][0])
        state["valid_transitions"] += int(metrics.values["valid_transitions"][0])
        elapsed = max(entry["update_ms"] for entry in devices)
        metrics.add("update_ms", elapsed)
        metrics.add("valid_steps_per_second", metrics.values["valid_transitions"][0] * 1000 / elapsed)
        if stage == "dt":
            metrics.add("supervised_actions_per_second", metrics.values["supervised_actions"][0] * 1000 / elapsed)
        norm = grad_norm.item()
        if np.isfinite(norm):
            metrics.add("grad_norm", norm)
        step = state["optimizer_step"]
        if rank == 0:
            append_json(run_dir / "updates.jsonl", {
                **state, "stage": stage_name, "skipped": skipped, "metrics": metrics.scalars(),
                "loss_sums_and_counts": {k: v for k, v in metrics.values.items() if "loss" in k and np.isfinite(v[0])},
                "per_rank": devices, "task": task, "task_available_episodes": len(train.by_task[task]),
                "task_drawn_episodes": len(sample), "task_replacement": len(train.by_task[task]) < len(sample),
                "task_repeat_rate": repeated / len(sample), "task_cumulative_draws": task_draws[task],
                "task_cumulative_repeat_rate": task_duplicates[task] / task_draws[task],
                "dt_slot_steps": [t + 1 for t in steps] if stage == "dt" else None,
            })
            for key, value in state.items():
                logger.log_stat(f"{stage}/{key}", value, step)
            metrics.log(logger, stage, step)
            for i, entry in enumerate(devices):
                for name in ("update_ms", "peak_allocated_bytes", "peak_reserved_bytes"):
                    if entry[name] is not None:
                        logger.log_stat(f"{stage}/rank_{i}/{name}", entry[name], step)
            if state["attempted_updates"] == first_attempt or state["attempted_updates"] % 10 == 0:
                logger.console_logger.info("%s optimizer_step=%d/%d episodes=%d valid_transitions=%d",
                                           stage, step, updates, state["training_episodes"], state["valid_transitions"])

        if consecutive_skips >= 10:
            raise RuntimeError("Ten consecutive abnormal optimizer updates")
        if skipped:
            continue
        evaluate_now = step % config["validation_interval"] == 0 or step == updates
        save_now = step % config["checkpoint_interval"] == 0 or evaluate_now
        if not save_now:
            continue
        rng_states = torch_rng_by_rank(device, world)
        if rank == 0:
            sampling = dict(rng=sampler.bit_generator.state, task_draws=dict(task_draws),
                            task_duplicates=dict(task_duplicates))
            final_checkpoint = checkpoint(model, optimizer, scaler, state, run_dir,
                                          dict(metadata, torch_rng_by_rank=rng_states, sampling=sampling))
            if evaluate_now:
                metrics = (validate_em(model, validation, device) if stage == "em"
                           else validate_actions(model, validation, memory, config, device))
                metrics.log(logger, "validation", step)
                output = {"checkpoint": str(final_checkpoint), "optimizer_step": step, "offline": metrics.scalars(),
                          "offline_sums_and_counts": {k: v for k, v in metrics.values.items() if np.isfinite(v[0])},
                          "index_version": metadata["index_version"]}
                append_json(run_dir / "validation.jsonl", output)
                model.train()
        if world > 1:
            dist.barrier()
    return final_checkpoint
