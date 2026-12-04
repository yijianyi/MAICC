"""Measure longest-input forward, backward and first Adam update per phase."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch as th
import yaml

from .__main__ import DEFAULT_CONFIG
from .data import Trajectory, collate
from .memory import Query, decision_batch
from .metrics import UpdateProfile
from .model import TABXAgent
from .train import temporal_counts


def benchmark(stage, config, schema, device, count, dt_chunk, seed):
    th.set_num_threads(1)
    th.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agents, dim, n_actions = schema
    length = config["episode_limit"]
    model = TABXAgent(config, schema).to(device).train()
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("DT") == (stage == "dt"))
    optimizer = th.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config["lr"])
    amp = device.type == "cuda" and config["amp"]
    scaler = th.amp.GradScaler("cuda", enabled=amp)
    episodes = [
        Trajectory(rng.standard_normal((length, agents, dim), dtype=np.float32),
                   rng.integers(n_actions, size=(length, agents)),
                   np.zeros(length, np.float32), np.zeros(length, bool), np.ones((length, agents), bool))
        for _ in range(count)
    ]
    profile = UpdateProfile(device)
    result = dict(stage=stage, schema=schema, episode_limit=length, n_embd=config["n_embd"],
                  n_layer=config["n_layer"], n_head=config["n_head"], k=config["k"], amp=amp,
                  device=th.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  episodes=count, phases=[], input_tokens=0)
    if stage == "em":
        args = collate(episodes, device)
        denominator = th.from_numpy(temporal_counts(episodes).sum(axis=1)).to(device).clamp_min(1)
        inputs = [(args, denominator)]
        result["input_tokens"] = count * length * (5 * agents + 1)
        result.update(cem_sequence_tokens=length * (2 * agents + 1), dem_sequence_tokens=length * 3)
    else:
        queries = [Query(ep, slot, length - 1) for ep in episodes for slot in range(agents)]
        contexts = [[(episodes[(i + j) % count], query.agent) for j in range(config["k"])]
                    for i, query in enumerate(queries)]
        def chunks():
            for start in range(0, len(queries), dt_chunk):
                args, tokens, _ = decision_batch(queries[start:start + dt_chunk],
                                                  contexts[start:start + dt_chunk], config, device)
                result["input_tokens"] += tokens * len(args[0])
                target = th.tensor([q.trajectory.labels[q.t, q.agent] for q in queries[start:start + dt_chunk]],
                                   device=device)
                yield args, target

        inputs = chunks()
        result.update(dt_sequence_tokens=4 * length * (config["k"] + 1), dt_queries_per_backward=dt_chunk)

    for args, target in inputs:
        with profile.measure("forward"):
            with th.autocast(device.type, enabled=amp):
                output = model(stage, *args)
                if stage == "em":
                    active = [0, 1, 2, 5, 6, 7]
                    loss = (output.sum(1)[active] / target[active]).sum()
                else:
                    loss = th.nn.functional.cross_entropy(output, target, label_smoothing=0.1,
                                                           reduction="sum") / count
        result["phases"].append(dict(phase="forward", **profile.modules["forward"]))
        with profile.measure("backward"):
            scaler.scale(loss).backward()
        result["phases"].append(dict(phase="backward", **profile.modules["backward"]))
    with profile.measure("first_adam_update"):
        scaler.unscale_(optimizer)
        norm = th.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"],
                                          config.get("grad_norm_clip") or float("inf"))
        if not norm.isfinite():
            raise RuntimeError("Non-finite gradients in longest-input benchmark")
        scaler.step(optimizer)
        scaler.update()
    result["phases"].append(dict(phase="first_adam_update", **profile.modules["first_adam_update"]))
    result.update({k: v for k, v in profile.finish().items() if k != "module_sample"})
    for phase in result["phases"]:
        phase["ms"] = phase.pop("forward_ms")
        phase["extra_allocated_bytes"] = phase.pop("forward_extra_allocated_bytes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("em", "dt"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", type=th.device, default=th.device("cuda"))
    parser.add_argument("--agents", type=int, default=10)
    parser.add_argument("--obs-dim", type=int, default=378)
    parser.add_argument("--actions", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--dt-queries-per-backward", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.device.type == "cuda" and not th.cuda.is_available():
        parser.error("CUDA unavailable")
    config = yaml.safe_load(DEFAULT_CONFIG.read_text()) | yaml.safe_load(args.config.read_text())
    chunk = args.dt_queries_per_backward or args.episodes * args.agents
    if min(args.agents, args.obs_dim, args.actions, args.episodes, chunk) <= 0:
        parser.error("Schema, episodes and query chunk size must be positive")
    print(json.dumps(benchmark(args.stage, config, (args.agents, args.obs_dim, args.actions),
                               args.device, args.episodes, chunk, args.seed), indent=2))


if __name__ == "__main__":
    main()
