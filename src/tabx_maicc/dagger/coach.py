"""Frozen EPyMARL basic_mac adapter. No imports from the Coach checkout."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from ..h5_records import discover_h5_inputs, file_digest


class MAPPOCoachActor(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_actions=8):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_actions)

    def forward(self, x, hidden):
        hidden = self.rnn(self.fc1(x).relu(), hidden)
        return self.fc2(hidden), hidden


class MAPPOCoach:
    def __init__(self, actor, config):
        self.actor = actor.eval().requires_grad_(False)
        self.device = actor.fc1.weight.device
        self.config = config

    @torch.inference_mode()
    def label_episode(self, obs, legal, alive, behavior):
        obs = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        legal = torch.as_tensor(legal, device=self.device, dtype=torch.bool).clone()
        alive = torch.as_tensor(alive, device=self.device, dtype=torch.bool)
        behavior = torch.as_tensor(behavior, device=self.device, dtype=torch.long)
        n = len(obs)
        if (
            obs.shape != (n, 10, 378)
            or legal.shape != (n, 10, 8)
            or alive.shape != (n, 10)
            or behavior.shape != alive.shape
            or not n
        ):
            raise ValueError("Invalid Coach input shapes")
        legal[~alive] = False
        legal[..., 7] |= ~alive
        if not legal.any(-1).all() or not obs.isfinite().all():
            raise ValueError("Invalid observation or empty action mask")
        features = [obs]
        if self.config["obs_last_action"]:
            prev = obs.new_zeros(n, 10, 8)
            prev[1:] = nn.functional.one_hot(behavior[:-1], 8)
            features.append(prev)
        if self.config["obs_agent_id"]:
            features.append(torch.eye(10, device=self.device).expand(n, -1, -1))
        hidden = obs.new_zeros(10, self.actor.rnn.hidden_size)
        scores = []
        for inputs in torch.cat(features, -1):
            logits, hidden = self.actor(inputs, hidden)
            scores.append(logits)
        probs = torch.stack(scores).masked_fill(~legal, -torch.inf).softmax(-1)
        if not probs.isfinite().all():
            raise ValueError("Non-finite expert predictions")
        return probs.argmax(-1).cpu().numpy(), probs.cpu().numpy()


def load_actor(snapshot, device):
    cfg = json.loads((snapshot / "config.json").read_text())
    required = {
        "agent": "rnn",
        "mac": "basic_mac",
        "use_rnn": True,
        "agent_output_type": "pi_logits",
        "mask_before_softmax": True,
        "n_actions": 8,
        "n_agents": 10,
    }
    for key, value in required.items():
        if cfg.get(key) != value or type(cfg.get(key)) is not type(value):
            raise ValueError(f"{snapshot}: unsupported {key}={cfg.get(key)}")
    if (
        any(type(cfg[k]) is not bool for k in ("obs_agent_id", "obs_last_action"))
        or cfg.get("obs_shape", 378) != 378
    ):
        raise ValueError(f"{snapshot}: unsupported observation layout")
    width = 378 + 8 * cfg["obs_last_action"] + 10 * cfg["obs_agent_id"]
    # Loading a teacher must not advance the student's dropout generator.
    with torch.random.fork_rng(devices=[]):
        actor = MAPPOCoachActor(width, cfg["hidden_dim"])
    actor.load_state_dict(torch.load(snapshot / "agent.th", map_location="cpu", weights_only=True), strict=True)
    return MAPPOCoach(actor.to(device), cfg)


class CoachRegistry:
    def __init__(self, train_records, coach_run_root, task_bank, coach_map=None):
        self.root = Path(coach_run_root)
        self.overrides = coach_map or {}
        self.high = defaultdict(list)
        self.bank = file_digest(Path(task_bank))
        for shard in discover_h5_inputs(train_records).values():
            task, tier, _ = shard.identity
            if tier == "high":
                self.high[task].append(shard)

    def resolve(self, task):
        task = str(task)
        if not self.high[task]:
            raise ValueError(f"Missing High collection for task {task}")
        meta = self.high[task][0].metadata
        if task in self.overrides:
            return Path(self.overrides[task])
        path = meta.get("tier_metrics", {}).get("snapshot")
        if not path:
            choices = (
                [self.root / meta["coach_selection"]]
                if meta.get("coach_selection")
                else list(self.root.glob(f"_batches/*/*/coaches/{task}/coach_selection.json"))
            )
            if len(choices) != 1:
                raise ValueError(f"Specify coach_overrides for task {task}")
            high = json.loads(choices[0].read_text())["selected"].get("high")
            if not high or not high.get("snapshot"):
                raise ValueError(f"No High snapshot selected for task {task}")
            path = high["snapshot"]
        return (self.root / path).resolve()

    def validate(self, task):
        task = str(task)
        path = self.resolve(task)
        for name in ("manifest.json", "agent.th", "config.json"):
            if not (path / name).is_file():
                raise FileNotFoundError(f"Task {task} missing High Coach file {path / name}")
        snap = json.loads((path / "manifest.json").read_text())
        if str(snap["task_id"]) != task or snap["bank_hash"] != self.bank:
            raise ValueError(f"Task {task} snapshot task/bank mismatch")
        for name, field in (("agent.th", "agent_sha256"), ("config.json", "config_sha256")):
            if file_digest(path / name) != snap[field]:
                raise ValueError(f"{path / name} differs from snapshot")
        for shard in self.high[task]:
            m = shard.metadata
            if (
                m["checkpoint_hash"] != snap["agent_sha256"]
                or m["layout_version"] != "tabx-entity-slots-v2"
                or m["action_selection"] != "greedy"
                or m.get("tier_metrics", {}).get("t_env", snap["t_env"]) != snap["t_env"]
                or any(m[k] != snap[k] for k in ("bank_hash", "task_hash", "run_id", "timeout_rule"))
            ):
                raise ValueError(f"High Coach identity/layout mismatch for {shard.path}")
        return {
            "path": str(path),
            "step": snap["t_env"],
            "checkpoint": snap["agent_sha256"],
            "config": snap["config_sha256"],
        }

    def load(self, task, device):
        return load_actor(Path(self.validate(task)["path"]), device)
