"""DAgger integration using a small real DT/FAISS index and scripted TABX."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import numpy as np
import pytest
import torch
import yaml
from test_tabx_h5_records import collection, refresh_manifest
from test_tabx_reward_integration import CONFIG, ScriptedRollout, tag

from src.tabx_maicc import __main__ as entry
from src.tabx_maicc.dagger import pipeline
from src.tabx_maicc.dagger.coach import CoachRegistry, MAPPOCoach, MAPPOCoachActor
from src.tabx_maicc.dagger.config import check_seeds, options, save
from src.tabx_maicc.dagger.context import query_at
from src.tabx_maicc.dagger.dataset import read_episode, validate
from src.tabx_maicc.dagger.relabel import verify_coach
from src.tabx_maicc.dagger.trainer import slot_weights
from src.tabx_maicc.data import Records, Trajectory
from src.tabx_maicc.h5_records import file_digest
from src.tabx_maicc.memory import Memory, decision_batch
from src.tabx_maicc.model import TABXAgent
from src.tabx_reward.spec import POSITIVE_ALIVE, reward_identity

CPU = torch.device("cpu")


class ShortGame(ScriptedRollout):
    def reset(self, task, seed):
        super().reset(task, seed)
        self.obs = np.zeros((10, 378), np.float32)
        self.obs[2, 0] = seed
        state = {}
        for i in self.allies:
            status = NS(
                is_disabled=np.bool_(i not in (2, 5)),
                cooldown=np.float32(1),
                attack_cooldown=np.float32(1),
                attack_type=np.int32(0),
                unit_id=np.int32(1),
            )
            state[i] = NS(status=status, is_attacking=np.bool_(False))
        state["game_manager"] = NS(
            visible_matrix=np.zeros((20, 20)),
            attackable_matrix=np.zeros((20, 20)),
            attack_target=np.zeros(20, int),
        )
        self.state = {"state": state}

    def observe(self):
        _, legal, alive = super().observe()
        alive[5] = self.t > 0
        return self.obs.copy() / 10, legal, alive

    def step(self, actions):
        self.obs[2, 0] += 1
        return super().step(actions)


def experiment(root):
    torch.manual_seed(73)
    bank = root / "bank.json"
    bank.write_text("{}")
    digest = file_digest(bank)
    snapshot = root / "coaches" / "snapshot"
    snapshot.mkdir(parents=True)
    actor = MAPPOCoachActor(388, 8)
    with torch.no_grad():
        actor.fc2.weight.zero_()
        actor.fc2.bias.zero_()
        actor.fc2.bias[1] = 1
    torch.save(actor.state_dict(), snapshot / "agent.th")
    save(
        snapshot / "config.json",
        {
            "agent": "rnn",
            "mac": "basic_mac",
            "hidden_dim": 8,
            "use_rnn": True,
            "n_agents": 10,
            "n_actions": 8,
            "agent_output_type": "pi_logits",
            "mask_before_softmax": True,
            "obs_agent_id": True,
            "obs_last_action": False,
        },
    )
    identity = {"task_hash": "task", "run_id": "fixture", "timeout_rule": "hp", "bank_hash": digest}
    coach = file_digest(snapshot / "agent.th")
    save(
        snapshot / "manifest.json",
        dict(
            identity,
            task_id=130,
            t_env=88,
            agent_sha256=coach,
            config_sha256=file_digest(snapshot / "config.json"),
        ),
    )
    train = collection(root / "train", [(1, 2, 1), (9, 2, 1)], tier="high", checkpoint=coach)
    val = collection(root / "val", [(10, 2, 1)])
    tag(train, digest)
    tag(val, digest)
    path = train.parent / "manifest.json"
    meta = json.loads(path.read_text())
    meta["metadata"].update(
        identity, action_selection="greedy", tier_metrics={"snapshot": "snapshot", "t_env": 88}
    )
    save(path, meta)
    with h5py.File(train, "r+") as h:
        h.attrs["metadata"] = json.dumps(meta["metadata"])
        h["frames/avail_actions"] = np.ones((6, 10, 8), np.uint8)
    refresh_manifest(train)
    records = Records([train.parent], 4, "behavior")
    validation = Records([val.parent], 4, "behavior")
    cfg = yaml.safe_load(entry.DEFAULT_CONFIG.read_text())
    cfg.update(yaml.safe_load(CONFIG.read_text()))
    cfg.update(
        seed=8,
        n_embd=8,
        hidden_dim=8,
        n_layer=1,
        n_head=2,
        episode_limit=4,
        batch_episodes=2,
        normalize_observations=False,
        observation_scaling=None,
    )
    model = TABXAgent(cfg, records.schema)
    memory = Memory(model, records, cfg, root / "index", CPU)
    memory.build(model)
    base = root / "base.pt"
    torch.save(
        {
            "config": cfg,
            "schema": records.schema,
            "model": model.state_dict(),
            "state": {"optimizer_step": 126563},
            "stage": "dt",
            "semantics_version": 2,
            "action_labels": "behavior",
            "reward": {"mode": "shared_team_0"},
            "tabx_reward": reward_identity(POSITIVE_ALIVE),
            "reward_audit": entry.reward_audit(POSITIVE_ALIVE),
            "train_version": records.version,
            "validation_version": validation.version,
            "encoder_data_version": records.encoder_version,
            "index_version": memory.version,
        },
        base,
    )
    args = NS(
        command="run",
        base_dt=str(base),
        train_records=[str(train.parent)],
        validation_records=[str(val.parent)],
        index_root=str(root / "index"),
        task_bank=str(bank),
        coach_run_root=str(snapshot.parent),
        results=str(root / "output"),
        device="cpu",
    )
    cfg = options(
        tasks=["130"],
        rounds=2,
        episodes_per_task=3,
        updates_per_round=2,
        checkpoint_interval=1,
        dagger_queries_per_update=4,
        dagger_microbatch_queries=2,
    )
    return args, cfg


def test_coach_replay_and_identity(tmp_path):
    args, _ = experiment(tmp_path)
    registry = CoachRegistry(args.train_records, args.coach_run_root, args.task_bank)
    assert registry.validate("130")["step"] == 88
    verify_coach(registry, "130", CPU, 2)
    with pytest.raises(ValueError, match="Missing High"):
        registry.load("651", CPU)
    registry.high["130"][0].metadata["checkpoint_hash"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        registry.validate("130")


def test_hidden_and_previous_behavior():
    torch.manual_seed(6)
    actor = MAPPOCoachActor(396, 12)
    coach = MAPPOCoach(actor, {"obs_agent_id": True, "obs_last_action": True})
    obs = np.ones((4, 10, 378), np.float32)
    alive = np.ones((4, 10), bool)
    alive[:, 3] = False
    legal = np.ones((4, 10, 8), bool)
    legal[..., 1] = False
    actions = np.zeros((4, 10), np.int64)
    labels, p = coach.label_episode(obs, legal, alive, actions)
    assert (labels[:, 3] == 7).all() and not (labels == 1).any()
    np.testing.assert_array_equal(p, coach.label_episode(obs, legal, alive, actions)[1])
    actions[1, 0] = 5
    _, new = coach.label_episode(obs, legal, alive, actions)
    np.testing.assert_array_equal(p[:2], new[:2])
    assert not np.allclose(p[2:, 0], new[2:, 0])
    assert not np.allclose(p[2], p[3])
    assert not any(x.requires_grad for x in actor.parameters())


def test_no_future_information(tmp_path):
    args, _ = experiment(tmp_path)
    base = entry.load_checkpoint(args.base_dt)
    config = base["config"]
    model = TABXAgent(config, base["schema"]).eval()
    ep = Trajectory(
        np.ones((4, 10, 378), np.float32),
        np.ones((4, 10), np.int64),
        np.array([0.25, 0.5, 0, 0], np.float32),
        np.zeros(4, bool),
        np.ones((4, 10), bool),
        dt_targets=np.full((4, 10), 4),
    )

    def build():
        q = query_at(ep, 1, 0)
        inputs = decision_batch([q], [[]], config, CPU, evaluation=True)[0]
        return inputs, model("dt", *inputs)

    a, p = build()
    assert a[1].tolist() == [[1, 0]] and a[-1][0, -1, 0] == 1.75
    ep.actions[1:] = 3
    ep.rewards[1:] = 1.75
    ep.terminated[1:] = True
    ep.labels[1:] = 2
    b, q = build()
    assert all(torch.equal(x, y) for x, y in zip(a, b)) and torch.equal(p, q)


def test_resume_mixed_training(tmp_path, monkeypatch):
    args, cfg = experiment(tmp_path)
    monkeypatch.setattr(pipeline, "TABXRollout", ShortGame)

    def no_build(*args):
        raise AssertionError("DAgger must not rebuild the offline index")

    monkeypatch.setattr(Memory, "build", no_build)
    root = Path(args.results)
    pipeline.run(args, cfg, CPU, 0, 1)
    state = pipeline.read(root / "dagger_state.json")
    assert state["aggregated_episodes"] == 6 and state["phase"] == "complete"
    result = entry.load_checkpoint(root / state["checkpoint"])
    assert result["state"]["optimizer_step"] == 126567
    assert result["action_labels"] == "behavior" and result["dagger"]["round"] == 2
    base = entry.load_checkpoint(args.base_dt)
    entry.check_model(result, base["schema"], base["config"])
    changed = [name for name, x in result["model"].items() if not torch.equal(x, base["model"][name])]
    assert changed and all(k.startswith("DT") for k in changed)
    files = list(root.rglob("ep-*.h5"))
    assert len(files) == 6
    assert any(read_episode(path)["retrieval/online"].any() for path in files)
    data = read_episode(files[0])
    assert data["frames/obs_raw"][0, 2, 0] == data["meta"]["seed"]
    assert data["frames/obs_model"][0, 2, 0] == np.float32(data["meta"]["seed"] / 10)
    data["teacher/actions_reference"][0, 2] = 9
    with pytest.raises(ValueError, match="teacher"):
        validate(data)
    args.command = "resume"
    pipeline.run(args, cfg, CPU, 0, 1)
    assert len(list(root.rglob("ep-*.h5"))) == 6
    args.command = "run"
    args.results = str(tmp_path / "interrupted")
    publish = pipeline.publish

    def interrupt(*args):
        publish(*args)
        raise InterruptedError

    monkeypatch.setattr(pipeline, "publish", interrupt)
    with pytest.raises(InterruptedError):
        pipeline.run(args, cfg, CPU, 0, 1)
    monkeypatch.setattr(pipeline, "publish", publish)
    args.command = "resume"
    pipeline.run(args, cfg, CPU, 0, 1)
    recovered = entry.load_checkpoint(Path(args.results) / state["checkpoint"])
    assert all(torch.equal(x, recovered["model"][name]) for name, x in result["model"].items())


def test_seeds_and_global_slot_weights():
    with pytest.raises(ValueError, match="overlap"):
        check_seeds(options(rollout_seed_start=30001))
    with pytest.raises(ValueError, match="overlap"):
        check_seeds(options(), NS(metadata={"episodes": ["h5/130/high/a/seed-20001"]}))
    counts = torch.tensor([[5, 0, 1], [1, 1, 1]])
    torch.testing.assert_close((counts * slot_weights(counts)).sum(-1), torch.tensor([3.0, 3.0]))


@pytest.mark.parametrize("phase", ["collection", "label"])
def test_resume_collection(tmp_path, monkeypatch, phase):
    from src.tabx_maicc.dagger import rollout

    args, cfg = experiment(tmp_path)
    cfg.update(rounds=1, updates_per_round=1)
    monkeypatch.setattr(pipeline, "TABXRollout", ShortGame)
    calls = []
    collect = rollout.DAggerCollector.collect_episode
    label = rollout.relabel

    def collect_or_stop(self, meta, limit):
        calls.append(meta["episode_id"])
        if calls == [1, 2, 3] and phase == "collection":
            raise InterruptedError
        return collect(self, meta, limit)

    def label_or_stop(actor, data):
        if len(calls) == 3 and phase == "label":
            raise InterruptedError
        label(actor, data)

    monkeypatch.setattr(rollout.DAggerCollector, "collect_episode", collect_or_stop)
    monkeypatch.setattr(rollout, "relabel", label_or_stop)
    with pytest.raises(InterruptedError):
        pipeline.run(args, cfg, CPU, 0, 1)
    root = Path(args.results)
    assert len(list(root.rglob("ep-*.h5"))) == 2
    assert len(list(root.rglob("ep-*.raw"))) == int(phase == "label")
    monkeypatch.setattr(rollout, "relabel", label)
    args.command = "resume"
    pipeline.run(args, cfg, CPU, 0, 1)
    assert calls == ([1, 2, 3, 3] if phase == "collection" else [1, 2, 3])
    assert read_episode(next(root.rglob("ep-003.h5")))["retrieval/online"].any()
    assert pipeline.read(root / "dagger_state.json")["aggregated_episodes"] == 3


def test_verify_coach_cli(tmp_path, monkeypatch):
    import sys

    from src.tabx_maicc.dagger.__main__ import main

    args, _ = experiment(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dagger",
            "verify-coach",
            "--train-records",
            *args.train_records,
            "--task-bank",
            args.task_bank,
            "--coach-run-root",
            args.coach_run_root,
            "--episodes-per-task",
            "2",
            "--tasks",
            "130",
            "--device",
            "cpu",
        ],
    )
    main()


def test_corrupt_coach_or_index_rejected(tmp_path, monkeypatch):
    args, cfg = experiment(tmp_path)
    registry = CoachRegistry(args.train_records, args.coach_run_root, args.task_bank)
    snapshot = registry.resolve("130")
    (snapshot / "agent.th").write_bytes(b"broken")
    with pytest.raises(ValueError, match="snapshot"):
        registry.load("130", CPU)
    args.index_root = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="frozen index"):
        pipeline.run(args, cfg, CPU, 0, 1)
    assert not Path(args.index_root).exists()


@pytest.mark.parametrize("weight,expected", [(0.0, 0), (0.3, 6)])
def test_ablation_groups(tmp_path, monkeypatch, weight, expected):
    args, cfg = experiment(tmp_path)
    cfg.update(rounds=1, updates_per_round=1, collection_groups=2, dagger_loss_weight=weight)
    monkeypatch.setattr(pipeline, "TABXRollout", ShortGame)
    pipeline.run(args, cfg, CPU, 0, 1)
    root = Path(args.results)
    state = pipeline.read(root / "dagger_state.json")
    assert state["aggregated_episodes"] == expected
    for manifest in state["dataset_manifests"]:
        rows = pipeline.read(root / manifest)
        assert all(row["checkpoint_step"] == 126563 for row in rows)
        assert not read_episode(root / Path(manifest).parent / "collection/task-130/ep-001.h5")[
            "retrieval/online"
        ].any()
    args.command = "resume"
    pipeline.run(args, cfg, CPU, 0, 1)


def test_fixed_set_isolated(tmp_path, monkeypatch):
    args, cfg = experiment(tmp_path)
    monkeypatch.setattr(pipeline, "TABXRollout", ShortGame)
    cfg.update(rounds=1, updates_per_round=1)
    pipeline.run(args, cfg, CPU, 0, 1)
    args.diagnostic_run = args.results
    args.results = str(tmp_path / "overlap")
    with pytest.raises(ValueError, match="overlapping"):
        pipeline.run(args, cfg, CPU, 0, 1)
    args.results = str(tmp_path / "heldout")
    cfg.update(rollout_seed_start=40001)
    pipeline.run(args, cfg, CPU, 0, 1)
    files = list((Path(args.results) / "fixed_diagnostics").glob("*.json"))
    assert len(files) == 2
    for file in files:
        assert "expert_action_nll" in pipeline.read(file)["groups"]["all"]
