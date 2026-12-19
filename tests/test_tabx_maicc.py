"""Regression checks for MAICC compatibility and TABX episode accounting."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch as th
import yaml

from src.modules.agents.transformer_agent import TransformerAgent
from src.tabx_maicc.ablation import RERANK_VARIANTS, RTG_TRAIN_VERSION, get_rerank_mode, get_rtg_targets
from src.tabx_maicc.data import Records, Trajectory, collate, fit_observation_scale, preprocess_obs, trajectory_features
from src.tabx_maicc.__main__ import arguments
from src.tabx_maicc.evaluate import rollouts, soft_policy_actions
from src.tabx_maicc.memory import Memory, Query, RerankAudit, decision_batch, offline_eval_scores
from src.tabx_maicc.metrics import Metrics
from src.tabx_maicc.model import TABXAgent
from src.tabx_maicc.train import sample_update, temporal_counts


DEVICE = th.device("cpu")


def settings(**overrides):
    cfg = Path(__file__).resolve().parents[1] / "src/config/algs/MAICC_TABX.yaml"
    return dict(yaml.safe_load(cfg.read_text()), n_embd=16, n_head=2, n_layer=1) | overrides


def episode(length, agents=1, obs_dim=3):
    rng = np.random.default_rng(0)
    return Trajectory(rng.normal(size=(length, agents, obs_dim)).astype(np.float32),
                      rng.integers(0, 4, (length, agents)), rng.normal(size=length).astype(np.float32),
                      np.zeros(length, bool), np.ones((length, agents), bool))


class TABXMAICCTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    @th.no_grad()
    def test_original_em_objectives_and_causal_dem_keys(self):
        config = settings(episode_limit=4, dropout=0.0)
        model = TABXAgent(config, (2, 3, 4)).eval()
        args = SimpleNamespace(**vars(model.args))
        args.env_args = {"time_limit": 4}
        original = TransformerAgent(3, args, {}).eval()
        original.load_state_dict(model.state_dict(), strict=False)
        ep = episode(4, agents=2)
        obs, actions, rewards, terminated, filled, alive = collate([ep], DEVICE)
        pre, post = trajectory_features(rewards, terminated, config["max_return"])
        original_terms = original.train_EM(pre, obs, actions, post, filled.unsqueeze(-1).float())
        expected = th.stack(original_terms)
        actual = model("em", obs, actions, rewards, terminated, filled, alive).sum(dim=1)
        counts = th.from_numpy(temporal_counts([ep]).sum(axis=1))
        th.testing.assert_close(actual / counts, expected, atol=2e-6, rtol=2e-5)
        keys, _ = model.encode(obs[:, :, 0], actions[:, :, 0], post)
        for t in range(ep.length):
            key, _ = original.get_dem_traj_embedding(
                pre[:, :t + 1], obs[:, :t + 1, 0], actions[:, :t + 1, 0], post[:, :t + 1])
            th.testing.assert_close(keys[:, t], key, atol=2e-6, rtol=2e-5)

    @th.no_grad()
    def test_compact_dt_context_preserves_positions_and_logits(self):
        config = settings(episode_limit=4, dropout=0.0)
        model = TABXAgent(config, (1, 3, 4)).eval()
        args = SimpleNamespace(**vars(model.args))
        args.env_args = {"time_limit": config["episode_limit"]}
        original = TransformerAgent(3, args, {}).eval()
        original.load_state_dict(model.state_dict(), strict=False)
        ep = episode(2)
        queries = [Query(ep, 0, 1)]
        inputs, tokens, valid = decision_batch(queries, [[(ep, 0)]], config, DEVICE)
        self.assertEqual(tokens, 16)
        self.assertEqual(valid.tolist(), [16])
        obs, actions, rewards, terminated, _, _ = collate([ep], DEVICE)
        pre, post = trajectory_features(rewards, terminated, config["max_return"])
        co = th.zeros(2, 4, 3)
        ca = th.zeros(2, 4, dtype=th.long)
        cr = th.zeros(2, 4, 1)
        cp = th.zeros(2, 4, 3)
        cm = th.zeros(2, 4, 1)
        co[0, :2], ca[0, :2], cr[0, :2], cp[0, :2], cm[0, :2] = (
            obs[0, :, 0], actions[0, :, 0], pre[0], post[0], 1)
        base = original(cr, co, ca, cp, cm, pre, obs[:, :, 0], actions[:, :, 0], post)
        th.testing.assert_close(model("dt", *inputs), base, atol=2e-6, rtol=2e-5)

    def test_query_rtg_and_completion_are_independent_of_context(self):
        config = settings(episode_limit=4)
        a, b, query = episode(2), episode(2), episode(2)
        a.rewards[:] = [1.1, 0.0]
        b.rewards[:] = [1.0, 0.0]
        query.rewards[:] = 0
        q = [Query(query, 0, 1)]
        inputs, _, _ = decision_batch(q, [[(a, 0), (b, 0)]], config, DEVICE)
        ablated, _, _ = decision_batch(q, [[]], config, DEVICE, no_context=True)
        for feature in (2, 6):
            th.testing.assert_close(inputs[feature][:, -2:], ablated[feature], rtol=0, atol=0)
        self.assertEqual(inputs[2][0, -1, 2].item(), 0)
        # Live completion uses the gap to max_return, and current post is unknown.
        query = episode(4)
        query.rewards[:] = [1.95, 0.045, 0, 0]
        live, _, _ = decision_batch([Query(query, 0, 3)], [[]], config, DEVICE, evaluation=True)
        self.assertEqual(live[2][0, :, 2].tolist(), [0, 1, 1, 0])
        th.testing.assert_close(live[-1][0, :, 0], th.tensor([2., .05, .005, .005]), atol=1e-6, rtol=0)

    def test_dynamic_rtg_changes_only_live_query_returns(self):
        config = settings(episode_limit=4)
        context, query = episode(2), episode(4)
        context.rewards[:] = [.5, -.25]
        args = ([Query(query, 0, 3)], [[(context, 0)]], config, DEVICE)
        for rewards, fixed, dynamic, completion in (
            ([.25, -.10, .20, 0.], [2., 1.75, 1.85, 1.65], [1.258, 1.008, 1.108, .908], [0, 0, 0, 0]),
            ([-1., .25, .25, 0.], [2., 3., 2.75, 2.5], [1.258, 2.258, 2.008, 1.758], [0, 0, 0, 0]),
            ([1.95, .045, 0., 0.], [2., .05, .005, .005], [1.258, -.692, -.737, -.737], [0, 1, 1, 0]),
        ):
            with self.subTest(rewards=rewards):
                query.rewards[:] = rewards
                base, tokens, valid = decision_batch(*args, evaluation=True)
                changed, count, mask = decision_batch(*args, evaluation=True, query_initial_rtg=1.258)
                self.assertEqual(count, tokens)
                np.testing.assert_array_equal(mask, valid)
                for first, second in zip(base[:-1], changed[:-1]):
                    th.testing.assert_close(first, second, rtol=0, atol=0)
                self.assertEqual(changed[2][0, -4:, 2].tolist(), completion)
                th.testing.assert_close(changed[-1][:, :2], base[-1][:, :2], rtol=0, atol=0)
                for inputs, expected in ((base, fixed), (changed, dynamic)):
                    th.testing.assert_close(inputs[-1][0, :, 0], th.tensor([.25, -.25, *expected]),
                                            atol=1e-6, rtol=0)
        self.assertEqual(config["max_return"], 2.0)

    def test_reject_invalid_query_targets_and_variant_mismatches(self):
        args = ([Query(episode(1), 0, 0)], [[]], settings(), DEVICE)
        with self.assertRaisesRegex(ValueError, "only valid during evaluation"):
            decision_batch(*args, query_initial_rtg=1.258)
        for target in (0, -1., 2.001, np.nan, np.inf, True, "1.258"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Invalid query initial RTG"):
                decision_batch(*args, evaluation=True, query_initial_rtg=target)
        for variant, targets in (("C-RTG", None), ("E-RTG", None), ("C", {"23": 1.617}), ("E", {})):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, "inconsistent"):
                rollouts(None, None, {}, None, {}, DEVICE, None, 0, None, variant, rtg_targets=targets)
        plan = {"tasks": [{"task": "23"}, {"task": "657"}]}
        with self.assertRaisesRegex(ValueError, "Missing initial RTG for task 657"):
            rollouts(None, None, {}, None, plan, DEVICE, None, 0, None, "C-RTG", rtg_targets={"23": 1.617})

    def test_legal_soft_policies(self):
        logits = th.tensor([[4., 100., 3.], [0., 100., 3.]])
        legal = np.array([[True, False, True], [True, False, True]])
        draws = np.array([[.4, .4], [.95, .01]])
        self.assertEqual(soft_policy_actions(logits, legal, 1, draws).tolist(), [2, 0])
        self.assertEqual(soft_policy_actions(logits, legal, 0, draws).tolist(), [0, 2])

    def test_eval_variant_defaults_to_baseline(self):
        argv = ["tabx_maicc", "--train-records", "train", "--evaluate-checkpoint", "checkpoint.pt",
                "--task-bank", "tasks.json", "--eval-protocol", "protocol.json"]
        with patch("sys.argv", argv):
            self.assertEqual(arguments().eval_variant, "A")
        for variant in ("E", "C-RTG", "E-RTG", "C-Win", "C-Sim"):
            with patch("sys.argv", argv + ["--eval-variant", variant]):
                self.assertEqual(arguments().eval_variant, variant)
        with patch("sys.argv", argv[:3] + ["--eval-variant", "E"]), patch("sys.stderr") as stderr:
            with self.assertRaises(SystemExit):
                arguments()
            self.assertIn("require --evaluate-checkpoint", "".join(call.args[0] for call in stderr.write.call_args_list))

    def test_rollout_ablation_modes_and_task_isolation(self):
        config = settings(episode_limit=2, k=2)
        protocol = {"tasks": [{"task": task, "seeds": [101, 102, 103]} for task in ("23", "657")]}

        def rollout(variant):
            model = Mock(return_value=th.tensor([[1., 100., 2.]]))
            memory = Mock(online=[], version="test-index")
            context = episode(1, agents=2)
            memory.encode_episodes.return_value = (np.zeros((1, 2, 2, 1)), None)
            memory.insert.side_effect = lambda model, ep: memory.online.append(ep)

            def retrieve(queries, keys, metrics, *, online_limit, **kwargs):
                online = online_limit > 0 and len(memory.online) >= config["k"]
                metrics.add("1-128/online_hit_ratio", int(online), 1)
                return [[(memory.online[0] if online else context, 0)] for _ in queries]

            memory.retrieve.side_effect = retrieve
            env = Mock(allies=("active", "inactive"), idle=0, enemy_policy="medium", stepped=False)
            env.observe.return_value = (np.ones((2, 3)), np.array([[True, False, True], [True, False, False]]),
                                        np.array([True, False]))
            env.actions.side_effect = lambda actions: actions
            env.step.side_effect = [(0.25, False, False, False), (0.5, True, True, True)] * 6

            with TemporaryDirectory() as temp:
                path = Path(temp)
                options = {} if variant == "A" else {"variant": variant}
                dynamic = variant in ("C-RTG", "E-RTG")
                if dynamic:
                    options["rtg_targets"] = get_rtg_targets(variant, protocol, RTG_TRAIN_VERSION)
                summary, latency, retrieval = rollouts(model, memory, config, env, protocol, DEVICE,
                                                       "checkpoint.pt", 126563, path, **options)
                rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
            offline = variant not in ("E", "E-RTG")
            online = variant in ("A", "D")
            greedy = variant in ("C", "D", "E") or dynamic
            self.assertEqual(summary["wins"], 6)
            self.assertTrue(all(row["win"] and row["timeout"] for row in rows))
            self.assertEqual(memory.online, [])
            self.assertEqual(memory.insert.call_count, 4 if online else 0)
            self.assertEqual(memory.retrieve.call_count, 12 if offline else 0)
            self.assertEqual(memory.encode_episodes.call_count, 12 if offline else 0)
            for call in memory.encode_episodes.call_args_list:
                self.assertEqual(call.kwargs, {"online_query": True})
            self.assertEqual({call.kwargs["online_limit"] for call in memory.retrieve.call_args_list},
                             {3 if online else 0} if offline else set())
            self.assertEqual([row["online_memory_size"] for row in rows], [0, 1, 2] * 2 if online else [0] * 6)
            self.assertEqual([row["online_inserted"] for row in rows], [online, online, False] * 2)
            self.assertEqual([row["online_hits"] for row in rows], [0, 0, 2] * 2 if online else [0] * 6)
            self.assertTrue(all(row["retrieved_count"] == (2 if offline else 0) for row in rows))
            for i, row in enumerate(rows):
                self.assertEqual(row["offline_hits"], row["retrieved_count"] - row["online_hits"])
                self.assertEqual(row["eval_variant"], variant)
                self.assertEqual(row["online_hit_ratio"], row["online_hits"] / 2 if offline else None)
                target = {"23": 1.617, "657": 1.258}[row["task"]] if dynamic else 2.0
                self.assertEqual(row["initial_rtg"], target)
                self.assertEqual(row["rtg_mode"], "high_win_p75" if dynamic else "fixed_max_return")
                self.assertEqual(row["rtg_reference_variant"], variant.removesuffix("-RTG"))
                first, second = model.call_args_list[2 * i:2 * i + 2]
                th.testing.assert_close(first.args[-1][0, -1, 0], th.tensor(target))
                th.testing.assert_close(second.args[-1][0, -2:, 0], th.tensor([target, target - .25]))
            probabilities = [row["sampling_probability"] for row in rows[:3]]
            np.testing.assert_allclose(probabilities, [0., 0., 0.] if greedy else [1., .1, .01])
            for call in env.actions.call_args_list:
                actions, = call.args
                self.assertEqual(actions["inactive"], 0)
                self.assertIn(actions["active"], [2] if greedy else [0, 2])
            if not offline:
                self.assertNotIn("dem_encode", latency)
                self.assertFalse(any("dem_" in key for key in retrieval.scalars()))
                _, obs, actions, post, _, positions, _, _ = model.call_args.args
                self.assertEqual(positions.tolist(), [4, 5])
                self.assertEqual(obs.shape[1], 2)
                self.assertEqual(actions[0, 0].item(), 2)
                self.assertEqual(post[0, 0, 0].item(), 0.25)
            return [row["action_trace_sha256"] for row in rows if row["task_episode"] <= 2]

        traces = {}
        for variant in (*"ABCDE", "C-RTG", "E-RTG"):
            with self.subTest(variant=variant):
                traces[variant] = rollout(variant)
        if {"A", "B"} <= traces.keys():
            self.assertEqual(traces["A"], traces["B"])
        if {"C", "D"} <= traces.keys():
            self.assertEqual(traces["C"], traces["D"])

    def test_task_balanced_plan(self):
        records = SimpleNamespace(by_task={"a": [0, 1], "b": [2]},
                                  episodes=[episode(4), episode(6), episode(3)])
        task, ids, steps = sample_update(records, np.random.default_rng(5), 32, 4, 0, 1)
        self.assertEqual(len(ids), 32)
        self.assertLess(len(set(ids)), len(ids))
        self.assertTrue(set(ids).issubset(records.by_task[task]))
        self.assertEqual(len(steps), 4)
        self.assertLess(max(steps), max(records.episodes[i].length for i in ids))

    def test_offline_eval_ranking_formulas_and_raw_returns(self):
        config = settings()
        sim = np.array([.99, .98, .97, .95], np.float32)
        returns = np.array([-1.1, 1.05, 1.2, 1.9], np.float32)
        original = returns.copy()
        base = (sim + 1) / 2
        for mode, expected, top in (
            ("continuous", base + .8 * (returns + 2) / 4, [3, 2]),
            ("win_sign", base + .8 * (np.sign(returns) + 2) / 4, [1, 2]),
            ("similarity_only", base, [0, 1]),
        ):
            actual = offline_eval_scores(sim, returns, config, mode)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(np.argsort(-actual)[:2].tolist(), top)
            np.testing.assert_array_equal(returns, original)
        self.assertEqual(config["return_weight"], .8)
        positive = abs(returns)
        win = offline_eval_scores(sim, positive, config, "win_sign")
        np.testing.assert_array_equal(np.argsort(-win), np.argsort(-base))
        np.testing.assert_array_equal(offline_eval_scores(sim, returns * 0, config, "win_sign"), base + .4)
        with self.assertRaisesRegex(ValueError, "return range"):
            offline_eval_scores(sim, returns, dict(config, max_return=-2.))
        with self.assertRaisesRegex(ValueError, "mode"):
            offline_eval_scores(sim, returns, config, "other")
        with self.assertRaisesRegex(ValueError, "Unknown variant"):
            get_rerank_mode("other")

    def rerank_memory(self, returns):
        memory = Memory.__new__(Memory)
        memory.config = settings(episode_limit=2)
        memory.version, memory.width, memory.online = "index", 2, []
        memory.returns = np.array(returns, np.float32)
        memory.offsets = np.arange(3) * len(returns)
        cosine = np.array([.99, .98, .97, .95])[:len(returns)]
        index = memory._index(np.column_stack([cosine, np.sqrt(1 - cosine ** 2)]))
        sources = np.column_stack([np.arange(len(returns)), np.zeros(len(returns), dtype=int)])
        memory.offline_index = Mock(return_value=(Mock(ntotal=index.ntotal, search=Mock(wraps=index.search)), sources))
        episodes, records = [], []
        for i, reward in enumerate(returns):
            ep = episode(2)
            ep.rewards[:] = [reward, 0]
            episodes.append(ep)
            task, tier = ("23", "high") if i % 2 else ("130", "half")
            records.append(SimpleNamespace(task=task, columns=(i + 2,), key=f"h5/{task}/{tier}/ckpt/seed-{i}"))
        memory.records = SimpleNamespace(episodes=records)
        memory.load_offline = Mock(side_effect=episodes.__getitem__)
        memory.encode_episodes = Mock(return_value=(np.tile([1., 0.], (1, 2, 1, 1)), None))
        return memory

    def test_rerank_guard_and_short_candidate_pools(self):
        q, keys = Query(episode(1), 0, 0), np.array([[1., 0.]])
        memory = self.rerank_memory([1.])
        with self.assertRaisesRegex(ValueError, "mode"):
            memory.retrieve([q], keys, Metrics(), rerank_mode="unknown")
        with self.assertRaisesRegex(ValueError, "offline-only"):
            memory.retrieve([q], keys, Metrics(), online_limit=1, rerank_mode="win_sign")
        with self.assertRaisesRegex(ValueError, "training"):
            memory.retrieve([Query(q.trajectory, 0, 0, source=0)], keys, Metrics(), rerank_mode="similarity_only")
        with self.assertRaisesRegex(ValueError, "reranking ablation"):
            rollouts(None, None, memory.config, None, {}, DEVICE, None, 0, None, "C-Win", rtg_targets={})
        audit = RerankAudit("C-Win", "23", 101)
        for returns in ([1.], []):
            memory = self.rerank_memory(returns)
            memory.retrieve([q], keys, Metrics(), rerank_mode="win_sign", rerank_audit=audit)
        stats = audit.summary()
        self.assertEqual((stats["retrieval_queries"], stats["retrieval_shortage_queries"]), (2, 2))
        self.assertEqual((stats["padding_hits"], stats["retrieved_count"]), (3, 1))
        self.assertEqual(stats["continuous_sim_top1_match"], 1.)
        for field in ("continuous_sim_overlap", "win_sim_ordered_match", "retrieval_same_unit_type_ratio"):
            self.assertIsNone(stats[field])
        self.assertIsNone(audit.rows[-1]["candidate_positive_ratio"])
        self.assertIsNone(audit.rows[-1]["candidate_all_positive"])

    def test_topk_identity_includes_agent_within_source_episode(self):
        memory = self.rerank_memory([1., 1.])
        memory.offline_index.return_value[1][1] = (0, 1)
        memory.records.episodes[0].columns = (2, 5)
        memory.load_offline = Mock(return_value=episode(2, agents=2))
        audit = RerankAudit("C-Sim", "23", 101)
        memory.retrieve([Query(episode(1), 0, 0)], np.array([[1., 0.]]), Metrics(),
                        rerank_mode="similarity_only", rerank_audit=audit)
        row, = audit.rows
        self.assertEqual(row["topk_by_mode"]["continuous"], [(0, 0), (0, 1)])
        self.assertEqual([hit["source_slot"] for hit in row["selected_hits"]], [2, 5])
        self.assertEqual(row["continuous_sim_overlap"], 1.)
        self.assertTrue(row["win_sim_ordered_match"])

    def test_rerank_rollout_audit_is_observational(self):
        model = TABXAgent(settings(episode_limit=2), (1, 3, 4)).eval()
        protocol = {"tasks": [{"task": "23", "seeds": [101]}]}
        unit = dict(unit_id=4, attack_type=1)
        types = {("23", 0): unit, ("23", 3): unit, ("130", 4): dict(unit_id=4, attack_type=0)}

        def run(variant, returns, audit=True):
            memory = self.rerank_memory(returns)
            env = Mock(allies=("ally",), idle=0, enemy_policy="medium", stepped=False)
            env.observe.return_value = (np.ones((1, 3)), np.ones((1, 4), bool), np.ones(1, bool))
            env.actions.side_effect = lambda actions: actions
            env.step.side_effect = [(.25, False, False, False), (.5, True, True, True)]
            with TemporaryDirectory() as temp, patch.object(model, "forward", wraps=model.forward) as forward, \
                    patch("src.tabx_maicc.evaluate.RerankAudit", side_effect=RerankAudit if audit else None,
                          return_value=None):
                path = Path(temp)
                rollouts(model, memory, memory.config, env, protocol, DEVICE, "dt.pt", 126563, path, variant,
                         unit_types=types)
                row = json.loads((path / "episodes.jsonl").read_text())
                log = path / "retrieval_audit.jsonl"
                records = list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
            self.assertEqual(len(records), 2 if audit and variant in RERANK_VARIANTS else 0)
            self.assertEqual(memory.offline_index.return_value[0].search.call_count, 2)
            self.assertEqual(memory.load_offline.call_count, 4)
            self.assertEqual((memory.encode_episodes.call_count, forward.call_count), (2, 2))
            self.assertEqual(memory.online, [])
            self.assertEqual((row["offline_hits"], row["online_hits"], row["sampling_probability"]), (4, 0, 0))
            self.assertEqual((row["initial_rtg"], row["rtg_reference_variant"]), (2., "C"))
            self.assertIsNone(get_rtg_targets(variant, protocol, "other"))
            np.testing.assert_array_equal(memory.returns, np.asarray(returns, np.float32))
            return row, records, [call.args[1:] for call in forward.call_args_list]

        returns = [-1.10, 1.05, 1.20, 1.90]
        for variant, expected in (("C-Win", [1, 2]), ("C-Sim", [0, 1])):
            with self.subTest(variant=variant):
                row, records, inputs = run(variant, returns)
                plain, _, original = run(variant, returns, audit=False)
                self.assertEqual(row["action_trace_sha256"], plain["action_trace_sha256"])
                th.testing.assert_close(inputs, original, rtol=0, atol=0)
                self.assertEqual(row["retrieval_queries"], 2)
                self.assertEqual(row["retrieval_same_task_ratio"], .5)
                self.assertEqual(row["retrieval_high_tier_ratio"], .5)
                self.assertEqual(row["retrieval_same_unit_type_ratio"], .5 if variant == "C-Win" else 1.)
                self.assertEqual(row["retrieval_different_unit_type_ratio"], .5 if variant == "C-Win" else 0.)
                self.assertEqual(row["known_unit_type_hits"], 4 if variant == "C-Win" else 2)
                self.assertEqual(row["retrieval_positive_ratio"], 1. if variant == "C-Win" else .5)
                self.assertEqual(row["candidate_positive_ratio"], .75)
                self.assertEqual(row["rerank_return_weight"], .8 if variant == "C-Win" else 0.)
                self.assertEqual([r["timestep"] for r in records], [0, 1])
                for record in records:
                    self.assertEqual(record["topk_by_mode"]["continuous"], [[3, 0], [2, 0]])
                    self.assertEqual(record["continuous_win_overlap"], .5)
                    self.assertEqual(record["continuous_sim_overlap"], 0.)
                    self.assertEqual(record["win_sim_overlap"], .5)
                    self.assertFalse(record["win_sim_ordered_match"])
                    for i, hit in zip(expected, record["selected_hits"]):
                        self.assertEqual((hit["source_episode"], hit["source_slot"]), (i, i + 2))
                        self.assertAlmostEqual(hit["raw_return"], returns[i])
                        self.assertEqual(hit["ranking_return"], 1. if variant == "C-Win" else None)
        # The same selected trajectories must yield identical inputs, including raw context RTG.
        positive = [1.25] * 4
        _, _, base = run("C", positive)
        for variant in RERANK_VARIANTS:
            row, _, inputs = run(variant, positive)
            self.assertEqual(row["win_sim_ordered_match"], 1.)
            th.testing.assert_close(inputs, base, rtol=0, atol=0)

    def test_behavior_history_and_train_only_scales(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            obs = np.zeros((2, 1, 14), dtype=np.float32)
            obs[:, 0, 0] = [10., 20.]
            obs[:, 0, 12] = 1.
            arrays = {"obs_flat": obs, "actions_behavior": np.zeros((2, 1), np.int32),
                      "actions_reference": np.ones((2, 1), np.int32),
                      "reward_team": np.zeros((2, 1)), "unit_is_alive": np.ones((2, 1)),
                      "unit_team": np.zeros((2, 1)), "done": np.array([0, 1]),
                      "truncation": np.zeros(2), "reset": np.array([1, 0]), "episode_id": np.zeros(2)}
            for key, array in arrays.items():
                np.save(p / f"{key}.npy", array)
            meta = dict(task_id="fixture", record_id=0, seed=0, action_dim=4,
                        unit_keys=["unit_00"], ally_keys=["unit_00"])
            (p / "meta.json").write_text(json.dumps(meta))
            behavior = Records([p], 4, "behavior")
            teacher = Records([p], 4, "reference")
            scales = fit_observation_scale(behavior)
            behavior.observation_scale = teacher.observation_scale = scales
            raw, labelled = behavior.load(0), teacher.load(0)
            np.testing.assert_array_equal(raw.obs, preprocess_obs(obs.copy(), scales))
            np.testing.assert_array_equal(raw.actions, labelled.actions)
            self.assertNotEqual(raw.labels.tolist(), labelled.labels.tolist())
            self.assertEqual(labelled.obs[:, 0, 0].tolist(), [.5, 1.])
            self.assertEqual(labelled.obs[:, 0, 1].tolist(), [0., 0.])
            config = settings(episode_limit=4, observation_scaling=scales)
            model = TABXAgent(config, behavior.schema).eval()
            m1, m2 = [Memory(model, records, config, p / "indices", DEVICE) for records in (behavior, teacher)]
            self.assertEqual(m1.version, m2.version)
            np.testing.assert_array_equal(m1.encode_episodes(model, [raw])[0],
                                          m2.encode_episodes(model, [labelled])[0])

    def test_filtered_search_refills_top50_before_reranking(self):
        config = settings(n_embd=4, n_candidates=50)
        memory = Memory.__new__(Memory)
        memory.config, memory.width, memory.online = config, 4, []
        # The query episode ranks first; row 51 beats the cosine-only cutoff after training rerank.
        cosine = np.r_[1., np.linspace(.999, .981, 49), .97]
        keys = np.column_stack((cosine, np.sqrt(1 - cosine ** 2), np.zeros((51, 2))))
        sources = np.column_stack((np.arange(51), np.zeros(51, dtype=int)))
        index = memory._index(keys)
        memory.offline_index = lambda _: (index, sources)
        memory.offsets = [0, 51]
        memory.returns = np.zeros(51)
        contexts = [episode(1) for _ in sources]
        memory.load_offline = contexts.__getitem__
        q = Query(contexts[0], 0, 0, 0)
        q.trajectory.rewards[:] = 1.
        embedding = np.array([[1., 0., 0., 0.]], dtype=np.float32)
        unfiltered, filtered = Metrics(), Metrics()
        first = memory.retrieve([q], embedding, unfiltered, rng=np.random.default_rng(0), exclude_self=False)
        second = memory.retrieve([q], embedding, filtered, rng=np.random.default_rng(0), exclude_self=True)
        self.assertTrue(any(ep is contexts[0] for ep, _ in first[0]))
        self.assertTrue(any(ep is contexts[-1] for ep, _ in second[0]))
        self.assertEqual(unfiltered.scalars()["self_supervised_action_hits"], 1)
        self.assertEqual(filtered.scalars()["self_supervised_action_hits"], 0)
        self.assertAlmostEqual(filtered.scalars()["1-128/top1_similarity"], .97, places=5)

    def test_online_topk_matches_original_weights_and_order(self):
        config = settings(n_embd=4, return_weight=.8, individual_return_weight=.2)
        memory = Memory.__new__(Memory)
        memory.config, memory.width, memory.offsets = config, 4, [0, 0]
        cosine = np.array([.99, .9, .75])
        vectors = np.column_stack((cosine, np.sqrt(1 - cosine ** 2), np.zeros((3, 2))))
        team = np.array([0., .2, .1])
        individual = np.array([0., -.8, .9])
        examples = [episode(1) for _ in team]
        memory.online = []
        for ep, reward, key, predicted in zip(examples, team, vectors, individual):
            ep.rewards[0] = reward
            memory.online.append((ep, key.reshape(1, 1, 4), np.array([predicted])))
        q = Query(episode(1), 0, 0)
        metrics = Metrics()
        actual = memory.retrieve([q], np.array([[1., 0., 0., 0.]]), metrics, online_limit=3,
                                 rng=SimpleNamespace(random=lambda: .5))[0]
        score = (cosine + 1) / 2 + .8 * (team + 2) / 4 + .2 * (individual + 2) / 4
        expected = np.argsort(-score)[:2]
        self.assertEqual([next(i for i, ep in enumerate(examples) if ep is result) for result, _ in actual],
                         expected.tolist())
        self.assertEqual(metrics.scalars()["1-128/online_hit_ratio"], 1)

    def test_capped_episodes_and_late_candidate_shortage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            record = root / "record-0"
            record.mkdir()
            length = 516
            obs = np.zeros((length, 1, 3), np.float32)
            obs[515] = 9
            flags = np.zeros(length, np.uint8)
            reset, done = flags.copy(), flags.copy()
            reset[[0, 514]] = 1
            done[513] = 1
            record_data = dict(obs_flat=obs, actions_behavior=np.zeros((length, 1), np.int32),
                               reward_team=np.zeros((length, 1), np.float32), unit_is_alive=np.ones((length, 1)),
                               unit_team=np.zeros((length, 1)), done=done, reset=reset, truncation=flags,
                               episode_id=np.r_[np.zeros(514), np.ones(2)])
            for name, values in record_data.items():
                np.save(record / f"{name}.npy", values)
            meta = dict(task_id="fixture", record_id=0, seed=0, action_dim=4,
                        unit_keys=["unit_00"], ally_keys=["unit_00"])
            (record / "meta.json").write_text(json.dumps(meta))
            records = Records([record], 512, "behavior")
            self.assertEqual(records.transitions.tolist(), [128, 128, 128, 128])
            self.assertEqual(records.counts["capped"], 1)
            self.assertEqual(records.counts["incomplete"], 1)
            ep = records.load(0)
            self.assertFalse(ep.terminated[-1])
            config = settings()
            model = TABXAgent(config, records.schema).eval()
            memory = Memory(model, records, config, root / "indices", DEVICE)
            memory.build(model)
            memory.open()
            keys, _ = memory.encode_episodes(model, [ep])
            metrics = Metrics()
            contexts = memory.retrieve([Query(ep, 0, 511, 0)], keys[0, -1, :], metrics,
                                       rng=np.random.default_rng(0))
            self.assertEqual(len(contexts[0]), 1)
            self.assertEqual(metrics.scalars()["385-512/padding_hits"], 1)
            self.assertEqual(metrics.scalars()["385-512/self_episode_hits"], 1)
            config_k1 = config | {"k": 1}
            k1 = TABXAgent(config_k1, records.schema).eval()
            k1.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("DT")}, strict=False)
            self.assertEqual(Memory(k1, records, config_k1, root / "indices", DEVICE).version, memory.version)


if __name__ == "__main__":
    unittest.main()
