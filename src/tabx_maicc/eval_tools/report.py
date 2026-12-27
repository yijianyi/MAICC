"""Reports use business fields shared with legacy evaluation results."""

import csv
import json
import math
from statistics import mean

from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, resolve_spec

from .fields import ATTACK_COUNTS
from .protocol import read


def reward_mode(record, expected=None, field="tabx_reward"):
    identity = record.get(field, {})
    if not isinstance(identity, dict) or (field in record and "mode" not in identity):
        raise ValueError(f"Invalid {field} mode")
    mode = identity.get("mode", record.get("config", {}).get("tabx_reward_mode", LEGACY))
    spec = resolve_spec(mode)
    if (
        expected is not None
        and mode != expected
        or record.get("config", {}).get("tabx_reward_mode", mode) != mode
    ):
        raise ValueError(f"Inconsistent reward mode {mode}, expected {expected}")
    for params in (
        identity,
        identity.get("spec", {}),
        identity.get("reward_spec", {}),
        record.get("reward_spec", {}),
    ):
        for k in spec.keys() & params.keys():
            if params[k] != spec[k]:
                raise ValueError(f"Invalid reward parameter {k}")
    return mode


def stages(rows):
    last = max(r.get("task_episode", 1) for r in rows)
    for kind, ranges in (
        ("episode", [(n, n) for n in range(1, last + 1)]),
        ("early", [(1, 2), (3, 5)]),
        ("block", [(i, i + 4) for i in range(1, last + 1, 5)]),
    ):
        for a, b in ranges:
            selected = [r for r in rows if a <= r.get("task_episode", 1) <= b]
            if selected:
                yield kind, a, b, selected


def attack_summary(rows):
    covered = 0
    for row in rows:
        if not all(row.get(k) is not None for k in ATTACK_COUNTS):
            if row.get("attack_metrics_version") == 2:
                raise ValueError("Missing attack counts")
            continue
        target, ready, chance, blocked, chosen = (row[k] for k in ATTACK_COUNTS)
        if (
            any(type(row[k]) is not int or row[k] < 0 for k in ATTACK_COUNTS)
            or target != chance + blocked
            or not chosen <= chance <= ready
            or row.get("attackable", target) != target
        ):
            raise ValueError("Inconsistent attack counts")
        covered += 1
    result = {
        key: sum(r[key] for r in rows) if all(r.get(key) is not None for r in rows) else None
        for key in (*ATTACK_COUNTS, "attackable")
    }
    result["attack_covered_episodes"] = covered
    result["attack_select_rate"] = (
        result["attack_when_available"] / result["attack_opportunity"]
        if covered == len(rows) and result["attack_opportunity"]
        else None
    )
    return result


def stage_reports(out, groups):
    combat, retrieval = [], []
    for task, episodes in groups.items():
        for kind, a, b, rows in stages(episodes):

            def total(key, rows=rows):
                return sum(r.get(key, 0) for r in rows)

            base = {
                "task": task,
                "group": kind,
                "start": a,
                "end": b,
                "episodes": len(rows),
                "wins": total("win"),
                "win_rate": total("win") / len(rows),
            }
            stats = base | attack_summary(rows)
            for k in (
                "return",
                "episode_length",
                "timeout",
                "ally_alive_ratio",
                "ally_hp_ratio",
                "ally_deaths",
                "enemy_deaths",
            ):
                stats["mean_" + k] = mean(r[k] for r in rows) if all(k in r for r in rows) else None
            for k in (
                "queries",
                "misses",
                "heals",
                "heal_attempts",
                "heal_misses",
                "hits",
                *(f"action_{i}" for i in range(8)),
            ):
                stats[k] = total(k)
            for k in ("entropy", "margin"):
                stats["mean_" + k] = total(k + "_sum") / stats["queries"] if stats["queries"] else None
            combat.append(stats)
            for k in (
                "requested_slots",
                "valid_hits",
                "online_hits",
                "offline_hits",
                "padding",
                "online_eligible",
                "online_selected",
                "same_task_seed_hit",
            ):
                base[k] = total(k)
            for key, denom in (
                ("online_hits", "valid_hits"),
                ("offline_hits", "valid_hits"),
                ("padding", "requested_slots"),
            ):
                ratios = [r[key] / r[denom] for r in rows if r.get(denom)]
                base[key + "_ratio"] = base[key] / base[denom] if base[denom] else None
                base[key + "_episode_mean"] = mean(ratios) if ratios else None
                base[key + "_samples"] = len(ratios)
            retrieval.append(base)
    for name, table in (("stage", combat), ("retrieval", retrieval)):
        with (out / f"{name}_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)


def check_combat(episodes):
    for row in episodes:
        if row.get("reward_mode") != POSITIVE_ALIVE:
            raise ValueError("对局记录的奖励模式与评估版本不一致。")
        won, total = row["win"], row["return"]
        dense, bonus = row["dense_sum"], row["win_bonus"]
        components = [row[name] for name in ("damage_sum", "kill_sum", "alive_sum")]
        if (
            not (total == 2 if won else 0 <= total <= 1)
            or not 0 <= dense <= 1
            or total != dense + bonus
            or (not won and bonus != 0)
            or not all(math.isfinite(v) and v >= 0 for v in components)
            or not math.isclose(sum(components), dense, abs_tol=1e-5)
            or not all(0 <= row[k] <= 1 for k in ("ally_alive_ratio", "ally_hp_ratio"))
            or not all(0 <= row[k] <= 10 for k in ("ally_deaths", "enemy_deaths"))
        ):
            raise ValueError(f"战斗统计与回报不一致，任务 {row['task']}，种子 {row['seed']}")


def combat_report(out, groups):
    with (out / "combat_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task",
                "episodes",
                "wins",
                "win_rate",
                "win_samples",
                "win_ally_alive_ratio",
                "win_ally_hp_ratio",
                "mean_ally_deaths",
                "mean_enemy_deaths",
            ]
        )
        for task, rows in groups.items():
            wins = [row for row in rows if row["win"]]
            writer.writerow(
                [
                    task,
                    len(rows),
                    len(wins),
                    len(wins) / len(rows),
                    len(wins),
                    mean(e["ally_alive_ratio"] for e in wins) if wins else None,
                    mean(e["ally_hp_ratio"] for e in wins) if wins else None,
                    mean(e["ally_deaths"] for e in rows),
                    mean(e["enemy_deaths"] for e in rows),
                ]
            )
    print("战斗统计", out / "combat_metrics.csv")


def report(out, plan):
    (summary_path,) = out.rglob("eval_summary.json")
    summary = read(summary_path)
    with (summary_path.parent / "episodes.jsonl").open(encoding="utf-8") as stream:
        episodes = [json.loads(line) for line in stream if line.strip()]
    expected = [(t["task"], seed) for t in plan["tasks"] for seed in t["seeds"]]
    if [(str(e["task"]), e["seed"]) for e in episodes] != expected:
        raise SystemExit("对局记录和评估协议不一致，请检查输出。")
    numbers = [n for case in plan["tasks"] for n in range(1, len(case["seeds"]) + 1)]
    if any(
        e.get("task_episode", n) != n or not 0 < e["episode_length"] <= 512 or not math.isfinite(e["return"])
        for e, n in zip(episodes, numbers)
    ):
        raise ValueError("Invalid episode number, length or return")
    for e, n in zip(episodes, numbers):
        e.setdefault("task_episode", n)
    if (summary["episodes"], summary["wins"]) != (len(episodes), sum(e["win"] for e in episodes)):
        raise SystemExit("对局记录和胜率汇总不一致。")
    mode = reward_mode(summary)
    run_file = summary_path.parent / "run.json"
    if run_file.is_file():
        run = read(run_file)
        reward_mode(run, mode)
    groups = {"ALL": episodes}
    for case in plan["tasks"]:
        task = case["task"]
        groups[task] = [e for e in episodes if str(e["task"]) == task]
    if mode == POSITIVE_ALIVE:
        check_combat(episodes)
        combat_report(out, groups)
    elif any(e.get("reward_mode", LEGACY) != LEGACY for e in episodes):
        raise ValueError("旧版评估结果含有其他奖励模式的对局。")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "episodes", "wins", "win_rate", "mean_return", "mean_length", "timeout_rate"])
        for task, rows in groups.items():
            wins = sum(e["win"] for e in rows)
            ret = mean(e["return"] for e in rows)
            length = mean(e["episode_length"] for e in rows)
            timeout = mean(e["timeout"] for e in rows)
            writer.writerow([task, len(rows), wins, wins / len(rows), ret, length, timeout])
            if task == "ALL":
                print(
                    f"胜率 {wins}/{len(rows)} = {wins / len(rows):.2%}，平均回报 {ret:.4f}，"
                    f"平均长度 {length:.1f}，超时率 {timeout:.2%}"
                )
    stage_reports(out, groups)
    print("汇总表", out / "metrics.csv")
    print("对局明细和原始评估结果", summary_path.parent)
