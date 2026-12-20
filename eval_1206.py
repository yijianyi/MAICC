"""在 MAICC 仓库根目录执行 python eval_1206.py smoke、full 或 heldout。"""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys
from tempfile import mkdtemp

from src.tabx_reward.spec import LEGACY, POSITIVE_ALIVE, reward_identity, validate_reward_identity


BASE = Path("/mnt/cfs/shaopt/data/MARL/yxq/MAICC/1206-32tasks/maicc_runs/medium-RWU3gPLQ")
BANK = Path("/mnt/cfs/shaopt/data/MARL/task_file/1106_tasks_merged_multiagent.json")

FULL_TASKS = (
    "23", "25", "130", "147", "173",
    "208", "329", "357", "373", "382",
    "383", "396", "403", "419", "426",
    "492", "520", "523", "651", "657",
    "1340", "2583", "2619", "3068", "4303",
    "4714", "5030", "5110", "5869", "6481",
)
HELDOUT_TASKS = ("275", "647")
SMOKE_TASKS = ("23",)
FULL_SEEDS = tuple(range(101, 121))
SMOKE_SEEDS = tuple(range(121, 125))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_run(base, checkpoint):
    if checkpoint is None:
        paths = set()
        for path in base.rglob("run.json"):
            meta = read(path)
            if meta.get("mode") == "train" and meta.get("final_checkpoint"):
                paths.add(Path(meta["final_checkpoint"]).resolve())
        if len(paths) != 1:
            for path in sorted(paths):
                print(path)
            raise SystemExit(f"在 {base} 找到 {len(paths)} 个最终存档。请用 --checkpoint 指定 DT 的 .pt 文件。")
        checkpoint = paths.pop()
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise SystemExit(f"找不到完整的 DT 存档 {checkpoint}")
    run = checkpoint.parent.parent.parent
    if checkpoint.parent != run / "dt" / "checkpoints" or not (run / "run.json").is_file():
        raise SystemExit("请选择原训练目录的 dt/checkpoints/XXXXXXXX.pt 文件。")
    return checkpoint, run, read(run / "run.json")


def validate_full_tasks(split, name):
    counts = split["episodes_per_task"]
    expected, actual = set(FULL_TASKS), set(counts)
    if actual != expected:
        raise SystemExit(f"{name} 与原始 1206 评估任务不一致。缺少任务 {sorted(expected - actual)}，"
                         f"额外任务 {sorted(actual - expected)}。")
    for task, count in counts.items():
        if type(count) is not int or count <= 0:
            raise SystemExit(f"{name} 任务 {task} 没有有效轨迹。")

    # The 1206 HDF5 keys encode h5/<task>/<tier>/<checkpoint>/seed-<seed>.
    observed = Counter()
    for key in split["episodes"]:
        parts = key.split("/") if isinstance(key, str) else []
        if (len(parts) != 5 or parts[0] != "h5" or not parts[4].startswith("seed-")
                or not parts[4][5:].isdecimal()):
            raise SystemExit(f"{name} 中的 HDF5 轨迹编号无效 {key!r}。")
        observed[parts[1]] += 1
    if observed != counts:
        different = sorted(task for task in expected | observed.keys() if observed[task] != counts.get(task))
        raise SystemExit(f"{name} 的 episodes 与 episodes_per_task 计数不一致，涉及任务 {different}。")


def protocol(run, mode, revision):
    train = read(run / "train_split.json")
    val = read(run / "validation_split.json")
    seen = set(train["episodes_per_task"])
    if mode == "full":
        validate_full_tasks(train, "train")
        validate_full_tasks(val, "validation")
        ids, seeds = FULL_TASKS, FULL_SEEDS
    elif mode == "smoke":
        if not set(SMOKE_TASKS).issubset(seen):
            raise SystemExit("训练清单中没有预定的试跑任务 23，请核对 checkpoint。")
        ids, seeds = SMOKE_TASKS, SMOKE_SEEDS
    elif mode == "heldout":
        overlap = set(HELDOUT_TASKS) & (seen | set(val["episodes_per_task"]))
        if overlap:
            raise SystemExit(f"未见任务出现在训练或验证数据中 {sorted(overlap)}。")
        ids, seeds = HELDOUT_TASKS, FULL_SEEDS
    else:
        raise ValueError(f"Unknown evaluation mode {mode}")

    used = {int(key.rsplit("/seed-", 1)[1]) for s in (train, val)
            for key in s["episodes"] if "/seed-" in key}
    overlap = used.intersection(seeds)
    if overlap:
        raise SystemExit(f"评估种子与原数据重叠 {sorted(overlap)}，请检查数据划分。")
    return {"tabx_revision": revision, "physics": "default",
            "tasks": [{"task": task, "seeds": list(seeds)} for task in ids]}


def check_combat(episodes):
    for row in episodes:
        if row.get("reward_mode") != POSITIVE_ALIVE:
            raise ValueError("对局记录的奖励模式与评估版本不一致。")
        won, total = row["win"], row["return"]
        dense, bonus = row["dense_sum"], row["win_bonus"]
        components = [row[name] for name in ("damage_sum", "kill_sum", "alive_sum")]
        if (not (total == 2 if won else 0 <= total <= 1) or not 0 <= dense <= 1
                or total != dense + bonus or (not won and bonus != 0)
                or not all(math.isfinite(v) and v >= 0 for v in components)
                or not math.isclose(sum(components), dense, abs_tol=1e-5)
                or not all(0 <= row[k] <= 1 for k in ("ally_alive_ratio", "ally_hp_ratio"))
                or not all(0 <= row[k] <= 10 for k in ("ally_deaths", "enemy_deaths"))):
            raise ValueError(f"战斗统计与回报不一致，任务 {row['task']}，种子 {row['seed']}")


def combat_report(out, groups):
    with (out / "combat_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "episodes", "wins", "win_rate", "win_samples", "win_ally_alive_ratio",
                         "win_ally_hp_ratio", "mean_ally_deaths", "mean_enemy_deaths"])
        for task, rows in groups.items():
            wins = [row for row in rows if row["win"]]
            writer.writerow([task, len(rows), len(wins), len(wins) / len(rows), len(wins),
                             mean(e["ally_alive_ratio"] for e in wins) if wins else None,
                             mean(e["ally_hp_ratio"] for e in wins) if wins else None,
                             mean(e["ally_deaths"] for e in rows), mean(e["enemy_deaths"] for e in rows)])
    print("战斗统计", out / "combat_metrics.csv")


def report(out, plan):
    summary_path, = out.rglob("eval_summary.json")
    summary = read(summary_path)
    with (summary_path.parent / "episodes.jsonl").open(encoding="utf-8") as stream:
        episodes = [json.loads(line) for line in stream if line.strip()]
    expected = [(t["task"], seed) for t in plan["tasks"] for seed in t["seeds"]]
    if [(str(e["task"]), e["seed"]) for e in episodes] != expected:
        raise SystemExit("对局记录和评估协议不一致，请检查输出。")
    if (summary["episodes"], summary["wins"]) != (len(episodes), sum(e["win"] for e in episodes)):
        raise SystemExit("对局记录和胜率汇总不一致。")
    identity = validate_reward_identity(summary.get("tabx_reward", reward_identity(LEGACY)), source=summary_path)
    run_file = summary_path.parent / "run.json"
    if run_file.is_file():
        run = read(run_file)
        validate_reward_identity(run.get("tabx_reward", reward_identity(LEGACY)), identity["mode"], source=run_file)
    groups = {"ALL": episodes}
    for case in plan["tasks"]:
        task = case["task"]
        groups[task] = [e for e in episodes if str(e["task"]) == task]
    if identity["mode"] == POSITIVE_ALIVE:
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
                print(f"胜率 {wins}/{len(rows)} = {wins/len(rows):.2%}，平均回报 {ret:.4f}，"
                      f"平均长度 {length:.1f}，超时率 {timeout:.2%}")
    print("汇总表", out / "metrics.csv")
    print("对局明细和原始评估结果", summary_path.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full", "heldout"])
    parser.add_argument("--base", type=Path, default=BASE, help="训练输出根目录，也可指定单个训练目录")
    parser.add_argument("--checkpoint", type=Path, help="手动选择训练目录下的 DT 存档")
    parser.add_argument("--task-bank", type=Path, default=BANK)
    args = parser.parse_args()
    if not Path("src/tabx_maicc/__main__.py").is_file():
        parser.error("请先进入 MAICC 仓库根目录。")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("请使用单进程 Python 启动，不要用多卡 torchrun。")
    checkpoint, run, meta = training_run(args.base, args.checkpoint)
    records = meta["arguments"]["train_records"]
    index = meta["index_root"]
    for path in [args.task_bank, *map(Path, records)]:
        if not path.exists():
            parser.error(f"服务器上找不到 {path}")
    pin = subprocess.check_output(["git", "ls-tree", "HEAD", "--", "TABX"], text=True).split()
    if len(pin) != 4 or pin[:2] != ["160000", "commit"]:
        parser.error("当前 Git 提交未固定 TABX 子模块。")
    plan = protocol(run, args.mode, pin[2])
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path.cwd()))
    from src.tabx_maicc.evaluate import tabx_source
    tabx_source(Path("TABX"), pin[2])
    import jax, chex, flax
    print("JAX", jax.__version__, "Chex", chex.__version__, "Flax", flax.__version__)
    root = args.base.resolve() / "eval"
    root.mkdir(exist_ok=True, parents=True)
    out = Path(mkdtemp(prefix=f"{args.mode}-{checkpoint.stem}-", dir=root))
    protocol_file = out / "protocol.json"
    protocol_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    cmd = [sys.executable, "-u", "-m", "src.tabx_maicc", "--device", "cuda",
           "--evaluate-checkpoint", str(checkpoint), "--train-records", *records,
           "--index-root", index, "--task-bank", str(args.task_bank),
           "--eval-protocol", str(protocol_file), "--results", str(out)]
    print("评估目录", out)
    print("计划对局", sum(len(t["seeds"]) for t in plan["tasks"]))
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    report(out, plan)


if __name__ == "__main__":
    main()
