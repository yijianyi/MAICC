"""在服务器的 MAICC 仓库根目录运行 TABX 评估或消融实验。"""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys
from tempfile import mkdtemp

from src.tabx_maicc.ablation import (
    EVAL_VARIANTS, RERANK_VARIANTS, RTG_EVAL_TASKS, RTG_VARIANTS, check_episode_rtg,
    check_rerank_results, get_rtg_targets, rerank_metadata, rtg_metadata,
)


BASE = Path("/mnt/cfs/shaopt/data/MARL/yxq/MAICC/1206-32tasks/maicc_runs/medium-RWU3gPLQ")
BANK = Path("/mnt/cfs/shaopt/data/MARL/task_file/1106_tasks_merged_multiagent.json")
ABLATION_TASKS = {"23", "130", "208", "4303", "657", "5110"}
ABLATION_SEEDS = list(range(101, 121))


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


def protocol(run, mode, revision):
    train = read(run / "train_split.json")
    val = read(run / "validation_split.json")
    seen = set(train["episodes_per_task"])
    held = {"275", "647"}
    if mode == "heldout" and held & (seen | set(val["episodes_per_task"])):
        raise SystemExit("275 或 647 在训练或验证数据中，无法作为未见任务评估。")
    if mode == "smoke" and "23" not in seen:
        raise SystemExit("训练清单中没有预定的试跑任务 23，请核对 checkpoint。")
    ids = {"smoke": ["23"], "full": sorted(seen, key=int), "heldout": sorted(held, key=int)}[mode]
    used = {int(key.rsplit("/seed-", 1)[1]) for s in (train, val)
            for key in s["episodes"] if "/seed-" in key}
    seeds = list(range(121, 125) if mode == "smoke" else range(101, 121))
    if used.intersection(seeds):
        raise SystemExit("评估种子与原数据重叠，请检查数据划分。")
    return {"tabx_revision": revision, "physics": "default",
            "tasks": [{"task": task, "seeds": seeds} for task in ids]}


def evaluation_run(directory):
    protocols = list(directory.rglob("eval_protocol.json"))
    if len(protocols) != 1:
        raise ValueError(f"Expected one eval_protocol.json in {directory}, found {len(protocols)}")
    return protocols[0].parent


def ablation_protocol(baseline):
    full = read(evaluation_run(baseline) / "eval_protocol.json")
    selected = [{**case, "task": str(case["task"])} for case in full["tasks"]
                if str(case["task"]) in ABLATION_TASKS]
    if len(selected) != len(ABLATION_TASKS) or {case["task"] for case in selected} != ABLATION_TASKS:
        raise ValueError("Baseline must contain each ablation task exactly once")
    if any(case["seeds"] != ABLATION_SEEDS for case in selected):
        raise ValueError("Ablation tasks must use baseline seeds 101–120 in order")
    if full["physics"] != "default":
        raise ValueError("Ablation requires the default physics preset")
    return {"tabx_revision": full["tabx_revision"], "physics": full["physics"], "tasks": selected}


def rtg_ablation_protocol(baseline):
    plan = ablation_protocol(baseline)
    selected = [case for case in plan["tasks"] if case["task"] in RTG_EVAL_TASKS]
    if tuple(case["task"] for case in selected) != RTG_EVAL_TASKS:
        raise ValueError("Unexpected dynamic RTG task order")
    return {**plan, "tasks": selected}


def print_ablation_plan(variant, plan, baseline):
    settings = EVAL_VARIANTS[variant]
    targets = get_rtg_targets(variant, plan, baseline["train_version"])
    maximum = baseline["config"]["max_return"]
    rtg = rtg_metadata(variant, targets, maximum)["rtg"]
    print(f"Evaluation variant: {variant}\nReference variant: {rtg['reference_variant']}\n"
          f"RTG mode: {rtg['mode']}\nCheckpoint step: {baseline['optimizer_step']}\n"
          f"Offline memory: {settings.offline_memory}\nOnline memory: {settings.online_memory}\n"
          f"Action mode: {settings.action_mode}")
    if variant in RERANK_VARIANTS:
        info = rerank_metadata(variant, baseline["config"])
        print(f"Initial RTG: {maximum:.3f}\nRerank mode: {info['rerank_mode']}\n"
              f"Effective return weight: {info['rerank_return_weight']}\n"
              f"Candidates: {info['rerank_n_candidates']}\nTop-K: {info['rerank_k']}")
    for case in plan["tasks"]:
        task = case["task"]
        initial = targets[task] if targets is not None else maximum
        print(f"Task {task:<5} RTG={initial:.3f}    episodes={len(case['seeds'])}")


def report(out, plan, variant="A"):
    summary_path, = out.rglob("eval_summary.json")
    summary = read(summary_path)
    run = read(summary_path.parent / "run.json")
    with (summary_path.parent / "episodes.jsonl").open(encoding="utf-8") as stream:
        episodes = [json.loads(line) for line in stream if line.strip()]
    expected = [(t["task"], seed, i) for t in plan["tasks"] for i, seed in enumerate(t["seeds"], 1)]
    if [(str(e["task"]), e["seed"], e["task_episode"]) for e in episodes] != expected:
        raise SystemExit("对局记录和评估协议不一致，请检查输出。")
    if variant in RERANK_VARIANTS:
        check_rerank_results(variant, run, summary, episodes)
    else:
        maximum = run["config"]["max_return"]
        targets = get_rtg_targets(variant, plan, run["train_version"])
        expected_meta = dict(eval_variant=variant, **rtg_metadata(variant, targets, maximum))
        if any(meta.get(k) != v for meta in (run, summary) for k, v in expected_meta.items()):
            raise SystemExit("评估编号或 RTG 元数据和计划不一致。")
        for row in episodes:
            check_episode_rtg(row, variant, expected_meta["rtg"])
        if (summary["episodes"], summary["wins"]) != (len(episodes), sum(e["win"] for e in episodes)):
            raise SystemExit("对局记录和胜率汇总不一致。")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "episodes", "wins", "win_rate", "mean_return", "mean_length",
                         "timeout_rate", "initial_rtg"])
        for task in ["ALL"] + [t["task"] for t in plan["tasks"]]:
            rows = [e for e in episodes if task == "ALL" or str(e["task"]) == task]
            wins = sum(e["win"] for e in rows)
            ret = mean(e["return"] for e in rows)
            length = mean(e["episode_length"] for e in rows)
            timeout = mean(e["timeout"] for e in rows)
            initial = "" if task == "ALL" else rows[0]["initial_rtg"]
            writer.writerow([task, len(rows), wins, wins / len(rows), ret, length, timeout, initial])
            if task == "ALL":
                print(f"胜率 {wins}/{len(rows)} = {wins/len(rows):.2%}，平均回报 {ret:.4f}，"
                      f"平均长度 {length:.1f}，超时率 {timeout:.2%}")
    print("汇总表", out / "metrics.csv")
    print("对局明细和原始评估结果", summary_path.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full", "heldout", "ablate"])
    parser.add_argument("--base", type=Path, default=BASE, help="训练输出根目录，也可指定单个训练目录")
    parser.add_argument("--checkpoint", type=Path, help="手动选择训练目录下的 DT 存档")
    parser.add_argument("--task-bank", type=Path, default=BANK)
    parser.add_argument("--variant", choices=EVAL_VARIANTS, help="消融实验编号")
    parser.add_argument("--baseline", type=Path, help="原始 A 组评估目录")
    args = parser.parse_args()
    if args.mode == "ablate":
        if args.variant is None or args.baseline is None:
            parser.error("ablate 需要 --variant 和 --baseline。")
        if args.checkpoint is not None:
            parser.error("ablate 从基线读取 checkpoint，请省略 --checkpoint。")
    elif args.variant is not None or args.baseline is not None:
        parser.error("--variant 和 --baseline 用于 ablate 模式。")
    if not Path("src/tabx_maicc/__main__.py").is_file():
        parser.error("请先进入 MAICC 仓库根目录。")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("请使用单进程 Python 启动，不要用多卡 torchrun。")
    baseline_meta_path = None
    if args.mode == "ablate":
        try:
            baseline_meta_path = evaluation_run(args.baseline) / "run.json"
            baseline = read(baseline_meta_path)
            if baseline["mode"] != "evaluation" or baseline.get("eval_variant", "A") != "A":
                raise ValueError("--baseline must be an A evaluation")
            plan = (rtg_ablation_protocol(args.baseline) if args.variant in RTG_VARIANTS
                    else ablation_protocol(args.baseline))
            print_ablation_plan(args.variant, plan, baseline)
            checkpoint, _, train_meta = training_run(args.base, Path(baseline["checkpoint"]))
            records = baseline["arguments"]["train_records"]
            index = baseline["arguments"].get("index_root") or train_meta["index_root"]
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
    else:
        checkpoint, run, meta = training_run(args.base, args.checkpoint)
        records = meta["arguments"]["train_records"]
        index = meta["index_root"]
    for path in [args.task_bank, *map(Path, records)]:
        if not path.exists():
            parser.error(f"服务器上找不到 {path}")
    pin = subprocess.check_output(["git", "ls-tree", "HEAD", "--", "TABX"], text=True).split()
    if len(pin) != 4 or pin[:2] != ["160000", "commit"]:
        parser.error("当前 Git 提交未固定 TABX 子模块。")
    if baseline_meta_path is None:
        plan = protocol(run, args.mode, pin[2])
    elif plan["tabx_revision"] != pin[2]:
        parser.error(f"基线使用 TABX {plan['tabx_revision']}，当前提交固定为 {pin[2]}。")
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path.cwd()))
    from src.tabx_maicc.evaluate import tabx_source
    tabx_source(Path("TABX"), pin[2])
    import jax, chex, flax
    print("JAX", jax.__version__, "Chex", chex.__version__, "Flax", flax.__version__)
    root = args.base.resolve() / "eval"
    root.mkdir(exist_ok=True, parents=True)
    prefix = f"ablate-{args.variant}" if args.mode == "ablate" else args.mode
    out = Path(mkdtemp(prefix=f"{prefix}-{checkpoint.stem}-", dir=root))
    protocol_file = out / "protocol.json"
    protocol_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    cmd = [sys.executable, "-u", "-m", "src.tabx_maicc", "--device", "cuda",
           "--evaluate-checkpoint", str(checkpoint), "--train-records", *records,
           "--index-root", index, "--task-bank", str(args.task_bank),
           "--eval-protocol", str(protocol_file), "--results", str(out)]
    if baseline_meta_path is not None:
        cmd.extend(["--eval-variant", args.variant, "--eval-baseline-run", str(baseline_meta_path)])
    print("评估目录", out)
    print("Total episodes:", sum(len(t["seeds"]) for t in plan["tasks"]))
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    report(out, plan, args.variant or "A")


if __name__ == "__main__":
    main()
