"""在 MAICC 仓库根目录执行 python eval_1206.py smoke、full 或 heldout。"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from src.tabx_maicc.eval_tools.options import DEFAULTS, add_options, options
from src.tabx_maicc.eval_tools.protocol import (
    FULL_SEEDS,
    FULL_TASKS,
    HELDOUT_TASKS,
    SMOKE_SEEDS,
    SMOKE_TASKS,
    build_eval_plan,
    protocol,
    read,
    validate_full_tasks,
)
from src.tabx_maicc.eval_tools.report import check_combat, combat_report, report

__all__ = [
    "FULL_SEEDS",
    "FULL_TASKS",
    "HELDOUT_TASKS",
    "SMOKE_SEEDS",
    "SMOKE_TASKS",
    "build_eval_plan",
    "check_combat",
    "combat_report",
    "protocol",
    "read",
    "report",
    "training_run",
    "validate_full_tasks",
]


BASE = Path("/mnt/cfs/shaopt/data/MARL/yxq/MAICC/1206-32tasks/maicc_runs/medium-RWU3gPLQ")
BANK = Path("/mnt/cfs/shaopt/data/MARL/task_file/1106_tasks_merged_multiagent.json")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full", "heldout"])
    parser.add_argument("--base", type=Path, default=BASE, help="训练输出根目录，也可指定单个训练目录")
    parser.add_argument("--checkpoint", type=Path, help="手动选择训练目录下的 DT 存档")
    parser.add_argument("--task-bank", type=Path, default=BANK)
    add_options(parser, outer=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not Path("src/tabx_maicc/__main__.py").is_file():
        parser.error("请先进入 MAICC 仓库根目录。")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("请使用单进程 Python 启动，不要用多卡 torchrun。")
    checkpoint, run, meta = training_run(args.base, args.checkpoint)
    pin = subprocess.check_output(["git", "ls-tree", "HEAD", "--", "TABX"], text=True).split()
    if len(pin) != 4 or pin[:2] != ["160000", "commit"]:
        parser.error("当前 Git 提交未固定 TABX 子模块。")
    try:
        plan, manifest = build_eval_plan(run, args.mode, pin[2], args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.resume_eval and args.plan_only:
        parser.error("--plan-only excludes --resume-eval")
    root = args.base.resolve() / "eval"
    prefix = f"{args.mode}-{args.action_mode}-{args.seed_mode}-p{args.parallel_tasks}-{checkpoint.stem}-"
    if args.resume_eval:
        out = args.resume_eval.resolve()
    else:
        root.mkdir(exist_ok=True, parents=True)
        out = Path(mkdtemp(prefix=prefix, dir=root))
    for name, value in (("protocol", plan), ("seed_manifest", manifest)):
        path = out / f"{name}.json"
        if args.resume_eval:
            if read(path) != value:
                parser.error(f"Resume mismatch in {path}")
        else:
            path.write_text(json.dumps(value, indent=2) + "\n")
    count = sum(len(t["seeds"]) for t in plan["tasks"])
    print("评估目录", out, flush=True)
    print("计划对局", count)
    if args.plan_only:
        (out / "checks.json").write_text(
            json.dumps(
                {
                    "episodes": count,
                    "checkpoint": str(checkpoint),
                    "training_seed": meta["config"]["seed"],
                    "eval_options": options(args, plan),
                    "validation_hits": 0,
                },
                indent=2,
            )
        )
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "src.tabx_maicc",
        "--device",
        args.device,
        "--evaluate-checkpoint",
        str(checkpoint),
        "--train-records",
        *meta["arguments"]["train_records"],
        "--task-bank",
        str(args.task_bank),
        "--eval-protocol",
        str(out / "protocol.json"),
        "--seed-manifest",
        str(out / "seed_manifest.json"),
        "--results",
        str(out),
    ]
    if meta.get("index_root"):
        cmd.extend(["--index-root", meta["index_root"]])
    for key in (*DEFAULTS, "resume_eval"):
        value = getattr(args, key)
        if value is not None:
            cmd.extend(["--" + key.replace("_", "-"), *map(str, value if isinstance(value, list) else [value])])
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
