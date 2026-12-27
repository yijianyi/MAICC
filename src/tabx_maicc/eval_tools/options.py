"""Shared CLI and validation. Planning must not import tensor runtimes."""

from pathlib import Path

DEFAULTS = {
    "parallel_tasks": 1,
    "action_mode": "decay",
    "trace_level": "summary",
    "trace_tasks": None,
    "trace_episodes": None,
    "dt_query_batch": 16,
}


def add_options(parser, outer=False):
    parser.add_argument("--parallel-tasks", type=int)
    parser.add_argument("--action-mode", choices=("decay", "greedy"))
    parser.add_argument("--dt-query-batch", type=int)
    parser.add_argument("--trace-level", choices=("full", "summary"))
    parser.add_argument("--trace-tasks", nargs="+")
    parser.add_argument("--trace-episodes", type=int, nargs="+")
    parser.add_argument("--resume-eval", type=Path)
    if outer:
        parser.set_defaults(**{**DEFAULTS, "trace_level": "full"})
        parser.add_argument("--seed-mode", choices=("standard", "train"), default="standard")
        parser.add_argument("--selection-seed", type=int, default=1220)
        parser.add_argument("--seed-start", type=int)
        parser.add_argument("--task-ids", nargs="+")
        parser.add_argument("--plan-only", action="store_true")
    else:
        parser.add_argument("--seed-manifest", type=Path)


def subset(values, allowed, label):
    if values is not None and (not values or len(set(values)) != len(values) or set(values) - set(allowed)):
        raise ValueError(f"Invalid or duplicate {label}: {values}")


def options(args, plan):
    opts = {
        k: default if getattr(args, k, None) is None else getattr(args, k) for k, default in DEFAULTS.items()
    }
    for key in ("parallel_tasks", "dt_query_batch"):
        if opts[key] < 1:
            raise ValueError(f"{key} must be positive")
    tasks = {case["task"]: len(case["seeds"]) for case in plan["tasks"]}
    subset(opts["trace_tasks"], tasks, "trace tasks")
    limit = min(tasks[t] for t in opts["trace_tasks"] or tasks)
    subset(opts["trace_episodes"], range(1, limit + 1), "trace episodes")
    if opts["trace_level"] == "summary" and (opts["trace_tasks"] or opts["trace_episodes"]):
        raise ValueError("Trace filters require --trace-level full")
    return dict(opts, slots=min(opts["parallel_tasks"], len(tasks)))


def selected(opts, task, number):
    return (
        opts["trace_level"] == "full"
        and (not opts["trace_tasks"] or task in opts["trace_tasks"])
        and (not opts["trace_episodes"] or number in opts["trace_episodes"])
    )
