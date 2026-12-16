"""Compare the TABX A baseline and selected B–E runs using their saved results."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import sys

from eval_1206 import ablation_protocol, evaluation_run, read
from src.tabx_maicc.ablation import EVAL_VARIANTS, check_baseline_metadata


# Each result is reported as the second variant minus the first.
PAIRS = (("A", "B"), ("B", "C"), ("D", "C"), ("A", "D"), ("E", "C"))
TRACE_PAIRS = {("A", "B"), ("D", "C")}


def load_episodes(run, plan, *, baseline=False):
    with (run / "episodes.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if baseline:
        tasks = {case["task"] for case in plan["tasks"]}
        rows = [row for row in rows if str(row["task"]) in tasks]
    expected = [(case["task"], seed, number) for case in plan["tasks"]
                for number, seed in enumerate(case["seeds"], 1)]
    actual = [(str(row["task"]), row["seed"], row["task_episode"]) for row in rows]
    if actual != expected:
        raise ValueError(f"{run}: missing, duplicate, or out-of-order task/seed/task_episode records")
    return {(task, seed): row for (task, seed, _), row in zip(expected, rows)}


def load_runs(baseline_dir, run_dirs):
    plan = ablation_protocol(baseline_dir)
    baseline_run = evaluation_run(baseline_dir)
    baseline = read(baseline_run / "run.json")
    if (baseline["mode"] != "evaluation" or baseline.get("eval_variant", "A") != "A"
            or baseline["tabx_revision"] != plan["tabx_revision"]):
        raise ValueError(f"{baseline_run}: expected an A evaluation matching the baseline protocol")
    runs = {"A": load_episodes(baseline_run, plan, baseline=True)}
    checkpoint_hashes = set()
    for directory in run_dirs:
        run = evaluation_run(directory)
        metadata = read(run / "run.json")
        variant = metadata.get("eval_variant")
        if variant not in EVAL_VARIANTS or variant in runs or metadata.get("mode") != "evaluation":
            raise ValueError(f"{run}: expected one evaluation each for the supplied B–E variants, got {variant!r}")
        if any(metadata.get(key) != value for key, value in asdict(EVAL_VARIANTS[variant]).items()):
            raise ValueError(f"{run}: settings do not match variant {variant}")
        check_baseline_metadata(baseline, metadata)
        if not metadata.get("checkpoint_sha256"):
            raise ValueError(f"{run}: missing checkpoint_sha256")
        checkpoint_hashes.add(metadata["checkpoint_sha256"])
        if len(checkpoint_hashes) > 1:
            raise ValueError("Ablation runs have different checkpoint hashes")
        if read(run / "eval_protocol.json") != plan:
            raise ValueError(f"{run}: the evaluation protocol differs from the baseline ablation protocol")
        runs[variant] = load_episodes(run, plan)
    return plan, dict(sorted(runs.items()))


def scores(rows):
    ratios = [row["online_hit_ratio"] for row in rows if row["online_hit_ratio"] is not None]
    wins = sum(row["win"] for row in rows)
    return dict(episodes=len(rows), wins=wins, win_rate=wins / len(rows),
                mean_return=mean(row["return"] for row in rows),
                mean_length=mean(row["episode_length"] for row in rows),
                timeout_rate=mean(row["timeout"] for row in rows),
                online_hit_ratio=mean(ratios) if ratios else None)


def tables(plan, runs):
    overall = [dict(variant=variant, **scores(list(rows.values()))) for variant, rows in runs.items()]
    by_task = [dict(task=case["task"], **{
        variant: mean(rows[case["task"], seed]["win"] for seed in case["seeds"])
        for variant, rows in runs.items()
    }) for case in plan["tasks"]]

    by_episode = []
    for variant, rows in runs.items():
        wins = episodes = 0
        for number in range(1, len(plan["tasks"][0]["seeds"]) + 1):
            group = [row for row in rows.values() if row["task_episode"] == number]
            result = scores(group)
            wins += result["wins"]
            episodes += result["episodes"]
            by_episode.append(dict(variant=variant, task_episode=number,
                                   cumulative_win_rate=wins / episodes, **result))

    paired = []
    for reference, variant in PAIRS:
        if reference not in runs or variant not in runs:
            continue
        rows = [(row, runs[variant][key]) for key, row in runs[reference].items()]
        gained = sum(not a["win"] and b["win"] for a, b in rows)
        lost = sum(a["win"] and not b["win"] for a, b in rows)
        both_win = sum(a["win"] and b["win"] for a, b in rows)
        traces = [(a, b) for a, b in rows if a["task_episode"] <= 2] if (reference, variant) in TRACE_PAIRS else []
        matches = sum(a["action_trace_sha256"] == b["action_trace_sha256"] for a, b in traces)
        if matches != len(traces):
            print(f"{variant} − {reference}: {matches}/{len(traces)} early action traces matched", file=sys.stderr)
        paired.append(dict(variant=variant, reference=reference, episodes=len(rows),
                           both_win=both_win, both_lose=len(rows) - gained - lost - both_win,
                           wins_gained=gained, wins_lost=lost, net_wins=gained - lost,
                           win_rate_delta=(gained - lost) / len(rows),
                           return_delta=mean(b["return"] - a["return"] for a, b in rows),
                           early_trace_matches=matches if traces else None,
                           early_trace_checked=len(traces) if traces else None))
    return overall, by_task, by_episode, paired


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plots(output, variants, overall, by_task, by_episode, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=160)
        plt.close(fig)

    for name, metric, label in (("win_rate", "win_rate", "Win rate"),
                                ("reward", "mean_return", "Mean return")):
        fig, ax = plt.subplots()
        bars = ax.bar(variants, [row[metric] for row in overall])
        ax.set(xlabel="Variant", ylabel=label)
        number_format = ".1%" if name == "win_rate" else ".3f"
        ax.bar_label(bars, labels=[format(row[metric], number_format) for row in overall])
        ax.margins(y=.12)
        if name == "win_rate":
            ax.set_ylim(0, 1.08)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        save(fig, name)

    fig, ax = plt.subplots()
    matrix = [[row[variant] for variant in variants] for row in by_task]
    image = ax.imshow(matrix, vmin=0, vmax=1, aspect="auto", cmap="Blues")
    ax.set(xlabel="Variant", ylabel="Task", xticks=range(len(variants)), xticklabels=variants,
           yticks=range(len(by_task)), yticklabels=[row["task"] for row in by_task])
    for y, values in enumerate(matrix):
        for x, value in enumerate(values):
            ax.text(x, y, f"{value:.0%}", ha="center", va="center", color="white" if value > .55 else "black")
    fig.colorbar(image, ax=ax, format=PercentFormatter(1), label="Win rate")
    save(fig, "task_heatmap")

    for name, metric, label, percent in (
        ("cumulative_win_rate", "cumulative_win_rate", "Cumulative win rate", True),
        ("return_by_episode", "mean_return", "Mean return", False),
        ("online_hit_ratio", "online_hit_ratio", "Online hit ratio", True),
    ):
        fig, ax = plt.subplots()
        for variant in variants:
            rows = [row for row in by_episode if row["variant"] == variant]
            if any(row[metric] is not None for row in rows):
                ax.plot([row["task_episode"] for row in rows], [row[metric] for row in rows], label=variant)
        ax.set(xlabel="Episode within task", ylabel=label)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if percent:
            ax.set_ylim(0, 1.03)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if ax.lines:
            ax.legend(title="Variant")
        save(fig, name)

    fig, ax = plt.subplots()
    labels = [f"{row['variant']} − {row['reference']}" for row in paired]
    ax.bar(labels, [row["wins_gained"] for row in paired], label="Gained")
    ax.bar(labels, [-row["wins_lost"] for row in paired], label="Lost")
    ax.set(ylabel="Paired wins gained / lost")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axhline(0, color="0.4", linewidth=.8)
    if paired:
        ax.legend()
    save(fig, "paired_win_changes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Original full A evaluation directory")
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="Ablation evaluation directories for B–E")
    parser.add_argument("--output", type=Path, required=True, help="Directory for CSVs and plots")
    args = parser.parse_args()
    try:
        plan, runs = load_runs(args.baseline, args.runs)
        overall, by_task, by_episode, paired = tables(plan, runs)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "overall.csv", overall, list(overall[0]))
    write_csv(args.output / "by_task.csv", by_task, ["task", *EVAL_VARIANTS])
    write_csv(args.output / "by_episode.csv", by_episode, list(by_episode[0]))
    write_csv(args.output / "paired_comparison.csv", paired,
              ["variant", "reference", "episodes", "both_win", "both_lose", "wins_gained", "wins_lost",
               "net_wins", "win_rate_delta", "return_delta", "early_trace_matches", "early_trace_checked"])
    plots(args.output, list(runs), overall, by_task, by_episode, paired)
    for row in overall:
        print(f"{row['variant']}: {row['wins']}/{row['episodes']} wins ({row['win_rate']:.2%})")
    print(f"Reports saved in {args.output}")


if __name__ == "__main__":
    main()
