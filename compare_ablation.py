"""Compare saved TABX ablations, optionally matching C/E to their dynamic RTG runs."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import sys

from eval_1206 import ablation_protocol, evaluation_run, read, rtg_ablation_protocol
from src.tabx_maicc.ablation import (
    EVAL_VARIANTS, RTG_EVAL_TASKS, RTG_VARIANTS, check_baseline_metadata, check_episode_rtg,
    get_rtg_targets, rtg_metadata,
)


# Each result is reported as the second variant minus the first.
PAIRS = (("A", "B"), ("B", "C"), ("D", "C"), ("A", "D"), ("E", "C"))
RTG_PAIRS = (("C", "C-RTG"), ("E", "E-RTG"), ("E", "C"), ("E-RTG", "C-RTG"))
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


def check_rtg_run(run, metadata, plan, rows):
    variant = metadata["eval_variant"]
    maximum = metadata["config"]["max_return"]
    if maximum != 2.0:
        raise ValueError(f"{run}: RTG comparison requires max_return=2.0")
    targets = get_rtg_targets(variant, plan, metadata["train_version"])
    rtg_info = rtg_metadata(variant, targets, maximum)
    legacy = targets is None and "rtg" not in metadata and "rtg_targets_version" not in metadata
    if not legacy:
        for field, value in rtg_info.items():
            if field not in metadata or metadata[field] != value:
                raise ValueError(f"{run}: unexpected {field} for {variant}")

    expected = {key: metadata[key] for key in ("checkpoint", "optimizer_step", "index_version", "enemy_policy")}
    expected.update(asdict(EVAL_VARIANTS[variant]), sampling_probability=0.0,
                    online_memory_size=0, online_hits=0, online_inserted=False)
    if not metadata["offline_memory"]:
        expected.update(offline_hits=0, retrieved_count=0)
    for key, row in rows.items():
        check_episode_rtg(row, variant, rtg_info["rtg"], allow_legacy=legacy)
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(f"{run}: unexpected {field} for {key}")
        if not row.get("action_trace_sha256"):
            raise ValueError(f"{run}: missing action_trace_sha256 for {key}")
        row.setdefault("initial_rtg", maximum)


def load_runs(baseline_dir, run_dirs, *, rtg=False):
    original_plan = ablation_protocol(baseline_dir)
    plan = rtg_ablation_protocol(baseline_dir) if rtg else original_plan
    baseline_run = evaluation_run(baseline_dir)
    baseline = read(baseline_run / "run.json")
    if (baseline["mode"] != "evaluation" or baseline.get("eval_variant", "A") != "A"
            or baseline["tabx_revision"] != plan["tabx_revision"]):
        raise ValueError(f"{baseline_run}: expected an A evaluation matching the baseline protocol")
    runs = {} if rtg else {"A": load_episodes(baseline_run, plan, baseline=True)}
    allowed = (set(RTG_VARIANTS) | set(RTG_VARIANTS.values()) if rtg
               else set(EVAL_VARIANTS) - set(RTG_VARIANTS) - {"A"})
    checkpoint_hashes = set()
    for directory in run_dirs:
        run = evaluation_run(directory)
        metadata = read(run / "run.json")
        variant = metadata.get("eval_variant")
        if variant not in allowed or variant in runs or metadata.get("mode") != "evaluation":
            raise ValueError(f"{run}: expected distinct evaluations from {sorted(allowed)}, got {variant!r}")
        if any(metadata.get(key) != value for key, value in asdict(EVAL_VARIANTS[variant]).items()):
            raise ValueError(f"{run}: settings do not match variant {variant}")
        check_baseline_metadata(baseline, metadata)
        if not metadata.get("checkpoint_sha256"):
            raise ValueError(f"{run}: missing checkpoint_sha256")
        checkpoint_hashes.add(metadata["checkpoint_sha256"])
        if len(checkpoint_hashes) > 1:
            raise ValueError("Ablation runs have different checkpoint hashes")
        expected_plan = plan if variant in RTG_VARIANTS else original_plan
        if read(run / "eval_protocol.json") != expected_plan:
            raise ValueError(f"{run}: the evaluation protocol differs from the baseline ablation protocol")
        rows = load_episodes(run, expected_plan)
        if rtg:
            # Validate all 120 historical episodes before dropping the unchanged task 208.
            check_rtg_run(run, metadata, expected_plan, rows)
            rows = {key: row for key, row in rows.items() if key[0] in RTG_EVAL_TASKS}
        runs[variant] = rows
    if rtg and set(runs) != allowed:
        raise ValueError("RTG comparison requires C, E, C-RTG and E-RTG")
    return plan, dict(sorted(runs.items()))


def scores(rows):
    ratios = [row["online_hit_ratio"] for row in rows if row["online_hit_ratio"] is not None]
    wins = sum(row["win"] for row in rows)
    timeout_wins = sum(row["win"] and row["timeout"] for row in rows)
    return dict(episodes=len(rows), wins=wins, win_rate=wins / len(rows),
                mean_return=mean(row["return"] for row in rows),
                mean_length=mean(row["episode_length"] for row in rows),
                timeout_rate=mean(row["timeout"] for row in rows),
                timeout_wins=timeout_wins, early_wins=wins - timeout_wins,
                online_hit_ratio=mean(ratios) if ratios else None)


def tables(plan, runs, pairs=PAIRS):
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
    for reference, variant in pairs:
        if reference not in runs or variant not in runs:
            continue
        rows = [(row, runs[variant][key]) for key, row in runs[reference].items()]
        gained = sum(not a["win"] and b["win"] for a, b in rows)
        lost = sum(a["win"] and not b["win"] for a, b in rows)
        both_win = sum(a["win"] and b["win"] for a, b in rows)
        trace_matches = sum(a["action_trace_sha256"] == b["action_trace_sha256"] for a, b in rows)
        traces = [(a, b) for a, b in rows if a["task_episode"] <= 2] if (reference, variant) in TRACE_PAIRS else []
        matches = sum(a["action_trace_sha256"] == b["action_trace_sha256"] for a, b in traces)
        if matches != len(traces):
            print(f"{variant} − {reference}: {matches}/{len(traces)} early action traces matched", file=sys.stderr)
        paired.append(dict(variant=variant, reference=reference, episodes=len(rows),
                           both_win=both_win, both_lose=len(rows) - gained - lost - both_win,
                           wins_gained=gained, wins_lost=lost, net_wins=gained - lost,
                           win_rate_delta=(gained - lost) / len(rows),
                           return_delta=mean(b["return"] - a["return"] for a, b in rows),
                           trace_matches=trace_matches, trace_match_rate=trace_matches / len(rows),
                           early_trace_matches=matches if traces else None,
                           early_trace_checked=len(traces) if traces else None))
    return overall, by_task, by_episode, paired


def paired_episodes(runs, pairs):
    for reference, variant in pairs:
        for (task, seed), a in runs[reference].items():
            b = runs[variant][task, seed]
            yield dict(variant=variant, reference=reference, task=task, seed=seed, task_episode=a["task_episode"],
                       reference_initial_rtg=a["initial_rtg"], initial_rtg=b["initial_rtg"],
                       reference_win=a["win"], win=b["win"], win_delta=int(b["win"]) - int(a["win"]),
                       reference_return=a["return"], variant_return=b["return"], return_delta=b["return"] - a["return"],
                       reference_length=a["episode_length"], episode_length=b["episode_length"],
                       reference_timeout=a["timeout"], timeout=b["timeout"],
                       trace_match=a["action_trace_sha256"] == b["action_trace_sha256"])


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
        if metric == "online_hit_ratio" and not any(EVAL_VARIANTS[v].online_memory for v in variants):
            continue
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

    fig, ax = plt.subplots(figsize=(8, 4.8))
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
    parser.add_argument("--runs", type=Path, nargs="*", default=[], help="Ablation evaluation directories")
    parser.add_argument("--rtg", action="store_true", help="Compare C, E, C-RTG and E-RTG on five matched tasks")
    parser.add_argument("--output", type=Path, required=True, help="Directory for CSVs and plots")
    args = parser.parse_args()
    try:
        plan, runs = load_runs(args.baseline, args.runs, rtg=args.rtg)
        pairs = RTG_PAIRS if args.rtg else PAIRS
        overall, by_task, by_episode, paired = tables(plan, runs, pairs)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "overall.csv", overall, list(overall[0]))
    write_csv(args.output / "by_task.csv", by_task, ["task", *runs])
    write_csv(args.output / "by_episode.csv", by_episode, list(by_episode[0]))
    write_csv(args.output / "paired_comparison.csv", paired,
              ["variant", "reference", "episodes", "both_win", "both_lose", "wins_gained", "wins_lost",
               "net_wins", "win_rate_delta", "return_delta", "trace_matches", "trace_match_rate",
               "early_trace_matches", "early_trace_checked"])
    if args.rtg:
        details = list(paired_episodes(runs, pairs))
        write_csv(args.output / "paired_episodes.csv", details, list(details[0]))
        without_657 = [dict(variant=variant, **scores([r for (task, _), r in rows.items() if task != "657"]))
                       for variant, rows in runs.items()]
        write_csv(args.output / "without_657.csv", without_657, list(overall[0]))
    plots(args.output, list(runs), overall, by_task, by_episode, paired)
    for row in overall:
        print(f"{row['variant']}: {row['wins']}/{row['episodes']} wins ({row['win_rate']:.2%})")
    print(f"Reports saved in {args.output}")


if __name__ == "__main__":
    main()
