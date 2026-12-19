"""Shared settings for TABX evaluation ablations and result comparisons."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class EvalVariant:
    offline_memory: bool
    online_memory: bool
    action_mode: str


EVAL_VARIANTS = {
    "A": EvalVariant(True, True, "decay"),
    "B": EvalVariant(True, False, "decay"),
    "C": EvalVariant(True, False, "greedy"),
    "D": EvalVariant(True, True, "greedy"),
    "E": EvalVariant(False, False, "greedy"),
}
RTG_VARIANTS = {"C-RTG": "C", "E-RTG": "E"}
EVAL_VARIANTS.update({variant: EVAL_VARIANTS[reference] for variant, reference in RTG_VARIANTS.items()})

RERANK_CONTINUOUS = "continuous"
RERANK_WIN_SIGN = "win_sign"
RERANK_SIMILARITY = "similarity_only"
RERANK_MODES = (RERANK_CONTINUOUS, RERANK_WIN_SIGN, RERANK_SIMILARITY)
RERANK_VARIANTS = {"C-Win": RERANK_WIN_SIGN, "C-Sim": RERANK_SIMILARITY}
EVAL_VARIANTS.update({variant: EVAL_VARIANTS["C"] for variant in RERANK_VARIANTS})

RERANK_COMPARISONS = (
    ("continuous_win", RERANK_CONTINUOUS, RERANK_WIN_SIGN),
    ("continuous_sim", RERANK_CONTINUOUS, RERANK_SIMILARITY),
    ("win_sim", RERANK_WIN_SIGN, RERANK_SIMILARITY),
)
TOP1_FIELDS = tuple(f"{name}_top1_match" for name, _, _ in RERANK_COMPARISONS)
OVERLAP_FIELDS = tuple(f"{name}_overlap" for name, _, _ in RERANK_COMPARISONS) + ("win_sim_ordered_match",)

# The same numerators and denominators are used per episode, per task and across tasks.
RETRIEVAL_RATIOS = {
    "retrieval_positive_ratio": ("positive_hits", "retrieved_count"),
    "retrieval_negative_ratio": ("negative_hits", "retrieved_count"),
    "retrieval_same_task_ratio": ("same_task_hits", "retrieved_count"),
    "retrieval_cross_task_ratio": ("cross_task_hits", "retrieved_count"),
    "retrieval_same_unit_type_ratio": ("same_unit_type_hits", "known_unit_type_hits"),
    "retrieval_different_unit_type_ratio": ("different_unit_type_hits", "known_unit_type_hits"),
    "retrieval_high_tier_ratio": ("high_tier_hits", "known_tier_hits"),
    "retrieval_half_tier_ratio": ("half_tier_hits", "known_tier_hits"),
    "retrieval_mean_similarity": ("similarity_sum", "retrieved_count"),
    "retrieval_mean_raw_return": ("raw_return_sum", "retrieved_count"),
    "candidate_positive_ratio": ("positive_candidates", "candidate_count"),
    "candidate_all_positive": ("all_positive_queries", "nonempty_queries"),
    **{name: (f"{name}_sum", "nonempty_queries") for name in TOP1_FIELDS},
    **{name: (f"{name}_sum", "full_topk_queries") for name in OVERLAP_FIELDS},
}
RETRIEVAL_TOTALS = tuple(dict.fromkeys(
    ["retrieval_queries", "padding_hits", "retrieval_shortage_queries"]
    + [field for pair in RETRIEVAL_RATIOS.values() for field in pair]))


def retrieval_rates(totals):
    return {key: totals[num] / totals[den] if totals[den] else None
            for key, (num, den) in RETRIEVAL_RATIOS.items()}


def get_rerank_mode(variant):
    if variant not in EVAL_VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    return RERANK_VARIANTS.get(variant, RERANK_CONTINUOUS)


def reference_variant(variant):
    if variant in RERANK_VARIANTS:
        return "C"
    return RTG_VARIANTS.get(variant, variant)


def rerank_metadata(variant, config):
    if variant not in RERANK_VARIANTS:
        return {}
    mode = get_rerank_mode(variant)
    return dict(rerank_mode=mode, rerank_reference_variant=reference_variant(variant),
                rerank_return_weight=0.0 if mode == RERANK_SIMILARITY else config["return_weight"],
                rerank_n_candidates=config["n_candidates"], rerank_k=config["k"], rerank_version=1)


# P75 of positive High-coach training returns, rounded once to three decimals.
RTG_TRAIN_VERSION = "becfa276fb13b519ce55a04183095645d13fb2fd720b2602568e730c68f67107"
HIGH_WIN_P75 = {"23": 1.617, "130": 1.864, "208": 2.000, "657": 1.258, "4303": 1.710, "5110": 1.436}
RTG_EVAL_TASKS = ("23", "130", "657", "4303", "5110")
RTG_MODE = "high_win_p75"
FIXED_RTG_MODE = "fixed_max_return"


def get_rtg_targets(variant, protocol, train_version):
    if variant not in RTG_VARIANTS:
        return None
    if train_version != RTG_TRAIN_VERSION:
        raise ValueError("Dynamic RTG targets do not match the checkpoint training dataset")
    targets = {}
    for case in protocol["tasks"]:
        task = str(case["task"])
        if task not in HIGH_WIN_P75:
            raise ValueError(f"Missing High-win P75 RTG for task {task}")
        targets[task] = HIGH_WIN_P75[task]
    return targets


def rtg_metadata(variant, targets, max_return):
    """Use data.digest's JSON encoding without importing PyTorch in the reporting scripts."""
    dynamic = targets is not None
    return {
        "rtg": {
            "mode": RTG_MODE if dynamic else FIXED_RTG_MODE,
            "targets": targets,
            "default_initial_rtg": max_return,
            "reference_variant": reference_variant(variant),
            "quantile": 0.75 if dynamic else None,
            "source_tier": "high" if dynamic else None,
            "round_decimals": 3 if dynamic else None,
        },
        "rtg_targets_version": sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest() if dynamic else None,
    }


def check_episode_rtg(row, variant, rtg, *, allow_legacy=False):
    task = str(row["task"])
    targets = rtg["targets"]
    expected = {
        "rtg_mode": rtg["mode"],
        "initial_rtg": targets[task] if targets is not None else rtg["default_initial_rtg"],
        "rtg_reference_variant": rtg["reference_variant"],
    }
    if allow_legacy and targets is None and expected.keys().isdisjoint(row):
        # Historical C/E rows predate all three fields and used config.max_return.
        expected = {}
    expected["eval_variant"] = variant
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{variant} task {task} seed {row['seed']}: expected {key}={value!r}")


def _check_retrieval_totals(row, label, k, pool):
    missing = set(RETRIEVAL_TOTALS).union(RETRIEVAL_RATIOS) - row.keys()
    if missing:
        raise ValueError(f"{label}: missing retrieval fields {sorted(missing)}")
    for field in RETRIEVAL_TOTALS:
        if not field.endswith("_sum") and (type(row[field]) is not int or row[field] < 0):
            raise ValueError(f"{label}: invalid count {field}")
    hits, queries, padding = row["retrieved_count"], row["retrieval_queries"], row["padding_hits"]
    full, nonempty = row["full_topk_queries"], row["nonempty_queries"]
    # Empty queries contribute only padding. Partial queries supply 1 to k-1 real hits.
    partial_hits = hits - full * k
    partial_queries = nonempty - full
    if (hits <= 0 or row.get("offline_hits") != hits or not 0 <= full <= nonempty <= queries
            or hits + padding != queries * k
            or row["retrieval_shortage_queries"] != queries - full
            or not partial_queries <= partial_hits <= partial_queries * (k - 1)
            or not hits <= row["candidate_count"] <= full * pool + partial_hits):
        raise ValueError(f"{label}: inconsistent retrieval counts or padding_hits")
    if (row["same_task_hits"] + row["cross_task_hits"] != hits
            or row["positive_hits"] + row["negative_hits"] > hits
            or row["high_tier_hits"] + row["half_tier_hits"] != row["known_tier_hits"]
            or row["same_unit_type_hits"] + row["different_unit_type_hits"] != row["known_unit_type_hits"]
            or max(row["known_unit_type_hits"], row["known_tier_hits"]) > hits):
        raise ValueError(f"{label}: inconsistent hit breakdown")
    for field, value in retrieval_rates(row).items():
        if row[field] != value:
            raise ValueError(f"{label}: inconsistent {field}")


def check_rerank_results(variant, run, summary, episodes):
    """Validate both saved metadata and the accounting behind weighted retrieval reports."""
    config = run["config"]
    info = rerank_metadata(variant, config)
    if not info or config["max_return"] != 2.0:
        raise ValueError("Invalid reranking ablation settings")
    expected = dict(eval_variant=variant, **info, **rtg_metadata(variant, None, 2.0))
    for meta in (run, summary):
        for field, value in expected.items():
            if field not in meta or meta[field] != value:
                raise ValueError(f"{variant}: unexpected or missing {field}")
    if (summary["episodes"], summary["wins"]) != (len(episodes), sum(r["win"] for r in episodes)):
        raise ValueError(f"{variant}: summary and episodes differ")
    settings = asdict(EVAL_VARIANTS[variant])
    if any(run.get(key) != value for key, value in settings.items()):
        raise ValueError(f"{variant}: invalid memory or action settings")
    expected_row = dict(**info, **settings, sampling_probability=0.0, online_memory_size=0,
                        online_hits=0, online_inserted=False)
    for row in episodes:
        label = f"{variant} task {row['task']} seed {row['seed']}"
        check_episode_rtg(row, variant, expected["rtg"])
        for field, value in expected_row.items():
            if row.get(field) != value:
                raise ValueError(f"{label}: unexpected or missing {field}")
        _check_retrieval_totals(row, label, info["rerank_k"], info["rerank_n_candidates"])


def check_baseline_metadata(baseline, candidate):
    """Require the same evaluation inputs, including the hash when available."""
    fields = ("checkpoint", "optimizer_step", "config", "schema", "train_version",
              "action_labels", "index_version", "enemy_policy", "task_bank_sha256", "tabx_revision")
    if baseline.get("checkpoint_sha256") is not None:
        fields += ("checkpoint_sha256",)
    mismatches = [key for key in fields if key not in baseline or key not in candidate
                  or baseline[key] != candidate[key]]
    if mismatches:
        raise ValueError(f"Evaluation inputs differ from the baseline: {', '.join(mismatches)}")
