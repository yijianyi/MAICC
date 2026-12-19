"""Shared settings for TABX evaluation ablations and result comparisons."""

from dataclasses import dataclass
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
            "reference_variant": RTG_VARIANTS.get(variant, variant),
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
