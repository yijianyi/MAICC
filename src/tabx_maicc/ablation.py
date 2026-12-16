"""Shared settings for TABX evaluation ablations and result comparisons."""

from dataclasses import dataclass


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
