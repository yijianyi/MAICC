"""Version contract shared by offline relabeling, training and online evaluation."""

from hashlib import sha256
import json
from pathlib import Path


LEGACY = "legacy"
POSITIVE_ALIVE = "positive_alive_v1"

_POSITIVE_ALIVE_V1 = {
    "mode": POSITIVE_ALIVE,
    "damage_reward": 0.6,
    "kill_reward": 0.2,
    "alive_reward": 0.2,
    "alive_unit_weight": 0.5,
    "alive_hp_weight": 0.5,
    "progress_damage_weight": 0.75,
    "progress_kill_weight": 0.25,
    "use_historical_min_hp": True,
    "initial_mask": "present & alive & hp0 > 0",
    "death": "first time not (alive & hp > 0) within initial mask",
    "hp": "live absolute hp clipped to [0, hp0], otherwise zero",
    "alive_frame": "post_action",
    "dense_reward_max": 1.0,
    "max_return": 2.0,
    "min_return": 0.0,
    "lose_reward": 0.0,
    "dynamic_win_bonus": True,
    "terminal": "done & is_win, including timeout, top up after final dense reward",
    "quantization_bits": 20,
    "quantization": "monotone differences of cumulative float32 progress rounded to nearest even",
}


def resolve_spec(mode):
    if mode == LEGACY:
        return {"mode": LEGACY}
    if mode == POSITIVE_ALIVE:
        return _POSITIVE_ALIVE_V1.copy()
    raise ValueError(f"Unknown TABX reward mode {mode!r}")


def reward_identity(mode):
    spec = json.dumps(resolve_spec(mode), sort_keys=True, separators=(",", ":"), allow_nan=False)
    core = None
    if mode == POSITIVE_ALIVE:
        # Universal newline translation makes a CRLF checkout equivalent to LF.
        source = Path(__file__).with_name("core.py").read_text(encoding="utf-8")
        core = sha256(source.encode("utf-8")).hexdigest()
    return {"mode": mode, "spec_sha256": sha256(spec.encode("utf-8")).hexdigest(), "core_sha256": core}


def validate_reward_identity(identity, mode=None, *, source="TABX reward"):
    """Require an explicit, complete identity matching this checkout and optionally a chosen mode."""
    if not isinstance(identity, dict) or "mode" not in identity:
        raise ValueError(f"{source}: missing reward identity or mode")
    try:
        expected = reward_identity(identity["mode"] if mode is None else mode)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error
    for key, value in expected.items():
        if key not in identity or identity[key] != value:
            raise ValueError(f"{source}: reward {key} expected {value!r}, got {identity.get(key)!r}")
    extra = identity.keys() - expected.keys()
    if extra:
        raise ValueError(f"{source}: unexpected reward fields {sorted(extra)}")
    return expected
