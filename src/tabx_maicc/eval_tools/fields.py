SCHEMA = "tabx-eval-trace-v1"
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "ATTACK", "TURN_RIGHT", "TURN_LEFT", "IDLE"]
OWN = [
    "hp",
    "hp_ratio",
    "x",
    "y",
    "rotation_turns",
    "attack_range",
    "attack_damage",
    "cooldown",
    "cooldown_ratio",
    "radius",
    "mass",
    "sight_turns",
    "alive",
    "speed",
]
OTHER = OWN[:2] + ["relative_x", "relative_y"] + OWN[4:13] + ["ally", "attackable", "speed"]
ZONE = ["type", "relative_x", "relative_y", "axis_x", "axis_y", "effect"]


def fill_value(dtype):
    import numpy as np

    kind = np.dtype(dtype).kind
    defaults = {"b": False, "f": np.nan, "i": -1, "u": 0}
    if kind not in defaults:
        raise TypeError(f"Unsupported trace dtype {dtype}")
    return defaults[kind]
