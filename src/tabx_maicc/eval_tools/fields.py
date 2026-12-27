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


ATTACK_COUNTS = (
    "target_in_range",
    "attack_ready",
    "attack_opportunity",
    "attack_cooldown_blocked",
    "attack_when_available",
)


def attack_masks(live, attack_type, attackable, legal, actions):
    """One decision per active attacker, irrespective of the number of targets."""
    import numpy as np

    move = ACTIONS.index("ATTACK")
    attackers = np.asarray(live, bool) & (np.asarray(attack_type) != 1)
    in_range = attackers & np.asarray(attackable, bool).any(axis=-1)
    ready = attackers & np.asarray(legal, bool)[..., move]
    opportunity = in_range & ready
    return {
        "target_in_range": in_range,
        "attack_ready": ready,
        "attack_opportunity": opportunity,
        "attack_cooldown_blocked": in_range & ~ready,
        "attack_when_available": opportunity & (np.asarray(actions) == move),
    }


def context_name(task, online, source, agent):
    return f"online-{task}-{source + 1}-{agent}" if online else f"offline-{source}-{agent}"
