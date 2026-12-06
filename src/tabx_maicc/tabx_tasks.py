"""Adapt task-bank JSON to the reset parameters of the pinned TABX environment."""

import json
from pathlib import Path

import numpy as np


def load_task_params(path, task_ids, physics):
    import jax.numpy as jnp
    from src.tabx.config import TABXConfig
    from src.tabx.physics.utils import load_physics_params_from_json
    from src.tabx.scenarios.scenario import VectorizedScenario, ZoneScenario
    from src.tabx.scenarios.utils import generate_padded_unit_scenario, generate_padded_zone_scenario

    with Path(path).open(encoding="utf-8") as stream:
        bank = json.load(stream)
    if bank.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported TABX task bank schema version: {bank.get('schema_version')!r}")

    layout = bank["manifest"]["schema"]
    limits = tuple(layout[key] for key in ("max_n_ally", "max_n_enemy", "max_n_zone"))
    if limits != (10, 10, 10):
        raise ValueError(f"Expected 10 ally, 10 enemy and 10 zone slots in {path}, found {limits}")
    n_ally, n_enemy, n_zone = limits
    config = TABXConfig(max_n_ally=n_ally, max_n_enemy=n_enemy, max_n_zone=n_zone)

    tasks = {}
    for task in bank["tasks"]:
        task_id = str(task["task_id"])
        if task_id in task_ids:
            if task_id in tasks:
                raise ValueError(f"Duplicate task_id {task_id!r} in {path}")
            tasks[task_id] = task
    missing = task_ids - tasks.keys()
    if missing:
        raise ValueError(f"Tasks missing from {path}: {', '.join(sorted(missing))}")

    physics_params = load_physics_params_from_json(physics)
    params = {}
    for task_id, task in tasks.items():
        raw_units = dict(task["scenario"])
        if "body_radii" in raw_units:
            raw_units.setdefault("body_radiuss", raw_units.pop("body_radii"))
        teams = np.asarray(raw_units["teams"]).reshape(-1)
        allies = int(np.count_nonzero(teams == 0))
        enemies = len(teams) - allies
        # TABX's official padding splits the scenario into contiguous team blocks.
        if (not 0 < allies <= n_ally or not 0 < enemies <= n_enemy
                or not (teams[:allies] == 0).all() or not (teams[allies:] == 1).all()):
            raise ValueError(f"Invalid ally/enemy slots in TABX task {task_id!r}")

        units = VectorizedScenario(**{key: jnp.asarray(value) for key, value in raw_units.items()})

        raw_zones = task["zone_scenario"]
        zones = int(raw_zones["n_zone"])
        if not 0 <= zones <= n_zone:
            raise ValueError(f"Invalid zone count {zones} in TABX task {task_id!r}")
        # JSON encodes a void scenario as empty lists, losing the feature axis.
        zone_scenario = ZoneScenario(
            n_zone=jnp.asarray([[zones]], dtype=jnp.int32),
            zone_type=jnp.asarray(raw_zones["zone_type"], dtype=jnp.int32).reshape(zones, 1),
            position=jnp.asarray(raw_zones["position"], dtype=jnp.float32).reshape(zones, 2),
            axes=jnp.asarray(raw_zones["axes"], dtype=jnp.float32).reshape(zones, 2),
            effect_value=jnp.asarray(raw_zones["effect_value"], dtype=jnp.float32).reshape(zones, 1),
        )
        params[task_id] = {
            "scenario": generate_padded_unit_scenario(units, n_ally, n_enemy),
            "zone_scenario": generate_padded_zone_scenario(zone_scenario, n_zone),
            "physics_params": physics_params,
        }
    return params, config
