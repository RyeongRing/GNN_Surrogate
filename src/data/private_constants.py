"""Load study-derived constants from an explicitly private, external JSON file."""

import json
import math
import os
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data/private_reporting_constants.json"


def private_constants(group, keys=None):
    """Read one required group; never substitute study values or synthetic defaults.

    Set GNN_SWMM_PRIVATE_CONSTANTS to an alternative authorized JSON path.
    Feature means are ordered dstore_perv, inf_max, inf_min, inf_decay.
    Metric groups use the named keys consumed by the calling figure/diagnostic.
    """
    path = Path(os.environ.get("GNN_SWMM_PRIVATE_CONSTANTS", str(DEFAULT_PATH)))
    if not path.is_file():
        raise FileNotFoundError(f"Supply private study constants at {path}; see docs/DATA_PROTOCOL.md")
    group_value = json.loads(path.read_text(encoding="utf-8"))[group]
    if group == "bellinge_feature_means":
        if not isinstance(group_value, list) or len(group_value) != 4:
            raise ValueError("bellinge_feature_means must contain four ordered values")
        values = group_value
    else:
        if not isinstance(group_value, dict):
            raise ValueError(f"{group} must be an object")
        if keys is not None and not set(keys).issubset(group_value):
            raise ValueError(f"Missing required private constants in {group}")
        group_value = {key: group_value[key] for key in (keys or group_value)}
        values = group_value.values()
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        raise ValueError(f"{group} values must be finite numbers")
    return group_value
