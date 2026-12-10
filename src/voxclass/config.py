"""YAML config loading."""

from copy import deepcopy

import yaml


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def bbox_from_cfg(cfg: dict):
    """Return (xmin, xmax, ymin, ymax) or None when the whole tile is used."""
    box = cfg.get("data", {}).get("bbox")
    if not box:
        return None
    values = [box.get("xmin"), box.get("xmax"), box.get("ymin"), box.get("ymax")]
    if any(value is None for value in values):
        return None
    xmin, xmax, ymin, ymax = (float(value) for value in values)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid bbox: {box}")
    return xmin, xmax, ymin, ymax


def feature_set_name(cfg: dict) -> str:
    name = str(cfg.get("features", {}).get("set", "b"))
    allowed = {"a", "b", "c", "b+echo", "b+ms"}
    if name not in allowed:
        raise ValueError(f"features.set must be one of {sorted(allowed)}, got {name!r}")
    return name


def with_overrides(cfg: dict, **kwargs) -> dict:
    """Shallow copy with dotted overrides such as voxel__size=1.0."""
    out = deepcopy(cfg)
    for key, value in kwargs.items():
        node = out
        parts = key.split("__")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out
