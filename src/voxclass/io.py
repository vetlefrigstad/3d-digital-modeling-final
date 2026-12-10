"""LAS reading, the point cache, and the CloudCompare export.

Coordinates are kept as float64 metres relative to the minimum of the point
set in memory. The cache stores float32 residuals from the full-tile minimum
so UTM values do not lose centimetres in float32.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import numpy as np

from .paths import resolve

log = logging.getLogger(__name__)

CACHE_VERSION = 1


def _field(las, name: str) -> np.ndarray:
    wanted = name.lower()
    for dim in las.point_format.dimension_names:
        if dim.lower() == wanted:
            return np.asarray(las[dim])
    raise KeyError(
        f"LAS dimension {name!r} not found. Available: {list(las.point_format.dimension_names)}"
    )


def class_counts(values: np.ndarray) -> dict[int, int]:
    codes, counts = np.unique(values, return_counts=True)
    return {int(code): int(count) for code, count in zip(codes, counts)}


def read_las(path) -> dict:
    import laspy

    path = resolve(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Point cloud not found: {path}. Place the Assignment 1 tile at data/32-1-510-215-63.las."
        )
    log.info("Reading %s", path)
    las = laspy.read(str(path))
    labels = np.rint(_field(las, "class")).astype(np.int16)
    # 8-bit colour sits in the high byte of the uint16 RGB channels.
    red = (np.asarray(las.red) >> 8).astype(np.uint8)
    green = (np.asarray(las.green) >> 8).astype(np.uint8)
    blue = (np.asarray(las.blue) >> 8).astype(np.uint8)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    origin = np.array([x.min(), y.min(), z.min()], dtype=np.float64)
    info = {
        "path": str(path),
        "n_points": int(x.size),
        "class_counts": class_counts(labels),
        "scales": np.asarray(las.header.scales, dtype=np.float64).copy(),
        "offsets": np.asarray(las.header.offsets, dtype=np.float64).copy(),
        "las_size": int(path.stat().st_size),
    }
    del las
    log.info("Tile points=%d  class counts=%s", info["n_points"], info["class_counts"])
    return {
        "x": x - origin[0],
        "y": y - origin[1],
        "z": z - origin[2],
        "labels": labels,
        "red": red,
        "green": green,
        "blue": blue,
        "origin": origin,
        "info": info,
    }


def save_cache(path, cloud: dict) -> None:
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = cloud["info"]
    temporary = path.with_name(path.name + ".partial.npz")
    np.savez_compressed(
        temporary,
        x=cloud["x"].astype(np.float32),
        y=cloud["y"].astype(np.float32),
        z=cloud["z"].astype(np.float32),
        labels=cloud["labels"].astype(np.int16),
        red=cloud["red"],
        green=cloud["green"],
        blue=cloud["blue"],
        origin=np.asarray(cloud["origin"], dtype=np.float64),
        scales=np.asarray(info["scales"], dtype=np.float64),
        offsets=np.asarray(info["offsets"], dtype=np.float64),
        las_path=np.array(str(info["path"])),
        las_size=np.array([info["las_size"]], dtype=np.int64),
        cache_version=np.array([CACHE_VERSION], dtype=np.int16),
    )
    temporary.replace(path)
    log.info("Cached %d points to %s", cloud["x"].size, path)


def _cache_is_valid(path: Path, las_path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            version = int(np.asarray(data["cache_version"]).reshape(-1)[0])
            stored_size = int(np.asarray(data["las_size"]).reshape(-1)[0])
            stored_path = str(np.asarray(data["las_path"]).reshape(-1)[0])
    except (KeyError, OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False
    return (
        version == CACHE_VERSION
        and stored_size == int(las_path.stat().st_size)
        and stored_path == str(las_path)
    )


def load_cache(path) -> dict:
    path = resolve(path)
    with np.load(path, allow_pickle=False) as data:
        labels = np.array(data["labels"])
        cloud = {
            "x": np.array(data["x"], dtype=np.float64),
            "y": np.array(data["y"], dtype=np.float64),
            "z": np.array(data["z"], dtype=np.float64),
            "labels": labels,
            "red": np.array(data["red"]),
            "green": np.array(data["green"]),
            "blue": np.array(data["blue"]),
            "origin": np.array(data["origin"], dtype=np.float64),
            "info": {
                "path": str(np.asarray(data["las_path"]).reshape(-1)[0]),
                "n_points": int(labels.size),
                "class_counts": class_counts(labels),
                "scales": np.array(data["scales"], dtype=np.float64),
                "offsets": np.array(data["offsets"], dtype=np.float64),
                "las_size": int(np.asarray(data["las_size"]).reshape(-1)[0]),
                "from_cache": True,
            },
        }
    log.info("Loaded cached tile with %d points", cloud["x"].size)
    return cloud


def attach_echo(cloud: dict, cfg: dict | None = None) -> None:
    """Add return_number and number_of_returns. The arrays are sensor fields, not the reference."""
    if "return_number" in cloud and "number_of_returns" in cloud:
        return
    cache = resolve("data/echo.npz")
    if cfg is not None:
        cache = resolve(cfg["data"]["cache_path"]).with_name("echo.npz")
    if cache.is_file():
        with np.load(cache) as data:
            return_number = np.array(data["return_number"])
            number_of_returns = np.array(data["number_of_returns"])
    else:
        import laspy

        las_path = cloud["info"]["path"] if cfg is None else str(resolve(cfg["data"]["las_path"]))
        las = laspy.read(las_path)
        return_number = np.asarray(las.return_number).astype(np.uint8)
        number_of_returns = np.asarray(las.number_of_returns).astype(np.uint8)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(cache.name + ".partial.npz")
        np.savez_compressed(temporary, return_number=return_number, number_of_returns=number_of_returns)
        temporary.replace(cache)
        del las
    if return_number.size != cloud["x"].size:
        raise RuntimeError("Echo fields do not match the point cache.")
    cloud["return_number"] = return_number
    cloud["number_of_returns"] = number_of_returns
    log.info(
        "Echo fields: %d multi-return points, %d not the last return",
        int((number_of_returns > 1).sum()),
        int((return_number < number_of_returns).sum()),
    )


def load_points(cfg: dict) -> dict:
    """Load the full tile, using data/points.npz when it still matches the LAS file."""
    las_path = resolve(cfg["data"]["las_path"])
    cache_path = resolve(cfg["data"]["cache_path"])
    if _cache_is_valid(cache_path, las_path):
        return load_cache(cache_path)
    cloud = read_las(las_path)
    save_cache(cache_path, cloud)
    cloud["info"]["from_cache"] = False
    return cloud


def crop_points(cloud: dict, bbox) -> dict:
    """Keep points inside an absolute UTM box. Origin is reset to the crop minimum."""
    if bbox is None:
        return cloud
    xmin, xmax, ymin, ymax = bbox
    origin = cloud["origin"]
    abs_x = cloud["x"] + origin[0]
    abs_y = cloud["y"] + origin[1]
    mask = (abs_x >= xmin) & (abs_x <= xmax) & (abs_y >= ymin) & (abs_y <= ymax)
    if int(mask.sum()) < 100:
        raise RuntimeError(f"The bbox contains only {int(mask.sum())} points.")
    abs_z = cloud["z"] + origin[2]
    new_origin = np.array(
        [abs_x[mask].min(), abs_y[mask].min(), abs_z[mask].min()],
        dtype=np.float64,
    )
    cropped = {
        "x": abs_x[mask] - new_origin[0],
        "y": abs_y[mask] - new_origin[1],
        "z": abs_z[mask] - new_origin[2],
        "labels": cloud["labels"][mask],
        "red": cloud["red"][mask],
        "green": cloud["green"][mask],
        "blue": cloud["blue"][mask],
        "origin": new_origin,
        "info": dict(cloud["info"]),
    }
    cropped["info"]["n_points"] = int(mask.sum())
    cropped["info"]["class_counts"] = class_counts(cropped["labels"])
    cropped["info"]["bbox"] = bbox
    log.info("Cropped to %d points inside %s", cropped["x"].size, bbox)
    return cropped


def absolute_xyz(cloud: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = cloud["origin"]
    return cloud["x"] + origin[0], cloud["y"] + origin[1], cloud["z"] + origin[2]


def write_classified_las(path, cloud: dict, pred: np.ndarray, cluster: np.ndarray) -> None:
    """Write every point with pred, class, cluster and correct. Scales come from the source tile."""
    import laspy

    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = cloud["info"]
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.asarray(info["scales"], dtype=np.float64)
    header.offsets = np.asarray(info["offsets"], dtype=np.float64)
    las = laspy.LasData(header)
    ax, ay, az = absolute_xyz(cloud)
    las.x = ax
    las.y = ay
    las.z = az
    pred = np.asarray(pred, dtype=np.int16)
    cluster = np.asarray(cluster, dtype=np.int16)
    reference = np.asarray(cloud["labels"], dtype=np.int16)
    correct = (pred == reference).astype(np.uint8)
    for name, values, dtype in (
        ("pred", pred, np.int16),
        ("class", reference, np.int16),
        ("cluster", cluster, np.int16),
        ("correct", correct, np.uint8),
    ):
        las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=dtype))
        las[name] = values
    las.write(str(path))
    log.info("Wrote %s (%d points)", path, pred.size)
