"""Reproducible object selection and the precision, recall and F1 scores.

Buildings and trees are connected components on a 1 m raster. A cell is on
when at least half of its points, and at least three points, belong to the
class. Terrain samples are 10 m squares with a high terrain fraction and a
minimum point density, so the river surface is left out. The same objects are
reused for every experiment.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .classify import CLASS_BUILDING, CLASS_LOW, CLASS_NAME, CLASS_OTHER, CLASS_TERRAIN, CLASS_TREE

log = logging.getLogger(__name__)

METRIC_LABELS = [CLASS_OTHER, CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE]
MAIN_LABELS = [CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE]


def _farthest(centroids: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Greedy farthest-point sample. The first index is drawn with the seed."""
    count = centroids.shape[0]
    if count <= k:
        return np.arange(count)
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(0, count))]
    distance = np.full(count, np.inf)
    for _ in range(k - 1):
        last = centroids[selected[-1]]
        step = np.hypot(centroids[:, 0] - last[0], centroids[:, 1] - last[1])
        distance = np.minimum(distance, step)
        selected.append(int(np.argmax(distance)))
    return np.asarray(selected, dtype=np.int64)


def _raster_labels(x, y, labels, class_code: int, raster: float, xmin: float, ymin: float, nx: int, ny: int):
    ix = np.floor((x - xmin) / raster).astype(np.int64)
    iy = np.floor((y - ymin) / raster).astype(np.int64)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = np.zeros(ny * nx, dtype=np.int32)
    np.add.at(flat, iy[inside] * nx + ix[inside], 1)
    class_flat = np.zeros(ny * nx, dtype=np.int32)
    belong = inside & (labels == class_code)
    np.add.at(class_flat, iy[belong] * nx + ix[belong], 1)
    total = flat.reshape(ny, nx)
    owned = class_flat.reshape(ny, nx)
    mask = (owned >= 3) & (owned * 2 >= total) & (total > 0)
    structure = np.ones((3, 3), dtype=int)
    component, n_components = ndimage.label(mask, structure=structure)
    return component, int(n_components), ix, iy, inside


def _component_table(component: np.ndarray, x, y, ix, iy, inside, class_code: int, labels, raster: float, xmin: float, ymin: float) -> pd.DataFrame:
    n_components = int(component.max())
    if n_components == 0:
        return pd.DataFrame()
    area_cells = np.bincount(component.ravel(), minlength=n_components + 1)
    belong = inside & (labels == class_code) & (component[iy, ix] > 0)
    comp_id = component[iy[belong], ix[belong]]
    sum_x = np.bincount(comp_id, weights=x[belong], minlength=n_components + 1)
    sum_y = np.bincount(comp_id, weights=y[belong], minlength=n_components + 1)
    n_class = np.bincount(comp_id, minlength=n_components + 1)
    # Extent from the cells, so an empty edge of the mask is included.
    ys, xs = np.nonzero(component > 0)
    comp_cells = component[ys, xs]
    min_x = np.full(n_components + 1, np.inf)
    max_x = np.full(n_components + 1, -np.inf)
    min_y = np.full(n_components + 1, np.inf)
    max_y = np.full(n_components + 1, -np.inf)
    np.minimum.at(min_x, comp_cells, xmin + xs * raster)
    np.maximum.at(max_x, comp_cells, xmin + (xs + 1) * raster)
    np.minimum.at(min_y, comp_cells, ymin + ys * raster)
    np.maximum.at(max_y, comp_cells, ymin + (ys + 1) * raster)
    rows = []
    for cid in range(1, n_components + 1):
        if n_class[cid] == 0:
            continue
        rows.append(
            {
                "component_id": cid,
                "area_m2": float(area_cells[cid] * raster * raster),
                "centroid_x": float(sum_x[cid] / n_class[cid]),
                "centroid_y": float(sum_y[cid] / n_class[cid]),
                "xmin": float(min_x[cid]),
                "xmax": float(max_x[cid]),
                "ymin": float(min_y[cid]),
                "ymax": float(max_y[cid]),
                "n_class_points": int(n_class[cid]),
            }
        )
    return pd.DataFrame(rows)


def _pick_area(table: pd.DataFrame, bands: list[tuple[float, float]], n_objects: int, seed: int) -> tuple[pd.DataFrame, str]:
    if table.empty:
        return table, "no components"
    note = ""
    chosen = table.iloc[0:0]
    for low, high in bands:
        pool = table[(table["area_m2"] >= low) & (table["area_m2"] <= high)]
        note = f"area {low:.0f}–{high:.0f} m² ({len(pool)} components)"
        if len(pool) >= n_objects or (high == np.inf and len(pool) > 0):
            chosen = pool
            break
        chosen = pool
    if chosen.empty:
        return chosen, note + "; none kept"
    if len(chosen) > n_objects:
        centroids = chosen[["centroid_x", "centroid_y"]].to_numpy()
        take = _farthest(centroids, n_objects, seed)
        chosen = chosen.iloc[take]
    chosen = chosen.sort_values(["centroid_y", "centroid_x"])
    if len(chosen) < n_objects:
        note += f"; only {len(chosen)} available after relaxing the area limits"
    return chosen, note


def _terrain_axes(x, y, size: float):
    """10 m lattice aligned to the point-set minimum. Shared by selection and masking."""
    xmin = float(np.floor(np.min(x) / size) * size)
    ymin = float(np.floor(np.min(y) / size) * size)
    xmax = float(np.max(x))
    ymax = float(np.max(y))
    nx = int(np.floor((xmax - xmin) / size))
    ny = int(np.floor((ymax - ymin) / size))
    return xmin, ymin, nx, ny


def _box_gap_close(table: pd.DataFrame, exclude: pd.DataFrame, radius: float) -> np.ndarray:
    """True when a candidate is within `radius` of a kept object, or the footprints overlap.

    Distance is measured from the candidate centroid to the other footprint.
    A gap between the two boxes would also reject a large neighbour whose
    centroid is far away, and that emptied the 50–5000 m² building band.
    """
    if exclude is None or table.empty or exclude.empty:
        return np.zeros(len(table), dtype=bool)
    cx = table["centroid_x"].to_numpy(dtype=np.float64)
    cy = table["centroid_y"].to_numpy(dtype=np.float64)
    right = exclude[["xmin", "xmax", "ymin", "ymax"]].to_numpy(dtype=np.float64)
    dx = np.maximum(0.0, np.maximum(right[None, :, 0] - cx[:, None], cx[:, None] - right[None, :, 1]))
    dy = np.maximum(0.0, np.maximum(right[None, :, 2] - cy[:, None], cy[:, None] - right[None, :, 3]))
    near = np.hypot(dx, dy).min(axis=1) < float(radius)
    left = table[["xmin", "xmax", "ymin", "ymax"]].to_numpy(dtype=np.float64)
    gap_x = np.maximum(0.0, np.maximum(right[None, :, 0] - left[:, None, 1], left[:, None, 0] - right[None, :, 1]))
    gap_y = np.maximum(0.0, np.maximum(right[None, :, 2] - left[:, None, 3], left[:, None, 2] - right[None, :, 3]))
    overlap = ((gap_x == 0.0) & (gap_y == 0.0)).any(axis=1)
    return near | overlap


def _drop_close(table: pd.DataFrame, exclude: pd.DataFrame | None, radius: float) -> tuple[pd.DataFrame, int]:
    if exclude is None or table.empty:
        return table, 0
    close = _box_gap_close(table, exclude, radius)
    return table.loc[~close].copy(), int(close.sum())


def _terrain_rectangles(x, y, labels, cfg, seed: int | None = None, exclude: pd.DataFrame | None = None, exclude_radius_m: float = 30.0) -> tuple[pd.DataFrame, str]:
    size = float(cfg["evaluation"]["terrain_size_m"])
    n_objects = int(cfg["evaluation"]["n_objects"])
    base_seed = int(cfg["evaluation"]["seed"] if seed is None else seed)
    xmin, ymin, nx, ny = _terrain_axes(x, y, size)
    if nx < 1 or ny < 1:
        return pd.DataFrame(), "tile smaller than one terrain rectangle"
    ix = np.floor((x - xmin) / size).astype(np.int64)
    iy = np.floor((y - ymin) / size).astype(np.int64)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = iy[inside] * nx + ix[inside]
    total = np.bincount(flat, minlength=ny * nx).astype(np.float64)
    terrain = inside & (labels == CLASS_TERRAIN)
    terrain_count = np.bincount(iy[terrain] * nx + ix[terrain], minlength=ny * nx).astype(np.float64)
    fraction = np.divide(terrain_count, total, out=np.zeros_like(total), where=total > 0)
    density = total / (size * size)
    stages = [
        (float(cfg["evaluation"]["terrain_min_fraction"]), float(cfg["evaluation"]["terrain_min_density"])),
        (float(cfg["evaluation"]["terrain_min_fraction"]), 10.0),
        (0.80, 10.0),
        (0.0, 0.0),
    ]
    note = ""
    keep = np.zeros(total.shape, dtype=bool)
    ids = np.array([], dtype=np.int64)
    for min_fraction, min_density in stages:
        keep = (fraction >= min_fraction) & (density >= min_density) & (total > 0)
        ids = np.flatnonzero(keep)
        if exclude is not None and ids.size:
            boxes = pd.DataFrame(
                {
                    "centroid_x": xmin + (ids % nx + 0.5) * size,
                    "centroid_y": ymin + (ids // nx + 0.5) * size,
                    "xmin": xmin + (ids % nx) * size,
                    "xmax": xmin + (ids % nx + 1) * size,
                    "ymin": ymin + (ids // nx) * size,
                    "ymax": ymin + (ids // nx + 1) * size,
                }
            )
            ids = ids[~_box_gap_close(boxes, exclude, exclude_radius_m)]
            note = (
                f"terrain fraction ≥ {min_fraction:.2f} and density ≥ {min_density:.0f} points/m² "
                f"({int(keep.sum())} rectangles, {ids.size} beyond {exclude_radius_m:.0f} m)"
            )
        else:
            note = (
                f"terrain fraction ≥ {min_fraction:.2f} and density ≥ {min_density:.0f} points/m² "
                f"({int(keep.sum())} rectangles)"
            )
        if ids.size >= n_objects:
            break
    if ids.size == 0:
        return pd.DataFrame(), note + "; none kept"
    if ids.size > n_objects:
        centres = np.column_stack(
            (
                xmin + (ids % nx + 0.5) * size,
                ymin + (ids // nx + 0.5) * size,
            )
        )
        ids = ids[_farthest(centres, n_objects, base_seed + 2)]
    order = np.argsort(ids // nx * nx + ids % nx)
    # Sort by northing, then easting, for stable ids.
    centres_y = ymin + (ids // nx) * size
    centres_x = xmin + (ids % nx) * size
    ids = ids[np.lexsort((centres_x, centres_y))]
    rows = []
    for cid in ids:
        col = int(cid % nx)
        row = int(cid // nx)
        rows.append(
            {
                "component_id": int(cid),
                "area_m2": size * size,
                "centroid_x": xmin + (col + 0.5) * size,
                "centroid_y": ymin + (row + 0.5) * size,
                "xmin": xmin + col * size,
                "xmax": xmin + (col + 1) * size,
                "ymin": ymin + row * size,
                "ymax": ymin + (row + 1) * size,
                "n_class_points": int(terrain_count[cid]),
                "n_points": int(total[cid]),
                "terrain_fraction": float(fraction[cid]),
                "density": float(density[cid]),
            }
        )
    if len(rows) < n_objects:
        note += f"; only {len(rows)} available after relaxing the thresholds"
    del order
    return pd.DataFrame(rows), note


def select_objects(
    cloud: dict,
    cfg: dict,
    seed: int | None = None,
    exclude: pd.DataFrame | None = None,
    exclude_radius_m: float = 30.0,
) -> tuple[pd.DataFrame, dict]:
    """Pick evaluation objects. Coordinates in the table are absolute.

    `seed` replaces the config seed for this draw (buildings use `seed`, trees
    `seed + 1`, terrain `seed + 2`). `exclude` drops any candidate whose
    footprint is closer than `exclude_radius_m` to an already chosen object.
    """
    raster = float(cfg["evaluation"]["raster_m"])
    origin = cloud["origin"]
    x = cloud["x"] + origin[0]
    y = cloud["y"] + origin[1]
    labels = cloud["labels"]
    xmin = float(np.floor(x.min() / raster) * raster)
    ymin = float(np.floor(y.min() / raster) * raster)
    xmax = float(x.max())
    ymax = float(y.max())
    nx = int(np.floor((xmax - xmin) / raster)) + 1
    ny = int(np.floor((ymax - ymin) / raster)) + 1
    n_objects = int(cfg["evaluation"]["n_objects"])
    seed = int(cfg["evaluation"]["seed"] if seed is None else seed)
    frames = []
    notes = {}
    specs = (
        ("building", CLASS_BUILDING, [(50, 5000), (20, 10000), (10, 20000), (0, np.inf)], seed),
        ("tree", CLASS_TREE, [(5, 200), (2, 400), (1, 1000), (0, np.inf)], seed + 1),
    )
    for kind, code, bands, kind_seed in specs:
        component, n_components, ix, iy, inside = _raster_labels(
            x, y, labels, code, raster, xmin, ymin, nx, ny
        )
        table = _component_table(component, x, y, ix, iy, inside, code, labels, raster, xmin, ymin)
        table, n_excluded = _drop_close(table, exclude, exclude_radius_m)
        chosen, note = _pick_area(table, bands, n_objects, kind_seed)
        if exclude is not None:
            note += f"; excluded {n_excluded} within {exclude_radius_m:.0f} m"
        notes[kind] = f"{n_components} components; {note}"
        log.info("Selected %d %s objects (%s)", len(chosen), kind, notes[kind])
        if chosen.empty:
            continue
        chosen = chosen.copy()
        chosen.insert(0, "kind", kind)
        chosen["n_points"] = chosen["n_class_points"]
        chosen["terrain_fraction"] = np.nan
        chosen["density"] = np.nan
        frames.append(chosen)
    terrain, terrain_note = _terrain_rectangles(
        x, y, labels, cfg, seed=seed, exclude=exclude, exclude_radius_m=exclude_radius_m
    )
    notes["terrain"] = terrain_note
    log.info("Selected %d terrain objects (%s)", len(terrain), terrain_note)
    if not terrain.empty:
        terrain = terrain.copy()
        terrain.insert(0, "kind", "terrain")
        frames.append(terrain)
    if not frames:
        raise RuntimeError("No evaluation objects could be selected.")
    objects = pd.concat(frames, ignore_index=True)
    ids = []
    counters = {"building": 0, "tree": 0, "terrain": 0}
    for kind in objects["kind"]:
        counters[kind] += 1
        ids.append(f"{kind}_{counters[kind]:02d}")
    objects.insert(0, "object_id", ids)
    columns = [
        "object_id",
        "kind",
        "component_id",
        "centroid_x",
        "centroid_y",
        "xmin",
        "xmax",
        "ymin",
        "ymax",
        "area_m2",
        "n_points",
        "n_class_points",
        "terrain_fraction",
        "density",
    ]
    return objects[columns], notes


def object_mask(cloud: dict, objects: pd.DataFrame, cfg: dict) -> np.ndarray:
    """True for every point that falls inside a selected object footprint."""
    raster = float(cfg["evaluation"]["raster_m"])
    size = float(cfg["evaluation"]["terrain_size_m"])
    origin = cloud["origin"]
    x = cloud["x"] + origin[0]
    y = cloud["y"] + origin[1]
    labels = cloud["labels"]
    mask = np.zeros(x.shape, dtype=bool)
    xmin = float(np.floor(x.min() / raster) * raster)
    ymin = float(np.floor(y.min() / raster) * raster)
    xmax = float(x.max())
    ymax = float(y.max())
    nx = int(np.floor((xmax - xmin) / raster)) + 1
    ny = int(np.floor((ymax - ymin) / raster)) + 1
    for kind, code in (("building", CLASS_BUILDING), ("tree", CLASS_TREE)):
        chosen = objects[objects["kind"] == kind]
        if chosen.empty:
            continue
        component, _, ix, iy, inside = _raster_labels(x, y, labels, code, raster, xmin, ymin, nx, ny)
        wanted = set(int(v) for v in chosen["component_id"])
        cell = np.zeros(x.shape, dtype=np.int32)
        cell[inside] = component[iy[inside], ix[inside]]
        mask |= np.isin(cell, list(wanted))
    terrain = objects[objects["kind"] == "terrain"]
    if not terrain.empty:
        grid_xmin, grid_ymin, tnx, tny = _terrain_axes(x, y, size)
        ix = np.floor((x - grid_xmin) / size).astype(np.int64)
        iy = np.floor((y - grid_ymin) / size).astype(np.int64)
        inside = (ix >= 0) & (ix < tnx) & (iy >= 0) & (iy < tny)
        flat = np.full(x.shape, -1, dtype=np.int64)
        flat[inside] = iy[inside] * tnx + ix[inside]
        mask |= np.isin(flat, terrain["component_id"].to_numpy())
    log.info("Evaluation objects cover %d points", int(mask.sum()))
    return mask


def object_indices(cloud: dict, objects: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    """Point indices inside each selected object, for the small-multiple figures."""
    raster = float(cfg["evaluation"]["raster_m"])
    size = float(cfg["evaluation"]["terrain_size_m"])
    origin = cloud["origin"]
    x = cloud["x"] + origin[0]
    y = cloud["y"] + origin[1]
    labels = cloud["labels"]
    xmin = float(np.floor(x.min() / raster) * raster)
    ymin = float(np.floor(y.min() / raster) * raster)
    xmax = float(x.max())
    ymax = float(y.max())
    nx = int(np.floor((xmax - xmin) / raster)) + 1
    ny = int(np.floor((ymax - ymin) / raster)) + 1
    indices: dict[str, np.ndarray] = {}
    for kind, code in (("building", CLASS_BUILDING), ("tree", CLASS_TREE)):
        chosen = objects[objects["kind"] == kind]
        if chosen.empty:
            continue
        component, _, ix, iy, inside = _raster_labels(x, y, labels, code, raster, xmin, ymin, nx, ny)
        cell = np.zeros(x.shape, dtype=np.int32)
        cell[inside] = component[iy[inside], ix[inside]]
        for object_id, component_id in zip(chosen["object_id"], chosen["component_id"]):
            indices[str(object_id)] = np.flatnonzero(cell == int(component_id))
    terrain = objects[objects["kind"] == "terrain"]
    if not terrain.empty:
        grid_xmin, grid_ymin, tnx, tny = _terrain_axes(x, y, size)
        ix = np.floor((x - grid_xmin) / size).astype(np.int64)
        iy = np.floor((y - grid_ymin) / size).astype(np.int64)
        inside = (ix >= 0) & (ix < tnx) & (iy >= 0) & (iy < tny)
        flat = np.full(x.shape, -1, dtype=np.int64)
        flat[inside] = iy[inside] * tnx + ix[inside]
        for object_id, component_id in zip(terrain["object_id"], terrain["component_id"]):
            indices[str(object_id)] = np.flatnonzero(flat == int(component_id))
    return indices


def score_predictions(reference: np.ndarray, predicted: np.ndarray) -> dict:
    reference = np.asarray(reference)
    predicted = np.asarray(predicted)
    matrix = confusion_matrix(reference, predicted, labels=METRIC_LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        reference,
        predicted,
        labels=MAIN_LABELS,
        zero_division=0,
    )
    per_class = {}
    for index, code in enumerate(MAIN_LABELS):
        per_class[CLASS_NAME[code]] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    return {
        "n_points": int(reference.size),
        "overall_accuracy": float(accuracy_score(reference, predicted)) if reference.size else 0.0,
        "macro_f1": float(np.mean(f1)) if f1.size else 0.0,
        "per_class": per_class,
        "labels": [CLASS_NAME[code] for code in METRIC_LABELS],
        "confusion": matrix.astype(int).tolist(),
    }


def balanced_sample(cloud: dict, objects: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, int]:
    """The same number of points from every object, so a large building does not dominate.

    The count is the smallest object. Draws are without replacement and use the
    evaluation seed, in object-id order, so every experiment sees the same points.
    """
    mapping = object_indices(cloud, objects, cfg)
    keys = [key for key in sorted(mapping) if mapping[key].size]
    if not keys:
        raise RuntimeError("The evaluation objects contain no points.")
    per_object = int(min(mapping[key].size for key in keys))
    rng = np.random.default_rng(int(cfg["evaluation"]["seed"]))
    parts = [rng.choice(mapping[key], size=per_object, replace=False) for key in keys]
    log.info("Balanced sample: %d points from each of %d objects", per_object, len(keys))
    return np.concatenate(parts), per_object


def metrics_frame(score: dict) -> pd.DataFrame:
    labels = score["labels"]
    matrix = np.asarray(score["confusion"], dtype=int)
    frame = pd.DataFrame(matrix, index=[f"ref_{name}" for name in labels], columns=[f"pred_{name}" for name in labels])
    return frame
