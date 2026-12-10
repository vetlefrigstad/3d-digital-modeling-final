"""k-means on a sample of voxels, then a geometric naming of each cluster.

The reference labels are not an input to the names. A diagnostic table of
reference composition is written afterwards and is not read back.
"""

from __future__ import annotations

import logging

import numpy as np
import yaml
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_SETS, LOG_FEATURES, NAMING_FEATURES

log = logging.getLogger(__name__)

CLASS_OTHER = 0
CLASS_LOW = 1
CLASS_TERRAIN = 2
CLASS_BUILDING = 5
CLASS_TREE = 8
CLASS_NAME = {
    CLASS_OTHER: "other",
    CLASS_LOW: "low vegetation",
    CLASS_TERRAIN: "terrain",
    CLASS_BUILDING: "building",
    CLASS_TREE: "tree",
}


def smooth_labels(pred: np.ndarray, centroids: np.ndarray, delta: float, min_agree: int = 14) -> tuple[np.ndarray, int]:
    """One 26-neighbour majority pass.

    A voxel changes only when at least `min_agree` occupied neighbours share
    one class and that class is not the voxel's own. Empty cells are absent
    from `pred` and cast no vote.
    """
    pred = np.asarray(pred).copy()
    ix = np.floor(np.asarray(centroids[:, 0]) / float(delta)).astype(np.int64)
    iy = np.floor(np.asarray(centroids[:, 1]) / float(delta)).astype(np.int64)
    iz = np.floor(np.asarray(centroids[:, 2]) / float(delta)).astype(np.int64)
    ix -= int(ix.min())
    iy -= int(iy.min())
    iz -= int(iz.min())
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    keys = ix + np.int64(nx) * (iy + np.int64(ny) * iz)
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    n = int(keys.size)
    codes = np.array([CLASS_OTHER, CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE], dtype=np.int16)
    code_index = np.full(max(int(codes.max()), int(np.max(pred))) + 1, -1, dtype=np.int16)
    for index, code in enumerate(codes):
        code_index[int(code)] = index
    votes = np.zeros((n, codes.size), dtype=np.uint8)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                query = (ix + dx) + np.int64(nx) * ((iy + dy) + np.int64(ny) * (iz + dz))
                pos = np.clip(np.searchsorted(sorted_keys, query), 0, n - 1)
                hit = sorted_keys[pos] == query
                src = order[pos]
                cols = code_index[np.asarray(pred)[src]]
                keep = hit & (cols >= 0)
                np.add.at(votes, (np.flatnonzero(keep), cols[keep]), 1)
    best = np.argmax(votes, axis=1)
    agreed = votes[np.arange(n), best]
    proposed = codes[best]
    change = (agreed >= int(min_agree)) & (proposed != pred)
    pred[change] = proposed[change]
    return pred, int(change.sum())


def _smooth_self_check() -> None:
    """Fourteen agreeing neighbours can flip the centre. Thirteen cannot."""
    coords = [(x, y, z) for z in range(3) for y in range(3) for x in range(3)]
    centroids = np.array(coords, dtype=np.float64) + 0.5
    centre = coords.index((1, 1, 1))
    others = [index for index in range(len(coords)) if index != centre]
    pred = np.full(len(coords), CLASS_TERRAIN, dtype=np.int16)
    pred[others[:14]] = CLASS_BUILDING
    smoothed, n_changed = smooth_labels(pred, centroids, 1.0, min_agree=14)
    if smoothed[centre] != CLASS_BUILDING or n_changed < 1:
        raise RuntimeError("Smoothing self-check failed to apply a 14-neighbour majority")
    pred = np.full(len(coords), CLASS_TERRAIN, dtype=np.int16)
    pred[others[:13]] = CLASS_BUILDING
    smoothed, _n_changed = smooth_labels(pred, centroids, 1.0, min_agree=14)
    if smoothed[centre] != CLASS_TERRAIN:
        raise RuntimeError("Smoothing self-check flipped a voxel with fewer than 14 votes")


def clustering_feature_names(feature_set: str) -> list[str]:
    try:
        return list(FEATURE_SETS[feature_set])
    except KeyError as exc:
        raise ValueError(f"Unknown feature set {feature_set!r}") from exc


def _design_matrix(features: dict, names: list[str], rows: np.ndarray) -> np.ndarray:
    columns = []
    for name in names:
        column = np.asarray(features[name][rows], dtype=np.float64)
        if name in LOG_FEATURES:
            column = np.log(np.maximum(column, 0.0) + 1e-12)
        columns.append(column)
    matrix = np.column_stack(columns)
    matrix[~np.isfinite(matrix)] = 0.0
    return matrix


def fit_predict(features: dict, valid: np.ndarray, feature_set: str, k: int, sample_size: int, seed: int):
    """Standardise all valid voxels, fit k-means on a sample, predict the rest."""
    names = clustering_feature_names(feature_set)
    rows = np.flatnonzero(valid)
    if rows.size < k:
        raise RuntimeError(f"Only {rows.size} valid voxels, which is fewer than k={k}.")
    matrix = _design_matrix(features, names, rows)
    scaled = StandardScaler().fit_transform(matrix)
    sample_size = int(min(sample_size, rows.size))
    rng = np.random.default_rng(seed)
    if sample_size < rows.size:
        take = rng.choice(rows.size, size=sample_size, replace=False)
    else:
        take = np.arange(rows.size)
    model = KMeans(n_clusters=int(k), random_state=int(seed), n_init=10)
    log.info(
        "k-means k=%d on %d of %d valid voxels, %d features (%s)",
        k,
        take.size,
        rows.size,
        len(names),
        feature_set,
    )
    model.fit(scaled[take])
    sample_labels = model.predict(scaled)
    labels = np.full(valid.shape, -1, dtype=np.int16)
    labels[rows] = sample_labels.astype(np.int16)
    return labels, names, int(take.size)


def _gap_groups(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split cluster means at their largest gap.

    Relative height is bimodal: ground sits well below roofs and crowns.
    A fixed quantile can cut through the elevated group and leave roofs
    unnamed. The largest gap follows that break. A feature whose largest
    gap is only a small fraction of its range is treated as unseparated.
    """
    values = np.asarray(values, dtype=np.float64)
    low = np.zeros(values.shape, dtype=bool)
    high = np.zeros(values.shape, dtype=bool)
    finite_idx = np.flatnonzero(np.isfinite(values))
    if finite_idx.size < 2:
        return low, high
    order = np.argsort(values[finite_idx], kind="mergesort")
    ordered = values[finite_idx][order]
    gaps = np.diff(ordered)
    span = float(ordered[-1] - ordered[0])
    if span < 1e-8 or float(np.max(gaps)) < 0.2 * span:
        return low, high
    cut = int(np.argmax(gaps))
    low[finite_idx[order[: cut + 1]]] = True
    high[finite_idx[order[cut + 1 :]]] = True
    return low, high


def _fmt(value: float) -> str:
    return f"{value:.3g}"


# 45 degrees. 0.31 rad is 18 degrees, which is a roof pitch.
WALL_SLOPE_RAD = 0.785


def _building_reason(values: dict, high: dict) -> str:
    slope = float(values["slope"])
    degrees = float(np.degrees(slope))
    height = f"relative height {_fmt(values['h_rel'])} m"
    linear = ""
    if high.get("linearity"):
        linear = (
            f"high linearity ({_fmt(values['linearity'])}), which on a 1 m roof voxel "
            "comes from the scan lines rather than from a thin object; "
        )
    if slope >= WALL_SLOPE_RAD:
        return (
            f"{linear}{height}, steep slope {_fmt(slope)} rad ({degrees:.0f}°) → building wall"
        )
    return (
        f"{linear}{height}, slope {_fmt(slope)} rad ({degrees:.0f}°) is a roof pitch, not a wall → building roof"
    )


def name_clusters(features: dict, cluster_id: np.ndarray, echo_naming: bool = False) -> list[dict]:
    """Name every cluster from geometric means. Nothing is left as other.

    Order, first match wins: low relative height and low slope is terrain;
    when echo naming is on, a high multi_return_frac is a tree; high scattering
    or omnivariance, relative to the other clusters, is a tree; low vegetation
    only when the cluster is clearly low, rough and not steep; every remaining
    cluster is a building. Reference labels are not read. The echo gap uses the
    same rule as the other naming features.
    """
    names = list(NAMING_FEATURES)
    if "multi_return_frac" in features:
        names.append("multi_return_frac")
    ids = [int(item) for item in np.unique(cluster_id[cluster_id >= 0])]
    means = {name: [] for name in names}
    counts = []
    for cid in ids:
        mask = cluster_id == cid
        counts.append(int(mask.sum()))
        for name in names:
            column = features[name][mask]
            means[name].append(float(np.nanmean(column)) if np.isfinite(column).any() else float("nan"))
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in means.items()}
    flags = {name: _gap_groups(values) for name, values in arrays.items()}
    records = []
    for index, cid in enumerate(ids):
        high = {name: bool(flags[name][1][index]) for name in names}
        low = {name: bool(flags[name][0][index]) for name in names}
        values = {name: float(arrays[name][index]) for name in names}
        if low["h_rel"] and low["slope"]:
            code = CLASS_TERRAIN
            reason = (
                f"low relative height ({_fmt(values['h_rel'])} m) and low slope "
                f"({_fmt(values['slope'])} rad) → terrain"
            )
        elif echo_naming and high.get("multi_return_frac", False):
            code = CLASS_TREE
            reason = (
                f"high multi_return_frac ({_fmt(values['multi_return_frac'])}) "
                "relative to the other clusters → tree"
            )
        elif high["scattering"] or high["omnivariance"]:
            code = CLASS_TREE
            reason = (
                f"high scattering ({_fmt(values['scattering'])}) or omnivariance "
                f"({_fmt(values['omnivariance'])}) relative to the other clusters → tree"
            )
        elif low["h_rel"] and not high["slope"] and not low["scattering"] and not high["planarity"]:
            code = CLASS_LOW
            reason = (
                f"low relative height ({_fmt(values['h_rel'])} m), scattering "
                f"({_fmt(values['scattering'])}) above the flattest clusters and slope "
                f"not steep ({_fmt(values['slope'])} rad) → low vegetation"
            )
        else:
            code = CLASS_BUILDING
            reason = _building_reason(values, high)
        row = {
            "cluster": cid,
            "class_code": int(code),
            "class_name": CLASS_NAME[code],
            "n_voxels": counts[index],
            "reason": reason,
            "means": {name: None if not np.isfinite(arrays[name][index]) else float(arrays[name][index]) for name in names},
        }
        records.append(row)
    return records


def terrain_height_means(features: dict, cluster_id: np.ndarray, mapping: list[dict], valid: np.ndarray) -> dict:
    """Mean relative height of voxels named terrain, before and after despiking."""
    ids = [int(row["cluster"]) for row in mapping if int(row["class_code"]) == CLASS_TERRAIN]
    empty = {"n_voxels": 0, "h_rel_before": None, "h_rel_after": None}
    if not ids or "h_rel" not in features:
        return empty
    mask = np.asarray(valid, dtype=bool) & np.isin(cluster_id, np.asarray(ids))
    if not np.any(mask):
        return empty
    after = float(np.nanmean(features["h_rel"][mask]))
    before = after
    if "h_rel_raw" in features:
        before = float(np.nanmean(features["h_rel_raw"][mask]))
    return {"n_voxels": int(mask.sum()), "h_rel_before": before, "h_rel_after": after}


def apply_names(cluster_id: np.ndarray, mapping: list[dict]) -> np.ndarray:
    pred = np.full(cluster_id.shape, CLASS_OTHER, dtype=np.int16)
    if cluster_id.size == 0 or int(np.max(cluster_id)) < 0:
        return pred
    lookup = np.full(int(np.max(cluster_id)) + 1, CLASS_OTHER, dtype=np.int16)
    for row in mapping:
        lookup[int(row["cluster"])] = int(row["class_code"])
    known = cluster_id >= 0
    pred[known] = lookup[cluster_id[known]]
    return pred


def fill_sparse(cluster_id: np.ndarray, pred: np.ndarray, centroids: np.ndarray, valid: np.ndarray) -> None:
    """Sparse voxels take the cluster and class of the nearest valid centroid."""
    missing = ~valid
    if not np.any(missing):
        return
    if not np.any(valid):
        raise RuntimeError("No valid voxel to propagate labels from.")
    tree = cKDTree(centroids[valid])
    _, nearest = tree.query(centroids[missing], k=1)
    nearest = np.atleast_1d(nearest)
    donors = np.flatnonzero(valid)[nearest]
    cluster_id[missing] = cluster_id[donors]
    pred[missing] = pred[donors]
    log.info("Assigned %d sparse voxels from the nearest valid centroid", int(missing.sum()))


def reference_diagnostic(cluster_id: np.ndarray, majority: np.ndarray, mapping: list[dict]) -> list[dict]:
    """Count majority reference classes per cluster. Not used for naming."""
    rows = []
    codes = [CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE]
    for record in mapping:
        mask = cluster_id == int(record["cluster"])
        total = int(mask.sum())
        counts = {CLASS_NAME[code]: int(np.sum(majority[mask] == code)) for code in codes}
        counts["unassigned"] = int(total - sum(counts.values()))
        rows.append(
            {
                "cluster": int(record["cluster"]),
                "predicted_name": record["class_name"],
                "n_voxels": total,
                "reference_majority_counts": counts,
                "note": "diagnostic only; not used to name the cluster",
            }
        )
    return rows


def write_mapping(path, feature_set: str, clustering_features: list[str], mapping: list[dict], diagnostic: list[dict], sample_size: int, k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "feature_set": feature_set,
        "k": int(k),
        "kmeans_sample_size": int(sample_size),
        "clustering_features": clustering_features,
        "naming_features": list(NAMING_FEATURES)
        + (["multi_return_frac"] if any("multi_return_frac" in str(row.get("reason", "")) for row in mapping) else []),
        "naming_rule": (
            "Every cluster is named from the gap in the cluster means, in this order: "
            "low relative height and low slope → terrain; high scattering or omnivariance "
            "→ tree; low vegetation only when that is clear; otherwise building. "
            "A slope of about 0.31 rad (18°) is a roof pitch, not a wall. "
            "Linearity is a naming feature because scan lines make roof voxels linear. "
            "Reference labels are not used."
            + (
                " When echo naming is on, high multi_return_frac uses the same gap and names a tree after terrain and before the building fallback."
                if any("multi_return_frac" in str(row.get("reason", "")) for row in mapping)
                else ""
            )
        ),
        "clusters": mapping,
        "reference_diagnostic": diagnostic,
    }
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    log.info("Wrote %s", path)


def majority_reference(labels: np.ndarray, inverse: np.ndarray, n_voxels: int) -> np.ndarray:
    """Majority Assignment-1 class inside each voxel. Ties keep the earlier code."""
    codes = (CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE)
    best = np.zeros(n_voxels, dtype=np.int32)
    majority = np.zeros(n_voxels, dtype=np.int16)
    for code in codes:
        counts = np.bincount(inverse, weights=(labels == code).astype(np.float64), minlength=n_voxels)
        take = counts > best
        best[take] = counts[take]
        majority[take] = code
    return majority
