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


def name_clusters(features: dict, cluster_id: np.ndarray) -> list[dict]:
    """Name every cluster from geometric means. The same rules are used in every experiment."""
    ids = [int(item) for item in np.unique(cluster_id[cluster_id >= 0])]
    means = {name: [] for name in NAMING_FEATURES}
    counts = []
    for cid in ids:
        mask = cluster_id == cid
        counts.append(int(mask.sum()))
        for name in NAMING_FEATURES:
            column = features[name][mask]
            means[name].append(float(np.nanmean(column)) if np.isfinite(column).any() else float("nan"))
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in means.items()}
    flags = {name: _gap_groups(values) for name, values in arrays.items()}
    records = []
    for index, cid in enumerate(ids):
        high = {name: bool(flags[name][1][index]) for name in NAMING_FEATURES}
        low = {name: bool(flags[name][0][index]) for name in NAMING_FEATURES}
        moderate_scatter = not high["scattering"] and not low["scattering"]
        code = CLASS_OTHER
        reason = "no geometric rule matched → other"
        if (high["scattering"] or high["omnivariance"]) and low["planarity"]:
            code = CLASS_TREE
            reason = (
                f"high scattering ({_fmt(arrays['scattering'][index])}) or omnivariance "
                f"({_fmt(arrays['omnivariance'][index])}) and low planarity "
                f"({_fmt(arrays['planarity'][index])}) → tree"
            )
        elif high["planarity"] and high["slope"] and high["z_range"]:
            code = CLASS_BUILDING
            reason = (
                f"high planarity ({_fmt(arrays['planarity'][index])}), steep slope "
                f"({_fmt(arrays['slope'][index])} rad) and high z-range "
                f"({_fmt(arrays['z_range'][index])} m) → building wall"
            )
        elif high["planarity"] and high["h_rel"]:
            code = CLASS_BUILDING
            reason = (
                f"high planarity ({_fmt(arrays['planarity'][index])}) and high relative height "
                f"({_fmt(arrays['h_rel'][index])} m) → building roof"
            )
        elif high["planarity"] and low["slope"] and low["h_rel"]:
            code = CLASS_TERRAIN
            reason = (
                f"high planarity ({_fmt(arrays['planarity'][index])}), low slope "
                f"({_fmt(arrays['slope'][index])} rad) and low relative height "
                f"({_fmt(arrays['h_rel'][index])} m) → terrain"
            )
        elif low["h_rel"] and moderate_scatter:
            code = CLASS_LOW
            reason = (
                f"low relative height ({_fmt(arrays['h_rel'][index])} m) and moderate scattering "
                f"({_fmt(arrays['scattering'][index])}) → low vegetation"
            )
        row = {
            "cluster": cid,
            "class_code": int(code),
            "class_name": CLASS_NAME[code],
            "n_voxels": counts[index],
            "reason": reason,
            "means": {name: None if not np.isfinite(arrays[name][index]) else float(arrays[name][index]) for name in NAMING_FEATURES},
        }
        records.append(row)
    return records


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
        "naming_features": list(NAMING_FEATURES),
        "naming_rule": (
            "High and low are the two sides of the largest gap in the cluster means. "
            "Reference labels are not used."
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
