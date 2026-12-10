"""Geometric features per voxel, plus neighbourhood features on a 1 m raster.

Eigenvalues are clipped at 1e-12 and ordered λ1 ≥ λ2 ≥ λ3. The covariance is
the population covariance, so the plane residual equals λ3.

Neighbourhood features are not taken from the voxel column. A 1 m column
under a roof has no returns, so a flat roof would look like terrain. Relative
height uses a wide horizontal window. Z-range and the density ratio use a
vertical cylinder a few metres across. Both radii are configuration parameters.
The sphere count is a sum over 1 m bins, which is an approximation.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from .ground import build_dtm

log = logging.getLogger(__name__)

EIGEN_FEATURES = [
    "linearity",
    "planarity",
    "scattering",
    "omnivariance",
    "anisotropy",
    "eigenentropy",
    "sum_eigen",
    "change_curvature",
]
GEOMETRIC_FEATURES = EIGEN_FEATURES + [
    "slope",
    "residual",
    "std_plane",
    "z_range",
    "density_ratio",
    "h_rel",
]
ALL_FEATURES = GEOMETRIC_FEATURES + ["hag", "exg"]
ECHO_FEATURES = ["multi_return_frac", "nonlast_frac"]
MULTISCALE_FEATURES = [f"ms_{name}" for name in EIGEN_FEATURES]
FEATURE_SETS = {
    "a": list(EIGEN_FEATURES),
    "b": list(GEOMETRIC_FEATURES),
    "c": list(ALL_FEATURES),
    "b+echo": list(GEOMETRIC_FEATURES) + ECHO_FEATURES,
    "b+ms": list(GEOMETRIC_FEATURES) + MULTISCALE_FEATURES,
}
NAMING_FEATURES = [
    "linearity",
    "planarity",
    "scattering",
    "omnivariance",
    "slope",
    "h_rel",
    "z_range",
    "density_ratio",
]
# Saved with the voxel cache but never used to cluster or to name a cluster.
RAW_HEIGHT_FEATURE = "h_rel_raw"
SAVED_FEATURES = ALL_FEATURES + [RAW_HEIGHT_FEATURE]
LOG_FEATURES = {"sum_eigen", "omnivariance", "residual"}
EPS = 1e-12


def eigen_quantities(evals_asc: np.ndarray, evecs: np.ndarray) -> dict[str, np.ndarray]:
    """evals_asc from np.linalg.eigh (ascending). evecs columns match that order."""
    evals = np.clip(evals_asc[..., ::-1], EPS, None)
    evecs = evecs[..., ::-1]
    lam1, lam2, lam3 = evals[..., 0], evals[..., 1], evals[..., 2]
    total = lam1 + lam2 + lam3
    proportion = evals / total[..., None]
    normal = evecs[..., 2]
    slope = np.arccos(np.clip(np.abs(normal[..., 2]), 0.0, 1.0))
    return {
        "linearity": (lam1 - lam2) / lam1,
        "planarity": (lam2 - lam3) / lam1,
        "scattering": lam3 / lam1,
        "omnivariance": np.cbrt(lam1 * lam2 * lam3),
        "anisotropy": (lam1 - lam3) / lam1,
        "eigenentropy": -np.sum(proportion * np.log(proportion), axis=-1),
        "sum_eigen": total,
        "change_curvature": lam3 / total,
        "slope": slope,
        "residual": lam3,
        "std_plane": np.sqrt(lam3),
        "lambda": evals,
    }


def self_check() -> None:
    """Known shapes: a horizontal plane, a vertical line, and a round cloud."""
    rng = np.random.default_rng(0)
    grid = np.linspace(-2.0, 2.0, 8)
    xx, yy = np.meshgrid(grid, grid)
    plane = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    plane[:, 2] += rng.normal(scale=1e-4, size=plane.shape[0])
    got = _one_cloud(plane)
    if got["planarity"] < 0.9 or got["slope"] > 0.05 or got["scattering"] > 1e-3:
        raise RuntimeError(f"Plane self-check failed: {got}")
    height = np.linspace(0.0, 4.0, 40)
    line = np.column_stack((np.zeros(40), np.zeros(40), height))
    line += rng.normal(scale=1e-4, size=line.shape)
    got = _one_cloud(line)
    if got["linearity"] < 0.95 or got["slope"] < 1.0:
        raise RuntimeError(f"Line self-check failed: {got}")
    ball = rng.normal(size=(80, 3))
    got = _one_cloud(ball)
    if got["scattering"] < 0.15:
        raise RuntimeError(f"Scatter self-check failed: {got}")
    log.info("Feature self-check passed")


def _one_cloud(points: np.ndarray) -> dict[str, float]:
    centred = points - points.mean(axis=0)
    cov = (centred.T @ centred) / points.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    got = eigen_quantities(evals, evecs)
    return {key: float(np.asarray(value).reshape(-1)[0]) for key, value in got.items() if key != "lambda"}


def _disk(radius_cells: int) -> np.ndarray:
    radius_cells = max(int(radius_cells), 0)
    axis = np.arange(-radius_cells, radius_cells + 1)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return (xx * xx + yy * yy) <= radius_cells * radius_cells


def _ball(radius_cells: int) -> np.ndarray:
    radius_cells = max(int(radius_cells), 0)
    axis = np.arange(-radius_cells, radius_cells + 1)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    return (xx * xx + yy * yy + zz * zz) <= radius_cells * radius_cells


def _finite_median_3x3(grid: np.ndarray) -> np.ndarray:
    """Median of the finite cells in each 3×3 neighbourhood. Empty cells stay NaN."""
    shifts = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(grid, (dy, dx), axis=(0, 1))
            if dy > 0:
                shifted[:dy, :] = np.inf
            elif dy < 0:
                shifted[dy:, :] = np.inf
            if dx > 0:
                shifted[:, :dx] = np.inf
            elif dx < 0:
                shifted[:, dx:] = np.inf
            shifts.append(shifted)
    stacked = np.stack(shifts, axis=0)
    stack = np.where(np.isfinite(stacked), stacked, np.nan)
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(stack, axis=0)


def despike_low_cells(zmin_grid: np.ndarray, gap_m: float) -> tuple[np.ndarray, int]:
    """Replace a cell by the 3×3 median when it sits more than gap_m below that median.

    Scattered returns down to the tile minimum otherwise win the 40 m minimum
    and lift every terrain voxel several metres above the street.
    """
    finite = np.isfinite(zmin_grid)
    median = _finite_median_3x3(zmin_grid)
    low = finite & np.isfinite(median) & (zmin_grid < median - float(gap_m))
    cleaned = np.array(zmin_grid, copy=True)
    cleaned[low] = median[low]
    return cleaned, int(low.sum())


def neighbourhood_features(
    x,
    y,
    z,
    centroids,
    raster_m: float,
    height_radius_m: float,
    cylinder_radius_m: float,
    outlier_gap_m: float = 1.5,
):
    """Sample robust h_rel, the unfiltered h_rel, z-range and the density ratio."""
    raster = float(raster_m)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    xmin = np.floor(x.min() / raster) * raster
    ymin = np.floor(y.min() / raster) * raster
    zmin = np.floor(z.min() / raster) * raster
    ix = np.floor((x - xmin) / raster).astype(np.int64)
    iy = np.floor((y - ymin) / raster).astype(np.int64)
    iz = np.floor((z - zmin) / raster).astype(np.int64)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    nz = int(iz.max()) + 1
    flat = iy * nx + ix
    count2d = np.bincount(flat, minlength=ny * nx).reshape(ny, nx).astype(np.float32)
    zmin_flat = np.full(ny * nx, np.inf, dtype=np.float64)
    zmax_flat = np.full(ny * nx, -np.inf, dtype=np.float64)
    np.minimum.at(zmin_flat, flat, z)
    np.maximum.at(zmax_flat, flat, z)
    zmin_grid = zmin_flat.reshape(ny, nx)
    zmax_grid = zmax_flat.reshape(ny, nx)

    height_cells = max(int(round(float(height_radius_m) / raster)), 1)
    cyl_cells = max(int(round(float(cylinder_radius_m) / raster)), 1)
    cleaned, n_replaced = despike_low_cells(zmin_grid, outlier_gap_m)
    log.info(
        "Neighbourhood raster %d x %d x %d, height radius %d cells, cylinder radius %d cells, "
        "replaced %d low cells more than %.1f m below the 3x3 median",
        nz,
        ny,
        nx,
        height_cells,
        cyl_cells,
        n_replaced,
        float(outlier_gap_m),
    )
    ground_raw = ndimage.minimum_filter(
        zmin_grid,
        footprint=_disk(height_cells),
        mode="constant",
        cval=np.inf,
    )
    ground = ndimage.minimum_filter(
        cleaned,
        footprint=_disk(height_cells),
        mode="constant",
        cval=np.inf,
    )
    near_min = ndimage.minimum_filter(
        cleaned,
        footprint=_disk(cyl_cells),
        mode="constant",
        cval=np.inf,
    )
    near_max = ndimage.maximum_filter(
        np.where(np.isfinite(zmax_grid), zmax_grid, -np.inf),
        footprint=_disk(cyl_cells),
        mode="constant",
        cval=-np.inf,
    )
    cylinder = ndimage.convolve(
        count2d,
        _disk(cyl_cells).astype(np.float32),
        mode="constant",
        cval=0.0,
    )
    flat3 = (iz * ny + iy) * nx + ix
    hist = np.bincount(flat3, minlength=nz * ny * nx).reshape(nz, ny, nx).astype(np.float32)
    sphere = ndimage.convolve(
        hist,
        _ball(cyl_cells).astype(np.float32),
        mode="constant",
        cval=0.0,
    )
    del hist

    cx, cy, cz = centroids[:, 0], centroids[:, 1], centroids[:, 2]
    jx = np.clip(np.floor((cx - xmin) / raster).astype(np.int64), 0, nx - 1)
    jy = np.clip(np.floor((cy - ymin) / raster).astype(np.int64), 0, ny - 1)
    jz = np.clip(np.floor((cz - zmin) / raster).astype(np.int64), 0, nz - 1)
    h_rel = cz - ground[jy, jx]
    h_rel[~np.isfinite(h_rel)] = 0.0
    h_rel_raw = cz - ground_raw[jy, jx]
    h_rel_raw[~np.isfinite(h_rel_raw)] = 0.0
    z_range = near_max[jy, jx] - near_min[jy, jx]
    z_range[~np.isfinite(z_range)] = 0.0
    z_range = np.maximum(z_range, 0.0)
    n_cyl = cylinder[jy, jx].astype(np.float64)
    n_sph = sphere[jz, jy, jx].astype(np.float64)
    ratio = np.divide(n_sph, n_cyl, out=np.zeros_like(n_sph), where=n_cyl > 0)
    return (
        h_rel.astype(np.float64),
        h_rel_raw.astype(np.float64),
        z_range.astype(np.float64),
        ratio.astype(np.float64),
        n_replaced,
    )


def compute_features(cloud: dict, voxels: dict, cfg: dict) -> dict[str, np.ndarray]:
    """Full feature table. hag uses the reference DTM and is only clustered in set c."""
    valid = voxels["valid"]
    cov = voxels["cov"]
    # eigh on every occupied voxel; rows with too few points are discarded below.
    evals, evecs = np.linalg.eigh(cov)
    raw = eigen_quantities(evals, evecs)
    h_rel, h_rel_raw, z_range, ratio, n_replaced = neighbourhood_features(
        cloud["x"],
        cloud["y"],
        cloud["z"],
        voxels["centroid"],
        float(cfg["neighbourhood"]["raster_m"]),
        float(cfg["neighbourhood"]["height_radius_m"]),
        float(cfg["neighbourhood"]["cylinder_radius_m"]),
        float(cfg["neighbourhood"].get("outlier_gap_m", 1.5)),
    )
    raw["h_rel"] = h_rel
    raw["h_rel_raw"] = h_rel_raw
    raw["z_range"] = z_range
    raw["density_ratio"] = ratio
    voxels["n_low_outliers"] = int(n_replaced)

    labels = cloud["labels"]
    inverse = voxels["inverse"]
    count = voxels["count"].astype(np.float64)
    ground = labels == int(cfg["ground"]["ground_value"])
    if not np.any(ground):
        raise RuntimeError("No reference terrain points, so the extra DTM cannot be built.")
    dtm = build_dtm(
        cloud["x"][ground],
        cloud["y"][ground],
        cloud["z"][ground],
        float(cfg["ground"]["grid_size"]),
    )
    hag_point = cloud["z"] - dtm.sample(cloud["x"], cloud["y"])
    hag = np.bincount(inverse, weights=hag_point, minlength=count.size) / count
    exg_point = (
        2.0 * cloud["green"].astype(np.float64)
        - cloud["red"].astype(np.float64)
        - cloud["blue"].astype(np.float64)
    )
    exg = np.bincount(inverse, weights=exg_point, minlength=count.size) / count
    raw["hag"] = hag
    raw["exg"] = exg

    features = {}
    for name in SAVED_FEATURES:
        column = np.asarray(raw[name], dtype=np.float64).copy()
        column[~valid] = np.nan
        features[name] = column
    return features


def _moments(x, y, z, inverse: np.ndarray, n_vox: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    count = np.bincount(inverse, minlength=n_vox).astype(np.float64)
    return np.column_stack(
        (
            count,
            np.bincount(inverse, weights=x, minlength=n_vox),
            np.bincount(inverse, weights=y, minlength=n_vox),
            np.bincount(inverse, weights=z, minlength=n_vox),
            np.bincount(inverse, weights=x * x, minlength=n_vox),
            np.bincount(inverse, weights=y * y, minlength=n_vox),
            np.bincount(inverse, weights=z * z, minlength=n_vox),
            np.bincount(inverse, weights=x * y, minlength=n_vox),
            np.bincount(inverse, weights=x * z, minlength=n_vox),
            np.bincount(inverse, weights=y * z, minlength=n_vox),
        )
    )


def _covariance_from_moments(moments: np.ndarray) -> np.ndarray:
    count = np.maximum(moments[:, 0], 1.0)
    cx = moments[:, 1] / count
    cy = moments[:, 2] / count
    cz = moments[:, 3] / count
    cov = np.empty((moments.shape[0], 3, 3), dtype=np.float64)
    cov[:, 0, 0] = np.maximum(moments[:, 4] / count - cx * cx, 0.0)
    cov[:, 1, 1] = np.maximum(moments[:, 5] / count - cy * cy, 0.0)
    cov[:, 2, 2] = np.maximum(moments[:, 6] / count - cz * cz, 0.0)
    cov[:, 0, 1] = cov[:, 1, 0] = moments[:, 7] / count - cx * cy
    cov[:, 0, 2] = cov[:, 2, 0] = moments[:, 8] / count - cx * cz
    cov[:, 1, 2] = cov[:, 2, 1] = moments[:, 9] / count - cy * cz
    return cov


def _add_neighbours(moments: np.ndarray, centroids: np.ndarray, delta: float) -> np.ndarray:
    """Add the 26-neighbour sums. Missing neighbours contribute nothing."""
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
    acc = np.array(moments, copy=True)
    n = keys.size
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                query = (ix + dx) + np.int64(nx) * ((iy + dy) + np.int64(ny) * (iz + dz))
                pos = np.clip(np.searchsorted(sorted_keys, query), 0, n - 1)
                hit = sorted_keys[pos] == query
                acc[hit] += moments[order[pos[hit]]]
    return acc


def with_neighbour_eigen(cloud: dict, voxels: dict) -> dict[str, np.ndarray]:
    """Eigen features from the voxel plus its 26 neighbours. Neighbourhood radii stay put."""
    inverse = np.asarray(voxels["inverse"])
    n_vox = int(voxels["count"].size)
    moments = _moments(cloud["x"], cloud["y"], cloud["z"], inverse, n_vox)
    pooled = _add_neighbours(moments, voxels["centroid"], float(voxels["delta"]))
    evals, evecs = np.linalg.eigh(_covariance_from_moments(pooled))
    raw = eigen_quantities(evals, evecs)
    features = {name: np.array(values, copy=True) for name, values in voxels["features"].items()}
    valid = np.asarray(voxels["valid"])
    replaced = [
        "linearity",
        "planarity",
        "scattering",
        "omnivariance",
        "anisotropy",
        "eigenentropy",
        "sum_eigen",
        "change_curvature",
        "slope",
        "residual",
        "std_plane",
    ]
    for name in replaced:
        column = np.asarray(raw[name], dtype=np.float64).copy()
        column[~valid] = np.nan
        features[name] = column
    log.info("Recomputed eigen features from each voxel plus its 26 neighbours")
    return features


def add_echo_features(features: dict, return_number: np.ndarray, number_of_returns: np.ndarray, inverse: np.ndarray, count: np.ndarray, valid: np.ndarray) -> dict:
    """Add sensor echo fractions. Naming still uses the geometric features only."""
    inverse = np.asarray(inverse)
    n_vox = int(np.asarray(count).size)
    denom = np.maximum(np.asarray(count, dtype=np.float64), 1.0)
    returns = np.asarray(number_of_returns)
    multi = (returns > 1).astype(np.float64)
    nonlast = (np.asarray(return_number) < returns).astype(np.float64)
    out = dict(features)
    valid = np.asarray(valid)
    for name, weights in (("multi_return_frac", multi), ("nonlast_frac", nonlast)):
        column = np.bincount(inverse, weights=weights, minlength=n_vox) / denom
        column = np.asarray(column, dtype=np.float64)
        column[~valid] = np.nan
        out[name] = column
    return out


def _unshifted_parent_keys(centroids: np.ndarray, delta: float) -> np.ndarray:
    """Cell index at `delta` metres, without the per-cloud shift. Local coordinates are >= 0."""
    ix = np.floor(np.asarray(centroids[:, 0]) / float(delta)).astype(np.int64)
    iy = np.floor(np.asarray(centroids[:, 1]) / float(delta)).astype(np.int64)
    iz = np.floor(np.asarray(centroids[:, 2]) / float(delta)).astype(np.int64)
    return ix + np.int64(20000) * (iy + np.int64(20000) * iz)


def add_parent_eigen(features: dict, fine: dict, coarse: dict, parent_delta: float = 2.0) -> dict:
    """Copy eigen features from the coarse voxel that contains each fine voxel."""
    coarse_keys = _unshifted_parent_keys(coarse["centroid"], parent_delta)
    fine_keys = _unshifted_parent_keys(fine["centroid"], parent_delta)
    order = np.argsort(coarse_keys, kind="mergesort")
    sorted_keys = coarse_keys[order]
    pos = np.clip(np.searchsorted(sorted_keys, fine_keys), 0, sorted_keys.size - 1)
    hit = sorted_keys[pos] == fine_keys
    src = order[pos]
    out = dict(features)
    valid = np.asarray(fine["valid"])
    for name in EIGEN_FEATURES:
        column = np.full(fine_keys.shape[0], np.nan, dtype=np.float64)
        column[hit] = np.asarray(coarse["features"][name], dtype=np.float64)[src[hit]]
        column[~valid] = np.nan
        out[f"ms_{name}"] = column
    missing = int((~hit).sum())
    if missing:
        log.warning("%d fine voxels have no %.1f m parent", missing, parent_delta)
    else:
        log.info("Attached %.1f m eigen features to %d voxels", parent_delta, int(hit.sum()))
    return out
