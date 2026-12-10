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
FEATURE_SETS = {
    "a": list(EIGEN_FEATURES),
    "b": list(GEOMETRIC_FEATURES),
    "c": list(ALL_FEATURES),
}
NAMING_FEATURES = [
    "planarity",
    "scattering",
    "omnivariance",
    "slope",
    "h_rel",
    "z_range",
    "density_ratio",
]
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


def neighbourhood_features(x, y, z, centroids, raster_m: float, height_radius_m: float, cylinder_radius_m: float):
    """Sample h_rel, z-range and the density ratio at each voxel centroid."""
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
    log.info(
        "Neighbourhood raster %d x %d x %d, height radius %d cells, cylinder radius %d cells",
        nz,
        ny,
        nx,
        height_cells,
        cyl_cells,
    )
    ground = ndimage.minimum_filter(
        zmin_grid,
        footprint=_disk(height_cells),
        mode="constant",
        cval=np.inf,
    )
    near_min = ndimage.minimum_filter(
        zmin_grid,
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
    z_range = near_max[jy, jx] - near_min[jy, jx]
    z_range[~np.isfinite(z_range)] = 0.0
    z_range = np.maximum(z_range, 0.0)
    n_cyl = cylinder[jy, jx].astype(np.float64)
    n_sph = sphere[jz, jy, jx].astype(np.float64)
    ratio = np.divide(n_sph, n_cyl, out=np.zeros_like(n_sph), where=n_cyl > 0)
    return h_rel.astype(np.float64), z_range.astype(np.float64), ratio.astype(np.float64)


def compute_features(cloud: dict, voxels: dict, cfg: dict) -> dict[str, np.ndarray]:
    """Full feature table. hag uses the reference DTM and is only clustered in set c."""
    valid = voxels["valid"]
    cov = voxels["cov"]
    # eigh on every occupied voxel; rows with too few points are discarded below.
    evals, evecs = np.linalg.eigh(cov)
    raw = eigen_quantities(evals, evecs)
    h_rel, z_range, ratio = neighbourhood_features(
        cloud["x"],
        cloud["y"],
        cloud["z"],
        voxels["centroid"],
        float(cfg["neighbourhood"]["raster_m"]),
        float(cfg["neighbourhood"]["height_radius_m"]),
        float(cfg["neighbourhood"]["cylinder_radius_m"]),
    )
    raw["h_rel"] = h_rel
    raw["z_range"] = z_range
    raw["density_ratio"] = ratio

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
    for name in ALL_FEATURES:
        column = np.asarray(raw[name], dtype=np.float64).copy()
        column[~valid] = np.nan
        features[name] = column
    return features
