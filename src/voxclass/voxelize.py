"""Fixed-size voxelization with vectorised sums.

The voxel origin is the minimum of the point set. Indices are
ijk = floor(local_xyz / delta). A single int64 key is enough because the
tile is only a few hundred metres on a side.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def voxel_indices(x, y, z, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    delta = float(delta)
    ix = np.floor(np.asarray(x) / delta).astype(np.int64)
    iy = np.floor(np.asarray(y) / delta).astype(np.int64)
    iz = np.floor(np.asarray(z) / delta).astype(np.int64)
    # A float32 reload can leave the minimum a fraction below zero. Shift so
    # every index is >= 0; the shift is constant, so points stay grouped.
    ix -= int(ix.min())
    iy -= int(iy.min())
    iz -= int(iz.min())
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    return ix, iy, iz, nx, ny


def pack_keys(ix, iy, iz, nx: int, ny: int) -> np.ndarray:
    return ix + np.int64(nx) * (iy + np.int64(ny) * iz)


def _from_groups(x, y, z, inverse: np.ndarray, ijk: np.ndarray, delta: float, min_points: int) -> dict:
    """Counts, centroids and population covariance for an existing point-to-voxel index."""
    inverse = np.asarray(inverse, dtype=np.int32)
    n_vox = int(inverse.max()) + 1 if inverse.size else 0
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n = np.bincount(inverse, minlength=n_vox).astype(np.int32)
    sx = np.bincount(inverse, weights=x, minlength=n_vox)
    sy = np.bincount(inverse, weights=y, minlength=n_vox)
    sz = np.bincount(inverse, weights=z, minlength=n_vox)
    count = n.astype(np.float64)
    centroid = np.column_stack((sx / count, sy / count, sz / count))
    # Population second moments. Dividing by k makes the smallest eigenvalue
    # equal to the mean squared distance to the best-fit plane.
    sxx = np.bincount(inverse, weights=x * x, minlength=n_vox)
    syy = np.bincount(inverse, weights=y * y, minlength=n_vox)
    szz = np.bincount(inverse, weights=z * z, minlength=n_vox)
    sxy = np.bincount(inverse, weights=x * y, minlength=n_vox)
    sxz = np.bincount(inverse, weights=x * z, minlength=n_vox)
    syz = np.bincount(inverse, weights=y * z, minlength=n_vox)
    cxx = sxx / count - centroid[:, 0] ** 2
    cyy = syy / count - centroid[:, 1] ** 2
    czz = szz / count - centroid[:, 2] ** 2
    cxy = sxy / count - centroid[:, 0] * centroid[:, 1]
    cxz = sxz / count - centroid[:, 0] * centroid[:, 2]
    cyz = syz / count - centroid[:, 1] * centroid[:, 2]
    # Subtraction of close numbers can leave a tiny negative diagonal.
    cxx = np.maximum(cxx, 0.0)
    cyy = np.maximum(cyy, 0.0)
    czz = np.maximum(czz, 0.0)
    cov = np.empty((n_vox, 3, 3), dtype=np.float64)
    cov[:, 0, 0] = cxx
    cov[:, 1, 1] = cyy
    cov[:, 2, 2] = czz
    cov[:, 0, 1] = cov[:, 1, 0] = cxy
    cov[:, 0, 2] = cov[:, 2, 0] = cxz
    cov[:, 1, 2] = cov[:, 2, 1] = cyz
    valid = n >= int(min_points)
    log.info(
        "Voxels at %.2f m: %d occupied, %d with >= %d points",
        delta,
        n_vox,
        int(valid.sum()),
        min_points,
    )
    return {
        "delta": float(delta),
        "inverse": inverse,
        "count": n,
        "centroid": centroid.astype(np.float64),
        "cov": cov,
        "ijk": np.asarray(ijk, dtype=np.int32),
        "valid": valid,
        "nx": int(np.max(ijk[:, 0])) + 1 if n_vox else 1,
        "ny": int(np.max(ijk[:, 1])) + 1 if n_vox else 1,
    }


def voxelize(x, y, z, delta: float, min_points: int = 5) -> dict:
    """Group points into voxels and return per-voxel counts, centroids and covariance sums."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    ix, iy, iz, nx, ny = voxel_indices(x, y, z, delta)
    keys = pack_keys(ix, iy, iz, nx, ny)
    _unique_keys, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.astype(np.int32, copy=False)
    order = np.argsort(inverse, kind="mergesort")
    first = np.zeros(int(inverse.max()) + 1, dtype=np.int64)
    first[inverse[order]] = order
    ijk = np.column_stack((ix[first], iy[first], iz[first]))
    return _from_groups(x, y, z, inverse, ijk, delta, min_points)


def octree_voxelize(x, y, z, base_delta: float, min_points: int, max_points: int, min_size: float) -> dict:
    """Split a fixed voxel into eight while it holds more than max_points and stays above min_size."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    delta = float(base_delta)
    ix, iy, iz, nx, ny = voxel_indices(x, y, z, delta)
    key = pack_keys(ix, iy, iz, nx, ny).astype(np.int64, copy=True)
    splits = 0
    while delta * 0.5 >= float(min_size) - 1e-9:
        _unique, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        split_point = counts[inverse] > int(max_points)
        if not np.any(split_point):
            break
        half = delta * 0.5
        parent_x = np.floor(x[split_point] / delta).astype(np.int64)
        parent_y = np.floor(y[split_point] / delta).astype(np.int64)
        parent_z = np.floor(z[split_point] / delta).astype(np.int64)
        child_x = np.floor(x[split_point] / half).astype(np.int64)
        child_y = np.floor(y[split_point] / half).astype(np.int64)
        child_z = np.floor(z[split_point] / half).astype(np.int64)
        bit_x = np.clip(child_x - 2 * parent_x, 0, 1)
        bit_y = np.clip(child_y - 2 * parent_y, 0, 1)
        bit_z = np.clip(child_z - 2 * parent_z, 0, 1)
        octant = bit_x + 2 * bit_y + 4 * bit_z
        key *= 8
        key[split_point] += octant
        delta = half
        splits += 1
    _unique, inverse = np.unique(key, return_inverse=True)
    inverse = inverse.astype(np.int32, copy=False)
    grouped = _from_groups(x, y, z, inverse, np.zeros((int(inverse.max()) + 1, 3), dtype=np.int32), float(base_delta), min_points)
    grouped["min_size"] = float(delta)
    grouped["octree_splits"] = int(splits)
    log.info(
        "Octree from %.2f m stopped at %.2f m after %d splits (max_points %d)",
        float(base_delta),
        delta,
        splits,
        int(max_points),
    )
    return grouped
