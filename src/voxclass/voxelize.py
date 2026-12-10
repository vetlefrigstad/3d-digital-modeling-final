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


def voxelize(x, y, z, delta: float, min_points: int = 5) -> dict:
    """Group points into voxels and return per-voxel counts, centroids and covariance sums."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    ix, iy, iz, nx, ny = voxel_indices(x, y, z, delta)
    keys = pack_keys(ix, iy, iz, nx, ny)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.astype(np.int32, copy=False)
    n_vox = int(unique_keys.size)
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
    ix_u = (unique_keys % np.int64(nx)).astype(np.int32)
    iy_u = ((unique_keys // np.int64(nx)) % np.int64(ny)).astype(np.int32)
    iz_u = (unique_keys // (np.int64(nx) * np.int64(ny))).astype(np.int32)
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
        "ijk": np.column_stack((ix_u, iy_u, iz_u)),
        "valid": valid,
        "nx": nx,
        "ny": ny,
    }
