"""Digital terrain model and height above ground.

Adapted from the author's Assignment 2 repository. Used only by the extra
feature set (height above the reference terrain), which is circular because
the DTM is built from reference class 2.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class DTM:
    """Minimum-z grid. Empty cells take the nearest filled cell at sample time."""

    def __init__(self, xmin: float, ymin: float, grid: float, z: np.ndarray):
        self.xmin = float(xmin)
        self.ymin = float(ymin)
        self.grid = float(grid)
        self.z = np.asarray(z, dtype=np.float64)
        self.ny, self.nx = self.z.shape
        self._tree = None
        self._valid_z = None

    def _ensure_tree(self) -> None:
        if self._tree is not None:
            return
        valid = np.isfinite(self.z)
        iy, ix = np.nonzero(valid)
        if ix.size == 0:
            raise RuntimeError("DTM has no ground cells.")
        cx = self.xmin + (ix.astype(np.float64) + 0.5) * self.grid
        cy = self.ymin + (iy.astype(np.float64) + 0.5) * self.grid
        self._valid_z = self.z[iy, ix]
        self._tree = cKDTree(np.column_stack((cx, cy)))

    def sample(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        shape = np.broadcast(x, y).shape
        x = np.broadcast_to(x, shape).ravel()
        y = np.broadcast_to(y, shape).ravel()
        ix = np.floor((x - self.xmin) / self.grid).astype(np.int64)
        iy = np.floor((y - self.ymin) / self.grid).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        z = np.full(x.shape, np.nan, dtype=np.float64)
        if np.any(inside):
            z[inside] = self.z[iy[inside], ix[inside]]
        missing = ~np.isfinite(z)
        if np.any(missing):
            self._ensure_tree()
            _, index = self._tree.query(np.column_stack((x[missing], y[missing])), k=1)
            z[missing] = self._valid_z[np.atleast_1d(index)]
        return z.reshape(shape)


def build_dtm(x, y, z, grid: float) -> DTM:
    """Minimum elevation per cell. Gaps stay NaN until sampling fills them."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if x.size == 0:
        raise RuntimeError("Cannot build a DTM without ground points.")
    xmin = np.floor(np.min(x) / grid) * grid
    ymin = np.floor(np.min(y) / grid) * grid
    xmax = np.ceil(np.max(x) / grid) * grid
    ymax = np.ceil(np.max(y) / grid) * grid
    nx = max(int(round((xmax - xmin) / grid)), 1)
    ny = max(int(round((ymax - ymin) / grid)), 1)
    ix = np.clip(np.floor((x - xmin) / grid).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((y - ymin) / grid).astype(np.int64), 0, ny - 1)
    flat = np.full(ny * nx, np.inf, dtype=np.float64)
    np.minimum.at(flat, iy * nx + ix, z)
    grid_z = flat.reshape(ny, nx)
    grid_z[~np.isfinite(grid_z)] = np.nan
    return DTM(float(xmin), float(ymin), float(grid), grid_z)
