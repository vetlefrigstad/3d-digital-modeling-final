"""Report figures. PNG files are written at 150 dpi with axis units and legends."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from .classify import CLASS_BUILDING, CLASS_LOW, CLASS_NAME, CLASS_OTHER, CLASS_TERRAIN, CLASS_TREE
from .features import NAMING_FEATURES

log = logging.getLogger(__name__)

CLASS_COLORS = {
    CLASS_LOW: "#2f6fbb",
    CLASS_TERRAIN: "#0d5c63",
    CLASS_BUILDING: "#c6d63a",
    CLASS_TREE: "#d62728",
    CLASS_OTHER: "#b0b0b0",
}
plt.rcParams.update(
    {
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "font.size": 10,
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "axes.grid": False,
    }
)


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", path)


def _plain_ticks(ax) -> None:
    ax.ticklabel_format(useOffset=False, style="plain")


def _style_map(ax) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.tick_params(axis="x", labelrotation=25)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    _plain_ticks(ax)


def _sample(n: int, limit: int, seed: int) -> np.ndarray:
    if n <= limit:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=limit, replace=False)


def _legend_classes(ax, codes) -> None:
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=CLASS_COLORS[code], markersize=8, label=CLASS_NAME[code])
        for code in codes
        if code in CLASS_COLORS
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=8)


def absolute_centroids(voxels: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = np.asarray(voxels["origin"], dtype=np.float64)
    centroid = np.asarray(voxels["centroid"], dtype=np.float64)
    return centroid[:, 0] + origin[0], centroid[:, 1] + origin[1], centroid[:, 2] + origin[2]


def resolve_zoom(cloud: dict, cfg: dict) -> dict:
    origin = cloud["origin"]
    xmin = float(cloud["x"].min() + origin[0])
    xmax = float(cloud["x"].max() + origin[0])
    ymin = float(cloud["y"].min() + origin[1])
    ymax = float(cloud["y"].max() + origin[1])
    box = (cfg.get("figures") or {}).get("zoom_bbox") or {}
    needed = ("xmin", "xmax", "ymin", "ymax")
    if all(key in box for key in needed):
        if box["xmin"] >= xmin - 1 and box["xmax"] <= xmax + 1 and box["ymin"] >= ymin - 1 and box["ymax"] <= ymax + 1:
            return {key: float(box[key]) for key in needed}
    width = min(120.0, xmax - xmin)
    height = min(120.0, ymax - ymin)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    return {"xmin": cx - width / 2, "xmax": cx + width / 2, "ymin": cy - height / 2, "ymax": cy + height / 2}


def plot_flowchart(path: Path, cfg: dict | None = None) -> None:
    neighbourhood = (cfg or {}).get("neighbourhood") or {}
    height_radius = float(neighbourhood.get("height_radius_m", 20.0))
    cylinder_radius = float(neighbourhood.get("cylinder_radius_m", 3.0))
    steps = [
        "Read the LAS tile and the Assignment 1 class",
        "Group points into fixed-size voxels",
        "Eigen features from the voxel covariance",
        f"Relative height ({height_radius:.0f} m) and cylinder features ({cylinder_radius:.0f} m)",
        "Echo features: multi_return_frac and nonlast_frac",
        "k-means on a sample of valid voxels",
        "Name clusters from geometry; high multi_return_frac is tree",
        "Give every point the label of its voxel",
        "Score 20 objects per class",
    ]
    fig, ax = plt.subplots(figsize=(8.2, 11.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(steps) + 0.4)
    ax.axis("off")
    ax.set_title("Voxel classification pipeline")
    for index, text in enumerate(steps):
        y = len(steps) - index - 0.2
        ax.add_patch(
            FancyBboxPatch(
                (0.8, y - 0.32),
                8.4,
                0.64,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor="#e7f0fa",
                edgecolor="#1f4e79",
                linewidth=1.2,
            )
        )
        ax.text(5.0, y, text, ha="center", va="center")
        if index < len(steps) - 1:
            ax.annotate(
                "",
                xy=(5.0, y - 1.0 + 0.32),
                xytext=(5.0, y - 0.32),
                arrowprops={"arrowstyle": "->", "color": "#1f4e79", "lw": 1.2},
            )
    _save(fig, path)


def plot_voxelization(voxel_sets: list[tuple[float, dict]], zoom: dict, path: Path) -> None:
    n_sizes = max(len(voxel_sets), 1)
    fig = plt.figure(figsize=(4.6 * n_sizes, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, n_sizes, height_ratios=[1.2, 1.0])
    side_span = n_sizes if n_sizes == 1 else n_sizes - 1
    side = fig.add_subplot(grid[1, :side_span])
    hist_ax = side.inset_axes([0.58, 0.52, 0.40, 0.42]) if n_sizes == 1 else fig.add_subplot(grid[1, -1])
    for index, (size, voxels) in enumerate(voxel_sets):
        ax = fig.add_subplot(grid[0, index])
        ex, ey, ez = absolute_centroids(voxels)
        keep = (ex >= zoom["xmin"]) & (ex <= zoom["xmax"]) & (ey >= zoom["ymin"]) & (ey <= zoom["ymax"])
        scatter = ax.scatter(ex[keep], ey[keep], c=voxels["count"][keep], s=6, cmap="viridis", linewidths=0, rasterized=True)
        _style_map(ax)
        ax.set_title(f"{size:.1f} m voxels")
        fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.03, label="Points per voxel")
        if index == 0:
            mid = 0.5 * (zoom["ymin"] + zoom["ymax"])
            band = keep & (np.abs(ey - mid) <= 8.0)
            side.scatter(ex[band], ez[band], c=voxels["count"][band], s=8, cmap="viridis", linewidths=0, rasterized=True)
            side.set_xlabel("Easting (m)")
            side.set_ylabel("Elevation (m)")
            side.ticklabel_format(useOffset=False, style="plain")
            side.xaxis.set_major_locator(plt.MaxNLocator(5))
            side.set_title(f"Side view of a 16 m north-south strip, {size:.1f} m voxels")
    for size, voxels in voxel_sets:
        hist_ax.hist(voxels["count"], bins=40, histtype="step", linewidth=1.4, label=f"{size:.1f} m")
    hist_ax.set_yscale("log")
    hist_ax.set_xlabel("Points per voxel")
    hist_ax.set_ylabel("Voxels")
    hist_ax.legend(fontsize=7)
    hist_ax.set_title("Whole tile")
    fig.suptitle("Voxelization")
    _save(fig, path)


def plot_feature_maps(voxels: dict, path: Path, limit: int) -> None:
    names = [
        ("planarity", "Planarity"),
        ("scattering", "Scattering"),
        ("slope", "Slope (rad)"),
        ("z_range", "2D z-range (m)"),
        ("h_rel", "Relative height (m)"),
        ("multi_return_frac", "Multi-return fraction"),
        ("nonlast_frac", "Non-last return fraction"),
    ]
    valid = voxels["valid"]
    ex, ey, _ = absolute_centroids(voxels)
    ex, ey = ex[valid], ey[valid]
    take = _sample(ex.size, limit, 1)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    panels = list(axes.ravel())
    for ax, (key, title) in zip(panels, names):
        if key not in voxels["features"]:
            ax.axis("off")
            continue
        values = voxels["features"][key][valid][take]
        scatter = ax.scatter(ex[take], ey[take], c=values, s=1, cmap="cividis", linewidths=0, rasterized=True)
        _style_map(ax)
        ax.set_title(title)
        fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    for ax in panels[len(names) :]:
        ax.axis("off")
    fig.suptitle("Geometric and echo features at voxel centroids")
    _save(fig, path)


def plot_clusters(voxels: dict, mapping: list[dict], path: Path, limit: int) -> None:
    valid = np.asarray(voxels["cluster"]) >= 0
    ex, ey, _ = absolute_centroids(voxels)
    take = _sample(int(valid.sum()), limit, 2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    cluster = np.asarray(voxels["cluster"])[valid][take]
    axes[0].scatter(ex[valid][take], ey[valid][take], c=cluster, s=1, cmap="tab10", linewidths=0, rasterized=True, vmin=0, vmax=9)
    _style_map(axes[0])
    axes[0].set_title("k-means clusters")
    means = []
    labels = []
    for row in mapping:
        labels.append(f"{row['cluster']}: {row['class_name']}")
        means.append([row["means"][name] for name in NAMING_FEATURES])
    matrix = np.asarray(means, dtype=np.float64)
    show = matrix.copy()
    for column in range(show.shape[1]):
        span = np.nanmax(show[:, column]) - np.nanmin(show[:, column])
        if not np.isfinite(span) or span < 1e-12:
            show[:, column] = 0.0
        else:
            show[:, column] = (show[:, column] - np.nanmin(show[:, column])) / span
    image = axes[1].imshow(show, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    axes[1].set_yticks(range(len(labels)), labels)
    axes[1].set_xticks(range(len(NAMING_FEATURES)), NAMING_FEATURES, rotation=40, ha="right")
    axes[1].set_title("Cluster means, scaled within each feature")
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04, label="Low to high within the feature")
    _save(fig, path)


def plot_overview(voxels: dict, path: Path, limit: int) -> None:
    valid = np.ones(voxels["centroid"].shape[0], dtype=bool)
    ex, ey, _ = absolute_centroids(voxels)
    take = _sample(ex.size, limit, 3)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6), constrained_layout=True)
    panels = (
        (axes[0], np.asarray(voxels["pred"])[take], "Predicted class"),
        (axes[1], np.asarray(voxels["majority"])[take], "Reference class (voxel majority)"),
    )
    codes = [CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE, CLASS_OTHER]
    for ax, values, title in panels:
        for code in codes:
            keep = values == code
            if not np.any(keep):
                continue
            ax.scatter(
                ex[take][keep],
                ey[take][keep],
                s=1,
                c=CLASS_COLORS[code],
                linewidths=0,
                rasterized=True,
                label=CLASS_NAME[code],
            )
        _style_map(ax)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8, markerscale=6)
    fig.suptitle("Classification of the tile")
    _save(fig, path)


def plot_before_after(before: dict, after: dict, path: Path, before_title: str, after_title: str, limit: int = 200000) -> None:
    """Two classification maps. `before` is the published baseline and is not replaced."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6), constrained_layout=True)
    codes = [CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE, CLASS_OTHER]
    point_size = 1
    for ax, voxels, title in ((axes[0], before, before_title), (axes[1], after, after_title)):
        ex, ey, _ = absolute_centroids(voxels)
        take = _sample(ex.size, limit, 3)
        values = np.asarray(voxels["pred"])[take]
        for code in codes:
            keep = values == code
            if not np.any(keep):
                continue
            ax.scatter(
                ex[take][keep],
                ey[take][keep],
                s=point_size,
                c=CLASS_COLORS[code],
                linewidths=0,
                rasterized=True,
                label=CLASS_NAME[code],
            )
        _style_map(ax)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8, markerscale=6)
    fig.suptitle("Classification before and after the final selection")
    _save(fig, path)


def _paired_objects(cloud, indices, predicted, objects, kind: str, path: Path) -> None:
    chosen = objects[objects["kind"] == kind]
    if chosen.empty:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")
        ax.set_title(f"No {kind} objects were selected")
        _save(fig, path)
        return
    n_obj = len(chosen)
    per_row = 4
    n_rows = int(np.ceil(n_obj / per_row))
    fig, axes = plt.subplots(n_rows, per_row * 2, figsize=(3.05 * per_row, 2.45 * n_rows), constrained_layout=True)
    axes = np.atleast_2d(axes)
    origin = cloud["origin"]
    rng = np.random.default_rng(4)
    used = set()
    for row, record in enumerate(chosen.itertuples(index=False)):
        idx = indices.get(record.object_id, np.array([], dtype=np.int64))
        if idx.size > 4000:
            idx = rng.choice(idx, size=4000, replace=False)
        grid_row = row // per_row
        grid_col = (row % per_row) * 2
        ax_ref, ax_pred = axes[grid_row, grid_col], axes[grid_row, grid_col + 1]
        used.add((grid_row, grid_col))
        used.add((grid_row, grid_col + 1))
        if idx.size == 0:
            ax_ref.set_title(f"{record.object_id} empty")
            ax_pred.axis("off")
            continue
        ex = cloud["x"][idx] + origin[0]
        ey = cloud["y"][idx] + origin[1]
        for ax, values, title in (
            (ax_ref, cloud["labels"][idx], "Reference"),
            (ax_pred, predicted[idx], "Predicted"),
        ):
            for code in (CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE, CLASS_OTHER):
                keep = values == code
                if np.any(keep):
                    ax.scatter(ex[keep], ey[keep], s=2, c=CLASS_COLORS[code], linewidths=0, rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{record.object_id}  {title}", fontsize=8)
            ax.tick_params(labelbottom=False, labelleft=False, bottom=False, left=False)
            _plain_ticks(ax)
        ax_ref.set_ylabel("Northing (m)", fontsize=8)
    for grid_row in range(n_rows):
        for grid_col in range(per_row * 2):
            if (grid_row, grid_col) not in used:
                axes[grid_row, grid_col].axis("off")
            elif grid_row == n_rows - 1:
                axes[grid_row, grid_col].set_xlabel("Easting (m)", fontsize=8)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=CLASS_COLORS[code], markersize=7, label=CLASS_NAME[code])
        for code in (CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE, CLASS_OTHER)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Selected {kind} objects")
    _save(fig, path)


def plot_terrain_rectangles(voxels: dict, objects: pd.DataFrame, path: Path, limit: int) -> None:
    ex, ey, _ = absolute_centroids(voxels)
    take = _sample(ex.size, limit, 5)
    pred = np.asarray(voxels["pred"])
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    for code in (CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE, CLASS_OTHER):
        keep = pred[take] == code
        if np.any(keep):
            ax.scatter(ex[take][keep], ey[take][keep], s=1, c=CLASS_COLORS[code], linewidths=0, rasterized=True, label=CLASS_NAME[code])
    for record in objects[objects["kind"] == "terrain"].itertuples(index=False):
        ax.add_patch(
            Rectangle(
                (record.xmin, record.ymin),
                record.xmax - record.xmin,
                record.ymax - record.ymin,
                fill=False,
                edgecolor="black",
                linewidth=1.3,
            )
        )
        ax.scatter(
            [0.5 * (record.xmin + record.xmax)],
            [0.5 * (record.ymin + record.ymax)],
            s=36,
            marker="s",
            facecolors="none",
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )
    _style_map(ax)
    ax.set_title("Terrain rectangles on the predicted map")
    ax.legend(loc="upper right", fontsize=8, markerscale=6)
    _save(fig, path)


def _window_table(voxels: dict) -> pd.DataFrame:
    ex, ey, ez = absolute_centroids(voxels)
    pred = np.asarray(voxels["pred"])
    majority = np.asarray(voxels["majority"])
    h_rel = np.asarray(voxels["features"]["h_rel"], dtype=np.float64)
    size = 60.0
    ix = np.floor((ex - ex.min()) / size).astype(np.int64)
    iy = np.floor((ey - ey.min()) / size).astype(np.int64)
    nx = int(ix.max()) + 1
    flat = iy * nx + ix
    n_win = int(flat.max()) + 1

    def counts(mask) -> np.ndarray:
        return np.bincount(flat, weights=mask.astype(np.float64), minlength=n_win)

    total = counts(np.ones(flat.shape, dtype=bool))
    ref_building = majority == CLASS_BUILDING
    ref_tree = majority == CLASS_TREE
    ref_terrain = majority == CLASS_TERRAIN
    rows = []
    sum_z = np.bincount(flat, weights=ez, minlength=n_win)
    finite_building = ref_building & np.isfinite(h_rel)
    sum_h = np.bincount(flat[finite_building], weights=h_rel[finite_building], minlength=n_win)
    n_height = counts(finite_building)
    n_building = counts(ref_building)
    n_tree = counts(ref_tree)
    n_terrain = counts(ref_terrain)
    n_build_as_terrain = counts(ref_building & (pred == CLASS_TERRAIN))
    n_build_as_other = counts(ref_building & (pred == CLASS_OTHER))
    n_wrong = counts(pred != majority)
    for cell in range(n_win):
        if total[cell] < 40:
            continue
        col = cell % nx
        row = cell // nx
        x0 = float(ex.min() + col * size)
        y0 = float(ey.min() + row * size)
        covered_x = min(x0 + size, float(ex.max())) - x0
        covered_y = min(y0 + size, float(ey.max())) - y0
        if covered_x < 0.75 * size or covered_y < 0.75 * size:
            continue
        rows.append(
            {
                "cell": cell,
                "xmin": x0,
                "xmax": x0 + size,
                "ymin": y0,
                "ymax": y0 + size,
                "n": float(total[cell]),
                "error": float(n_wrong[cell] / total[cell]),
                "n_building": float(n_building[cell]),
                "n_tree": float(n_tree[cell]),
                "n_terrain": float(n_terrain[cell]),
                "build_as_terrain": float(n_build_as_terrain[cell] / n_building[cell]) if n_building[cell] else 0.0,
                "build_as_other": float(n_build_as_other[cell] / n_building[cell]) if n_building[cell] else 0.0,
                "mean_z": float(sum_z[cell] / total[cell]),
                "mean_h_building": float(sum_h[cell] / n_height[cell]) if n_height[cell] else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _caption(row: pd.Series, role: str) -> str:
    if np.isfinite(row["mean_h_building"]):
        height = f"{row['mean_h_building']:.1f} m"
    else:
        height = "not available"
    base = (
        f"{role}. Error {row['error']:.0%}. "
        f"Building voxels {row['n_building']:.0f} "
        f"({row['build_as_terrain']:.0%} called terrain, {row['build_as_other']:.0%} called other), "
        f"tree voxels {row['n_tree']:.0f}, terrain voxels {row['n_terrain']:.0f}, "
        f"mean elevation {row['mean_z']:.1f} m, mean roof-candidate height {height}."
    )
    if role.startswith("Roof") and row["build_as_terrain"] >= 0.25:
        base += " Planar elevated voxels are being named terrain."
    elif role.startswith("Edge"):
        base += " Tree and building returns meet in the same window."
    elif role.startswith("Low") and row["mean_h_building"] < 4:
        base += " Low reference-building voxels are a likely place for cars, poles or walls."
    elif role.startswith("River"):
        base += " The lowest ground is where the river surface was labelled terrain in the reference."
    return base


def plot_errors(cloud: dict, voxels: dict, predicted: np.ndarray, path: Path, limit: int) -> list[dict]:
    ex, ey, _ = absolute_centroids(voxels)
    wrong = np.asarray(voxels["pred"]) != np.asarray(voxels["majority"])
    take = _sample(ex.size, limit, 6)
    table = _window_table(voxels)
    chosen = []
    if not table.empty:
        specs = (
            (
                "Roof against terrain",
                (table["n_building"] >= 40) & (table["mean_h_building"] >= 8) & (table["n_building"] >= table["n_tree"]),
                table["n_building"] >= 20,
                "build_as_terrain",
            ),
            (
                "Edge of tree and building",
                (table["n_tree"] >= 30) & (table["n_building"] >= 30),
                (table["n_tree"] >= 15) & (table["n_building"] >= 15),
                "error",
            ),
            (
                "Low reference-building returns",
                (table["n_building"] >= 15) & (table["mean_h_building"] < 5),
                (table["n_building"] >= 15) & (table["mean_h_building"] < 8),
                "build_as_other",
            ),
            (
                "River and low ground",
                (table["n_terrain"] >= 40) & (table["n_building"] <= 8),
                table["n_terrain"] >= 30,
                "mean_z",
            ),
        )
        used = set()
        for role, predicate, fallback, column in specs:
            pool = table[predicate & ~table["cell"].isin(used)]
            if pool.empty:
                pool = table[fallback & ~table["cell"].isin(used)]
            if pool.empty:
                continue
            if column == "mean_z":
                pick = pool.loc[pool[column].idxmin()]
            else:
                pick = pool.loc[pool[column].idxmax()]
            used.add(int(pick["cell"]))
            chosen.append((role, pick))
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])
    overview = fig.add_subplot(grid[0, :])
    overview.scatter(ex[take][~wrong[take]], ey[take][~wrong[take]], s=1, c="#8fbf8f", linewidths=0, rasterized=True, label="Agrees with majority reference")
    overview.scatter(ex[take][wrong[take]], ey[take][wrong[take]], s=1, c="#c62828", linewidths=0, rasterized=True, label="Disagrees")
    _style_map(overview)
    overview.set_title("Voxels whose predicted class differs from the majority reference class")
    overview.legend(loc="upper right", markerscale=6, fontsize=8)
    notes = []
    origin = cloud["origin"]
    rng = np.random.default_rng(7)
    for index, (role, row) in enumerate(chosen):
        ax = fig.add_subplot(grid[1, index])
        rect = Rectangle((row["xmin"], row["ymin"]), 60, 60, fill=False, edgecolor="black", linewidth=0.8)
        overview.add_patch(rect)
        px = cloud["x"] + origin[0]
        py = cloud["y"] + origin[1]
        keep = (px >= row["xmin"]) & (px <= row["xmax"]) & (py >= row["ymin"]) & (py <= row["ymax"])
        idx = np.flatnonzero(keep)
        if idx.size > 6000:
            idx = rng.choice(idx, size=6000, replace=False)
        for code in (CLASS_LOW, CLASS_TERRAIN, CLASS_BUILDING, CLASS_TREE, CLASS_OTHER):
            part = idx[predicted[idx] == code]
            if part.size:
                ax.scatter(px[part], py[part], s=2, c=CLASS_COLORS[code], linewidths=0, rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(row["xmin"], row["xmax"])
        ax.set_ylim(row["ymin"], row["ymax"])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.set_xlabel("Easting (m)", fontsize=8)
        if index == 0:
            ax.set_ylabel("Northing (m)", fontsize=8)
        ax.set_title(role, fontsize=9)
        ax.tick_params(labelsize=7)
        _plain_ticks(ax)
        notes.append(
            {
                "role": role,
                "xmin": float(row["xmin"]),
                "xmax": float(row["xmax"]),
                "ymin": float(row["ymin"]),
                "ymax": float(row["ymax"]),
                "note": _caption(row, role),
            }
        )
    fig.suptitle("Wrong classifications")
    _save(fig, path)
    return notes


def plot_confusion(objects_score: dict, tile_score: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, score, title in (
        (axes[0], objects_score, "Selected objects"),
        (axes[1], tile_score, "Whole point set"),
    ):
        matrix = np.asarray(score["confusion"], dtype=float)
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(score["labels"])), score["labels"], rotation=30, ha="right")
        ax.set_yticks(range(len(score["labels"])), score["labels"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Reference")
        ax.set_title(title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", fontsize=7, color="black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def plot_experiments(frame: pd.DataFrame, path: Path) -> None:
    if frame is None or frame.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    specs = (
        (axes[0, 0], "E1", "voxel_size", "precision", "E1 precision"),
        (axes[0, 1], "E1", "voxel_size", "recall", "E1 recall"),
        (axes[1, 0], "E2", "feature_set", "precision", "E2 precision"),
        (axes[1, 1], "E2", "feature_set", "recall", "E2 recall"),
    )
    classes = ("terrain", "building", "tree")
    colors = {"terrain": CLASS_COLORS[CLASS_TERRAIN], "building": CLASS_COLORS[CLASS_BUILDING], "tree": CLASS_COLORS[CLASS_TREE]}
    for ax, experiment, key, metric, title in specs:
        part = frame[frame["experiment"] == experiment]
        if part.empty:
            ax.set_title(title + " (no rows)")
            continue
        x = np.arange(len(part))
        width = 0.25
        for offset, name in enumerate(classes):
            ax.bar(x + (offset - 1) * width, part[f"{metric}_{name}"], width=width, color=colors[name], label=name)
        ax.plot(x, part["macro_f1"], color="black", marker="o", linewidth=1.2, label="macro-F1")
        labels = [f"{value:.1f} m" if key == "voxel_size" else str(value) for value in part[key]]
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.suptitle("Macro-F1 chooses the voxel size. Precision and recall are shown for the three classes.")
    _save(fig, path)


def plot_extra_experiments(frame: pd.DataFrame, path: Path) -> None:
    """E3, E4 and E5. Figure 11 keeps the original voxel-size and feature-set comparison."""
    if frame is None or frame.empty:
        return
    wanted = [name for name in ("E3", "E4a", "E5", "E4b") if (frame["experiment"] == name).any()]
    if not wanted:
        return
    fig, axes = plt.subplots(1, len(wanted), figsize=(4.2 * len(wanted), 4.2), constrained_layout=True, squeeze=False)
    classes = ("terrain", "building", "tree")
    colors = {"terrain": CLASS_COLORS[CLASS_TERRAIN], "building": CLASS_COLORS[CLASS_BUILDING], "tree": CLASS_COLORS[CLASS_TREE]}
    for ax, experiment in zip(axes[0], wanted):
        part = frame[frame["experiment"] == experiment]
        x = np.arange(len(part))
        width = 0.25
        for offset, name in enumerate(classes):
            ax.bar(x + (offset - 1) * width, part[f"f1_{name}"], width=width, color=colors[name], label=name)
        ax.plot(x, part["macro_f1"], color="black", marker="o", linewidth=1.2, label="macro-F1")
        ax.set_xticks(x, [str(value) for value in part["run_id"]], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("F1")
        ax.set_title(experiment)
        ax.legend(fontsize=7)
    fig.suptitle("Later experiments. The main method is the highest macro-F1, excluding the circular set c.")
    _save(fig, path)


def write_all_figures(cloud, result, voxel_sets, experiments, figures_dir: Path, cfg: dict) -> list[dict]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    limit = int((cfg.get("figures") or {}).get("overview_sample", 200000))
    zoom = resolve_zoom(cloud, cfg)
    plot_flowchart(figures_dir / "01_flowchart.png", cfg)
    if voxel_sets:
        plot_voxelization(voxel_sets, zoom, figures_dir / "02_voxelization.png")
    voxels = result["voxels"]
    plot_feature_maps(voxels, figures_dir / "03_feature_maps.png", limit)
    plot_clusters(voxels, result["mapping"], figures_dir / "04_clusters.png", limit)
    plot_overview(voxels, figures_dir / "05_classification_overview.png", limit)
    from .evaluate import object_indices

    indices = object_indices(cloud, result["objects"], cfg)
    _paired_objects(cloud, indices, result["point_pred"], result["objects"], "tree", figures_dir / "06_trees.png")
    _paired_objects(cloud, indices, result["point_pred"], result["objects"], "building", figures_dir / "07_buildings.png")
    plot_terrain_rectangles(voxels, result["objects"], figures_dir / "08_terrain_rectangles.png", limit)
    notes = plot_errors(cloud, voxels, result["point_pred"], figures_dir / "09_errors.png", limit)
    plot_confusion(result["objects_score"], result["tile_score"], figures_dir / "10_confusion.png")
    plot_experiments(experiments, figures_dir / "11_experiments.png")
    plot_extra_experiments(experiments, figures_dir / "12_extra_experiments.png")
    return notes
