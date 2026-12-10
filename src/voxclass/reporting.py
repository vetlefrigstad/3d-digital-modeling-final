"""Text summary used to write the report. Numbers come from the run; the caveats are fixed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import NAMING_FEATURES


def _table(headers: list[str], rows: list[list]) -> str:
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _f3(value: float) -> str:
    return f"{float(value):.3f}"


def _confusion_table(score: dict) -> str:
    labels = score["labels"]
    matrix = np.asarray(score["confusion"], dtype=int)
    headers = ["reference \\ predicted", *labels]
    rows = []
    for index, name in enumerate(labels):
        rows.append([name, *[int(value) for value in matrix[index]]])
    return _table(headers, rows)


def _class_table(score: dict) -> str:
    rows = []
    for name, stats in score["per_class"].items():
        rows.append([name, _f3(stats["precision"]), _f3(stats["recall"]), _f3(stats["f1"]), int(stats["support"])])
    return _table(["class", "precision", "recall", "F1", "support"], rows)


def _largest_off_diagonal(score: dict) -> str:
    labels = score["labels"]
    matrix = np.asarray(score["confusion"], dtype=int)
    best = None
    for i, ref in enumerate(labels):
        for j, pred in enumerate(labels):
            if i == j:
                continue
            count = int(matrix[i, j])
            if best is None or count > best[0]:
                best = (count, ref, pred)
    if best is None or best[0] == 0:
        return "The selected objects have no off-diagonal counts."
    return (
        f"The largest off-diagonal count on the selected objects is reference {best[1]} "
        f"predicted as {best[2]} ({best[0]} points)."
    )


def _experiment_observations(frame: pd.DataFrame, chosen_size: float) -> str:
    if frame is None or frame.empty:
        return "E1 and E2 were not available when this summary was written."
    e1 = frame[frame["experiment"] == "E1"]
    bits = []
    if not e1.empty:
        listed = ", ".join(
            f"{row.voxel_size:.1f} m macro-F1 {_f3(row.macro_f1)}" for row in e1.itertuples(index=False)
        )
        bits.append(
            f"E1 compared voxel sizes with feature set b and k = 8. Macro-F1 on the selected objects was {listed}. "
            f"The chosen size is {chosen_size:.1f} m. A tie in macro-F1 keeps 1.0 m."
        )
    e2 = frame[frame["experiment"] == "E2"]
    if not e2.empty:
        listed = ", ".join(
            f"set {row.feature_set} macro-F1 {_f3(row.macro_f1)} (accuracy {_f3(row.oa_objects)})"
            for row in e2.itertuples(index=False)
        )
        bits.append(
            f"E2 used the chosen voxel size. {listed}. "
            "Set c adds height above the reference terrain and ExG. Those quantities also built the reference, "
            "so a higher score for set c is not taken as the main method."
        )
    return " ".join(bits)


def write_summary(path: Path, context: dict) -> None:
    cfg = context["cfg"]
    info = context["info"]
    main = context["main_row"]
    objects_score = context["objects_score"]
    tile_score = context["tile_score"]
    neighbourhood = cfg["neighbourhood"]
    counts = info.get("class_counts", {})
    mapping_rows = []
    for row in context["mapping"]:
        mapping_rows.append(
            [
                row["cluster"],
                row["class_name"],
                row["n_voxels"],
                row["reason"],
            ]
        )
    mean_rows = []
    for row in context["mapping"]:
        mean_rows.append([row["cluster"], row["class_name"], *[_f3(row["means"][name]) for name in NAMING_FEATURES]])
    diag_rows = []
    for row in context["diagnostic"]:
        counts_ref = row["reference_majority_counts"]
        diag_rows.append(
            [
                row["cluster"],
                row["predicted_name"],
                counts_ref.get("low vegetation", 0),
                counts_ref.get("terrain", 0),
                counts_ref.get("building", 0),
                counts_ref.get("tree", 0),
            ]
        )
    notes = context["selection_notes"]
    error_lines = context.get("error_notes") or []
    error_text = "\n".join(f"- {item['note']}" for item in error_lines) or "- No error window was retained."
    experiments = context.get("experiments")
    experiment_table = "_No experiment table._"
    if isinstance(experiments, pd.DataFrame) and not experiments.empty:
        headers = [
            "run",
            "voxel m",
            "set",
            "valid voxels",
            "runtime s",
            "precision terrain",
            "recall terrain",
            "precision building",
            "recall building",
            "precision tree",
            "recall tree",
            "macro-F1",
            "accuracy",
        ]
        rows = []
        for row in experiments.itertuples(index=False):
            rows.append(
                [
                    row.run_id,
                    f"{row.voxel_size:.1f}",
                    row.feature_set,
                    int(row.n_valid),
                    f"{row.runtime_s:.1f}",
                    _f3(row.precision_terrain),
                    _f3(row.recall_terrain),
                    _f3(row.precision_building),
                    _f3(row.recall_building),
                    _f3(row.precision_tree),
                    _f3(row.recall_tree),
                    _f3(row.macro_f1),
                    _f3(row.oa_objects),
                ]
            )
        experiment_table = _table(headers, rows)

    text = f"""# Results summary

Public repository: {context["repo_url"]}

## Data

The tile is `32-1-510-215-63.las` (LAS 1.2, point format 3), central Trondheim, UTM zone 32N. This run used {info["n_points"]} points. Reference counts in the extra-bytes field `class`: {counts}.

The Assignment 1 reference was built from height above ground and an excess-green threshold. Poles, masts, boats and playground equipment above 2.5 m can be labelled building, and the river surface is labelled terrain. The main classifier therefore uses geometric features only.

{"A bounding box was used: " + str(info.get("bbox")) + "." if info.get("bbox") else "The run covers the whole tile."}

## Parameters

Voxel size {float(cfg["voxel"]["size"]):.1f} m was selected from E1 by macro-F1 of terrain, building and tree. A numerical tie keeps 1.0 m. Voxels with fewer than {int(cfg["voxel"]["min_points"])} points are sparse and receive the label of the nearest valid centroid, so every point has a prediction.

Relative height is the voxel centroid z minus the minimum z inside {float(neighbourhood["height_radius_m"]):.0f} m, from a minimum filter on a {float(neighbourhood["raster_m"]):.0f} m minimum-z raster. Empty raster cells are +inf and do not win the minimum. A 1 m column under a roof has no laser returns, so a column feature would make a flat roof look like terrain. The wider window still sees the street.

2D z-range is the maximum z minus the minimum z inside a vertical cylinder of radius {float(neighbourhood["cylinder_radius_m"]):.0f} m, again on the 1 m raster. The 3D/2D density ratio is the number of points in a sphere of that radius divided by the number of points in the vertical cylinder. The sphere count is a sum over 1 m bins, not an exact point query.

Terrain rectangles must be at least {float(cfg["evaluation"]["terrain_min_fraction"]):.0%} reference terrain and at least {float(cfg["evaluation"]["terrain_min_density"]):.0f} points/m², so the river surface is not selected.

k-means (k = {int(cfg["classify"]["k"])}, `n_init` = 10, seed {int(cfg["classify"]["seed"])}) is fit on {int(main["kmeans_sample_size"])} valid voxels, or on all of them if fewer are valid, and the remaining voxels are assigned with `predict`.

## Features used for clustering and for naming

Clustering features for the main run (set {main["feature_set"]}): {", ".join(context["clustering_features"])}.

Naming features, the same in E1 and in E2a–c: {", ".join(NAMING_FEATURES)}. High and low are the two sides of the largest gap in the sorted cluster means. A fixed quantile cut through the elevated group, because tree crowns sit slightly above roofs, and left the roof cluster unnamed. The gap follows the break between ground and everything above it. A feature with no gap of at least a fifth of its range is not used as high or low. Height above the reference DTM and ExG are not naming features. In E2c they change the clusters only.

Sum of eigenvalues, omnivariance and the plane residual are log-transformed before the z-score. The other clustering features are z-scored as they are.

## Cluster mapping

{_table(["cluster", "class", "voxels", "reason"], mapping_rows)}

Naming-feature means:

{_table(["cluster", "class", *NAMING_FEATURES], mean_rows)}

Reference composition of each cluster after naming. This table was not used to choose the names.

{_table(["cluster", "name", "low vegetation", "terrain", "building", "tree"], diag_rows)}

## Evaluation objects

Twenty objects were requested for each class. Buildings and trees are 8-connected components on a 1 m raster. A cell is on when it holds at least three points of the class and those points are at least half of the cell. The target footprint is 50–5000 m² for buildings and 5–200 m² for trees. If fewer than 20 components fall in that band, the area limits are relaxed and the relaxation is recorded here. Terrain objects are 10 m squares. Objects are spread with farthest-point sampling (seed {int(cfg["evaluation"]["seed"])}).

- Buildings: {notes.get("building", "")}
- Trees: {notes.get("tree", "")}
- Terrain: {notes.get("terrain", "")}

The object list is `results/eval_objects.csv`.

## Scores on the selected objects

Overall accuracy {_f3(objects_score["overall_accuracy"])}. Macro-F1 {_f3(objects_score["macro_f1"])}. Points inside the objects: {objects_score["n_points"]}.

{_class_table(objects_score)}

{_confusion_table(objects_score)}

{_largest_off_diagonal(objects_score)}

## Scores on the whole point set

Overall accuracy {_f3(tile_score["overall_accuracy"])}. Macro-F1 {_f3(tile_score["macro_f1"])}. This is a secondary result. The 20 objects are the evaluation the assignment asks for.

{_class_table(tile_score)}

{_confusion_table(tile_score)}

## Experiments

{experiment_table}

{_experiment_observations(experiments if isinstance(experiments, pd.DataFrame) else None, float(cfg["voxel"]["size"]))}

## Typical errors

{error_text}

Flat roofs are separated from terrain by relative height, not by the 3 m z-range, because a wide roof is locally flat. Tree edges and building walls can share a voxel. Cars, poles and boats can be reference buildings because of how Assignment 1 was labelled. The river remains reference terrain even when it is not selected as an evaluation rectangle.

## Runtime

Voxel features for the main size took {float(main["voxel_seconds"]):.1f} s (this is the original compute time, including when it was loaded from the cache). Classification took {float(main["classify_seconds"]):.1f} s. The experiment row `runtime_s` is the sum of those two and does not include figure drawing or writing the LAS file.

## Circularity

Feature set c adds height above a DTM built from reference class 2, and mean ExG from the 8-bit colour (`2G - R - B` after shifting the uint16 channels down by 8 bits). The reference itself used height above ground and ExG. Set c is an extra comparison. The reported classification uses set b.

## Reproducing the run

`python main.py --config configs/default.yml` repeats the main classification. `python scripts/run_experiments.py` repeats E1 and E2. The voxel caches and the point cache are local and git-ignored.
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
