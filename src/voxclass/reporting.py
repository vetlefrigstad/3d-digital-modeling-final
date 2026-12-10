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


BEFORE = {
    "macro_f1": 0.459,
    "accuracy": 0.510,
    "tile_accuracy": 0.548,
    "terrain_f1": 0.420,
    "building_f1": 0.666,
    "building_recall": 0.510,
    "tree_f1": 0.290,
    "h_rel": 6.85,
    "other_clusters": "4 of 8",
}


def _before_after(objects_score: dict, tile_score: dict, height: dict, mapping: list[dict]) -> str:
    other = sum(1 for row in mapping if row["class_name"] == "other")
    after_h = height.get("h_rel_after")
    rows = [
        ["object macro-F1", _f3(BEFORE["macro_f1"]), _f3(objects_score["macro_f1"])],
        ["object accuracy", _f3(BEFORE["accuracy"]), _f3(objects_score["overall_accuracy"])],
        ["tile accuracy", _f3(BEFORE["tile_accuracy"]), _f3(tile_score["overall_accuracy"])],
        ["terrain F1", _f3(BEFORE["terrain_f1"]), _f3(objects_score["per_class"]["terrain"]["f1"])],
        ["building F1", _f3(BEFORE["building_f1"]), _f3(objects_score["per_class"]["building"]["f1"])],
        ["building recall", _f3(BEFORE["building_recall"]), _f3(objects_score["per_class"]["building"]["recall"])],
        ["tree F1", _f3(BEFORE["tree_f1"]), _f3(objects_score["per_class"]["tree"]["f1"])],
        [
            "terrain mean h_rel (m)",
            _f3(BEFORE["h_rel"]),
            "n/a" if after_h is None else f"{float(after_h):.2f}",
        ],
        ["clusters named other", BEFORE["other_clusters"], f"{other} of {len(mapping)}"],
    ]
    return _table(["", "before", "after"], rows)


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
    for experiment, sentence in (
        (
            "E3",
            "E3 changed only k, with the new naming rule and the E1 voxel size. ",
        ),
        (
            "E4a",
            "E4a replaced the voxel eigen features with the same features computed from the voxel plus its 26 neighbours. ",
        ),
        (
            "E5",
            "E5 changed the radius of the relative-height minimum. ",
        ),
        (
            "E4b",
            "E4b replaced the fixed grid with an octree that splits a voxel into eight while it has more than max_points points and stays above min_size. ",
        ),
    ):
        part = frame[frame["experiment"] == experiment]
        if part.empty:
            continue
        listed = ", ".join(f"{row.run_id} macro-F1 {_f3(row.macro_f1)}" for row in part.itertuples(index=False))
        bits.append(sentence + listed + ".")
    bits.append(
        "The reported map is the geometric run with the highest object macro-F1. "
        "Set c can score higher, and it is not eligible, because it uses the reference DTM and ExG."
    )
    bits.append(
        "Voxel size, k, the eigen-feature variant and the height radius were chosen by macro-F1 on the same 20 objects "
        "that are reported, so those scores are somewhat optimistic."
    )
    return "\n\n".join(bits)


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
    height = context.get("height") or {}
    before_h = height.get("h_rel_before")
    after_h = height.get("h_rel_after")
    height_sentence = "The terrain-cluster mean relative height was not available for this run."
    if before_h is not None and after_h is not None:
        height_sentence = (
            f"On the voxels named terrain, mean relative height was {float(before_h):.2f} m "
            f"with the raw minimum and {float(after_h):.2f} m after replacing cells more than "
            f"{float(neighbourhood.get('outlier_gap_m', 1.5)):.1f} m below their 3×3 median "
            f"({int(context.get('n_low_outliers') or 0)} cells replaced, "
            f"{int(height.get('n_voxels') or 0)} terrain voxels). "
            "The 3×3 median removes scattered pits. It does not remove the river, which is wider than 3 m, "
            f"so a {float(neighbourhood['height_radius_m']):.0f} m window that reaches the river still keeps terrain a few metres above that minimum."
        )
    balanced = context.get("balanced_score")
    per_object = context.get("balanced_per_object")
    balanced_text = "The balanced object sample was not computed for this run."
    if isinstance(balanced, dict):
        balanced_text = (
            f"Each of the 60 objects contributes {int(per_object) if per_object else 'the same number of'} "
            f"randomly drawn points (seed {int(cfg['evaluation']['seed'])}, without replacement). "
            f"Overall accuracy {_f3(balanced['overall_accuracy'])}. Macro-F1 {_f3(balanced['macro_f1'])}. "
            f"Points in the sample: {balanced['n_points']}.\n\n"
            f"{_class_table(balanced)}\n\n{_confusion_table(balanced)}"
        )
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
            "balanced macro-F1",
        ]
        rows = []
        for row in experiments.itertuples(index=False):
            balanced_f1 = getattr(row, "macro_f1_balanced", None)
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
                    "" if balanced_f1 is None or (isinstance(balanced_f1, float) and not np.isfinite(balanced_f1)) else _f3(balanced_f1),
                ]
            )
        experiment_table = _table(headers, rows)

    if bool(cfg.get("features", {}).get("echo_naming", False)):
        reported_line = "The reported classification uses set b+echo with the echo naming rule."
    else:
        reported_line = "The reported classification uses set b."

    text = f"""# Results summary

Public repository: {context["repo_url"]}

## Data

The tile is `32-1-510-215-63.las` (LAS 1.2, point format 3), central Trondheim, UTM zone 32N. This run used {info["n_points"]} points. Reference counts in the extra-bytes field `class`: {counts}.

The Assignment 1 reference was built from height above ground and an excess-green threshold. Poles, masts, boats and playground equipment above 2.5 m can be labelled building, and the river surface is labelled terrain. The main classifier therefore uses geometric features only.

{"A bounding box was used: " + str(info.get("bbox")) + "." if info.get("bbox") else "The run covers the whole tile."}

## Parameters

Voxel size {float(cfg["voxel"]["size"]):.1f} m was selected from E1 by macro-F1 of terrain, building and tree. A numerical tie keeps 1.0 m. Voxels with fewer than {int(cfg["voxel"]["min_points"])} points are sparse and receive the label of the nearest valid centroid, so every point has a prediction.

Relative height is the voxel centroid z minus the minimum z inside {float(neighbourhood["height_radius_m"]):.0f} m, from a minimum filter on a {float(neighbourhood["raster_m"]):.0f} m minimum-z raster. Before that filter, a cell more than {float(neighbourhood.get("outlier_gap_m", 1.5)):.1f} m below the median of its finite 3×3 neighbours is replaced by that median. Empty raster cells are +inf and do not win the minimum. A 1 m column under a roof has no laser returns, so a column feature would make a flat roof look like terrain. The wider window still sees the street. {height_sentence}

2D z-range is the maximum z minus the minimum z inside a vertical cylinder of radius {float(neighbourhood["cylinder_radius_m"]):.0f} m, again on the 1 m raster. The 3D/2D density ratio is the number of points in a sphere of that radius divided by the number of points in the vertical cylinder. The sphere count is a sum over 1 m bins, not an exact point query.

Terrain rectangles must be at least {float(cfg["evaluation"]["terrain_min_fraction"]):.0%} reference terrain and at least {float(cfg["evaluation"]["terrain_min_density"]):.0f} points/m², so the river surface is not selected.

k-means (k = {int(cfg["classify"]["k"])}, `n_init` = 10, seed {int(cfg["classify"]["seed"])}) is fit on {int(main["kmeans_sample_size"])} valid voxels, or on all of them if fewer are valid, and the remaining voxels are assigned with `predict`.

## Features used for clustering and for naming

Clustering features for the main run (set {main["feature_set"]}): {", ".join(context["clustering_features"])}.

Naming features, the same in every experiment: {", ".join(NAMING_FEATURES)}. High and low are the two sides of the largest gap in the sorted cluster means. A feature with no gap of at least a fifth of its range is not used as high or low. The order is fixed: low relative height and low slope names terrain; high scattering or omnivariance names a tree; low vegetation is used only when a low cluster is clearly rough and not steep; every other cluster is a building. A slope near 0.31 rad (18°) is described as a roof pitch. A wall requires a slope of at least 45°. Linearity is included because a 1 m roof voxel is often linear along the scan lines rather than planar. Height above the reference DTM and ExG are not naming features. In E2c they change the clusters only. No cluster is left as other.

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

## Before and after the naming and height changes

The before column is the previous main run (1.0 m voxels, feature set b, k = 8, gap naming that could leave a cluster as other, raw 40 m minimum). The after column is this run.

{_before_after(objects_score, tile_score, height, context["mapping"])}

## Balanced object scores

Point-based scores above give a large building more weight than a tree. This secondary score gives every selected object the same number of points.

{balanced_text}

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

Feature set c adds height above a DTM built from reference class 2, and mean ExG from the 8-bit colour (`2G - R - B` after shifting the uint16 channels down by 8 bits). The reference itself used height above ground and ExG. Set c is an extra comparison. {reported_line}

## Reproducing the run

`python main.py --config configs/default.yml` repeats the main classification. `python scripts/run_experiments.py` repeats E1, E2, E3, E4a, E5 and E4b. The voxel caches and the point cache are local and git-ignored. Gaussian mixture was not run.
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
