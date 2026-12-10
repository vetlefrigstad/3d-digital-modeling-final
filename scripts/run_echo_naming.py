"""Name the +echo clusters once more with multi_return_frac, on the tuning set only.

The kept variant is then written as the published map: figures 03-10, figure 13
and classified.las. Figures 11-12 are left untouched.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from voxclass.classify import apply_names, fill_sparse, fit_predict, name_clusters, reference_diagnostic, terrain_height_means, write_mapping
from voxclass.config import load_config, with_overrides
from voxclass.evaluate import balanced_sample, metrics_frame, object_indices, object_mask, score_predictions
from voxclass.features import add_echo_features
from voxclass.figures import (
    _paired_objects,
    plot_before_after,
    plot_clusters,
    plot_confusion,
    plot_errors,
    plot_feature_maps,
    plot_overview,
    plot_terrain_rectangles,
)
from voxclass.io import attach_echo, write_classified_las
from voxclass.paths import resolve
from voxclass.pipeline import ensure_voxels, prepare_cloud
from voxclass.reporting import _class_table, _confusion_table, _largest_off_diagonal

GAIN = 0.02
NAMING_COLS = ["linearity", "planarity", "scattering", "omnivariance", "slope", "h_rel", "z_range", "density_ratio", "multi_return_frac"]


def _f3(value: float) -> str:
    return f"{float(value):.3f}"


def _materialize(cluster: np.ndarray, mapping: list[dict], voxels: dict) -> tuple[np.ndarray, np.ndarray]:
    pred = apply_names(cluster, mapping)
    filled = np.array(cluster, copy=True)
    fill_sparse(filled, pred, voxels["centroid"], voxels["valid"])
    return pred, filled


def _score_pair(labels, predicted, mask, balanced_idx) -> tuple[dict, dict]:
    return (
        score_predictions(labels[mask], predicted[mask]),
        score_predictions(labels[balanced_idx], predicted[balanced_idx]),
    )


def _replace_between(text: str, start: str, end: str, body: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[:i] + start + "\n\n" + body.strip() + "\n\n" + text[j:]


def _mapping_table(mapping: list[dict]) -> str:
    rows = [f"| {row['cluster']} | {row['class_name']} | {row['n_voxels']} | {row['reason']} |" for row in mapping]
    return "\n".join(["| cluster | class | voxels | reason |", "| --- | --- | --- | --- |", *rows])


def _means_table(mapping: list[dict]) -> str:
    header = "| cluster | class | " + " | ".join(NAMING_COLS) + " |"
    rule = "| --- | --- | " + " | ".join("---" for _ in NAMING_COLS) + " |"
    rows = []
    for row in mapping:
        cells = [_f3(row["means"][name]) for name in NAMING_COLS]
        rows.append(f"| {row['cluster']} | {row['class_name']} | " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *rows])


def _echo_means_table(mapping: list[dict]) -> str:
    rows = [
        f"| {row['cluster']} | {row['class_name']} | {_f3(row['means']['multi_return_frac'])} |"
        for row in mapping
    ]
    return "\n".join(
        [
            "| cluster | +echo class | multi_return_frac |",
            "| --- | --- | ---: |",
            *rows,
        ]
    )


def _ref_table(diagnostic: list[dict]) -> str:
    rows = []
    for row in diagnostic:
        counts = row["reference_majority_counts"]
        rows.append(
            f"| {row['cluster']} | {row['predicted_name']} | {counts['low vegetation']} | {counts['terrain']} | {counts['building']} | {counts['tree']} |"
        )
    return "\n".join(
        [
            "| cluster | name | low vegetation | terrain | building | tree |",
            "| --- | --- | --- | --- | --- | --- |",
            *rows,
        ]
    )


def _voxel_from_points(point_pred: np.ndarray, inverse: np.ndarray, n_vox: int) -> np.ndarray:
    _unique, first = np.unique(inverse, return_index=True)
    if _unique.size != n_vox:
        raise RuntimeError("The saved baseline does not cover every voxel.")
    return np.asarray(point_pred)[first]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(resolve("configs/default.yml"))
    cfg = with_overrides(cfg, features__echo_naming=False, features__set="b+echo")
    cloud = prepare_cloud(cfg)
    attach_echo(cloud, cfg)
    results = resolve("results")
    figures = resolve("figures")
    test_objects = pd.read_csv(results / "eval_objects.csv")
    tuning = pd.read_csv(results / "tuning_objects.csv")
    labels = cloud["labels"]
    tune_mask = object_mask(cloud, tuning, cfg)
    tune_balanced, _tune_per = balanced_sample(cloud, tuning, cfg)
    test_mask = object_mask(cloud, test_objects, cfg)
    test_balanced, test_per = balanced_sample(cloud, test_objects, cfg)

    voxels = ensure_voxels(cloud, cfg, 1.0, structure="grid")
    features = add_echo_features(
        voxels["features"],
        cloud["return_number"],
        cloud["number_of_returns"],
        voxels["inverse"],
        voxels["count"],
        voxels["valid"],
    )
    cluster, clustering_names, sample_size = fit_predict(
        features,
        voxels["valid"],
        "b+echo",
        int(cfg["classify"]["k"]),
        int(cfg["classify"]["sample_size"]),
        int(cfg["classify"]["seed"]),
    )
    map_echo = name_clusters(features, cluster, echo_naming=False)
    map_rule = name_clusters(features, cluster, echo_naming=True)
    pred_echo, cluster_echo = _materialize(cluster, map_echo, voxels)
    pred_rule, cluster_rule = _materialize(cluster, map_rule, voxels)
    point_echo = pred_echo[voxels["inverse"]]
    point_rule = pred_rule[voxels["inverse"]]
    tune_echo_point, tune_echo_bal = _score_pair(labels, point_echo, tune_mask, tune_balanced)
    tune_rule_point, tune_rule_bal = _score_pair(labels, point_rule, tune_mask, tune_balanced)
    logging.info("+echo tuning balanced %.3f", tune_echo_bal["macro_f1"])
    logging.info("+echo+echonaming tuning balanced %.3f", tune_rule_bal["macro_f1"])
    keep_rule = float(tune_rule_bal["macro_f1"]) >= float(tune_echo_bal["macro_f1"]) + GAIN - 1e-12
    if keep_rule:
        kept_name = "+echo+echonaming"
        mapping, diagnostic_src = map_rule, pred_rule
        point_pred, vox_pred, vox_cluster = point_rule, pred_rule, cluster_rule
        tune_point, tune_bal = tune_rule_point, tune_rule_bal
    else:
        kept_name = "+echo"
        mapping, diagnostic_src = map_echo, pred_echo
        point_pred, vox_pred, vox_cluster = point_echo, pred_echo, cluster_echo
        tune_point, tune_bal = tune_echo_point, tune_echo_bal
    diagnostic = reference_diagnostic(cluster, voxels["majority"], mapping)
    height = terrain_height_means(features, cluster, mapping, voxels["valid"])
    test_point, test_bal = _score_pair(labels, point_pred, test_mask, test_balanced)
    tile = score_predictions(labels, point_pred)
    logging.info(
        "Kept %s. Test point macro-F1 %.3f, balanced %.3f",
        kept_name,
        test_point["macro_f1"],
        test_bal["macro_f1"],
    )

    voxels["features"] = features
    voxels["pred"] = vox_pred
    voxels["cluster"] = vox_cluster
    limit = int(cfg["figures"]["overview_sample"])
    plot_feature_maps(voxels, figures / "03_feature_maps.png", limit)
    plot_clusters(voxels, mapping, figures / "04_clusters.png", limit)
    plot_overview(voxels, figures / "05_classification_overview.png", limit)
    indices = object_indices(cloud, test_objects, cfg)
    _paired_objects(cloud, indices, point_pred, test_objects, "tree", figures / "06_trees.png")
    _paired_objects(cloud, indices, point_pred, test_objects, "building", figures / "07_buildings.png")
    plot_terrain_rectangles(voxels, test_objects, figures / "08_terrain_rectangles.png", limit)
    error_notes = plot_errors(cloud, voxels, point_pred, figures / "09_errors.png", limit)
    plot_confusion(test_point, tile, figures / "10_confusion.png")

    with np.load(results / "cache" / "main_pred.npz") as data:
        baseline_points = np.array(data["pred"])
    baseline_check = score_predictions(labels[test_mask], baseline_points[test_mask])
    if abs(baseline_check["macro_f1"] - 0.545206) > 1e-3:
        raise RuntimeError("main_pred.npz is not the set-b baseline, so figure 13 would be wrong.")
    before = {
        "centroid": voxels["centroid"],
        "origin": voxels["origin"],
        "pred": _voxel_from_points(baseline_points, voxels["inverse"], int(voxels["count"].size)),
    }
    after_title = "After: +echo" if kept_name == "+echo" else "After: +echo with echo naming"
    plot_before_after(
        before,
        {"centroid": voxels["centroid"], "origin": voxels["origin"], "pred": vox_pred},
        figures / "13_before_after.png",
        "Before: baseline (set b)",
        after_title,
    )
    write_classified_las(resolve(cfg["output"]["classified_las"]), cloud, point_pred, vox_cluster[voxels["inverse"]])
    write_mapping(
        results / "mappings" / "main_1.0_b+echo.yml",
        "b+echo" if not keep_rule else "b+echo+echonaming",
        clustering_names,
        mapping,
        diagnostic,
        sample_size,
        int(cfg["classify"]["k"]),
    )

    metrics_frame(test_point).to_csv(results / "confusion_objects.csv")
    metrics_frame(test_bal).to_csv(results / "confusion_objects_balanced.csv")
    metrics_frame(tile).to_csv(results / "confusion_tile.csv")
    pd.DataFrame(
        [
            {
                "cluster": row["cluster"],
                "class_name": row["class_name"],
                "n_voxels": row["n_voxels"],
                "reason": row["reason"],
                **row["means"],
            }
            for row in mapping
        ]
    ).to_csv(results / "cluster_means.csv", index=False)
    pd.DataFrame(error_notes).to_csv(results / "error_windows.csv", index=False)

    text = (results / "results_summary.md").read_text(encoding="utf-8")
    text = text.replace(
        "The configuration kept after the held-out check is 1.0 m voxels, k = 8, a 20 m relative-height radius and feature set b+echo. The sections before \"Final round\" describe the published baseline without echo features. Figures 01–12 and `results/classified.las` are that baseline.",
        "The published map is 1.0 m voxels, k = 8, a 20 m relative-height radius and feature set b+echo"
        + (" with multi_return_frac used in the naming rules." if keep_rule else ".")
        + " Figures 03–10, figure 13 and `results/classified.las` are this map. Figures 11–12 remain the earlier E1–E5 comparison.",
    )
    text = text.replace(
        "Clustering features for the main run (set b): linearity, planarity, scattering, omnivariance, anisotropy, eigenentropy, sum_eigen, change_curvature, slope, residual, std_plane, z_range, density_ratio, h_rel.",
        "Clustering features for the main run (set b+echo): linearity, planarity, scattering, omnivariance, anisotropy, eigenentropy, sum_eigen, change_curvature, slope, residual, std_plane, z_range, density_ratio, h_rel, multi_return_frac, nonlast_frac.",
    )
    if keep_rule:
        text = text.replace(
            "The order is fixed: low relative height and low slope names terrain; high scattering or omnivariance names a tree;",
            "The order is fixed: low relative height and low slope names terrain; a high multi_return_frac, on the large-gap split, names a tree; high scattering or omnivariance names a tree;",
        )
    naming_note = (
        "multi_return_frac is a naming feature in this run."
        if keep_rule
        else "multi_return_frac was tested as a naming feature and was not adopted. The means below still list it for the +echo clusters."
    )
    cluster_body = "\n\n".join(
        [
            _mapping_table(mapping),
            "Naming-feature means:",
            "",
            _means_table(mapping),
            "",
            "Per-cluster mean multi_return_frac for +echo. The class column is the name given without the echo rule, so it can be compared with the mapping above when the rule changes a name.",
            "",
            _echo_means_table(map_echo),
            "",
            naming_note,
            "",
            "Reference composition of each cluster after naming. This table was not used to choose the names.",
            "",
            _ref_table(diagnostic),
        ]
    )
    text = _replace_between(text, "## Cluster mapping", "## Evaluation objects", cluster_body)
    score_body = "\n\n".join(
        [
            f"Overall accuracy {_f3(test_point['overall_accuracy'])}. Macro-F1 {_f3(test_point['macro_f1'])}. Points inside the objects: {test_point['n_points']}.",
            "",
            _class_table(test_point),
            "",
            _confusion_table(test_point),
            "",
            _largest_off_diagonal(test_point),
        ]
    )
    text = _replace_between(text, "## Scores on the selected objects", "## Before and after the naming and height changes", score_body)
    before_after = "\n".join(
        [
            "The baseline column is the published set-b map (1.0 m, k = 8, radius 20 m, no echo features). The kept column is the map in the tables above.",
            "",
            "|  | baseline | kept |",
            "| --- | ---: | ---: |",
            f"| object macro-F1 | 0.545 | {_f3(test_point['macro_f1'])} |",
            f"| object accuracy | 0.740 | {_f3(test_point['overall_accuracy'])} |",
            f"| balanced macro-F1 | 0.730 | {_f3(test_bal['macro_f1'])} |",
            f"| balanced accuracy | 0.725 | {_f3(test_bal['overall_accuracy'])} |",
            f"| tile accuracy | 0.723 | {_f3(tile['overall_accuracy'])} |",
            f"| tile macro-F1 | 0.725 | {_f3(tile['macro_f1'])} |",
            f"| terrain F1 | 0.500 | {_f3(test_point['per_class']['terrain']['f1'])} |",
            f"| building F1 | 0.842 | {_f3(test_point['per_class']['building']['f1'])} |",
            f"| tree F1 | 0.294 | {_f3(test_point['per_class']['tree']['f1'])} |",
        ]
    )
    text = _replace_between(text, "## Before and after the naming and height changes", "## Balanced object scores", before_after)
    balanced_body = "\n\n".join(
        [
            "Point-based scores above give a large building more weight than a tree. This secondary score gives every selected object the same number of points.",
            "",
            f"Each of the 60 objects contributes {int(test_per)} randomly drawn points (seed 42, without replacement). Overall accuracy {_f3(test_bal['overall_accuracy'])}. Macro-F1 {_f3(test_bal['macro_f1'])}. Points in the sample: {test_bal['n_points']}.",
            "",
            _class_table(test_bal),
            "",
            _confusion_table(test_bal),
        ]
    )
    text = _replace_between(text, "## Balanced object scores", "## Scores on the whole point set", balanced_body)
    tile_body = "\n\n".join(
        [
            f"Overall accuracy {_f3(tile['overall_accuracy'])}. Macro-F1 {_f3(tile['macro_f1'])}. This is a secondary result. The 20 objects are the evaluation the assignment asks for.",
            "",
            _class_table(tile),
            "",
            _confusion_table(tile),
        ]
    )
    text = _replace_between(text, "## Scores on the whole point set", "## Experiments", tile_body)
    bullets = "\n".join(f"- {row['note']}" for row in error_notes)
    text = _replace_between(text, "## Typical errors", "Flat roofs are separated from terrain", bullets + "\n\n")
    rule_test = (
        f"| +echo+echonaming | {_f3(tune_rule_bal['macro_f1'])} | "
        + (_f3(test_bal["macro_f1"]) if keep_rule else "—")
        + " |"
    )
    if "| +echo+echonaming |" not in text:
        text = text.replace(
            "| +echo | 0.761 | 0.754 |",
            "| +echo | 0.761 | " + (_f3(test_bal["macro_f1"]) if not keep_rule else "—") + " |\n" + rule_test,
        )
    decision = (
        f"+echo+echonaming has tuning object-balanced macro-F1 {_f3(tune_rule_bal['macro_f1'])}, "
        f"against {_f3(tune_echo_bal['macro_f1'])} for +echo. "
    )
    if keep_rule:
        decision += (
            f"The gain is at least {GAIN:.2f}, so echo naming is kept. "
            f"Its test object-balanced macro-F1 is {_f3(test_bal['macro_f1'])} and its point-based macro-F1 is {_f3(test_point['macro_f1'])}."
        )
    else:
        decision += (
            f"The gain is below {GAIN:.2f}, so +echo is kept. "
            f"Its test object-balanced macro-F1 is {_f3(test_bal['macro_f1'])} and its point-based macro-F1 is {_f3(test_point['macro_f1'])}. "
            "The echo-naming variant is not scored on the test set."
        )
    decision += " Gains of about 0.02 are close to sampling noise, so improvements of that size are small."
    if keep_rule:
        text = re.sub(
            r"The highest tuning score is \+echo\+smoothing at [0-9.]+\. The kept method is \+echo because[^\n]*\n+",
            "",
            text,
            count=1,
        )
    old_end = "Figure `figures/13_before_after.png` shows the published baseline on the left and the kept configuration on the right. Figures 01–12 and `results/classified.las` are still that published baseline."
    new_end = (
        decision
        + "\n\nFigure `figures/13_before_after.png` shows the set-b baseline on the left and the kept configuration on the right. "
        "Figures 03–10 and `results/classified.las` are the kept configuration. Figures 11–12 remain the E1–E5 comparison."
    )
    if old_end not in text:
        raise RuntimeError("Could not find the summary sentence that still calls figures 01–12 the baseline.")
    text = text.replace(old_end, new_end)
    if height["h_rel_after"] is not None:
        text = text.replace(
            "On the voxels named terrain, mean relative height was 3.82 m with the raw minimum and 2.31 m after replacing cells more than 1.5 m below their 3×3 median (6800 cells replaced, 275182 terrain voxels).",
            "On the voxels named terrain, mean relative height was "
            f"{height['h_rel_before']:.2f} m with the raw minimum and {height['h_rel_after']:.2f} m after replacing cells more than 1.5 m below their 3×3 median "
            f"(6800 cells replaced, {height['n_voxels']} terrain voxels).",
        )
    (results / "results_summary.md").write_text(text, encoding="utf-8")
    (results / "final_choice.json").write_text(
        json.dumps(
            {
                "chosen": kept_name,
                "tune_balanced": float(tune_bal["macro_f1"]),
                "test_balanced": float(test_bal["macro_f1"]),
                "tune_point": float(tune_point["macro_f1"]),
                "test_point": float(test_point["macro_f1"]),
                "decision": decision,
                "tuning_per_object": int(_tune_per),
                "test_per_object": int(test_per),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_path = resolve("configs/default.yml")
    cfg_text = cfg_path.read_text(encoding="utf-8")
    cfg_text = cfg_text.replace("echo_naming: false", "echo_naming: true" if keep_rule else "echo_naming: false")
    cfg_path.write_text(cfg_text, encoding="utf-8")
    if keep_rule:
        rules = resolve("configs/cluster_mapping.yml")
        extra = (
            "\n# When features.echo_naming is true, one more rule sits after terrain and\n"
            "# before the building fallback: high multi_return_frac, from the same gap\n"
            "# split as the other naming features, names the cluster tree.\n"
        )
        current = rules.read_text(encoding="utf-8")
        if "echo_naming" not in current:
            rules.write_text(current.rstrip() + extra, encoding="utf-8")

    scores = pd.read_csv(results / "tuning_scores.csv")
    extra_row = {
        "run_id": "echo_echonaming",
        "label": "+echo+echonaming",
        "tune_balanced": tune_rule_bal["macro_f1"],
        "tune_point": tune_rule_point["macro_f1"],
        "test_balanced": test_bal["macro_f1"] if keep_rule else np.nan,
        "test_point": test_point["macro_f1"] if keep_rule else np.nan,
        "eligible": True,
        "complexity": 2,
    }
    scores = pd.concat([scores, pd.DataFrame([extra_row])], ignore_index=True)
    scores.to_csv(results / "tuning_scores.csv", index=False)
    (results / "run_meta.json").write_text(
        json.dumps(
            {
                "voxel_size": 1.0,
                "feature_set": "b+echo",
                "echo_naming": keep_rule,
                "kept": kept_name,
                "macro_f1_objects": test_point["macro_f1"],
                "overall_accuracy_objects": test_point["overall_accuracy"],
                "macro_f1_balanced": test_bal["macro_f1"],
                "macro_f1_tile": tile["macro_f1"],
                "overall_accuracy_tile": tile["overall_accuracy"],
                "tune_balanced_echo": tune_echo_bal["macro_f1"],
                "tune_balanced_echonaming": tune_rule_bal["macro_f1"],
                "n_points": int(cloud["x"].size),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "kept": kept_name,
                "tune_echo_balanced": tune_echo_bal["macro_f1"],
                "tune_rule_balanced": tune_rule_bal["macro_f1"],
                "test_point": test_point["per_class"],
                "test_point_macro_f1": test_point["macro_f1"],
                "test_balanced": test_bal["per_class"],
                "test_balanced_macro_f1": test_bal["macro_f1"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
