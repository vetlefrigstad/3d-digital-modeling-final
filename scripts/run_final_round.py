"""Score saved and new variants on a tuning set, then test the chosen one once.

The published baseline (1.0 m, k = 8, radius 20 m, set b) is not rewritten.
Figures 01–12, classified.las and the earlier experiment tables stay as they are.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from voxclass.classify import _smooth_self_check, smooth_labels
from voxclass.config import load_config, with_overrides
from voxclass.evaluate import balanced_sample, object_mask, score_predictions, select_objects
from voxclass.features import EIGEN_FEATURES, add_echo_features, add_parent_eigen, with_neighbour_eigen
from voxclass.figures import plot_before_after
from voxclass.paths import resolve
from voxclass.pipeline import classify_voxels, ensure_voxels, prepare_cloud

GAIN = 0.02
PUBLISHED_TEST_POINT = 0.5452059971969204
PUBLISHED_TEST_BALANCED = 0.7304640663485187


@dataclass(frozen=True)
class Spec:
    run_id: str
    label: str
    delta: float
    radius: float
    k: int
    feature_set: str
    structure: str = "grid"
    neighbour: bool = False
    smooth: bool = False
    eligible: bool = True
    reuse_baseline: bool = False

    def complexity(self) -> int:
        cost = 0
        if abs(self.delta - 1.0) > 1e-9:
            cost += 1
        if self.k != 8:
            cost += 1
        if abs(self.radius - 20.0) > 1e-9:
            cost += 1
        if self.structure != "grid":
            cost += 1
        if self.neighbour:
            cost += 1
        if self.feature_set not in {"b"}:
            cost += 1
        if self.smooth:
            cost += 1
        return cost


def _specs() -> list[Spec]:
    rows = [
        Spec("baseline", "baseline", 1.0, 20.0, 8, "b", reuse_baseline=True),
        Spec("echo", "+echo", 1.0, 20.0, 8, "b+echo"),
        Spec("smooth", "+smoothing", 1.0, 20.0, 8, "b", smooth=True, reuse_baseline=True),
        Spec("echo_smooth", "+echo+smoothing", 1.0, 20.0, 8, "b+echo", smooth=True),
        Spec("multiscale", "+multiscale", 1.0, 20.0, 8, "b+ms"),
        Spec("E1_0.5_b", "E1_0.5_b", 0.5, 40.0, 8, "b"),
        Spec("E1_1.0_b", "E1_1.0_b", 1.0, 40.0, 8, "b"),
        Spec("E1_2.0_b", "E1_2.0_b", 2.0, 40.0, 8, "b"),
        Spec("E2_1.0_a", "E2_1.0_a", 1.0, 40.0, 8, "a"),
        Spec("E2_1.0_b", "E2_1.0_b", 1.0, 40.0, 8, "b"),
        Spec("E2_1.0_c", "E2_1.0_c", 1.0, 40.0, 8, "c", eligible=False),
        Spec("E3_1.0_k4", "E3_1.0_k4", 1.0, 40.0, 4, "b"),
        Spec("E3_1.0_k8", "E3_1.0_k8", 1.0, 40.0, 8, "b"),
        Spec("E3_1.0_k12", "E3_1.0_k12", 1.0, 40.0, 12, "b"),
        Spec("E3_1.0_k16", "E3_1.0_k16", 1.0, 40.0, 16, "b"),
        Spec("E4a_1.0_b26", "E4a_1.0_b26", 1.0, 40.0, 8, "b", neighbour=True),
        Spec("E5_1.0_h20", "E5_1.0_h20", 1.0, 20.0, 8, "b", reuse_baseline=True),
        Spec("E5_1.0_h40", "E5_1.0_h40", 1.0, 40.0, 8, "b"),
        Spec("E5_1.0_h80", "E5_1.0_h80", 1.0, 80.0, 8, "b"),
        Spec("E4b_1.0_octree", "E4b_1.0_octree", 1.0, 40.0, 8, "b", structure="octree"),
    ]
    return rows


def _echo_counts(return_number: np.ndarray, number_of_returns: np.ndarray) -> None:
    for name, values in (("return_number", return_number), ("number_of_returns", number_of_returns)):
        codes, counts = np.unique(values, return_counts=True)
        logging.info("%s %s", name, dict(zip(codes.tolist(), counts.tolist())))
    if np.unique(return_number).size < 2 or np.unique(number_of_returns).size < 2:
        raise RuntimeError("Echo fields do not vary; the echo experiment must be skipped.")


def _load_echo(cloud: dict) -> None:
    path = resolve("data/echo.npz")
    if not path.is_file():
        raise RuntimeError(f"Missing {path}. Build it from the LAS return fields first.")
    with np.load(path) as data:
        return_number = np.array(data["return_number"])
        number_of_returns = np.array(data["number_of_returns"])
    if return_number.size != cloud["x"].size:
        raise RuntimeError("Echo cache does not match the point cache.")
    cloud["return_number"] = return_number
    cloud["number_of_returns"] = number_of_returns
    _echo_counts(return_number, number_of_returns)


def _voxel_pred_from_points(point_pred: np.ndarray, inverse: np.ndarray, n_vox: int) -> np.ndarray:
    _unique, first = np.unique(inverse, return_index=True)
    if _unique.size != n_vox:
        raise RuntimeError("Point-to-voxel index does not cover every voxel.")
    return np.asarray(point_pred)[first]


def _score(labels: np.ndarray, predicted: np.ndarray, mask: np.ndarray, balanced_idx: np.ndarray) -> dict:
    point = score_predictions(labels[mask], predicted[mask])
    balanced = score_predictions(labels[balanced_idx], predicted[balanced_idx])
    return {
        "tune_point": float(point["macro_f1"]),
        "tune_balanced": float(balanced["macro_f1"]),
        "tune_point_oa": float(point["overall_accuracy"]),
        "tune_balanced_oa": float(balanced["overall_accuracy"]),
    }


def _cfg_for(base: dict, spec: Spec) -> dict:
    return with_overrides(
        base,
        voxel__size=spec.delta,
        voxel__structure=spec.structure,
        neighbourhood__height_radius_m=spec.radius,
        classify__k=spec.k,
        features__set=spec.feature_set if spec.feature_set in {"a", "b", "c"} else "b",
        features__neighbour_eigen=spec.neighbour,
    )


def _features_for(cloud: dict, voxels: dict, spec: Spec, parent: dict | None) -> dict | None:
    features = None
    if spec.neighbour:
        features = with_neighbour_eigen(cloud, voxels)
    if spec.feature_set == "b+echo":
        features = add_echo_features(
            voxels["features"] if features is None else features,
            cloud["return_number"],
            cloud["number_of_returns"],
            voxels["inverse"],
            voxels["count"],
            voxels["valid"],
        )
    elif spec.feature_set == "b+ms":
        if parent is None:
            raise RuntimeError("Multiscale features need the 2 m voxel grid.")
        features = add_parent_eigen(voxels["features"] if features is None else features, voxels, parent, 2.0)
    return features


def _predict(cloud: dict, voxels: dict, spec: Spec, parent: dict | None) -> tuple[np.ndarray, np.ndarray, int]:
    original = voxels["features"]
    cfg = _cfg_for(load_holder.cfg, spec)
    features = _features_for(cloud, voxels, spec, parent)
    classified = classify_voxels(voxels, cfg, spec.feature_set, features=features)
    voxels["features"] = original
    vox_pred = np.asarray(voxels["pred"]).copy()
    changed = 0
    if spec.smooth:
        vox_pred, changed = smooth_labels(vox_pred, voxels["centroid"], float(voxels["delta"]))
        point_pred = vox_pred[voxels["inverse"]]
        logging.info("Smoothing reassigned %d voxels", changed)
    else:
        point_pred = classified["point_pred"]
    return point_pred, vox_pred, changed


class load_holder:
    cfg: dict = {}


def _parent_grid(cloud: dict, cfg: dict) -> dict:
    coarse_cfg = with_overrides(cfg, neighbourhood__height_radius_m=20.0, voxel__structure="grid")
    coarse = ensure_voxels(cloud, coarse_cfg, 2.0, structure="grid")
    kept = {
        "centroid": np.asarray(coarse["centroid"]),
        "valid": np.asarray(coarse["valid"]),
        "features": {name: np.asarray(coarse["features"][name]) for name in EIGEN_FEATURES},
    }
    del coarse
    gc.collect()
    return kept


def _choose(rows: list[dict]) -> dict:
    """Keep a more complex variant only when it gains at least 0.02 over the current choice."""
    eligible = [row for row in rows if row["eligible"]]
    min_cost = min(int(row["complexity"]) for row in eligible)
    chosen = max(
        (row for row in eligible if int(row["complexity"]) == min_cost),
        key=lambda row: (float(row["tune_balanced"]), row["run_id"] == "baseline"),
    )
    for candidate in sorted(eligible, key=lambda row: (int(row["complexity"]), -float(row["tune_balanced"]))):
        if int(candidate["complexity"]) == int(chosen["complexity"]):
            if float(candidate["tune_balanced"]) > float(chosen["tune_balanced"]) + 1e-12:
                chosen = candidate
            elif (
                abs(float(candidate["tune_balanced"]) - float(chosen["tune_balanced"])) <= 1e-12
                and candidate["run_id"] == "baseline"
            ):
                chosen = candidate
        elif float(candidate["tune_balanced"]) >= float(chosen["tune_balanced"]) + GAIN - 1e-12:
            chosen = candidate
    best = max(eligible, key=lambda row: float(row["tune_balanced"]))
    logging.info(
        "Best tuning balanced macro-F1 %.3f (%s). Chose %s (complexity %d, %.3f).",
        best["tune_balanced"],
        best["label"],
        chosen["label"],
        chosen["complexity"],
        chosen["tune_balanced"],
    )
    chosen["best_label"] = best["label"]
    chosen["best_tune_balanced"] = float(best["tune_balanced"])
    return chosen


def _markdown(rows: list[dict], chosen: dict, notes: dict) -> str:
    lines = [
        "## Final round: tuning set and held-out test",
        "",
        "The 60 objects in `results/eval_objects.csv` are the test set and were not used to choose the configuration in this round. "
        "A tuning set of 20 buildings, 20 trees and 20 terrain rectangles was drawn with seed 7, the same size, purity and density rules, and farthest-point sampling. "
        "Any candidate whose footprint came within 30 m of a test object was dropped. The list is `results/tuning_objects.csv`. "
        f"Selection notes: buildings {notes['building']}; trees {notes['tree']}; terrain {notes['terrain']}.",
        "",
        "The final configuration is the eligible variant with the highest object-balanced macro-F1 on the tuning set. "
        "A more complex variant replaces a simpler one only when the gain is at least 0.02. Set c stays out of the choice because it uses the reference height and ExG. "
        "Voxel size, k, the height radius and the earlier feature variants had already been chosen on the objects that are now the test set, so those published scores are somewhat optimistic. "
        "The numbers below were not used to pick those earlier settings. The test column is filled only for the published baseline and for the configuration this round keeps.",
        "",
        "`return_number` and `number_of_returns` both take values 1 through 6 (about 3.65 million points have more than one return, and about 1.99 million are not the last return). "
        "Set b+echo adds `multi_return_frac` and `nonlast_frac` to the geometric features. Naming is unchanged and still ignores the reference. "
        "Smoothing is one pass over the 26 occupied neighbours: a voxel changes class only when at least 14 of those neighbours agree on a different class. "
        "Multiscale adds the eight eigen features of the 2 m voxel that contains each 1 m voxel.",
        "",
        "The macro-F1 values in this table give every object the same weight (392 points were drawn from each test object; the tuning draw uses the same rule and seed 42).",
        "",
        "| variant | tuning macro-F1 | test macro-F1 |",
        "| --- | ---: | ---: |",
    ]
    show_test = {chosen["run_id"], "baseline", "E5_1.0_h20"}
    for row in rows:
        test = f"{row['test_balanced']:.3f}" if row["run_id"] in show_test and row.get("test_balanced") is not None else "—"
        lines.append(f"| {row['label']} | {row['tune_balanced']:.3f} | {test} |")
    lines.extend(
        [
            "",
            chosen["decision"],
            "",
            f"Point-based macro-F1, which weights objects by how many points they contain: "
            f"baseline tuning { _fmt(rows, 'baseline', 'tune_point') }, baseline test {PUBLISHED_TEST_POINT:.3f}; "
            f"chosen tuning {chosen['tune_point']:.3f}, chosen test {chosen['test_point']:.3f}.",
            "",
            "Figure `figures/13_before_after.png` shows the published baseline on the left and the kept configuration on the right. "
            "Figures 01–12 and `results/classified.las` are still that published baseline.",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(rows: list[dict], run_id: str, key: str) -> str:
    for row in rows:
        if row["run_id"] == run_id:
            return f"{row[key]:.3f}"
    return "n/a"


def _append_summary(section: str) -> None:
    path = resolve("results/results_summary.md")
    text = path.read_text(encoding="utf-8")
    marker = "## Final round: tuning set and held-out test"
    if marker in text:
        text = text[: text.index(marker)].rstrip() + "\n"
    path.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _smooth_self_check()
    cfg = load_config(resolve("configs/default.yml"))
    load_holder.cfg = cfg
    cloud = prepare_cloud(cfg)
    _load_echo(cloud)
    results = resolve(cfg["output"]["results_dir"])
    test_objects = pd.read_csv(results / "eval_objects.csv")
    tuning, notes = select_objects(cloud, cfg, seed=7, exclude=test_objects, exclude_radius_m=30.0)
    counts = tuning["kind"].value_counts().to_dict()
    if counts.get("building") != 20 or counts.get("tree") != 20 or counts.get("terrain") != 20:
        raise RuntimeError(f"Tuning set is not 20 of each class: {counts}")
    buildings = tuning[tuning["kind"] == "building"]["area_m2"]
    trees = tuning[tuning["kind"] == "tree"]["area_m2"]
    if float(buildings.min()) < 50 or float(buildings.max()) > 5000:
        raise RuntimeError(f"Tuning buildings left the 50–5000 m² band: {buildings.min()}–{buildings.max()}")
    if float(trees.min()) < 5 or float(trees.max()) > 200:
        raise RuntimeError(f"Tuning trees left the 5–200 m² band: {trees.min()}–{trees.max()}")
    tuning.to_csv(results / "tuning_objects.csv", index=False)
    (results / "tuning_selection.json").write_text(
        json.dumps({"seed": 7, "exclude_radius_m": 30, "notes": notes, "counts": counts}, indent=2),
        encoding="utf-8",
    )
    logging.info("Tuning objects written (%s)", counts)

    labels = cloud["labels"]
    tune_mask = object_mask(cloud, tuning, cfg)
    tune_balanced, tune_per = balanced_sample(cloud, tuning, cfg)
    logging.info("Tuning balanced sample uses %d points per object", tune_per)
    test_mask = object_mask(cloud, test_objects, cfg)
    test_balanced, test_per = balanced_sample(cloud, test_objects, cfg)

    with np.load(results / "cache" / "main_pred.npz") as data:
        baseline_points = np.array(data["pred"])
    check = score_predictions(labels[test_mask], baseline_points[test_mask])
    check_bal = score_predictions(labels[test_balanced], baseline_points[test_balanced])
    logging.info(
        "Saved baseline on the test set: point macro-F1 %.3f (published %.3f), balanced %.3f (published %.3f)",
        check["macro_f1"],
        PUBLISHED_TEST_POINT,
        check_bal["macro_f1"],
        PUBLISHED_TEST_BALANCED,
    )
    if abs(check["macro_f1"] - PUBLISHED_TEST_POINT) > 1e-3:
        raise RuntimeError("Saved main_pred.npz does not match the published baseline.")

    specs = _specs()
    scored: dict[tuple, dict] = {}
    maps: dict[str, dict] = {}
    rows = []
    parent = None
    grouped: dict[tuple, list[Spec]] = {}
    for spec in specs:
        grouped.setdefault((spec.structure, spec.delta, spec.radius), []).append(spec)

    for key, group in grouped.items():
        structure, delta, radius = key
        logging.info("Voxel grid %s %.2f m, height radius %.0f m", structure, delta, radius)
        grid_cfg = with_overrides(
            cfg,
            voxel__size=delta,
            voxel__structure=structure,
            neighbourhood__height_radius_m=radius,
        )
        voxels = ensure_voxels(cloud, grid_cfg, delta, structure=structure)
        if any(spec.feature_set == "b+ms" for spec in group):
            parent = _parent_grid(cloud, cfg)
        for spec in group:
            signature = (spec.delta, spec.radius, spec.k, spec.feature_set, spec.structure, spec.neighbour, spec.smooth)
            if spec.reuse_baseline and spec.feature_set == "b" and not spec.neighbour:
                vox_pred = _voxel_pred_from_points(baseline_points, voxels["inverse"], int(voxels["count"].size))
                changed = 0
                if spec.smooth:
                    vox_pred, changed = smooth_labels(vox_pred, voxels["centroid"], float(voxels["delta"]))
                    point_pred = vox_pred[voxels["inverse"]]
                    logging.info("Smoothing reassigned %d voxels", changed)
                else:
                    point_pred = baseline_points
                fresh = _score(labels, point_pred, tune_mask, tune_balanced)
            elif signature in scored:
                fresh = dict(scored[signature])
                vox_pred = None
                changed = fresh.get("n_smoothed", 0)
                point_pred = None
            else:
                point_pred, vox_pred, changed = _predict(cloud, voxels, spec, parent)
                fresh = _score(labels, point_pred, tune_mask, tune_balanced)
                fresh["n_smoothed"] = changed
                scored[signature] = fresh
                del point_pred
            row = {
                "run_id": spec.run_id,
                "label": spec.label,
                "tune_point": fresh["tune_point"],
                "tune_balanced": fresh["tune_balanced"],
                "tune_point_oa": fresh["tune_point_oa"],
                "tune_balanced_oa": fresh["tune_balanced_oa"],
                "eligible": spec.eligible,
                "complexity": spec.complexity(),
                "n_smoothed": int(changed if spec.smooth else fresh.get("n_smoothed", 0)),
                "test_balanced": PUBLISHED_TEST_BALANCED if spec.run_id in {"baseline", "E5_1.0_h20"} else None,
                "test_point": PUBLISHED_TEST_POINT if spec.run_id in {"baseline", "E5_1.0_h20"} else None,
                "spec": spec,
            }
            rows.append(row)
            if vox_pred is not None and spec.run_id in {"baseline", "echo", "smooth", "echo_smooth", "multiscale"}:
                maps[spec.run_id] = {
                    "centroid": np.asarray(voxels["centroid"], dtype=np.float32),
                    "origin": np.asarray(voxels["origin"]),
                    "pred": np.asarray(vox_pred, dtype=np.int16),
                }
            logging.info("%s tuning balanced %.3f point %.3f", spec.label, row["tune_balanced"], row["tune_point"])
        parent = None
        del voxels
        gc.collect()

    chosen_row = _choose(rows)
    chosen_spec: Spec = chosen_row["spec"]
    if chosen_spec.run_id in {"baseline", "E5_1.0_h20"}:
        chosen_row["test_balanced"] = PUBLISHED_TEST_BALANCED
        chosen_row["test_point"] = PUBLISHED_TEST_POINT
        chosen_row["decision"] = (
            f"The highest tuning score is {chosen_row['best_label']} at {chosen_row['best_tune_balanced']:.3f}. "
            f"No eligible variant gained {GAIN:.2f} in object-balanced macro-F1 over a simpler method, "
            f"so the published baseline stays the reported map: 1.0 m voxels, k = 8, relative-height radius 20 m, feature set b, "
            f"no echo features and no smoothing. Tuning object-balanced macro-F1 is {chosen_row['tune_balanced']:.3f}. "
            f"The test object-balanced macro-F1 is the published {PUBLISHED_TEST_BALANCED:.3f}."
        )
        after_id = "baseline"
    else:
        # One test evaluation of the chosen configuration. The baseline test numbers stay the published ones.
        grid_cfg = with_overrides(
            cfg,
            voxel__size=chosen_spec.delta,
            voxel__structure=chosen_spec.structure,
            neighbourhood__height_radius_m=chosen_spec.radius,
        )
        voxels = ensure_voxels(cloud, grid_cfg, chosen_spec.delta, structure=chosen_spec.structure)
        parent = _parent_grid(cloud, cfg) if chosen_spec.feature_set == "b+ms" else None
        if chosen_spec.reuse_baseline and chosen_spec.smooth and chosen_spec.feature_set == "b":
            vox_pred = _voxel_pred_from_points(baseline_points, voxels["inverse"], int(voxels["count"].size))
            vox_pred, _changed = smooth_labels(vox_pred, voxels["centroid"], float(voxels["delta"]))
            point_pred = vox_pred[voxels["inverse"]]
        else:
            point_pred, vox_pred, _changed = _predict(cloud, voxels, chosen_spec, parent)
        test_point = score_predictions(labels[test_mask], point_pred[test_mask])
        test_bal = score_predictions(labels[test_balanced], point_pred[test_balanced])
        chosen_row["test_point"] = float(test_point["macro_f1"])
        chosen_row["test_balanced"] = float(test_bal["macro_f1"])
        for row in rows:
            if row["run_id"] == chosen_spec.run_id:
                row["test_point"] = chosen_row["test_point"]
                row["test_balanced"] = chosen_row["test_balanced"]
        maps[chosen_spec.run_id] = {
            "centroid": np.asarray(voxels["centroid"], dtype=np.float32),
            "origin": np.asarray(voxels["origin"]),
            "pred": np.asarray(vox_pred, dtype=np.int16),
        }
        chosen_row["decision"] = (
            f"The highest tuning score is {chosen_row['best_label']} at {chosen_row['best_tune_balanced']:.3f}. "
            f"The kept method is {chosen_spec.label} because its tuning object-balanced macro-F1 "
            f"({chosen_row['tune_balanced']:.3f}) beats every simpler eligible variant by at least {GAIN:.2f}. "
            f"On the test set, object-balanced macro-F1 is {chosen_row['test_balanced']:.3f} "
            f"and point-based macro-F1 is {chosen_row['test_point']:.3f}. "
            f"The published baseline remains 1.0 m, k = 8, radius 20 m and set b, with test object-balanced macro-F1 {PUBLISHED_TEST_BALANCED:.3f}."
        )
        after_id = chosen_spec.run_id
        del voxels, point_pred
        gc.collect()

    frame = pd.DataFrame([{key: value for key, value in row.items() if key != "spec"} for row in rows])
    frame.to_csv(results / "tuning_scores.csv", index=False)
    plot_before_after(
        maps["baseline"],
        maps[after_id],
        resolve("figures/13_before_after.png"),
        "Before: baseline (1.0 m, k=8, radius 20 m)",
        f"After: {chosen_row['label']}",
    )
    section = _markdown(rows, chosen_row, notes)
    _append_summary(section)
    (results / "final_choice.json").write_text(
        json.dumps(
            {
                "chosen": chosen_row["label"],
                "tune_balanced": chosen_row["tune_balanced"],
                "test_balanced": chosen_row["test_balanced"],
                "tune_point": chosen_row["tune_point"],
                "test_point": chosen_row["test_point"],
                "decision": chosen_row["decision"],
                "tuning_per_object": int(tune_per),
                "test_per_object": int(test_per),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logging.info("%s", chosen_row["decision"])
    print(frame[["label", "tune_balanced", "tune_point", "test_balanced", "complexity", "eligible"]].to_string(index=False))


if __name__ == "__main__":
    main()
