"""Load the tile, voxelise it, classify it, and write the report outputs."""

from __future__ import annotations

import gc
import json
import logging
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .classify import (
    apply_names,
    fill_sparse,
    fit_predict,
    majority_reference,
    name_clusters,
    reference_diagnostic,
    smooth_labels,
    terrain_height_means,
    write_mapping,
)
from .config import bbox_from_cfg, feature_set_name, with_overrides
from .evaluate import balanced_sample, metrics_frame, object_mask, score_predictions, select_objects
from .features import SAVED_FEATURES, add_echo_features, add_parent_eigen, self_check, with_neighbour_eigen
from .figures import write_all_figures
from .io import attach_echo, crop_points, load_points, write_classified_las
from .paths import resolve
from .reporting import write_summary
from .voxelize import octree_voxelize, voxelize

log = logging.getLogger(__name__)

VOXEL_CACHE_VERSION = 2
REPO_URL = "https://github.com/vetlefrigstad/3d-digital-modeling-final"
CLASS_NAMES = ("terrain", "building", "tree")


def prepare_cloud(cfg: dict) -> dict:
    self_check()
    cloud = load_points(cfg)
    return crop_points(cloud, bbox_from_cfg(cfg))


def _cache_file(cfg: dict, delta: float, structure: str = "grid") -> Path:
    directory = resolve(cfg["output"]["results_dir"]) / "cache"
    directory.mkdir(parents=True, exist_ok=True)
    radius = float(cfg["neighbourhood"]["height_radius_m"])
    stem = "octree" if structure == "octree" else "voxels"
    return directory / f"{stem}_{float(delta):.2f}_h{radius:.0f}.npz"


def _cache_ok(path: Path, cloud: dict, cfg: dict, delta: float, structure: str) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            version = int(np.asarray(data["version"]).reshape(-1)[0])
            stored_delta = float(np.asarray(data["delta"]).reshape(-1)[0])
            stored_n = int(np.asarray(data["n_points"]).reshape(-1)[0])
            origin_ok = np.allclose(np.asarray(data["origin"]), cloud["origin"])
            height_ok = abs(float(np.asarray(data["height_radius"]).reshape(-1)[0]) - float(cfg["neighbourhood"]["height_radius_m"])) < 1e-9
            cyl_ok = abs(float(np.asarray(data["cylinder_radius"]).reshape(-1)[0]) - float(cfg["neighbourhood"]["cylinder_radius_m"])) < 1e-9
            min_ok = int(np.asarray(data["min_points"]).reshape(-1)[0]) == int(cfg["voxel"]["min_points"])
            gap_ok = abs(float(np.asarray(data["outlier_gap"]).reshape(-1)[0]) - float(cfg["neighbourhood"].get("outlier_gap_m", 1.5))) < 1e-9
            structure_ok = str(np.asarray(data["structure"]).reshape(-1)[0]) == structure
            if structure == "octree":
                max_ok = int(np.asarray(data["max_points"]).reshape(-1)[0]) == int(cfg["voxel"].get("max_points", 40))
                size_ok = abs(float(np.asarray(data["min_size"]).reshape(-1)[0]) - float(cfg["voxel"].get("min_size", 0.25))) < 1e-9
            else:
                max_ok = True
                size_ok = True
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return False
    return (
        version == VOXEL_CACHE_VERSION
        and abs(stored_delta - float(delta)) < 1e-9
        and stored_n == int(cloud["x"].size)
        and origin_ok
        and height_ok
        and cyl_ok
        and min_ok
        and gap_ok
        and structure_ok
        and max_ok
        and size_ok
    )


def _unpack(data) -> dict:
    names = [str(item) for item in np.asarray(data["feature_names"])]
    matrix = np.asarray(data["feature_matrix"], dtype=np.float64)
    features = {name: matrix[:, index] for index, name in enumerate(names)}
    return {
        "delta": float(np.asarray(data["delta"]).reshape(-1)[0]),
        "inverse": np.asarray(data["inverse"]),
        "count": np.asarray(data["count"]),
        "centroid": np.asarray(data["centroid"], dtype=np.float64),
        "valid": np.asarray(data["valid"]).astype(bool),
        "majority": np.asarray(data["majority"]),
        "features": features,
        "origin": np.asarray(data["origin"], dtype=np.float64),
        "seconds": float(np.asarray(data["seconds"]).reshape(-1)[0]),
        "n_low_outliers": int(np.asarray(data["n_low_outliers"]).reshape(-1)[0]) if "n_low_outliers" in data.files else 0,
    }


def ensure_voxels(cloud: dict, cfg: dict, delta: float, structure: str = "grid") -> dict:
    path = _cache_file(cfg, delta, structure)
    if _cache_ok(path, cloud, cfg, delta, structure):
        log.info("Loading voxel cache %s", path)
        with np.load(path, allow_pickle=False) as data:
            return _unpack(data)
    started = time.perf_counter()
    if structure == "octree":
        voxels = octree_voxelize(
            cloud["x"],
            cloud["y"],
            cloud["z"],
            float(delta),
            int(cfg["voxel"]["min_points"]),
            int(cfg["voxel"].get("max_points", 40)),
            float(cfg["voxel"].get("min_size", 0.25)),
        )
    else:
        voxels = voxelize(
            cloud["x"],
            cloud["y"],
            cloud["z"],
            float(delta),
            int(cfg["voxel"]["min_points"]),
        )
    from .features import compute_features

    voxels["features"] = compute_features(cloud, voxels, cfg)
    voxels.pop("cov", None)
    voxels["majority"] = majority_reference(cloud["labels"], voxels["inverse"], int(voxels["count"].size))
    voxels["origin"] = np.asarray(cloud["origin"], dtype=np.float64)
    voxels["seconds"] = time.perf_counter() - started
    names = list(SAVED_FEATURES)
    matrix = np.column_stack([voxels["features"][name] for name in names]).astype(np.float32)
    temporary = path.with_name(path.name + ".partial.npz")
    np.savez(
        temporary,
        inverse=voxels["inverse"].astype(np.int32),
        count=voxels["count"].astype(np.int32),
        centroid=voxels["centroid"].astype(np.float32),
        valid=voxels["valid"].astype(bool),
        majority=voxels["majority"].astype(np.int16),
        feature_names=np.array(names),
        feature_matrix=matrix,
        origin=voxels["origin"],
        delta=np.array([voxels["delta"]], dtype=np.float64),
        height_radius=np.array([float(cfg["neighbourhood"]["height_radius_m"])], dtype=np.float64),
        cylinder_radius=np.array([float(cfg["neighbourhood"]["cylinder_radius_m"])], dtype=np.float64),
        min_points=np.array([int(cfg["voxel"]["min_points"])], dtype=np.int32),
        n_points=np.array([cloud["x"].size], dtype=np.int64),
        seconds=np.array([voxels["seconds"]], dtype=np.float64),
        version=np.array([VOXEL_CACHE_VERSION], dtype=np.int16),
        outlier_gap=np.array([float(cfg["neighbourhood"].get("outlier_gap_m", 1.5))], dtype=np.float64),
        n_low_outliers=np.array([int(voxels.get("n_low_outliers", 0))], dtype=np.int32),
        structure=np.array([structure]),
        max_points=np.array([int(cfg["voxel"].get("max_points", 40))], dtype=np.int32),
        min_size=np.array([float(cfg["voxel"].get("min_size", 0.25))], dtype=np.float64),
    )
    temporary.replace(path)
    log.info("Voxel features at %.2f m took %.1f s", delta, voxels["seconds"])
    return voxels


def classify_voxels(voxels: dict, cfg: dict, feature_set: str, features: dict | None = None) -> dict:
    started = time.perf_counter()
    used = voxels["features"] if features is None else features
    cluster, names, sample_size = fit_predict(
        used,
        voxels["valid"],
        feature_set,
        int(cfg["classify"]["k"]),
        int(cfg["classify"]["sample_size"]),
        int(cfg["classify"]["seed"]),
    )
    mapping = name_clusters(used, cluster, echo_naming=bool(cfg.get("features", {}).get("echo_naming", False)))
    diagnostic = reference_diagnostic(cluster, voxels["majority"], mapping)
    pred = apply_names(cluster, mapping)
    fill_sparse(cluster, pred, voxels["centroid"], voxels["valid"])
    height = terrain_height_means(used, cluster, mapping, voxels["valid"])
    if height["h_rel_before"] is not None:
        log.info(
            "Terrain mean h_rel before despike %.2f m, after %.2f m (%d voxels)",
            height["h_rel_before"],
            height["h_rel_after"],
            height["n_voxels"],
        )
    voxels["cluster"] = cluster
    voxels["pred"] = pred
    voxels["features"] = used
    return {
        "mapping": mapping,
        "diagnostic": diagnostic,
        "clustering_features": names,
        "sample_size": sample_size,
        "classify_seconds": time.perf_counter() - started,
        "point_pred": pred[voxels["inverse"]],
        "point_cluster": cluster[voxels["inverse"]],
        "height": height,
    }


def ensure_objects(cloud: dict, cfg: dict) -> tuple[pd.DataFrame, dict]:
    results = resolve(cfg["output"]["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    path = results / "eval_objects.csv"
    meta_path = results / "eval_selection.json"
    if path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") == 1 and int(meta.get("n_points", -1)) == int(cloud["x"].size):
            log.info("Reusing %s", path)
            return pd.read_csv(path), meta.get("notes", {})
    objects, notes = select_objects(cloud, cfg)
    objects.to_csv(path, index=False)
    meta_path.write_text(
        json.dumps({"version": 1, "n_points": int(cloud["x"].size), "notes": notes}, indent=2),
        encoding="utf-8",
    )
    return objects, notes


def _score_row(run_id, experiment, delta, feature_set, cfg, cloud, voxels, classified, objects, objects_score, tile_score) -> dict:
    per = objects_score["per_class"]
    row = {
        "run_id": run_id,
        "experiment": experiment,
        "voxel_size": float(delta),
        "feature_set": feature_set,
        "k": int(cfg["classify"]["k"]),
        "n_voxels": int(voxels["count"].size),
        "n_valid": int(np.sum(voxels["valid"])),
        "n_points": int(cloud["x"].size),
        "voxel_seconds": float(voxels["seconds"]),
        "classify_seconds": float(classified["classify_seconds"]),
        "runtime_s": float(voxels["seconds"] + classified["classify_seconds"]),
        "oa_objects": float(objects_score["overall_accuracy"]),
        "macro_f1": float(objects_score["macro_f1"]),
        "oa_tile": float(tile_score["overall_accuracy"]),
        "macro_f1_tile": float(tile_score["macro_f1"]),
        "kmeans_sample_size": int(classified["sample_size"]),
        "n_objects": int(len(objects)),
        "height_radius_m": float(cfg["neighbourhood"]["height_radius_m"]),
        "structure": str(cfg.get("voxel", {}).get("structure", "grid")),
        "neighbour_eigen": int(bool(cfg.get("features", {}).get("neighbour_eigen", False))),
        "h_rel_before": classified.get("height", {}).get("h_rel_before"),
        "h_rel_after": classified.get("height", {}).get("h_rel_after"),
    }
    for name in CLASS_NAMES:
        row[f"precision_{name}"] = float(per[name]["precision"])
        row[f"recall_{name}"] = float(per[name]["recall"])
        row[f"f1_{name}"] = float(per[name]["f1"])
        row[f"support_{name}"] = int(per[name]["support"])
    return row


def run_case(
    cloud,
    objects,
    cfg,
    delta: float,
    feature_set: str,
    experiment: str,
    balanced_idx: np.ndarray | None = None,
    run_id: str | None = None,
    feature_label: str | None = None,
    structure: str | None = None,
) -> tuple[dict, dict]:
    structure = structure or str(cfg.get("voxel", {}).get("structure", "grid"))
    cfg = with_overrides(cfg, voxel__structure=structure)
    voxels = ensure_voxels(cloud, cfg, delta, structure=structure)
    features = with_neighbour_eigen(cloud, voxels) if cfg.get("features", {}).get("neighbour_eigen") else None
    if features is not None:
        cfg = with_overrides(cfg, features__neighbour_eigen=True)
    if feature_set == "b+echo":
        attach_echo(cloud, cfg)
        features = add_echo_features(
            voxels["features"] if features is None else features,
            cloud["return_number"],
            cloud["number_of_returns"],
            voxels["inverse"],
            voxels["count"],
            voxels["valid"],
        )
    elif feature_set == "b+ms":
        coarse = ensure_voxels(cloud, with_overrides(cfg, voxel__structure="grid"), 2.0, structure="grid")
        features = add_parent_eigen(voxels["features"] if features is None else features, voxels, coarse, 2.0)
        del coarse
    classified = classify_voxels(voxels, cfg, feature_set, features=features)
    if bool(cfg.get("classify", {}).get("smooth", False)) and structure == "grid":
        smoothed, n_changed = smooth_labels(voxels["pred"], voxels["centroid"], float(voxels["delta"]))
        voxels["pred"] = smoothed
        classified["point_pred"] = smoothed[voxels["inverse"]]
        log.info("Smoothing reassigned %d voxels", n_changed)
    mask = object_mask(cloud, objects, cfg)
    if int(mask.sum()) == 0:
        raise RuntimeError("The evaluation objects contain no points.")
    objects_score = score_predictions(cloud["labels"][mask], classified["point_pred"][mask])
    tile_score = score_predictions(cloud["labels"], classified["point_pred"])
    balanced_score = None
    if balanced_idx is not None:
        balanced_score = score_predictions(cloud["labels"][balanced_idx], classified["point_pred"][balanced_idx])
    run_id = run_id or f"{experiment}_{float(delta):.1f}_{feature_set}"
    results = resolve(cfg["output"]["results_dir"])
    write_mapping(
        results / "mappings" / f"{run_id}.yml",
        feature_label or feature_set,
        classified["clustering_features"],
        classified["mapping"],
        classified["diagnostic"],
        classified["sample_size"],
        int(cfg["classify"]["k"]),
    )
    row = _score_row(run_id, experiment, delta, feature_label or feature_set, cfg, cloud, voxels, classified, objects, objects_score, tile_score)
    row["structure"] = structure
    if balanced_score is not None:
        row["macro_f1_balanced"] = float(balanced_score["macro_f1"])
        row["oa_balanced"] = float(balanced_score["overall_accuracy"])
        for name in CLASS_NAMES:
            stats = balanced_score["per_class"][name]
            row[f"precision_balanced_{name}"] = float(stats["precision"])
            row[f"recall_balanced_{name}"] = float(stats["recall"])
            row[f"f1_balanced_{name}"] = float(stats["f1"])
    log.info(
        "%s  macro-F1 %.3f  accuracy %.3f  (objects)  tile accuracy %.3f",
        run_id,
        row["macro_f1"],
        row["oa_objects"],
        row["oa_tile"],
    )
    payload = {
        "voxels": voxels,
        "objects": objects,
        "objects_score": objects_score,
        "tile_score": tile_score,
        "balanced_score": balanced_score,
        **classified,
    }
    return row, payload


def _verify_las(path: Path, n_expected: int) -> None:
    import laspy

    with laspy.open(str(path)) as reader:
        names = list(reader.header.point_format.dimension_names)
        missing = [name for name in ("pred", "class", "cluster", "correct") if name not in names]
        if missing:
            raise RuntimeError(f"{path} is missing {missing}")
        if int(reader.header.point_count) != int(n_expected):
            raise RuntimeError(f"{path} has {reader.header.point_count} points, expected {n_expected}")
    log.info("Verified %s", path)


def _write_tables(results: Path, payload: dict, experiments: pd.DataFrame | None) -> None:
    metrics_frame(payload["objects_score"]).to_csv(results / "confusion_objects.csv")
    metrics_frame(payload["tile_score"]).to_csv(results / "confusion_tile.csv")
    means = []
    for row in payload["mapping"]:
        flat = {"cluster": row["cluster"], "class_name": row["class_name"], "n_voxels": row["n_voxels"], "reason": row["reason"]}
        flat.update(row["means"])
        means.append(flat)
    pd.DataFrame(means).to_csv(results / "cluster_means.csv", index=False)
    if payload.get("balanced_score") is not None:
        metrics_frame(payload["balanced_score"]).to_csv(results / "confusion_objects_balanced.csv")
    if experiments is not None:
        experiments.to_csv(results / "experiments_summary.csv", index=False)


def _load_experiments(results: Path) -> pd.DataFrame | None:
    path = results / "experiments_summary.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path)


def voxel_sets_for_figures(cloud, cfg, main_delta: float, main_voxels: dict) -> list[tuple[float, dict]]:
    sets = []
    for size in cfg["voxel"]["sizes_m"]:
        size = float(size)
        if abs(size - float(main_delta)) < 1e-9:
            sets.append((size, main_voxels))
            continue
        loaded = ensure_voxels(cloud, cfg, size)
        sets.append(
            (
                size,
                {
                    "centroid": loaded["centroid"],
                    "count": loaded["count"],
                    "origin": loaded["origin"],
                },
            )
        )
        del loaded
        gc.collect()
    return sets


def finalize(cloud, cfg, payload, experiments, selection_notes, config_path: str | None = None) -> dict:
    results = resolve(cfg["output"]["results_dir"])
    figures = resolve(cfg["output"]["figures_dir"])
    results.mkdir(parents=True, exist_ok=True)
    if experiments is None:
        experiments = _load_experiments(results)
    _write_tables(results, payload, experiments)
    sets = voxel_sets_for_figures(cloud, cfg, payload["voxels"]["delta"], payload["voxels"])
    error_notes = write_all_figures(cloud, payload, sets, experiments, figures, cfg)
    pd.DataFrame(error_notes).to_csv(results / "error_windows.csv", index=False)
    # Figures no longer need the feature matrix or the inverse index.
    payload["voxels"].pop("features", None)
    payload["voxels"].pop("inverse", None)
    gc.collect()
    las_path = resolve(cfg["output"]["classified_las"])
    write_classified_las(las_path, cloud, payload["point_pred"], payload["point_cluster"])
    _verify_las(las_path, cloud["x"].size)
    pred_cache = results / "cache" / "main_pred.npz"
    np.savez_compressed(pred_cache, pred=payload["point_pred"].astype(np.int16), cluster=payload["point_cluster"].astype(np.int16))
    main_row = {
        "feature_set": feature_set_name(cfg),
        "voxel_seconds": float(payload["voxels"]["seconds"]),
        "classify_seconds": float(payload["classify_seconds"]),
        "kmeans_sample_size": int(payload["sample_size"]),
    }
    write_summary(
        results / "results_summary.md",
        {
            "cfg": cfg,
            "info": cloud["info"],
            "main_row": main_row,
            "objects_score": payload["objects_score"],
            "tile_score": payload["tile_score"],
            "mapping": payload["mapping"],
            "diagnostic": payload["diagnostic"],
            "clustering_features": payload["clustering_features"],
            "selection_notes": selection_notes,
            "error_notes": error_notes,
            "experiments": experiments,
            "repo_url": REPO_URL,
            "balanced_score": payload.get("balanced_score"),
            "height": payload.get("height"),
            "n_low_outliers": int(payload["voxels"].get("n_low_outliers", 0)),
            "balanced_per_object": (selection_notes or {}).get("balanced_per_object"),
        },
    )
    meta = {
        "voxel_size": float(cfg["voxel"]["size"]),
        "feature_set": feature_set_name(cfg),
        "macro_f1_objects": payload["objects_score"]["macro_f1"],
        "overall_accuracy_objects": payload["objects_score"]["overall_accuracy"],
        "macro_f1_tile": payload["tile_score"]["macro_f1"],
        "overall_accuracy_tile": payload["tile_score"]["overall_accuracy"],
        "n_points": int(cloud["x"].size),
        "classify_seconds": payload["classify_seconds"],
        "voxel_seconds": payload["voxels"]["seconds"],
        "config": config_path,
    }
    (results / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info(
        "Main result macro-F1 %.3f, object accuracy %.3f",
        meta["macro_f1_objects"],
        meta["overall_accuracy_objects"],
    )
    return meta


def run_once(cfg: dict, config_path: str | None = None) -> dict:
    cloud = prepare_cloud(cfg)
    objects, notes = ensure_objects(cloud, cfg)
    balanced_idx, per_object = balanced_sample(cloud, objects, cfg)
    notes = dict(notes)
    notes["balanced_per_object"] = int(per_object)
    _row, payload = run_case(
        cloud,
        objects,
        cfg,
        float(cfg["voxel"]["size"]),
        feature_set_name(cfg),
        "main",
        balanced_idx=balanced_idx,
    )
    return finalize(cloud, cfg, payload, None, notes, config_path)


def choose_voxel_size(frame: pd.DataFrame) -> float:
    e1 = frame[frame["experiment"] == "E1"]
    if e1.empty:
        raise RuntimeError("E1 produced no rows.")
    best = float(e1["macro_f1"].max())
    tied = e1[np.abs(e1["macro_f1"] - best) <= 1e-6]
    if np.any(np.abs(tied["voxel_size"] - 1.0) < 1e-9):
        return 1.0
    return float(tied.sort_values("macro_f1").iloc[-1]["voxel_size"])


def _copy_row(row: dict, experiment: str, run_id: str) -> dict:
    copied = dict(row)
    copied["experiment"] = experiment
    copied["run_id"] = run_id
    return copied


def _release(payload: dict) -> None:
    voxels = payload.get("voxels") or {}
    voxels.pop("features", None)
    voxels.pop("inverse", None)
    voxels.pop("cov", None)
    payload.pop("point_pred", None)
    payload.pop("point_cluster", None)
    gc.collect()


def _write_case_mapping(cfg, run_id: str, feature_set: str, classified: dict) -> None:
    write_mapping(
        resolve(cfg["output"]["results_dir"]) / "mappings" / f"{run_id}.yml",
        feature_set,
        classified["clustering_features"],
        classified["mapping"],
        classified["diagnostic"],
        classified["sample_size"],
        int(cfg["classify"]["k"]),
    )


def update_default_choices(config_path: str, cfg: dict) -> None:
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    swaps = (
        (r"(voxel:\n  size: )[0-9.]+", rf"\g<1>{float(cfg['voxel']['size']):.1f}"),
        (r"(?m)^(  k: )\d+", rf"\g<1>{int(cfg['classify']['k'])}"),
        (r"(height_radius_m: )[0-9.]+", rf"\g<1>{float(cfg['neighbourhood']['height_radius_m']):.1f}"),
        (r"(neighbour_eigen: )\w+", rf"\g<1>{str(bool(cfg.get('features', {}).get('neighbour_eigen', False))).lower()}"),
        (r"(structure: )\w+", rf"\g<1>{cfg.get('voxel', {}).get('structure', 'grid')}"),
    )
    for pattern, repl in swaps:
        text, count = re.subn(pattern, repl, text, count=1)
        if count != 1:
            raise RuntimeError(f"Could not update {pattern} in {path}")
    path.write_text(text, encoding="utf-8")
    log.info(
        "Main choices written to %s: %.1f m, k=%d, height radius %.0f m, neighbour_eigen=%s, structure=%s",
        path,
        float(cfg["voxel"]["size"]),
        int(cfg["classify"]["k"]),
        float(cfg["neighbourhood"]["height_radius_m"]),
        bool(cfg.get("features", {}).get("neighbour_eigen", False)),
        cfg.get("voxel", {}).get("structure", "grid"),
    )


def run_experiments(cfg: dict, config_path: str | None = None) -> pd.DataFrame:
    """E1 voxel size, E2 feature set, then E3 k, E4a 26-neighbours, E5 height radius and E4b octree.

    The main method is the geometric variant with the highest object macro-F1.
    Set c stays a comparison because it uses the reference DTM and ExG.
    A tie keeps the E1 winner at k=8, voxel-only features and the configured radius.
    """
    cloud = prepare_cloud(cfg)
    objects, notes = ensure_objects(cloud, cfg)
    balanced_idx, per_object = balanced_sample(cloud, objects, cfg)
    notes = dict(notes)
    notes["balanced_per_object"] = int(per_object)
    base = with_overrides(cfg, features__set="b", features__neighbour_eigen=False, voxel__structure="grid")
    rows = []
    payloads = {}
    for size in cfg["voxel"]["sizes_m"]:
        row, payload = run_case(cloud, objects, base, float(size), "b", "E1", balanced_idx=balanced_idx)
        rows.append(row)
        payloads[float(size)] = (row, payload)
    frame = pd.DataFrame(rows)
    winner = choose_voxel_size(frame)
    log.info("E1 chose voxel size %.1f m", winner)
    best_row, best_payload = next(value for key, value in payloads.items() if abs(key - winner) < 1e-9)
    baseline_row = dict(best_row)
    baseline_payload = best_payload
    for size, (_row, payload) in list(payloads.items()):
        if abs(size - winner) > 1e-9:
            _release(payload)
    best_cfg = with_overrides(base, voxel__size=float(winner))

    def adopt(row: dict, payload: dict, candidate_cfg: dict) -> None:
        nonlocal best_row, best_payload, best_cfg
        if float(row["macro_f1"]) > float(best_row["macro_f1"]) + 1e-6:
            log.info("New main method %s macro-F1 %.3f", row["run_id"], row["macro_f1"])
            if best_payload is not payload:
                _release(best_payload)
            best_row, best_payload, best_cfg = row, payload, candidate_cfg
        elif payload is not best_payload:
            _release(payload)

    extra_rows = []
    for feature_set in ("a", "b", "c"):
        run_id = f"E2_{winner:.1f}_{feature_set}"
        if feature_set == "b":
            row = _copy_row(best_row, "E2", run_id)
            _write_case_mapping(best_cfg, run_id, "b", best_payload)
        else:
            row, payload = run_case(cloud, objects, best_cfg, winner, feature_set, "E2", balanced_idx=balanced_idx, run_id=run_id)
            _release(payload)
        extra_rows.append(row)

    for k in cfg["classify"].get("k_values", [4, 8, 12, 16]):
        k = int(k)
        run_id = f"E3_{winner:.1f}_k{k}"
        cfg_k = with_overrides(best_cfg, classify__k=k)
        if k == int(base["classify"]["k"]):
            row = _copy_row(baseline_row, "E3", run_id)
            row["k"] = k
            row["feature_set"] = f"k{k}"
            _write_case_mapping(cfg_k, run_id, "b", baseline_payload)
            extra_rows.append(row)
            continue
        row, payload = run_case(cloud, objects, cfg_k, winner, "b", "E3", balanced_idx=balanced_idx, run_id=run_id, feature_label=f"k{k}")
        extra_rows.append(row)
        adopt(row, payload, cfg_k)

    cfg_neighbour = with_overrides(base, voxel__size=float(winner), features__neighbour_eigen=True)
    row, payload = run_case(
        cloud,
        objects,
        cfg_neighbour,
        winner,
        "b",
        "E4a",
        balanced_idx=balanced_idx,
        run_id=f"E4a_{winner:.1f}_b26",
        feature_label="b+26",
    )
    extra_rows.append(row)
    adopt(row, payload, cfg_neighbour)

    radius_now = float(base["neighbourhood"]["height_radius_m"])
    for radius in cfg["neighbourhood"].get("height_radii_m", [20, 40, 80]):
        radius = float(radius)
        run_id = f"E5_{winner:.1f}_h{radius:.0f}"
        cfg_r = with_overrides(base, voxel__size=float(winner), neighbourhood__height_radius_m=radius)
        if abs(radius - radius_now) < 1e-6:
            row = _copy_row(baseline_row, "E5", run_id)
            row["feature_set"] = f"h{radius:.0f}"
            still_baseline = (
                abs(float(best_cfg["voxel"]["size"]) - winner) < 1e-9
                and int(best_cfg["classify"]["k"]) == int(base["classify"]["k"])
                and not best_cfg.get("features", {}).get("neighbour_eigen")
                and best_cfg.get("voxel", {}).get("structure", "grid") == "grid"
                and abs(float(best_cfg["neighbourhood"]["height_radius_m"]) - radius) < 1e-6
            )
            if still_baseline:
                _write_case_mapping(cfg_r, run_id, "b", best_payload)
            else:
                row, payload = run_case(
                    cloud,
                    objects,
                    cfg_r,
                    winner,
                    "b",
                    "E5",
                    balanced_idx=balanced_idx,
                    run_id=run_id,
                    feature_label=f"h{radius:.0f}",
                )
                _release(payload)
            extra_rows.append(row)
            continue
        row, payload = run_case(
            cloud,
            objects,
            cfg_r,
            winner,
            "b",
            "E5",
            balanced_idx=balanced_idx,
            run_id=run_id,
            feature_label=f"h{radius:.0f}",
        )
        extra_rows.append(row)
        adopt(row, payload, cfg_r)

    cfg_octree = with_overrides(
        base,
        voxel__size=float(winner),
        voxel__structure="octree",
    )
    try:
        row, payload = run_case(
            cloud,
            objects,
            cfg_octree,
            winner,
            "b",
            "E4b",
            balanced_idx=balanced_idx,
            run_id=f"E4b_{winner:.1f}_octree",
            feature_label="octree",
            structure="octree",
        )
        extra_rows.append(row)
        adopt(row, payload, cfg_octree)
    except Exception:
        log.exception("E4b octree failed; the other experiments are kept")

    frame = pd.concat([frame, pd.DataFrame(extra_rows)], ignore_index=True)
    order = {"E1": 0, "E2": 1, "E3": 2, "E4a": 3, "E5": 4, "E4b": 5}
    frame["_order"] = frame["experiment"].map(order).fillna(9)
    frame = frame.sort_values(["_order", "voxel_size", "k", "feature_set"]).drop(columns="_order")
    frame.to_csv(resolve(cfg["output"]["results_dir"]) / "experiments_summary.csv", index=False)
    if config_path and Path(config_path).name == "default.yml":
        update_default_choices(config_path, best_cfg)
    log.info("Main method %s macro-F1 %.3f", best_row["run_id"], best_row["macro_f1"])
    finalize(cloud, best_cfg, best_payload, frame, notes, config_path)
    return frame
