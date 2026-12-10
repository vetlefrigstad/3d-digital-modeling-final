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
    write_mapping,
)
from .config import bbox_from_cfg, feature_set_name, with_overrides
from .evaluate import metrics_frame, object_mask, score_predictions, select_objects
from .features import ALL_FEATURES, self_check
from .figures import write_all_figures
from .io import crop_points, load_points, write_classified_las
from .paths import resolve
from .reporting import write_summary
from .voxelize import voxelize

log = logging.getLogger(__name__)

VOXEL_CACHE_VERSION = 1
REPO_URL = "https://github.com/vetlefrigstad/3d-digital-modeling-final"
CLASS_NAMES = ("terrain", "building", "tree")


def prepare_cloud(cfg: dict) -> dict:
    self_check()
    cloud = load_points(cfg)
    return crop_points(cloud, bbox_from_cfg(cfg))


def _cache_file(cfg: dict, delta: float) -> Path:
    directory = resolve(cfg["output"]["results_dir"]) / "cache"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"voxels_{float(delta):.2f}.npz"


def _cache_ok(path: Path, cloud: dict, cfg: dict, delta: float) -> bool:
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
    }


def ensure_voxels(cloud: dict, cfg: dict, delta: float) -> dict:
    path = _cache_file(cfg, delta)
    if _cache_ok(path, cloud, cfg, delta):
        log.info("Loading voxel cache %s", path)
        with np.load(path, allow_pickle=False) as data:
            return _unpack(data)
    started = time.perf_counter()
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
    names = list(ALL_FEATURES)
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
    )
    temporary.replace(path)
    log.info("Voxel features at %.2f m took %.1f s", delta, voxels["seconds"])
    return voxels


def classify_voxels(voxels: dict, cfg: dict, feature_set: str) -> dict:
    started = time.perf_counter()
    cluster, names, sample_size = fit_predict(
        voxels["features"],
        voxels["valid"],
        feature_set,
        int(cfg["classify"]["k"]),
        int(cfg["classify"]["sample_size"]),
        int(cfg["classify"]["seed"]),
    )
    mapping = name_clusters(voxels["features"], cluster)
    diagnostic = reference_diagnostic(cluster, voxels["majority"], mapping)
    pred = apply_names(cluster, mapping)
    fill_sparse(cluster, pred, voxels["centroid"], voxels["valid"])
    voxels["cluster"] = cluster
    voxels["pred"] = pred
    return {
        "mapping": mapping,
        "diagnostic": diagnostic,
        "clustering_features": names,
        "sample_size": sample_size,
        "classify_seconds": time.perf_counter() - started,
        "point_pred": pred[voxels["inverse"]],
        "point_cluster": cluster[voxels["inverse"]],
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
    }
    for name in CLASS_NAMES:
        row[f"precision_{name}"] = float(per[name]["precision"])
        row[f"recall_{name}"] = float(per[name]["recall"])
        row[f"f1_{name}"] = float(per[name]["f1"])
        row[f"support_{name}"] = int(per[name]["support"])
    return row


def run_case(cloud, objects, cfg, delta: float, feature_set: str, experiment: str) -> tuple[dict, dict]:
    voxels = ensure_voxels(cloud, cfg, delta)
    classified = classify_voxels(voxels, cfg, feature_set)
    mask = object_mask(cloud, objects, cfg)
    if int(mask.sum()) == 0:
        raise RuntimeError("The evaluation objects contain no points.")
    objects_score = score_predictions(cloud["labels"][mask], classified["point_pred"][mask])
    tile_score = score_predictions(cloud["labels"], classified["point_pred"])
    run_id = f"{experiment}_{float(delta):.1f}_{feature_set}"
    results = resolve(cfg["output"]["results_dir"])
    write_mapping(
        results / "mappings" / f"{run_id}.yml",
        feature_set,
        classified["clustering_features"],
        classified["mapping"],
        classified["diagnostic"],
        classified["sample_size"],
        int(cfg["classify"]["k"]),
    )
    row = _score_row(run_id, experiment, delta, feature_set, cfg, cloud, voxels, classified, objects, objects_score, tile_score)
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
    _row, payload = run_case(
        cloud,
        objects,
        cfg,
        float(cfg["voxel"]["size"]),
        feature_set_name(cfg),
        "main",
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


def update_default_voxel_size(config_path: str, size: float) -> None:
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(voxel:\n  size: )[0-9.]+",
        rf"\g<1>{size:.1f}",
        text,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"Could not update voxel.size in {path}")
    path.write_text(updated, encoding="utf-8")
    log.info("Set voxel.size to %.1f in %s", size, path)


def run_experiments(cfg: dict, config_path: str | None = None) -> pd.DataFrame:
    cloud = prepare_cloud(cfg)
    objects, notes = ensure_objects(cloud, cfg)
    rows = []
    payloads = {}
    for size in cfg["voxel"]["sizes_m"]:
        row, payload = run_case(cloud, objects, cfg, float(size), "b", "E1")
        rows.append(row)
        payloads[float(size)] = (row, payload)
    frame = pd.DataFrame(rows)
    winner = choose_voxel_size(frame)
    log.info("E1 chose voxel size %.1f m", winner)
    winner_row, winner_payload = next(value for key, value in payloads.items() if abs(key - winner) < 1e-9)
    for size, (row, payload) in list(payloads.items()):
        if abs(size - winner) > 1e-9:
            payload["voxels"].pop("features", None)
            payload["voxels"].pop("inverse", None)
            payload.pop("point_pred", None)
            payload.pop("point_cluster", None)
            gc.collect()
    e2_rows = []
    for feature_set in ("a", "b", "c"):
        run_id = f"E2_{winner:.1f}_{feature_set}"
        if feature_set == "b":
            row = _copy_row(winner_row, "E2", run_id)
            write_mapping(
                resolve(cfg["output"]["results_dir"]) / "mappings" / f"{run_id}.yml",
                "b",
                winner_payload["clustering_features"],
                winner_payload["mapping"],
                winner_payload["diagnostic"],
                winner_payload["sample_size"],
                int(cfg["classify"]["k"]),
            )
            payload = winner_payload
        else:
            row, payload = run_case(cloud, objects, cfg, winner, feature_set, "E2")
            row["run_id"] = run_id
            payload["voxels"].pop("features", None)
            payload["voxels"].pop("inverse", None)
            payload.pop("point_pred", None)
            payload.pop("point_cluster", None)
            gc.collect()
        e2_rows.append(row)
        del payload
    frame = pd.concat([frame, pd.DataFrame(e2_rows)], ignore_index=True)
    frame["_order"] = frame["experiment"].map({"E1": 0, "E2": 1})
    frame = frame.sort_values(["_order", "voxel_size", "feature_set"]).drop(columns="_order")
    frame.to_csv(resolve(cfg["output"]["results_dir"]) / "experiments_summary.csv", index=False)
    cfg = with_overrides(cfg, voxel__size=float(winner), features__set="b")
    if config_path and Path(config_path).name == "default.yml":
        update_default_voxel_size(config_path, winner)
    finalize(cloud, cfg, winner_payload, frame, notes, config_path)
    return frame
