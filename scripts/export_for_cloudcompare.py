"""Write results/classified.las from the saved prediction cache.

Open the LAS file in CloudCompare and colour by pred, class, cluster or correct.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(ROOT / "src"))

from voxclass.config import load_config  # noqa: E402
from voxclass.io import load_points, write_classified_las  # noqa: E402
from voxclass.paths import resolve  # noqa: E402
from voxclass.pipeline import _verify_las  # noqa: E402
from voxclass.config import bbox_from_cfg  # noqa: E402
from voxclass.io import crop_points  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(resolve("configs/default.yml"))
    cache = resolve(cfg["output"]["results_dir"]) / "cache" / "main_pred.npz"
    if not cache.is_file():
        raise SystemExit(f"Missing {cache}. Run main.py first.")
    with np.load(cache, allow_pickle=False) as data:
        pred = np.array(data["pred"])
        cluster = np.array(data["cluster"])
    cloud = crop_points(load_points(cfg), bbox_from_cfg(cfg))
    if pred.shape[0] != cloud["x"].shape[0]:
        raise SystemExit("Prediction cache does not match the current point set. Run main.py again.")
    path = resolve(cfg["output"]["classified_las"])
    write_classified_las(path, cloud, pred, cluster)
    _verify_las(path, cloud["x"].size)


if __name__ == "__main__":
    main()
