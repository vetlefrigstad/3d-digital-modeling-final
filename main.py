"""Run one classification from a YAML config."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(ROOT / "src"))

from voxclass.config import load_config  # noqa: E402
from voxclass.paths import resolve  # noqa: E402
from voxclass.pipeline import run_once  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an ALS tile by voxel features.")
    parser.add_argument("--config", default="configs/default.yml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(resolve(args.config))
    meta = run_once(cfg, args.config)
    print(
        f"Voxel size {meta['voxel_size']:.1f} m, feature set {meta['feature_set']}. "
        f"Object macro-F1 {meta['macro_f1_objects']:.3f}, "
        f"accuracy {meta['overall_accuracy_objects']:.3f}."
    )


if __name__ == "__main__":
    main()
