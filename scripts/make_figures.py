"""Redraw the report figures from the saved main run.

This repeats the main classification if the voxel cache exists, then writes
figures/. It does not refit experiments. Run scripts/run_experiments.py first
when figure 11 and the experiment table are required.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(ROOT / "src"))

from voxclass.config import load_config  # noqa: E402
from voxclass.paths import resolve  # noqa: E402
from voxclass.pipeline import run_once  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config_path = "configs/default.yml"
    cfg = load_config(resolve(config_path))
    run_once(cfg, config_path)


if __name__ == "__main__":
    main()
