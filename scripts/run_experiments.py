"""E1 varies the voxel size. E2 varies the feature set. The main map uses set b."""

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
from voxclass.pipeline import run_experiments  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config_path = "configs/default.yml"
    cfg = load_config(resolve(config_path))
    frame = run_experiments(cfg, config_path)
    print(frame[["run_id", "voxel_size", "feature_set", "macro_f1", "oa_objects", "runtime_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
