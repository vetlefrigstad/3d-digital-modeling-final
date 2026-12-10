"""Select the 20 buildings, 20 trees and 20 terrain rectangles and write the CSV."""

from __future__ import annotations

import json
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
from voxclass.pipeline import ensure_objects, prepare_cloud  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(resolve("configs/default.yml"))
    cloud = prepare_cloud(cfg)
    objects, notes = ensure_objects(cloud, cfg)
    print(json.dumps(notes, indent=2))
    print(f"Wrote {len(objects)} objects")


if __name__ == "__main__":
    main()
