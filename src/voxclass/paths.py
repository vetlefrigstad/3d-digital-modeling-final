"""Repository paths. Scripts resolve data files from the repo root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def resolve(path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path
