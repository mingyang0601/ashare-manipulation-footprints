"""Repository paths. Set ZHUANG_ROOT to keep data and results somewhere else (default: the repository root)."""
import os
from pathlib import Path

REPO = Path(os.environ.get("ZHUANG_ROOT", Path(__file__).resolve().parents[1])).as_posix()
LABELS = f"{REPO}/data/labels/csrc_manipulation_phases.csv"
