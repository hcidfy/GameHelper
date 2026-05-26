from __future__ import annotations

import os
import shutil
from pathlib import Path


def _remove_dir(path: Path) -> bool:
    try:
        shutil.rmtree(path)
        return True
    except Exception:
        return False


def _remove_file(path: Path) -> bool:
    try:
        path.unlink()
        return True
    except Exception:
        return False


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    removed_dirs = 0
    removed_files = 0

    for p in root.rglob("__pycache__"):
        if p.is_dir():
            if _remove_dir(p):
                removed_dirs += 1

    for p in root.rglob("*.pyc"):
        if p.is_file():
            if _remove_file(p):
                removed_files += 1

    out_report = root / "out_report.json"
    if out_report.exists() and out_report.is_file():
        if _remove_file(out_report):
            removed_files += 1

    print(f"removed_dirs={removed_dirs} removed_files={removed_files}")


if __name__ == "__main__":
    main()

