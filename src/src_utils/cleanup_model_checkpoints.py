#!/usr/bin/env python3
"""Remove per-epoch model checkpoints and keep best checkpoints only."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

try:
    from src_utils.settings import ROOT_DIR
except Exception:
    ROOT_DIR = str(Path(__file__).resolve().parents[1])

EPOCH_CHECKPOINT_RE = re.compile(r".+_model_epoch_\d+\.pth$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Delete per-epoch checkpoint files (e.g. split_model_epoch_03.pth) "
            "and keep best checkpoints (e.g. split_model_epoch_best.pth)."
        )
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(ROOT_DIR) / "models",
        help="Models directory to clean. Defaults to <ROOT_DIR>/models.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files. Without this flag, runs in dry-run mode.",
    )
    return parser.parse_args()


def find_epoch_checkpoints(models_dir: Path) -> list[Path]:
    if not models_dir.exists():
        return []
    candidates: list[Path] = []
    for file_path in models_dir.rglob("*.pth"):
        if EPOCH_CHECKPOINT_RE.match(file_path.name):
            candidates.append(file_path)
    return sorted(candidates)


def main() -> None:
    args = parse_args()
    models_dir = args.models_dir.resolve()
    checkpoints = find_epoch_checkpoints(models_dir)

    mode = "DELETE" if args.apply else "DRY-RUN"
    print(f"[{mode}] models_dir={models_dir}")

    if not checkpoints:
        print("No per-epoch checkpoints found.")
        return

    for ckpt in checkpoints:
        if args.apply:
            ckpt.unlink(missing_ok=True)
            print(f"Deleted: {ckpt}")
        else:
            print(f"Would delete: {ckpt}")

    print(f"Total per-epoch checkpoints: {len(checkpoints)}")
    if not args.apply:
        print("Dry run complete. Re-run with --apply to delete these files.")


if __name__ == "__main__":
    main()
