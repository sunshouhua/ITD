#!/usr/bin/env python3
"""Prepare IMD2020 dataset JSONs for ITD inference.

IMD2020 structure (per case directory):
    <case_id>_orig.jpg   -> authentic image
    <manip_id>_0.jpg     -> tampered image
    <manip_id>_0_mask.png -> mask (ignored here)

This script only scans the existing image directory and writes JSON index files;
it does NOT download any images from the internet.

Produces:
    datasets/raw/IMD2020_Au.json
    datasets/raw/IMD2020_Tp.json

Usage:
    python scripts/prepare_imd2020.py --root datasets/IMD2020 --output datasets/raw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_split_images(root: Path) -> tuple[List[str], List[str]]:
    """Collect authentic and tampered image paths under IMD2020 root.

    Authentic images are identified by the `_orig` suffix before the extension.
    Tampered images are all other images under each case directory.
    Returns relative paths.
    """
    authentic: List[str] = []
    tampered: List[str] = []

    if not root.exists():
        raise FileNotFoundError(f"IMD2020 root not found: {root}")

    for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for ext in IMAGE_EXTENSIONS:
            for img_path in case_dir.rglob(f"*{ext}"):
                if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                # Skip localization masks (e.g. <manip_id>_0_mask.png)
                if img_path.stem.endswith("_0_mask") or img_path.stem.endswith("_mask"):
                    continue
                rel_path = str(img_path.relative_to(root))
                if img_path.stem.endswith("_orig"):
                    authentic.append(rel_path)
                else:
                    tampered.append(rel_path)

    return sorted(set(authentic)), sorted(set(tampered))


def build_json(image_paths: List[str], output_path: Path, description: str) -> None:
    """Build a dataset JSON for a split."""
    payload = {
        "Description": description,
        "images": [{"image_path": p} for p in image_paths],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[prepare_imd2020] Wrote {len(image_paths)} entries to {output_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare IMD2020 dataset JSONs for ITD")
    ap.add_argument(
        "--root",
        default="datasets/IMD2020",
        help="Path to IMD2020 root directory",
    )
    ap.add_argument(
        "--output",
        default="datasets/raw",
        help="Output directory for JSON files (relative to project root or absolute)",
    )
    args = ap.parse_args()

    root = Path(args.root).resolve()
    output_dir = Path(args.output).resolve()

    authentic, tampered = collect_split_images(root)

    build_json(authentic, output_dir / "IMD2020_Au.json", str(root))
    build_json(tampered, output_dir / "IMD2020_Tp.json", str(root))

    print("[prepare_imd2020] Done.")


if __name__ == "__main__":
    main()
