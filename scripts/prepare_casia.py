#!/usr/bin/env python3
"""Prepare CASIA v2 dataset JSONs for ITD.

This script only scans the existing image directory and writes JSON index files;
it does NOT download any images from the internet.

Assumes the following directory structure under CASIA v2 root:
    Au/      -> authentic images
    Tp/      -> tampered images

Produces:
    datasets/raw/Au.json
    datasets/raw/Tp.json

Usage:
    python scripts/prepare_casia.py --root /data/sdb/ssh/datasets/CASIAv2 --output datasets/raw
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(directory: Path) -> List[str]:
    """Recursively collect image paths relative to the directory."""
    images = []
    if not directory.exists():
        return images
    for ext in IMAGE_EXTENSIONS:
        images.extend(sorted(directory.rglob(f"*{ext}")))
        images.extend(sorted(directory.rglob(f"*{ext.upper()}")))
    # Make unique and relative
    rels = sorted({str(p.relative_to(directory)) for p in images})
    return rels


def build_json(root: Path, split: str, output_dir: Path) -> str:
    """Build a dataset JSON for a split (Au/Tp)."""
    split_dir = root / split
    rels = collect_images(split_dir)

    if not rels:
        print(f"[WARN] No images found in {split_dir}")

    payload = {
        "Description": str(root.resolve()),
        "images": [{"image_path": str(Path(split) / rel)} for rel in rels],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[prepare_casia] Wrote {len(rels)} entries to {output_path}")
    return str(output_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare CASIA v2 dataset JSONs for ITD")
    ap.add_argument(
        "--root",
        default="/data/sdb/ssh/datasets/CASIAv2",
        help="Path to CASIA v2 root directory (contains Au/ and Tp/)",
    )
    ap.add_argument(
        "--output",
        default="datasets/raw",
        help="Output directory for JSON files (relative to project root or absolute)",
    )
    args = ap.parse_args()

    root = Path(args.root).resolve()
    output_dir = Path(args.output).resolve()

    build_json(root, "Au", output_dir)
    build_json(root, "Tp", output_dir)

    print("[prepare_casia] Done.")


if __name__ == "__main__":
    main()
