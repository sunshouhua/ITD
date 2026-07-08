#!/usr/bin/env python3
"""Prepare NC2016_Test0613 dataset JSONs for ITD inference.

NC2016 structure:
    probe/NC2016_xxxx.jpg          -> images to analyze
    reference/manipulation/*.csv     -> contains IsTarget / IsControl labels

Label rules:
    IsTarget=Y  -> tampered image
    IsControl=Y -> authentic image

Produces:
    datasets/raw/NC2016_Au.json
    datasets/raw/NC2016_Tp.json

Usage:
    python scripts/prepare_nc2016.py --root datasets/NC2016_Test0613 --output datasets/raw
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Set, Tuple


def collect_labels(root: Path) -> Tuple[List[str], List[str]]:
    """Collect authentic and tampered image paths from NC2016 reference CSV.

    Uses the manipulation reference CSV which covers all probe images.
    IsTarget=Y  -> tampered
    IsControl=Y -> authentic
    """
    ref_csv = root / "reference" / "manipulation" / "NC2016-manipulation-ref.csv"
    if not ref_csv.exists():
        raise FileNotFoundError(f"NC2016 reference CSV not found: {ref_csv}")

    authentic: List[str] = []
    tampered: List[str] = []
    seen_authentic: Set[str] = set()
    seen_tampered: Set[str] = set()

    with open(ref_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        header = next(reader)
        try:
            probe_idx = header.index("ProbeFileName")
            target_idx = header.index("IsTarget")
            control_idx = header.index("IsControl")
        except ValueError as e:
            raise ValueError(f"Required column missing in {ref_csv}: {e}")

        for row in reader:
            if len(row) <= max(probe_idx, target_idx, control_idx):
                continue
            probe_name = row[probe_idx].strip()
            is_target = row[target_idx].strip().upper() == "Y"
            is_control = row[control_idx].strip().upper() == "Y"

            if not probe_name:
                continue

            # Resolve to relative path under the dataset root
            img_path = root / probe_name
            if not img_path.exists():
                continue

            path_str = str(img_path.relative_to(root))

            if is_target and path_str not in seen_tampered:
                tampered.append(path_str)
                seen_tampered.add(path_str)
            elif is_control and path_str not in seen_authentic:
                authentic.append(path_str)
                seen_authentic.add(path_str)

    return sorted(authentic), sorted(tampered)


def build_json(image_paths: List[str], output_path: Path, description: str) -> None:
    """Build a dataset JSON for a split."""
    payload = {
        "Description": description,
        "images": [{"image_path": p} for p in image_paths],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[prepare_nc2016] Wrote {len(image_paths)} entries to {output_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare NC2016 dataset JSONs for ITD")
    ap.add_argument("--root", default="datasets/NC2016_Test0613", help="Path to NC2016_Test0613 root")
    ap.add_argument("--output", default="datasets/raw", help="Output directory for JSON files")
    ap.add_argument("--max-authentic", type=int, default=None, help="Max number of authentic images")
    ap.add_argument("--max-tampered", type=int, default=None, help="Max number of tampered images")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    output_dir = Path(args.output).resolve()

    authentic, tampered = collect_labels(root)

    if args.max_authentic:
        authentic = authentic[:args.max_authentic]
    if args.max_tampered:
        tampered = tampered[:args.max_tampered]

    build_json(authentic, output_dir / "NC2016_Au.json", str(root))
    build_json(tampered, output_dir / "NC2016_Tp.json", str(root))
    print("[prepare_nc2016] Done.")


if __name__ == "__main__":
    main()
