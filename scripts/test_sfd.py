#!/usr/bin/env python3
"""Quickly test expert detectors on a single image or directory.

Usage:
    python scripts/test_sfd.py --image /path/to/image.jpg
    python scripts/test_sfd.py --dir /path/to/images --output logs/expert_scores.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from utils.paths import add_project_root_to_path
from utils.model_scoring import compute_all_scores, ExpertSpec

add_project_root_to_path()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(directory: Path) -> List[str]:
    """Collect image paths recursively."""
    images = []
    if not directory.exists():
        return images
    for ext in IMAGE_EXTENSIONS:
        images.extend(directory.rglob(f"*{ext}"))
        images.extend(directory.rglob(f"*{ext.upper()}"))
    return sorted({str(p.resolve()) for p in images})


def main() -> None:
    ap = argparse.ArgumentParser(description="Test expert detectors")
    ap.add_argument("--image", default=None, help="Path to a single image")
    ap.add_argument("--dir", default=None, help="Path to a directory of images")
    ap.add_argument("--experts", nargs="+", default=["noise", "jpeg", "edge_boundary"], help="Experts to run")

    ap.add_argument("--output", default="logs/expert_scores.json", help="Output JSON")
    args = ap.parse_args()

    if args.image:
        paths = [str(Path(args.image).resolve())]
    elif args.dir:
        paths = collect_images(Path(args.dir))
    else:
        raise SystemExit("Provide either --image or --dir")

    if not paths:
        raise SystemExit("No images found")

    experts = [ExpertSpec(provider=e, alias=e.title(), kwargs={}) for e in args.experts]
    score_map = compute_all_scores(experts, paths)

    results = {}
    for path, scores in score_map.items():
        results[path] = [{"expert": es.alias, "score": es.score} for es in scores]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[test_experts] Processed {len(paths)} image(s)")
    print(f"[test_experts] Scores saved to {args.output}")

    # Print a summary for the first image
    first = paths[0]
    print(f"\nScores for {first}:")
    for es in score_map[first]:
        print(f"  {es.alias}: {es.score}")


if __name__ == "__main__":
    main()
