"""Debug script for single image inference.

Usage:
    python scripts/debug_single_image.py --image /path/to/image.jpg --model weights/base/llava-v1.5-7b
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Set environment variables for domestic China network access
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.paths import ensure_core_dirs
ensure_core_dirs()

from utils.lora_inference import single_image_infer_with_scores


def main() -> None:
    ap = argparse.ArgumentParser(description="Debug single image inference")
    ap.add_argument("--image", type=str, required=True, help="Path to test image")
    ap.add_argument("--model", type=str, default="weights/base/llava-v1.5-7b", help="Path to base model")
    ap.add_argument("--adapter", type=str, default="", help="Path to LoRA adapter (optional)")
    ap.add_argument("--score-mode", type=str, default="logits", choices=["logits", "text", "auto"], help="Score mode")
    ap.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    ap.add_argument("--score-temperature", type=float, default=5.0, help="Score temperature for logit scaling")
    args = ap.parse_args()

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    print(f"\n{'='*70}")
    print(f"DEBUG Single Image Inference")
    print(f"{'='*70}")
    print(f"Image: {image_path}")
    print(f"Model: {args.model}")
    print(f"Adapter: {args.adapter or 'None'}")
    print(f"Score mode: {args.score_mode}")
    print(f"Temperature: {args.temperature}")
    print(f"Score temperature: {args.score_temperature}")
    print(f"{'='*70}\n")

    result = single_image_infer_with_scores(
        image_path=str(image_path),
        question=(
            "<image>\n"
            "You are an image forensic expert. "
            "Classify the image as authentic or tampered. "
            "First answer with exactly one word: Authentic or Tampered. "
            "Then provide a brief explanation."
        ),
        model_path=args.adapter if args.adapter else args.model,
        model_base=args.model if args.adapter else None,
        temperature=args.temperature,
        score_mode=args.score_mode,
        score_temperature=args.score_temperature,
        use_entropy_penalty=True,
        verbose=True,
    )

    print(f"\n{'='*70}")
    print("FINAL RESULT")
    print(f"{'='*70}")
    print(f"Answer: {result.get('answer', '')!r}")
    print(f"Explanation: {result.get('explanation', '')!r}")
    print(f"Real score: {result.get('real_score', 0.5):.6f}")
    print(f"Fake score: {result.get('fake_score', 0.5):.6f}")
    if "error" in result:
        print(f"Error: {result['error']}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()