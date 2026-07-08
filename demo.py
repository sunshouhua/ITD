#!/usr/bin/env python3
"""Single-image demo for ITD.

Usage:
    python demo.py --image /path/to/image.jpg \
        --model-base weights/base/llava-v1.5-7b \
        --adapter-path logs/ckpt/itd-lora
"""

from __future__ import annotations

import argparse

from utils.paths import add_project_root_to_path
from utils.lora_inference import single_image_infer_with_scores

add_project_root_to_path()


def main() -> None:
    parser = argparse.ArgumentParser(description="ITD single image demo")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model-base", default="weights/base/llava-v1.5-7b", help="Base LLaVA model path")
    parser.add_argument("--adapter-path", default="logs/ckpt/itd-lora", help="LoRA adapter path")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens")
    args = parser.parse_args()

    question = "<image>\nIs this image authentic or tampered?"

    result = single_image_infer_with_scores(
        image_path=args.image,
        question=question,
        model_path=args.adapter_path,
        model_base=args.model_base,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    print("\n=== ITD Detection Result ===")
    print(f"Image: {args.image}")
    print(f"Answer: {result.get('answer', 'N/A')}")
    print(f"Authentic Score: {result.get('real_score', 'N/A')}")
    print(f"Tampered Score: {result.get('fake_score', 'N/A')}")
    print("============================\n")


if __name__ == "__main__":
    main()
