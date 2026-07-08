#!/usr/bin/env python3
"""Verify ITD project setup before training or evaluation.

Run this script on the server (or on Windows during preparation) to check:
- Python / PyTorch / CUDA availability
- Base model weights presence and expected files
- LLaVA importability
- Dataset JSON files
- Config file consistency
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

WEIGHTS = {
    "llava-v1.5-7b": PROJECT_ROOT / "weights" / "base" / "llava-v1.5-7b",
    "clip-vit-large-patch14-336": PROJECT_ROOT / "weights" / "base" / "clip-vit-large-patch14-336",
}

EXPERT_WEIGHTS = {
    "noise": PROJECT_ROOT / "weights" / "experts" / "noise.pth",
    "jpeg": PROJECT_ROOT / "weights" / "experts" / "jpeg.pth",
    "edge_boundary": PROJECT_ROOT / "weights" / "experts" / "edge_boundary.pth",
}



# Files that strongly indicate a complete HF model checkout.
# Models may use either pytorch_model.bin* or model.safetensors*, so we check both.
REQUIRED_WEIGHT_FILES = [
    "config.json",
]
REQUIRED_WEIGHT_FILE_PATTERNS = [
    "pytorch_model.bin",
    "model.safetensors",
    "pytorch_model-00001-of-*",
    "model-00001-of-*",
]

DATASET_JSONS = [
    PROJECT_ROOT / "datasets" / "raw" / "Au.json",
    PROJECT_ROOT / "datasets" / "raw" / "Tp.json",
]


class Color:
    OK = "\033[92m"
    WARN = "\033[93m"
    FAIL = "\033[91m"
    RESET = "\033[0m"


def _check_python_torch() -> list[str]:
    issues: list[str] = []
    print(f"[verify] Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        issues.append("Python version should be >= 3.10 for best compatibility.")

    try:
        import torch
        print(f"[verify] PyTorch version: {torch.__version__}")
        print(f"[verify] CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[verify] CUDA version: {torch.version.cuda}")
            print(f"[verify] GPU count: {torch.cuda.device_count()}")
    except ImportError:
        issues.append("PyTorch is not installed. Run 'bash install.sh' first.")

    return issues


def _check_weights() -> list[str]:
    issues: list[str] = []
    for name, path in WEIGHTS.items():
        if not path.exists():
            issues.append(f"Weight directory missing: {path}")
            continue
        print(f"[verify] {name} directory exists: {path}")

        files = list(path.iterdir())
        if not files:
            issues.append(f"Weight directory is empty: {path}")
            continue

        missing_required = [f for f in REQUIRED_WEIGHT_FILES if not (path / f).exists()]
        if missing_required:
            issues.append(f"{name} missing config files: {missing_required}")

        has_weight_file = any(
            any(part.startswith(pattern.replace("*", "")) for part in [f.name for f in files])
            for pattern in REQUIRED_WEIGHT_FILE_PATTERNS
        )
        if not has_weight_file:
            issues.append(f"{name} does not contain any weight file (pytorch_model.bin or model.safetensors).")

    for name, path in EXPERT_WEIGHTS.items():
        if not path.exists():
            issues.append(
                f"Expert weight missing: {path} (train it with scripts/train_experts.py --experts {name})"
            )
        else:
            print(f"[verify] {name} expert weight found: {path}")

    return issues



def _check_llava() -> list[str]:
    issues: list[str] = []
    try:
        import llava  # noqa: F401
        print("[verify] LLaVA package imported successfully.")
    except ImportError:
        issues.append("LLaVA is not installed. Run 'bash install.sh' or install deps/llava manually.")
    return issues


def _check_datasets() -> list[str]:
    issues: list[str] = []
    for path in DATASET_JSONS:
        if not path.exists():
            issues.append(f"Dataset JSON missing: {path} (run scripts/prepare_casia.py)")
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            images = data.get("images", [])
            print(f"[verify] {path.name}: {len(images)} images")
        except json.JSONDecodeError as exc:
            issues.append(f"{path} is not valid JSON: {exc}")
    return issues


def _check_configs() -> list[str]:
    issues: list[str] = []
    try:
        import yaml
    except ImportError:
        return ["PyYAML not installed; cannot verify config files."]

    for cfg_path in [PROJECT_ROOT / "config" / "train_config.yaml", PROJECT_ROOT / "config" / "infer_config.yaml"]:
        if not cfg_path.exists():
            issues.append(f"Config file missing: {cfg_path}")
            continue
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        base = cfg.get("model", {}).get("base", cfg.get("annotations", {}).get("model_path", ""))
        if base and not (PROJECT_ROOT / base).exists():
            issues.append(f"Config {cfg_path} references model path that does not exist: {base}")

    return issues


def main() -> int:
    print("=" * 60)
    print("ITD Project Setup Verification")
    print("=" * 60)

    all_issues: list[str] = []
    all_issues.extend(_check_python_torch())
    all_issues.extend(_check_weights())
    all_issues.extend(_check_llava())
    all_issues.extend(_check_datasets())
    all_issues.extend(_check_configs())

    print("=" * 60)
    if all_issues:
        print(f"{Color.FAIL}Found {len(all_issues)} issue(s):{Color.RESET}")
        for issue in all_issues:
            print(f"  - {Color.WARN}{issue}{Color.RESET}")
        print(f"{Color.FAIL}Please fix the issues above before training/evaluation.{Color.RESET}")
        return 1
    else:
        print(f"{Color.OK}All checks passed. Project is ready for training/evaluation.{Color.RESET}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
