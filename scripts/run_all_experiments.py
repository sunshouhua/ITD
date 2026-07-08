#!/usr/bin/env python3
"""Run all ITD experiments as specified by the user.

Experimental design:
1. Zero-shot base model without expert scores (NC2016 test set)
2. Zero-shot base model with expert scores (NC2016 test set)
3. Fine-tuned model (CASIA + IMD2020) without expert scores (NC2016 test set)
4. Fine-tuned model (CASIA + IMD2020) with expert scores (NC2016 test set)

Test set: NC2016 (80 authentic + 80 tampered = 160 images)

For servers with domestic China network access, sets appropriate environment
variables to use hf-mirror.com and local model paths.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set environment variables for domestic China network access
# This ensures HuggingFace doesn't try to reach the original hf.co endpoints
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "weights" / "hf_cache"))

DATASET_ROOTS = {
    "CASIAv2": "/data/sdb/ssh/datasets/CASIAv2",
    "IMD2020": "/data/sdb/ssh/datasets/IMD2020",
    "NC2016": "/data/sdb/ssh/datasets/NC2016_Test0613",
}

EXPERIMENTS = [
    {
        "name": "exp_zero_shot_no_experts",
        "description": "Zero-shot base model without expert scores",
        "config": "config/infer_zero_shot.yaml",
        "model_base": "weights/base/llava-v1.5-7b",
        "model_adapter": "",
        "needs_experts": False,
        "needs_training": False,
    },
    {
        "name": "exp_zero_shot_experts",
        "description": "Zero-shot base model with expert scores",
        "config": "config/infer_zero_shot_experts.yaml",
        "model_base": "weights/base/llava-v1.5-7b",
        "model_adapter": "",
        "needs_experts": True,
        "needs_training": False,
    },
    {
        "name": "exp_ft_no_experts",
        "description": "Fine-tuned model without expert scores",
        "config": "config/infer_ft_no_experts.yaml",
        "model_base": "weights/base/llava-v1.5-7b",
        "model_adapter": "logs/casia_imd/ckpt/itd-lora",
        "needs_experts": False,
        "needs_training": True,
    },
    {
        "name": "exp_ft_experts",
        "description": "Fine-tuned model with expert scores",
        "config": "config/infer_ft_experts.yaml",
        "model_base": "weights/base/llava-v1.5-7b",
        "model_adapter": "logs/casia_imd/ckpt/itd-lora",
        "needs_experts": True,
        "needs_training": True,
    },
]


def run_command(cmd: List[str], cwd: Path, env: Dict[str, str] = None, desc: str = "") -> int:
    """Run a command and return exit code."""
    print(f"\n{'='*70}")
    print(f"Running: {desc}")
    print(f"Command: {' '.join(cmd)}")
    print(f"Working dir: {cwd}")
    print('='*70)

    full_env = os.environ.copy()
    if env:
        full_env.update(env)

    try:
        result = subprocess.run(cmd, cwd=cwd, env=full_env, check=True)
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"Command failed with exit code {e.returncode}")
        return e.returncode


def prepare_datasets() -> bool:
    """Prepare all dataset JSONs."""
    print("\n--- Preparing datasets ---")

    scripts_dir = PROJECT_ROOT / "scripts"
    output_dir = PROJECT_ROOT / "datasets" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = {"HF_HOME": str(PROJECT_ROOT / "weights" / "hf_cache")}

    # CASIA v2
    print("\n1. Preparing CASIA v2...")
    cmd = [
        sys.executable, str(scripts_dir / "prepare_casia.py"),
        "--root", DATASET_ROOTS["CASIAv2"],
        "--output", str(output_dir),
    ]
    if run_command(cmd, PROJECT_ROOT, env, "Prepare CASIA v2") != 0:
        print("WARNING: CASIA v2 preparation failed")

    # IMD2020
    print("\n2. Preparing IMD2020...")
    cmd = [
        sys.executable, str(scripts_dir / "prepare_imd2020.py"),
        "--root", DATASET_ROOTS["IMD2020"],
        "--output", str(output_dir),
    ]
    if run_command(cmd, PROJECT_ROOT, env, "Prepare IMD2020") != 0:
        print("WARNING: IMD2020 preparation failed")

    # NC2016
    print("\n3. Preparing NC2016...")
    cmd = [
        sys.executable, str(scripts_dir / "prepare_nc2016.py"),
        "--root", DATASET_ROOTS["NC2016"],
        "--output", str(output_dir),
        "--max-authentic", "80",
        "--max-tampered", "80",
    ]
    if run_command(cmd, PROJECT_ROOT, env, "Prepare NC2016") != 0:
        print("WARNING: NC2016 preparation failed")

    return True


def train_experts() -> bool:
    """Train the three expert detectors."""
    print("\n--- Training expert detectors ---")

    env = {
        "HF_HOME": str(PROJECT_ROOT / "weights" / "hf_cache"),
        "CUDA_VISIBLE_DEVICES": "0",
    }

    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "train_experts.py"),
        "--experts", "noise", "jpeg", "edge",
        "--epochs", "20",
        "--batch-size", "16",
        "--lr", "1e-3",
        "--device", "cuda",
    ]

    return run_command(cmd, PROJECT_ROOT, env, "Train experts") == 0


def train_finetune() -> bool:
    """Train the LoRA adapter on CASIA + IMD2020."""
    print("\n--- Training LoRA adapter ---")

    env = {
        "HF_HOME": str(PROJECT_ROOT / "weights" / "hf_cache"),
        "CUDA_VISIBLE_DEVICES": "0",
    }

    cmd = [
        sys.executable, "-m", "train.pipeline",
        "--config", "config/train_config_casia_imd.yaml",
        "--run-train",
        "--gpus", "0",
    ]

    return run_command(cmd, PROJECT_ROOT, env, "Train LoRA") == 0


def run_inference(exp: Dict[str, str]) -> bool:
    """Run inference for a single experiment."""
    print(f"\n--- Running experiment: {exp['name']} ---")
    print(f"Description: {exp['description']}")

    env = {
        "HF_HOME": str(PROJECT_ROOT / "weights" / "hf_cache"),
        "CUDA_VISIBLE_DEVICES": "0",
    }

    cmd = [
        sys.executable, "-m", "eval.infer.runner",
        "--config", exp["config"],
    ]

    if exp["model_adapter"]:
        cmd.extend(["--model-path", exp["model_adapter"]])
        cmd.extend(["--model-base", exp["model_base"]])

    return run_command(cmd, PROJECT_ROOT, env, f"Inference: {exp['name']}") == 0


def evaluate_results(exp: Dict[str, str]) -> Dict[str, float]:
    """Evaluate results for an experiment."""
    print(f"\n--- Evaluating experiment: {exp['name']} ---")

    config_path = PROJECT_ROOT / exp["config"]
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f) if config_path.suffix == ".json" else __import__("yaml").safe_load(f)

    results_dir = Path(cfg.get("paths", {}).get("results_dir", "logs")) / "results"

    if not results_dir.exists():
        print(f"Results directory not found: {results_dir}")
        return {}

    result_files = sorted(results_dir.glob("*_result.json"))
    if not result_files:
        print(f"No result files found in: {results_dir}")
        return {}

    cmd = [
        sys.executable, "-m", "eval.tools.evaluate_results",
        *[str(f) for f in result_files],
        "--output", str(results_dir / "metrics.json"),
    ]

    env = {"HF_HOME": str(PROJECT_ROOT / "weights" / "hf_cache")}
    run_command(cmd, PROJECT_ROOT, env, f"Evaluate: {exp['name']}")

    metrics_path = results_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all ITD experiments")
    ap.add_argument("--skip-prepare", action="store_true", help="Skip dataset preparation")
    ap.add_argument("--skip-experts", action="store_true", help="Skip expert training")
    ap.add_argument("--skip-training", action="store_true", help="Skip LoRA training")
    ap.add_argument("--experiments", nargs="+", default=None, help="Run only specific experiments")
    args = ap.parse_args()

    print("="*70)
    print("ITD Full Experiment Pipeline")
    print("="*70)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset roots: {DATASET_ROOTS}")
    print("="*70)

    # Step 1: Prepare datasets
    if not args.skip_prepare:
        prepare_datasets()

    # Step 2: Train experts (needed by experiments 2 and 4)
    needs_experts = any(e["needs_experts"] for e in EXPERIMENTS)
    if needs_experts and not args.skip_experts:
        train_experts()

    # Step 3: Train LoRA (needed by experiments 3 and 4)
    needs_training = any(e["needs_training"] for e in EXPERIMENTS)
    if needs_training and not args.skip_training:
        train_finetune()

    # Step 4: Run all experiments
    selected_experiments = EXPERIMENTS
    if args.experiments:
        selected_experiments = [e for e in EXPERIMENTS if e["name"] in args.experiments]

    all_results: Dict[str, Dict[str, float]] = {}
    for exp in selected_experiments:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: {exp['name']}")
        print(f"DESCRIPTION: {exp['description']}")
        print('='*70)

        run_inference(exp)
        metrics = evaluate_results(exp)
        all_results[exp["name"]] = metrics

        if metrics:
            print(f"\nResults for {exp['name']}:")
            for key, value in metrics.items():
                if isinstance(value, dict):
                    print(f"  {key}:")
                    for k, v in value.items():
                        print(f"    {k}: {v:.4f}")
                else:
                    print(f"  {key}: {value}")

    # Step 5: Generate summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)

    summary = {
        "experiments": EXPERIMENTS,
        "dataset_roots": DATASET_ROOTS,
        "results": all_results,
    }

    summary_path = PROJECT_ROOT / "logs" / "experiment_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSummary saved to: {summary_path}")

    # Print comparison table
    print("\nComparison Table:")
    print("-" * 80)
    print(f"{'Experiment':<30} {'AUC':>8} {'Accuracy':>10} {'EER':>8} {'AP':>8}")
    print("-" * 80)
    for exp in EXPERIMENTS:
        metrics = all_results.get(exp["name"], {})
        overall = metrics.get("overall", {})
        auc = overall.get("AUC", "N/A")
        acc = overall.get("Accuracy", "N/A")
        eer = overall.get("EER", "N/A")
        ap = overall.get("AP", "N/A")
        if isinstance(auc, float):
            print(f"{exp['name']:<30} {auc:>8.4f} {acc:>10.4f} {eer:>8.4f} {ap:>8.4f}")
        else:
            print(f"{exp['name']:<30} {auc:>8} {acc:>10} {eer:>8} {ap:>8}")
    print("-" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())