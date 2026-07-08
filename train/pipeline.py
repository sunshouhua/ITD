"""Unified training pipeline for ITD.

Stages:
  1. Build explainable VQA training dataset (SFS + WFS).
  2. Merge per-label datasets into a single training JSON.
  3. Launch LLaVA LoRA fine-tuning.

This script is the main entry point for `./train.sh --run-train`.

For servers with domestic China network access, sets appropriate environment
variables to use hf-mirror.com and local model paths.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from utils.paths import (
    add_project_root_to_path,
    ensure_core_dirs,
    PROJECT_ROOT,
    DATASETS_ROOT,
    PROMPTS_ROOT,
    WEIGHTS_ROOT,
    HF_CACHE_ROOT,
)
from utils.annotation_utils import build_binary_question

# Set environment variables for domestic China network access
# This ensures HuggingFace doesn't try to reach the original hf.co endpoints
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("HF_HOME", str(HF_CACHE_ROOT))

add_project_root_to_path()
ensure_core_dirs()

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "train_config.yaml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _coerce_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _resolve_data_entry(entry: str, data_root: Path) -> Path:
    path = Path(entry).expanduser()
    if path.is_absolute():
        return path
    return (data_root / path).resolve()


def _build_dataset(
    cfg: Dict[str, Any],
    output_dir: Path,
    use_scores: bool,
) -> List[Path]:
    """Build per-label VQA datasets using train.tools.build_dataset."""
    from train.tools import build_dataset as bd

    annotations_cfg = cfg.get("annotations", {})
    data_dir = _coerce_path(cfg.get("paths", {}).get("data_dir", "datasets/raw"))
    prompt_file = annotations_cfg.get("prompt_file", "datasets/prompts/tampering_prompts.json")
    prompt_template = bd.load_prompt_template(str(_coerce_path(prompt_file)))
    weak_supplies_cfg = cfg.get("weak_supplies", [])

    real_files = annotations_cfg.get("real_files", [])
    fake_files = annotations_cfg.get("fake_files", [])

    output_dir.mkdir(parents=True, exist_ok=True)

    built_files: List[Path] = []
    for name in real_files:
        in_path = _resolve_data_entry(name, data_dir)
        out_path = output_dir / f"{in_path.stem}_annotations.json"
        bd.build_dataset(
            str(in_path),
            str(out_path),
            "authentic",
            prompt_template,
            weak_supplies_cfg,
            use_scores=use_scores,
        )
        built_files.append(out_path)

    for name in fake_files:
        in_path = _resolve_data_entry(name, data_dir)
        out_path = output_dir / f"{in_path.stem}_annotations.json"
        bd.build_dataset(
            str(in_path),
            str(out_path),
            "tampered",
            prompt_template,
            weak_supplies_cfg,
            use_scores=use_scores,
        )
        built_files.append(out_path)

    return built_files


def _merge_datasets(built_files: List[Path], merged_path: Path) -> Path:
    from train.tools import build_dataset as bd

    return Path(bd.merge_datasets([str(p) for p in built_files], str(merged_path)))


def _build_training_command(
    cfg: Dict[str, Any],
    dataset_path: str,
    output_dir: Path,
    gpus: str,
    deepspeed_config: Optional[str],
) -> List[str]:
    """Construct the LLaVA training command."""
    tr = cfg.get("training", {})
    base_model = cfg.get("model", {}).get("base", "weights/base/llava-v1.5-7b")
    vision_tower = tr.get("vision_tower", "weights/base/clip-vit-large-patch14-336")

    base_cmd = [
        "deepspeed",
        "--master_port", "29000",
        "--include", f"localhost:{gpus}",
        str(Path(__file__).with_name("model_train.py")),
        "--lora_enable", "True",
        "--lora_r", str(tr.get("lora_r", 16)),
        "--lora_alpha", str(tr.get("lora_alpha", 32)),
        "--mm_projector_lr", str(tr.get("mm_projector_lr", 2e-5)),
        "--model_name_or_path", base_model,
        "--version", "v1",
        "--data_path", dataset_path,
        "--image_folder", "",
        "--vision_tower", vision_tower,
        "--mm_projector_type", str(tr.get("mm_projector_type", "mlp2x_gelu")),
        "--mm_vision_select_layer", str(tr.get("mm_vision_select_layer", -2)),
        "--mm_use_im_start_end", str(tr.get("mm_use_im_start_end", False)),
        "--mm_use_im_patch_token", str(tr.get("mm_use_im_patch_token", False)),
        "--image_aspect_ratio", str(tr.get("image_aspect_ratio", "pad")),
        "--group_by_modality_length", str(tr.get("group_by_modality_length", True)),
        "--output_dir", str(output_dir),
        "--bf16", str(tr.get("bf16", True)),
        "--tf32", str(tr.get("tf32", True)),
        "--gradient_checkpointing", str(tr.get("gradient_checkpointing", False)),
        "--ddp_find_unused_parameters", str(tr.get("ddp_find_unused_parameters", False)),
        "--num_train_epochs", str(tr.get("num_train_epochs", 3)),
        "--per_device_train_batch_size", str(tr.get("per_device_train_batch_size", 2)),
        "--per_device_eval_batch_size", str(tr.get("per_device_eval_batch_size", 2)),
        "--gradient_accumulation_steps", str(tr.get("gradient_accumulation_steps", 1)),
        "--evaluation_strategy", "no",
        "--save_strategy", "no",
        "--save_total_limit", "1",
        "--learning_rate", str(tr.get("learning_rate", 2e-4)),
        "--weight_decay", str(tr.get("weight_decay", 0.0)),
        "--warmup_ratio", str(tr.get("warmup_ratio", 0.03)),
        "--lr_scheduler_type", str(tr.get("lr_scheduler_type", "cosine")),
        "--logging_steps", str(tr.get("logging_steps", 10)),
        "--model_max_length", str(tr.get("model_max_length", 2048)),
        "--dataloader_num_workers", str(tr.get("dataloader_num_workers", 4)),
        "--lazy_preprocess", "True",
        "--report_to", str(tr.get("report_to", "none")),
    ]

    if deepspeed_config:
        base_cmd += ["--deepspeed", deepspeed_config]

    return base_cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="ITD training pipeline")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to train_config.yaml")
    ap.add_argument("--run-train", action="store_true", help="Launch LLaVA LoRA training")
    ap.add_argument("--skip-build", action="store_true", help="Skip dataset building and use existing annotations")
    ap.add_argument("--train-json", type=Path, default=None, help="Override training JSON path")
    ap.add_argument("--output-dir", type=Path, default=None, help="Override LoRA output directory")
    ap.add_argument("--gpus", default=None, help="Comma-separated GPU ids")
    ap.add_argument("--deepspeed-config", default=None, help="Path to DeepSpeed config JSON")
    ap.add_argument("--no-scores", action="store_true", help="Disable expert scores in training prompts")
    args = ap.parse_args()

    cfg = _load_yaml(args.config)
    paths_cfg = cfg.get("paths", {})
    results_dir = _coerce_path(paths_cfg.get("results_dir", "logs"))
    datasets_dir = results_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    tr_cfg = cfg.get("training", {})
    use_scores = not args.no_scores and bool(tr_cfg.get("train_with_scores", True))

    # 1. Build dataset
    if not args.skip_build:
        built_files = _build_dataset(cfg, datasets_dir, use_scores=use_scores)
        merged_path = datasets_dir / "train_merged.json"
        _merge_datasets(built_files, merged_path)
    else:
        merged_path = args.train_json or (datasets_dir / "train_merged.json")

    if not merged_path.exists():
        raise SystemExit(f"Training dataset not found: {merged_path}")

    print(f"[Pipeline] Training dataset ready: {merged_path}")

    # 2. Launch training
    if not args.run_train:
        print("[Pipeline] Dataset prepared. Use --run-train to launch LLaVA LoRA training.")
        return

    output_dir = args.output_dir or _coerce_path(tr_cfg.get("output_dir", "logs/ckpt/itd-lora"))
    output_dir.mkdir(parents=True, exist_ok=True)

    gpus = args.gpus or tr_cfg.get("gpus", "0")
    deepspeed_config = args.deepspeed_config if hasattr(args, "deepspeed_config") else tr_cfg.get("deepspeed_config")

    cmd = _build_training_command(
        cfg,
        str(merged_path),
        output_dir,
        gpus,
        deepspeed_config,
    )

    print("[Pipeline] Launching training:")
    print(" ".join(cmd))

    env = os.environ.copy()
    env["HF_HOME"] = str(_coerce_path(paths_cfg.get("hf_cache_dir", "weights/hf_cache")))

    subprocess.run(cmd, env=env, check=True)

    print(f"[Pipeline] Training complete. LoRA adapter saved to: {output_dir}")


if __name__ == "__main__":
    main()
