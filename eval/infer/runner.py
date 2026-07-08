"""Inference runner for ITD.

This script loads a trained LoRA adapter and runs inference on one or more
test datasets. It injects expert scores into the prompts and outputs a JSON file
per dataset. After inference completes, it automatically computes detection
metrics (AUC, Accuracy, EER, AP) and saves them to the output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from utils.paths import add_project_root_to_path, ensure_core_dirs, PROJECT_ROOT
from utils.model_scoring import ExpertSpec, ExpertScore, compute_all_scores, resolve_abs_paths
from utils.annotation_utils import build_multi_expert_prompt
from utils.lora_inference import infer_batch_with_scores
from utils.evaluation import compute_detection_metrics, _infer_label_from_path, _infer_label_from_file_name

add_project_root_to_path()
ensure_core_dirs()

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "infer_config.yaml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _coerce_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _load_dataset_json(path: str) -> Tuple[Optional[str], List[str]]:
    """Load a dataset JSON and return (root, image_paths)."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    root: Optional[str] = None
    rels: List[str] = []

    if isinstance(payload, dict) and isinstance(payload.get("images"), list):
        root = payload.get("Description") or payload.get("description")
        for it in payload["images"]:
            if isinstance(it, dict):
                p = it.get("image_path") or it.get("path") or it.get("image")
                if isinstance(p, str):
                    rels.append(p)
    elif isinstance(payload, list):
        for it in payload:
            if isinstance(it, dict):
                p = it.get("image") or it.get("image_path") or it.get("path")
                if isinstance(p, str):
                    rels.append(p)
    else:
        raise ValueError(f"Unsupported dataset format in {path}")

    return root, rels


def _build_expert_specs(weak_supplies_cfg: List[Dict[str, Any]]) -> List[ExpertSpec]:
    specs: List[ExpertSpec] = []
    for cfg in weak_supplies_cfg:
        provider = (cfg.get("provider") or "").strip().lower()
        alias = cfg.get("alias") or provider.title()
        kwargs = dict(cfg)
        kwargs.pop("provider", None)
        kwargs.pop("alias", None)
        kwargs.pop("thresholds", None)
        kwargs.pop("supportive_notes", None)
        specs.append(ExpertSpec(provider=provider, alias=alias, kwargs=kwargs))
    return specs


def _build_scored_items(
    dataset_path: Path,
    weak_supplies_cfg: List[Dict[str, Any]],
    *,
    image_root_prefix: Optional[str] = None,
    max_items: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build conversation items with expert scores injected into prompts.

    Only computes expert scores for the requested number of images to avoid
    wasting time on items that will be discarded later.
    """
    root, rels = _load_dataset_json(str(dataset_path))
    if root and image_root_prefix is None:
        image_root_prefix = root

    abs_paths = resolve_abs_paths(rels, root_prefix=image_root_prefix)
    if max_items is not None:
        abs_paths = abs_paths[:max_items]

    specs = _build_expert_specs(weak_supplies_cfg)
    score_map = compute_all_scores(specs, abs_paths) if specs else {}

    items: List[Dict[str, Any]] = []
    for idx, abs_path in enumerate(abs_paths, start=1):
        pairs = []
        for es in score_map.get(abs_path, []):
            pairs.append((es.alias, es.score))
        if pairs:
            human_text = build_multi_expert_prompt(pairs)
        else:
            human_text = (
                "<image>\n"
                "You are an image forensic expert. "
                "Classify the image as authentic or tampered. "
                "First answer with exactly one word: Authentic or Tampered. "
                "Then provide a brief explanation."
            )
        items.append({
            "id": str(idx),
            "image": abs_path,
            "conversations": [
                {"from": "human", "value": human_text},
                {"from": "gpt", "value": ""},
            ],
        })

    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="ITD inference runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to infer_config.yaml")
    ap.add_argument("--model-path", default=None, help="Path to LoRA adapter or fine-tuned model")
    ap.add_argument("--model-base", default=None, help="Path to base LLaVA model")
    ap.add_argument("--inputs", nargs="+", default=None, help="Test dataset JSON files")
    ap.add_argument("--output-dir", type=Path, default=None, help="Directory to write result JSONs")
    ap.add_argument("--experts", default=None, help="Comma-separated expert names to enable (default: all)")
    ap.add_argument("--max-items", type=int, default=None, help="Maximum items per test dataset")
    args = ap.parse_args()

    cfg = _load_yaml(args.config)
    paths_cfg = cfg.get("paths", {})
    output_dir = args.output_dir or _coerce_path(paths_cfg.get("results_dir", "logs")) / "eval" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_base = args.model_base or cfg.get("model", {}).get("base", "weights/base/llava-v1.5-7b")
    model_path = args.model_path or cfg.get("model", {}).get("adapter", "")
    if not model_path:
        # Zero-shot evaluation: no LoRA adapter is provided, load the base model directly.
        model_path = model_base
        model_base = None
        print(f"[Infer] No adapter specified; using base model for zero-shot inference: {model_path}")

    infer_cfg = cfg.get("infer", {})
    temperature = float(infer_cfg.get("temperature", 0.2))
    top_p = float(infer_cfg.get("top_p", 1.0))
    num_beams = int(infer_cfg.get("num_beams", 1))
    max_new_tokens = int(infer_cfg.get("max_new_tokens", 512))
    score_mode = str(infer_cfg.get("score_mode", "auto"))
    score_temperature = float(infer_cfg.get("score_temperature", 2.0))
    use_entropy_penalty = bool(infer_cfg.get("use_entropy_penalty", True))
    verbose = bool(infer_cfg.get("verbose", False))


    weak_supplies_cfg = cfg.get("weak_supplies", [])
    if args.experts:
        enabled = {e.strip().lower() for e in args.experts.split(",") if e.strip()}
        weak_supplies_cfg = [
            c for c in weak_supplies_cfg
            if (c.get("provider") or "").lower() in enabled or (c.get("alias") or "").lower() in enabled
        ]

    test_inputs = args.inputs or infer_cfg.get("inputs", [])
    if not test_inputs:
        raise SystemExit("No test inputs specified. Use --inputs or set infer.inputs in config.")

    results_summary = []
    for input_path in test_inputs:
        input_path = _coerce_path(input_path)
        if not input_path.exists():
            print(f"[WARN] Test input not found: {input_path}")
            continue

        name = input_path.stem
        out_path = output_dir / f"{name}_result.json"

        print(f"[Infer] Processing {input_path}")
        items = _build_scored_items(input_path, weak_supplies_cfg, max_items=args.max_items)

        answered = infer_batch_with_scores(
            items,
            model_path=str(model_path),
            model_base=str(model_base),
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            score_mode=score_mode,
            score_temperature=score_temperature,
            use_entropy_penalty=use_entropy_penalty,
            verbose=verbose,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(answered, f, ensure_ascii=False, indent=2)

        print(f"[Infer] Results written to: {out_path}")
        results_summary.append(str(out_path))

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": results_summary}, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print("[Infer] Computing detection metrics...")
    print(f"{'='*60}")

    all_labels: List[int] = []
    all_scores: List[float] = []
    per_dataset_metrics: Dict[str, Dict[str, float]] = {}

    for result_file in results_summary:
        result_path = Path(result_file)
        dataset_name = result_path.stem.replace("_result", "")
        
        with open(result_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        labels: List[int] = []
        scores: List[float] = []
        file_label = _infer_label_from_file_name(dataset_name)
        
        for item in data:
            if not isinstance(item, dict):
                continue
            image_path = item.get("image", "")
            fake_score = item.get("fake_score", 0.5)
            if fake_score is None:
                fake_score = 0.5
            
            label = _infer_label_from_path(image_path)
            if label is None and file_label is not None:
                label = file_label
            if label is not None:
                labels.append(int(label))
                scores.append(float(fake_score))
                all_labels.append(int(label))
                all_scores.append(float(fake_score))
        
        if labels:
            metrics = compute_detection_metrics(labels, scores)
            per_dataset_metrics[dataset_name] = metrics
            print(f"  {dataset_name}: AUC={metrics['AUC']:.4f}, Accuracy={metrics['Accuracy']:.4f}, EER={metrics['EER']:.4f}, AP={metrics['AP']:.4f}")
        else:
            per_dataset_metrics[dataset_name] = {"AUC": 0.0, "Accuracy": 0.0, "EER": 0.5, "AP": 0.0}
            print(f"  {dataset_name}: No valid labels found")

    overall_metrics = compute_detection_metrics(all_labels, all_scores) if all_labels else {"AUC": 0.0, "Accuracy": 0.0, "EER": 0.5, "AP": 0.0}
    per_dataset_metrics["overall"] = overall_metrics

    print(f"\n  Overall: AUC={overall_metrics['AUC']:.4f}, Accuracy={overall_metrics['Accuracy']:.4f}, EER={overall_metrics['EER']:.4f}, AP={overall_metrics['AP']:.4f}")

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(per_dataset_metrics, f, ensure_ascii=False, indent=2)
    
    print(f"\n[Infer] Metrics saved to: {metrics_path}")
    print(f"[Infer] All inference done. Summary: {summary_path}")


if __name__ == "__main__":
    main()
