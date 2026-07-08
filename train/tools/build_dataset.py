"""Build explainable VQA training datasets for ITD.

This module implements:
- MFA (Model Feature Assessment): predefined question ranking, optionally via LLM.
- SFS (Strong Feature Strengthening): generate rule-based explanations using prompt templates.
- WFS (Weak Feature Supplementing): inject expert scores into the human prompt and add
  supportive notes to the GPT response based on thresholds.


It is designed to work without any OpenAI API key by default.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from utils.paths import add_project_root_to_path, DATASETS_ROOT, PROMPTS_ROOT, ensure_core_dirs
from utils.model_scoring import ExpertSpec, ExpertScore, compute_all_scores, resolve_abs_paths
from utils.annotation_utils import (
    build_binary_question,
    compose_labeled_response,
    build_multi_expert_prompt,
    format_question_with_single_expert,
)

add_project_root_to_path()
ensure_core_dirs()


def load_prompt_template(path: str) -> Dict[str, Any]:
    """Load the JSON prompt template file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset_json(path: str) -> Tuple[Optional[str], List[str]]:
    """Load a dataset JSON and return (root_description, image_paths).

    Supports two formats:
      1. {"Description": "/path/to/root", "images": [{"image_path": "rel"}, ...]}
      2. [ {"image": "/abs/path"}, ... ]
    """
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


def generate_explanation(
    label: str,
    prompt_template: Dict[str, Any],
    expert_scores: Optional[Dict[str, float]] = None,
) -> str:
    """Generate a rule-based explanation for an image.

    Args:
        label: 'authentic' or 'tampered'.
        prompt_template: Loaded prompt template dict.
        expert_scores: Optional expert scores to guide explanation selection.

    Returns:
        An explanation string without the leading verdict prefix.
    """
    norm_label = "authentic" if label.lower() in {"authentic", "real", "au"} else "tampered"
    templates = prompt_template.get("prompt_templates", {}).get(norm_label, [])
    if not templates:
        return ""

    # If expert scores are available, pick the template that best matches the strongest signal
    if expert_scores and norm_label == "tampered":
        valid_scores = {k: v for k, v in expert_scores.items() if v is not None}
        if valid_scores:
            strongest = max(valid_scores, key=valid_scores.get)
            feature_map = {
                "noise": "noise inconsistency / source mismatch",
                "jpeg": "JPEG compression artifacts",
                "edge_boundary": "edge discontinuities",
            }

            cue = feature_map.get(strongest.lower(), "visual inconsistencies")
            return f"This image shows obvious {cue}, which is a common sign of tampering."



    # Otherwise pick a random template for diversity
    return random.choice(templates)


def run_mfa(
    prompt_template: Dict[str, Any],
    image_paths: List[str],
    labels: List[str],
    *,
    use_llm: bool = False,
) -> List[str]:
    """Run Model Feature Assessment and return the ranked strong features.

    By default, this uses the predefined strong features from the prompt template.
    If use_llm is True, it falls back to a simulated LLM evaluation (no API key needed).

    Args:
        prompt_template: Prompt template dict containing strong_features.
        image_paths: List of image paths.
        labels: List of labels (authentic/tampered).
        use_llm: Whether to use LLM-based assessment (default False for no API).

    Returns:
        List of strong feature strings ranked by assumed importance.
    """
    strong_features = prompt_template.get("strong_features", {})
    tampered_features = strong_features.get("tampered", [])
    authentic_features = strong_features.get("authentic", [])

    if not use_llm:
        # Return a balanced list of strong features for both classes
        combined = []
        for a, t in zip(authentic_features, tampered_features):
            combined.append(a)
            combined.append(t)
        # Append remaining features
        combined.extend(authentic_features[len(tampered_features):])
        combined.extend(tampered_features[len(authentic_features):])
        return combined

    # Simulated LLM-based assessment: count how often each feature is likely discriminative
    # In a real implementation, this would call an LLM to answer each MFA question.
    feature_scores = {}
    for feature in tampered_features + authentic_features:
        feature_scores[feature] = 0.5

    # Heuristic: tampered images should activate tampered features more
    for label in labels:
        if label.lower() in {"tampered", "fake", "tp"}:
            for f in tampered_features:
                feature_scores[f] = feature_scores.get(f, 0.0) + 0.1
        else:
            for f in authentic_features:
                feature_scores[f] = feature_scores.get(f, 0.0) + 0.1

    ranked = sorted(feature_scores.keys(), key=lambda x: feature_scores[x], reverse=True)
    return ranked


def build_expert_specs(
    weak_supplies_cfg: List[Dict[str, Any]],
) -> List[ExpertSpec]:
    """Build ExpertSpec list from config weak_supplies entries."""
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


def compute_expert_scores(
    image_paths: List[str],
    weak_supplies_cfg: List[Dict[str, Any]],
) -> Dict[str, List[ExpertScore]]:
    """Compute all expert scores for the given images."""
    specs = build_expert_specs(weak_supplies_cfg)
    return compute_all_scores(specs, image_paths)



def build_dataset(
    input_file: str,
    output_file: str,
    label: str,
    prompt_template: Dict[str, Any],
    weak_supplies_cfg: List[Dict[str, Any]],
    *,
    use_scores: bool = True,
    use_mfa: bool = False,
    image_root_prefix: Optional[str] = None,
) -> str:
    """Build a single VQA dataset from an input image list.

    Args:
        input_file: Path to the input dataset JSON.
        output_file: Path to write the output VQA JSON.
        label: 'authentic' or 'tampered' for all images in this file.
        prompt_template: Loaded prompt template.
        weak_supplies_cfg: List of weak supply configs.
        use_scores: Whether to inject expert scores into prompts.
        use_mfa: Whether to run MFA (default False, uses predefined features).
        image_root_prefix: Optional prefix for relative image paths.

    Returns:
        Absolute path to the output file.
    """
    root, rels = load_dataset_json(input_file)
    if root and image_root_prefix is None:
        image_root_prefix = root

    abs_paths = resolve_abs_paths(rels, root_prefix=image_root_prefix)

    # Run MFA to get strong features (currently not used for individual selection,
    # but kept for future extension and to align with the X2-DFD framework)
    labels = [label] * len(abs_paths)
    strong_features = run_mfa(prompt_template, abs_paths, labels, use_llm=use_mfa)
    _ = strong_features  # Future: use to select explanation templates

    # Compute expert scores if needed
    score_map: Dict[str, List[ExpertScore]] = {}
    if use_scores and weak_supplies_cfg:
        score_map = compute_expert_scores(abs_paths, weak_supplies_cfg)

    items: List[Dict[str, Any]] = []
    for idx, abs_path in enumerate(abs_paths, start=1):
        # Build expert score dict for explanation selection
        expert_scores: Dict[str, float] = {}
        if use_scores and abs_path in score_map:
            for es in score_map[abs_path]:
                if es.score is not None:
                    expert_scores[es.alias] = es.score

        # Generate explanation
        explanation = generate_explanation(label, prompt_template, expert_scores)
        gpt_value = compose_labeled_response(label, explanation)

        # Build human prompt with expert scores

        if use_scores and score_map:
            expert_pairs = []
            for es in score_map[abs_path]:
                expert_pairs.append((es.alias, es.score))
            human_text = build_multi_expert_prompt(expert_pairs)

            # Add supportive notes based on thresholds
            supporters: List[str] = []
            for es, cfg in zip(score_map[abs_path], weak_supplies_cfg):
                if es.score is None:
                    continue
                thr = cfg.get("thresholds", {}) or {}
                lo = float(thr.get("lo", 0.3)) if isinstance(thr, dict) else 0.3
                hi = float(thr.get("hi", 0.7)) if isinstance(thr, dict) else 0.7
                if label.lower() in {"authentic", "real", "au"} and es.score <= lo:
                    supporters.append(es.alias)
                elif label.lower() in {"tampered", "fake", "tp"} and es.score >= hi:
                    supporters.append(es.alias)

            if supporters:
                names = [s.strip().lower() for s in supporters]
                if len(names) == 1:
                    conj = names[0]
                elif len(names) == 2:
                    conj = f"{names[0]} and {names[1]}"
                else:
                    conj = ", ".join(names[:-1]) + f", and {names[-1]}"
                if label.lower() in {"tampered", "fake", "tp"}:
                    gpt_value = f"{gpt_value} Additionally, the image shows obvious {conj} artifacts supporting tampering."
                else:
                    gpt_value = f"{gpt_value} Additionally, the image shows very few {conj} artifacts supporting authenticity."
        else:
            human_text = f"<image>\n{build_binary_question()}"

        items.append({
            "id": str(idx),
            "image": abs_path,
            "conversations": [
                {"from": "human", "value": human_text},
                {"from": "gpt", "value": gpt_value},
            ],
        })

    # Shuffle to avoid ordering bias
    random.shuffle(items)
    for i, it in enumerate(items, start=1):
        it["id"] = str(i)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    return os.path.abspath(output_file)


def merge_datasets(
    dataset_files: List[str],
    output_file: str,
    *,
    shuffle: bool = True,
) -> str:
    """Merge multiple VQA JSON files into a single training file."""
    merged: List[Dict[str, Any]] = []
    for path in dataset_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            merged.extend(data)

    if shuffle:
        random.shuffle(merged)

    for i, it in enumerate(merged, start=1):
        it["id"] = str(i)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    return os.path.abspath(output_file)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ITD explainable training dataset")
    ap.add_argument("--config", required=True, help="Path to train_config.yaml")
    ap.add_argument("--output-dir", default="logs/datasets", help="Where to write VQA JSONs")
    ap.add_argument("--use-scores", action="store_true", help="Inject expert scores into prompts")
    ap.add_argument("--use-mfa", action="store_true", help="Run MFA (default: use predefined features)")
    ap.add_argument("--merge-only", nargs="+", help="Merge existing VQA JSON files")
    ap.add_argument("--output", default="logs/datasets/train_merged.json", help="Merged output path")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.merge_only:
        out = merge_datasets(args.merge_only, args.output)
        print(f"Merged dataset written to: {out}")
        return

    annotations_cfg = cfg.get("annotations", {})
    prompt_file = annotations_cfg.get("prompt_file", "datasets/prompts/tampering_prompts.json")
    prompt_template = load_prompt_template(prompt_file)

    data_dir = cfg.get("paths", {}).get("data_dir", "datasets/raw")
    weak_supplies_cfg = cfg.get("weak_supplies", [])

    real_files = annotations_cfg.get("real_files", [])
    fake_files = annotations_cfg.get("fake_files", [])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    built_files: List[str] = []
    for name in real_files:
        in_path = Path(data_dir) / name
        out_path = output_dir / f"{Path(name).stem}_annotations.json"
        built = build_dataset(
            str(in_path),
            str(out_path),
            "authentic",
            prompt_template,
            weak_supplies_cfg,
            use_scores=args.use_scores,
            use_mfa=args.use_mfa,
        )
        built_files.append(built)
        print(f"Built: {built}")

    for name in fake_files:
        in_path = Path(data_dir) / name
        out_path = output_dir / f"{Path(name).stem}_annotations.json"
        built = build_dataset(
            str(in_path),
            str(out_path),
            "tampered",
            prompt_template,
            weak_supplies_cfg,
            use_scores=args.use_scores,
            use_mfa=args.use_mfa,
        )
        built_files.append(built)
        print(f"Built: {built}")

    merged = merge_datasets(built_files, args.output)
    print(f"Merged training dataset written to: {merged}")


if __name__ == "__main__":
    main()
