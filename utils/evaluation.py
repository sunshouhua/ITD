"""Evaluation utilities for ITD.

Provides metrics for both tampering detection performance and explanation quality.
Detection metrics: AUC, Accuracy, EER, AP.
Explanation metrics (optional): BLEU, ROUGE-L, METEOR, CIDEr, SPICE.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import json
from pathlib import Path
import numpy as np


def _parse_pred_label(answer: str) -> str:
    """Parse the predicted label from a generated answer."""
    text = (answer or "").lower()
    if "tampered" in text or "fake" in text or "forged" in text or "manipulated" in text:
        return "tampered"
    return "authentic"


def _infer_label_from_path(image_path: str) -> Optional[int]:
    """Infer binary label (0=authentic, 1=tampered) from the image path.

    Uses exact directory / filename-prefix heuristics first, then falls back to
    substring matching. This avoids misclassifying paths where "au" or "tp"
    happen to appear inside unrelated words.
    """
    if not image_path:
        return None

    p = Path(image_path)
    name = p.name.lower()
    stem = p.stem.lower()
    parts = {part.lower() for part in p.parts}
    lower = image_path.lower()

    # IMD2020-style naming:
    #   *_orig.jpg  -> authentic
    #   *_0.jpg     -> tampered
    #   *_0_mask.*  -> localization mask, should not be evaluated
    if "imd2020" in lower or "imdd" in lower:
        if stem.endswith("_orig"):
            return 0
        if stem.endswith("_0"):
            return 1
        return None

    # Filename prefix checks
    if name.startswith(("au_", "authentic_", "real_")) or name.startswith("au."):
        return 0
    if name.startswith(("tp_", "tampered_", "fake_", "forged_")):
        return 1

    # Exact directory-name checks
    if parts & {"au", "authentic", "real"}:
        return 0
    if parts & {"tp", "tampered", "fake", "forged"}:
        return 1

    # Final substring fallback, restricted to common delimited forms
    if any(k in lower for k in ["/au/", "authentic", "/real/"]):
        return 0
    if any(k in lower for k in ["/tp/", "tampered", "/fake/", "forged"]):
        return 1

    return None




def _infer_label_from_file_name(name: str) -> Optional[int]:
    """Infer label from a result/source file name (e.g. NC2016_Au -> 0)."""
    lower = (name or "").lower().replace("_result", "")
    if lower.endswith(("_au", "_authentic", "_real")):
        return 0
    if lower.endswith(("_tp", "_tampered", "_fake", "_forged")):
        return 1
    return None


def compute_detection_metrics(
    labels: List[int], scores: List[float]
) -> Dict[str, float]:

    """Compute detection metrics given binary labels and tampered scores.

    Args:
        labels: 0 for authentic, 1 for tampered.
        scores: P(tampered) scores in [0, 1].

    Returns:
        Dict with AUC, Accuracy, EER, AP.
    """
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        accuracy_score,
    )

    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float32)

    if len(labels) == 0 or len(scores) == 0:
        return {"AUC": 0.0, "Accuracy": 0.0, "EER": 0.5, "AP": 0.0}

    # AUC
    try:
        auc = float(roc_auc_score(labels, scores))
    except Exception:
        auc = 0.5

    # AP
    try:
        ap = float(average_precision_score(labels, scores))
    except Exception:
        ap = 0.0

    # Accuracy at best threshold (0.5)
    preds = (scores >= 0.5).astype(np.int32)
    acc = float(accuracy_score(labels, preds))

    # EER
    eer = _compute_eer(labels, scores)

    return {"AUC": auc, "Accuracy": acc, "EER": eer, "AP": ap}


def _compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute Equal Error Rate from label-score pairs.

    Returns 0.5 (chance level) when labels contain only one class or when
    sklearn cannot produce a valid ROC curve.
    """
    from sklearn.metrics import roc_curve

    labels = np.asarray(labels)
    scores = np.asarray(scores)

    if len(np.unique(labels)) < 2:
        return 0.5

    try:
        fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    except Exception:
        return 0.5

    fnr = 1 - tpr
    diff = np.abs(fpr - fnr)
    if np.all(np.isnan(diff)) or diff.size == 0:
        return 0.5

    idx = int(np.nanargmin(diff))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer


def evaluate_json_results(
    result_path: str,
    label_map: Optional[Dict[str, int]] = None,
    default_label: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate a result JSON produced by inference.

    Args:
        result_path: Path to the JSON file containing inference results.
        label_map: Optional mapping from dataset name -> label (0/1).
                   If not provided, labels are inferred from file names
                   (authentic/real/Au -> 0, tampered/fake/Tp -> 1).
        default_label: Fallback label to use when the image path itself does not
            contain a class indicator (e.g. for NC2016 probe images).

    Returns:
        Detection metrics dict.
    """

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle both a plain list of result items and a dict wrapper (e.g. summary.json).
    if isinstance(data, dict):
        data = data.get("results", [])
        if data and isinstance(data[0], str):
            # summary.json contains a list of file paths, not result items.
            return {"AUC": 0.0, "Accuracy": 0.0, "EER": 0.5, "AP": 0.0}

    labels = []
    scores = []
    for item in data:
        if not isinstance(item, dict):
            continue
        image_path = item.get("image", "")
        fake_score = item.get("fake_score", 0.5)
        if fake_score is None:
            fake_score = 0.5

        # Determine label from label_map or file path heuristics
        if label_map is not None:
            label = label_map.get(image_path, None)
            if label is None:
                label = label_map.get(str(item.get("id", "")), None)
        else:
            label = _infer_label_from_path(image_path)

        if label is None and default_label is not None:
            label = default_label

        if label is not None:
            labels.append(int(label))
            scores.append(float(fake_score))


    return compute_detection_metrics(labels, scores)



def evaluate_explanation(
    predictions: List[str], references: List[str]
) -> Dict[str, float]:
    """Compute text-similarity based explanation metrics.

    Requires nltk and pycocoevalcap (or pycocotools) for full metrics.
    If not available, returns empty dict.
    """
    metrics: Dict[str, float] = {}

    try:
        from rouge import Rouge

        rouge = Rouge()
        scores = rouge.get_scores(predictions, references, avg=True)
        metrics["ROUGE-L"] = scores.get("rouge-l", {}).get("f", 0.0)
    except Exception:
        pass

    try:
        import nltk
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

        nltk.download("punkt", quiet=True)
        refs = [[nltk.word_tokenize(r)] for r in references]
        hyps = [nltk.word_tokenize(p) for p in predictions]
        metrics["BLEU"] = corpus_bleu(refs, hyps, smoothing_function=SmoothingFunction().method1)
    except Exception:
        pass

    try:
        from nltk.translate.meteor_score import meteor_score

        nltk.download("wordnet", quiet=True)
        total = 0.0
        for hyp, ref in zip(predictions, references):
            total += meteor_score([ref], hyp)
        metrics["METEOR"] = total / len(predictions) if predictions else 0.0
    except Exception:
        pass

    return metrics


def summarize_results(
    result_files: List[str],
    output_path: str,
) -> Dict[str, Dict[str, float]]:
    """Summarize multiple result JSON files into a single metrics report.

    Reports per-file metrics plus an 'overall' metric computed by combining all
    result files. This is required because individual authentic/tampered files
    contain only one class and cannot produce meaningful AUC/EER/AP on their own.

    Returns:
        The metrics summary dict (including the 'overall' key when available).
    """
    summary: Dict[str, Dict[str, float]] = {}
    all_labels: List[int] = []
    all_scores: List[float] = []

    for path in result_files:
        name = Path(path).stem.replace("_result", "")
        file_label = _infer_label_from_file_name(name)
        metrics = evaluate_json_results(path, default_label=file_label)
        summary[name] = metrics

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("results", [])
            if data and isinstance(data[0], str):
                continue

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
            if label is None:
                continue

            all_labels.append(int(label))
            all_scores.append(float(fake_score))


    if all_labels:
        summary["overall"] = compute_detection_metrics(all_labels, all_scores)


    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary

