"""Evaluate inference results for ITD.

Usage:
    python -m eval.tools.evaluate_results logs/eval/results/Au_result.json
    python -m eval.tools.evaluate_results logs/eval/results/*.json --output logs/eval/metrics.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List

from utils.paths import add_project_root_to_path
from utils.evaluation import (
    evaluate_json_results,
    summarize_results,
    _infer_label_from_file_name,
)


add_project_root_to_path()


def _format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics dict into a readable string."""
    return (
        f"AUC={metrics.get('AUC', 0.0):.4f} "
        f"Accuracy={metrics.get('Accuracy', 0.0):.4f} "
        f"EER={metrics.get('EER', 0.5):.4f} "
        f"AP={metrics.get('AP', 0.0):.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ITD inference results")
    ap.add_argument("inputs", nargs="+", help="Result JSON files or glob patterns")
    ap.add_argument("--output", default="logs/eval/metrics.json", help="Output metrics JSON")
    args = ap.parse_args()

    files: List[str] = []
    for pattern in args.inputs:
        expanded = glob.glob(pattern)
        if expanded:
            files.extend(expanded)
        elif Path(pattern).exists():
            files.append(pattern)

    files = sorted(set(files))
    files = [f for f in files if Path(f).name.endswith("_result.json")]
    if not files:
        raise SystemExit("No result files found.")

    print(f"\n{'='*70}")
    print("ITD Inference Results Evaluation")
    print(f"{'='*70}")
    print(f"Evaluating {len(files)} result file(s):")

    for path in files:
        file_label = _infer_label_from_file_name(Path(path).stem.replace("_result", ""))
        label_str = "tampered" if file_label == 1 else "authentic" if file_label == 0 else "mixed"
        metrics = evaluate_json_results(path, default_label=file_label)
        print(f"\n  {Path(path).name}")
        print(f"  Label: {label_str}")
        print(f"  Metrics: {_format_metrics(metrics)}")

    print(f"\n{'='*70}")
    print("Overall Metrics (Combined)")
    print(f"{'='*70}")
    summary = summarize_results(files, args.output)
    if "overall" in summary:
        print(f"  {_format_metrics(summary['overall'])}")
    else:
        print("  Not available (could not infer mixed labels)")

    print(f"\n[Eval] Metrics summary saved to: {args.output}")
    print(f"{'='*70}\n")



if __name__ == "__main__":
    main()
