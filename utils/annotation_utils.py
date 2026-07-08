"""Helpers for annotation formatting, prompt construction, and label normalization.

These utilities are intentionally independent of LLaVA/MLLM code so they can be
used both in dataset construction and during inference.
"""

from __future__ import annotations

from typing import Literal, List, Tuple, Optional


BinaryLabel = Literal["authentic", "tampered"]


def build_binary_question() -> str:
    """Return the human question used for binary classification."""
    return "Is this image authentic or tampered?"


def normalize_label(label: str) -> BinaryLabel:
    """Normalize arbitrary label strings to 'authentic' or 'tampered'.

    Accepted aliases for authentic: authentic, real, au, original, 0, no.
    Accepted aliases for tampered: tampered, fake, tp, forged, manipulated, 1, yes.
    """
    lowered = (label or "").strip().lower()
    if lowered in {"authentic", "real", "au", "original", "0", "no"}:
        return "authentic"  # type: ignore[return-value]
    return "tampered"  # type: ignore[return-value]


def compose_labeled_response(label: str, explanation: str) -> str:
    """Prefix the model explanation with a binary statement.

    Examples:
      - authentic -> "Authentic. {explanation}"
      - tampered  -> "Tampered. {explanation}"
    """
    norm = normalize_label(label)
    prefix = "Authentic." if norm == "authentic" else "Tampered."
    if explanation and explanation.strip():
        return f"{prefix} {explanation.strip()}"
    return prefix


def format_score(score: Optional[float]) -> str:
    """Format an optional float score to 3 decimals or 'N/A'."""
    if score is None:
        return "N/A"
    try:
        return f"{float(score):.3f}"
    except Exception:
        return "N/A"


def expert_sentence(alias: str, score: Optional[float]) -> str:
    """Return one expert-tail sentence for appending to the binary question.

    Example: " And by observation of Edge expert, the Edge score is 0.812."
    """
    return (
        f" And by observation of {alias} expert, the {alias} score is {format_score(score)}."
    )


def build_multi_expert_prompt(
    experts: List[Tuple[str, Optional[float]]],
    *,
    include_score_request: bool = False,
) -> str:
    """Compose the base binary question plus a sentence per expert.

    Args:
        experts: list of (alias, score) tuples.
        include_score_request: If True, append an instruction asking the model
            to also output real/tampered probabilities after its conclusion.

    Returns:
        A prompt like:
        "<image>\nYou are an image forensic expert. Classify the image as authentic
         or tampered. First answer with exactly one word: Authentic or Tampered.
         Then provide a brief explanation. And by observation of Edge expert,
         the Edge score is 0.812."
    """
    base = (
        "<image>\n"
        "You are an image forensic expert. "
        "Classify the image as authentic or tampered. "
        "First answer with exactly one word: Authentic or Tampered. "
        "Then explain your decision based on visual evidence."
    )
    tail = "".join(expert_sentence(a, s) for a, s in experts)
    prompt = base + tail
    if include_score_request:
        prompt += (
            " After your conclusion, also output the real (authentic) score and "
            "tampered (fake) score as: real: X, tampered: Y."
        )
    return prompt


def format_question_with_single_expert(
    template: str, alias: str, score: Optional[float]
) -> str:
    """Fill a single-expert template.

    Supports templates with {alias} and {score} placeholders.
    """
    try:
        return template.format(alias=alias, score=format_score(score))
    except Exception:
        return (
            f"<image>\n{build_binary_question()} And by observation of {alias} expert, "
            f"the {alias} score is {format_score(score)}."
        )
