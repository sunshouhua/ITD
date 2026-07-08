"""Unified model scoring interfaces and providers for ITD.

This module exposes a small registry of external expert detectors that output
P(tampered) in [0,1]. Each detector is wrapped as a ScoreProvider so that the
training and inference pipeline can consume them uniformly.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional

try:
    from tqdm import tqdm
except Exception:
    tqdm = None  # type: ignore

# Ensure project root is on sys.path for src imports
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass
class ScoreResult:
    path: str
    score: Optional[float]


class ScoreProvider:
    """Base class for all expert providers."""

    def compute_scores(self, image_paths: List[str], **kwargs) -> Mapping[str, ScoreResult]:
        raise NotImplementedError


class NoiseExpertProvider(ScoreProvider):
    """Noise / source inconsistency expert (Bayar-constrained CNN)."""

    def __init__(self, device: Optional[str] = None, weights_path: Optional[str] = None) -> None:
        from src.noise_expert.detector import BayarNoiseDetector

        self.detector = BayarNoiseDetector(device=device, weights_path=weights_path)

    def compute_scores(self, image_paths: List[str], **kwargs) -> Mapping[str, ScoreResult]:
        image_size = int(kwargs.get("image_size", 256))
        results = self.detector.infer(image_paths, image_size=image_size)
        out: Dict[str, ScoreResult] = {}
        for p in image_paths:
            entry = results.get(p, {})
            score = entry.get("score")
            out[p] = ScoreResult(path=p, score=None if score is None else float(score))
        return out


class JpegExpertProvider(ScoreProvider):
    """JPEG compression artifact / splicing expert (DCT-domain CNN)."""

    def __init__(self, device: Optional[str] = None, weights_path: Optional[str] = None) -> None:
        from src.jpeg_expert.detector import DCTArtifactDetector

        self.detector = DCTArtifactDetector(device=device, weights_path=weights_path)

    def compute_scores(self, image_paths: List[str], **kwargs) -> Mapping[str, ScoreResult]:
        image_size = int(kwargs.get("image_size", 256))
        results = self.detector.infer(image_paths, image_size=image_size)
        out: Dict[str, ScoreResult] = {}
        for p in image_paths:
            entry = results.get(p, {})
            score = entry.get("score")
            out[p] = ScoreResult(path=p, score=None if score is None else float(score))
        return out


class EdgeBoundaryProvider(ScoreProvider):
    """Edge / boundary discontinuity expert."""

    def __init__(self, device: Optional[str] = None, weights_path: Optional[str] = None) -> None:
        from src.edge_boundary.detector import EdgeBoundaryDetector

        self.detector = EdgeBoundaryDetector(device=device, weights_path=weights_path)

    def compute_scores(self, image_paths: List[str], **kwargs) -> Mapping[str, ScoreResult]:
        image_size = int(kwargs.get("image_size", 256))
        results = self.detector.infer(image_paths, image_size=image_size)
        out: Dict[str, ScoreResult] = {}
        for p in image_paths:
            entry = results.get(p, {})
            score = entry.get("score")
            out[p] = ScoreResult(path=p, score=None if score is None else float(score))
        return out



ProviderFactory = Callable[..., ScoreProvider]

_REGISTRY: Dict[str, ProviderFactory] = {
    "noise": lambda **kw: NoiseExpertProvider(device=kw.get("device"), weights_path=kw.get("weights_path")),
    "jpeg": lambda **kw: JpegExpertProvider(device=kw.get("device"), weights_path=kw.get("weights_path")),
    "edge_boundary": lambda **kw: EdgeBoundaryProvider(device=kw.get("device"), weights_path=kw.get("weights_path")),
}




def get_provider(name: str, **kwargs) -> ScoreProvider:
    """Return a registered provider by name (case-insensitive)."""
    name_l = (name or "").strip().lower()
    if name_l not in _REGISTRY:
        raise KeyError(f"Unknown score provider: {name}. Available: {list(_REGISTRY)}")
    return _REGISTRY[name_l](**kwargs)


@dataclass
class ExpertSpec:
    provider: str
    alias: str
    kwargs: Dict[str, object]


@dataclass
class ExpertScore:
    provider: str
    alias: str
    score: Optional[float]


def compute_all_scores(experts: List[ExpertSpec], image_paths: List[str]) -> Dict[str, List[ExpertScore]]:
    """Compute scores for multiple experts and return mapping per image.

    The order of ExpertScore entries per image follows the input experts order,
    which is important for deterministic prompt construction.
    """
    out: Dict[str, List[ExpertScore]] = {p: [] for p in image_paths}
    use_bar = os.environ.get("USE_PROGRESS_BAR", "1").lower() in {"1", "true", "yes"}
    iterator = tqdm(experts, desc="Experts", ncols=80, leave=False) if (tqdm and use_bar) else experts
    for ex in iterator:
        prov = get_provider(ex.provider, **(ex.kwargs or {}))
        res = prov.compute_scores(image_paths)
        for p in image_paths:
            sr = res.get(p)
            sc = None if sr is None else sr.score
            out[p].append(ExpertScore(provider=ex.provider, alias=ex.alias, score=sc))
    return out


def resolve_abs_paths(paths: Iterable[str], root_prefix: Optional[str] = None) -> List[str]:
    """Resolve relative paths against an optional root prefix."""
    out: List[str] = []
    for p in paths:
        if not p:
            continue
        if os.path.isabs(p):
            out.append(os.path.normpath(p))
        elif root_prefix:
            out.append(os.path.normpath(os.path.join(root_prefix, p)))
        else:
            out.append(os.path.abspath(p))
    return out
