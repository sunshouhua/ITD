"""Central path definitions for ITD project.

All paths are relative to the project root and are resolved to absolute paths
at runtime to avoid confusion when running from different working directories.
"""

from __future__ import annotations

from pathlib import Path
import sys
import os

# Project root is the parent directory of this file (ITD/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Config
CONFIG_ROOT = PROJECT_ROOT / "config"
CONFIG_ROOT_EVAL = PROJECT_ROOT / "eval" / "configs"

# Data
DATASETS_ROOT = PROJECT_ROOT / "datasets"
PROMPTS_ROOT = DATASETS_ROOT / "prompts"

# Outputs
LOGS_ROOT = PROJECT_ROOT / "logs"
TRAIN_OUTPUT_ROOT = LOGS_ROOT
EVAL_OUTPUT_ROOT = LOGS_ROOT / "eval"

# Weights
WEIGHTS_ROOT = PROJECT_ROOT / "weights"
BASE_MODELS_ROOT = WEIGHTS_ROOT / "base"
CHECKPOINTS_ROOT = WEIGHTS_ROOT / "checkpoints"
HF_CACHE_ROOT = WEIGHTS_ROOT / "hf_cache"


def ensure_core_dirs() -> None:
    """Create all core directories if they do not exist."""
    for d in (
        DATASETS_ROOT,
        PROMPTS_ROOT,
        LOGS_ROOT,
        EVAL_OUTPUT_ROOT,
        WEIGHTS_ROOT,
        BASE_MODELS_ROOT,
        CHECKPOINTS_ROOT,
        HF_CACHE_ROOT,
    ):
        d.mkdir(parents=True, exist_ok=True)


def add_project_root_to_path() -> None:
    """Ensure project root is on sys.path for src imports."""
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def get_hf_cache_dir() -> str:
    """Return Hugging Face cache directory (env override supported)."""
    env = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env:
        return env
    return str(HF_CACHE_ROOT)
