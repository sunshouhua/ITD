#!/usr/bin/env python3
"""Download LLaVA base model and CLIP vision tower to weights/base/.

This script uses hf-mirror.com by default for domestic (China) network access.
It is cross-platform and can run on Windows, Linux, or macOS.

If the target directories already contain a complete model checkout
(config.json + at least one weight file), they are skipped by default.
Set FORCE_DOWNLOAD=1 to force re-download.

For servers with offline weights already present at weights/base/, this script
will skip downloading and just verify the model integrity.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# Set mirror endpoint BEFORE importing huggingface_hub so that its internal
# constants are initialized with the correct endpoint.
# Default to hf-mirror.com for domestic China network access.
DEFAULT_ENDPOINT = "https://hf-mirror.com"
os.environ.setdefault("HF_ENDPOINT", DEFAULT_ENDPOINT)
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

HF_ENDPOINT = os.environ["HF_ENDPOINT"]

from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub import constants as hf_constants  # noqa: E402

# Explicitly patch internal constants to make sure the endpoint is honored.
hf_constants.HF_ENDPOINT = HF_ENDPOINT
hf_constants.HUGGINGFACE_CO_URL = HF_ENDPOINT
if hasattr(hf_constants, "HF_HUB_URL"):
    hf_constants.HF_HUB_URL = HF_ENDPOINT

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_DIR = PROJECT_ROOT / "weights" / "base"

# Define models to download and their local paths
MODELS = {
    "liuhaotian/llava-v1.5-7b": BASE_DIR / "llava-v1.5-7b",
    "openai/clip-vit-large-patch14-336": BASE_DIR / "clip-vit-large-patch14-336",
}

MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 5


def _is_model_complete(local_dir: Path) -> bool:
    """Return True if local_dir looks like a complete model checkout.
    
    Checks for:
    - config.json exists
    - At least one weight file exists (pytorch_model*.bin or model.safetensors*)
    - For LLaVA: mm_projector.bin should exist
    - For CLIP: pytorch_model.bin should exist
    """
    if not local_dir.is_dir():
        return False
    
    # Check config.json
    if not (local_dir / "config.json").is_file():
        return False
    
    # Check for weight files
    weight_files = list(local_dir.glob("pytorch_model*.bin")) + \
                   list(local_dir.glob("model.safetensors*")) + \
                   list(local_dir.glob("*.bin"))
    
    if not weight_files:
        return False
    
    # For LLaVA models, check for mm_projector.bin
    if "llava" in local_dir.name.lower():
        if not (local_dir / "mm_projector.bin").is_file():
            print(f"[download_weights.py] WARNING: {local_dir} missing mm_projector.bin")
            return False
    
    print(f"[download_weights.py] Found {len(weight_files)} weight file(s) in {local_dir}")
    return True


def download_model(repo_id: str, local_dir: Path) -> None:
    """Download a model from HuggingFace to a local directory with retries."""
    if _is_model_complete(local_dir) and os.environ.get("FORCE_DOWNLOAD") != "1":
        print(f"[download_weights.py] {repo_id} already present at {local_dir}; skipping.")
        print("[download_weights.py] Set FORCE_DOWNLOAD=1 to re-download.")
        return

    print(f"[download_weights.py] Downloading {repo_id} -> {local_dir}")
    print(f"[download_weights.py] Endpoint: {HF_ENDPOINT}")
    local_dir.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(local_dir),
            )

            print(f"[download_weights.py] Done: {repo_id}")
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"[download_weights.py] Attempt {attempt}/{MAX_RETRIES} failed: {exc}")
            if attempt < MAX_RETRIES:
                wait = INITIAL_BACKOFF_SECONDS * attempt
                print(f"[download_weights.py] Retrying in {wait}s...")
                time.sleep(wait)

    raise RuntimeError(
        f"Failed to download {repo_id} after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    ) from last_error


def main() -> None:
    print("[download_weights.py] Starting model download...")
    for repo_id, local_dir in MODELS.items():
        download_model(repo_id, local_dir)
    print("[download_weights.py] All models downloaded successfully.")


if __name__ == "__main__":
    main()
