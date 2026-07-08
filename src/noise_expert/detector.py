"""Noise / source inconsistency expert.

This module implements a lightweight, trainable noise expert using a
Bayar-constrained convolutional layer. The Bayar constraint suppresses
image content and enhances noise / manipulation traces, making it a
practical replacement for the original TensorFlow-based Noiseprint.

Reference:
    Bayar & Stamm, "A Deep Learning Approach to Universal Image Manipulation
    Detection Using A New Convolutional Layer", H&MMSec 2016.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


class BayarConv2d(nn.Module):
    """5x5 convolution with the Bayar constraint.

    The constraint enforces:
        - center weight = -1
        - sum of all weights = 0  (therefore sum of non-center weights = 1)
    This turns the filter into a high-pass residual extractor that is
    invariant to low-frequency image content.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv.weight
        # Clone so we do not break autograd on the original parameter.
        w = w.clone()
        # Zero out the center and normalize the remaining weights to sum to 1.
        center_val = w[:, :, 2, 2].clone()
        w[:, :, 2, 2] = 0.0
        s = w.sum(dim=(2, 3), keepdim=True)
        w = w / (s + 1e-8)
        # Set the center to -1 to enforce zero-sum.
        w[:, :, 2, 2] = -1.0
        return F.conv2d(x, w, bias=None, stride=1, padding=2)


class BayarNoiseNet(nn.Module):
    """Lightweight image-level noise/source inconsistency detector."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.bayar = BayarConv2d(in_channels, in_channels)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bayar(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        x = torch.sigmoid(self.fc(x))
        return x


class BayarNoiseDetector:
    """Trainable noise / source inconsistency expert.

    Loads ``weights/experts/noise.pth``. Train the model with
    ``scripts/train_experts.py --experts noise`` on CASIA v2 or similar.
    """

    def __init__(self, device: Optional[str] = None, weights_path: Optional[str] = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = BayarNoiseNet(in_channels=3)
        self.weights_path = self._resolve_weights(weights_path)

        if self.weights_path is None or not os.path.isfile(self.weights_path):
            raise FileNotFoundError(
                "Noise expert weight not found. Please train it with "
                "scripts/train_experts.py --experts noise"
            )

        state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_weights(self, weights_path: Optional[str]) -> Optional[str]:
        if weights_path:
            return str(Path(weights_path).resolve())
        root = Path(__file__).resolve().parents[2]
        candidate = root / "weights" / "experts" / "noise.pth"
        return str(candidate) if candidate.exists() else None

    def _preprocess(self, image_path: str, image_size: int = 256) -> Optional[torch.Tensor]:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (image_size, image_size)).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        return tensor

    def infer(self, image_paths: List[str], image_size: int = 256) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        for path in tqdm(image_paths, desc="Noise"):
            tensor = self._preprocess(path, image_size=image_size)
            if tensor is None:
                results[path] = {"score": None, "error": "Failed to load image"}
                continue
            tensor = tensor.to(self.device)
            with torch.no_grad():
                score = self.model(tensor)
            results[path] = {"score": float(score.detach().cpu().item())}
        return results
