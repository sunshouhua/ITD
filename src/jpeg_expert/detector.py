"""JPEG compression artifact expert.

This module implements a lightweight, trainable JPEG artifact detector that
operates on 8x8 DCT coefficients. It is a self-contained PyTorch replacement
for the original CAT-Net, which requires an outdated PyTorch 1.1 / CUDA 10.0
environment.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


class DCTTransform(nn.Module):
    """Differentiable 8x8 DCT-II transform producing 64 coefficient maps."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("dct_matrix", self._build_dct_matrix(8))

    @staticmethod
    def _build_dct_matrix(n: int) -> torch.Tensor:
        mat = torch.zeros(n, n)
        for k in range(n):
            alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            for i in range(n):
                mat[k, i] = alpha * math.cos(math.pi * k * (2 * i + 1) / (2 * n))
        return mat

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Input: RGB tensor [B, 3, H, W] in [0, 1]. Output: DCT maps [B, 64, H/8, W/8]."""
        # Convert to grayscale Y channel
        gray = 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]
        b, h, w = gray.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        gray = F.pad(gray, (0, pad_w, 0, pad_h), mode="reflect")

        blocks = F.unfold(gray.unsqueeze(1), kernel_size=8, stride=8)  # [B, 64, N]
        blocks = blocks.transpose(1, 2).reshape(-1, 64, 1, 1)  # [B*N, 64, 1, 1]

        # Apply 2D DCT
        x = blocks.squeeze(-1).squeeze(-1).reshape(-1, 8, 8)
        dct = torch.matmul(self.dct_matrix, x)
        dct = torch.matmul(dct, self.dct_matrix.t())
        dct = dct.reshape(-1, 64)

        dct = dct.reshape(b, -1, 64).transpose(1, 2)  # [B, 64, N]
        new_h = (h + pad_h) // 8
        new_w = (w + pad_w) // 8
        return dct.reshape(b, 64, new_h, new_w).to(image.device)


class DCTArtifactNet(nn.Module):
    """Lightweight image-level JPEG artifact detector."""

    def __init__(self) -> None:
        super().__init__()
        self.dct = DCTTransform()
        self.conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dct = self.dct(x)
        x = F.relu(self.bn1(self.conv1(dct)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        x = torch.sigmoid(self.fc(x))
        return x


class DCTArtifactDetector:
    """Trainable JPEG compression artifact / splicing expert.

    Loads ``weights/experts/jpeg.pth``. Train the model with
    ``scripts/train_experts.py --experts jpeg`` on CASIA v2 or similar.
    """

    def __init__(self, device: Optional[str] = None, weights_path: Optional[str] = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = DCTArtifactNet()
        self.weights_path = self._resolve_weights(weights_path)

        if self.weights_path is None or not os.path.isfile(self.weights_path):
            raise FileNotFoundError(
                "JPEG expert weight not found. Please train it with "
                "scripts/train_experts.py --experts jpeg"
            )

        state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_weights(self, weights_path: Optional[str]) -> Optional[str]:
        if weights_path:
            return str(Path(weights_path).resolve())
        root = Path(__file__).resolve().parents[2]
        candidate = root / "weights" / "experts" / "jpeg.pth"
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
        for path in tqdm(image_paths, desc="JPEG"):
            tensor = self._preprocess(path, image_size=image_size)
            if tensor is None:
                results[path] = {"score": None, "error": "Failed to load image"}
                continue
            tensor = tensor.to(self.device)
            with torch.no_grad():
                score = self.model(tensor)
            results[path] = {"score": float(score.detach().cpu().item())}
        return results
