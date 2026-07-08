from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm


class EdgeBoundaryNet(nn.Module):
    """ResNet18-based boundary discontinuity detector.

    Detects splicing boundaries and edge inconsistencies by predicting a
    pixel-level tampering probability map. The model is trained so that
    tampered/spliced boundaries produce high responses.
    """

    def __init__(self, pretrained_backbone: bool = True) -> None:
        super().__init__()
        resnet = models.resnet18(weights="IMAGENET1K_V1" if pretrained_backbone else None)
        self.encoder = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        # Decoder: 512 -> 256 -> 128 -> 64 -> 1
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        out = self.decoder(feat)
        return torch.sigmoid(out)


class EdgeBoundaryDetector:
    """Edge / boundary discontinuity expert.

    Loads ``weights/experts/edge_boundary.pth``. The checkpoint should be a
    trained ``EdgeBoundaryNet``. If the weight is not available, train it with
    ``scripts/train_experts.py --experts edge`` on CASIA v2 or a similar dataset.

    """

    def __init__(self, device: Optional[str] = None, weights_path: Optional[str] = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.weights_path = self._resolve_weights(weights_path)
        if self.weights_path is None or not os.path.isfile(self.weights_path):
            raise FileNotFoundError(
                "Edge/Boundary weight not found. Please train it with "
                "scripts/train_experts.py --experts edge, or place a pre-trained "
                "checkpoint at weights/experts/edge_boundary.pth"
            )


        self.model = EdgeBoundaryNet(pretrained_backbone=True)
        state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_weights(self, weights_path: Optional[str]) -> Optional[str]:
        if weights_path:
            return str(Path(weights_path).resolve())
        root = Path(__file__).resolve().parents[2]
        candidate = root / "weights" / "experts" / "edge_boundary.pth"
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

    def _aggregate(self, mask: torch.Tensor) -> float:
        """Aggregate pixel-level boundary map into image-level score."""
        mask = mask.detach().cpu().squeeze().numpy()
        score = float(mask.mean())
        return float(min(max(score, 0.0), 1.0))

    def infer(self, image_paths: List[str], image_size: int = 256) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        for path in tqdm(image_paths, desc="Edge/Boundary"):
            tensor = self._preprocess(path, image_size=image_size)
            if tensor is None:
                results[path] = {"score": None, "error": "Failed to load image"}
                continue
            tensor = tensor.to(self.device)
            with torch.no_grad():
                mask = self.model(tensor)
            score = self._aggregate(mask)
            results[path] = {"score": score}
        return results
