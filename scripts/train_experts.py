#!/usr/bin/env python3
"""Train the three lightweight ITD experts on CASIA v2.

Experts:
    - noise:    Bayar-constrained CNN for noise / source inconsistency
    - jpeg:     DCT-domain CNN for JPEG compression artifacts
    - edge:     ResNet18-based boundary discontinuity detector

Usage:
    python scripts/train_experts.py --experts noise jpeg edge
    python scripts/train_experts.py --experts edge --epochs 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.noise_expert.detector import BayarNoiseNet
from src.jpeg_expert.detector import DCTArtifactNet
from src.edge_boundary.detector import EdgeBoundaryNet


IMAGE_SIZE = 256


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect_entries(json_path: str, dataset_root: str, label: int):
    """Collect (image_path, label) entries from a CASIA JSON."""
    data = load_json(json_path)
    root = data.get("Description", dataset_root)
    entries = []
    for img in data.get("images", []):
        image_path = os.path.join(root, img.get("image_path", ""))
        entries.append((image_path, label))
    return entries


def find_gt_mask(image_path: str) -> Optional[str]:
    """Try to locate the CASIA v2 ground-truth mask for a tampered image."""
    p = Path(image_path)
    if "Au" in p.parts or p.name.lower().startswith("au"):
        return None

    # CASIA v2 convention: .../Tp/xxx.jpg -> .../Gt/xxx_gt.png
    gt_name = p.stem + "_gt.png"
    candidates = []
    for part in p.parts:
        if part == "Tp":
            idx = p.parts.index(part)
            base = Path(*p.parts[:idx])
            candidates.append(base / "Gt" / gt_name)
            break

    # Also try replacing any Tp-like directory with Gt
    candidates.append(p.parent.parent / "Gt" / gt_name)

    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


class ImageLevelDataset(Dataset):
    """Dataset for image-level experts (noise / jpeg)."""

    def __init__(self, entries: list[tuple[str, int]], image_size: int = IMAGE_SIZE) -> None:
        self.entries = entries
        self.image_size = image_size
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.entries[idx]
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))
        tensor = self.to_tensor(image)
        tensor = self.norm(tensor)
        return tensor, torch.tensor(float(label), dtype=torch.float32)


class EdgeDataset(Dataset):
    """Dataset for edge/boundary expert with optional ground-truth masks."""

    def __init__(self, entries: list[tuple[str, int]], image_size: int = IMAGE_SIZE) -> None:
        self.entries = entries
        self.image_size = image_size
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.entries[idx]
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        if label == 1:
            gt_path = find_gt_mask(path)
            if gt_path:
                mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (self.image_size, self.image_size))
                mask = (mask > 127).astype(np.float32)
            else:
                # Weak supervision: high-frequency residual
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                residual = cv2.absdiff(gray, blurred)
                _, mask = cv2.threshold(residual, 10, 255, cv2.THRESH_BINARY)
                mask = mask.astype(np.float32) / 255.0
        else:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)

        tensor = self.to_tensor(image)
        tensor = self.norm(tensor)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        return tensor, mask_tensor


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1.0 - (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def create_model(expert: str) -> nn.Module:
    expert = expert.lower()
    if expert == "noise":
        return BayarNoiseNet(in_channels=3)
    if expert == "jpeg":
        return DCTArtifactNet()
    if expert in {"edge", "edge_boundary"}:
        return EdgeBoundaryNet(pretrained_backbone=True)
    raise ValueError(f"Unknown expert: {expert}")


def create_dataset(expert: str, entries: list[tuple[str, int]], image_size: int) -> Dataset:
    expert = expert.lower()
    if expert in {"noise", "jpeg"}:
        return ImageLevelDataset(entries, image_size=image_size)
    if expert in {"edge", "edge_boundary"}:
        return EdgeDataset(entries, image_size=image_size)
    raise ValueError(f"Unknown expert: {expert}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    expert: str,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc=f"Train {expert}"):
        images, targets = batch
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        if expert in {"noise", "jpeg"}:
            loss = F.binary_cross_entropy(outputs.squeeze(-1), targets)
        else:
            bce = F.binary_cross_entropy(outputs, targets)
            dice = dice_loss(outputs, targets)
            loss = bce + dice

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def train_expert(
    expert: str,
    entries: list[tuple[str, int]],
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Path:
    print(f"\n[train_experts] Training {expert} expert on {len(entries)} images")
    model = create_model(expert).to(device)
    dataset = create_dataset(expert, entries, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, device, expert)
        print(f"[train_experts] {expert} epoch {epoch}/{args.epochs} loss: {loss:.4f}")

    output_name = "edge_boundary.pth" if expert in {"edge", "edge_boundary"} else f"{expert}.pth"
    output_path = output_dir / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"[train_experts] Saved {expert} checkpoint to {output_path}")
    return output_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ITD lightweight experts")
    ap.add_argument("--root", default="/data/sdb/ssh/datasets/CASIAv2", help="CASIA v2 root")
    ap.add_argument("--au", default="datasets/raw/Au.json", help="Authentic JSON")
    ap.add_argument("--tp", default="datasets/raw/Tp.json", help="Tampered JSON")
    ap.add_argument(
        "--experts",
        nargs="+",
        default=["noise", "jpeg", "edge"],
        help="Experts to train: noise, jpeg, edge",
    )
    ap.add_argument("--output-dir", default="weights/experts", help="Where to save checkpoints")
    ap.add_argument("--epochs", type=int, default=20, help="Training epochs")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    ap.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="Training image size")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    ap.add_argument("--device", default="cuda", help="Device")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    au_entries = collect_entries(args.au, args.root, label=0)
    tp_entries = collect_entries(args.tp, args.root, label=1)
    all_entries = au_entries + tp_entries
    print(
        f"[train_experts] {len(au_entries)} authentic, {len(tp_entries)} tampered, "
        f"{len(all_entries)} total"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for expert in args.experts:
        train_expert(expert, all_entries, output_dir, args, device)

    print("\n[train_experts] All requested experts trained successfully.")


if __name__ == "__main__":
    main()
