#!/usr/bin/env python3
"""
Stage-0 Dental Anatomy Parser Pretraining Script.

Trains `DentalAnatomyParser` on public non-caries multi-structure dental masks
(target tooth, pulp chamber, restorations, adjacent teeth) and exports
`anatomy_parser_pretrained.pt` for `train_and_eval.py --anatomy_ckpt`.

Expected manifest JSON format:
  [
    {
      "image_path": "images/0001.png",
      "tooth_mask_path": "masks/0001_tooth.png",
      "pulp_mask_path": "masks/0001_pulp.png",
      "restoration_mask_path": "masks/0001_restoration.png",
      "adjacent_mask_path": "masks/0001_adjacent.png",
      "center_x": 0.5,
      "is_upper_arch": 1.0
    }
  ]
"""

import argparse
import json
import os
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)

from care_bridge.anatomy_parser import DentalAnatomyParser


class AnatomyMaskDataset(Dataset):
    def __init__(self, manifest_path: str, data_root: str, image_size: int = 384):
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        self.data_root = data_root
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.items)

    def _resolve(self, p: str) -> str:
        if not p:
            return ""
        return p if os.path.exists(p) else os.path.join(self.data_root, p)

    def _load_mask(self, path: str) -> np.ndarray:
        S = self.image_size
        resolved = self._resolve(path)
        if not resolved:
            return np.zeros((S, S), dtype=np.float32)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Declared anatomy mask not found: {resolved}")
        arr = np.array(
            Image.open(resolved).convert("L").resize((S, S), Image.Resampling.NEAREST),
            dtype=np.float32,
        )
        return (arr > 127).astype(np.float32)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        S = self.image_size
        img = np.array(
            Image.open(self._resolve(it["image_path"])).convert("L").resize((S, S), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        target_4ch = np.stack([
            self._load_mask(it.get("tooth_mask_path", "")),
            self._load_mask(it.get("pulp_mask_path", "")),
            self._load_mask(it.get("restoration_mask_path", "")),
            self._load_mask(it.get("adjacent_mask_path", "")),
        ], axis=0)
        return {
            "image": torch.from_numpy(img[None, :, :]),
            "target_4ch": torch.from_numpy(target_4ch),
            "valid_channels": torch.tensor([
                bool(it.get(k))
                for k in ("tooth_mask_path", "pulp_mask_path", "restoration_mask_path", "adjacent_mask_path")
            ], dtype=torch.float32),
            "center_x": torch.tensor(float(it.get("center_x", 0.5)), dtype=torch.float32),
            "is_upper_arch": torch.tensor(float(it.get("is_upper_arch", 1.0)), dtype=torch.float32),
        }


def main():
    parser = argparse.ArgumentParser(description="Pretrain Stage-0 DentalAnatomyParser")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--anatomy_manifest", type=str, required=True)
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(REPO_DIR, "outputs", "anatomy_parser_pretrained.pt"))
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    ds = AnatomyMaskDataset(args.anatomy_manifest, data_root=args.data_root, image_size=args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    model = DentalAnatomyParser(base_ch=24).to(device)
    model.is_pretrained_loaded = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    trained_channels = [
        any(bool(item.get(key)) for item in ds.items)
        for key in ("tooth_mask_path", "pulp_mask_path", "restoration_mask_path", "adjacent_mask_path")
    ]

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in loader:
            img = batch["image"].to(device)
            gt = batch["target_4ch"].to(device)
            valid = batch["valid_channels"].to(device)
            cx = batch["center_x"].to(device)
            up = batch["is_upper_arch"].to(device)

            opt.zero_grad()
            logits = model(img, cx, up, logits_only=True)["anatomy_logits"]
            bce_ch = F.binary_cross_entropy_with_logits(logits, gt, reduction="none").mean(dim=(2, 3))
            bce = (bce_ch * valid).sum() / valid.sum().clamp_min(1.0)
            probs = torch.sigmoid(logits)
            inter = (probs * gt).sum(dim=(2, 3))
            dice_ch = 1.0 - ((2.0 * inter + 1.0) / (probs.sum(dim=(2, 3)) + gt.sum(dim=(2, 3)) + 1.0))
            dice = (dice_ch * valid).sum() / valid.sum().clamp_min(1.0)
            loss = 0.5 * bce + 0.5 * dice
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        print(f"[Anatomy Parser Ep {ep:02d}/{args.epochs:02d}] loss={tot_loss/max(1,len(loader)):.4f}", flush=True)

    torch.save({"state_dict": model.state_dict(), "trained_channels": trained_channels}, args.out_ckpt)
    print(f"Saved pretrained DentalAnatomyParser -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
