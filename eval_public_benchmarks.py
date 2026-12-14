#!/usr/bin/env python3
"""
External Public Benchmark Evaluator for CARE-Bridge.

Evaluates trained CARE-Bridge or baseline checkpoints on publicly available dental
radiograph repositories (Mexico Periapical-916, Prague-100 Bitewing, DC1000 Panoramic
crops, and MICCAI DENTEX tooth crops).
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)

from care_bridge.dataset import PublicCariesDataset
from care_bridge.metrics import binary_auroc_exact
from care_bridge.model import VALID_ABLATION_MODES, CAREBridgeNet
from train_and_eval import collate_records, select_device


@torch.no_grad()
def evaluate_external_dataset(
    ckpts: list,
    ablation: str,
    backbone: str,
    base_ch: int,
    anatomy_ckpt: str,
    manifest_path: str,
    data_root: str,
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    ds = PublicCariesDataset(manifest_path, data_root=data_root, image_size=image_size, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_records)

    ens_probs, ens_masks, ens_cond_over = None, None, None
    y_gt_all, gt_masks_all = None, None

    for ckpt in ckpts:
        model = CAREBridgeNet(
            ablation_mode=ablation,
            backbone=backbone,
            base_ch=base_ch,
            anatomy_ckpt=anatomy_ckpt,
            pretrained_backbone=False,
        ).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()

        p_list, m_list, co_list, y_list, gm_list = [], [], [], [], []
        for batch in loader:
            gpu_b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model(gpu_b)
            p_list.append(out["probs"].cpu().numpy())
            m_list.append(out["lesion_prob"][:, 0].cpu().numpy())
            co_list.append(out["cond_overcall_prob"].cpu().numpy())
            y_list.append(batch["severity"].numpy())
            gm_list.append(batch["consensus_q"][:, 0].numpy())

        p_arr = np.concatenate(p_list, axis=0)
        m_arr = np.concatenate(m_list, axis=0)
        co_arr = np.concatenate(co_list, axis=0)
        ens_probs = p_arr if ens_probs is None else ens_probs + p_arr
        ens_masks = m_arr if ens_masks is None else ens_masks + m_arr
        ens_cond_over = co_arr if ens_cond_over is None else ens_cond_over + co_arr
        y_gt_all = np.concatenate(y_list, axis=0)
        gt_masks_all = np.concatenate(gm_list, axis=0)

    n_m = float(len(ckpts))
    ens_probs /= n_m
    ens_masks /= n_m
    ens_cond_over /= n_m

    caries_prob = 1.0 - ens_probs[:, 0]
    det_auroc = binary_auroc_exact(y_gt_all > 0, caries_prob)
    op_auroc = binary_auroc_exact(y_gt_all >= 2, ens_probs[:, 2] + ens_probs[:, 3])

    carious_idx = np.where(y_gt_all > 0)[0]
    dices = []
    for idx in carious_idx:
        mp = ens_masks[idx] > 0.35
        mg = gt_masks_all[idx] > 0.35
        denom = float(mp.sum() + mg.sum())
        if denom > 0:
            dices.append(2.0 * float(np.logical_and(mp, mg).sum()) / denom)

    with open(manifest_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)
    novice_disagree_auroc = None
    if raw_items and "novice_box_counts" in raw_items[0]:
        nov_disagree_gt = [
            (float(np.mean(list(it["novice_box_counts"].values()))) - float(np.mean(list(it["expert_box_counts"].values())))) >= 0.5
            for it in raw_items
        ]
        novice_disagree_auroc = binary_auroc_exact(np.array(nov_disagree_gt), ens_cond_over)

    return {
        "manifest": os.path.basename(manifest_path),
        "N": int(len(y_gt_all)),
        "binary_caries_detection_auroc": round(det_auroc, 4) if det_auroc is not None else None,
        "operative_caries_auroc": round(op_auroc, 4) if op_auroc is not None else None,
        "lesion_dice": round(float(np.mean(dices)), 4) if dices else None,
        "novice_vs_expert_disagreement_auroc": round(novice_disagree_auroc, 4) if novice_disagree_auroc is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate CARE-Bridge on External Public Dental Datasets")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--public_manifest", type=str, required=True)
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True, help="One or more fold checkpoint .pt paths")
    parser.add_argument("--ablation", type=str, default="V4_full_care_bridge", choices=list(VALID_ABLATION_MODES))
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k")
    parser.add_argument("--base_ch", type=int, default=48)
    parser.add_argument("--anatomy_ckpt", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_json", type=str, default=os.path.join(REPO_DIR, "outputs", "public_benchmark_eval.json"))
    args = parser.parse_args()

    device = select_device("auto")
    res = evaluate_external_dataset(
        ckpts=args.checkpoints,
        ablation=args.ablation,
        backbone=args.backbone,
        base_ch=args.base_ch,
        anatomy_ckpt=args.anatomy_ckpt,
        manifest_path=args.public_manifest,
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=device,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
