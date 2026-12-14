#!/usr/bin/env python3
"""
Five-Fold Cross-Validation Training, Split-OOF Temperature & Conformal Calibration,
and Holdout Evaluation Script for CARE-Bridge and Matched Controls.

Supports both:
  - `--supervision clinical` (chairside clinical staging `y_clin`)
  - `--supervision consensus_upper_mode` / `consensus_mean_tie` (strict zero-clinical-exposure
    radiographic consensus `y_cons`, selecting checkpoints exclusively on `val_consensus_QWK`)
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)

from care_bridge.dataset import ClinicalCariesDataset
from care_bridge.losses import CAREBridgeCriterion
from care_bridge.math_ops import AsymmetricConformalClinicalGate
from care_bridge.metrics import compute_full_clinical_metrics
from care_bridge.model import VALID_ABLATION_MODES, CAREBridgeNet


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collate_records(items: List[Dict]) -> Dict:
    out: Dict = {}
    for k in items[0].keys():
        if isinstance(items[0][k], torch.Tensor):
            out[k] = torch.stack([it[k] for it in items], dim=0)
        else:
            out[k] = [it[k] for it in items]
    return out


def build_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int = 3):
    warmup_epochs = min(warmup_epochs, max(1, epochs // 5))

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate_loader(model: CAREBridgeNet, loader: DataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    buckets = {
        "logits": [], "probs": [], "eta": [],
        "y_sup": [], "y_clin_eval": [], "y_cons_eval": [],
        "masks_pred": [], "masks_gt": [],
        "pitfall_over_pred": [], "human_over_gt": [],
        "pitfall_under_pred": [], "human_under_gt": [],
        "cond_over_pred": [], "cond_under_pred": [],
        "human_probs_pred": [], "human_dist_gt": [],
    }
    all_ids, all_fdis = [], []

    for batch in loader:
        gpu_batch = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        outputs = model(gpu_batch)
        buckets["logits"].append(outputs["logits"].cpu().numpy())
        buckets["probs"].append(outputs["probs"].cpu().numpy())
        buckets["eta"].append(outputs["eta"].cpu().numpy())
        buckets["y_sup"].append(batch["severity"].numpy())
        buckets["y_clin_eval"].append(batch["clinical_severity_eval"].numpy())
        buckets["y_cons_eval"].append(batch["human_majority_grade"].numpy())
        all_ids.extend(batch["id"])
        all_fdis.extend(batch["fdi"])
        buckets["masks_pred"].append(outputs["lesion_prob"][:, 0].cpu().numpy())
        buckets["masks_gt"].append(batch["consensus_q"][:, 0].cpu().numpy())
        buckets["pitfall_over_pred"].append(outputs["pitfall_overcall_prob"].cpu().numpy())
        buckets["human_over_gt"].append(batch["human_overcall_rate"].numpy())
        buckets["pitfall_under_pred"].append(outputs["pitfall_understage_prob"].cpu().numpy())
        buckets["human_under_gt"].append(batch["human_understage_rate"].numpy())
        buckets["cond_over_pred"].append(outputs["cond_overcall_prob"].cpu().numpy())
        buckets["cond_under_pred"].append(outputs["cond_understage_prob"].cpu().numpy())
        buckets["human_probs_pred"].append(outputs["human_probs"].cpu().numpy())
        buckets["human_dist_gt"].append(batch["human_dist"].numpy())

    out = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    out["eta"] = out["eta"][:, 0]
    out["ids"] = all_ids
    out["fdis"] = all_fdis
    return out


def train_single_fold(
    fold_idx: int,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: str,
) -> Dict[str, object]:
    fold_seed = int(args.seed + fold_idx)
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)

    train_folds = [f for f in range(5) if f != fold_idx]
    train_ds = ClinicalCariesDataset(
        data_root=args.data_root,
        manifest_path=args.manifest_path,
        split_cohort=args.dev_split_name,
        cv_folds=train_folds,
        single_tooth_only=args.single_tooth_only,
        image_size=args.image_size,
        augment=True,
        supervision_mode=args.supervision,
    )
    val_ds = ClinicalCariesDataset(
        data_root=args.data_root,
        manifest_path=args.manifest_path,
        split_cohort=args.dev_split_name,
        cv_folds=[fold_idx],
        single_tooth_only=True,
        image_size=args.image_size,
        augment=False,
        supervision_mode=args.supervision,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_records,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_records,
    )

    model = CAREBridgeNet(
        ablation_mode=args.ablation,
        backbone=args.backbone,
        base_ch=args.base_ch,
        anatomy_ckpt=args.anatomy_ckpt,
        pretrained_backbone=not args.no_pretrained_backbone,
    ).to(device)

    sup_target = "clinical" if args.supervision == "clinical" else "consensus"
    criterion = CAREBridgeCriterion(
        ablation_mode=args.ablation,
        supervision_target=sup_target,
        lambda_seg=args.lambda_seg,
    ).to(device)

    param_groups = model.get_param_groups(args.lr)
    trainable_params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(optimizer, epochs=args.epochs, warmup_epochs=3)

    best_qwk = -1.0
    best_eval = None
    ckpt_path = os.path.join(out_dir, f"model_fold{fold_idx}.pt")
    last_ckpt_path = os.path.join(out_dir, f"model_fold{fold_idx}_last.pt")
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss, n_batches = 0.0, 0
        for batch in train_loader:
            gpu_batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            optimizer.zero_grad()
            outputs = model(gpu_batch)
            losses = criterion(outputs, gpu_batch)
            loss_val = losses["loss_total"]
            assert torch.isfinite(loss_val).item(), f"Non-finite training loss at fold {fold_idx} ep {epoch}"
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()
            running_loss += float(loss_val.item())
            n_batches += 1

        scheduler.step()
        val_res = evaluate_loader(model, val_loader, device)
        # Strict isolation: checkpoint selection uses ONLY the declared supervision target `y_sup`
        val_metrics = compute_full_clinical_metrics(
            val_res["probs"],
            val_res["y_sup"],
            lesion_masks_pred=val_res["masks_pred"],
            lesion_masks_gt=val_res["masks_gt"],
        )
        cur_qwk = float(val_metrics["qwk"])
        if cur_qwk >= best_qwk or best_eval is None:
            best_qwk = cur_qwk
            best_eval = val_res
            torch.save(model.state_dict(), ckpt_path)

        history.append({
            "epoch": epoch,
            "supervision": args.supervision,
            "loss": round(running_loss / max(1, n_batches), 5),
            "val_qwk_on_declared_supervision": cur_qwk,
            "val_true_counts": np.bincount(val_res["y_sup"], minlength=4).tolist(),
            "val_pred_counts": np.bincount(np.argmax(val_res["probs"], axis=1), minlength=4).tolist(),
            "epoch_seconds": round(time.time() - ep_t0, 2),
        })
        with open(os.path.join(out_dir, f"training_fold{fold_idx}.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"  [Fold {fold_idx} | Ep {epoch:02d}/{args.epochs:02d}] "
                f"loss={running_loss/max(1,n_batches):.4f} | val_QWK({args.supervision})={cur_qwk:.4f}",
                flush=True,
            )

    torch.save(model.state_dict(), last_ckpt_path)
    return {"ckpt_path": ckpt_path, "last_ckpt_path": last_ckpt_path, "oof_eval": best_eval}


def main():
    parser = argparse.ArgumentParser(description="CARE-Bridge 5-Fold Training, Calibration & Holdout Evaluation")
    parser.add_argument("--data_root", type=str, required=True, help="Root folder containing images and polygon JSONs")
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to cohort manifest JSON")
    parser.add_argument("--output_dir", type=str, default=os.path.join(REPO_DIR, "outputs"))
    parser.add_argument("--ablation", type=str, default="V4_full_care_bridge", choices=list(VALID_ABLATION_MODES))
    parser.add_argument(
        "--supervision",
        type=str,
        default="clinical",
        choices=["clinical", "consensus_upper_mode", "consensus_mean_tie"],
        help="Supervision target for stage loss, empty-mask gating, and validation checkpoint selection",
    )
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k")
    parser.add_argument("--no_pretrained_backbone", action="store_true")
    parser.add_argument("--anatomy_ckpt", type=str, default=None)
    parser.add_argument("--base_ch", type=int, default=48)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4, help="Head base LR (encoder uses 0.25x = 1.25e-4)")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_seg", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--conformal_alpha", type=float, default=0.08)
    parser.add_argument("--single_tooth_only", action="store_true", default=True)
    parser.add_argument("--dev_split_name", type=str, default="dev_2025")
    parser.add_argument("--holdout_split_name", type=str, default="temporal_test_2026")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = select_device(args.device)
    run_dir = os.path.join(args.output_dir, f"{args.ablation}_{args.supervision}_{args.backbone}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"=== CARE-Bridge | Mode={args.ablation} | Supervision={args.supervision} | Backbone={args.backbone} | Device={device} ===")

    oof_keys = ["probs", "y_sup", "y_clin_eval", "y_cons_eval", "masks_pred", "masks_gt"]
    oof_store = {k: [] for k in oof_keys}
    ckpts = []
    t0 = time.time()

    for f in args.folds:
        res_f = train_single_fold(f, args, device, run_dir)
        ckpts.append(res_f["ckpt_path"])
        for k in oof_keys:
            oof_store[k].append(res_f["oof_eval"][k])

    oof_cat = {k: np.concatenate(oof_store[k], axis=0) for k in oof_keys}

    # Split-OOF temperature scaling & conformal risk calibration (fitted strictly on y_sup)
    gate = AsymmetricConformalClinicalGate()
    rng_cal = np.random.default_rng(args.seed)
    perm_oof = rng_cal.permutation(len(oof_cat["y_sup"]))
    half = len(perm_oof) // 2
    idx_temp, idx_conf = perm_oof[:half], perm_oof[half:]

    temp_split = gate.fit_temperature(oof_cat["probs"][idx_temp], oof_cat["y_sup"][idx_temp])
    oof_probs_cal = gate.apply_temperature(oof_cat["probs"], temp_split)
    lam_split = gate.calibrate(oof_probs_cal[idx_conf], oof_cat["y_sup"][idx_conf], alpha=args.conformal_alpha)

    oof_metrics = compute_full_clinical_metrics(
        oof_cat["probs"],
        oof_cat["y_sup"],
        lesion_masks_pred=oof_cat["masks_pred"],
        lesion_masks_gt=oof_cat["masks_gt"],
    )
    oof_metrics["split_oof_temperature_T"] = round(temp_split, 4)
    oof_metrics["split_oof_conformal_lambda"] = round(lam_split, 4)

    # Holdout ensemble evaluation (reporting both logit-averaged MAP and probability-averaged MAP)
    holdout_ds = ClinicalCariesDataset(
        data_root=args.data_root,
        manifest_path=args.manifest_path,
        split_cohort=args.holdout_split_name,
        single_tooth_only=True,
        image_size=args.image_size,
        augment=False,
        supervision_mode=args.supervision,
    )
    summary = {
        "ablation": args.ablation,
        "supervision": args.supervision,
        "backbone": args.backbone,
        "elapsed_sec": round(time.time() - t0, 1),
        "oof_development": oof_metrics,
        "folds": args.folds,
    }

    if len(holdout_ds) > 0:
        holdout_loader = DataLoader(holdout_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_records)
        ens_logits, ens_probs, ens_masks = None, None, None
        ref_eval = None
        for ckpt in ckpts:
            m = CAREBridgeNet(
                ablation_mode=args.ablation,
                backbone=args.backbone,
                base_ch=args.base_ch,
                anatomy_ckpt=args.anatomy_ckpt,
                pretrained_backbone=False,
            ).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
            te = evaluate_loader(m, holdout_loader, device)
            ref_eval = te
            ens_logits = te["logits"] if ens_logits is None else (ens_logits + te["logits"])
            ens_probs = te["probs"] if ens_probs is None else (ens_probs + te["probs"])
            ens_masks = te["masks_pred"] if ens_masks is None else (ens_masks + te["masks_pred"])

        n_m = float(len(ckpts))
        ens_logits /= n_m
        ens_probs /= n_m
        ens_masks /= n_m

        logit_avg_probs = F.softmax(torch.from_numpy(ens_logits), dim=-1).numpy()
        cal_probs_holdout = gate.apply_temperature(ens_probs, temp_split)
        risk_sensitive_preds = gate.bayes_optimal_predict(cal_probs_holdout)
        conformal_sets = gate.construct_prediction_sets(cal_probs_holdout, lam_split)

        summary["holdout_vs_clinical_logit_map"] = compute_full_clinical_metrics(
            logit_avg_probs,
            ref_eval["y_clin_eval"],
            pred_grades=np.argmax(logit_avg_probs, axis=1),
            lesion_masks_pred=ens_masks,
            lesion_masks_gt=ref_eval["masks_gt"],
        )
        summary["holdout_vs_clinical_prob_map"] = compute_full_clinical_metrics(
            ens_probs,
            ref_eval["y_clin_eval"],
            pred_grades=np.argmax(ens_probs, axis=1),
            lesion_masks_pred=ens_masks,
            lesion_masks_gt=ref_eval["masks_gt"],
        )
        summary["holdout_vs_consensus_logit_map"] = compute_full_clinical_metrics(
            logit_avg_probs,
            ref_eval["y_cons_eval"],
            pred_grades=np.argmax(logit_avg_probs, axis=1),
        )
        summary["holdout_vs_clinical_risk_sensitive"] = compute_full_clinical_metrics(
            cal_probs_holdout,
            ref_eval["y_clin_eval"],
            pred_grades=risk_sensitive_preds,
            lesion_masks_pred=ens_masks,
            lesion_masks_gt=ref_eval["masks_gt"],
        )
        summary["holdout_conformal"] = {
            "temperature_T": round(temp_split, 4),
            "lambda_hat": round(lam_split, 4),
            "empirical_set_loss": round(float(np.mean(gate.set_clinical_loss(conformal_sets, ref_eval["y_clin_eval"]))), 4),
            "coverage": round(float(np.mean([y in s for y, s in zip(ref_eval["y_clin_eval"], conformal_sets)])), 4),
            "mean_set_size": round(float(np.mean([len(s) for s in conformal_sets])), 3),
        }

    summary_path = os.path.join(run_dir, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
