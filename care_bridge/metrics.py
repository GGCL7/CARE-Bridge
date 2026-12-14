"""
Clinical Staging, Operative-Threshold & Conditional Discrepancy Metrics for CARE-Bridge.

Computes:
  - Quadratic Weighted Kappa (QWK), 4-stage exact & within-1 accuracy
  - Binary operative-threshold accuracy (G0-G1 vs G2-G3)
  - Sound G0 recall, G0-G1 overcalling (>=G2), moderate G2 undercalling (<G2),
    exact deep G3 recall (==G3), and cross-threshold G3 undercalling (<G2)
  - Plug-in clinical decision loss under the 4x4 asymmetric cost matrix
  - Expected Calibration Error (ECE), Decision Curve Analysis (DCA), and lesion Dice
  - Conditional clinician-discrepancy AUROCs within non-operative (Y <= 1) and deep (Y == 3) strata
"""

from typing import Dict, List, Optional
import numpy as np
from .math_ops import DEFAULT_DENTAL_COST_MATRIX


def binary_auroc_exact(y_true_bin: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    y_true_bin = np.asarray(y_true_bin, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true_bin))
    n_neg = int(np.sum(~y_true_bin))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(y_score, dtype=np.float64)
    n = len(y_score)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and y_score[order[j + 1]] == y_score[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y_true_bin]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / float(n_pos * n_neg))


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    O = np.zeros((n_classes, n_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            O[t, p] += 1.0
    N = O.sum()
    if N == 0:
        return 0.0
    i_idx, j_idx = np.meshgrid(np.arange(n_classes), np.arange(n_classes), indexing="ij")
    W = ((i_idx - j_idx) ** 2) / float((n_classes - 1) ** 2)
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / N
    denom = float(np.sum(W * E))
    return float(1.0 - np.sum(W * O) / denom) if denom > 0 else 0.0


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(y_true)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if b_idx == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / float(N)) * abs(np.mean(accuracies[in_bin]) - np.mean(confidences[in_bin]))
    return float(ece)


def decision_curve_net_benefit(
    operative_prob: np.ndarray,
    operative_gt: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, List[float]]:
    operative_prob = np.asarray(operative_prob, dtype=np.float64)
    operative_gt = np.asarray(operative_gt, dtype=bool)
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.85, 17)
    N = float(len(operative_gt))
    prevalence = float(np.mean(operative_gt))
    nb_model, nb_all, nb_none = [], [], []
    for pt in thresholds:
        pred_pos = operative_prob >= pt
        tp = float(np.sum(pred_pos & operative_gt))
        fp = float(np.sum(pred_pos & (~operative_gt)))
        odds = pt / (1.0 - pt)
        nb_model.append(round((tp / N) - (fp / N) * odds, 5))
        nb_all.append(round(prevalence - (1.0 - prevalence) * odds, 5))
        nb_none.append(0.0)
    return {
        "thresholds": [round(float(t), 3) for t in thresholds],
        "net_benefit_model": nb_model,
        "net_benefit_treat_all": nb_all,
        "net_benefit_treat_none": nb_none,
    }


def compute_full_clinical_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    pred_grades: Optional[np.ndarray] = None,
    lesion_masks_pred: Optional[np.ndarray] = None,
    lesion_masks_gt: Optional[np.ndarray] = None,
    pitfall_over_pred: Optional[np.ndarray] = None,
    human_over_gt: Optional[np.ndarray] = None,
    pitfall_under_pred: Optional[np.ndarray] = None,
    human_under_gt: Optional[np.ndarray] = None,
    cond_over_pred: Optional[np.ndarray] = None,
    cond_under_pred: Optional[np.ndarray] = None,
    human_probs_pred: Optional[np.ndarray] = None,
    human_dist_gt: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    pred_grades = np.argmax(probs, axis=1) if pred_grades is None else np.asarray(pred_grades, dtype=int)

    acc_exact = float(np.mean(pred_grades == y_true))
    acc_off1 = float(np.mean(np.abs(pred_grades - y_true) <= 1))
    thr_acc = float(np.mean((pred_grades >= 2) == (y_true >= 2)))
    qwk = quadratic_weighted_kappa(y_true, pred_grades)
    ece = expected_calibration_error(probs, y_true)
    plugin_loss = float(np.mean(DEFAULT_DENTAL_COST_MATRIX[y_true, pred_grades]))

    mask_gt0 = y_true == 0
    spec_normal = float(np.mean(pred_grades[mask_gt0] == 0)) if np.any(mask_gt0) else float("nan")

    mask_non_op = y_true <= 1
    overcall_rate = float(np.mean(pred_grades[mask_non_op] >= 2)) if np.any(mask_non_op) else float("nan")

    mask_gt2 = y_true == 2
    g2_undercall_rate = float(np.mean(pred_grades[mask_gt2] < 2)) if np.any(mask_gt2) else float("nan")

    mask_gt3 = y_true == 3
    deep_exact_recall = float(np.mean(pred_grades[mask_gt3] == 3)) if np.any(mask_gt3) else float("nan")
    deep_cross_threshold_undercall = float(np.mean(pred_grades[mask_gt3] < 2)) if np.any(mask_gt3) else float("nan")

    dca = decision_curve_net_benefit(probs[:, 2] + probs[:, 3], y_true >= 2)

    res: Dict[str, object] = {
        "N": int(len(y_true)),
        "qwk": round(qwk, 4),
        "threshold_acc_g1_g2": round(thr_acc, 4),
        "acc_4class": round(acc_exact, 4),
        "acc_within_1": round(acc_off1, 4),
        "plugin_decision_loss": round(plugin_loss, 4),
        "ece": round(ece, 4),
        "sound_g0_recall": round(spec_normal, 4) if not np.isnan(spec_normal) else None,
        "g0_g1_overcalling_rate": round(overcall_rate, 4) if not np.isnan(overcall_rate) else None,
        "g2_undercalling_rate": round(g2_undercall_rate, 4) if not np.isnan(g2_undercall_rate) else None,
        "exact_g3_recall": round(deep_exact_recall, 4) if not np.isnan(deep_exact_recall) else None,
        "g3_below_threshold_rate": round(deep_cross_threshold_undercall, 4) if not np.isnan(deep_cross_threshold_undercall) else None,
        "dca_operative_threshold": dca,
    }

    if lesion_masks_pred is not None and lesion_masks_gt is not None:
        carious_idx = np.where(y_true > 0)[0]
        if len(carious_idx) > 0:
            dices = []
            for idx in carious_idx:
                mp = lesion_masks_pred[idx] > 0.5
                mg = lesion_masks_gt[idx] > 0.5
                denom = float(mp.sum() + mg.sum())
                dices.append(2.0 * float(np.logical_and(mp, mg).sum()) / denom if denom > 0 else 1.0)
            res["lesion_dice_on_carious"] = round(float(np.mean(dices)), 4)

    if pitfall_over_pred is not None and human_over_gt is not None:
        auc_over = binary_auroc_exact(np.asarray(human_over_gt) >= 0.4, pitfall_over_pred)
        res["metacog_overcall_trap_auroc"] = round(auc_over, 4) if auc_over is not None else None

    if pitfall_under_pred is not None and human_under_gt is not None:
        auc_under = binary_auroc_exact(np.asarray(human_under_gt) >= 0.4, pitfall_under_pred)
        res["metacog_understage_trap_auroc"] = round(auc_under, 4) if auc_under is not None else None

    score_over_cond = cond_over_pred if cond_over_pred is not None else pitfall_over_pred
    if score_over_cond is not None and human_over_gt is not None and np.any(mask_non_op):
        auc_cond_over = binary_auroc_exact(
            np.asarray(human_over_gt)[mask_non_op] >= 0.4,
            np.asarray(score_over_cond)[mask_non_op],
        )
        res["metacog_overcall_trap_auroc_within_non_op"] = round(auc_cond_over, 4) if auc_cond_over is not None else None

    score_under_cond = cond_under_pred if cond_under_pred is not None else pitfall_under_pred
    if score_under_cond is not None and human_under_gt is not None and np.any(mask_gt3):
        auc_cond_under = binary_auroc_exact(
            np.asarray(human_under_gt)[mask_gt3] >= 0.4,
            np.asarray(score_under_cond)[mask_gt3],
        )
        res["metacog_understage_trap_auroc_within_deep"] = round(auc_cond_under, 4) if auc_cond_under is not None else None

    if human_probs_pred is not None and human_dist_gt is not None:
        p = np.clip(np.asarray(human_probs_pred, dtype=np.float64), 1e-7, 1.0)
        q = np.clip(np.asarray(human_dist_gt, dtype=np.float64), 1e-7, 1.0)
        kl = float(np.mean(np.sum(q * (np.log(q) - np.log(p)), axis=-1)))
        res["human_dist_kl"] = round(kl, 4)

    return res
