"""
Multi-Stream Loss Criterion for CARE-Bridge (`CAREBridgeCriterion`).

Supports both clinical-stage supervision (`y_clin`) and strict zero-clinical-exposure
radiographic-consensus supervision (`y_cons` via `supervision_target="consensus"`).
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .math_ops import DEFAULT_DENTAL_COST_MATRIX


class CAREBridgeCriterion(nn.Module):
    def __init__(
        self,
        ablation_mode: str = "V4_full_care_bridge",
        supervision_target: str = "auto",
        lambda_seg: float = 1.0,
        lambda_ordinal: float = 1.0,
        lambda_clinical_cost: float = 0.35,
        lambda_brier: float = 0.25,
        lambda_metacog: float = 0.40,
        lambda_rater_em: float = 0.25,
        boundary_weights: Tuple[float, float, float] = (1.2, 1.5, 1.2),
        class_balance_weights: Tuple[float, float, float, float] = (1.35, 1.55, 1.15, 0.75),
        force_metacog: bool = False,
    ):
        super().__init__()
        assert supervision_target in ("auto", "clinical", "consensus")
        self.ablation_mode = ablation_mode
        self.use_consensus = (
            (ablation_mode == "V0_naive_radiographic")
            if supervision_target == "auto"
            else (supervision_target == "consensus")
        )
        self.lambda_seg = lambda_seg
        self.lambda_ordinal = lambda_ordinal
        self.lambda_clinical_cost = (
            lambda_clinical_cost if ablation_mode == "V4_full_care_bridge" else 0.15
        )
        self.lambda_brier = lambda_brier
        # Disable clinical-error heads automatically under strict zero-clinical-exposure consensus training
        self.lambda_metacog = (
            0.0
            if self.use_consensus
            else (
                lambda_metacog
                if (force_metacog or ablation_mode in ("V3_metacognitive", "V4_full_care_bridge"))
                else 0.0
            )
        )
        self.lambda_rater_em = (
            lambda_rater_em if ablation_mode in ("V3_metacognitive", "V4_full_care_bridge") else 0.0
        )
        self.register_buffer("boundary_weights", torch.tensor(boundary_weights, dtype=torch.float32))
        self.register_buffer("class_weights", torch.tensor(class_balance_weights, dtype=torch.float32))
        self.register_buffer("cost_matrix", torch.tensor(DEFAULT_DENTAL_COST_MATRIX, dtype=torch.float32))

    def segmentation_loss(
        self,
        lesion_logits: torch.Tensor,
        consensus_q: torch.Tensor,
        u_epistemic: Optional[torch.Tensor] = None,
        sample_sup_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_tgt = consensus_q.detach()
        if u_epistemic is not None:
            norm_epis = (u_epistemic.detach() / 0.69314718).clamp(0.0, 1.0)
            pixel_weight = 1.0 - 0.65 * norm_epis
        else:
            pixel_weight = torch.ones_like(q_tgt)

        bce_map = F.binary_cross_entropy_with_logits(lesion_logits, q_tgt, reduction="none")
        per_sample_bce = (bce_map * pixel_weight).mean(dim=(1, 2, 3))

        probs = torch.sigmoid(lesion_logits)
        inter = (probs * q_tgt * pixel_weight).sum(dim=(1, 2, 3))
        denom = ((probs + q_tgt) * pixel_weight).sum(dim=(1, 2, 3)) + 1.0
        per_sample_dice = 1.0 - (2.0 * inter + 1.0) / denom
        per_sample_seg = 0.5 * per_sample_bce + 0.5 * per_sample_dice
        if sample_sup_weight is not None:
            sw = sample_sup_weight.to(per_sample_seg.dtype)
            sw = sw / sw.mean().clamp_min(1e-6)
            return (per_sample_seg * sw).mean()
        return per_sample_seg.mean()

    def ordinal_and_cost_loss(
        self,
        exceedance_probs: torch.Tensor,
        class_probs: torch.Tensor,
        y_target: torch.Tensor,
        sample_sup_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        eps = 1e-7
        exc = exceedance_probs.clamp(eps, 1.0 - eps)
        thresholds = torch.tensor([1, 2, 3], device=y_target.device).unsqueeze(0)
        targets_exc = (y_target.unsqueeze(1) >= thresholds).to(exc.dtype)

        sample_w = self.class_weights.to(exc.dtype)[y_target]
        if sample_sup_weight is not None:
            ext_w = sample_sup_weight.to(exc.dtype)
            ext_w = ext_w / ext_w.mean().clamp_min(1e-6)
            sample_w = sample_w * ext_w
        else:
            ext_w = torch.ones_like(sample_w)

        bce_exc = -(targets_exc * torch.log(exc) + (1.0 - targets_exc) * torch.log(1.0 - exc))
        bw = self.boundary_weights.to(exc.dtype).unsqueeze(0)
        loss_ord = ((bce_exc * bw).mean(dim=-1) * sample_w).mean()

        ce_4 = -torch.log(class_probs.clamp(eps, 1.0)[torch.arange(len(y_target), device=y_target.device), y_target])
        loss_ce = (ce_4 * sample_w).mean()

        row_costs = self.cost_matrix.to(class_probs.dtype)[y_target]
        loss_cost = (torch.sum(row_costs * class_probs, dim=-1) * sample_w).mean()

        one_hot = F.one_hot(y_target, num_classes=4).to(class_probs.dtype)
        loss_brier = (torch.sum((class_probs - one_hot) ** 2, dim=-1) * ext_w).mean()

        return {
            "loss_ordinal": 0.65 * loss_ord + 0.35 * loss_ce,
            "loss_clinical_cost": loss_cost,
            "loss_brier": loss_brier,
        }

    def metacognitive_loss(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        valid = batch["has_human_panel"]
        if float(valid.sum().item()) < 1e-3:
            return torch.tensor(0.0, device=valid.device, dtype=outputs["probs"].dtype)

        eps = 1e-7
        y_clin = batch["severity"]

        q_hum_pred = outputs["human_probs"].clamp(eps, 1.0)
        ce_hum = -torch.sum(batch["human_dist"] * torch.log(q_hum_pred), dim=-1)
        loss_hum = torch.sum(ce_hum * valid) / valid.sum().clamp_min(1.0)

        mask_over = valid * (y_clin <= 1).to(valid.dtype)
        if float(mask_over.sum().item()) > 0.5:
            p_over = outputs["cond_overcall_prob"].clamp(eps, 1.0 - eps)
            y_over = batch["human_overcall_rate"]
            bce_over = -(y_over * torch.log(p_over) + (1.0 - y_over) * torch.log(1.0 - p_over))
            loss_over = torch.sum(bce_over * mask_over) / mask_over.sum().clamp_min(1.0)
        else:
            loss_over = torch.tensor(0.0, device=valid.device, dtype=outputs["probs"].dtype)

        mask_under = valid * (y_clin == 3).to(valid.dtype)
        if float(mask_under.sum().item()) > 0.5:
            p_under = outputs["cond_understage_prob"].clamp(eps, 1.0 - eps)
            y_under = batch["human_understage_rate"]
            bce_under = -(y_under * torch.log(p_under) + (1.0 - y_under) * torch.log(1.0 - p_under))
            loss_under = torch.sum(bce_under * mask_under) / mask_under.sum().clamp_min(1.0)
        else:
            loss_under = torch.tensor(0.0, device=valid.device, dtype=outputs["probs"].dtype)

        loss_opmiss = torch.tensor(0.0, device=valid.device, dtype=outputs["probs"].dtype)
        if outputs.get("cond_opmiss_supervised", False) and "cond_opmiss_prob" in outputs:
            mask_op = valid * (y_clin >= 2).to(valid.dtype)
            if float(mask_op.sum().item()) > 0.5:
                p_opm = outputs["cond_opmiss_prob"].clamp(eps, 1.0 - eps)
                y_opm = (
                    batch["human_opmiss_rate"]
                    if "human_opmiss_rate" in batch
                    else (batch["human_dist"][:, 0] + batch["human_dist"][:, 1]).clamp(0.0, 1.0)
                )
                g2_boost = torch.where(y_clin == 2, torch.full_like(mask_op, 1.5), torch.ones_like(mask_op))
                w_op = mask_op * g2_boost
                bce_opm = -(y_opm * torch.log(p_opm) + (1.0 - y_opm) * torch.log(1.0 - p_opm))
                loss_opmiss = torch.sum(bce_opm * w_op) / w_op.sum().clamp_min(1.0)

        return loss_hum + loss_over + loss_under + loss_opmiss

    def forward(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        y_sup = batch["human_majority_grade"] if self.use_consensus else batch["severity"]
        sup_w = batch.get("sample_sup_weight", None)

        if self.ablation_mode in ("V3_metacognitive", "V4_full_care_bridge") and "learned_consensus_q" in outputs:
            q_sup = 0.5 * batch["consensus_q"] + 0.5 * outputs["learned_consensus_q"].detach()
            u_sup = 0.5 * batch["u_epistemic"] + 0.5 * outputs["learned_u_epistemic"].detach()
            l_rater_em = outputs["rater_em_nll"]
        else:
            q_sup = batch["consensus_q"]
            u_sup = batch["u_epistemic"]
            l_rater_em = torch.tensor(0.0, device=y_sup.device, dtype=outputs["probs"].dtype)

        l_seg = (
            self.segmentation_loss(outputs["lesion_logits"], q_sup, u_sup, sample_sup_weight=sup_w)
            if self.lambda_seg > 0
            else torch.tensor(0.0, device=y_sup.device, dtype=outputs["probs"].dtype)
        )
        ord_dict = self.ordinal_and_cost_loss(outputs["exceedance"], outputs["probs"], y_sup, sample_sup_weight=sup_w)
        l_meta = (
            self.metacognitive_loss(outputs, batch)
            if self.lambda_metacog > 0
            else torch.tensor(0.0, device=y_sup.device, dtype=outputs["probs"].dtype)
        )

        total = (
            self.lambda_seg * l_seg
            + self.lambda_ordinal * ord_dict["loss_ordinal"]
            + self.lambda_clinical_cost * ord_dict["loss_clinical_cost"]
            + self.lambda_brier * ord_dict["loss_brier"]
            + self.lambda_metacog * l_meta
            + self.lambda_rater_em * l_rater_em
        )
        return {
            "loss_total": total,
            "loss_seg": l_seg,
            "loss_metacog": l_meta,
            "loss_rater_em": l_rater_em,
            **ord_dict,
        }
