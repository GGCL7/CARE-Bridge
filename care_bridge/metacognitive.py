"""
Stop-Gradient Clinician-Error & Cohort Rater-Reliability Modules for CARE-Bridge.

  1. `CohortRaterReliabilityModel`:
     Learns tooth-type-conditioned sensitivity and specificity profiles for R raters,
     anchored by Dawid-Skene Bernoulli negative log-likelihood (`rater_em_nll`).
  2. `HumanPitfallPredictorHead`:
     Stop-gradient auxiliary stream predicting unassisted radiographic panel discrepancies
     (conditional G0-G1 overcalling risk and conditional deep G3 understaging risk) from
     the radiograph and anatomy priors alone at inference time.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


TRAP_DESCRIPTIONS = [
    "Adjacent-tooth lesion spillover (target tooth intact)",
    "Restoration margin / Mach-band halo artefact",
    "Cervical burnout projection attenuation artefact",
    "Enamel superposition masking deep dentine extension",
]


class CohortRaterReliabilityModel(nn.Module):
    def __init__(self, num_raters: int = 5, num_tooth_groups: int = 3):
        super().__init__()
        self.num_raters = num_raters
        self.logit_sens = nn.Parameter(torch.full((num_raters, num_tooth_groups), 1.8))
        self.logit_spec = nn.Parameter(torch.full((num_raters, num_tooth_groups), 2.8))
        self.logit_prior = nn.Parameter(torch.tensor(-3.5))

    @staticmethod
    def covariates_to_tooth_group(covariates: torch.Tensor) -> torch.Tensor:
        is_premolar = covariates[:, 4] > 0.5
        is_molar = covariates[:, 5] > 0.5
        grp = torch.zeros(covariates.shape[0], dtype=torch.long, device=covariates.device)
        grp = torch.where(is_premolar, torch.ones_like(grp), grp)
        grp = torch.where(is_molar, torch.full_like(grp, 2), grp)
        return grp

    def forward(
        self,
        rater_masks: torch.Tensor,
        covariates: torch.Tensor,
        stage_target: torch.Tensor,
        anchor_em_q: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B_sz, R, H, W = rater_masks.shape
        grp = self.covariates_to_tooth_group(covariates)

        sens = torch.sigmoid(self.logit_sens[:, grp]).transpose(0, 1).view(B_sz, R, 1, 1).clamp(1e-4, 1.0 - 1e-4)
        spec = torch.sigmoid(self.logit_spec[:, grp]).transpose(0, 1).view(B_sz, R, 1, 1).clamp(1e-4, 1.0 - 1e-4)

        w_pos = torch.log(sens / (1.0 - spec))
        w_neg = torch.log((1.0 - sens) / spec)

        logit_q = self.logit_prior + torch.sum(
            rater_masks * w_pos + (1.0 - rater_masks) * w_neg, dim=1, keepdim=True
        )
        q_raw = torch.sigmoid(logit_q)

        is_carious = (stage_target > 0).to(rater_masks.dtype).view(B_sz, 1, 1, 1)
        consensus_q = q_raw * is_carious

        z_ref = (anchor_em_q if anchor_em_q is not None else rater_masks.mean(dim=1, keepdim=True)).detach()
        log_p_given_1 = rater_masks * torch.log(sens) + (1.0 - rater_masks) * torch.log(1.0 - sens)
        log_p_given_0 = rater_masks * torch.log(1.0 - spec) + (1.0 - rater_masks) * torch.log(spec)
        prior_p = torch.sigmoid(self.logit_prior).clamp(1e-4, 1.0 - 1e-4)
        log_prior_term = z_ref * torch.log(prior_p) + (1.0 - z_ref) * torch.log(1.0 - prior_p)
        expected_ll = (z_ref * log_p_given_1 + (1.0 - z_ref) * log_p_given_0).mean(dim=1, keepdim=True) + log_prior_term
        em_nll = -(expected_ll * is_carious).sum() / (is_carious.sum() * H * W).clamp_min(1.0)

        logit_r = self.logit_prior + rater_masks * w_pos + (1.0 - rater_masks) * w_neg
        p_r = torch.sigmoid(logit_r).clamp(1e-6, 1.0 - 1e-6)
        p_bar = p_r.mean(dim=1, keepdim=True).clamp(1e-6, 1.0 - 1e-6)
        h_bar = -(p_bar * torch.log(p_bar) + (1.0 - p_bar) * torch.log(1.0 - p_bar))
        h_ind = -(p_r * torch.log(p_r) + (1.0 - p_r) * torch.log(1.0 - p_r)).mean(dim=1, keepdim=True)
        u_epis = (h_bar - h_ind).clamp_min(0.0) * is_carious

        return {
            "consensus_q": consensus_q,
            "u_epistemic": u_epis,
            "rater_em_nll": em_nll,
            "rater_sens": sens.squeeze(-1).squeeze(-1),
            "rater_spec": spec.squeeze(-1).squeeze(-1),
        }


class HumanPitfallPredictorHead(nn.Module):
    def __init__(self, vis_dim: int = 128, cov_dim: int = 7, hidden_dim: int = 128, enable_opmiss_head: bool = False):
        super().__init__()
        self.enable_opmiss_head = bool(enable_opmiss_head)
        in_dim = vis_dim + 4 + cov_dim
        self.human_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.human_dist_logits = nn.Linear(hidden_dim // 2, 4)
        self.cond_overcall_logit = nn.Linear(hidden_dim // 2, 1)
        self.cond_understage_logit = nn.Linear(hidden_dim // 2, 1)
        if self.enable_opmiss_head:
            self.cond_opmiss_logit = nn.Linear(hidden_dim // 2, 1)
        self.trap_attr_scale = nn.Linear(4, 4)
        nn.init.eye_(self.trap_attr_scale.weight)
        nn.init.zeros_(self.trap_attr_scale.bias)

    @staticmethod
    def compute_physical_illusion_cues(
        unmasked_raw_lesion_prob: torch.Tensor,
        deficit_map: torch.Tensor,
        anatomy: Dict[str, torch.Tensor],
        eta_pulp: torch.Tensor,
    ) -> torch.Tensor:
        _, _, H, _ = deficit_map.shape
        m_adj = anatomy["adjacent_teeth_mask"]
        m_rest = anatomy["restoration_mask"]
        m_tgt = anatomy["target_tooth_mask"]

        adj_denom = m_adj.sum(dim=(-2, -1)).clamp_min(8.0)
        cue_adj = ((unmasked_raw_lesion_prob * m_adj).sum(dim=(-2, -1)) / adj_denom).clamp(0.0, 1.0)

        rest_dil = F.max_pool2d(m_rest, kernel_size=9, stride=1, padding=4)
        rest_halo = (rest_dil - m_rest).clamp(0.0, 1.0) * m_tgt
        cue_rest = (rest_halo.amax(dim=(-2, -1)) * torch.sigmoid(deficit_map * rest_halo).amax(dim=(-2, -1))).clamp(0.0, 1.0)

        yy = torch.linspace(0.0, 1.0, H, device=deficit_map.device, dtype=deficit_map.dtype).view(1, 1, H, 1)
        cej_band = torch.exp(-((yy - 0.50) ** 2) / (2.0 * 0.08 ** 2)) * m_tgt
        cej_denom = cej_band.sum(dim=(-2, -1)).clamp_min(8.0)
        cue_cerv = (torch.sigmoid(deficit_map - 0.5) * cej_band).sum(dim=(-2, -1)) / cej_denom

        mean_tgt_def = (torch.relu(deficit_map) * m_tgt).sum(dim=(-2, -1)) / m_tgt.sum(dim=(-2, -1)).clamp_min(8.0)
        cue_occult = (eta_pulp * torch.exp(-0.5 * mean_tgt_def)).clamp(0.0, 1.0)

        return torch.cat([cue_adj, cue_rest, cue_cerv, cue_occult], dim=-1)

    def forward(
        self,
        context_embed: torch.Tensor,
        covariates: torch.Tensor,
        physical_cues: torch.Tensor,
        clinical_probs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h = self.human_net(torch.cat([context_embed, physical_cues, covariates], dim=-1))
        human_probs = F.softmax(self.human_dist_logits(h), dim=-1)

        cond_over = torch.sigmoid(self.cond_overcall_logit(h))
        cond_under = torch.sigmoid(self.cond_understage_logit(h))
        if self.enable_opmiss_head:
            cond_opmiss = torch.sigmoid(self.cond_opmiss_logit(h))
        else:
            cond_opmiss = (human_probs[:, 0:1] + human_probs[:, 1:2]).clamp(0.0, 1.0)

        c_det = clinical_probs.detach()
        p_clin_non_op = c_det[:, 0:1] + c_det[:, 1:2]
        p_clin_op = c_det[:, 2:3] + c_det[:, 3:4]
        p_clin_deep = c_det[:, 3:4]
        joint_over = (p_clin_non_op * cond_over).clamp(0.0, 1.0)
        joint_opmiss = (p_clin_op * cond_opmiss).clamp(0.0, 1.0)
        joint_under = (p_clin_deep * cond_under).clamp(0.0, 1.0)

        trap_weights = F.softmax(self.trap_attr_scale(physical_cues), dim=-1)

        return {
            "human_probs": human_probs,
            "cond_overcall_prob": cond_over.squeeze(-1),
            "cond_opmiss_prob": cond_opmiss.squeeze(-1),
            "cond_understage_prob": cond_under.squeeze(-1),
            "pitfall_overcall_prob": joint_over.squeeze(-1),
            "pitfall_opmiss_prob": joint_opmiss.squeeze(-1),
            "pitfall_understage_prob": joint_under.squeeze(-1),
            "cond_opmiss_supervised": self.enable_opmiss_head,
            "trap_attribution": trap_weights,
            "physical_cues": physical_cues,
        }

    @staticmethod
    def format_metacognitive_explanation(
        pitfall_over: float,
        pitfall_under: float,
        trap_weights: List[float],
    ) -> Dict[str, object]:
        if pitfall_over >= 0.30:
            fp_idx = int(max([0, 1, 2], key=lambda k: trap_weights[k]))
            return {
                "has_illusion_alert": True,
                "illusion_type": "RESTORATION_OR_BURNOUT_OVERCALL_ALERT",
                "illusion_risk_pct": round(pitfall_over * 100.0, 1),
                "dominant_mechanism": TRAP_DESCRIPTIONS[fp_idx],
            }
        if pitfall_under >= 0.30:
            return {
                "has_illusion_alert": True,
                "illusion_type": "OCCULT_DEEP_CARIES_ALERT",
                "illusion_risk_pct": round(pitfall_under * 100.0, 1),
                "dominant_mechanism": TRAP_DESCRIPTIONS[3],
            }
        return {
            "has_illusion_alert": False,
            "illusion_type": "ALIGNED",
            "illusion_risk_pct": round(max(pitfall_over, pitfall_under) * 100.0, 1),
            "dominant_mechanism": "No dominant radiographic artefact alert",
        }
