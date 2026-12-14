"""
Prompt-Conditioned Multi-Structure Dental Anatomy Parser (`DentalAnatomyParser`).

Predicts four anatomical structures at full spatial resolution from a 2-channel input
`[radiograph, spatial_tooth_gaussian_prompt]`:
  - Channel 0: Target tooth structure (`target_tooth_mask`)
  - Channel 1: Dental pulp chamber & root canal space (`pulp_mask`)
  - Channel 2: Existing radiopaque restorations / crowns / obturation (`restoration_mask`)
  - Channel 3: Adjacent teeth hard tissue (`adjacent_teeth_mask`, intra-image exposure reference)
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnatomyConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DentalAnatomyParser(nn.Module):
    """
    Lightweight prompt-conditioned anatomical U-Net (2 channels in, 4 channels out).

    Can be pretrained on public non-caries dental anatomy/restoration annotations via
    `pretrain_anatomy_parser.py` and frozen via `load_pretrained(ckpt_path, freeze=True)`,
    or blended with morphological radiodensity priors when no Stage-0 checkpoint is provided.
    """

    def __init__(self, base_ch: int = 24):
        super().__init__()
        self.e1 = AnatomyConvBlock(2, base_ch)
        self.e2 = AnatomyConvBlock(base_ch, base_ch * 2)
        self.e3 = AnatomyConvBlock(base_ch * 2, base_ch * 4)

        self.u2 = AnatomyConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.u1 = AnatomyConvBlock(base_ch * 2 + base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, 4, kernel_size=1)
        self.is_pretrained_loaded: bool = False
        self.pretrained_channels = (True, True, True, True)

    def load_pretrained(self, ckpt_path: str, map_location: str = "cpu", freeze: bool = True):
        state = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        if "state_dict" in state:
            self.pretrained_channels = tuple(state.get("trained_channels", (True,) * 4))
            state = state["state_dict"]
        self.load_state_dict(state, strict=True)
        self.is_pretrained_loaded = True
        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    @staticmethod
    def build_tooth_prompt(
        batch_size: int,
        height: int,
        width: int,
        center_x: torch.Tensor,
        is_upper_arch: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Creates a smooth 2D Gaussian spatial prompt centered on the queried target tooth."""
        yy = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype).view(1, 1, height, 1)
        xx = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype).view(1, 1, 1, width)
        cx = center_x.view(batch_size, 1, 1, 1).to(device=device, dtype=dtype)
        cy = torch.where(
            is_upper_arch.view(batch_size, 1, 1, 1) > 0,
            torch.tensor(0.62, device=device, dtype=dtype),
            torch.tensor(0.38, device=device, dtype=dtype),
        )
        return torch.exp(-((xx - cx) ** 2) / (2.0 * 0.16 ** 2) - ((yy - cy) ** 2) / (2.0 * 0.28 ** 2))

    @staticmethod
    def multi_scale_soft_distance(prob_mask: torch.Tensor) -> torch.Tensor:
        """Differentiable multi-scale soft distance field d(u) in [0, 1] to structure `prob_mask`."""
        occupancy = prob_mask.clamp(0.0, 1.0)
        scales = [3, 7, 15, 31, 63]
        prox = occupancy
        cur = occupancy
        for k in scales:
            pad = k // 2
            cur = F.max_pool2d(cur, kernel_size=k, stride=1, padding=pad)
            prox = prox + cur
        prox = prox / float(len(scales) + 1)
        return (1.0 - prox).clamp(0.0, 1.0)

    def forward(
        self,
        image: torch.Tensor,
        center_x: torch.Tensor,
        is_upper_arch: torch.Tensor,
        fallback_priors: Optional[Dict[str, torch.Tensor]] = None,
        logits_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B_sz, _, H, W = image.shape
        prompt = self.build_tooth_prompt(
            B_sz, H, W, center_x, is_upper_arch, image.device, image.dtype
        )
        x = torch.cat([image, prompt], dim=1)

        f1 = self.e1(x)
        f2 = self.e2(F.avg_pool2d(f1, 2))
        f3 = self.e3(F.avg_pool2d(f2, 2))

        d2 = self.u2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        logits = self.head(d1)
        if logits_only:
            return {"anatomy_logits": logits}
        probs = torch.sigmoid(logits)

        m_tooth = probs[:, 0:1]
        m_pulp = probs[:, 1:2]
        m_rest = probs[:, 2:3]
        m_adj = probs[:, 3:4]

        if (not self.is_pretrained_loaded) and (fallback_priors is not None):
            alpha = 0.25 if self.training else 0.20
            m_tooth = (1.0 - alpha) * fallback_priors["target_tooth_mask"] + alpha * m_tooth
            m_rest = (1.0 - alpha) * fallback_priors["restoration_mask"] + alpha * m_rest
            adj_prior = (fallback_priors["ref_hard_tissue_mask"] * (1.0 - fallback_priors["target_tooth_mask"])).clamp(0.0, 1.0)
            m_adj = (1.0 - alpha) * adj_prior + alpha * m_adj
            d_pulp = (1.0 - alpha) * fallback_priors["dist_pulp"] + alpha * self.multi_scale_soft_distance(m_pulp)
            d_surf = fallback_priors["dist_surface"]
        else:
            if not self.pretrained_channels[3] and fallback_priors is not None:
                m_adj = (
                    fallback_priors["ref_hard_tissue_mask"]
                    * (1.0 - fallback_priors["target_tooth_mask"])
                ).clamp(0.0, 1.0)
            d_pulp = self.multi_scale_soft_distance(m_pulp)
            air_prob = 1.0 - (m_tooth + m_adj).clamp(0.0, 1.0)
            d_surf = self.multi_scale_soft_distance(air_prob)

        ref_intact = ((m_tooth + m_adj).clamp(0.0, 1.0) * (1.0 - m_rest)).clamp(0.0, 1.0)

        return {
            "anatomy_logits": logits,
            "target_tooth_mask": m_tooth,
            "pulp_mask": m_pulp,
            "restoration_mask": m_rest,
            "adjacent_teeth_mask": m_adj,
            "ref_hard_tissue_mask": ref_intact,
            "dist_pulp": d_pulp,
            "dist_surface": d_surf,
        }
