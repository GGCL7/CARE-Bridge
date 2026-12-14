"""
CARE-Bridge Architecture (`CAREBridgeNet`).

Architectural properties:
  1. Single-channel [0, 1] radiograph input stem across all ablation modes (`V0`..`V4`),
     preserving ImageNet-22k pretrained backbone weights (`convnext_small.fb_in22k`, etc.).
  2. Zero-initialized late residual anatomy fusion (`AnatomyFeatureModulator`) injecting
     bounded physical & anatomical maps `[tanh(deficit/3), tanh(flux*2), tgt, pulp, rest, adj]`.
  3. Soft target-tooth attention pooling (`0.35 + 0.65 * tgt_mask`) coupled with a strictly
     monotone cumulative-link ordinal head (`MonotoneClinicalOrdinalHead`).
  4. Stop-gradient clinician-error risk stream (`HumanPitfallPredictorHead`) and cohort
     Dawid-Skene reliability layer (`CohortRaterReliabilityModel`).
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .anatomy_parser import DentalAnatomyParser
from .math_ops import (
    DifferentiablePulpFluxConv,
    MonotoneClinicalOrdinalHead,
    beer_lambert_axial_normalize,
    compute_pulp_invasion_ratio,
)
from .metacognitive import CohortRaterReliabilityModel, HumanPitfallPredictorHead

VALID_ABLATION_MODES = (
    "V0_naive_radiographic",
    "V1_clinical_base",
    "V2_anatomy_calibrated",
    "V3_metacognitive",
    "V4_full_care_bridge",
)


class ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.proj(x))


class BuiltinResUNetFPN(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 32):
        super().__init__()
        self.enc1 = ConvResBlock(in_ch, base_ch)
        self.enc2 = ConvResBlock(base_ch, base_ch * 2)
        self.enc3 = ConvResBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ConvResBlock(base_ch * 4, base_ch * 8)

        self.up3 = ConvResBlock(base_ch * 8 + base_ch * 4, base_ch * 4)
        self.up2 = ConvResBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up1 = ConvResBlock(base_ch * 2 + base_ch, base_ch)
        self.out_dim = base_ch
        self.bottleneck_dim = base_ch * 8

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))

        d3 = self.up3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return d1, e4


class TimmUNetAdapter(nn.Module):
    def __init__(self, backbone_name: str, in_ch: int = 1, out_ch: int = 48, img_size: int = 384, pretrained: bool = True):
        super().__init__()
        import inspect
        import timm

        create_kw = dict(pretrained=pretrained, features_only=True, in_chans=in_ch)
        try:
            fn_cls = timm.models.registry.model_entrypoint(backbone_name)
            sig = inspect.signature(fn_cls)
            if "img_size" in sig.parameters or any(k in backbone_name.lower() for k in ("swin", "vit", "eva", "deit")):
                create_kw["img_size"] = img_size
            if "dynamic_img_pad" in sig.parameters and any(k in backbone_name.lower() for k in ("swin", "vit", "eva")):
                create_kw["dynamic_img_pad"] = True
        except Exception:
            if any(k in backbone_name.lower() for k in ("swin", "vit", "eva", "deit")):
                create_kw["img_size"] = img_size

        self.pretrained_loaded = False
        try:
            self.encoder = timm.create_model(backbone_name, **create_kw)
            self.pretrained_loaded = bool(pretrained)
        except Exception as err:
            if pretrained:
                print(f"[TimmUNetAdapter] Warning: pretrained weights unavailable offline for {backbone_name} ({err}); falling back to random initialization.", flush=True)
                create_kw["pretrained"] = False
                self.encoder = timm.create_model(backbone_name, **create_kw)
            else:
                raise

        chs = list(self.encoder.feature_info.channels())
        self.expected_channels = chs
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_ch, 1) for c in chs])
        self.smooth = ConvResBlock(out_ch * len(chs), out_ch)
        self.out_dim = out_ch
        self.bottleneck_dim = chs[-1]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = x.shape[-2:]
        raw_feats = self.encoder(x)
        feats = []
        for f, exp_c in zip(raw_feats, self.expected_channels):
            if f.ndim == 4 and f.shape[1] != exp_c and f.shape[-1] == exp_c:
                f = f.permute(0, 3, 1, 2).contiguous()
            feats.append(f)
        ups = [
            F.interpolate(lat(f), size=(H, W), mode="bilinear", align_corners=False)
            for lat, f in zip(self.lateral, feats)
        ]
        return self.smooth(torch.cat(ups, dim=1)), feats[-1]


class AnatomyFeatureModulator(nn.Module):
    """Zero-initialized late residual fusion block for 6 bounded physical/anatomical maps."""

    def __init__(self, feat_dim: int, anat_ch: int = 6):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(feat_dim + anat_ch, feat_dim, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, feat_dim), feat_dim),
            nn.GELU(),
            nn.Conv2d(feat_dim, feat_dim, 1, bias=True),
        )
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, dec_feat: torch.Tensor, anat_stack: torch.Tensor) -> torch.Tensor:
        return dec_feat + self.res_scale * self.block(torch.cat([dec_feat, anat_stack], dim=1))


class CAREBridgeNet(nn.Module):
    def __init__(
        self,
        ablation_mode: str = "V4_full_care_bridge",
        backbone: str = "builtin_resunet",
        base_ch: int = 32,
        cov_dim: int = 7,
        anatomy_ckpt: Optional[str] = None,
        enable_opmiss_head: bool = False,
        detach_pitfall_context: bool = True,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        assert ablation_mode in VALID_ABLATION_MODES, f"Unknown ablation_mode: {ablation_mode}"
        self.ablation_mode = ablation_mode
        self.enable_opmiss_head = bool(enable_opmiss_head)
        self.detach_pitfall_context = bool(detach_pitfall_context)
        self.use_anatomy_calibration = ablation_mode in (
            "V2_anatomy_calibrated",
            "V3_metacognitive",
            "V4_full_care_bridge",
        )
        self.use_metacognitive = ablation_mode in (
            "V3_metacognitive",
            "V4_full_care_bridge",
        )

        self.anatomy_parser = DentalAnatomyParser(base_ch=24)
        if anatomy_ckpt:
            self.anatomy_parser.load_pretrained(anatomy_ckpt, freeze=True)

        self.pulp_flux = DifferentiablePulpFluxConv(sigma=1.2)
        if backbone == "builtin_resunet":
            self.backbone = BuiltinResUNetFPN(in_ch=1, base_ch=base_ch)
        elif backbone.startswith("foundation_"):
            from .baselines import FoundationViTAdapter
            self.backbone = FoundationViTAdapter(
                backbone_key=backbone, in_ch=1, out_ch=base_ch, pretrained=pretrained_backbone
            )
        else:
            self.backbone = TimmUNetAdapter(
                backbone_name=backbone, in_ch=1, out_ch=base_ch, pretrained=pretrained_backbone
            )

        feat_dim = self.backbone.out_dim
        self.anat_modulator = AnatomyFeatureModulator(feat_dim=feat_dim, anat_ch=6)
        self.raw_lesion_head = nn.Conv2d(feat_dim, 1, kernel_size=1)
        self.lesion_bias = nn.Parameter(torch.tensor(-2.0))

        self.vis_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.context_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        if self.use_anatomy_calibration:
            self.ordinal_head = MonotoneClinicalOrdinalHead(
                vis_dim=128, cov_dim=cov_dim, hidden_dim=128
            )
        else:
            self.naive_cls_head = nn.Linear(128, 4)

        self.rater_reliability = CohortRaterReliabilityModel(num_raters=5, num_tooth_groups=3)
        self.pitfall_head = HumanPitfallPredictorHead(
            vis_dim=128, cov_dim=cov_dim, hidden_dim=128, enable_opmiss_head=self.enable_opmiss_head
        )

    def get_param_groups(self, base_lr: float) -> list:
        """Differential learning rates: 0.25x for pretrained CNN/Swin backbone, 0.15x for ViT foundation."""
        backbone_params, head_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("backbone.encoder"):
                backbone_params.append(p)
            else:
                head_params.append(p)
        backbone_lr_mult = (
            0.15
            if isinstance(getattr(self, "backbone", None), nn.Module)
            and self.backbone.__class__.__name__ == "FoundationViTAdapter"
            else 0.25
        )
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": base_lr * backbone_lr_mult})
        if head_params:
            groups.append({"params": head_params, "lr": base_lr})
        return groups

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        img = batch["image"]
        covariates = batch["covariates"]
        B_sz = img.shape[0]

        center_x = batch.get("center_x", torch.full((B_sz,), 0.5, device=img.device, dtype=img.dtype))
        is_upper = (covariates[:, 1] > 0).to(img.dtype)

        fallback_priors = {
            "target_tooth_mask": batch["target_tooth_mask"],
            "restoration_mask": batch["restoration_mask"],
            "ref_hard_tissue_mask": batch["ref_hard_tissue_mask"],
            "dist_pulp": batch["dist_pulp"],
            "dist_surface": batch["dist_surface"],
        }
        anat = self.anatomy_parser(img, center_x, is_upper, fallback_priors=fallback_priors)

        tgt_mask = anat["target_tooth_mask"]
        pulp_mask = anat["pulp_mask"]
        rest_mask = anat["restoration_mask"]
        adj_mask = anat["adjacent_teeth_mask"]
        ref_mask = anat["ref_hard_tissue_mask"]
        dist_pulp = anat["dist_pulp"]
        dist_surf = anat["dist_surface"]

        raw_deficit = beer_lambert_axial_normalize(img, ref_mask)
        deficit_b = torch.tanh(raw_deficit / 3.0)
        flux_b = torch.tanh(self.pulp_flux(deficit_b, dist_pulp) * 2.0)

        dec_feat, _ = self.backbone(img)
        unmasked_raw_prob = torch.sigmoid(self.raw_lesion_head(dec_feat) + self.lesion_bias)

        if self.use_anatomy_calibration:
            anat_stack = torch.cat([deficit_b, flux_b, tgt_mask, pulp_mask, rest_mask, adj_mask], dim=1)
            fused_feat = self.anat_modulator(dec_feat, anat_stack)
            clean_logits = self.raw_lesion_head(fused_feat) + self.lesion_bias
            pool_mask = 0.35 + 0.65 * tgt_mask
        else:
            fused_feat = dec_feat
            clean_logits = self.raw_lesion_head(dec_feat) + self.lesion_bias
            pool_mask = torch.ones_like(tgt_mask)

        lesion_prob = torch.sigmoid(clean_logits)

        denom_mask = pool_mask.sum(dim=(-2, -1)).clamp_min(1.0)
        mean_pool = (fused_feat * pool_mask).sum(dim=(-2, -1)) / denom_mask
        att_weights = lesion_prob * pool_mask
        lesion_pool = (fused_feat * att_weights).sum(dim=(-2, -1)) / att_weights.sum(dim=(-2, -1)).clamp_min(1e-4)
        vis_embed = self.vis_proj(torch.cat([mean_pool, lesion_pool], dim=-1))

        eta = compute_pulp_invasion_ratio(lesion_prob, dist_surf, dist_pulp, pool_mask)

        if self.use_anatomy_calibration:
            ord_out = self.ordinal_head(vis_embed, eta, covariates)
            probs = ord_out["probs"]
            exceedance = ord_out["exceedance"]
            raw_logits = torch.log(probs.clamp_min(1e-12))
        else:
            raw_logits = self.naive_cls_head(vis_embed)
            probs = F.softmax(raw_logits, dim=-1)
            exceedance = torch.stack(
                [probs[:, 1:].sum(-1), probs[:, 2:].sum(-1), probs[:, 3]], dim=-1
            )

        src_feat = dec_feat.detach() if self.detach_pitfall_context else dec_feat
        global_mean = src_feat.mean(dim=(-2, -1))
        global_max = src_feat.amax(dim=(-2, -1))
        ctx_embed = self.context_proj(torch.cat([global_mean, global_max], dim=-1))

        phys_cues = self.pitfall_head.compute_physical_illusion_cues(
            unmasked_raw_prob.detach() if self.detach_pitfall_context else unmasked_raw_prob,
            deficit_b,
            anat,
            eta.detach() if self.detach_pitfall_context else eta,
        )
        pitfall_out = self.pitfall_head(ctx_embed, covariates, phys_cues, probs)

        out = {
            "lesion_logits": clean_logits,
            "lesion_prob": lesion_prob,
            "logits": raw_logits,
            "probs": probs,
            "exceedance": exceedance,
            "eta": eta,
            "deficit": deficit_b,
            "pulp_flux": flux_b,
            "anatomy": anat,
            "ctx_embed": ctx_embed,
            **pitfall_out,
        }

        stage_anchor = (
            batch.get("human_majority_grade", batch.get("severity"))
            if self.ablation_mode == "V0_naive_radiographic"
            else batch.get("severity")
        )
        if "rater_masks" in batch and stage_anchor is not None:
            rater_out = self.rater_reliability(
                batch["rater_masks"],
                covariates,
                stage_anchor,
                anchor_em_q=batch.get("consensus_q"),
            )
            out["learned_consensus_q"] = rater_out["consensus_q"]
            out["learned_u_epistemic"] = rater_out["u_epistemic"]
            out["rater_em_nll"] = rater_out["rater_em_nll"]

        return out
