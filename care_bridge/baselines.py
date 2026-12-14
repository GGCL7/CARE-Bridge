"""
Matched Baseline Architectures, Noisy-Label Losses, Conformal Comparators,
and Panoramic Tooth-Crown Detector for CARE-Bridge.

Includes:
  1. `FoundationViTAdapter`: Multi-scale FPN adapter for DINOv2 (`vit_base_patch14_dinov2.lvd142m`)
     and SAM-ViT (`samvit_base_patch16.sa1b`), with offline pure-PyTorch fallback for unit tests.
  2. `NestedUNetPlusPlusModel`: UNet++ (Zhou et al., IEEE TMI 2020) paired with CORAL ordinal
     regression (Cao et al., Pattern Recognit. Lett. 2020).
  3. `NoisyLabelConsensusCriterion`: Generalized Cross-Entropy (GCE), Symmetric Cross-Entropy (SCE),
     small-loss Co-Filtering, anchor transition-matrix T-Revision, and empirical forward correction.
  4. `StandardConformalBaseline`: Unordered Adaptive Prediction Sets (APS) and Regularized APS (RAPS).
  5. `PanoramicToothDetectorNet`: CenterNet-style U-Net detector trained on MICCAI DENTEX boxes.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SmallResConv(nn.Module):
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


class _FallbackPatchViT(nn.Module):
    """Lightweight pure-PyTorch ViT encoder used when pretrained `timm` weights are offline."""

    def __init__(self, patch_size: int = 16, embed_dim: int = 192, depth: int = 4):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=6,
            dim_feedforward=embed_dim * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.ModuleList([layer for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward_spatial_pyramid(self, x: torch.Tensor) -> List[torch.Tensor]:
        p = self.proj(x)
        B, C, gh, gw = p.shape
        tok = p.flatten(2).transpose(1, 2)
        outs = []
        for blk in self.blocks:
            tok = blk(tok)
            outs.append(self.norm(tok).transpose(1, 2).reshape(B, C, gh, gw))
        return outs


class FoundationViTAdapter(nn.Module):
    CANDIDATES = {
        "foundation_dinov2": [
            ("vit_base_patch14_dinov2.lvd142m", 392, 14),
            ("vit_small_patch14_dinov2.lvd142m", 392, 14),
        ],
        "foundation_samvit": [
            ("samvit_base_patch16.sa1b", 384, 16),
            ("vit_base_patch16_384", 384, 16),
        ],
    }

    def __init__(self, backbone_key: str, in_ch: int = 1, out_ch: int = 48, pretrained: bool = True):
        super().__init__()
        assert backbone_key in self.CANDIDATES, f"Unsupported foundation key: {backbone_key}"
        self.backbone_key = backbone_key
        self.out_dim = out_ch
        self.pretrained_loaded = False
        self.resolved_model_name = "fallback_patch_vit"
        self.mode = "fallback"
        self.enc_img_size = 384
        self.patch_size = 16
        self.encoder = None
        self._hook_feats: List[torch.Tensor] = []

        try:
            import timm
            avail = set(timm.list_models())
            for cand_name, enc_sz, p_sz in self.CANDIDATES[backbone_key]:
                if cand_name in avail and self._try_load_timm_foundation(timm, cand_name, in_ch, enc_sz, p_sz, pretrained):
                    break
        except ImportError:
            pass

        if self.encoder is None:
            self.encoder = _FallbackPatchViT(patch_size=16, embed_dim=192, depth=4)
            self.expected_channels = [192, 192, 192, 192]
            self.mode = "fallback"

        chs = self.expected_channels
        self.bottleneck_dim = chs[-1]
        self.lateral = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_ch, 1, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
                nn.GELU(),
            )
            for c in chs
        ])
        self.local_stem = _SmallResConv(in_ch, out_ch // 2)
        self.smooth = _SmallResConv(out_ch * len(chs) + out_ch // 2, out_ch)

    def _try_load_timm_foundation(
        self, timm_mod, model_name: str, in_ch: int, enc_sz: int, p_sz: int, pretrained: bool
    ) -> bool:
        import inspect

        for try_pre in ([True, False] if pretrained else [False]):
            try:
                fn = timm_mod.models.registry.model_entrypoint(model_name)
                sig = inspect.signature(fn)
                kw = dict(pretrained=try_pre, in_chans=in_ch, features_only=True)
                if "img_size" in sig.parameters and "samvit" not in model_name:
                    kw["img_size"] = enc_sz
                if "dynamic_img_size" in sig.parameters:
                    kw["dynamic_img_size"] = True
                enc = timm_mod.create_model(model_name, **kw)
                self._adapt_samvit_2d_pos_embed_inplace(enc, enc_sz // p_sz)
                with torch.no_grad():
                    _ = enc(torch.zeros(1, in_ch, enc_sz, enc_sz))
                chs = list(enc.feature_info.channels())
                self.encoder = enc
                self.expected_channels = chs[-4:] if len(chs) >= 4 else chs
                self.enc_img_size = enc_sz
                self.patch_size = p_sz
                self.resolved_model_name = model_name
                self.pretrained_loaded = bool(try_pre)
                self.mode = "timm_features"
                return True
            except Exception:
                try:
                    kw2 = dict(pretrained=try_pre, in_chans=in_ch, num_classes=0)
                    if "samvit" not in model_name:
                        kw2["img_size"] = enc_sz
                    enc2 = timm_mod.create_model(model_name, **kw2)
                    self._adapt_samvit_2d_pos_embed_inplace(enc2, enc_sz // p_sz)
                    n_blk = len(enc2.blocks)
                    idxs = sorted({max(0, n_blk // 4 - 1), max(0, n_blk // 2 - 1), max(0, (3 * n_blk) // 4 - 1), n_blk - 1})
                    for b_i in idxs:
                        enc2.blocks[b_i].register_forward_hook(self._save_hook)
                    with torch.no_grad():
                        self._hook_feats.clear()
                        _ = enc2.forward_features(torch.zeros(1, in_ch, enc_sz, enc_sz))
                        c_dim = self._tokens_to_map(self._hook_feats[-1], enc_sz // p_sz).shape[1]
                    self.encoder = enc2
                    self.expected_channels = [c_dim] * len(idxs)
                    self.enc_img_size = enc_sz
                    self.patch_size = p_sz
                    self.resolved_model_name = model_name
                    self.pretrained_loaded = bool(try_pre)
                    self.mode = "timm_hooks"
                    return True
                except Exception:
                    pass
        return False

    @staticmethod
    def _adapt_samvit_2d_pos_embed_inplace(module: nn.Module, target_grid: int):
        for sub in [module, getattr(module, "model", None)]:
            if sub is None:
                continue
            pe = getattr(sub, "pos_embed", None)
            if isinstance(pe, nn.Parameter) and pe.ndim == 4 and pe.shape[1] != target_grid:
                if pe.shape[1] == pe.shape[2]:
                    pe_chw = pe.data.permute(0, 3, 1, 2)
                    pe_new = F.interpolate(pe_chw, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
                    sub.pos_embed = nn.Parameter(pe_new.permute(0, 2, 3, 1).contiguous())
                elif pe.shape[2] == pe.shape[3]:
                    pe_new = F.interpolate(pe.data, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
                    sub.pos_embed = nn.Parameter(pe_new.contiguous())
            pe_mod = getattr(sub, "patch_embed", None)
            if pe_mod is not None:
                if hasattr(pe_mod, "strict_img_size"):
                    pe_mod.strict_img_size = False
                if hasattr(pe_mod, "dynamic_img_pad"):
                    pe_mod.dynamic_img_pad = True

    def _save_hook(self, _mod, _inp, output):
        self._hook_feats.append(output)

    @staticmethod
    def _tokens_to_map(t: torch.Tensor, grid_sz: int) -> torch.Tensor:
        if t.ndim == 4:
            if t.shape[1] == grid_sz and t.shape[2] == grid_sz:
                return t.permute(0, 3, 1, 2).contiguous()
            return t
        B, N, C = t.shape
        n_spatial = grid_sz * grid_sz
        if N >= n_spatial:
            t = t[:, N - n_spatial :, :]
        return t.transpose(1, 2).reshape(B, C, grid_sz, grid_sz).contiguous()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H, W = x.shape[-2:]
        local_f = self.local_stem(x)
        if self.mode == "fallback":
            maps = self.encoder.forward_spatial_pyramid(x)
        else:
            x_in = (
                F.interpolate(x, size=(self.enc_img_size, self.enc_img_size), mode="bilinear", align_corners=False)
                if (H != self.enc_img_size or W != self.enc_img_size)
                else x
            )
            grid_sz = self.enc_img_size // self.patch_size
            if self.mode == "timm_features":
                raw = self.encoder(x_in)[-len(self.expected_channels) :]
                maps = [
                    f.permute(0, 3, 1, 2).contiguous() if (f.ndim == 4 and f.shape[1] != exp_c and f.shape[-1] == exp_c) else f
                    for f, exp_c in zip(raw, self.expected_channels)
                ]
            else:
                self._hook_feats.clear()
                _ = self.encoder.forward_features(x_in)
                maps = [self._tokens_to_map(f, grid_sz) for f in self._hook_feats]

        ups = [
            F.interpolate(lat(m), size=(H, W), mode="bilinear", align_corners=False)
            for lat, m in zip(self.lateral, maps)
        ]
        return self.smooth(torch.cat(ups + [local_f], dim=1)), maps[-1]


class CORALOrdinalHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.shared_w = nn.Linear(128, 1, bias=False)
        self.rank_biases = nn.Parameter(torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.shared_w(self.fc(h))
        rank_logits = z + self.rank_biases.unsqueeze(0)
        exc = torch.sigmoid(rank_logits)
        e1 = exc[:, 0:1]
        e2 = torch.minimum(e1, exc[:, 1:2])
        e3 = torch.minimum(e2, exc[:, 2:3])
        probs = torch.cat([1.0 - e1, e1 - e2, e2 - e3, e3], dim=-1).clamp_min(1e-7)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs, exc, rank_logits


class NestedUNetPlusPlusModel(nn.Module):
    def __init__(self, base_ch: int = 32, use_coral: bool = True, cov_dim: int = 7, pretrained: bool = True):
        super().__init__()
        self.use_coral = use_coral
        self.pretrained_loaded = False
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.timm_enc = None
        try:
            import timm
            enc = timm.create_model("resnet34", pretrained=pretrained, features_only=True, in_chans=1, out_indices=(0, 1, 2, 3))
            echs = list(enc.feature_info.channels())
            self.timm_enc = enc
            self.e_adapt = nn.ModuleList([nn.Conv2d(ec, tc, 1, bias=False) for ec, tc in zip(echs, [c0, c1, c2, c3])])
            self.pretrained_loaded = bool(pretrained)
        except Exception:
            self.enc0 = _SmallResConv(1, c0)
            self.enc1 = _SmallResConv(c0, c1)
            self.enc2 = _SmallResConv(c1, c2)
            self.enc3 = _SmallResConv(c2, c3)

        self.x0_1 = _SmallResConv(c0 + c1, c0)
        self.x1_1 = _SmallResConv(c1 + c2, c1)
        self.x2_1 = _SmallResConv(c2 + c3, c2)
        self.x0_2 = _SmallResConv(c0 * 2 + c1, c0)
        self.x1_2 = _SmallResConv(c1 * 2 + c2, c1)
        self.x0_3 = _SmallResConv(c0 * 3 + c1, c0)

        self.seg_head = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.constant_(self.seg_head.bias, -2.0)

        feat_in = c0 * 2 + c3 + cov_dim
        self.cls_head = (
            CORALOrdinalHead(feat_in)
            if use_coral
            else nn.Sequential(nn.Linear(feat_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 4))
        )

    @staticmethod
    def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        img, cov = batch["image"], batch["covariates"]
        H, W = img.shape[-2:]
        if self.timm_enc is not None:
            x0_0, x1_0, x2_0, x3_0 = [ad(f) for ad, f in zip(self.e_adapt, self.timm_enc(img))]
        else:
            x0_0 = self.enc0(img)
            x1_0 = self.enc1(F.avg_pool2d(x0_0, 2))
            x2_0 = self.enc2(F.avg_pool2d(x1_0, 2))
            x3_0 = self.enc3(F.avg_pool2d(x2_0, 2))

        x0_1 = self.x0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))
        x1_1 = self.x1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x2_1 = self.x2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x0_2 = self.x0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))
        x1_2 = self.x1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.x0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))
        if x0_3.shape[-2:] != (H, W):
            x0_3 = F.interpolate(x0_3, size=(H, W), mode="bilinear", align_corners=False)

        lesion_logits = self.seg_head(x0_3)
        lesion_prob = torch.sigmoid(lesion_logits)
        g_mean = x0_3.mean(dim=(-2, -1))
        l_pool = (x0_3 * lesion_prob).sum(dim=(-2, -1)) / lesion_prob.sum(dim=(-2, -1)).clamp_min(1e-4)
        joint = torch.cat([g_mean, l_pool, x3_0.mean(dim=(-2, -1)), cov], dim=-1)

        if self.use_coral:
            probs, exc, rank_logits = self.cls_head(joint)
        else:
            logits4 = self.cls_head(joint)
            probs = F.softmax(logits4, dim=-1)
            exc = torch.stack([probs[:, 1:].sum(-1), probs[:, 2:].sum(-1), probs[:, 3]], dim=-1)
            rank_logits = None

        return {
            "lesion_logits": lesion_logits,
            "lesion_prob": lesion_prob,
            "probs": probs,
            "exceedance": exc,
            "coral_rank_logits": rank_logits,
        }


class NoisyLabelConsensusCriterion(nn.Module):
    """Noisy-label learning comparators trained strictly on blinded consensus stages (`y_cons`)."""

    def __init__(
        self,
        method: str,
        q_gce: float = 0.70,
        max_drop_rate: float = 0.22,
        oracle_transition_matrix: Optional[np.ndarray] = None,
    ):
        super().__init__()
        assert method in ("gce", "sce", "coteaching_filter", "trevision", "oracle_t")
        self.method = method
        self.q_gce = q_gce
        self.max_drop_rate = max_drop_rate
        if oracle_transition_matrix is not None:
            init_T = np.clip(np.asarray(oracle_transition_matrix, dtype=np.float32), 1e-4, 1.0)
            init_T /= np.sum(init_T, axis=-1, keepdims=True)
            self.transition_estimated = True
        else:
            init_T = np.eye(4, dtype=np.float32) * 0.82 + (1.0 - np.eye(4, dtype=np.float32)) * (0.18 / 3.0)
            self.transition_estimated = False
        self.register_buffer("T_anchor", torch.tensor(init_T))
        self.delta_T = nn.Parameter(torch.zeros(4, 4), requires_grad=(method == "trevision"))

    def effective_transition_matrix(self) -> torch.Tensor:
        pos = F.relu(self.T_anchor + 0.15 * torch.tanh(self.delta_T)) + 1e-4
        return pos / pos.sum(dim=-1, keepdim=True)

    def forward(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], epoch: int = 1) -> Dict[str, torch.Tensor]:
        y_cons = batch["human_majority_grade"]
        probs = outputs["probs"].clamp(1e-7, 1.0)
        q_tgt = batch["consensus_q"].detach()

        bce_s = F.binary_cross_entropy_with_logits(outputs["lesion_logits"], q_tgt)
        pr_s = torch.sigmoid(outputs["lesion_logits"])
        inter = (pr_s * q_tgt).sum(dim=(1, 2, 3))
        denom = (pr_s + q_tgt).sum(dim=(1, 2, 3)) + 1.0
        l_seg = 0.5 * bce_s + 0.5 * (1.0 - (2.0 * inter + 1.0) / denom).mean()

        idx_b = torch.arange(len(y_cons), device=y_cons.device)
        p_y = probs[idx_b, y_cons]

        if self.method == "gce":
            l_cls = ((1.0 - torch.pow(p_y, self.q_gce)) / self.q_gce).mean()
        elif self.method == "sce":
            ce = -torch.log(p_y)
            one_hot = F.one_hot(y_cons, num_classes=4).to(probs.dtype).clamp(1e-4, 1.0)
            l_cls = (ce - 0.5 * torch.sum(probs * torch.log(one_hot), dim=-1)).mean()
        elif self.method == "coteaching_filter":
            ce_vec = -torch.log(p_y)
            drop_r = self.max_drop_rate * min(1.0, float(epoch - 1) / 10.0)
            n_keep = max(2, int(round((1.0 - drop_r) * len(y_cons))))
            keep_idx = torch.topk(ce_vec.detach(), k=n_keep, largest=False).indices
            l_cls = ce_vec[keep_idx].mean()
        elif self.method == "trevision":
            if epoch <= 10 or not self.transition_estimated:
                l_cls = (-torch.log(p_y)).mean()
            else:
                noisy_probs = torch.matmul(probs, self.effective_transition_matrix()).clamp(1e-7, 1.0)
                l_cls = (-torch.log(noisy_probs[idx_b, y_cons])).mean() + 0.01 * torch.mean(self.delta_T ** 2)
        else:
            T_mat = (self.T_anchor / self.T_anchor.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(probs.dtype)
            noisy_probs = torch.matmul(probs, T_mat).clamp(1e-7, 1.0)
            l_cls = (-torch.log(noisy_probs[idx_b, y_cons])).mean()

        return {"loss_total": l_seg + l_cls, "loss_seg": l_seg, "loss_cls": l_cls}


class StandardConformalBaseline:
    """Unordered split-conformal comparators: APS (Romano et al., 2020) and RAPS (Angelopoulos et al., 2021)."""

    def __init__(self, method: str = "APS", k_reg: int = 1, lam_reg: float = 0.05):
        assert method in ("APS", "RAPS")
        self.method = method
        self.k_reg = 4 if method == "APS" else k_reg
        self.lam_reg = 0.0 if method == "APS" else lam_reg
        self.q_hat = 0.90

    def _nonconformity_scores(self, probs: np.ndarray, y_true: np.ndarray, u_rand: Optional[np.ndarray] = None) -> np.ndarray:
        N = len(y_true)
        u_rand = np.full(N, 0.5, dtype=np.float64) if u_rand is None else u_rand
        scores = np.zeros(N, dtype=np.float64)
        for i in range(N):
            order = np.argsort(-probs[i])
            reg_vec = np.array([self.lam_reg if (r + 1) > self.k_reg else 0.0 for r in range(len(order))], dtype=np.float64)
            mass_tilde = probs[i][order].astype(np.float64) + reg_vec
            rank = int(np.where(order == int(y_true[i]))[0][0])
            prefix_sum = float(np.sum(mass_tilde[:rank])) if rank > 0 else 0.0
            scores[i] = prefix_sum + float(u_rand[i]) * float(mass_tilde[rank])
        return scores

    def calibrate(self, cal_probs: np.ndarray, cal_y: np.ndarray, miscoverage_alpha: float = 0.08, seed: int = 2026) -> float:
        rng = np.random.default_rng(seed)
        n = len(cal_y)
        sc = self._nonconformity_scores(cal_probs, cal_y, rng.uniform(0.0, 1.0, size=n))
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - miscoverage_alpha)) / float(n))
        self.q_hat = float(np.quantile(sc, q_level, method="higher" if hasattr(np, "quantile") else "linear"))
        return self.q_hat

    def predict_sets(self, probs: np.ndarray, seed: int = 2027) -> List[List[int]]:
        rng = np.random.default_rng(seed)
        u_ev = rng.uniform(0.0, 1.0, size=len(probs))
        sets: List[List[int]] = []
        for i in range(len(probs)):
            order = np.argsort(-probs[i])
            chosen, cum = [], 0.0
            for r_idx, cls_id in enumerate(order):
                m_c = float(probs[i][cls_id]) + (self.lam_reg if (r_idx + 1) > self.k_reg else 0.0)
                if cum + float(u_ev[i]) * m_c <= self.q_hat or r_idx == 0:
                    chosen.append(int(cls_id))
                cum += m_c
            sets.append(sorted(chosen))
        return sets


class PanoramicToothDetectorNet(nn.Module):
    """Lightweight U-Net detector trained on MICCAI DENTEX panoramic tooth bounding boxes."""

    def __init__(self, base_ch: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6
        self.e1 = _SmallResConv(1, c1)
        self.e2 = _SmallResConv(c1, c2)
        self.e3 = _SmallResConv(c2, c3)
        self.e4 = _SmallResConv(c3, c4)
        self.u3 = _SmallResConv(c4 + c3, c3)
        self.u2 = _SmallResConv(c3 + c2, c2)
        self.u1 = _SmallResConv(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 4, kernel_size=1)
        nn.init.constant_(self.head.bias, -2.2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f1 = self.e1(x)
        f2 = self.e2(F.avg_pool2d(f1, 2))
        f3 = self.e3(F.avg_pool2d(f2, 2))
        f4 = self.e4(F.avg_pool2d(f3, 2))
        d3 = self.u3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        d2 = self.u2(torch.cat([F.interpolate(d3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        raw = self.head(d1)
        return {
            "center_logits": raw[:, 0:1],
            "fg_logits": raw[:, 1:2],
            "wh_pred": torch.sigmoid(raw[:, 2:4]),
        }
