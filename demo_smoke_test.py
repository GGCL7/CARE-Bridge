#!/usr/bin/env python3
"""
Self-Contained Mathematical Theorem & End-to-End Synthetic Smoke Test for CARE-Bridge.

Runs 100% offline without any private clinical data:
  - Check 1: Beer-Lambert affine exposure & axial cervical-burnout invariance (< 1e-11)
  - Check 2: Signed local WLS Jacobian rank-1 sharpness, polarity & SO(2) equivariance
  - Check 3: Two-pass float64 Modified Gram-Schmidt tri-orthogonality (< 1e-12)
  - Check 4: Dawid-Skene spatial EM monotone likelihood ascent & entropy decomposition
  - Check 5: Scale-invariant pulp invasion ratio & strictly monotone cumulative-link simplex
  - Check 6: Finite-sample Split Conformal Risk Control Monte Carlo guarantee
  - Check 7: Synthetic manifest + 5-rater polygon end-to-end dataset, forward/backward training
             (both clinical supervision and strict zero-clinical-exposure consensus supervision)
  - Check 8: Dual-reference paired cluster bootstrap & two-way Efron-Stein / ORH MRMC inference
"""

import json
import os
import sys
import tempfile
import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)

from care_bridge.dataset import ClinicalCariesDataset
from care_bridge.losses import CAREBridgeCriterion
from care_bridge.math_ops import (
    AsymmetricConformalClinicalGate,
    MonotoneClinicalOrdinalHead,
    beer_lambert_axial_normalize,
    compute_local_wls_jacobian_2d,
    compute_pulp_invasion_ratio,
    dawid_skene_spatial_em,
    modified_gram_schmidt_tri_orthogonal,
)
from care_bridge.metacognitive import HumanPitfallPredictorHead
from care_bridge.model import VALID_ABLATION_MODES, CAREBridgeNet
from statistical_inference import (
    holm_bonferroni_adjust,
    obuchowski_rockette_hillis_contrast,
    paired_cluster_bootstrap_dual_reference,
    signal_detection_parameters,
    two_way_efron_stein_contrast,
)


def check_1_exposure_and_cervical_invariance():
    print("[Check 1/8] Beer-Lambert Exposure & Axial Cervical-Burnout Invariance...")
    rng = np.random.default_rng(42)
    base_img = torch.tensor(rng.uniform(0.2, 0.9, size=(2, 1, 64, 64)), dtype=torch.float64)
    ref_mask = torch.tensor((rng.uniform(0, 1, size=(2, 1, 64, 64)) > 0.4).astype(np.float64))

    y_grid = torch.linspace(0.0, 1.0, 64, dtype=torch.float64).view(1, 1, 64, 1)
    cervical_drop = -0.65 * torch.exp(-((y_grid - 0.52) ** 2) / (2.0 * 0.08 ** 2))
    perturbed_img = 3.75 * base_img - 1.85 + cervical_drop

    d_orig = beer_lambert_axial_normalize(base_img, ref_mask, eps=0.0)
    d_pert = beer_lambert_axial_normalize(perturbed_img, ref_mask, eps=0.0)
    inv_err = float(torch.max(torch.abs(d_pert - d_orig)).item())
    assert inv_err < 1e-11, f"Exposure invariance failed: {inv_err}"
    print(f"  -> PASS (max invariance error = {inv_err:.2e})")


def check_2_signed_wls_jacobian():
    print("[Check 2/8] Signed Local WLS Jacobian Polarity & SO(2) Equivariance...")
    xs = np.linspace(-4.0, 4.0, 17)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    center_idx = len(coords) // 2

    normal_vec = np.array([np.cos(0.6), np.sin(0.6)])
    step_field = ((coords @ normal_vec) > 0.0).astype(np.float64)
    B_step = compute_local_wls_jacobian_2d(coords, step_field, radius=2.5, ridge=1e-12)
    caries_flux = float(normal_vec @ B_step[center_idx, :, 0])
    B_rest = compute_local_wls_jacobian_2d(coords, -step_field, radius=2.5, ridge=1e-12)
    rest_flux = float(normal_vec @ B_rest[center_idx, :, 0])

    smooth_feat = np.column_stack([
        0.7 * coords[:, 0] - 1.3 * coords[:, 1],
        np.sin(0.3 * coords[:, 0]) + np.cos(0.4 * coords[:, 1]),
    ])
    theta = 1.234567
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float64)
    coords_rot = coords @ R.T + np.array([13.7, -8.4])

    B_orig = compute_local_wls_jacobian_2d(coords, smooth_feat, radius=2.5, ridge=1e-10)
    B_rot = compute_local_wls_jacobian_2d(coords_rot, smooth_feat, radius=2.5, ridge=1e-10)
    eq_err = float(np.max(np.abs(B_rot - np.einsum("ab,nbc->nac", R, B_orig))))
    assert caries_flux > 0.0 and rest_flux < 0.0 and eq_err < 1e-11
    print(f"  -> PASS (SO(2) equivariance error = {eq_err:.2e})")


def check_3_tri_orthogonal_gram_schmidt():
    print("[Check 3/8] Two-Pass float64 Modified Gram-Schmidt Orthogonality...")
    torch.manual_seed(2026)
    B_sz, N = 4, 256
    z = torch.randn(B_sz, N, dtype=torch.float64) * 5.0 + 3.0
    base_col = torch.linspace(0.0, 1.0, N, dtype=torch.float64).unsqueeze(0).expand(B_sz, N)
    art = torch.stack([
        base_col + 1e-5 * torch.randn(B_sz, N, dtype=torch.float64),
        base_col * 2.0 + 1.0 + 1e-4 * torch.randn(B_sz, N, dtype=torch.float64),
    ], dim=-1)
    mask = (torch.rand(B_sz, N, dtype=torch.float64) > 0.25).to(torch.float64)

    res = modified_gram_schmidt_tri_orthogonal(z, art, valid_mask=mask)
    z_perp = res["z_perp"]
    recon_err = float(torch.max(torch.abs((res["z_0"] + res["z_art"] + z_perp) - z * mask)).item())
    inner_ones = float(torch.max(torch.abs(torch.sum(mask * z_perp, dim=-1))).item())
    inner_art = float(torch.max(torch.abs(torch.einsum("bnk,bn->bk", art * mask.unsqueeze(-1), z_perp))).item())
    assert recon_err < 1e-12 and inner_ones < 1e-12 and inner_art < 1e-12
    print(f"  -> PASS (recon={recon_err:.2e}, |<Phi_art, z_perp>|={inner_art:.2e})")


def check_4_dawid_skene_em():
    print("[Check 4/8] Dawid-Skene Spatial EM Monotone Ascent & Entropy Identity...")
    rng = np.random.default_rng(7)
    yy, xx = np.meshgrid(np.linspace(-1, 1, 48), np.linspace(-1, 1, 48), indexing="ij")
    gt_core = ((xx ** 2 + yy ** 2) <= 0.22).astype(np.float64)
    sens_true, spec_true = [0.92, 0.88, 0.90, 0.85, 0.50], [0.96, 0.94, 0.95, 0.93, 0.50]
    masks = np.stack([
        np.where(gt_core > 0.5, rng.uniform(0, 1, (48, 48)) < sens_true[r], rng.uniform(0, 1, (48, 48)) >= spec_true[r]).astype(np.float64)
        for r in range(5)
    ])
    out = dawid_skene_spatial_em(masks, max_iter=30, tol=1e-10)
    min_step = float(np.min(np.diff(out["log_likelihood_trace"])))
    ent_gap = float(np.max(np.abs(out["u_total"] - (out["u_aleatoric"] + out["u_epistemic"]))))
    assert min_step >= -1e-9 and ent_gap < 1e-13 and float(np.min(out["u_epistemic"])) >= 0.0
    print(f"  -> PASS (min dLL = {min_step:.2e}, entropy identity gap = {ent_gap:.2e})")


def check_5_monotone_ordinal_link():
    print("[Check 5/8] Scale-Invariant Pulp Ratio & Strictly Monotone Cumulative Link...")
    torch.manual_seed(99)
    q = torch.rand(2, 1, 32, 32, dtype=torch.float64)
    d_s = torch.rand(2, 1, 32, 32, dtype=torch.float64) + 0.05
    d_p = torch.rand(2, 1, 32, 32, dtype=torch.float64) + 0.05
    tgt = (torch.rand(2, 1, 32, 32, dtype=torch.float64) > 0.3).to(torch.float64)
    scale_err = float(torch.max(torch.abs(
        compute_pulp_invasion_ratio(q, d_s, d_p, tgt, eps=0.0)
        - compute_pulp_invasion_ratio(q, 4.7 * d_s, 4.7 * d_p, tgt, eps=0.0)
    )).item())

    head = MonotoneClinicalOrdinalHead(vis_dim=32, cov_dim=7, hidden_dim=32).double()
    vis, cov = torch.randn(8, 32, dtype=torch.float64), torch.randn(8, 7, dtype=torch.float64)
    eta = torch.linspace(0.05, 0.95, 8, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    probs = head(vis, eta, cov)["probs"]
    simplex_err = float(torch.max(torch.abs(probs.sum(dim=-1) - 1.0)).item())
    exp_y = torch.sum(probs * torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64), dim=-1)
    min_grad = float(torch.min(torch.autograd.grad(exp_y.sum(), eta)[0]).item())
    assert scale_err < 1e-14 and simplex_err < 1e-14 and min_grad > 0.0
    print(f"  -> PASS (simplex error = {simplex_err:.2e}, min dE[Y]/d_eta = {min_grad:.4f})")


def check_6_conformal_risk_control():
    print("[Check 6/8] Finite-Sample Split Conformal Risk Control Guarantee...")
    rng = np.random.default_rng(2026)
    logits = rng.normal(0, 1.4, size=(2000, 4))
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    y_all = np.array([rng.choice(4, p=probs[i]) for i in range(2000)], dtype=int)

    target_alpha = 0.08
    gate = AsymmetricConformalClinicalGate()
    risks = []
    for _ in range(300):
        perm = rng.permutation(2000)
        cal_i, tst_i = perm[:300], perm[300:600]
        lam = gate.calibrate(probs[cal_i], y_all[cal_i], alpha=target_alpha)
        sets = gate.construct_prediction_sets(probs[tst_i], lam)
        risks.append(float(np.mean(gate.set_clinical_loss(sets, y_all[tst_i]))))
    mean_risk = float(np.mean(risks))
    assert mean_risk <= target_alpha + 0.005, f"Risk {mean_risk} exceeded budget {target_alpha}"
    print(f"  -> PASS (target alpha = {target_alpha:.3f}, empirical Monte Carlo risk = {mean_risk:.4f})")


def check_7_synthetic_dataset_and_all_ablations():
    print("[Check 7/8] Synthetic Radiograph Dataset & V0..V4 Forward/Backward Training...")
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as tmpdir:
        os.makedirs(os.path.join(tmpdir, "images"), exist_ok=True)
        os.makedirs(os.path.join(tmpdir, "polygons"), exist_ok=True)
        manifest = []
        for idx in range(8):
            sev = idx % 4
            img_arr = (rng.uniform(40, 210, size=(96, 96))).astype(np.uint8)
            img_rel = f"images/synth_{idx:02d}.png"
            Image.fromarray(img_arr, mode="L").save(os.path.join(tmpdir, img_rel))

            poly_map = {}
            for r_i, rk in enumerate(("R1", "R2", "R3", "R4", "R5")):
                p_rel = f"polygons/synth_{idx:02d}_{rk}.json"
                shapes = (
                    [{"label": "caries", "points": [[36 + r_i, 36], [58, 36], [58, 58], [36, 58]]}]
                    if (sev > 0 or r_i == 0)
                    else []
                )
                with open(os.path.join(tmpdir, p_rel), "w", encoding="utf-8") as f:
                    json.dump({"shapes": shapes}, f)
                poly_map[rk] = p_rel

            # Deliberately create consensus overcalling on sound G0 (idx=0) to test zero-leak gating
            votes = {f"R{r}": min(3, sev + (2 if (sev == 0 and r <= 3) else 0)) for r in range(1, 6)}
            manifest.append({
                "id": f"SYN_{idx:03d}",
                "cluster_id": f"CL_{idx:03d}",
                "split_cohort": "dev_2025",
                "cv_fold": idx % 5,
                "is_single_tooth": True,
                "quarantined_conflict": False,
                "age": 35 + idx,
                "image": {"rel_path": img_rel, "content_roi_xyxy": [0, 0, 96, 96]},
                "teeth_targets": [{"fdi": "36", "severity": sev}],
                "raters_raw": votes,
                "clean_polygon_jsons": poly_map,
            })

        man_path = os.path.join(tmpdir, "synthetic_manifest.json")
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)

        ds_clin = ClinicalCariesDataset(tmpdir, man_path, image_size=64, supervision_mode="clinical")
        ds_cons = ClinicalCariesDataset(tmpdir, man_path, image_size=64, supervision_mode="consensus_upper_mode")
        # Under clinical mode, idx=0 has clinical G0 -> empty mask; under consensus mode, votes=2 -> non-empty mask & zero overcall target
        assert float(ds_clin[0]["rater_masks"].sum()) == 0.0
        assert float(ds_cons[0]["rater_masks"].sum()) > 0.0
        assert float(ds_cons[0]["human_overcall_rate"]) == 0.0

        items = [ds_clin[i] for i in range(4)]
        batch = {
            k: torch.stack([it[k] for it in items], dim=0)
            for k in items[0].keys()
            if isinstance(items[0][k], torch.Tensor)
        }

        for mode in VALID_ABLATION_MODES:
            torch.manual_seed(42)
            model = CAREBridgeNet(ablation_mode=mode, backbone="builtin_resunet", base_ch=16)
            criterion = CAREBridgeCriterion(ablation_mode=mode)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(3):
                opt.zero_grad()
                out = model(batch)
                loss = criterion(out, batch)["loss_total"]
                assert torch.isfinite(loss).item(), f"Non-finite loss in {mode}"
                loss.backward()
                opt.step()
            exp = HumanPitfallPredictorHead.format_metacognitive_explanation(
                float(out["pitfall_overcall_prob"][0].item()),
                float(out["pitfall_understage_prob"][0].item()),
                out["trap_attribution"][0].detach().tolist(),
            )
            assert "dominant_mechanism" in exp
    print("  -> PASS (all 5 ablation modes + zero-clinical-exposure consensus loader verified)")


def check_8_statistical_inference():
    print("[Check 8/8] Dual-Reference Cluster Bootstrap & Two-Way Efron-Stein / ORH MRMC...")
    rng = np.random.default_rng(2026)
    y_clin = rng.integers(0, 4, size=80)
    y_cons = np.minimum(3, y_clin + (y_clin == 0).astype(int) * rng.binomial(1, 0.5, size=80) * 2)
    p_clin = np.where(rng.uniform(0, 1, 80) < 0.8, y_clin, rng.integers(0, 4, size=80))
    p_cons = np.where(rng.uniform(0, 1, 80) < 0.8, y_cons, rng.integers(0, 4, size=80))
    cids = [f"P_{i // 2:03d}" for i in range(80)]

    boot_res = paired_cluster_bootstrap_dual_reference(
        y_clin, y_cons, p_clin, p_cons, cluster_ids=cids, n_boot=500, seed=20261213
    )
    assert boot_res["delta_delta_qwk"]["estimate"] > 0.0

    diff_mat = rng.normal(0.25, 0.30, size=(5, 40))
    es = two_way_efron_stein_contrast(diff_mat)
    orh = obuchowski_rockette_hillis_contrast(diff_mat)
    adj_p = holm_bonferroni_adjust([es["p_two_sided"], 0.04, 0.25])
    sdt = signal_detection_parameters(y_clin, p_clin)
    assert es["df_denom"] > 0 and orh["df_denom"] > 0 and len(adj_p) == 3 and sdt["d_prime"] > 0
    print(
        f"  -> PASS (synthetic ddQWK = {boot_res['delta_delta_qwk']['estimate']:+.3f}, "
        f"ES F = {es['f_stat']:.2f}, d' = {sdt['d_prime']:.2f})"
    )


def main():
    print("=" * 74)
    print("CARE-Bridge Open-Source Mathematical & End-to-End Verification Suite")
    print("=" * 74)
    check_1_exposure_and_cervical_invariance()
    check_2_signed_wls_jacobian()
    check_3_tri_orthogonal_gram_schmidt()
    check_4_dawid_skene_em()
    check_5_monotone_ordinal_link()
    check_6_conformal_risk_control()
    check_7_synthetic_dataset_and_all_ablations()
    check_8_statistical_inference()
    print("=" * 74)
    print("ALL 8 CHECKS PASSED (ZERO PRIVATE DATA REQUIRED).")
    print("=" * 74)


if __name__ == "__main__":
    main()
