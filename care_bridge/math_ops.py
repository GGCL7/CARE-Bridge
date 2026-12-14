"""
Core Mathematical Operators for CARE-Bridge.

Implements:
  - Pillar 1 (Physics-Guided Exposure & Pulp-Flux Operators):
      1. Intra-image Beer-Lambert axial reference radiodensity deficit
      2. Signed local WLS demineralization Jacobian & pulp-directed flux (SE(2)-invariant)
      3. Two-pass float64 Modified Gram-Schmidt tri-orthogonal subspace decomposition
  - Pillar 2 (Multi-Rater Spatial EM & Monotone Ordinal Link):
      4. Dawid-Skene spatial EM consensus & exact Shannon entropy decomposition
      5. Scale-invariant pulp-geodesic invasion ratio & strictly monotone cumulative-link head
  - Pillar 3 (Asymmetric Clinical Bayes & Split Conformal Risk Control):
      6. Asymmetric 4x4 clinical decision-cost matrix, Bayes action & contiguous conformal sets
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def beer_lambert_axial_normalize(
    image: torch.Tensor,
    ref_hard_tissue_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Computes intra-image standardized radiodensity deficit D(u):
        D(u) = (mu_ref(y(u)) - I(u)) / (sigma_ref + eps)

    Cancels both global affine sensor/windowing shifts I' = alpha * I + beta (alpha > 0)
    and horizontal row-wise cervical burnout profiles gamma(y).
    """
    row_weights = ref_hard_tissue_mask.sum(dim=-1, keepdim=True)
    global_weights = ref_hard_tissue_mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    global_mean = (image * ref_hard_tissue_mask).sum(dim=(-2, -1), keepdim=True) / global_weights

    valid_row = (row_weights > 1e-3).to(image.dtype)
    row_mean = (image * ref_hard_tissue_mask).sum(dim=-1, keepdim=True) / row_weights.clamp_min(1e-6)
    mu_ref_y = valid_row * row_mean + (1.0 - valid_row) * global_mean

    centered_ref = (image - mu_ref_y) * ref_hard_tissue_mask
    var_ref = (centered_ref ** 2).sum(dim=(-2, -1), keepdim=True) / global_weights
    sigma_ref = torch.sqrt(var_ref + eps * eps)

    return (mu_ref_y - image) / (sigma_ref + eps)


def compute_local_wls_jacobian_2d(
    coords_xy: np.ndarray,
    features: np.ndarray,
    radius: float = 2.5,
    ridge: float = 1e-8,
) -> np.ndarray:
    """
    Reference float64 Local Weighted Least Squares (WLS) spatial Jacobian B_i in R^{2 x C}:
        B_i = (sum_{j in N(i)} w_ij dx_ij dx_ij^T + lambda I_2)^{-1}
              (sum_{j in N(i)} w_ij dx_ij dF_ij^T)
    Satisfies exact SO(2) equivariance: under x' = R x + t, B_i' = R B_i.
    """
    coords_xy = np.asarray(coords_xy, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 1:
        features = features[:, None]
    N, C = features.shape

    dx = coords_xy[None, :, :] - coords_xy[:, None, :]
    dist_sq = np.sum(dx ** 2, axis=-1)
    r_sq = radius ** 2
    sigma2 = (0.5 * radius) ** 2
    taper = np.maximum(0.0, 1.0 - dist_sq / r_sq) ** 2
    weights = np.where(dist_sq > 0.0, taper * np.exp(-dist_sq / (2.0 * sigma2)), 0.0)

    df = features[None, :, :] - features[:, None, :]
    B = np.zeros((N, 2, C), dtype=np.float64)
    eye2 = ridge * np.eye(2, dtype=np.float64)
    for i in range(N):
        w_i = weights[i][:, None]
        dx_i = dx[i]
        df_i = df[i]
        gram = (dx_i * w_i).T @ dx_i + eye2
        rhs = (dx_i * w_i).T @ df_i
        B[i] = np.linalg.solve(gram, rhs)
    return B


class DifferentiablePulpFluxConv(nn.Module):
    """
    Differentiable 5x5 WLS Jacobian projected onto the inward tooth-to-pulp unit vector field
    n_pulp(u) = -grad(d_pulp) / ||grad(d_pulp)||.
    """

    def __init__(self, sigma: float = 1.2):
        super().__init__()
        coords = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        dist2 = xx ** 2 + yy ** 2
        w = torch.exp(-dist2 / (2.0 * sigma * sigma))
        w[2, 2] = 0.0
        denom_x = torch.sum(w * (xx ** 2))
        denom_y = torch.sum(w * (yy ** 2))
        kx = (w * xx) / denom_x
        ky = (w * yy) / denom_y
        self.register_buffer("kernel_dx", kx.view(1, 1, 5, 5))
        self.register_buffer("kernel_dy", ky.view(1, 1, 5, 5))

    def spatial_gradient(self, field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        C = field.shape[1]
        padded = F.pad(field, (2, 2, 2, 2), mode="replicate")
        kx = self.kernel_dx.to(field.dtype).expand(C, 1, 5, 5)
        ky = self.kernel_dy.to(field.dtype).expand(C, 1, 5, 5)
        return F.conv2d(padded, kx, groups=C), F.conv2d(padded, ky, groups=C)

    def forward(
        self, feat: torch.Tensor, pulp_dist_map: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        pdx, pdy = self.spatial_gradient(pulp_dist_map)
        norm = torch.sqrt(pdx ** 2 + pdy ** 2 + eps * eps)
        nx = -pdx / norm
        ny = -pdy / norm
        fx, fy = self.spatial_gradient(feat)
        return nx * fx + ny * fy


def modified_gram_schmidt_tri_orthogonal(
    signal: torch.Tensor,
    artifact_basis: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """
    Two-pass float64 Modified Gram-Schmidt tri-orthogonal subspace decomposition:
        z = z_0 + z_art + z_perp
    with <1, z_perp>_M = 0 and <Phi_art, z_perp>_M = 0 to machine precision (< 1e-12).
    """
    squeeze_batch = False
    if signal.ndim == 1:
        signal = signal.unsqueeze(0)
        artifact_basis = artifact_basis.unsqueeze(0)
        if valid_mask is not None:
            valid_mask = valid_mask.unsqueeze(0)
        squeeze_batch = True

    orig_dtype = signal.dtype
    z = signal.to(torch.float64)
    A = artifact_basis.to(torch.float64)
    B_sz, N, K = A.shape

    m = (
        torch.ones((B_sz, N), dtype=torch.float64, device=z.device)
        if valid_mask is None
        else (valid_mask > 0.5).to(torch.float64)
    )
    z = z * m
    ones = m.clone()

    raw_cols = [ones] + [A[:, :, k] * m for k in range(K)]
    Q_cols: List[torch.Tensor] = []

    for col in raw_cols:
        v = col.clone()
        for _ in range(2):
            for q in Q_cols:
                v = v - torch.sum(q * v, dim=-1, keepdim=True) * q
        norm = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True))
        non_deg = (norm > eps).to(torch.float64)
        Q_cols.append(torch.where(non_deg > 0.5, v / norm.clamp_min(eps), torch.zeros_like(v)))

    q0 = Q_cols[0]
    Q_art = torch.stack(Q_cols[1:], dim=-1)

    c0 = torch.sum(q0 * z, dim=-1, keepdim=True)
    z_0 = c0 * q0
    r1 = z - z_0
    dc0 = torch.sum(q0 * r1, dim=-1, keepdim=True)
    z_0 = z_0 + dc0 * q0
    r1 = r1 - dc0 * q0

    z_art = torch.zeros_like(z)
    r_perp = r1.clone()
    for _ in range(2):
        for k in range(K):
            qk = Q_art[:, :, k]
            ck = torch.sum(qk * r_perp, dim=-1, keepdim=True)
            z_art = z_art + ck * qk
            r_perp = r_perp - ck * qk
        dc = torch.sum(q0 * r_perp, dim=-1, keepdim=True)
        z_0 = z_0 + dc * q0
        r_perp = r_perp - dc * q0

    out = {
        "z_0": z_0.to(orig_dtype),
        "z_art": z_art.to(orig_dtype),
        "z_perp": (r_perp * m).to(orig_dtype),
        "Q": torch.stack(Q_cols, dim=-1).to(orig_dtype),
    }
    if squeeze_batch:
        out = {k: v.squeeze(0) for k, v in out.items()}
    return out


def dawid_skene_spatial_em(
    rater_masks: np.ndarray,
    max_iter: int = 25,
    tol: float = 1e-7,
    init_sens: float = 0.85,
    init_spec: float = 0.90,
    prior_clip: Tuple[float, float] = (1e-4, 1.0 - 1e-4),
) -> Dict[str, np.ndarray]:
    """
    Closed-form Expectation-Maximization for R binary spatial rater masks m_r(u) in {0, 1},
    returning consensus posterior q(u) and exact Shannon entropy decomposition
    H(p_bar(u)) = U_aleatoric(u) + U_epistemic(u).
    """
    orig_shape = rater_masks.shape[1:]
    R = rater_masks.shape[0]
    M = np.asarray(rater_masks, dtype=np.float64).reshape(R, -1)
    N = M.shape[1]

    if np.sum(M) == 0:
        zeros = np.zeros(orig_shape, dtype=np.float64)
        return {
            "posterior_q": zeros,
            "sensitivity": np.full(R, init_sens, dtype=np.float64),
            "specificity": np.full(R, init_spec, dtype=np.float64),
            "log_likelihood_trace": np.array([0.0], dtype=np.float64),
            "u_total": zeros,
            "u_aleatoric": zeros,
            "u_epistemic": zeros,
        }

    alpha = np.full(R, init_sens, dtype=np.float64)
    beta = np.full(R, init_spec, dtype=np.float64)
    pi = float(np.clip(np.mean(M), prior_clip[0], prior_clip[1]))
    eps = 1e-12
    ll_trace: List[float] = []

    def compute_e_step_and_ll(pi_val: float, a_vec: np.ndarray, b_vec: np.ndarray):
        a_c = np.clip(a_vec, eps, 1.0 - eps)[:, None]
        b_c = np.clip(b_vec, eps, 1.0 - eps)[:, None]
        log_lik_1 = np.sum(M * np.log(a_c) + (1.0 - M) * np.log(1.0 - a_c), axis=0)
        log_lik_0 = np.sum(M * np.log(1.0 - b_c) + (1.0 - M) * np.log(b_c), axis=0)
        log_joint_1 = np.log(np.clip(pi_val, eps, 1.0 - eps)) + log_lik_1
        log_joint_0 = np.log(np.clip(1.0 - pi_val, eps, 1.0 - eps)) + log_lik_0
        max_lj = np.maximum(log_joint_1, log_joint_0)
        log_marginal = max_lj + np.log(np.exp(log_joint_1 - max_lj) + np.exp(log_joint_0 - max_lj))
        return np.exp(log_joint_1 - log_marginal), float(np.sum(log_marginal))

    q, ll = compute_e_step_and_ll(pi, alpha, beta)
    ll_trace.append(ll)

    for _ in range(max_iter):
        sum_q = float(np.sum(q))
        sum_1mq = float(N - sum_q)
        pi_new = float(np.clip(sum_q / N, prior_clip[0], prior_clip[1]))
        alpha_new = np.clip(np.sum(M * q[None, :], axis=1) / sum_q, 1e-5, 1.0 - 1e-5) if sum_q > eps else alpha.copy()
        beta_new = np.clip(np.sum((1.0 - M) * (1.0 - q[None, :]), axis=1) / sum_1mq, 1e-5, 1.0 - 1e-5) if sum_1mq > eps else beta.copy()
        q_new, ll_new = compute_e_step_and_ll(pi_new, alpha_new, beta_new)
        pi, alpha, beta, q = pi_new, alpha_new, beta_new, q_new
        ll_trace.append(ll_new)
        if abs(ll_new - ll) < tol:
            break
        ll = ll_new

    def binary_entropy(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))

    a_c = np.clip(alpha, 1e-6, 1.0 - 1e-6)[:, None]
    b_c = np.clip(beta, 1e-6, 1.0 - 1e-6)[:, None]
    logit_pi = np.log(pi / (1.0 - pi))
    logit_r = logit_pi + M * np.log(a_c / (1.0 - b_c)) + (1.0 - M) * np.log((1.0 - a_c) / b_c)
    p_r = 1.0 / (1.0 + np.exp(-logit_r))

    p_bar = np.mean(p_r, axis=0)
    u_total = binary_entropy(p_bar)
    u_alea = np.mean(binary_entropy(p_r), axis=0)
    u_epis = np.maximum(0.0, u_total - u_alea)

    return {
        "posterior_q": q.reshape(orig_shape),
        "sensitivity": alpha,
        "specificity": beta,
        "log_likelihood_trace": np.array(ll_trace, dtype=np.float64),
        "u_total": u_total.reshape(orig_shape),
        "u_aleatoric": u_alea.reshape(orig_shape),
        "u_epistemic": u_epis.reshape(orig_shape),
    }


def compute_pulp_invasion_ratio(
    lesion_prob: torch.Tensor,
    dist_surface: torch.Tensor,
    dist_pulp: torch.Tensor,
    target_tooth_mask: torch.Tensor,
    temperature: float = 20.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Dimensionless, scale-invariant pulp-geodesic invasion depth index eta in [0, 1]:
        r(u) = d_surf(u) / (d_surf(u) + d_pulp(u) + eps)
        eta(q) = soft_max_{u in Omega_tgt} [ q(u) * r(u) ]
    """
    rel_depth = dist_surface / (dist_surface + dist_pulp + eps)
    score_map = lesion_prob * rel_depth * target_tooth_mask
    flat = score_map.flatten(start_dim=1)
    if np.isinf(temperature):
        return flat.max(dim=-1, keepdim=True).values
    weights = F.softmax(temperature * flat, dim=-1)
    return torch.sum(weights * flat, dim=-1, keepdim=True).clamp(0.0, 1.0)


class MonotoneClinicalOrdinalHead(nn.Module):
    """
    Strictly monotone cumulative-link clinical ordinal head:
        P(Y >= k | x) = sigmoid(f_theta(h_vis, c) + gamma_+ * eta - tau_k(h_vis, c)), k in {1, 2, 3}
    with tau_1(x) < tau_2(x) < tau_3(x) and d E[Y|x] / d eta > 0 everywhere.
    """

    def __init__(self, vis_dim: int, cov_dim: int = 7, hidden_dim: int = 128, min_gap: float = 0.05):
        super().__init__()
        self.min_gap = min_gap
        self.shared_mlp = nn.Sequential(
            nn.Linear(vis_dim + cov_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.latent_proj = nn.Linear(hidden_dim, 1)
        self.thresh_head = nn.Linear(hidden_dim, 3)
        nn.init.normal_(self.thresh_head.weight, std=0.02)
        self.thresh_head.bias.data = torch.tensor([-1.1, 0.55, 0.55])
        self.raw_gamma_eta = nn.Parameter(torch.tensor(0.5))

    @property
    def gamma_eta(self) -> torch.Tensor:
        return F.softplus(self.raw_gamma_eta) + 0.1

    def compute_thresholds(self, hidden: torch.Tensor) -> torch.Tensor:
        raw = self.thresh_head(hidden)
        tau_1 = raw[:, 0:1]
        tau_2 = tau_1 + F.softplus(raw[:, 1:2]) + self.min_gap
        tau_3 = tau_2 + F.softplus(raw[:, 2:3]) + self.min_gap
        return torch.cat([tau_1, tau_2, tau_3], dim=-1)

    def forward(
        self, vis_embed: torch.Tensor, eta: torch.Tensor, covariates: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        hidden = self.shared_mlp(torch.cat([vis_embed, covariates], dim=-1))
        latent = self.latent_proj(hidden) + self.gamma_eta * eta
        taus = self.compute_thresholds(hidden)
        exc = torch.sigmoid(latent - taus)

        p0 = 1.0 - exc[:, 0:1]
        p1 = exc[:, 0:1] - exc[:, 1:2]
        p2 = exc[:, 1:2] - exc[:, 2:3]
        p3 = exc[:, 2:3]
        probs = torch.cat([p0, p1, p2, p3], dim=-1)

        return {
            "probs": probs,
            "exceedance": exc,
            "latent_score": latent,
            "thresholds": taus,
        }


# Pre-specified 4x4 asymmetric clinical decision-cost matrix L in [0, 1.20]^{4x4}
DEFAULT_DENTAL_COST_MATRIX = np.array(
    [
        # Pred:  G0     G1     G2     G3
        [0.00, 0.20, 1.00, 1.20],  # GT = G0 (Sound)
        [0.25, 0.00, 0.80, 1.00],  # GT = G1 (Non-cavitated / non-operative)
        [0.85, 0.65, 0.00, 0.25],  # GT = G2 (Moderate operative caries)
        [1.20, 1.10, 0.90, 0.00],  # GT = G3 (Deep pulpal-third caries)
    ],
    dtype=np.float64,
)


class AsymmetricConformalClinicalGate:
    """
    Asymmetric clinical-cost Bayes decision rule & finite-sample split Conformal Risk Control
    (Angelopoulos et al., ICLR 2024) producing interval-closed contiguous ordinal stage sets:
        E[ l(C_{lambda_hat}(X_{n+1}), Y_{n+1}) ] <= alpha.
    """

    def __init__(self, cost_matrix: Optional[np.ndarray] = None):
        self.cost_matrix = (
            np.array(cost_matrix, dtype=np.float64)
            if cost_matrix is not None
            else DEFAULT_DENTAL_COST_MATRIX.copy()
        )
        self.B_max = float(np.max(self.cost_matrix))
        self.lambda_hat: float = 0.5
        self.temperature: float = 1.0

    @staticmethod
    def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
        log_p = np.log(p) / max(1e-3, float(temperature))
        log_p = log_p - np.max(log_p, axis=-1, keepdims=True)
        ex = np.exp(log_p)
        return ex / np.sum(ex, axis=-1, keepdims=True)

    def fit_temperature(self, cal_probs: np.ndarray, cal_y: np.ndarray) -> float:
        """Fits 54-point NLL grid T in [0.35, 3.00] (step 0.05) on out-of-fold calibration set."""
        cal_y = np.asarray(cal_y, dtype=int)
        best_t, best_nll = 1.0, float("inf")
        for t in np.linspace(0.35, 3.0, 54):
            p_t = self.apply_temperature(cal_probs, float(t))
            nll = float(-np.mean(np.log(np.clip(p_t[np.arange(len(cal_y)), cal_y], 1e-12, 1.0))))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        self.temperature = best_t
        return best_t

    def expected_action_costs(self, probs: np.ndarray) -> np.ndarray:
        return np.asarray(probs, dtype=np.float64) @ self.cost_matrix

    def bayes_optimal_predict(self, probs: np.ndarray) -> np.ndarray:
        return np.argmin(self.expected_action_costs(probs), axis=-1)

    def construct_prediction_sets(
        self,
        probs: np.ndarray,
        lam: float,
        include_bayes_action: bool = False,
    ) -> List[List[int]]:
        probs = np.asarray(probs, dtype=np.float64)
        if probs.ndim == 1:
            probs = probs[None, :]
        threshold = 1.0 - float(lam)
        bayes_actions = self.bayes_optimal_predict(probs) if include_bayes_action else None
        sets: List[List[int]] = []
        for i in range(probs.shape[0]):
            p = probs[i]
            top_cls = int(np.argmax(p))
            active = [c for c in range(4) if p[c] >= threshold]
            if top_cls not in active:
                active.append(top_cls)
            if bayes_actions is not None and int(bayes_actions[i]) not in active:
                active.append(int(bayes_actions[i]))
            lo, hi = min(active), max(active)
            sets.append(list(range(lo, hi + 1)))
        return sets

    def set_clinical_loss(self, pred_sets: List[List[int]], y_true: np.ndarray) -> np.ndarray:
        y_true = np.asarray(y_true, dtype=int)
        losses = np.zeros(len(y_true), dtype=np.float64)
        for i, (c_set, y) in enumerate(zip(pred_sets, y_true)):
            losses[i] = 0.0 if y in c_set else float(min(self.cost_matrix[y, a] for a in c_set))
        return losses

    def calibrate(
        self,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        alpha: float = 0.08,
        num_grid: int = 1001,
        include_bayes_action: bool = False,
    ) -> float:
        cal_probs = np.asarray(cal_probs, dtype=np.float64)
        cal_y = np.asarray(cal_y, dtype=int)
        n = len(cal_y)
        if (self.B_max / (n + 1.0)) > alpha:
            self.lambda_hat = 1.0
            return self.lambda_hat

        grid = np.linspace(0.0, 1.0, num_grid)
        lo, hi = 0, len(grid) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            lam = float(grid[mid])
            c_sets = self.construct_prediction_sets(cal_probs, lam, include_bayes_action=include_bayes_action)
            r_hat = float(np.mean(self.set_clinical_loss(c_sets, cal_y)))
            upper_bound = (n / (n + 1.0)) * r_hat + self.B_max / (n + 1.0)
            if upper_bound <= alpha + 1e-12:
                hi = mid
            else:
                lo = mid + 1
        self.lambda_hat = float(grid[lo])
        return self.lambda_hat

    def sweep_risk_budgets(
        self,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        eval_probs: np.ndarray,
        eval_y: np.ndarray,
        alphas: Tuple[float, ...] = (0.04, 0.06, 0.08, 0.12, 0.16),
    ) -> List[Dict[str, float]]:
        saved_lam = self.lambda_hat
        rows = []
        for a in alphas:
            lam = self.calibrate(cal_probs, cal_y, alpha=float(a))
            sets = self.construct_prediction_sets(eval_probs, lam)
            emp_risk = float(np.mean(self.set_clinical_loss(sets, eval_y)))
            cov = float(np.mean([y in s for y, s in zip(eval_y, sets)]))
            abstain = float(np.mean([len(s) > 1 for s in sets]))
            avg_size = float(np.mean([len(s) for s in sets]))
            rows.append({
                "alpha_budget": round(float(a), 3),
                "lambda_hat": round(float(lam), 4),
                "empirical_risk": round(emp_risk, 4),
                "coverage": round(cov, 4),
                "abstain_rate": round(abstain, 4),
                "avg_set_size": round(avg_size, 3),
            })
        self.lambda_hat = saved_lam
        return rows

    def evaluate_clinical_guidance(self, probs: np.ndarray) -> List[Dict[str, object]]:
        """Generates structured point grade, contiguous conformal set, and boundary-straddling alerts."""
        probs = np.asarray(probs, dtype=np.float64)
        map_cls = np.argmax(probs, axis=-1)
        bayes_cls = self.bayes_optimal_predict(probs)
        c_sets = self.construct_prediction_sets(probs, self.lambda_hat)
        grade_names = {
            0: "G0 (Sound)",
            1: "G1 (Non-operative / non-cavitated)",
            2: "G2 (Moderate operative caries)",
            3: "G3 (Deep pulpal-third caries)",
        }
        outputs: List[Dict[str, object]] = []
        for i, c_set in enumerate(c_sets):
            straddles_op_threshold = any(c <= 1 for c in c_set) and any(c >= 2 for c in c_set)
            straddles_pulp_boundary = (2 in c_set and 3 in c_set and len(c_set) >= 2)
            if len(c_set) == 1:
                alert_level = "SINGLETON_SET"
                advice = f"Singleton candidate stage: {grade_names[c_set[0]]}"
            elif straddles_op_threshold:
                alert_level = "OPERATIVE_THRESHOLD_STRADDLING"
                advice = f"Candidate set {c_set} straddles G1-G2 threshold; chairside visual-tactile verification advised."
            elif straddles_pulp_boundary:
                alert_level = "PULP_PROXIMITY_BOUNDARY"
                advice = f"Candidate set {c_set} spans G2-G3 boundary; prepare selective/pulp-protective excavation."
            else:
                alert_level = "SAME_SIDE_UNCERTAINTY"
                advice = f"Candidate set {c_set} lies on the same side of the G1-G2 operative threshold."

            outputs.append({
                "map_point_grade": int(map_cls[i]),
                "bayes_grade": int(bayes_cls[i]),
                "conformal_set": c_set,
                "abstain_for_verification": len(c_set) > 1 and (straddles_op_threshold or straddles_pulp_boundary),
                "alert_level": alert_level,
                "clinical_advice": advice,
                "probs": [round(float(x), 4) for x in probs[i]],
            })
        return outputs
