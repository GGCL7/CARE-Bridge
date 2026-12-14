#!/usr/bin/env python3
"""
Statistical Inference Suite for Dual-Reference AI Evaluation & Paired Reader Studies.

Implements the exact statistical methods used in the CARE-Bridge study:
  1. Paired cluster bootstrap (over examination / individual clusters, B = 10,000) for
     dual-reference contrasts:
       - Delta QWK against clinical staging (`y_clin`) vs radiographic consensus (`y_cons`)
       - Difference-in-differences `Delta_Delta_QWK = Delta_QWK_clin - Delta_QWK_cons`
       - Operative-threshold (G1-G2) accuracy gain difference `Delta_Delta_ThrAcc`
  2. Two-way random-effects Efron-Stein additive jackknife (reader + case) F-tests with
     Satterthwaite denominator degrees of freedom, alongside classical Obuchowski-Rockette-Hillis
     (ORH) delete-one-case jackknife F-tests and Holm-Bonferroni multiplicity correction.
  3. Signal Detection Theory discriminability (d') and decision criterion (c) with
     log-linear (+0.5 / +1.0) continuity adjustment.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from care_bridge.metrics import quadratic_weighted_kappa


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta I_x(a, b) via Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_incomplete_beta(b, a, 1.0 - x)

    tiny = 1e-30
    f = tiny
    c = f
    d = 0.0
    for m in range(0, 200):
        if m == 0:
            num = 1.0
        elif m % 2 == 1:
            k = (m - 1) // 2
            num = -((a + k) * (a + b + k) * x) / ((a + 2 * k) * (a + 2 * k + 1))
        else:
            k = m // 2
            num = (k * (b - k) * x) / ((a + 2 * k - 1) * (a + 2 * k))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        cd = c * d
        f *= cd
        if abs(cd - 1.0) < 1e-14:
            break
    return min(1.0, max(0.0, front * (f - tiny) / a))


def _f_dist_sf(f_val: float, df1: float, df2: float) -> float:
    """Upper-tail survival P(F_{df1, df2} >= f_val), using scipy if installed or exact beta CF."""
    if f_val <= 0.0:
        return 1.0
    try:
        from scipy.stats import f as scipy_f
        return float(scipy_f.sf(f_val, df1, df2))
    except ImportError:
        x = df2 / (df2 + df1 * f_val)
        return _reg_incomplete_beta(0.5 * df2, 0.5 * df1, x)


def _t_crit_95(df: float) -> float:
    """Two-sided 95% t critical value sqrt(F_{1, df}^{-1}(0.95)) for arbitrary real df > 0."""
    try:
        from scipy.stats import f as scipy_f
        return float(math.sqrt(scipy_f.ppf(0.95, 1.0, df)))
    except ImportError:
        lo, hi = 0.0, 1000.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _f_dist_sf(mid * mid, 1.0, df) > 0.05:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def paired_cluster_bootstrap_dual_reference(
    y_clin: Sequence[int],
    y_cons: Sequence[int],
    pred_clin_model: Sequence[int],
    pred_cons_model: Sequence[int],
    cluster_ids: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    seed: int = 20261213,
) -> Dict[str, object]:
    """
    Computes paired cluster-bootstrap point estimates, 95% percentile CIs, and two-sided
    bootstrap P values for dual-reference QWK and G1-G2 operative-threshold accuracy gains.
    """
    yc = np.asarray(y_clin, dtype=int)
    yr = np.asarray(y_cons, dtype=int)
    p1 = np.asarray(pred_clin_model, dtype=int)
    p0 = np.asarray(pred_cons_model, dtype=int)
    n = len(yc)
    assert len(yr) == n and len(p1) == n and len(p0) == n

    if cluster_ids is None:
        clusters = [np.array([i], dtype=int) for i in range(n)]
    else:
        cid_arr = np.asarray(cluster_ids)
        uniq = list(dict.fromkeys(cid_arr.tolist()))
        clusters = [np.flatnonzero(cid_arr == u) for u in uniq]

    def _stats(idx: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        yc_b, yr_b = yc[idx], yr[idx]
        p1_b, p0_b = p1[idx], p0[idx]
        dq_clin = quadratic_weighted_kappa(yc_b, p1_b) - quadratic_weighted_kappa(yc_b, p0_b)
        dq_cons = quadratic_weighted_kappa(yr_b, p1_b) - quadratic_weighted_kappa(yr_b, p0_b)
        dd_qwk = dq_clin - dq_cons

        dt_clin = float(np.mean((p1_b >= 2) == (yc_b >= 2)) - np.mean((p0_b >= 2) == (yc_b >= 2)))
        dt_cons = float(np.mean((p1_b >= 2) == (yr_b >= 2)) - np.mean((p0_b >= 2) == (yr_b >= 2)))
        dd_thr = dt_clin - dt_cons
        return dq_clin, dq_cons, dd_qwk, dt_clin, dt_cons, dd_thr

    pt = _stats(np.arange(n))
    rng = np.random.default_rng(seed)
    n_cl = len(clusters)
    boot = np.empty((n_boot, 6), dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.integers(0, n_cl, size=n_cl)
        idx_b = np.concatenate([clusters[c] for c in sampled])
        boot[b] = _stats(idx_b)

    names = [
        "delta_qwk_clinical_ref",
        "delta_qwk_consensus_ref",
        "delta_delta_qwk",
        "delta_thr_acc_clinical_ref",
        "delta_thr_acc_consensus_ref",
        "delta_delta_thr_acc",
    ]
    out: Dict[str, object] = {"n_cases": n, "n_clusters": n_cl, "n_boot": n_boot}
    for j, name in enumerate(names):
        col = boot[:, j]
        lo, hi = np.percentile(col, [2.5, 97.5])
        p_two = min(1.0, 2.0 * min(float(np.mean(col <= 0.0)), float(np.mean(col >= 0.0))))
        out[name] = {
            "estimate": round(float(pt[j]), 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
            "p_two_sided": round(float(p_two), 6),
        }
    return out


def two_way_efron_stein_contrast(diff_matrix: np.ndarray) -> Dict[str, float]:
    """
    Two-way random-effects Efron-Stein additive jackknife (reader + case) inference
    for an (R, C) matrix of paired reader-case differences `D_{r, c}`.
    """
    D = np.asarray(diff_matrix, dtype=np.float64)
    R, C = D.shape
    assert R >= 2 and C >= 2, "Requires at least 2 readers and 2 cases"

    est = float(np.mean(D))
    vr = float(np.var(np.mean(D, axis=1), ddof=1) / R)
    vc = float(np.var(np.mean(D, axis=0), ddof=1) / C)
    v_tot = max(1e-15, vr + vc)
    se = math.sqrt(v_tot)

    denom_df = (vr ** 2) / max(1, R - 1) + (vc ** 2) / max(1, C - 1)
    df_es = (v_tot ** 2) / denom_df if denom_df > 0 else float(R + C - 2)
    f_stat = (est / se) ** 2
    p_val = _f_dist_sf(f_stat, 1.0, df_es)
    t_crit = _t_crit_95(df_es)

    return {
        "estimate": round(est, 6),
        "se": round(se, 6),
        "ci95_low": round(est - t_crit * se, 6),
        "ci95_high": round(est + t_crit * se, 6),
        "f_stat": round(f_stat, 4),
        "df_denom": round(df_es, 2),
        "p_two_sided": round(p_val, 6),
    }


def obuchowski_rockette_hillis_contrast(diff_matrix: np.ndarray) -> Dict[str, float]:
    """
    Classical Obuchowski-Rockette-Hillis (ORH) delete-one-case jackknife F-test
    for a paired (R, C) reader-case contrast matrix `D_{r, c}`.
    """
    D = np.asarray(diff_matrix, dtype=np.float64)
    R, C = D.shape
    reader_means = np.mean(D, axis=1)
    est = float(np.mean(reader_means))
    ms_r = float(np.sum((reader_means - est) ** 2) / max(1, R - 1))

    # Delete-one-case jackknife covariance matrix across the R readers
    c_sums = np.sum(D, axis=1, keepdims=True)
    loo_means = (c_sums - D) / float(C - 1)  # (R, C)
    centered = loo_means - np.mean(loo_means, axis=1, keepdims=True)
    cov_jk = ((C - 1.0) / float(C)) * (centered @ centered.T)  # (R, R)

    var_err = float(np.mean(np.diag(cov_jk)))
    cov1 = float((np.sum(cov_jk) - np.trace(cov_jk)) / max(1, R * (R - 1)))
    denom_term = max(1e-15, ms_r + max(0.0, R * cov1))
    f_orh = (R * (est ** 2)) / denom_term
    df2 = (denom_term ** 2) / ((ms_r ** 2) / max(1, R - 1)) if ms_r > 0 else float(C - 1)
    se = math.sqrt(denom_term / float(R))
    t_crit = _t_crit_95(df2)
    p_val = _f_dist_sf(f_orh, 1.0, df2)

    return {
        "estimate": round(est, 6),
        "se": round(se, 6),
        "ci95_low": round(est - t_crit * se, 6),
        "ci95_high": round(est + t_crit * se, 6),
        "f_stat": round(f_orh, 4),
        "df_denom": round(df2, 2),
        "var_reader_err": round(var_err, 6),
        "cov1": round(cov1, 6),
        "p_two_sided": round(p_val, 6),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni multiplicity adjustment preserving original order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def signal_detection_parameters(
    y_true_stages: Sequence[int],
    pred_stages: Sequence[int],
) -> Dict[str, float]:
    """
    Computes binary operative discriminability d' and decision criterion c across
    G0-G1 (non-operative) vs G2-G3 (operative) with log-linear (+0.5 / +1.0) adjustment.
    """
    y = np.asarray(y_true_stages, dtype=int)
    p = np.asarray(pred_stages, dtype=int)
    op_mask = y >= 2
    nonop_mask = y <= 1
    n_op = int(np.sum(op_mask))
    n_nonop = int(np.sum(nonop_mask))
    assert n_op > 0 and n_nonop > 0

    hit_rate = (float(np.sum(p[op_mask] >= 2)) + 0.5) / (float(n_op) + 1.0)
    fa_rate = (float(np.sum(p[nonop_mask] >= 2)) + 0.5) / (float(n_nonop) + 1.0)
    nd = NormalDist()
    z_h = nd.inv_cdf(hit_rate)
    z_f = nd.inv_cdf(fa_rate)
    return {
        "hit_rate_adj": round(hit_rate, 5),
        "false_alarm_rate_adj": round(fa_rate, 5),
        "d_prime": round(z_h - z_f, 5),
        "criterion_c": round(-0.5 * (z_h + z_f), 5),
    }
