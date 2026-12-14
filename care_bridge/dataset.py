"""
De-Identified Dataset Loaders & Radiographic Prior Extractors for CARE-Bridge.

Supports:
  1. `ClinicalCariesDataset`: Generic manifest-driven periapical dataset supporting both
     chairside clinical staging (`supervision_mode="clinical"`) and strict zero-clinical-exposure
     radiographic consensus training (`supervision_mode="consensus_upper_mode"` or
     `"consensus_mean_tie"`, where empty-mask gating depends exclusively on `y_cons == 0`).
  2. `PublicCariesDataset`: Unified loader for public dental radiograph benchmarks
     (Mexico Periapical-916, Prague-100 Bitewing, DC1000 Panoramic crops, MICCAI DENTEX).
"""

from collections import Counter
import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from .math_ops import dawid_skene_spatial_em

DEFAULT_RATER_KEYS: Sequence[str] = ("R1", "R2", "R3", "R4", "R5")


def parse_human_panel_targets(
    raters_raw: Dict[str, object],
    tooth_idx: int = 0,
    clinical_severity: Optional[int] = None,
    rater_keys: Sequence[str] = DEFAULT_RATER_KEYS,
    tie_rule: str = "upper_mode",
) -> Dict[str, object]:
    """
    Extracts blinded multi-dentist voting distribution and plurality consensus stage.
    When `clinical_severity` is None (strict zero-clinical-exposure consensus mode),
    clinical discrepancy targets default to 0.0 without touching chairside stages.
    """
    assert tie_rule in ("upper_mode", "mean_tie"), f"Unsupported tie_rule: {tie_rule}"
    grades: List[int] = []
    keys_to_read = list(rater_keys) if all(k in raters_raw for k in rater_keys) else sorted(raters_raw.keys())
    for rk in keys_to_read:
        val = raters_raw.get(rk)
        if val is None:
            continue
        nums = [int(x) for x in re.findall(r"\d+", str(val)) if int(x) in (0, 1, 2, 3)]
        if not nums:
            continue
        grades.append(nums[tooth_idx] if tooth_idx < len(nums) else nums[0])

    if len(grades) == 0:
        fallback_stage = int(clinical_severity) if clinical_severity is not None else 0
        dist = np.zeros(4, dtype=np.float32)
        dist[fallback_stage] = 1.0
        return {
            "human_dist": dist,
            "human_majority_grade": fallback_stage,
            "human_overcall_rate": 0.0,
            "human_understage_rate": 0.0,
            "has_human_panel": 0.0,
        }

    dist = np.zeros(4, dtype=np.float32)
    for g in grades:
        dist[g] += 1.0 / float(len(grades))

    counts = Counter(grades)
    max_freq = max(counts.values())
    modes = sorted(k for k, fv in counts.items() if fv == max_freq)
    if len(modes) == 1 or tie_rule == "upper_mode":
        maj_grade = int(max(modes))
    else:
        maj_grade = int(min(3, max(0, int(math.floor(sum(grades) / float(len(grades)) + 0.5)))))

    if clinical_severity is not None:
        overcall = float(np.mean([g >= 2 for g in grades])) if clinical_severity <= 1 else 0.0
        understage = float(np.mean([g <= 2 for g in grades])) if clinical_severity == 3 else 0.0
    else:
        overcall = 0.0
        understage = 0.0

    return {
        "human_dist": dist,
        "human_majority_grade": maj_grade,
        "human_overcall_rate": overcall,
        "human_understage_rate": understage,
        "has_human_panel": 1.0 if len(grades) >= 3 else 0.0,
    }


def encode_fdi_and_age_covariates(
    fdi_str: str, age_val: Optional[float], is_upper_hint: Optional[bool] = None
) -> np.ndarray:
    """Encodes routine 7-dimensional header vector: normalized age + FDI arch and tooth type."""
    cov = np.zeros(7, dtype=np.float32)
    cov[0] = float(age_val) / 100.0 if isinstance(age_val, (int, float)) else 0.424
    digits = "".join(ch for ch in str(fdi_str) if ch.isdigit())
    if len(digits) >= 2:
        quad = int(digits[0])
        pos = int(digits[1])
        cov[1] = 1.0 if quad in (1, 2, 5, 6) else -1.0
        if pos in (1, 2):
            cov[2] = 1.0
        elif pos == 3:
            cov[3] = 1.0
        elif pos in (4, 5):
            cov[4] = 1.0
        else:
            cov[5] = 1.0
        cov[6] = np.clip((pos - 1.0) / 7.0, 0.0, 1.0)
    else:
        cov[1] = 1.0 if is_upper_hint else -1.0
        cov[5] = 1.0
        cov[6] = 0.7
    return cov


def scrub_burned_white_overlays(gray_arr: np.ndarray) -> np.ndarray:
    """Inpaints burned-in white border orientation/ruler markers before cropping."""
    arr = gray_arr.astype(np.float32).copy()
    H, W = arr.shape
    border_zone = np.zeros((H, W), dtype=bool)
    bh, bw = int(0.24 * H), int(0.22 * W)
    border_zone[:bh, :] = True
    border_zone[-int(0.12 * H) :, :] = True
    border_zone[:, :bw] = True
    border_zone[:, -bw:] = True
    text_mask = (arr >= 250.0) & border_zone
    if np.any(text_mask):
        bg_val = (
            float(np.percentile(arr[border_zone & (~text_mask)], 35))
            if np.any(border_zone & (~text_mask))
            else 20.0
        )
        arr[text_mask] = bg_val
    return arr


def approximate_edt_2d(binary_mask: np.ndarray) -> np.ndarray:
    """Euclidean distance transform via `scipy.ndimage` (with pure-NumPy fallback)."""
    try:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~binary_mask).astype(np.float32)
    except ImportError:
        pass

    H, W = binary_mask.shape
    MAX_G = 80
    if max(H, W) > MAX_G:
        scale_h, scale_w = H / float(MAX_G), W / float(MAX_G)
        small_mask = (
            np.array(
                Image.fromarray((binary_mask.astype(np.uint8) * 255)).resize(
                    (MAX_G, MAX_G), Image.Resampling.NEAREST
                )
            )
            > 127
        )
        if not np.any(small_mask) and np.any(binary_mask):
            ys, xs = np.where(binary_mask)
            small_mask[
                np.clip((ys * MAX_G) // H, 0, MAX_G - 1),
                np.clip((xs * MAX_G) // W, 0, MAX_G - 1),
            ] = True
        d_small = approximate_edt_2d(small_mask) * (0.5 * (scale_h + scale_w))
        return np.array(
            Image.fromarray(d_small).resize((W, H), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    INF = 1e12
    f = np.where(binary_mask, 0.0, INF)

    def edt_1d_rows(grid: np.ndarray) -> np.ndarray:
        n_rows, n_cols = grid.shape
        out = np.empty_like(grid)
        v = np.zeros(n_cols, dtype=np.int32)
        z = np.zeros(n_cols + 1, dtype=np.float64)
        for r in range(n_rows):
            f_row = grid[r]
            k = 0
            v[0], z[0], z[1] = 0, -INF, INF
            for q in range(1, n_cols):
                while True:
                    vk = v[k]
                    s = ((f_row[q] + q * q) - (f_row[vk] + vk * vk)) / (2.0 * (q - vk))
                    if s <= z[k]:
                        k -= 1
                        if k < 0:
                            k, v[0], z[0], z[1] = 0, q, -INF, INF
                            break
                    else:
                        k += 1
                        v[k], z[k], z[k + 1] = q, s, INF
                        break
            k = 0
            for q in range(n_cols):
                while z[k + 1] < q:
                    k += 1
                dx = q - v[k]
                out[r, q] = dx * dx + f_row[v[k]]
        return out

    d_cols = edt_1d_rows(f)
    return np.sqrt(np.maximum(edt_1d_rows(d_cols.T).T, 0.0)).astype(np.float32)


def extract_radiographic_anatomy_priors(
    norm_img: np.ndarray,
    is_upper_arch: bool,
    target_center_x: float = 0.5,
) -> Dict[str, np.ndarray]:
    H, W = norm_img.shape
    p55 = float(np.percentile(norm_img, 55))
    p97 = float(np.percentile(norm_img, 97))
    rest_thresh = max(p97, 0.88)
    restoration_mask = (norm_img >= rest_thresh).astype(np.float32)
    hard_tissue = ((norm_img >= p55) & (norm_img < rest_thresh)).astype(np.float32)
    if hard_tissue.sum() < 0.05 * H * W:
        hard_tissue = (norm_img >= np.median(norm_img)).astype(np.float32)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, H, dtype=np.float32),
        np.linspace(0.0, 1.0, W, dtype=np.float32),
        indexing="ij",
    )
    crown_y_mask = (yy >= 0.30).astype(np.float32) if is_upper_arch else (yy <= 0.70).astype(np.float32)
    horiz_window = (np.abs(xx - target_center_x) <= 0.30).astype(np.float32)
    target_tooth_mask = np.clip((hard_tissue + restoration_mask) * horiz_window * crown_y_mask, 0.0, 1.0)
    if target_tooth_mask.sum() < 32:
        target_tooth_mask = horiz_window * crown_y_mask

    core_window = (np.abs(xx - target_center_x) <= 0.12) & (yy >= 0.28) & (yy <= 0.72)
    tooth_interior = (norm_img >= np.percentile(norm_img, 35)) & core_window
    if np.any(tooth_interior):
        pulp_seed = tooth_interior & (norm_img <= np.percentile(norm_img[tooth_interior], 35))
    else:
        pulp_seed = np.zeros((H, W), dtype=bool)
    if not np.any(pulp_seed):
        pulp_seed[H // 2 - 4 : H // 2 + 4, int(target_center_x * W) - 4 : int(target_center_x * W) + 4] = True

    air_seed = norm_img < np.percentile(norm_img, 20)
    if not np.any(air_seed):
        air_seed[0 if not is_upper_arch else -1, :] = True

    diag_len = float(np.hypot(H, W))
    dist_pulp = approximate_edt_2d(pulp_seed) / diag_len
    dist_surface = approximate_edt_2d(air_seed) / diag_len

    cervical_profile = np.exp(-((yy - 0.50) ** 2) / (2.0 * (0.12 ** 2))).astype(np.float32)
    if np.any(restoration_mask > 0.5):
        dist_rest = approximate_edt_2d(restoration_mask > 0.5) / diag_len
        rest_prox = np.exp(-dist_rest / 0.06).astype(np.float32)
    else:
        rest_prox = np.zeros((H, W), dtype=np.float32)

    return {
        "ref_hard_tissue_mask": hard_tissue[None, :, :],
        "target_tooth_mask": target_tooth_mask[None, :, :],
        "restoration_mask": restoration_mask[None, :, :],
        "dist_surface": dist_surface[None, :, :],
        "dist_pulp": dist_pulp[None, :, :],
        "artifact_basis": np.stack([cervical_profile, rest_prox], axis=-1),
    }


class ClinicalCariesDataset(Dataset):
    """
    De-identified manifest dataset for periapical caries staging.

    Args:
        data_root: Root folder resolving relative `image.rel_path` and polygon JSON paths.
        manifest_path: Path to JSON manifest (see `README.md` for schema).
        split_cohort: Cohort filter (`"dev_2025"`, `"temporal_test_2026"`, or `"all"`).
        cv_folds: Optional list of 0..4 cross-validation fold indices.
        supervision_mode: `"clinical"`, `"consensus_upper_mode"`, or `"consensus_mean_tie"`.
            Under consensus modes, empty-mask gating and stage labels depend strictly on
            blinded dentist votes (zero exposure to clinical `severity`).
    """

    def __init__(
        self,
        data_root: str,
        manifest_path: str,
        split_cohort: str = "dev_2025",
        cv_folds: Optional[List[int]] = None,
        single_tooth_only: bool = True,
        image_size: int = 384,
        augment: bool = False,
        supervision_mode: str = "clinical",
        rater_keys: Sequence[str] = DEFAULT_RATER_KEYS,
    ):
        super().__init__()
        assert supervision_mode in ("clinical", "consensus_upper_mode", "consensus_mean_tie")
        self.data_root = data_root
        self.image_size = image_size
        self.augment = augment
        self.supervision_mode = supervision_mode
        self.rater_keys = tuple(rater_keys)

        with open(manifest_path, "r", encoding="utf-8") as f:
            raw_manifest = json.load(f)

        tie_rule = "mean_tie" if supervision_mode == "consensus_mean_tie" else "upper_mode"
        is_zero_clin = supervision_mode != "clinical"
        self.samples: List[Dict] = []

        for entry in raw_manifest:
            if entry.get("quarantined_conflict", False):
                continue
            if split_cohort != "all" and entry.get("split_cohort") != split_cohort:
                continue
            if cv_folds is not None and entry.get("cv_fold") not in cv_folds:
                continue
            if single_tooth_only and not entry.get("is_single_tooth", True):
                continue

            targets = entry["teeth_targets"]
            n_t = len(targets)
            for idx_t, t_info in enumerate(targets):
                clin_sev = int(t_info.get("severity", 0))
                if clin_sev not in (0, 1, 2, 3):
                    continue
                center_x = 0.5 if n_t == 1 else (0.35 + 0.30 * (idx_t / max(1, n_t - 1)))
                human_stats = parse_human_panel_targets(
                    entry.get("raters_raw", {}),
                    tooth_idx=idx_t,
                    clinical_severity=None if is_zero_clin else clin_sev,
                    rater_keys=self.rater_keys,
                    tie_rule=tie_rule,
                )
                effective_stage = (
                    int(human_stats["human_majority_grade"]) if is_zero_clin else clin_sev
                )
                self.samples.append({
                    "id": entry["id"],
                    "cluster_id": entry.get("cluster_id", entry["id"]),
                    "age": entry.get("age", 40.0),
                    "fdi": str(t_info["fdi"]),
                    "clinical_severity": clin_sev,
                    "effective_stage": effective_stage,
                    "center_x": float(center_x),
                    "image_meta": entry["image"],
                    "polygon_jsons": entry.get("clean_polygon_jsons", {}),
                    "human_stats": human_stats,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def _rasterize_raters(
        self, polygon_jsons: Dict[str, Optional[str]], roi_xyxy: List[int], gate_stage: int
    ) -> np.ndarray:
        S = self.image_size
        keys = list(self.rater_keys) if any(k in polygon_jsons for k in self.rater_keys) else sorted(polygon_jsons.keys())
        n_r = max(5, len(keys))
        if gate_stage == 0:
            return np.zeros((n_r, S, S), dtype=np.float32)
        x0, y0, x1, y1 = roi_xyxy
        rw, rh = max(1.0, float(x1 - x0)), max(1.0, float(y1 - y0))
        masks = np.zeros((n_r, S, S), dtype=np.float32)
        for r_idx, rk in enumerate(keys[:n_r]):
            rel_p = polygon_jsons.get(rk)
            if not rel_p:
                continue
            full_p = os.path.join(self.data_root, rel_p)
            if not os.path.exists(full_p):
                continue
            with open(full_p, "r", encoding="utf-8") as f:
                jd = json.load(f)
            canvas = Image.new("L", (S, S), 0)
            draw = ImageDraw.Draw(canvas)
            for sh in jd.get("shapes", []):
                pts = sh.get("points", [])
                if len(pts) >= 3:
                    draw.polygon([((p[0] - x0) / rw * S, (p[1] - y0) / rh * S) for p in pts], fill=1)
            masks[r_idx] = np.array(canvas, dtype=np.float32)
        return masks[:5]

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.samples[idx]
        S = self.image_size
        img_path = os.path.join(self.data_root, item["image_meta"]["rel_path"])
        raw_gray = np.array(Image.open(img_path).convert("L"))
        clean_gray = scrub_burned_white_overlays(raw_gray)
        x0, y0, x1, y1 = item["image_meta"].get("content_roi_xyxy", [0, 0, raw_gray.shape[1], raw_gray.shape[0]])
        cropped = clean_gray[y0:y1, x0:x1]
        resized = np.array(
            Image.fromarray(cropped.astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        rater_masks = self._rasterize_raters(item["polygon_jsons"], [x0, y0, x1, y1], item["effective_stage"])
        center_x = item["center_x"]
        if self.augment and np.random.rand() < 0.5:
            resized = np.ascontiguousarray(resized[:, ::-1])
            rater_masks = np.ascontiguousarray(rater_masks[:, :, ::-1])
            center_x = 1.0 - center_x

        em_res = dawid_skene_spatial_em(rater_masks, max_iter=15)
        cov = encode_fdi_and_age_covariates(item["fdi"], item["age"])
        priors = extract_radiographic_anatomy_priors(resized, is_upper_arch=bool(cov[1] > 0), target_center_x=center_x)
        hs = item["human_stats"]

        return {
            "id": item["id"],
            "cluster_id": item["cluster_id"],
            "fdi": item["fdi"],
            "image": torch.from_numpy(resized[None, :, :]),
            "center_x": torch.tensor(center_x, dtype=torch.float32),
            "consensus_q": torch.from_numpy(em_res["posterior_q"].astype(np.float32)[None, :, :]),
            "u_epistemic": torch.from_numpy(em_res["u_epistemic"].astype(np.float32)[None, :, :]),
            "rater_masks": torch.from_numpy(rater_masks),
            "ref_hard_tissue_mask": torch.from_numpy(priors["ref_hard_tissue_mask"]),
            "target_tooth_mask": torch.from_numpy(priors["target_tooth_mask"]),
            "restoration_mask": torch.from_numpy(priors["restoration_mask"]),
            "dist_surface": torch.from_numpy(priors["dist_surface"]),
            "dist_pulp": torch.from_numpy(priors["dist_pulp"]),
            "artifact_basis": torch.from_numpy(priors["artifact_basis"]),
            "covariates": torch.from_numpy(cov),
            "severity": torch.tensor(item["effective_stage"], dtype=torch.long),
            "clinical_severity_eval": torch.tensor(item["clinical_severity"], dtype=torch.long),
            "human_majority_grade": torch.tensor(hs["human_majority_grade"], dtype=torch.long),
            "human_dist": torch.from_numpy(hs["human_dist"]),
            "human_overcall_rate": torch.tensor(hs["human_overcall_rate"], dtype=torch.float32),
            "human_understage_rate": torch.tensor(hs["human_understage_rate"], dtype=torch.float32),
            "has_human_panel": torch.tensor(hs["has_human_panel"], dtype=torch.float32),
        }


class PublicCariesDataset(Dataset):
    """Unified adapter for public dental radiograph benchmarks (Periapical-916 / Prague-100 / DENTEX / DC1000)."""

    def __init__(
        self,
        manifest_json_path: str,
        data_root: Optional[str] = None,
        image_size: int = 384,
        augment: bool = False,
    ):
        super().__init__()
        with open(manifest_json_path, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        self.data_root = data_root or os.path.dirname(os.path.abspath(manifest_json_path))
        self.image_size = image_size
        self.augment = augment

    def _resolve(self, p: str) -> str:
        if os.path.exists(p):
            return p
        return os.path.join(self.data_root, p)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        it = self.items[idx]
        S = self.image_size
        im = np.array(
            Image.open(self._resolve(it["image_path"])).convert("L").resize((S, S), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        m_paths = [self._resolve(mp) for mp in it.get("mask_paths", [])]
        if m_paths:
            ms = [
                (np.array(Image.open(mp).convert("L").resize((S, S), Image.Resampling.NEAREST)) > 127).astype(np.float32)
                for mp in m_paths
            ]
            if len(ms) < 5:
                ms = (ms * 5)[:5]
            rater_masks = np.stack(ms[:5], axis=0)
        else:
            rater_masks = np.zeros((5, S, S), dtype=np.float32)

        em_res = dawid_skene_spatial_em(rater_masks, max_iter=15)
        cov = encode_fdi_and_age_covariates(it.get("fdi", "36"), it.get("age", 40.0))
        priors = extract_radiographic_anatomy_priors(im, is_upper_arch=bool(cov[1] > 0))
        sev = int(it.get("severity", 0))
        h_dist = np.zeros(4, dtype=np.float32)
        h_dist[min(3, max(0, sev))] = 1.0

        return {
            "id": str(it["id"]),
            "cluster_id": str(it.get("cluster_id", it["id"])),
            "fdi": str(it.get("fdi", "36")),
            "image": torch.from_numpy(im[None, :, :]),
            "center_x": torch.tensor(0.5, dtype=torch.float32),
            "consensus_q": torch.from_numpy(em_res["posterior_q"].astype(np.float32)[None, :, :]),
            "u_epistemic": torch.from_numpy(em_res["u_epistemic"].astype(np.float32)[None, :, :]),
            "rater_masks": torch.from_numpy(rater_masks),
            "ref_hard_tissue_mask": torch.from_numpy(priors["ref_hard_tissue_mask"]),
            "target_tooth_mask": torch.from_numpy(priors["target_tooth_mask"]),
            "restoration_mask": torch.from_numpy(priors["restoration_mask"]),
            "dist_surface": torch.from_numpy(priors["dist_surface"]),
            "dist_pulp": torch.from_numpy(priors["dist_pulp"]),
            "artifact_basis": torch.from_numpy(priors["artifact_basis"]),
            "covariates": torch.from_numpy(cov),
            "severity": torch.tensor(sev, dtype=torch.long),
            "clinical_severity_eval": torch.tensor(sev, dtype=torch.long),
            "human_majority_grade": torch.tensor(sev, dtype=torch.long),
            "human_dist": torch.from_numpy(h_dist),
            "human_overcall_rate": torch.tensor(0.0, dtype=torch.float32),
            "human_understage_rate": torch.tensor(0.0, dtype=torch.float32),
            "has_human_panel": torch.tensor(0.0, dtype=torch.float32),
        }
