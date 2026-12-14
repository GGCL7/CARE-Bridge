# CARE-Bridge

**Evaluating Dental AI and Assisted Readers at the Operative Threshold for Caries**

Official PyTorch implementation of **CARE-Bridge**, matched consensus-versus-clinical supervision controls, ordinal conformal risk calibration, and dual-reference / multi-reader multi-case (MRMC) statistical inference.

---

## Overview

This repository provides the core modelling, calibration, and statistical verification codebase for evaluating dental caries staging systems (`G0`–`G3`) across chairside clinical staging ($Y_{\text{clin}}$) and blinded radiographic consensus ($Y_{\text{cons}}$), with particular focus on the `G1`–`G2` study operative threshold:

1. **CARE-Bridge Architecture (`care_bridge/model.py`)**:
   - Single-channel `[0, 1]` radiograph backbone (`ConvNeXt-Small` initialized from ImageNet-22k via `timm`, built-in `ResUNet-FPN`, or `DINOv2` / `SAM-ViT` adapters) paired with a prompt-conditioned Stage-0 `DentalAnatomyParser`.
   - Row-wise Beer–Lambert-inspired radiodensity deficit and pulp-directed demineralization Jacobian flux injected through a zero-initialized late residual gate (`AnatomyFeatureModulator`).
   - Dawid–Skene spatial expectation–maximization (`dawid_skene_spatial_em`), scale-invariant pulp-invasion depth index $\eta \in [0, 1]$, and a strictly monotone cumulative-link ordinal head (`MonotoneClinicalOrdinalHead`).
   - Stop-gradient auxiliary stream (`HumanPitfallPredictorHead`) predicting unassisted radiographic panel discrepancies.
2. **Asymmetric Clinical Bayes & Contiguous Ordinal Conformal Calibration (`care_bridge/math_ops.py`)**:
   - Out-of-fold temperature scaling and finite-sample split Conformal Risk Control (`AsymmetricConformalClinicalGate`) producing interval-closed contiguous candidate stage sets across the `G1`–`G2` and `G2`–`G3` boundaries.
3. **Matched Baselines & Supervision Controls (`care_bridge/baselines.py`, `train_and_eval.py`)**:
   - Strict zero-clinical-exposure consensus training (`--supervision consensus_upper_mode` or `consensus_mean_tie`, gating empty masks and selecting validation checkpoints exclusively on blinded consensus labels) versus clinical-stage supervision (`--supervision clinical`).
   - Matched comparators including `UNet++` with `CORAL`, `DINOv2`, `SAM-ViT`, noisy-label learning losses (`GCE`, `SCE`, small-loss `Co-Filtering`, `T-Revision`, forward transition-matrix correction), and unordered conformal baselines (`APS`, `RAPS`).
4. **Statistical Inference (`statistical_inference.py`)**:
   - Paired cluster bootstrap ($B = 10,000$) for dual-reference $\Delta\text{QWK}$, difference-in-differences $\Delta\Delta\text{QWK}$, and `G1`–`G2` threshold accuracy gain difference ($\Delta\Delta\text{ThrAcc}$).
   - Two-way random-effects Efron–Stein additive jackknife (reader + case) $F$-tests with Satterthwaite degrees of freedom, Obuchowski–Rockette–Hillis (ORH) delete-one-case jackknife $F$-tests, Holm–Bonferroni adjustment, and Signal Detection Theory ($d'$, $c$).

---

## Repository Structure

```text
.
├── care_bridge/
│   ├── __init__.py
│   ├── anatomy_parser.py        # Stage-0 prompt-conditioned 4-structure dental anatomy U-Net
│   ├── baselines.py             # DINOv2/SAM-ViT adapters, UNet++ CORAL, GCE/SCE/T-Revision, APS/RAPS
│   ├── dataset.py               # De-identified clinical & public benchmark dataset loaders
│   ├── losses.py                # Multi-stream CAREBridgeCriterion (clinical & zero-leak consensus modes)
│   ├── math_ops.py              # Beer-Lambert deficit, WLS pulp flux, 2-pass MGS, Dawid-Skene EM, conformal gate
│   ├── metacognitive.py         # Cohort Dawid-Skene reliability & stop-gradient discrepancy heads
│   ├── metrics.py               # QWK, G1-G2 threshold accuracy, stage-specific error rates, ECE, DCA, Dice
│   └── model.py                 # CAREBridgeNet (V0..V4 ablation modes)
├── demo_smoke_test.py           # Standalone synthetic smoke test & mathematical theorem verifier (no data needed)
├── eval_public_benchmarks.py    # External evaluation CLI for public dental radiograph benchmarks
├── pretrain_anatomy_parser.py   # Stage-0 non-caries anatomy parser pretraining CLI
├── statistical_inference.py     # Paired cluster bootstrap & two-way Efron-Stein / ORH MRMC inference
├── train_and_eval.py            # 5-fold cross-validation training, split-OOF calibration & holdout evaluation
├── requirements.txt
└── LICENSE
```

---

## System Requirements & Installation

- **Operating System**: Linux or macOS (CPU, NVIDIA CUDA GPU, or Apple Silicon MPS)
- **Python**: `>= 3.10`
- **Dependencies**: PyTorch `>= 2.1`, `torchvision`, `timm >= 0.9.12`, `numpy`, `scipy`, `Pillow`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Typical installation time on a standard workstation is under 2 minutes.

---

## Quickstart: Standalone Verification (Zero Private Data Required)

Run the self-contained verification and synthetic end-to-end training/inference smoke test:

```bash
python demo_smoke_test.py
```

Expected runtime is **5–10 seconds** on a standard CPU. The script verifies:
1. Beer–Lambert affine exposure and axial cervical-burnout invariance;
2. Signed local WLS Jacobian polarity and $SO(2)$ equivariance;
3. Two-pass `float64` Modified Gram–Schmidt machine-precision orthogonality;
4. Dawid–Skene spatial EM monotone log-likelihood ascent and Shannon entropy decomposition;
5. Scale-invariant pulp-geodesic depth index $\eta$ and strictly monotone cumulative-link simplex;
6. Finite-sample split Conformal Risk Control empirical risk guarantee;
7. End-to-end forward/backward training across all ablation modes (`V0`–`V4`) under both clinical supervision and strict zero-clinical-exposure consensus supervision on synthetic radiographs;
8. Dual-reference paired cluster bootstrap and two-way Efron–Stein / ORH MRMC inference.

---

## Training & Evaluation

### 1. Manifest Schema (De-Identified Format)

`ClinicalCariesDataset` reads a JSON list of de-identified examination records:

```json
[
  {
    "id": "CASE_0001",
    "cluster_id": "CLUSTER_0001",
    "split_cohort": "dev_2025",
    "cv_fold": 0,
    "is_single_tooth": true,
    "age": 38,
    "image": {
      "rel_path": "images/CASE_0001.png",
      "content_roi_xyxy": [0, 0, 512, 512]
    },
    "teeth_targets": [
      {"fdi": "36", "severity": 2}
    ],
    "raters_raw": {
      "R1": 2, "R2": 2, "R3": 1, "R4": 2, "R5": 3
    },
    "clean_polygon_jsons": {
      "R1": "polygons/CASE_0001_R1.json",
      "R2": "polygons/CASE_0001_R2.json",
      "R3": "polygons/CASE_0001_R3.json",
      "R4": "polygons/CASE_0001_R4.json",
      "R5": "polygons/CASE_0001_R5.json"
    }
  }
]
```

### 2. Clinical-Stage vs. Zero-Clinical-Exposure Consensus Training

```bash
# Optional Stage-0 non-caries anatomy parser warm-start
python pretrain_anatomy_parser.py \
  --data_root /path/to/public_anatomy_data \
  --anatomy_manifest /path/to/anatomy_manifest.json \
  --out_ckpt outputs/anatomy_parser_pretrained.pt

# (A) Clinically supervised CARE-Bridge (5-fold CV + split-OOF conformal calibration)
python train_and_eval.py \
  --data_root /path/to/dataset_root \
  --manifest_path /path/to/manifest.json \
  --ablation V4_full_care_bridge \
  --supervision clinical \
  --backbone convnext_small.fb_in22k \
  --anatomy_ckpt outputs/anatomy_parser_pretrained.pt \
  --image_size 384 --epochs 45 --batch_size 16 --lr 5e-4 --weight_decay 1e-4

# (B) Matched zero-clinical-exposure consensus control (never touches clinical stages)
python train_and_eval.py \
  --data_root /path/to/dataset_root \
  --manifest_path /path/to/manifest.json \
  --ablation V4_full_care_bridge \
  --supervision consensus_upper_mode \
  --backbone convnext_small.fb_in22k \
  --anatomy_ckpt outputs/anatomy_parser_pretrained.pt \
  --image_size 384 --epochs 45 --batch_size 16 --lr 5e-4 --weight_decay 1e-4
```

### 3. External Public Benchmark Evaluation

```bash
python eval_public_benchmarks.py \
  --data_root /path/to/public_benchmark_root \
  --public_manifest /path/to/public_benchmark_manifest.json \
  --checkpoints outputs/V4_full_care_bridge_clinical_convnext_small.fb_in22k/model_fold{0..4}.pt \
  --ablation V4_full_care_bridge \
  --backbone convnext_small.fb_in22k
```

---

## Publicly Available Datasets

No third-party or private clinical radiographs are redistributed in this repository. The four public dental imaging datasets evaluated in the study can be downloaded directly from their official repositories under their respective licences:

1. **Mexico Periapical-916 Dataset** (Torres Mendez et al., intraoral periapical radiographs with restoration and caries polygon annotations):  
   https://doi.org/10.17632/znby8r7bvc.1
2. **Prague Bitewing-100 Dataset** (Kybic, Tichý & Kunt, 100 bitewing radiographs annotated independently by five senior experts and three novice dentists):  
   https://doi.org/10.17632/4fbdxs7s7w.1
3. **DC1000 Panoramic Caries Benchmark** (Wang et al., panoramic dental radiographs for caries segmentation):  
   https://github.com/Zzz512/MLUA
4. **MICCAI DENTEX Panoramic Tooth Enumeration & Diagnosis Benchmark** (Hamamci et al., panoramic radiographs with tooth bounding boxes and diagnostic labels):  
   https://doi.org/10.5281/zenodo.7812323

---

## Data Privacy & Availability

Raw hospital radiographs and clinical charts from the participating hospitals are protected under institutional ethics approvals and are **not** included in this repository. De-identified case-level Source Data tables (containing anonymised cluster identifiers, reference stages, model predictions, conformal sets, and paired reader-study ratings reproducing the manuscript tables and figures) accompany the published article.

---

## Licence

This codebase is released under the [MIT License](LICENSE).
