"""
CARE-Bridge: Clinical-Reference Evaluation, Physics-Guided Ordinal Calibration,
and Conformal Risk Control for Dental Caries Staging.
"""

__version__ = "1.0.0"

from .anatomy_parser import DentalAnatomyParser
from .dataset import ClinicalCariesDataset, PublicCariesDataset
from .losses import CAREBridgeCriterion
from .math_ops import (
    DEFAULT_DENTAL_COST_MATRIX,
    AsymmetricConformalClinicalGate,
    DifferentiablePulpFluxConv,
    MonotoneClinicalOrdinalHead,
    beer_lambert_axial_normalize,
    compute_pulp_invasion_ratio,
    dawid_skene_spatial_em,
    modified_gram_schmidt_tri_orthogonal,
)
from .metacognitive import CohortRaterReliabilityModel, HumanPitfallPredictorHead
from .metrics import compute_full_clinical_metrics, quadratic_weighted_kappa
from .model import VALID_ABLATION_MODES, CAREBridgeNet

__all__ = [
    "__version__",
    "VALID_ABLATION_MODES",
    "CAREBridgeNet",
    "DentalAnatomyParser",
    "CAREBridgeCriterion",
    "DEFAULT_DENTAL_COST_MATRIX",
    "AsymmetricConformalClinicalGate",
    "DifferentiablePulpFluxConv",
    "MonotoneClinicalOrdinalHead",
    "beer_lambert_axial_normalize",
    "compute_pulp_invasion_ratio",
    "dawid_skene_spatial_em",
    "modified_gram_schmidt_tri_orthogonal",
    "CohortRaterReliabilityModel",
    "HumanPitfallPredictorHead",
    "ClinicalCariesDataset",
    "PublicCariesDataset",
    "compute_full_clinical_metrics",
    "quadratic_weighted_kappa",
]
