"""GPU/CPU perceptual frame analyzer and 64x64 Delta-QP ROI map generator."""

from .analyzer import HybridPerceptualAnalyzer
from .base import BasePerceptualAnalyzer, FrameAnalysis, SceneType
from .hdr_norm import (
    NormalizedLuma,
    hlg_inverse_oetf_to_nits,
    nits_to_pq_oetf,
    normalize_code_values,
    normalize_luma_hdr_aware,
    pq_eotf_to_nits,
    sdr_bt709_to_nits,
)
from .neural_model import IAV1PerceptualNet, NeuralPerceptualAnalyzer, NumpyPerceptualNet
from .roi_generator import generate_delta_qp_map_numpy
from .scene_classifier import SceneFeatures, classify_scene_from_features

__all__ = [
    "BasePerceptualAnalyzer",
    "FrameAnalysis",
    "HybridPerceptualAnalyzer",
    "IAV1PerceptualNet",
    "NeuralPerceptualAnalyzer",
    "NormalizedLuma",
    "NumpyPerceptualNet",
    "SceneFeatures",
    "SceneType",
    "classify_scene_from_features",
    "generate_delta_qp_map_numpy",
    "hlg_inverse_oetf_to_nits",
    "nits_to_pq_oetf",
    "normalize_code_values",
    "normalize_luma_hdr_aware",
    "pq_eotf_to_nits",
    "sdr_bt709_to_nits",
]
