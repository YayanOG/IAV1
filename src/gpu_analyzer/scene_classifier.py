"""Real-time perceptual content classifier (cinema, anime, youtube_text_ui, high_motion)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .base import SceneType


@dataclass(frozen=True)
class SceneFeatures:
    """Compact spatial-temporal features extracted from a normalized luma frame."""

    flat_ratio: float
    sharp_edge_ratio: float
    text_ui_density: float
    histogram_sparsity: float
    motion_mad: float
    mean_gradient: float

    def to_dict(self) -> Dict[str, float]:
        """Serialize features as plain floats."""
        return {
            "flat_ratio": round(self.flat_ratio, 5),
            "sharp_edge_ratio": round(self.sharp_edge_ratio, 5),
            "text_ui_density": round(self.text_ui_density, 5),
            "histogram_sparsity": round(self.histogram_sparsity, 5),
            "motion_mad": round(self.motion_mad, 5),
            "mean_gradient": round(self.mean_gradient, 5),
        }


def classify_scene_from_features(features: SceneFeatures) -> SceneType:
    """Classify a video frame into one of the four IAV1 perceptual classes.

    Priority order:
    1. ``high_motion``: Rapid camera/object motion (high temporal MAD).
    2. ``youtube_text_ui``: High density of crisp high-contrast micro-edges
       (small UI/text strokes over clean backgrounds).
    3. ``anime``: Large flat cel-shaded regions paired with crisp dark outlines
       or sparse quantized tonal histograms.
    4. ``cinema``: Natural continuous tone, film grain, complex shadows, and gradients.
    """
    if features.motion_mad >= 0.085:
        return SceneType.HIGH_MOTION

    # Text/UI overlays exhibit dense clusters of micro-strokes (high Laplacian
    # density and elevated mean gradient), whereas anime lineart consists of
    # sparse thin contours over vast flat cel regions.
    if (
        features.text_ui_density >= 0.075
        and features.sharp_edge_ratio >= 0.05
        and features.mean_gradient >= 0.035
        and features.flat_ratio >= 0.35
    ):
        return SceneType.YOUTUBE_TEXT_UI

    if (
        features.flat_ratio >= 0.62
        and (
            features.sharp_edge_ratio >= 0.008
            or features.histogram_sparsity >= 0.42
        )
    ):
        return SceneType.ANIME

    return SceneType.CINEMA


def extract_scene_features_numpy(
    perceptual_luma: np.ndarray,
    grad_mag: np.ndarray,
    laplacian_abs: np.ndarray,
    motion_mad: float = 0.0,
) -> SceneFeatures:
    """Compute scene classification features using vectorized NumPy operations."""
    flat_ratio = float(np.mean(grad_mag < 0.008))
    sharp_edge_ratio = float(np.mean(grad_mag > 0.12))

    # Crisp micro-edges characteristic of rendered fonts/UI: strong 1-2px Laplacian spikes
    text_mask = (laplacian_abs > 0.18) & (grad_mag > 0.10)
    text_ui_density = float(np.mean(text_mask))

    # Sparse histogram check (cel-shaded anime & flat UI concentrate energy in few bins)
    hist, _ = np.histogram(perceptual_luma, bins=64, range=(0.0, 1.0))
    total = max(int(perceptual_luma.size), 1)
    histogram_sparsity = float(np.mean((hist / float(total)) < 0.001))
    mean_gradient = float(np.mean(grad_mag))

    return SceneFeatures(
        flat_ratio=flat_ratio,
        sharp_edge_ratio=sharp_edge_ratio,
        text_ui_density=text_ui_density,
        histogram_sparsity=histogram_sparsity,
        motion_mad=float(motion_mad),
        mean_gradient=mean_gradient,
    )
