"""Perceptual 64x64 superblock Delta-QP (ROI) map generator.

Maps perceptual importance directly to AV1 QP offsets:
- Negative Delta-QP (lower QP / higher fidelity): dark shadows, smooth gradients
  (anti-banding), thin high-contrast outlines (anti-ringing), crisp text/UI.
- Positive Delta-QP (higher QP / stronger compression): flat uniform backgrounds,
  out-of-focus regions, and motion-blurred areas.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.color_hdr.inspector import ColorInfo
from src.profiles.loader import AnalyzerProfileConfig

from .base import SceneType


def _pad_to_block_multiple(arr: np.ndarray, block_size: int) -> np.ndarray:
    h, w = arr.shape
    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size
    if pad_h == 0 and pad_w == 0:
        return arr
    return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")


def _reshape_blocks(arr: np.ndarray, block_size: int) -> np.ndarray:
    padded = _pad_to_block_multiple(arr, block_size)
    rows = padded.shape[0] // block_size
    cols = padded.shape[1] // block_size
    return padded.reshape(rows, block_size, cols, block_size).transpose(0, 2, 1, 3)


def generate_delta_qp_map_numpy(
    perceptual_luma: np.ndarray,
    nits: np.ndarray,
    grad_mag: np.ndarray,
    laplacian_abs: np.ndarray,
    color_info: ColorInfo,
    scene_type: SceneType,
    config: AnalyzerProfileConfig,
    temporal_diff: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a 2D integer Delta-QP map of shape ``(ceil(H/B), ceil(W/B))``."""
    bs = max(16, int(config.block_size))

    luma_b = _reshape_blocks(perceptual_luma, bs)
    nits_b = _reshape_blocks(nits, bs)
    grad_b = _reshape_blocks(grad_mag, bs)
    lap_b = _reshape_blocks(laplacian_abs, bs)

    # Per-superblock statistics
    mean_luma = np.mean(luma_b, axis=(2, 3))
    std_luma = np.std(luma_b, axis=(2, 3))
    mean_nits = np.mean(nits_b, axis=(2, 3))
    mean_grad = np.mean(grad_b, axis=(2, 3))
    p95_grad = np.percentile(grad_b, 95, axis=(2, 3))
    edge_density = np.mean(grad_b > 0.11, axis=(2, 3))
    text_density = np.mean((lap_b > 0.18) & (grad_b > 0.10), axis=(2, 3))

    # 1. Dark shadow anti-banding weight (HDR-aware nits + perceptual lightness)
    if color_info.is_hdr:
        # HDR PQ/HLG shadows: 0.02 to 20 nits are most vulnerable to AV1 banding
        dark_band = (mean_nits >= 0.015) & (mean_nits <= 25.0) & (std_luma > 0.002)
        dark_weight = np.where(
            dark_band,
            np.clip(1.0 - (mean_nits / 25.0), 0.15, 1.0),
            0.0,
        )
    else:
        dark_band = (mean_luma >= 0.03) & (mean_luma <= 0.30) & (std_luma > 0.002)
        dark_weight = np.where(
            dark_band,
            np.clip(1.0 - (mean_luma / 0.30), 0.15, 1.0),
            0.0,
        )

    # 2. Smooth gradient anti-banding weight (gentle continuous ramp, no noisy texture)
    smooth_grad_mask = (
        (std_luma >= 0.004)
        & (std_luma <= 0.075)
        & (mean_grad >= 0.0015)
        & (mean_grad <= 0.028)
        & (p95_grad < 0.10)
    )
    gradient_weight = np.where(
        smooth_grad_mask,
        np.clip(1.0 - np.abs(std_luma - 0.025) / 0.055, 0.25, 1.0),
        0.0,
    )

    # 3. Thin high-contrast outlines (anime lineart / clean object contours -> anti-ringing)
    fine_edge_weight = np.clip((p95_grad - 0.09) / 0.22, 0.0, 1.0) * np.where(
        edge_density < 0.35, 1.0, 0.5
    )

    # 4. Small crisp text & UI overlays
    text_ui_weight = np.clip(text_density / 0.045, 0.0, 1.0)

    # 5. Flat/uniform or blurred background compression (positive Delta-QP)
    ultra_flat = (std_luma < 0.0035) & (p95_grad < 0.015)
    soft_bg = (std_luma < 0.012) & (p95_grad < 0.030) & (~smooth_grad_mask) & (~dark_band)
    flat_bg_weight = np.where(ultra_flat, 1.0, np.where(soft_bg, 0.55, 0.0))

    # 6. Temporal motion-blur compression (when previous frame is available)
    if temporal_diff is not None:
        td_b = _reshape_blocks(temporal_diff, bs)
        block_motion = np.mean(td_b, axis=(2, 3))
        # Subtract global camera pan so uniform pans are not punished; protect moving shadows & text
        global_pan = np.median(block_motion)
        local_chaos = np.maximum(0.0, block_motion - 1.15 * global_pan)
        motion_weight = (
            np.clip((local_chaos - 0.05) / 0.18, 0.0, 1.0)
            * (1.0 - text_ui_weight)
            * (1.0 - 0.75 * dark_weight)
        )
    else:
        motion_weight = np.zeros_like(mean_luma)

    # Scene-aware perceptual multipliers
    shadow_scale = 1.0
    grad_scale = 1.0
    edge_scale = 1.0
    text_scale = 1.0
    flat_scale = 1.0
    motion_scale = 1.0

    if scene_type == SceneType.ANIME:
        edge_scale = 1.35
        flat_scale = 1.25
        grad_scale = 1.10
    elif scene_type == SceneType.YOUTUBE_TEXT_UI:
        text_scale = 1.40
        edge_scale = 1.15
        flat_scale = 1.20
    elif scene_type == SceneType.CINEMA:
        shadow_scale = 1.25
        grad_scale = 1.25
    elif scene_type == SceneType.HIGH_MOTION:
        motion_scale = 1.35
        flat_scale = 1.15

    delta_qp_float = (
        -config.dark_shadow_boost * shadow_scale * dark_weight
        - config.gradient_protection * grad_scale * gradient_weight
        - config.fine_edge_protection * edge_scale * fine_edge_weight
        - config.text_ui_protection * text_scale * text_ui_weight
        + config.flat_bg_compression * flat_scale * flat_bg_weight
        + config.high_motion_compression * motion_scale * motion_weight
    )

    clamped = np.clip(
        np.rint(delta_qp_float),
        float(config.min_delta_qp),
        float(config.max_delta_qp),
    )
    return clamped.astype(np.int8)
