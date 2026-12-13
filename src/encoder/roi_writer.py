"""Frame-aligned SVT-AV1 ``--roi-map-file`` writer with AV1 8-segment compliance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.gpu_analyzer.base import FrameAnalysis

AV1_MAX_SEGMENTS: int = 8
LOW_BITRATE_ATTENUATION_THRESHOLD_KBPS: int = 1500
# Precomputed string lookup table for all valid AV1 Delta-QP offsets [-255, +255]
_INT_STR_LUT: Tuple[str, ...] = tuple(str(v) for v in range(-255, 256))
_ROI_WRITE_BATCH_LINES: int = 64


def normalize_roi_strength(roi_strength: Optional[str]) -> str:
    """Normalize ``roi_strength`` to one of ``auto``, ``100``, ``75``, ``50``."""
    raw = str(roi_strength or "auto").strip().lower().rstrip("%")
    if raw in {"", "auto", "automatico", "automático"}:
        return "auto"
    if raw in {"100", "1.0", "full"}:
        return "100"
    if raw in {"75", "0.75"}:
        return "75"
    if raw in {"50", "0.5", "0.50"}:
        return "50"
    raise ValueError(f"roi_strength inválido (use auto, 100, 75 o 50): {roi_strength}")


def resolve_roi_strength_scale(
    roi_strength: Optional[str] = "auto",
    effective_bitrate_kbps: Optional[int] = None,
    rate_control: str = "crf",
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[float] = None,
) -> float:
    """Compute Delta-QP attenuation multiplier in ``[0.45, 1.0]``.

    - Explicit ``100`` / ``75`` / ``50`` return ``1.0`` / ``0.75`` / ``0.50``.
    - In ``auto`` mode with pure CRF or no bitrate limit: returns ``1.0``.
    - In ``auto`` mode with rate control (``capped_crf`` / ``vbr`` / ``cbr``):
      - When ``width``, ``height``, and ``fps`` are supplied, scales smoothly by
        bits-per-pixel (``bpp``) from ``0.45`` at ``bpp <= 0.012`` to ``1.00`` at
        ``bpp >= 0.048``.
      - Otherwise falls back to the 1500 kbps threshold ramp (``0.50`` at <=500 kbps
        to ``1.00`` at >=1500 kbps).
    """
    norm = normalize_roi_strength(roi_strength)
    if norm == "100":
        return 1.0
    if norm == "75":
        return 0.75
    if norm == "50":
        return 0.50

    rc = str(rate_control or "crf").strip().lower()
    if rc == "crf" or effective_bitrate_kbps is None:
        return 1.0

    br = float(effective_bitrate_kbps)
    if (
        width is not None
        and height is not None
        and fps is not None
        and width > 0
        and height > 0
        and fps > 0
    ):
        bpp = (br * 1000.0) / (float(width) * float(height) * float(fps))
        if bpp >= 0.048:
            return 1.0
        if bpp <= 0.012:
            return 0.45
        ratio = (bpp - 0.012) / (0.048 - 0.012)
        return round(0.45 + 0.55 * ratio, 3)

    if int(br) >= LOW_BITRATE_ATTENUATION_THRESHOLD_KBPS:
        return 1.0
    # Smooth linear ramp: 500 kbps -> 0.50, 900 kbps -> 0.70, 1500 kbps -> 1.00
    ratio = max(0.0, min(1.0, (br - 500.0) / 1000.0))
    return round(0.50 + 0.50 * ratio, 3)


def apply_roi_strength(delta_qp_map: np.ndarray, strength_scale: float = 1.0) -> np.ndarray:
    """Scale a Delta-QP map when ``strength_scale < 1.0``; identity when ``1.0``."""
    arr = np.asarray(delta_qp_map, dtype=np.int32)
    scale = float(strength_scale)
    if abs(scale - 1.0) < 1e-6:
        return arr
    return np.rint(arr.astype(np.float32) * scale).astype(np.int32)


def expected_roi_grid_shape(width: int, height: int, block_size: int = 64) -> Tuple[int, int]:
    """Return ``(rows, cols)`` for SVT-AV1 ROI superblock grid."""
    rows = max(1, math.ceil(height / float(block_size)))
    cols = max(1, math.ceil(width / float(block_size)))
    return (rows, cols)


def _align_2d_float(arr: np.ndarray, expected_shape: Optional[Tuple[int, int]]) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if expected_shape is None or out.shape == expected_shape:
        return out.copy()
    exp_r, exp_c = expected_shape
    padded = np.zeros((exp_r, exp_c), dtype=np.float32)
    r = min(exp_r, out.shape[0])
    c = min(exp_c, out.shape[1])
    padded[:r, :c] = out[:r, :c]
    return padded


def stabilize_and_balance_roi_sequence(
    analyses: Sequence[FrameAnalysis] | Iterable[FrameAnalysis],
    strength_scale: float = 1.0,
    rate_control: str = "crf",
    temporal_smoothing: bool = True,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> List[np.ndarray]:
    """Temporally stabilize and rate-balance a sequence of per-frame Delta-QP grids.

    Applies three coordinated perceptual stages on continuous float32 Delta-QP maps:
    1. Static-block boost cap during high-motion frames: when ``percentile(sb_motion, 85) > 0.035``,
       static superblocks (``sb_motion < 0.008``) are capped at ``>= -2.5 * strength_scale`` so
       static overlays/logos do not starve moving content of bits.
    2. Soft budget centering (``zero-mean`` guard): in ``vbr``, ``cbr``, and ``capped_crf``,
       if ``mean(delta_float) < -0.35``, shifts ``delta_float -= (mean(delta_float) + 0.35)``.
    3. Adaptive temporal EMA with scene-cut reset: resets ``ema = delta_float`` when
       ``frame_motion_mad > 0.14``; otherwise blends with
       ``alpha = clip(0.30 + 8.0 * sb_motion, 0.30, 0.80)``.
    """
    rc = str(rate_control or "crf").strip().lower()
    rate_limited = rc in {"vbr", "cbr", "capped_crf"}
    scale = float(strength_scale)
    static_floor = -2.5 * scale

    stabilized: List[np.ndarray] = []
    ema: Optional[np.ndarray] = None

    for analysis in analyses:
        raw_grid = (
            analysis.delta_qp_float
            if analysis.delta_qp_float is not None
            else analysis.delta_qp_map
        )
        delta_float = _align_2d_float(raw_grid, expected_shape)
        if abs(scale - 1.0) >= 1e-6:
            delta_float = delta_float * scale

        sb_motion: Optional[np.ndarray] = None
        if analysis.sb_motion is not None:
            sb_motion = _align_2d_float(analysis.sb_motion, delta_float.shape)

        # 1. Limit negative boost on static blocks during high-motion frames
        if sb_motion is not None and sb_motion.size > 0:
            if float(np.percentile(sb_motion, 85)) > 0.035:
                static_mask = sb_motion < 0.008
                delta_float = np.where(
                    static_mask,
                    np.maximum(delta_float, static_floor),
                    delta_float,
                ).astype(np.float32, copy=False)

        # 2. Soft zero-mean budget centering in rate-constrained modes
        if rate_limited and delta_float.size > 0:
            mean_val = float(np.mean(delta_float))
            if mean_val < -0.35:
                delta_float = (delta_float - (mean_val + 0.35)).astype(np.float32, copy=False)

        # 3. Temporal EMA with scene-cut reset
        if temporal_smoothing:
            frame_motion_mad = float(analysis.metrics.get("motion_mad", 0.0))
            if frame_motion_mad == 0.0 and sb_motion is not None and sb_motion.size > 0:
                frame_motion_mad = float(np.mean(sb_motion))
            if ema is None or ema.shape != delta_float.shape or frame_motion_mad > 0.14:
                ema = delta_float.copy()
            else:
                if sb_motion is not None:
                    alpha: Any = np.clip(0.30 + 8.0 * sb_motion, 0.30, 0.80).astype(np.float32)
                else:
                    alpha = float(np.clip(0.30 + 8.0 * frame_motion_mad, 0.30, 0.80))
                ema = (alpha * delta_float + (1.0 - alpha) * ema).astype(np.float32, copy=False)
            stabilized.append(ema.copy())
        else:
            stabilized.append(delta_float)

    return stabilized


def quantize_to_av1_segments(
    delta_qp_map: np.ndarray,
    max_segments: int = AV1_MAX_SEGMENTS,
) -> np.ndarray:
    """Quantize a Delta-QP map to at most ``max_segments`` (8) unique integer values.

    Uses fast weighted 1D Lloyd-Max / k-means (3 iterations over unique values,
    initialized at percentiles ``[2, 14, 28, 44, 60, 76, 90, 98]``) so minority
    critical regions (< 6% of frame area, e.g. crisp text or dark shadows) retain
    dedicated AV1 segment centroids instead of being crushed into background bins.
    """
    clamped = np.clip(np.asarray(delta_qp_map, dtype=np.int32), -255, 255)
    unique_vals, counts = np.unique(clamped, return_counts=True)
    if unique_vals.size <= max_segments:
        return clamped

    if max_segments == 8:
        pcts = [2, 14, 28, 44, 60, 76, 90, 98]
    elif max_segments <= 1:
        pcts = [50]
    else:
        pcts = np.linspace(2.0, 98.0, max_segments).tolist()

    u_f = unique_vals.astype(np.float64)
    w_f = counts.astype(np.float64)
    centroids = np.percentile(clamped.ravel(), pcts).astype(np.float64)

    for _ in range(3):
        dists = np.abs(u_f[:, None] - centroids[None, :])
        assign = np.argmin(dists, axis=1)
        new_centroids = centroids.copy()
        for k in range(centroids.size):
            mask = assign == k
            if np.any(mask):
                w_sum = float(np.sum(w_f[mask]))
                if w_sum > 0.0:
                    new_centroids[k] = float(np.sum(u_f[mask] * w_f[mask]) / w_sum)
        centroids = new_centroids

    int_centroids = np.unique(np.clip(np.rint(centroids), -255, 255).astype(np.int32))
    if int_centroids.size > max_segments:
        int_centroids = int_centroids[:max_segments]

    # Map every superblock to its nearest representative segment offset
    diffs = np.abs(clamped[..., None] - int_centroids[None, None, :])
    nearest_idx = np.argmin(diffs, axis=-1)
    return int_centroids[nearest_idx].astype(np.int32)


def format_roi_line(
    frame_index: int,
    delta_qp_map: np.ndarray,
    expected_shape: Tuple[int, int] | None = None,
    max_segments: int = AV1_MAX_SEGMENTS,
    strength_scale: float = 1.0,
) -> str:
    """Format one frame's Delta-QP grid into an SVT-AV1 ROI map line.

    SVT-AV1 format: ``<frame_index> <offset_0> <offset_1> ... <offset_{N-1}>``
    in row-major order, clamped to ``[-255, 255]`` and quantized to at most
    8 distinct AV1 segment offsets.
    """
    arr = apply_roi_strength(delta_qp_map, strength_scale=strength_scale)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D delta_qp_map, got shape {arr.shape}")

    if expected_shape is not None and arr.shape != expected_shape:
        exp_r, exp_c = expected_shape
        padded = np.zeros((exp_r, exp_c), dtype=np.int32)
        r = min(exp_r, arr.shape[0])
        c = min(exp_c, arr.shape[1])
        padded[:r, :c] = arr[:r, :c]
        arr = padded

    quantized = quantize_to_av1_segments(arr, max_segments=max_segments).ravel()
    lut_indices = (quantized + 255).tolist()
    offsets_str = " ".join(map(_INT_STR_LUT.__getitem__, lut_indices))
    return f"{int(frame_index)} {offsets_str}"


def write_roi_map_file(
    analyses: Iterable[FrameAnalysis],
    output_path: Path,
    width: int,
    height: int,
    block_size: int = 64,
    strength_scale: float = 1.0,
    rate_control: str = "crf",
    temporal_smoothing: bool = True,
) -> int:
    """Write frame-by-frame Delta-QP ROI map file for ``SvtAv1EncApp --roi-map-file``.

    Applies ``stabilize_and_balance_roi_sequence`` in rate-limited modes or when
    ``temporal_smoothing`` is enabled, then serializes using a precomputed
    integer-to-string lookup table and large buffered block writes.

    Returns:
        Number of frames written.
    """
    exp_shape = expected_roi_grid_shape(width, height, block_size=block_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    analyses_list = list(analyses)
    rc_norm = str(rate_control or "crf").strip().lower()
    use_stabilizer = bool(temporal_smoothing) or rc_norm in {"vbr", "cbr", "capped_crf"}

    if use_stabilizer and analyses_list:
        stabilized_maps = stabilize_and_balance_roi_sequence(
            analyses_list,
            strength_scale=strength_scale,
            rate_control=rc_norm,
            temporal_smoothing=temporal_smoothing,
            expected_shape=exp_shape,
        )
        grid_iter = [
            (analysis.frame_index, np.rint(stab).astype(np.int32), 1.0)
            for analysis, stab in zip(analyses_list, stabilized_maps)
        ]
    else:
        grid_iter = [
            (analysis.frame_index, analysis.delta_qp_map, strength_scale)
            for analysis in analyses_list
        ]

    count = 0
    chunk_lines: List[str] = []
    with output_path.open("w", encoding="utf-8", newline="\n", buffering=1024 * 1024) as fh:
        for frame_idx, grid, line_scale in grid_iter:
            chunk_lines.append(
                format_roi_line(
                    frame_index=frame_idx,
                    delta_qp_map=grid,
                    expected_shape=exp_shape,
                    strength_scale=line_scale,
                )
            )
            count += 1
            if len(chunk_lines) >= _ROI_WRITE_BATCH_LINES:
                fh.write("\n".join(chunk_lines) + "\n")
                chunk_lines.clear()
        if chunk_lines:
            fh.write("\n".join(chunk_lines) + "\n")
    return count
