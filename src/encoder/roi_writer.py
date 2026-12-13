"""Frame-aligned SVT-AV1 ``--roi-map-file`` writer with AV1 8-segment compliance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Optional, Tuple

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
) -> float:
    """Compute Delta-QP attenuation multiplier in ``[0.5, 1.0]``.

    - In ``100`` mode (or ``auto`` with pure CRF / bitrate >= 1500 kbps): returns ``1.0``
      (exact ``max_diff = 0`` identity).
    - In ``auto`` mode when a bitrate cap or target (< 1500 kbps) is active: smoothly
      attenuates the Delta-QP amplitude between ``0.50`` (<= 500 kbps) and ``1.00``
      (1500 kbps) so static high-contrast elements (e.g. logos) do not starve fast
      motion of bits.
    - Explicit ``75`` / ``50`` return ``0.75`` / ``0.50``.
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
    br = int(effective_bitrate_kbps)
    if br >= LOW_BITRATE_ATTENUATION_THRESHOLD_KBPS:
        return 1.0
    # Smooth linear ramp: 500 kbps -> 0.50, 900 kbps -> 0.70, 1500 kbps -> 1.00
    ratio = max(0.0, min(1.0, (float(br) - 500.0) / 1000.0))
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


def quantize_to_av1_segments(
    delta_qp_map: np.ndarray,
    max_segments: int = AV1_MAX_SEGMENTS,
) -> np.ndarray:
    """Quantize a Delta-QP map to at most ``max_segments`` (8) unique integer values.

    The AV1 bitstream specification supports at most 8 segments per frame
    (``MAX_SEGMENTS = 8``). SVT-AV1 v3.x/PSYEX enforces this strictly when
    parsing ``--roi-map-file``. When a frame already has ``<= 8`` distinct
    offsets it is returned unchanged; otherwise population-weighted quantile
    medians reduce the palette to at most 8 exact integer offsets.
    """
    clamped = np.clip(np.asarray(delta_qp_map, dtype=np.int32), -255, 255)
    unique_vals = np.unique(clamped)
    if unique_vals.size <= max_segments:
        return clamped

    # Build up to max_segments representative integer centroids via equal-population splits
    flat_sorted = np.sort(clamped.ravel())
    chunks = np.array_split(flat_sorted, max_segments)
    centroids = np.unique(
        np.array([int(np.rint(np.median(chunk))) for chunk in chunks if chunk.size > 0], dtype=np.int32)
    )
    if centroids.size > max_segments:
        centroids = centroids[:max_segments]

    # Map every superblock to its nearest representative segment offset
    diffs = np.abs(clamped[..., None] - centroids[None, None, :])
    nearest_idx = np.argmin(diffs, axis=-1)
    return centroids[nearest_idx].astype(np.int32)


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
) -> int:
    """Write frame-by-frame Delta-QP ROI map file for ``SvtAv1EncApp --roi-map-file``.

    Uses a precomputed integer-to-string lookup table and large buffered block writes
    for minimal serialization overhead.

    Returns:
        Number of frames written.
    """
    exp_shape = expected_roi_grid_shape(width, height, block_size=block_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    chunk_lines = []
    with output_path.open("w", encoding="utf-8", newline="\n", buffering=1024 * 1024) as fh:
        for analysis in analyses:
            chunk_lines.append(
                format_roi_line(
                    frame_index=analysis.frame_index,
                    delta_qp_map=analysis.delta_qp_map,
                    expected_shape=exp_shape,
                    strength_scale=strength_scale,
                )
            )
            count += 1
            if len(chunk_lines) >= _ROI_WRITE_BATCH_LINES:
                fh.write("\n".join(chunk_lines) + "\n")
                chunk_lines.clear()
        if chunk_lines:
            fh.write("\n".join(chunk_lines) + "\n")
    return count
