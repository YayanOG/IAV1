"""Frame-aligned SVT-AV1 ``--roi-map-file`` writer with AV1 8-segment compliance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

from src.gpu_analyzer.base import FrameAnalysis

AV1_MAX_SEGMENTS: int = 8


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
) -> str:
    """Format one frame's Delta-QP grid into an SVT-AV1 ROI map line.

    SVT-AV1 format: ``<frame_index> <offset_0> <offset_1> ... <offset_{N-1}>``
    in row-major order, clamped to ``[-255, 255]`` and quantized to at most
    8 distinct AV1 segment offsets.
    """
    arr = np.asarray(delta_qp_map, dtype=np.int32)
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
    offsets_str = " ".join(str(int(v)) for v in quantized)
    return f"{int(frame_index)} {offsets_str}"


def write_roi_map_file(
    analyses: Iterable[FrameAnalysis],
    output_path: Path,
    width: int,
    height: int,
    block_size: int = 64,
) -> int:
    """Write frame-by-frame Delta-QP ROI map file for ``SvtAv1EncApp --roi-map-file``.

    Returns:
        Number of frames written.
    """
    exp_shape = expected_roi_grid_shape(width, height, block_size=block_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for analysis in analyses:
            line = format_roi_line(
                frame_index=analysis.frame_index,
                delta_qp_map=analysis.delta_qp_map,
                expected_shape=exp_shape,
            )
            fh.write(line + "\n")
            count += 1
    return count
