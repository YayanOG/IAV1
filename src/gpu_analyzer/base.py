"""Abstract contract and typed data models for IAV1 perceptual analyzers.

Defines ``BasePerceptualAnalyzer`` with a fixed ``analyze_frame(frame_tensor, color_info)``
signature so v0.2 neural ONNX/TensorRT models can be plugged in without modifying
the SVT-AV1 encoder pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo


class SceneType(str, Enum):
    """Perceptual content classification categories."""

    CINEMA = "cinema"
    ANIME = "anime"
    YOUTUBE_TEXT_UI = "youtube_text_ui"
    HIGH_MOTION = "high_motion"


@dataclass
class FrameAnalysis:
    """Per-frame perceptual analysis result consumed by the AV1 encoder."""

    frame_index: int
    scene_type: SceneType
    delta_qp_map: np.ndarray  # int8/int16 2D array of shape (sb_rows, sb_cols)
    block_size: int = 64
    analysis_time_ms: float = 0.0
    backend: str = "cpu-numpy"
    metrics: Dict[str, float] = field(default_factory=dict)
    delta_qp_float: Optional[np.ndarray] = None
    sb_motion: Optional[np.ndarray] = None

    @property
    def grid_shape(self) -> Tuple[int, int]:
        """Return ``(sb_rows, sb_cols)`` of the Delta-QP grid."""
        return (int(self.delta_qp_map.shape[0]), int(self.delta_qp_map.shape[1]))

    @property
    def mean_delta_qp(self) -> float:
        """Mean Delta-QP across all superblocks in the frame."""
        return float(np.mean(self.delta_qp_map)) if self.delta_qp_map.size > 0 else 0.0


class BasePerceptualAnalyzer(ABC):
    """Abstract base class for v0.1 analytical and v0.2 neural (ONNX/TensorRT) analyzers.

    Every analyzer implementation MUST adhere to ``analyze_frame(frame_tensor, color_info)``
    returning a ``FrameAnalysis`` containing a 64x64 (or configured block size)
    integer Delta-QP map.
    """

    @abstractmethod
    def analyze_frame(
        self,
        frame_tensor: Any,
        color_info: ColorInfo,
    ) -> FrameAnalysis:
        """Analyze one video frame and produce a superblock Delta-QP decision map.

        Args:
            frame_tensor: 2D luma array ``(H, W)`` or 3D array ``(C, H, W)`` / ``(H, W, C)``
                as a ``numpy.ndarray`` or ``torch.Tensor`` in integer or normalized float form.
            color_info: Colorimetry and HDR transfer metadata for accurate luminance scaling.

        Returns:
            ``FrameAnalysis`` with scene classification and per-block Delta-QP offsets.
        """

    def analyze_frames_batch(
        self,
        frames: Sequence[Any],
        color_info: ColorInfo,
    ) -> List[FrameAnalysis]:
        """Analyze a batch of frames; subclasses may override for GPU/ONNX batching."""
        return [self.analyze_frame(frame, color_info) for frame in frames]

    def reset(self) -> None:
        """Reset temporal state (previous frame buffer, frame counter) between clips."""
        return None
