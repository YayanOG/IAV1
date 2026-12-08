"""Hybrid GPU (PyTorch CUDA) / CPU (NumPy) perceptual frame analyzer for IAV1."""

from __future__ import annotations

import time
from typing import Any, Optional, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo
from src.profiles.loader import AnalyzerProfileConfig, load_profile

from .base import BasePerceptualAnalyzer, FrameAnalysis, SceneType
from .hdr_norm import normalize_luma_hdr_aware, normalize_luma_torch
from .roi_generator import generate_delta_qp_map_numpy
from .scene_classifier import classify_scene_from_features, extract_scene_features_numpy


def _torch_cuda_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _extract_luma_plane_numpy(frame_tensor: Any) -> np.ndarray:
    """Normalize input frame (2D Y, 3D HWC/CHW, or torch.Tensor) into 2D float/int NumPy luma."""
    if hasattr(frame_tensor, "detach"):
        arr = frame_tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(frame_tensor)

    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # Handle CHW vs HWC
        if arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
            if arr.shape[0] == 1:
                return arr[0]
            # Assume YCbCr/RGB -> BT.709 luma approximation if RGB
            return 0.2126 * arr[0] + 0.7152 * arr[1] + 0.0722 * arr[2]
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    raise ValueError(f"Unsupported frame_tensor shape: {arr.shape}")


def _gradients_numpy(luma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute fast vectorized gradient magnitude and absolute 4-neighbor Laplacian."""
    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    grad_mag = np.sqrt(gx * gx + gy * gy)

    lap = np.zeros_like(luma, dtype=np.float32)
    lap[1:-1, 1:-1] = np.abs(
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    return grad_mag, lap


class HybridPerceptualAnalyzer(BasePerceptualAnalyzer):
    """Perceptual analyzer with automatic PyTorch CUDA acceleration and NumPy CPU fallback.

    Generates 64x64 superblock Delta-QP ROI maps and scene classifications
    strictly following the IAV1 zero-hallucination encoder-director philosophy.
    """

    def __init__(
        self,
        config: Optional[AnalyzerProfileConfig] = None,
        device: str = "auto",
    ) -> None:
        self.config: AnalyzerProfileConfig = config or load_profile("vod").analyzer
        self.requested_device = device.lower()
        self.use_cuda = self._resolve_cuda(self.requested_device)
        self.backend_name = "cuda-torch" if self.use_cuda else "cpu-numpy"
        self._frame_counter: int = 0
        self._prev_perceptual_np: Optional[np.ndarray] = None
        self._prev_perceptual_torch: Any = None

    @staticmethod
    def _resolve_cuda(device: str) -> bool:
        if device == "cpu":
            return False
        if device == "cuda":
            return _torch_cuda_available()
        return _torch_cuda_available()

    def reset(self) -> None:
        """Reset frame index and temporal history."""
        self._frame_counter = 0
        self._prev_perceptual_np = None
        self._prev_perceptual_torch = None

    def analyze_frame(
        self,
        frame_tensor: Any,
        color_info: ColorInfo,
    ) -> FrameAnalysis:
        """Analyze one frame and return ``FrameAnalysis`` with 64x64 Delta-QP map."""
        t0 = time.perf_counter()
        frame_idx = self._frame_counter
        self._frame_counter += 1

        if self.use_cuda:
            try:
                return self._analyze_cuda(frame_tensor, color_info, frame_idx, t0)
            except Exception:
                # Seamless fallback to NumPy CPU if CUDA encounters any runtime issue
                self.use_cuda = False
                self.backend_name = "cpu-numpy"

        return self._analyze_numpy(frame_tensor, color_info, frame_idx, t0)

    def _analyze_numpy(
        self,
        frame_tensor: Any,
        color_info: ColorInfo,
        frame_idx: int,
        t0: float,
    ) -> FrameAnalysis:
        luma_raw = _extract_luma_plane_numpy(frame_tensor)
        orig_h, orig_w = luma_raw.shape
        work_luma = luma_raw
        eff_block_size = self.config.block_size

        # Fast-path 2x stride decimation for Live mode (<2 ms/frame target)
        if self.config.fast_path and orig_h >= 128 and orig_w >= 128 and eff_block_size >= 32:
            work_luma = luma_raw[::2, ::2]
            eff_block_size = eff_block_size // 2

        norm = normalize_luma_hdr_aware(work_luma, color_info)
        grad_mag, lap_abs = _gradients_numpy(norm.perceptual_luma)

        temporal_diff: Optional[np.ndarray] = None
        motion_mad = 0.0
        if (
            self._prev_perceptual_np is not None
            and self._prev_perceptual_np.shape == norm.perceptual_luma.shape
        ):
            temporal_diff = np.abs(norm.perceptual_luma - self._prev_perceptual_np)
            motion_mad = float(np.mean(temporal_diff))
        self._prev_perceptual_np = norm.perceptual_luma

        features = extract_scene_features_numpy(
            norm.perceptual_luma,
            grad_mag,
            lap_abs,
            motion_mad=motion_mad,
        )
        scene_type = classify_scene_from_features(features)

        eff_cfg = (
            self.config
            if eff_block_size == self.config.block_size
            else AnalyzerProfileConfig(
                block_size=eff_block_size,
                min_delta_qp=self.config.min_delta_qp,
                max_delta_qp=self.config.max_delta_qp,
                dark_shadow_boost=self.config.dark_shadow_boost,
                gradient_protection=self.config.gradient_protection,
                fine_edge_protection=self.config.fine_edge_protection,
                text_ui_protection=self.config.text_ui_protection,
                flat_bg_compression=self.config.flat_bg_compression,
                high_motion_compression=self.config.high_motion_compression,
                fast_path=self.config.fast_path,
                frame_budget_ms=self.config.frame_budget_ms,
            )
        )

        delta_qp_map = generate_delta_qp_map_numpy(
            perceptual_luma=norm.perceptual_luma,
            nits=norm.nits,
            grad_mag=grad_mag,
            laplacian_abs=lap_abs,
            color_info=color_info,
            scene_type=scene_type,
            config=eff_cfg,
            temporal_diff=temporal_diff,
        )

        # Guarantee exact superblock grid dimensions matching original frame
        expected_rows = (orig_h + self.config.block_size - 1) // self.config.block_size
        expected_cols = (orig_w + self.config.block_size - 1) // self.config.block_size
        delta_qp_map = delta_qp_map[:expected_rows, :expected_cols]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = features.to_dict()
        metrics["mean_delta_qp"] = round(float(np.mean(delta_qp_map)), 3)

        return FrameAnalysis(
            frame_index=frame_idx,
            scene_type=scene_type,
            delta_qp_map=delta_qp_map,
            block_size=self.config.block_size,
            analysis_time_ms=round(elapsed_ms, 3),
            backend="cpu-numpy",
            metrics=metrics,
        )

    def _analyze_cuda(
        self,
        frame_tensor: Any,
        color_info: ColorInfo,
        frame_idx: int,
        t0: float,
    ) -> FrameAnalysis:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]

        if isinstance(frame_tensor, torch.Tensor):
            t = frame_tensor.to(device="cuda", dtype=torch.float32)
        else:
            t = torch.from_numpy(np.asarray(frame_tensor)).to(device="cuda", dtype=torch.float32)

        if t.ndim == 3:
            if t.shape[0] in (1, 3, 4) and t.shape[2] > 4:
                t = t[0] if t.shape[0] == 1 else (0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2])
            else:
                t = t[:, :, 0] if t.shape[2] == 1 else (0.2126 * t[:, :, 0] + 0.7152 * t[:, :, 1] + 0.0722 * t[:, :, 2])

        orig_h, orig_w = int(t.shape[0]), int(t.shape[1])
        eff_bs = self.config.block_size
        if self.config.fast_path and orig_h >= 128 and orig_w >= 128 and eff_bs >= 32:
            t = t[::2, ::2]
            eff_bs = eff_bs // 2

        perceptual, nits = normalize_luma_torch(t, color_info)

        # Compute gradients and Laplacian on GPU
        x = perceptual.unsqueeze(0).unsqueeze(0)
        kx = torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.5], [0.0, 0.0, 0.0]], device="cuda").view(1, 1, 3, 3)
        ky = torch.tensor([[0.0, -0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], device="cuda").view(1, 1, 3, 3)
        kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device="cuda").view(1, 1, 3, 3)

        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-12)[0, 0]
        lap_abs = torch.abs(F.conv2d(x, kl, padding=1))[0, 0]

        temporal_diff = None
        motion_mad = 0.0
        if (
            self._prev_perceptual_torch is not None
            and self._prev_perceptual_torch.shape == perceptual.shape
        ):
            temporal_diff = torch.abs(perceptual - self._prev_perceptual_torch)
            motion_mad = float(temporal_diff.mean().item())
        self._prev_perceptual_torch = perceptual

        # Pull lightweight maps to host for exact parity with ROI generator
        p_np = perceptual.cpu().numpy()
        n_np = nits.cpu().numpy()
        g_np = grad_mag.cpu().numpy()
        l_np = lap_abs.cpu().numpy()
        td_np = temporal_diff.cpu().numpy() if temporal_diff is not None else None

        features = extract_scene_features_numpy(p_np, g_np, l_np, motion_mad=motion_mad)
        scene_type = classify_scene_from_features(features)

        eff_cfg = (
            self.config
            if eff_bs == self.config.block_size
            else AnalyzerProfileConfig(
                block_size=eff_bs,
                min_delta_qp=self.config.min_delta_qp,
                max_delta_qp=self.config.max_delta_qp,
                dark_shadow_boost=self.config.dark_shadow_boost,
                gradient_protection=self.config.gradient_protection,
                fine_edge_protection=self.config.fine_edge_protection,
                text_ui_protection=self.config.text_ui_protection,
                flat_bg_compression=self.config.flat_bg_compression,
                high_motion_compression=self.config.high_motion_compression,
                fast_path=self.config.fast_path,
                frame_budget_ms=self.config.frame_budget_ms,
            )
        )

        delta_qp_map = generate_delta_qp_map_numpy(
            perceptual_luma=p_np,
            nits=n_np,
            grad_mag=g_np,
            laplacian_abs=l_np,
            color_info=color_info,
            scene_type=scene_type,
            config=eff_cfg,
            temporal_diff=td_np,
        )

        expected_rows = (orig_h + self.config.block_size - 1) // self.config.block_size
        expected_cols = (orig_w + self.config.block_size - 1) // self.config.block_size
        delta_qp_map = delta_qp_map[:expected_rows, :expected_cols]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = features.to_dict()
        metrics["mean_delta_qp"] = round(float(np.mean(delta_qp_map)), 3)

        return FrameAnalysis(
            frame_index=frame_idx,
            scene_type=scene_type,
            delta_qp_map=delta_qp_map,
            block_size=self.config.block_size,
            analysis_time_ms=round(elapsed_ms, 3),
            backend="cuda-torch",
            metrics=metrics,
        )
