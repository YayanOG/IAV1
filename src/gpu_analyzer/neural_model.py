"""Neural perceptual analyzer (IAV1-PerceptualNet) for v0.2-alpha.

Provides:
- ``IAV1PerceptualNet``: Ultralight residual CNN/U-Net architecture (PyTorch when
  installed, with FP16 Tensor Core and ONNX export support) that ingests
  HDR-aware 4-channel feature maps (perceptual luma, gradient magnitude,
  Laplacian micro-edges, log-nits) and predicts:
  1. Continuous 64x64 superblock ``Delta-QP`` map.
  2. 4-class scene classification logits (``cinema``, ``anime``,
     ``youtube_text_ui``, ``high_motion``).
- ``NumpyPerceptualNet``: Lightweight NumPy-native residual MLP/patch network
  for zero-dependency CPU inference and training verification when PyTorch is
  not installed.
- ``NeuralPerceptualAnalyzer(BasePerceptualAnalyzer)``: Drop-in analyzer with
  ``.onnx`` (onnxruntime), ``.pt`` (PyTorch), and ``.npz`` (NumPy) weight
  loading, plus automatic fallback to ``HybridPerceptualAnalyzer`` when no
  trained weights are present.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo
from src.profiles.loader import AnalyzerProfileConfig, load_profile

from .analyzer import HybridPerceptualAnalyzer, _extract_luma_plane_numpy, _gradients_numpy
from .base import BasePerceptualAnalyzer, FrameAnalysis, SceneType
from .hdr_norm import (
    _get_perceptual_luts_numpy,
    build_perceptual_input_channels_batch_torch,
    build_perceptual_input_channels_uniform_torch,
    color_info_lut_row,
    normalize_luma_hdr_aware,
)
from .roi_generator import _reshape_blocks

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_CANDIDATES: Tuple[Path, ...] = (
    DEFAULT_MODELS_DIR / "iav1_perceptual_v02.onnx",
    DEFAULT_MODELS_DIR / "iav1_perceptual_v02.pt",
    DEFAULT_MODELS_DIR / "iav1_perceptual_v02.npz",
)

SCENE_LABELS: Tuple[SceneType, ...] = (
    SceneType.CINEMA,
    SceneType.ANIME,
    SceneType.YOUTUBE_TEXT_UI,
    SceneType.HIGH_MOTION,
)


_CUDA_DLL_HANDLES: List[Any] = []
_CUDA_DLLS_PREPARED: bool = False
_ORT_SESSION_CACHE: Dict[Tuple[str, str], Tuple[Any, str, str, List[str], bool, bool, str]] = {}
_ORT_SESSION_CACHE_LOCK = threading.Lock()
_TORCH_PERCEPTUAL_NET_CLS: Optional[type] = None
_TORCH_PERCEPTUAL_NET_LOCK = threading.Lock()


def _ensure_cuda_dlls_loaded() -> Optional[str]:
    """Register bundled CUDA/cuDNN DLL directories (e.g. torch/lib, nvidia/*/bin) for ONNX Runtime."""
    global _CUDA_DLLS_PREPARED
    candidate_dirs: List[Path] = []
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    if not site_packages.is_dir():
        site_packages = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"

    torch_lib = site_packages / "torch" / "lib"
    if torch_lib.is_dir():
        candidate_dirs.append(torch_lib)

    nvidia_root = site_packages / "nvidia"
    if nvidia_root.is_dir():
        for bin_dir in sorted(nvidia_root.glob("*/bin")):
            if bin_dir.is_dir():
                candidate_dirs.append(bin_dir)

    primary_dir: Optional[str] = str(candidate_dirs[0]) if candidate_dirs else None
    if _CUDA_DLLS_PREPARED:
        return primary_dir

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    added_to_path: List[str] = []
    for d in candidate_dirs:
        d_str = str(d)
        if hasattr(os, "add_dll_directory"):
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(d_str))
            except OSError:
                pass
        if d_str not in path_entries:
            added_to_path.append(d_str)

    if added_to_path:
        os.environ["PATH"] = os.pathsep.join(added_to_path + path_entries)

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        preload_fn = getattr(ort, "preload_dlls", None)
        if callable(preload_fn):
            try:
                if primary_dir:
                    preload_fn(cuda=True, cudnn=True, msvc=True, directory=primary_dir)
                else:
                    preload_fn(cuda=True, cudnn=True, msvc=True)
            except TypeError:
                preload_fn()
            except Exception:
                pass
    except Exception:
        pass

    _CUDA_DLLS_PREPARED = True
    return primary_dir


def _torch_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch is not None)
    except Exception:
        return False


def _torch_cuda_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _onnxruntime_available() -> bool:
    try:
        import onnxruntime  # type: ignore[import-not-found]

        return bool(onnxruntime is not None)
    except Exception:
        return False


def _fill_perceptual_channels_inplace(
    out_chw: np.ndarray,
    luma_raw: np.ndarray,
    color_info: ColorInfo,
) -> np.ndarray:
    """Fill a pre-allocated ``(4, H, W)`` float32 buffer with bit-exact perceptual channels.

    Uses an exact precomputed LUT for 8/10/12-bit integer luma inputs (50x faster than
    per-pixel ``np.power`` / ``np.log1p``), with automatic fallback for float inputs.
    Returns the perceptual luma plane ``out_chw[0]``.
    """
    bd = int(color_info.bit_depth)
    if np.issubdtype(luma_raw.dtype, np.integer) and bd in (8, 10, 12):
        lut_perc, lut_nits_log = _get_perceptual_luts_numpy(bd)
        row = color_info_lut_row(color_info)
        max_code = (1 << bd) - 1
        if bd == 8 and luma_raw.dtype == np.uint8:
            idx = luma_raw
            perc = lut_perc[row][idx]
            nits_log = lut_nits_log[row][idx]
        elif bd == 10 and luma_raw.dtype == np.uint8:
            # Exact FFmpeg yuv420p -> yuv420p10le shift (y10 = y8 << 2)
            perc = lut_perc[row][0::4][luma_raw]
            nits_log = lut_nits_log[row][0::4][luma_raw]
        else:
            idx = np.clip(luma_raw, 0, max_code)
            perc = lut_perc[row][idx]
            nits_log = lut_nits_log[row][idx]
        out_chw[0] = perc
        out_chw[3] = nits_log
    else:
        norm = normalize_luma_hdr_aware(luma_raw, color_info)
        perc = norm.perceptual_luma.astype(np.float32, copy=False)
        out_chw[0] = perc
        out_chw[3] = (np.log1p(np.maximum(norm.nits, 0.0)) / np.log1p(10000.0)).astype(np.float32)

    p = out_chw[0]
    grad_mag = out_chw[1]
    lap = out_chw[2]

    # Vectorized central-difference gradient magnitude
    grad_mag.fill(0.0)
    gx = 0.5 * (p[:, 2:] - p[:, :-2])
    gy = 0.5 * (p[2:, :] - p[:-2, :])
    grad_mag[:, 1:-1] = gx * gx
    grad_mag[1:-1, :] += gy * gy
    np.sqrt(grad_mag, out=grad_mag)

    # Vectorized 4-neighbor absolute Laplacian
    lap.fill(0.0)
    lap_inner = (
        p[:-2, 1:-1]
        + p[2:, 1:-1]
        + p[1:-1, :-2]
        + p[1:-1, 2:]
        - 4.0 * p[1:-1, 1:-1]
    )
    np.abs(lap_inner, out=lap[1:-1, 1:-1])

    if p.shape[0] >= 3 and p.shape[1] >= 3:
        grad_mag[0, :] = grad_mag[1, :]
        grad_mag[-1, :] = grad_mag[-2, :]
        grad_mag[:, 0] = grad_mag[:, 1]
        grad_mag[:, -1] = grad_mag[:, -2]

        lap[0, :] = lap[1, :]
        lap[-1, :] = lap[-2, :]
        lap[:, 0] = lap[:, 1]
        lap[:, -1] = lap[:, -2]

    return p


def build_perceptual_input_channels(
    luma_raw: np.ndarray,
    color_info: ColorInfo,
    prev_perceptual: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Build 4-channel HDR-aware input tensor ``(1, 4, H, W)`` float32 for IAV1-PerceptualNet.

    Channels:
    - 0: HDR-aware perceptual luma in ``[0, 1]``
    - 1: Gradient magnitude
    - 2: Absolute 4-neighbor Laplacian (micro-edges / text / ringing)
    - 3: Normalized log-luminance ``log1p(nits) / log1p(10000)``
    """
    h, w = luma_raw.shape
    stacked = np.empty((1, 4, h, w), dtype=np.float32)
    perceptual = _fill_perceptual_channels_inplace(stacked[0], luma_raw, color_info)

    motion_mad = 0.0
    if prev_perceptual is not None and prev_perceptual.shape == perceptual.shape:
        motion_mad = float(np.mean(np.abs(perceptual - prev_perceptual)))

    return stacked, perceptual, motion_mad


def extract_superblock_feature_grid(
    channels_4d: np.ndarray,
    block_size: int = 64,
    motion_mad: float = 0.0,
) -> np.ndarray:
    """Extract compact 12-dim per-superblock features ``(sb_rows, sb_cols, 12)`` for lightweight models."""
    ch = channels_4d[0]  # (4, H, W)
    p_luma, grad, lap, nits_log = ch[0], ch[1], ch[2], ch[3]

    b_luma = _reshape_blocks(p_luma, block_size)
    b_grad = _reshape_blocks(grad, block_size)
    b_lap = _reshape_blocks(lap, block_size)
    b_nits = _reshape_blocks(nits_log, block_size)

    mean_luma = np.mean(b_luma, axis=(2, 3))
    std_luma = np.std(b_luma, axis=(2, 3))
    mean_grad = np.mean(b_grad, axis=(2, 3))
    p95_grad = np.percentile(b_grad, 95, axis=(2, 3))
    edge_density = np.mean(b_grad > 0.11, axis=(2, 3))
    mean_lap = np.mean(b_lap, axis=(2, 3))
    text_density = np.mean((b_lap > 0.18) & (b_grad > 0.10), axis=(2, 3))
    mean_nits_log = np.mean(b_nits, axis=(2, 3))
    dark_ratio = np.mean(b_luma < 0.25, axis=(2, 3))
    flat_ratio = np.mean(b_grad < 0.008, axis=(2, 3))
    motion_plane = np.full_like(mean_luma, float(motion_mad), dtype=np.float32)
    bias_plane = np.ones_like(mean_luma, dtype=np.float32)

    feats = np.stack(
        [
            mean_luma,
            std_luma,
            mean_grad,
            p95_grad,
            edge_density,
            mean_lap,
            text_density,
            mean_nits_log,
            dark_ratio,
            flat_ratio,
            motion_plane,
            bias_plane,
        ],
        axis=-1,
    ).astype(np.float32)
    return feats


def _get_torch_perceptual_net_cls() -> Optional[type]:
    """Lazily import PyTorch and build the real ``nn.Module`` class only when instantiated."""
    global _TORCH_PERCEPTUAL_NET_CLS
    if _TORCH_PERCEPTUAL_NET_CLS is not None:
        return _TORCH_PERCEPTUAL_NET_CLS

    with _TORCH_PERCEPTUAL_NET_LOCK:
        if _TORCH_PERCEPTUAL_NET_CLS is not None:
            return _TORCH_PERCEPTUAL_NET_CLS
        try:
            import torch  # type: ignore[import-not-found]
            import torch.nn as nn  # type: ignore[import-not-found]
            import torch.nn.functional as F  # type: ignore[import-not-found]
        except Exception:
            return None

        class _ResidualBlock(nn.Module):
            """Ultralight 3x3 residual block with SiLU activation for Tensor Core FP16."""

            def __init__(self, channels: int) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(channels)
                self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(channels)
                self.act = nn.SiLU(inplace=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                residual = x
                out = self.act(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                return self.act(out + residual)

        class _TorchIAV1PerceptualNet(nn.Module):
            """Ultralight residual CNN/U-Net predicting 64x64 Delta-QP maps and scene logits.

            Designed for < 1.5 ms/frame inference in FP16 on NVIDIA Tensor Cores.
            Total downsampling factor is 64x (4x -> 4x -> 4x) to align directly with
            AV1 64x64 superblocks.
            """

            def __init__(
                self,
                in_channels: int = 4,
                base_channels: int = 24,
                num_scenes: int = 4,
                max_delta_qp: float = 8.0,
            ) -> None:
                super().__init__()
                self.max_delta_qp = float(max_delta_qp)

                # Stage 1: /4 spatial resolution
                self.stem = nn.Sequential(
                    nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=4, padding=0, bias=False),
                    nn.BatchNorm2d(base_channels),
                    nn.SiLU(inplace=True),
                    _ResidualBlock(base_channels),
                )
                # Stage 2: /16 spatial resolution
                self.down1 = nn.Sequential(
                    nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=4, padding=0, bias=False),
                    nn.BatchNorm2d(base_channels * 2),
                    nn.SiLU(inplace=True),
                    _ResidualBlock(base_channels * 2),
                )
                # Stage 3: /64 superblock resolution
                self.down2 = nn.Sequential(
                    nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=4, padding=0, bias=False),
                    nn.BatchNorm2d(base_channels * 2),
                    nn.SiLU(inplace=True),
                    _ResidualBlock(base_channels * 2),
                )

                # Continuous Delta-QP head in [-max_delta_qp, +max_delta_qp]
                self.delta_qp_head = nn.Sequential(
                    nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(base_channels, 1, kernel_size=1),
                    nn.Tanh(),
                )

                # Global scene classification head
                self.scene_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                    nn.Linear(base_channels * 2, base_channels),
                    nn.SiLU(inplace=True),
                    nn.Linear(base_channels, num_scenes),
                )

            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                # Pad H, W to multiples of 64 so /64 grid matches ceil(H/64) x ceil(W/64)
                _, _, h, w = x.shape
                pad_h = (64 - (h % 64)) % 64
                pad_w = (64 - (w % 64)) % 64
                if pad_h or pad_w:
                    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

                f1 = self.stem(x)
                f2 = self.down1(f1)
                f3 = self.down2(f2)
                delta_qp = self.delta_qp_head(f3) * self.max_delta_qp
                scene_logits = self.scene_head(f3)
                return delta_qp, scene_logits

        _TorchIAV1PerceptualNet.__name__ = "IAV1PerceptualNet"
        _TorchIAV1PerceptualNet.__qualname__ = "IAV1PerceptualNet"
        _TORCH_PERCEPTUAL_NET_CLS = _TorchIAV1PerceptualNet
        return _TORCH_PERCEPTUAL_NET_CLS


class _LazyPerceptualNetMeta(type):
    """Metaclass ensuring ``isinstance(net, IAV1PerceptualNet)`` works with lazy PyTorch models."""

    def __instancecheck__(cls, instance: Any) -> bool:
        if super().__instancecheck__(instance):
            return True
        return _TORCH_PERCEPTUAL_NET_CLS is not None and isinstance(
            instance, _TORCH_PERCEPTUAL_NET_CLS
        )


class IAV1PerceptualNet(metaclass=_LazyPerceptualNetMeta):
    """Deferred-import proxy for the PyTorch ``IAV1PerceptualNet`` (or stub when torch is absent)."""

    def __new__(
        cls,
        in_channels: int = 4,
        base_channels: int = 24,
        num_scenes: int = 4,
        max_delta_qp: float = 8.0,
    ) -> Any:
        torch_cls = _get_torch_perceptual_net_cls()
        if torch_cls is not None:
            return torch_cls(
                in_channels=in_channels,
                base_channels=base_channels,
                num_scenes=num_scenes,
                max_delta_qp=max_delta_qp,
            )
        return super().__new__(cls)

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 24,
        num_scenes: int = 4,
        max_delta_qp: float = 8.0,
    ) -> None:
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_scenes = num_scenes
        self.max_delta_qp = float(max_delta_qp)


class NumpyPerceptualNet:
    """Zero-dependency NumPy residual MLP operating on 12-dim superblock feature grids.

    Used as a fast CPU inference & training fallback when PyTorch/ONNX Runtime
    are not installed in the environment.
    """

    def __init__(
        self,
        in_features: int = 12,
        hidden_dim: int = 24,
        num_scenes: int = 4,
        max_delta_qp: float = 8.0,
        seed: int = 42,
    ) -> None:
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_scenes = num_scenes
        self.max_delta_qp = float(max_delta_qp)

        rng = np.random.default_rng(seed)
        self.w1 = (rng.normal(0.0, 0.25, size=(in_features, hidden_dim))).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w_qp = (rng.normal(0.0, 0.2, size=(hidden_dim, 1))).astype(np.float32)
        self.b_qp = np.zeros(1, dtype=np.float32)
        self.w_scene = (rng.normal(0.0, 0.2, size=(hidden_dim, num_scenes))).astype(np.float32)
        self.b_scene = np.zeros(num_scenes, dtype=np.float32)

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x * (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))

    def forward(self, sb_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run forward pass on ``(R, C, 12)`` features.

        Returns ``(delta_qp_float (R, C), scene_logits (4,), hidden (R, C, H))``.
        """
        h = self._silu(sb_features @ self.w1 + self.b1)
        qp_raw = (h @ self.w_qp + self.b_qp)[..., 0]
        delta_qp = np.tanh(qp_raw) * self.max_delta_qp
        pooled = np.mean(h, axis=(0, 1))
        scene_logits = pooled @ self.w_scene + self.b_scene
        return delta_qp.astype(np.float32), scene_logits.astype(np.float32), h.astype(np.float32)

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w_qp=self.w_qp,
            b_qp=self.b_qp,
            w_scene=self.w_scene,
            b_scene=self.b_scene,
            max_delta_qp=np.array([self.max_delta_qp], dtype=np.float32),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "NumpyPerceptualNet":
        data = np.load(path)
        net = cls(
            in_features=int(data["w1"].shape[0]),
            hidden_dim=int(data["w1"].shape[1]),
            num_scenes=int(data["w_scene"].shape[1]),
            max_delta_qp=float(data["max_delta_qp"][0]),
        )
        net.w1 = data["w1"].astype(np.float32)
        net.b1 = data["b1"].astype(np.float32)
        net.w_qp = data["w_qp"].astype(np.float32)
        net.b_qp = data["b_qp"].astype(np.float32)
        net.w_scene = data["w_scene"].astype(np.float32)
        net.b_scene = data["b_scene"].astype(np.float32)
        return net


class NeuralPerceptualAnalyzer(BasePerceptualAnalyzer):
    """Neural v0.2-alpha perceptual analyzer with ONNX/PyTorch/NumPy support and heuristic fallback.

    Loading priority when ``model_path`` is provided (or discovered in ``models/``):
    1. ``.onnx`` via ``onnxruntime`` (TensorRT / CUDA / CPU ExecutionProvider)
    2. ``.pt`` via PyTorch (``IAV1PerceptualNet`` FP16 on CUDA or FP32 on CPU)
    3. ``.npz`` via ``NumpyPerceptualNet``

    If no trained weights exist or the required runtime is unavailable, seamlessly
    falls back to ``HybridPerceptualAnalyzer`` so encoding never fails.
    """

    def __init__(
        self,
        config: Optional[AnalyzerProfileConfig] = None,
        device: str = "auto",
        model_path: Optional[Path | str] = None,
    ) -> None:
        self.config: AnalyzerProfileConfig = config or load_profile("vod").analyzer
        self.requested_device = device.lower()
        self._frame_counter: int = 0
        self._prev_perceptual: Optional[np.ndarray] = None

        self.resolved_model_path: Optional[Path] = self._resolve_model_path(model_path)
        self._ort_session: Any = None
        self._ort_input_name: str = "perceptual_channels"
        self._ort_output_names: List[str] = ["delta_qp_map", "scene_logits"]
        self._ort_is_cuda: bool = False
        self._ort_dynamic_batch: bool = True
        self._gpu_prev_perceptual: Any = None
        self._pinned_y_buf: Any = None
        self._gpu_y_buf: Any = None
        self._gpu_ch_buf: Any = None
        self._torch_model: Any = None
        self._torch_device: str = "cpu"
        self._numpy_model: Optional[NumpyPerceptualNet] = None
        self._fallback_analyzer: Optional[HybridPerceptualAnalyzer] = None
        self.backend_name: str = "neural-fallback"
        self.accelerator_label: str = "CPU"

        self._initialize_backend()

    @staticmethod
    def _resolve_model_path(model_path: Optional[Path | str]) -> Optional[Path]:
        if model_path is not None:
            p = Path(model_path)
            return p if p.is_file() else None
        for cand in DEFAULT_MODEL_CANDIDATES:
            if cand.is_file():
                return cand
        return None

    def _initialize_backend(self) -> None:
        if self.resolved_model_path is not None:
            suffix = self.resolved_model_path.suffix.lower()
            if suffix == ".onnx" and _onnxruntime_available():
                try:
                    dev_key = "cpu" if self.requested_device == "cpu" else "cuda"
                    cache_key = (str(self.resolved_model_path.resolve()), dev_key)
                    with _ORT_SESSION_CACHE_LOCK:
                        cached_ort = _ORT_SESSION_CACHE.get(cache_key)
                        if cached_ort is not None:
                            (
                                self._ort_session,
                                self._ort_input_name,
                                self.backend_name,
                                self._ort_output_names,
                                self._ort_is_cuda,
                                self._ort_dynamic_batch,
                                self.accelerator_label,
                            ) = cached_ort
                            return

                        if self.requested_device in {"auto", "cuda"}:
                            _ensure_cuda_dlls_loaded()

                        import onnxruntime as ort  # type: ignore[import-not-found]

                        sess_opts = ort.SessionOptions()
                        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                        if self.requested_device in {"auto", "cuda"}:
                            cuda_ep_opts = {
                                "device_id": 0,
                                "cudnn_conv_algo_search": "HEURISTIC",
                                "do_copy_in_default_stream": 1,
                            }
                            providers: List[Any] = [
                                ("CUDAExecutionProvider", cuda_ep_opts),
                                "CPUExecutionProvider",
                            ]
                        else:
                            providers = ["CPUExecutionProvider"]

                        self._ort_session = ort.InferenceSession(
                            str(self.resolved_model_path),
                            sess_options=sess_opts,
                            providers=providers,
                        )
                        active_provs = self._ort_session.get_providers()
                        active_prov = active_provs[0]
                        self._ort_is_cuda = active_prov == "CUDAExecutionProvider"
                        inp0 = self._ort_session.get_inputs()[0]
                        self._ort_input_name = inp0.name
                        self._ort_output_names = [o.name for o in self._ort_session.get_outputs()]
                        batch_dim = inp0.shape[0] if inp0.shape else None
                        self._ort_dynamic_batch = isinstance(batch_dim, str) or batch_dim is None
                        self.backend_name = f"neural-onnx({active_prov})"

                        if self._ort_is_cuda:
                            gpu_name = "CUDA GPU"
                            if _torch_cuda_available():
                                try:
                                    import torch  # type: ignore[import-not-found]

                                    gpu_name = str(torch.cuda.get_device_name(0))
                                except Exception:
                                    pass
                            self.accelerator_label = f"CUDA RTX ({gpu_name})"
                        else:
                            self.accelerator_label = "CPU (CPUExecutionProvider)"

                        _ORT_SESSION_CACHE[cache_key] = (
                            self._ort_session,
                            self._ort_input_name,
                            self.backend_name,
                            list(self._ort_output_names),
                            self._ort_is_cuda,
                            self._ort_dynamic_batch,
                            self.accelerator_label,
                        )
                    return
                except Exception:
                    self._ort_session = None

            if suffix == ".pt" and _torch_available():
                try:
                    import torch  # type: ignore[import-not-found]

                    use_cuda = (
                        self.requested_device in {"auto", "cuda"}
                        and torch.cuda.is_available()
                    )
                    self._torch_device = "cuda" if use_cuda else "cpu"
                    net = IAV1PerceptualNet(max_delta_qp=float(max(abs(self.config.min_delta_qp), self.config.max_delta_qp)))
                    state = torch.load(self.resolved_model_path, map_location=self._torch_device)
                    if isinstance(state, dict) and "state_dict" in state:
                        state = state["state_dict"]
                    net.load_state_dict(state)
                    net.to(self._torch_device).eval()
                    if use_cuda:
                        net.half()
                    self._torch_model = net
                    self.backend_name = f"neural-torch({self._torch_device})"
                    self.accelerator_label = (
                        f"CUDA RTX ({torch.cuda.get_device_name(0)})" if use_cuda else "CPU (PyTorch)"
                    )
                    return
                except Exception:
                    self._torch_model = None

            if suffix == ".npz":
                try:
                    self._numpy_model = NumpyPerceptualNet.load_npz(self.resolved_model_path)
                    self.backend_name = "neural-numpy"
                    self.accelerator_label = "CPU (NumPy)"
                    return
                except Exception:
                    self._numpy_model = None

        # Fallback to heuristic analyzer if no valid trained weights/runtime
        self._fallback_analyzer = HybridPerceptualAnalyzer(
            config=self.config,
            device=self.requested_device,
        )
        self.backend_name = f"neural-fallback({self._fallback_analyzer.backend_name})"
        self.accelerator_label = (
            "CUDA RTX (Heuristic)" if self._fallback_analyzer.use_cuda else "CPU (Heuristic)"
        )

    @property
    def is_neural_active(self) -> bool:
        """Return True when a trained neural backend (ONNX/PyTorch/NumPy) is active."""
        return (
            self._ort_session is not None
            or self._torch_model is not None
            or self._numpy_model is not None
        )

    def reset(self) -> None:
        self._frame_counter = 0
        self._prev_perceptual = None
        self._gpu_prev_perceptual = None
        if self._fallback_analyzer is not None:
            self._fallback_analyzer.reset()

    def _run_ort_cuda_iobinding(self, channels_gpu: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Run ONNX Runtime directly on a contiguous CUDA float32 tensor with zero host roundtrip."""
        io_binding = self._ort_session.io_binding()
        io_binding.bind_input(
            name=self._ort_input_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(channels_gpu.shape),
            buffer_ptr=int(channels_gpu.data_ptr()),
        )
        for out_name in self._ort_output_names:
            io_binding.bind_output(out_name, device_type="cpu")
        self._ort_session.run_with_iobinding(io_binding)
        outputs = io_binding.copy_outputs_to_cpu()
        return outputs[0], outputs[1]

    def _build_frame_analysis(
        self,
        frame_idx: int,
        delta_float: np.ndarray,
        logits: np.ndarray,
        motion_mad: float,
        elapsed_ms: float,
        sb_motion: Optional[np.ndarray] = None,
    ) -> FrameAnalysis:
        delta_f32 = np.clip(
            np.asarray(delta_float, dtype=np.float32),
            float(self.config.min_delta_qp),
            float(self.config.max_delta_qp),
        )
        delta_qp_map = np.rint(delta_f32).astype(np.int8)
        scene_idx = int(np.argmax(logits)) % len(SCENE_LABELS)
        scene_type = SCENE_LABELS[scene_idx]
        return FrameAnalysis(
            frame_index=frame_idx,
            scene_type=scene_type,
            delta_qp_map=delta_qp_map,
            block_size=self.config.block_size,
            analysis_time_ms=round(elapsed_ms, 3),
            backend=self.backend_name,
            metrics={
                "mean_delta_qp": round(float(np.mean(delta_qp_map)), 3),
                "motion_mad": round(float(motion_mad), 5),
                "scene_confidence": round(float(np.max(_softmax(logits))), 4),
            },
            delta_qp_float=delta_f32.copy(),
            sb_motion=(
                np.asarray(sb_motion, dtype=np.float32).copy()
                if sb_motion is not None
                else None
            ),
        )

    def analyze_frames_batch(
        self,
        frames: Sequence[Any],
        color_info: ColorInfo,
    ) -> List[FrameAnalysis]:
        """Analyze a micro-batch of frames using GPU LUT preprocessing + CUDA I/O Binding."""
        n = len(frames)
        if n == 0:
            return []
        if self._fallback_analyzer is not None or self._ort_session is None:
            return [self.analyze_frame(f, color_info) for f in frames]

        t0 = time.perf_counter()
        luma_list = [_extract_luma_plane_numpy(f) for f in frames]
        orig_h, orig_w = luma_list[0].shape
        uniform_shape = all(a.shape == (orig_h, orig_w) for a in luma_list)
        if not uniform_shape or not self._ort_dynamic_batch:
            return [self.analyze_frame(f, color_info) for f in frames]

        expected_rows = (orig_h + self.config.block_size - 1) // self.config.block_size
        expected_cols = (orig_w + self.config.block_size - 1) // self.config.block_size
        bd = int(color_info.bit_depth)

        # Ultra-fast CUDA path: stage raw uint8/uint16 luma batch into reusable pinned
        # memory, build 4-channel perceptual features in-place on GPU via exact LUT,
        # and run ORT directly via CUDA I/O Binding with zero host roundtrip.
        all_int = all(np.issubdtype(a.dtype, np.integer) for a in luma_list)
        if self._ort_is_cuda and all_int and bd in (8, 10, 12) and _torch_cuda_available():
            import torch  # type: ignore[import-not-found]

            first_dtype = luma_list[0].dtype
            if first_dtype == np.uint16 and bd <= 12:
                stage_np_dtype: Any = np.int16
                stage_torch_dtype = torch.int16
            elif first_dtype == np.uint16:
                stage_np_dtype = np.int32
                stage_torch_dtype = torch.int32
            elif first_dtype == np.uint8:
                stage_np_dtype = np.uint8
                stage_torch_dtype = torch.uint8
            else:
                stage_np_dtype = np.int32
                stage_torch_dtype = torch.int32

            # Reuse pinned CPU & GPU staging buffers across batches of the same resolution
            buf_shape = (n, orig_h, orig_w)
            if (
                self._pinned_y_buf is None
                or self._pinned_y_buf.dtype != stage_torch_dtype
                or self._pinned_y_buf.shape[1:] != (orig_h, orig_w)
                or self._pinned_y_buf.shape[0] < n
            ):
                try:
                    self._pinned_y_buf = torch.empty(
                        buf_shape, dtype=stage_torch_dtype, pin_memory=True
                    )
                except Exception:
                    self._pinned_y_buf = torch.empty(buf_shape, dtype=stage_torch_dtype)
            y_cpu = self._pinned_y_buf[:n]
            y_cpu_np = y_cpu.numpy()
            for i, arr in enumerate(luma_list):
                if arr.dtype == np.uint16 and stage_np_dtype is np.int16:
                    y_cpu_np[i] = arr.view(np.int16)
                else:
                    y_cpu_np[i] = arr

            if (
                self._gpu_y_buf is None
                or self._gpu_y_buf.dtype != stage_torch_dtype
                or self._gpu_y_buf.shape[1:] != (orig_h, orig_w)
                or self._gpu_y_buf.shape[0] < n
            ):
                self._gpu_y_buf = torch.empty(buf_shape, dtype=stage_torch_dtype, device="cuda")
            y_gpu = self._gpu_y_buf[:n]
            y_gpu.copy_(y_cpu, non_blocking=True)

            if (
                self._gpu_ch_buf is None
                or self._gpu_ch_buf.shape[1:] != (4, orig_h, orig_w)
                or self._gpu_ch_buf.shape[0] < n
            ):
                self._gpu_ch_buf = torch.empty((n, 4, orig_h, orig_w), dtype=torch.float32, device="cuda")

            lut_row = color_info_lut_row(color_info)
            is_8to10 = (first_dtype == np.uint8 and bd == 10)
            channels_gpu = build_perceptual_input_channels_uniform_torch(
                y_gpu,
                lut_row=lut_row,
                bit_depth=bd,
                out=self._gpu_ch_buf[:n],
                input_8bit_to_10bit=is_8to10,
            )

            # Compute per-frame motion MAD and 64x64 superblock motion on GPU
            import torch.nn.functional as F_nn  # type: ignore[import-not-found]

            perc_gpu = channels_gpu[:, 0]  # (B, H, W)
            bs = max(1, int(self.config.block_size))
            pad_h = (bs - (orig_h % bs)) % bs
            pad_w = (bs - (orig_w % bs)) % bs

            def _pool_sb_motion_gpu(diff_bhw: Any) -> np.ndarray:
                x_in = diff_bhw.unsqueeze(1)
                if pad_h or pad_w:
                    x_in = F_nn.pad(x_in, (0, pad_w, 0, pad_h), mode="replicate")
                pooled = F_nn.avg_pool2d(x_in, kernel_size=bs, stride=bs)[:, 0]
                return pooled[:, :expected_rows, :expected_cols].cpu().numpy().astype(np.float32, copy=False)

            motion_mads: List[float] = []
            sb_motions: List[np.ndarray] = []
            has_prev0 = (
                self._gpu_prev_perceptual is not None
                and self._gpu_prev_perceptual.shape == perc_gpu[0].shape
            )
            if has_prev0:
                diff0 = torch.abs(perc_gpu[0] - self._gpu_prev_perceptual)
                mad0 = float(torch.mean(diff0).item())
            else:
                diff0 = None
                mad0 = 0.0

            if n == 1:
                motion_mads.append(mad0)
                if diff0 is not None:
                    sb_motions.append(_pool_sb_motion_gpu(diff0.unsqueeze(0))[0])
                else:
                    sb_motions.append(np.zeros((expected_rows, expected_cols), dtype=np.float32))
            else:
                diffs_spatial = torch.abs(perc_gpu[1:] - perc_gpu[:-1])  # (B-1, H, W)
                diffs_mean = diffs_spatial.mean(dim=(1, 2))
                motion_mads = [mad0] + [float(v) for v in diffs_mean.cpu().tolist()]
                if diff0 is not None:
                    all_diffs = torch.cat([diff0.unsqueeze(0), diffs_spatial], dim=0)
                    pooled_all = _pool_sb_motion_gpu(all_diffs)
                    sb_motions = [pooled_all[i] for i in range(n)]
                else:
                    pooled_rest = _pool_sb_motion_gpu(diffs_spatial)
                    sb_motions = [np.zeros((expected_rows, expected_cols), dtype=np.float32)] + [
                        pooled_rest[i] for i in range(n - 1)
                    ]
            # Must clone because _gpu_ch_buf is reused on the next batch
            self._gpu_prev_perceptual = perc_gpu[-1].detach().clone()

            torch.cuda.current_stream().synchronize()
            delta_out, scene_logits = self._run_ort_cuda_iobinding(channels_gpu)

            per_frame_ms = ((time.perf_counter() - t0) * 1000.0) / float(n)
            results: List[FrameAnalysis] = []
            for i in range(n):
                frame_idx = self._frame_counter
                self._frame_counter += 1
                results.append(
                    self._build_frame_analysis(
                        frame_idx=frame_idx,
                        delta_float=delta_out[i, 0, :expected_rows, :expected_cols],
                        logits=scene_logits[i],
                        motion_mad=motion_mads[i],
                        elapsed_ms=per_frame_ms,
                        sb_motion=sb_motions[i],
                    )
                )
            return results

        # Batched NumPy LUT path (CPU ORT or non-integer inputs)
        batch_channels = np.empty((n, 4, orig_h, orig_w), dtype=np.float32)
        motion_mads = []
        sb_motions = []
        bs = max(1, int(self.config.block_size))
        prev_p = self._prev_perceptual
        for i, luma_raw in enumerate(luma_list):
            perc = _fill_perceptual_channels_inplace(batch_channels[i], luma_raw, color_info)
            if prev_p is not None and prev_p.shape == perc.shape:
                abs_diff = np.abs(perc - prev_p)
                motion_mads.append(float(np.mean(abs_diff)))
                sb_m = np.mean(_reshape_blocks(abs_diff, bs), axis=(2, 3)).astype(np.float32)
                sb_motions.append(sb_m[:expected_rows, :expected_cols])
            else:
                motion_mads.append(0.0)
                sb_motions.append(np.zeros((expected_rows, expected_cols), dtype=np.float32))
            prev_p = perc
        self._prev_perceptual = prev_p.copy() if prev_p is not None else None

        delta_out, scene_logits = self._ort_session.run(
            self._ort_output_names, {self._ort_input_name: batch_channels}
        )
        per_frame_ms = ((time.perf_counter() - t0) * 1000.0) / float(n)
        results = []
        for i in range(n):
            frame_idx = self._frame_counter
            self._frame_counter += 1
            results.append(
                self._build_frame_analysis(
                    frame_idx=frame_idx,
                    delta_float=delta_out[i, 0, :expected_rows, :expected_cols],
                    logits=scene_logits[i],
                    motion_mad=motion_mads[i],
                    elapsed_ms=per_frame_ms,
                    sb_motion=sb_motions[i],
                )
            )
        return results

    def analyze_frame(
        self,
        frame_tensor: Any,
        color_info: ColorInfo,
    ) -> FrameAnalysis:
        if self._fallback_analyzer is not None:
            res = self._fallback_analyzer.analyze_frame(frame_tensor, color_info)
            res.backend = self.backend_name
            return res

        t0 = time.perf_counter()
        frame_idx = self._frame_counter
        self._frame_counter += 1

        luma_raw = _extract_luma_plane_numpy(frame_tensor)
        orig_h, orig_w = luma_raw.shape
        prev_before = self._prev_perceptual
        channels, prev_p, motion_mad = build_perceptual_input_channels(
            luma_raw,
            color_info,
            prev_perceptual=prev_before,
        )
        self._prev_perceptual = prev_p

        bs = max(1, int(self.config.block_size))
        expected_rows = (orig_h + bs - 1) // bs
        expected_cols = (orig_w + bs - 1) // bs
        if prev_before is not None and prev_p is not None and prev_before.shape == prev_p.shape:
            abs_diff = np.abs(prev_p - prev_before)
            sb_motion: np.ndarray = np.mean(_reshape_blocks(abs_diff, bs), axis=(2, 3)).astype(
                np.float32
            )[:expected_rows, :expected_cols]
        else:
            sb_motion = np.zeros((expected_rows, expected_cols), dtype=np.float32)

        if self._ort_session is not None:
            delta_out, scene_logits = self._ort_session.run(
                self._ort_output_names, {self._ort_input_name: channels}
            )
            delta_float = delta_out[0, 0, :expected_rows, :expected_cols]
            logits = scene_logits[0]
        elif self._torch_model is not None:
            import torch  # type: ignore[import-not-found]

            with torch.no_grad():
                t_in = torch.from_numpy(channels).to(self._torch_device)
                if self._torch_device == "cuda":
                    t_in = t_in.half()
                d_out, s_out = self._torch_model(t_in)
                delta_float = d_out[0, 0, :expected_rows, :expected_cols].float().cpu().numpy()
                logits = s_out[0].float().cpu().numpy()
        elif self._numpy_model is not None:
            sb_feats = extract_superblock_feature_grid(
                channels,
                block_size=self.config.block_size,
                motion_mad=motion_mad,
            )
            delta_float, logits, _ = self._numpy_model.forward(sb_feats)
            delta_float = delta_float[:expected_rows, :expected_cols]
        else:
            raise RuntimeError("No active neural or fallback analyzer configured.")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._build_frame_analysis(
            frame_idx=frame_idx,
            delta_float=delta_float,
            logits=logits,
            motion_mad=motion_mad,
            elapsed_ms=elapsed_ms,
            sb_motion=sb_motion,
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / np.maximum(np.sum(e), 1e-8)
