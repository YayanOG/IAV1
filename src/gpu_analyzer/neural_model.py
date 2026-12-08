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

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo
from src.profiles.loader import AnalyzerProfileConfig, load_profile

from .analyzer import HybridPerceptualAnalyzer, _extract_luma_plane_numpy, _gradients_numpy
from .base import BasePerceptualAnalyzer, FrameAnalysis, SceneType
from .hdr_norm import normalize_luma_hdr_aware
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


def _torch_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch is not None)
    except Exception:
        return False


def _onnxruntime_available() -> bool:
    try:
        import onnxruntime  # type: ignore[import-not-found]

        return bool(onnxruntime is not None)
    except Exception:
        return False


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
    norm = normalize_luma_hdr_aware(luma_raw, color_info)
    grad_mag, lap_abs = _gradients_numpy(norm.perceptual_luma)
    nits_log = (np.log1p(np.maximum(norm.nits, 0.0)) / np.log1p(10000.0)).astype(np.float32)

    motion_mad = 0.0
    if prev_perceptual is not None and prev_perceptual.shape == norm.perceptual_luma.shape:
        motion_mad = float(np.mean(np.abs(norm.perceptual_luma - prev_perceptual)))

    stacked = np.stack(
        [
            norm.perceptual_luma.astype(np.float32),
            grad_mag.astype(np.float32),
            lap_abs.astype(np.float32),
            nits_log,
        ],
        axis=0,
    )[None, ...]
    return stacked, norm.perceptual_luma, motion_mad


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


if _torch_available():
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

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

    class IAV1PerceptualNet(nn.Module):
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

else:

    class IAV1PerceptualNet:  # type: ignore[no-redef]
        """Lightweight metadata/stub descriptor when PyTorch is not installed."""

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
        self._torch_model: Any = None
        self._torch_device: str = "cpu"
        self._numpy_model: Optional[NumpyPerceptualNet] = None
        self._fallback_analyzer: Optional[HybridPerceptualAnalyzer] = None
        self.backend_name: str = "neural-fallback"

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
                    import onnxruntime as ort  # type: ignore[import-not-found]

                    providers = (
                        ["CUDAExecutionProvider", "CPUExecutionProvider"]
                        if self.requested_device in {"auto", "cuda"}
                        else ["CPUExecutionProvider"]
                    )
                    self._ort_session = ort.InferenceSession(
                        str(self.resolved_model_path),
                        providers=providers,
                    )
                    active_prov = self._ort_session.get_providers()[0]
                    self.backend_name = f"neural-onnx({active_prov})"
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
                    return
                except Exception:
                    self._torch_model = None

            if suffix == ".npz":
                try:
                    self._numpy_model = NumpyPerceptualNet.load_npz(self.resolved_model_path)
                    self.backend_name = "neural-numpy"
                    return
                except Exception:
                    self._numpy_model = None

        # Fallback to heuristic analyzer if no valid trained weights/runtime
        self._fallback_analyzer = HybridPerceptualAnalyzer(
            config=self.config,
            device=self.requested_device,
        )
        self.backend_name = f"neural-fallback({self._fallback_analyzer.backend_name})"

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
        if self._fallback_analyzer is not None:
            self._fallback_analyzer.reset()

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
        channels, prev_p, motion_mad = build_perceptual_input_channels(
            luma_raw,
            color_info,
            prev_perceptual=self._prev_perceptual,
        )
        self._prev_perceptual = prev_p

        expected_rows = (orig_h + self.config.block_size - 1) // self.config.block_size
        expected_cols = (orig_w + self.config.block_size - 1) // self.config.block_size

        if self._ort_session is not None:
            input_name = self._ort_session.get_inputs()[0].name
            delta_out, scene_logits = self._ort_session.run(None, {input_name: channels})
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

        delta_qp_map = np.clip(
            np.rint(delta_float),
            float(self.config.min_delta_qp),
            float(self.config.max_delta_qp),
        ).astype(np.int8)

        scene_idx = int(np.argmax(logits)) % len(SCENE_LABELS)
        scene_type = SCENE_LABELS[scene_idx]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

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
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / np.maximum(np.sum(e), 1e-8)
