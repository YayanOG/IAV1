"""High-precision multi-round GPU training engine for IAV1-PerceptualNet (v0.2).

Features:
- Codec-in-the-Loop real AV1 Oracle supervision stored in compact 10-bit ``uint16``
  memmap splits: immutable ``val_fixed/`` (last 15% of each clip) and rotating
  ``train_round/`` (first 85% of each clip, rotated every ``--epochs-per-round``).
- 100% input & normalization parity with ONNX inference in ``NeuralPerceptualAnalyzer``
  via ``build_perceptual_input_channels``.
- Perceptual loss suite:
  1. Criticality-weighted ``SmoothL1Loss`` (Huber) against real AV1 Oracle ``Delta-QP``
  2. Rate-Budget Neutrality Loss (keeps global & per-sample mean ``Delta-QP`` near 0.0)
  3. Soft Total Variation (TV) spatial smoothness regularization across 64x64 superblocks
  4. Auxiliary 4-class scene classification loss
- Overnight CUDA stability: ``AdamW`` (``weight_decay=1e-4``), AMP FP16 + ``GradScaler``,
  gradient clipping (``max_norm=1.0``), warmup + ``CosineAnnealingWarmRestarts``,
  and EMA (``decay=0.995``) used for validation and atomic ONNX export.
- Graceful pause/resume via ``--stop-file temp/STOP_TRAINING`` checked both between
  GPU mini-batches and inside FFmpeg/AV1 extraction loops.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo, HDRFormat
from src.dataset.auto_dataset import (
    DEFAULT_CUSTOM_DIR,
    _synthesize_torture_frame_10bit,
    list_custom_samples,
)
from src.dataset.patch_cache import (
    DEFAULT_PATCH_CACHE_DIR,
    PATCH_SIZE,
    PROJECT_ROOT,
    MemmapPatchSplit,
    PatchCacheDataset,
    _dir_size_bytes,
    build_or_load_fixed_val,
    build_or_load_train_round,
    color_info_from_meta,
    get_train_round_slot_name,
    unpack_yuv420p10_patch,
)
from src.gpu_analyzer.analyzer import HybridPerceptualAnalyzer
from src.gpu_analyzer.hdr_norm import build_perceptual_input_channels_batch_torch
from src.gpu_analyzer.neural_model import (
    DEFAULT_MODELS_DIR,
    SCENE_LABELS,
    IAV1PerceptualNet,
    NumpyPerceptualNet,
    build_perceptual_input_channels,
    extract_superblock_feature_grid,
)
from src.profiles.loader import load_profile

SCENE_TO_IDX = {sc: idx for idx, sc in enumerate(SCENE_LABELS)}
DEFAULT_CHECKPOINT_PATH = DEFAULT_MODELS_DIR / "checkpoints" / "last_checkpoint.pt"
DEFAULT_STOP_FILE = PROJECT_ROOT / "temp" / "STOP_TRAINING"
EMA_DECAY: float = 0.995
GRAD_CLIP_MAX_NORM: float = 1.0


@dataclass(frozen=True)
class PerceptualTrainingSample:
    """Single synthetic or custom training sample with teacher supervision."""

    channels_4d: np.ndarray       # (1, 4, H, W) float32
    sb_features: np.ndarray       # (R, C, 12) float32
    target_delta_qp: np.ndarray   # (R, C) float32
    scene_index: int              # 0..3


def build_training_input_from_yuv_patch(
    packed_yuv: np.ndarray,
    hdr_kind: int,
    is_full_range: bool = False,
) -> np.ndarray:
    """Build exact ``(4, 256, 256)`` float32 input tensor matching ``NeuralPerceptualAnalyzer``."""
    y_plane, _, _ = unpack_yuv420p10_patch(packed_yuv)
    color = color_info_from_meta(int(hdr_kind), is_full_range=bool(is_full_range))
    ch_4d, _, _ = build_perceptual_input_channels(y_plane, color, prev_perceptual=None)
    return ch_4d[0].astype(np.float32, copy=False)


def _build_training_samples(
    num_samples: int,
    width: int = 384,
    height: int = 256,
    seed: int = 42,
    custom_dir: Optional[Path] = None,
) -> List[PerceptualTrainingSample]:
    """Generate on-the-fly 10-bit SDR & HDR10 PQ training pairs (for tests & NumPy fallback)."""
    rng = np.random.default_rng(seed)
    cfg = load_profile("vod").analyzer
    teacher = HybridPerceptualAnalyzer(config=cfg, device="cpu")

    sdr_color = ColorInfo(
        color_primaries="bt709",
        color_transfer="bt709",
        color_matrix="bt709",
        color_range="tv",
        bit_depth=10,
        pix_fmt="yuv420p10le",
        hdr_format=HDRFormat.SDR,
    )
    hdr_color = ColorInfo(
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_matrix="bt2020nc",
        color_range="tv",
        bit_depth=10,
        pix_fmt="yuv420p10le",
        hdr_format=HDRFormat.HDR10,
    )

    samples: List[PerceptualTrainingSample] = []
    _ = list_custom_samples(custom_dir) if custom_dir else []

    prev_sdr: Optional[np.ndarray] = None
    prev_hdr: Optional[np.ndarray] = None

    for idx in range(num_samples):
        is_hdr = (idx % 2) == 1
        color = hdr_color if is_hdr else sdr_color
        y_plane, _, _ = _synthesize_torture_frame_10bit(
            frame_idx=idx * 3,
            width=width,
            height=height,
            is_hdr10=is_hdr,
            rng=rng,
        )

        teacher.reset()
        teacher_out = teacher.analyze_frame(y_plane, color)

        prev_p = prev_hdr if is_hdr else prev_sdr
        channels_4d, curr_p, motion_mad = build_perceptual_input_channels(
            y_plane, color, prev_perceptual=prev_p
        )
        if is_hdr:
            prev_hdr = curr_p
        else:
            prev_sdr = curr_p

        sb_feats = extract_superblock_feature_grid(
            channels_4d,
            block_size=cfg.block_size,
            motion_mad=motion_mad,
        )
        samples.append(
            PerceptualTrainingSample(
                channels_4d=channels_4d,
                sb_features=sb_feats,
                target_delta_qp=teacher_out.delta_qp_map.astype(np.float32),
                scene_index=SCENE_TO_IDX.get(teacher_out.scene_type, 0),
            )
        )
    return samples


def compute_multiterm_perceptual_loss_numpy(
    pred_delta_qp: np.ndarray,
    target_delta_qp: np.ndarray,
    sb_features: np.ndarray,
    pred_logits: np.ndarray,
    scene_index: int,
    bitrate_penalty_weight: float = 0.05,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute multi-term perceptual loss & gradients for ``NumpyPerceptualNet``."""
    std_luma = sb_features[..., 1]
    p95_grad = sb_features[..., 3]
    text_dens = sb_features[..., 6]
    dark_ratio = sb_features[..., 8]
    flat_ratio = sb_features[..., 9]

    anti_banding_w = np.where((dark_ratio > 0.25) & (std_luma > 0.002), 2.0, 1.0)
    anti_ringing_w = np.where((p95_grad > 0.09) | (text_dens > 0.02), 2.0, 1.0)
    spatial_weight = (anti_banding_w * anti_ringing_w).astype(np.float32)

    diff = pred_delta_qp - target_delta_qp
    n_blocks = float(pred_delta_qp.size)
    qp_loss = float(np.mean(spatial_weight * (diff ** 2)))

    bitrate_pen = bitrate_penalty_weight * float(np.mean(flat_ratio * (-pred_delta_qp)))
    d_qp_grad = (2.0 * spatial_weight * diff / n_blocks) - (
        bitrate_penalty_weight * flat_ratio / n_blocks
    )

    shifted = pred_logits - np.max(pred_logits)
    probs = np.exp(shifted) / np.maximum(np.sum(np.exp(shifted)), 1e-8)
    ce_loss = float(-np.log(np.maximum(probs[scene_index], 1e-8)))
    d_logits = probs.copy()
    d_logits[scene_index] -= 1.0

    total_loss = qp_loss + bitrate_pen + 0.25 * ce_loss
    return total_loss, d_qp_grad.astype(np.float32), (0.25 * d_logits).astype(np.float32)


def train_numpy_fallback(
    samples: List[PerceptualTrainingSample],
    epochs: int = 5,
    lr: float = 0.015,
    save_npz: Path = DEFAULT_MODELS_DIR / "iav1_perceptual_v02.npz",
) -> Tuple[NumpyPerceptualNet, List[float]]:
    """Train ``NumpyPerceptualNet`` with multi-term perceptual loss and save ``.npz``."""
    net = NumpyPerceptualNet()
    epoch_losses: List[float] = []

    for _epoch in range(max(1, epochs)):
        losses: List[float] = []
        for s in samples:
            delta_qp, logits, h = net.forward(s.sb_features)
            loss, d_qp_out, d_logits = compute_multiterm_perceptual_loss_numpy(
                delta_qp,
                s.target_delta_qp,
                s.sb_features,
                logits,
                s.scene_index,
            )
            losses.append(loss)

            tanh_val = delta_qp / net.max_delta_qp
            d_qp_raw = (d_qp_out * net.max_delta_qp * (1.0 - tanh_val ** 2))[..., None]

            r, c, hdim = h.shape
            h_flat = h.reshape(-1, hdim)
            d_qp_flat = d_qp_raw.reshape(-1, 1)

            grad_w_qp = h_flat.T @ d_qp_flat
            grad_b_qp = np.sum(d_qp_flat, axis=0)

            pooled_h = np.mean(h, axis=(0, 1))
            grad_w_scene = np.outer(pooled_h, d_logits)
            grad_b_scene = d_logits

            d_h_qp = d_qp_raw @ net.w_qp.T
            d_h_scene = np.broadcast_to((d_logits @ net.w_scene.T) / float(r * c), h.shape)
            d_h = d_h_qp + d_h_scene

            pre_act = s.sb_features @ net.w1 + net.b1
            sig = 1.0 / (1.0 + np.exp(-np.clip(pre_act, -20.0, 20.0)))
            dsilu = sig * (1.0 + pre_act * (1.0 - sig))
            d_pre = (d_h * dsilu).reshape(-1, hdim)
            x_flat = s.sb_features.reshape(-1, net.in_features)

            grad_w1 = x_flat.T @ d_pre
            grad_b1 = np.sum(d_pre, axis=0)

            for g in (grad_w_qp, grad_b_qp, grad_w_scene, grad_b_scene, grad_w1, grad_b1):
                np.clip(g, -2.0, 2.0, out=g)

            net.w_qp -= lr * grad_w_qp
            net.b_qp -= lr * grad_b_qp
            net.w_scene -= lr * grad_w_scene
            net.b_scene -= lr * grad_b_scene
            net.w1 -= lr * grad_w1
            net.b1 -= lr * grad_b1

        epoch_losses.append(float(np.mean(losses)))

    net.save_npz(save_npz)
    return net, epoch_losses


def _augment_batch_torch(
    xb: "torch.Tensor",
    yb_qp: "torch.Tensor",
    rng: np.random.Generator,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Colorimetry-safe live geometric augmentation (90-deg rotations, H/V flips).

    Rotates and flips the input patch ``(B, 4, H, W)`` and the superblock ``Delta-QP``
    target ``(B, 1, H/64, W/64)`` together without altering 10-bit HDR/SDR physical curves.
    """
    import torch  # type: ignore[import-not-found]

    k = int(rng.integers(0, 4))
    if k > 0:
        xb = torch.rot90(xb, k=k, dims=(2, 3))
        yb_qp = torch.rot90(yb_qp, k=k, dims=(2, 3))
    if bool(rng.integers(0, 2)):
        xb = torch.flip(xb, dims=(3,))
        yb_qp = torch.flip(yb_qp, dims=(3,))
    if bool(rng.integers(0, 2)):
        xb = torch.flip(xb, dims=(2,))
        yb_qp = torch.flip(yb_qp, dims=(2,))
    return xb, yb_qp


def _compute_oracle_perceptual_loss(
    xb: "torch.Tensor",
    pred_qp: "torch.Tensor",
    yb_qp: "torch.Tensor",
    pred_sc: "torch.Tensor",
    yb_sc: "torch.Tensor",
    ce_fn: "torch.nn.Module",
) -> "torch.Tensor":
    """Complete perceptual loss: criticality-weighted SmoothL1 + Rate-Budget + Soft TV + Scene CE."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    # Superblock (64x64) statistics aligned with pred_qp grid
    luma_mean = F.avg_pool2d(xb[:, 0:1], kernel_size=64, stride=64)
    luma_sq = F.avg_pool2d(xb[:, 0:1] ** 2, kernel_size=64, stride=64)
    luma_std = torch.sqrt(torch.clamp(luma_sq - luma_mean ** 2, min=1e-8))
    grad_max = F.max_pool2d(xb[:, 1:2], kernel_size=64, stride=64)
    lap_max = F.max_pool2d(xb[:, 2:3], kernel_size=64, stride=64)

    # 1) Criticality-weighted Huber (SmoothL1) loss against real AV1 Oracle Delta-QP
    dark_grad = (luma_mean < 0.32) & (luma_std > 0.002) & (grad_max < 0.12)
    ring_risk = (grad_max > 0.09) | (lap_max > 0.18)

    weights = 1.0 + 0.12 * torch.abs(yb_qp)
    weights = torch.where(dark_grad, weights * 1.6, weights)
    weights = torch.where(ring_risk, weights * 1.6, weights)
    huber = F.smooth_l1_loss(pred_qp, yb_qp, reduction="none", beta=0.5)
    loss_oracle = torch.mean(weights * huber)

    # 2) Rate-Budget Neutrality Loss: penalize drift of global & per-sample mean Delta-QP from 0.0
    global_mean = pred_qp.mean()
    sample_mean = pred_qp.mean(dim=(1, 2, 3))
    loss_budget = 0.25 * (global_mean ** 2) + 0.12 * torch.mean(sample_mean ** 2)

    # 3) Spatial Smoothness Regularization (Soft TV Loss across adjacent 64x64 superblocks)
    tv_loss = pred_qp.new_zeros(())
    if pred_qp.shape[3] > 1:
        tv_loss = tv_loss + torch.mean(torch.abs(pred_qp[:, :, :, 1:] - pred_qp[:, :, :, :-1]))
    if pred_qp.shape[2] > 1:
        tv_loss = tv_loss + torch.mean(torch.abs(pred_qp[:, :, 1:, :] - pred_qp[:, :, :-1, :]))
    loss_tv = 0.035 * tv_loss

    # 4) Auxiliary 4-class scene classification loss
    loss_sc = ce_fn(pred_sc, yb_sc)

    return loss_oracle + loss_budget + loss_tv + 0.20 * loss_sc


def _update_ema(ema_model: "torch.nn.Module", model: "torch.nn.Module", decay: float = EMA_DECAY) -> None:
    """Update EMA weights and synchronize BatchNorm buffers."""
    import torch  # type: ignore[import-not-found]

    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b.data)


def _export_onnx_atomic(net: IAV1PerceptualNet, export_onnx: Path) -> None:
    """Export ``IAV1PerceptualNet`` (EMA weights) to ONNX atomically via a CPU clone."""
    import torch  # type: ignore[import-not-found]

    export_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = export_onnx.with_suffix(".onnx.tmp")
    cpu_net = copy.deepcopy(net).eval().cpu().float()
    dummy = torch.randn(1, 4, 256, 256, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "input_names": ["perceptual_channels"],
        "output_names": ["delta_qp_map", "scene_logits"],
        "dynamic_axes": {
            "perceptual_channels": {0: "batch", 2: "height", 3: "width"},
            "delta_qp_map": {0: "batch", 2: "sb_rows", 3: "sb_cols"},
            "scene_logits": {0: "batch"},
        },
        "opset_version": 17,
    }
    try:
        torch.onnx.export(cpu_net, dummy, str(tmp_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(cpu_net, dummy, str(tmp_onnx), **export_kwargs)

    tmp_onnx.replace(export_onnx)


def _save_checkpoint_atomic(
    checkpoint_path: Path,
    net: IAV1PerceptualNet,
    ema_model: IAV1PerceptualNet,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    round_idx: int,
    epoch: int,
    best_val_loss: float,
    save_pt: Optional[Path] = None,
    epochs_without_improvement: int = 0,
    overfit_streak: int = 0,
    early_stopped: bool = False,
    custom_samples_count: Optional[int] = None,
) -> None:
    """Atomically write full training checkpoint (including EMA, scheduler, round_idx, and early-stop state)."""
    import torch  # type: ignore[import-not-found]

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = checkpoint_path.with_suffix(".pt.tmp")
    payload = {
        "round_idx": int(round_idx),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "epochs_without_improvement": int(epochs_without_improvement),
        "overfit_streak": int(overfit_streak),
        "early_stopped": bool(early_stopped),
        "custom_samples_count": int(custom_samples_count) if custom_samples_count is not None else None,
        "model_state_dict": net.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, tmp_ckpt)
    tmp_ckpt.replace(checkpoint_path)

    if save_pt is not None:
        save_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = save_pt.with_suffix(".pt.tmp")
        torch.save(
            {
                "state_dict": ema_model.state_dict(),
                "round_idx": int(round_idx),
                "epoch": int(epoch),
                "best_val_loss": float(best_val_loss),
            },
            tmp_pt,
        )
        tmp_pt.replace(save_pt)


def _make_amp_objects(use_cuda: bool) -> Tuple[Any, Any]:
    """Create PyTorch ``GradScaler`` and ``autocast`` context factory cleanly across versions."""
    import torch  # type: ignore[import-not-found]

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        autocast_fn = lambda: torch.amp.autocast("cuda", enabled=use_cuda)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=use_cuda)
    return scaler, autocast_fn


def _make_memmap_dataset(split: MemmapPatchSplit, raw_gpu_mode: bool = True) -> Any:
    """Build a memory-mapped PyTorch ``Dataset`` with 100% ONNX inference input parity.

    When ``raw_gpu_mode=True`` (default), returns compact 10-bit ``int16`` luma + metadata
    with zero CPU math so the 4-channel perceptual tensor is built vectorized on GPU per batch.
    """
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import Dataset  # type: ignore[import-not-found]

    class MemmapPerceptualDataset(Dataset):
        def __init__(self, patch_split: MemmapPatchSplit, use_raw: bool) -> None:
            self.split: Optional[MemmapPatchSplit] = patch_split
            self.use_raw = bool(use_raw)

        def __len__(self) -> int:
            return len(self.split) if self.split is not None else 0

        def close(self) -> None:
            if self.split is not None:
                self.split.close()
                self.split = None

        def __getitem__(self, idx: int) -> Tuple[Any, ...]:
            assert self.split is not None
            packed = self.split.yuv[idx]
            hdr_kind = int(self.split.hdr_kinds[idx])
            is_full = bool(self.split.is_full_range[idx])
            qp = np.array(self.split.target_delta_qp[idx], dtype=np.float32, copy=True)[None, :, :]
            sc = int(self.split.scene_indices[idx])
            if self.use_raw:
                # 10-bit values (0..1023) fit losslessly in int16 (half PCIe bandwidth vs float32)
                y_i16 = np.array(packed[:PATCH_SIZE, :], dtype=np.int16, copy=True)
                return (
                    torch.from_numpy(y_i16),
                    torch.tensor(hdr_kind, dtype=torch.int8),
                    torch.tensor(1 if is_full else 0, dtype=torch.uint8),
                    torch.from_numpy(qp),
                    torch.tensor(sc, dtype=torch.long),
                )
            ch = build_training_input_from_yuv_patch(packed, hdr_kind, is_full_range=is_full)
            return (
                torch.from_numpy(ch),
                torch.from_numpy(qp),
                torch.tensor(sc, dtype=torch.long),
            )

    return MemmapPerceptualDataset(split, raw_gpu_mode)


def _unpack_batch_to_device(
    batch: Tuple[Any, ...],
    dev: "torch.device",
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Transfer a mini-batch to ``dev`` and build 4-channel perceptual tensor on GPU if raw."""
    import torch  # type: ignore[import-not-found]

    if len(batch) == 5:
        y_raw, hdr_k, is_full, yb_qp, yb_sc = batch
        y_raw = y_raw.to(dev, non_blocking=True)
        hdr_k = hdr_k.to(dev, non_blocking=True)
        is_full = is_full.to(dev, non_blocking=True)
        xb = build_perceptual_input_channels_batch_torch(y_raw, hdr_k, is_full)
        yb_qp = yb_qp.to(dev, dtype=torch.float32, non_blocking=True)
        yb_sc = yb_sc.to(dev, non_blocking=True)
        return xb, yb_qp, yb_sc

    xb, yb_qp, yb_sc = batch
    xb = xb.to(dev, dtype=torch.float32, non_blocking=True)
    yb_qp = yb_qp.to(dev, dtype=torch.float32, non_blocking=True)
    yb_sc = yb_sc.to(dev, non_blocking=True)
    return xb, yb_qp, yb_sc


class _RoundPrefetcher:
    """Asynchronous double-buffer background builder for Round N+1 while GPU trains Round N."""

    def __init__(self) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="iav1-prefetch"
        )
        self._cancel_event = threading.Event()
        self._future: Optional[concurrent.futures.Future[MemmapPatchSplit]] = None
        self._round_idx: Optional[int] = None
        self._slot_name: Optional[str] = None

    @property
    def active_round(self) -> Optional[int]:
        return self._round_idx if self._future is not None else None

    def start(
        self,
        round_idx: int,
        custom_dir: Path,
        cache_dir: Path,
        max_cache_gb: float,
        target_round_patches: int,
        seed: int,
        stop_file: Optional[Path],
        budget_fraction: float = 0.5,
    ) -> None:
        if self._future is not None and self._round_idx == int(round_idx):
            return
        self.cancel_pending()
        self._cancel_event.clear()
        slot_name = get_train_round_slot_name(round_idx)
        self._round_idx = int(round_idx)
        self._slot_name = slot_name
        print(
            f"[PREFETCH] Construyendo Ronda {round_idx} en segundo plano ({slot_name}) "
            f"mientras la GPU entrena...",
            flush=True,
        )

        def _worker() -> MemmapPatchSplit:
            return build_or_load_train_round(
                round_idx=int(round_idx),
                custom_dir=custom_dir,
                cache_dir=cache_dir,
                max_cache_gb=max_cache_gb,
                force_rebuild=False,
                target_round_patches=target_round_patches,
                seed=seed,
                stop_file=stop_file,
                slot_name=slot_name,
                budget_fraction=budget_fraction,
                cancel_event=self._cancel_event,
            )

        self._future = self._pool.submit(_worker)

    def take(self, round_idx: int) -> Optional[MemmapPatchSplit]:
        if self._future is None or self._round_idx != int(round_idx):
            return None
        fut = self._future
        slot = self._slot_name or get_train_round_slot_name(round_idx)
        already_done = fut.done()
        self._future = None
        self._round_idx = None
        self._slot_name = None
        split = fut.result()
        if not split.stopped_early:
            if already_done:
                print(
                    f"[PREFETCH] Ronda {round_idx} lista ({slot}); cambio inmediato sin espera de GPU.",
                    flush=True,
                )
            else:
                print(
                    f"[PREFETCH] Ronda {round_idx} completada ({slot}); reanudando GPU.",
                    flush=True,
                )
        return split

    def cancel_pending(self) -> None:
        self._cancel_event.set()
        if self._future is not None:
            fut = self._future
            self._future = None
            self._round_idx = None
            self._slot_name = None
            fut.cancel()
            try:
                split = fut.result(timeout=60.0)
                if split is not None:
                    split.close()
            except Exception:
                pass

    def close(self) -> None:
        self.cancel_pending()
        self._pool.shutdown(wait=True, cancel_futures=True)


def _evaluate_loader_ema(
    ema_model: IAV1PerceptualNet,
    val_loader: Any,
    dev: "torch.device",
    ce_fn: "torch.nn.Module",
    autocast_fn: Any,
) -> Tuple[float, float, float]:
    """Evaluate EMA model on validation DataLoader; return ``(val_loss, acc_pct, mean_dqp)``."""
    import torch  # type: ignore[import-not-found]

    ema_model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_dqp = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            xb, yb_qp, yb_sc = _unpack_batch_to_device(batch, dev)
            with autocast_fn():
                pred_qp, pred_sc = ema_model(xb)
                loss = _compute_oracle_perceptual_loss(xb, pred_qp, yb_qp, pred_sc, yb_sc, ce_fn)
            total_loss += float(loss.item())
            total_correct += int((pred_sc.argmax(dim=1) == yb_sc).sum().item())
            total_samples += int(yb_sc.shape[0])
            total_dqp += float(pred_qp.mean().item())
            n_batches += 1

    val_loss = total_loss / max(1, n_batches)
    val_acc = 100.0 * float(total_correct) / max(1, total_samples)
    mean_dqp = total_dqp / max(1, n_batches)
    return val_loss, val_acc, mean_dqp


def _apply_warmup_or_step_scheduler(
    optimizer: Any,
    scheduler: Any,
    current_epoch: int,
    base_lr: float,
    warmup_epochs: int = 2,
) -> float:
    """Linear LR warmup for initial epochs, then ``CosineAnnealingWarmRestarts``."""
    if current_epoch <= warmup_epochs:
        scale = float(current_epoch) / float(max(1, warmup_epochs))
        lr_now = max(base_lr * 0.1, base_lr * scale)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
    else:
        scheduler.step(current_epoch - warmup_epochs)
    return float(optimizer.param_groups[0]["lr"])


def _init_training_state(
    dev: "torch.device",
    use_cuda: bool,
    lr: float,
    epochs_per_round: int,
    checkpoint_path: Path,
    resume: bool,
    reset: bool,
    custom_samples_count: Optional[int] = None,
) -> Tuple[Any, Any, Any, Any, Any, int, int, float, int, int]:
    """Initialize model, EMA model, AdamW, CosineAnnealingWarmRestarts, scaler, and resume state."""
    import torch  # type: ignore[import-not-found]

    net = IAV1PerceptualNet().to(dev)
    ema_model = copy.deepcopy(net).to(dev)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    t0_period = max(4, int(epochs_per_round))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=t0_period, T_mult=2, eta_min=max(lr * 0.02, 1e-6)
    )
    scaler, _ = _make_amp_objects(use_cuda)

    start_round = 0
    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    overfit_streak = 0

    if reset and checkpoint_path.is_file():
        checkpoint_path.unlink(missing_ok=True)
        print("[TRAIN] Reset requested: cleared previous checkpoint.", flush=True)

    if resume and not reset and checkpoint_path.is_file():
        try:
            ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo cargar el checkpoint '{checkpoint_path}' (archivo dañado o incompatible): {exc}. "
                "Usa --reset o restaura una copia de seguridad."
            ) from exc
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise RuntimeError(
                f"Checkpoint inválido en '{checkpoint_path}': falta 'model_state_dict'."
            )
        net.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("ema_state_dict") is not None:
            ema_model.load_state_dict(ckpt["ema_state_dict"])
        else:
            ema_model.load_state_dict(net.state_dict())
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                pass
        if ckpt.get("scaler_state_dict") is not None and use_cuda:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception:
                pass
        start_round = int(ckpt.get("round_idx", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        overfit_streak = int(ckpt.get("overfit_streak", 0))
        prev_early_stopped = bool(ckpt.get("early_stopped", False))
        prev_samples_count = ckpt.get("custom_samples_count", None)

        reset_reasons: List[str] = []
        if prev_early_stopped:
            reset_reasons.append("previous session ended via Early Stop")
        if (
            custom_samples_count is not None
            and prev_samples_count is not None
            and int(custom_samples_count) > int(prev_samples_count)
        ):
            reset_reasons.append(
                f"new clips detected in custom_samples/ ({int(prev_samples_count)} -> {int(custom_samples_count)})"
            )
        if reset_reasons:
            epochs_without_improvement = 0
            overfit_streak = 0
            print(
                f"[RESUME] Resetting Early Stop counters ({'; '.join(reset_reasons)}).",
                flush=True,
            )

        print(
            f"[RESUME] Loaded checkpoint at round {start_round}, epoch {start_epoch} "
            f"(best val_loss: {best_val_loss:.4f}) on {dev}.",
            flush=True,
        )

    return (
        net,
        ema_model,
        optimizer,
        scheduler,
        scaler,
        start_round,
        start_epoch,
        best_val_loss,
        epochs_without_improvement,
        overfit_streak,
    )


def train_pytorch(
    samples: Optional[List[PerceptualTrainingSample]] = None,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "auto",
    save_pt: Path = DEFAULT_MODELS_DIR / "iav1_perceptual_v02.pt",
    export_onnx: Optional[Path] = DEFAULT_MODELS_DIR / "iav1_perceptual_v02.onnx",
    cache_dataset: Optional[PatchCacheDataset] = None,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    resume: bool = False,
    reset: bool = False,
    stop_file: Optional[Path] = DEFAULT_STOP_FILE,
    seed: int = 42,
    augment: bool = True,
    epochs_per_round: int = 8,
    custom_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    max_cache_gb: float = 4.0,
    rebuild_cache: bool = False,
    target_val_patches: int = 1200,
    target_round_patches: int = 6000,
    early_stop_patience_rounds: int = 6,
    early_stop_min_delta: float = 0.002,
    overfit_gap: float = 0.25,
) -> List[float]:
    """Train ``IAV1PerceptualNet`` with EMA, AMP, grad clipping, double-buffered streaming, and smart Early Stop."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

    use_cuda = (device in {"auto", "cuda"}) and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(dev)

    streaming_mode = (samples is None and cache_dataset is None)
    c_dir_for_count = custom_dir if custom_dir is not None else (DEFAULT_CUSTOM_DIR if streaming_mode else None)
    custom_samples_count: Optional[int] = (
        len(list_custom_samples(c_dir_for_count)) if c_dir_for_count is not None else None
    )

    (
        net,
        ema_model,
        optimizer,
        scheduler,
        scaler,
        current_round,
        start_epoch,
        best_val_loss,
        epochs_without_improvement,
        overfit_streak,
    ) = _init_training_state(
        dev=dev,
        use_cuda=use_cuda,
        lr=lr,
        epochs_per_round=epochs_per_round,
        checkpoint_path=checkpoint_path,
        resume=resume,
        reset=reset,
        custom_samples_count=custom_samples_count,
    )
    _, autocast_fn = _make_amp_objects(use_cuda)
    ce_fn = nn.CrossEntropyLoss()

    val_dataset: Optional[Any] = None
    train_dataset: Optional[Any] = None
    train_loader: Optional[Any] = None
    prefetcher: Optional[_RoundPrefetcher] = _RoundPrefetcher() if streaming_mode else None
    if streaming_mode:
        c_dir = custom_dir or DEFAULT_CUSTOM_DIR
        k_dir = cache_dir or DEFAULT_PATCH_CACHE_DIR
        if reset:
            # Clear rotating train_round state (legacy + double-buffer slots) when starting from scratch
            for slot in ("train_round", "train_round_a", "train_round_b"):
                shutil.rmtree(k_dir / slot, ignore_errors=True)
        if stop_file is not None and stop_file.exists():
            stop_file.unlink(missing_ok=True)
            if prefetcher is not None:
                prefetcher.close()
            print("[STOP] Parada segura solicitada antes de construir validación fija.", flush=True)
            return []
        val_split = build_or_load_fixed_val(
            custom_dir=c_dir,
            cache_dir=k_dir,
            max_cache_gb=max_cache_gb,
            rebuild_cache=rebuild_cache,
            target_val_patches=target_val_patches,
            seed=seed,
            stop_file=stop_file,
        )
        if val_split.stopped_early:
            val_split.close()
            if prefetcher is not None:
                prefetcher.close()
            if stop_file is not None:
                stop_file.unlink(missing_ok=True)
            print("[STOP] Parada segura completada durante construcción de val_fixed.", flush=True)
            return []
        val_dataset = _make_memmap_dataset(val_split, raw_gpu_mode=True)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda,
        )
    elif cache_dataset is not None:
        val_split = cache_dataset.val_split
        val_dataset = _make_memmap_dataset(val_split, raw_gpu_mode=True)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda,
        )
        train_dataset = _make_memmap_dataset(cache_dataset.train_split, raw_gpu_mode=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=use_cuda,
        )
    else:
        assert samples is not None
        x_np = np.concatenate([s.channels_4d for s in samples], axis=0).astype(np.float32)
        y_qp_np = np.stack([s.target_delta_qp for s in samples], axis=0)[:, None, :, :].astype(np.float32)
        y_sc_np = np.array([s.scene_index for s in samples], dtype=np.int64)
        n_total = int(x_np.shape[0])
        if n_total == 0:
            raise ValueError("Empty dataset provided for training.")
        split_rng = np.random.default_rng(seed)
        perm_np = split_rng.permutation(n_total)
        if n_total >= 7:
            n_val = max(1, int(round(0.15 * n_total)))
            train_idx, val_idx = perm_np[:-n_val], perm_np[-n_val:]
        else:
            train_idx, val_idx = perm_np, perm_np
        static_train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_np[train_idx]),
                torch.from_numpy(y_qp_np[train_idx]),
                torch.from_numpy(y_sc_np[train_idx]),
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=use_cuda,
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_np[val_idx]),
                torch.from_numpy(y_qp_np[val_idx]),
                torch.from_numpy(y_sc_np[val_idx]),
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_cuda,
        )
        val_split = None  # type: ignore[assignment]

    aug_rng = np.random.default_rng(seed + start_epoch + 101)
    epoch_losses: List[float] = []
    continuous_mode = (epochs <= 0)
    target_end_epoch = start_epoch + epochs if not continuous_mode else 0
    current_epoch = start_epoch
    active_train_split: Optional[MemmapPatchSplit] = cache_dataset.train_split if cache_dataset is not None else None
    epochs_in_round = 0
    epr = max(1, int(epochs_per_round))
    patience_rounds = max(0, int(early_stop_patience_rounds))
    min_delta = max(0.0, float(early_stop_min_delta))
    max_overfit_gap = float(overfit_gap)
    early_stop_enabled = patience_rounds > 0
    patience_epochs = patience_rounds * epr
    overfit_patience_epochs = 2 * epr
    will_rotate_rounds = bool(continuous_mode or epochs > epr)
    round_budget_fraction = 0.5 if will_rotate_rounds else 1.0

    try:
        while continuous_mode or current_epoch < target_end_epoch:
            if stop_file is not None and stop_file.exists():
                if prefetcher is not None:
                    prefetcher.cancel_pending()
                _save_checkpoint_atomic(
                    checkpoint_path, net, ema_model, optimizer, scheduler, scaler,
                    current_round, current_epoch, best_val_loss, save_pt=save_pt,
                    epochs_without_improvement=epochs_without_improvement,
                    overfit_streak=overfit_streak,
                    early_stopped=False,
                    custom_samples_count=custom_samples_count,
                )
                if export_onnx is not None and not export_onnx.is_file():
                    _export_onnx_atomic(ema_model, export_onnx)
                stop_file.unlink(missing_ok=True)
                print(f"[STOP] Graceful stop requested before epoch {current_epoch + 1}. Checkpoint saved.", flush=True)
                break

            # Load or swap double-buffered train_round in streaming mode
            if streaming_mode:
                c_dir = custom_dir or DEFAULT_CUSTOM_DIR
                k_dir = cache_dir or DEFAULT_PATCH_CACHE_DIR
                if active_train_split is None:
                    if train_dataset is not None:
                        train_dataset.close()
                    del train_loader, train_dataset
                    train_loader = None
                    train_dataset = None
                    gc.collect()

                    # Take prefetched Round N if ready, else build/load synchronously into its slot
                    prefetched = prefetcher.take(current_round) if prefetcher is not None else None
                    if prefetched is not None:
                        active_train_split = prefetched
                    else:
                        slot_now = get_train_round_slot_name(current_round)
                        active_train_split = build_or_load_train_round(
                            round_idx=current_round,
                            custom_dir=c_dir,
                            cache_dir=k_dir,
                            max_cache_gb=max_cache_gb,
                            force_rebuild=(rebuild_cache and current_epoch == start_epoch),
                            target_round_patches=target_round_patches,
                            seed=seed,
                            stop_file=stop_file,
                            slot_name=slot_now,
                            budget_fraction=round_budget_fraction,
                        )
                    if active_train_split.stopped_early:
                        active_train_split.close()
                        active_train_split = None
                        if prefetcher is not None:
                            prefetcher.cancel_pending()
                        if stop_file is not None:
                            stop_file.unlink(missing_ok=True)
                        print(f"[STOP] Parada segura completada durante extracción de Ronda {current_round}.", flush=True)
                        break
                    train_dataset = _make_memmap_dataset(active_train_split, raw_gpu_mode=True)
                    train_loader = DataLoader(
                        train_dataset,
                        batch_size=batch_size,
                        shuffle=True,
                        num_workers=0,
                        pin_memory=use_cuda,
                    )
                    n_patches_now = len(active_train_split)
                    cache_gb_now = _dir_size_bytes(k_dir) / (1024.0 ** 3)

                    # Start async background prefetch of Round N+1 into the alternate slot
                    need_next_round = bool(
                        continuous_mode or (current_epoch + epr) < target_end_epoch
                    )
                    if need_next_round and prefetcher is not None:
                        prefetcher.start(
                            round_idx=current_round + 1,
                            custom_dir=c_dir,
                            cache_dir=k_dir,
                            max_cache_gb=max_cache_gb,
                            target_round_patches=target_round_patches,
                            seed=seed,
                            stop_file=stop_file,
                            budget_fraction=0.5,
                        )
            elif cache_dataset is not None:
                assert active_train_split is not None
                n_patches_now = len(active_train_split)
                cache_gb_now = cache_dataset.cache_bytes / (1024.0 ** 3)
            else:
                train_loader = static_train_loader
                n_patches_now = len(static_train_loader.dataset)
                cache_gb_now = 0.0

            current_epoch += 1
            epochs_in_round += 1
            lr_now = _apply_warmup_or_step_scheduler(optimizer, scheduler, current_epoch, base_lr=lr)

            net.train()
            batch_losses: List[float] = []
            stopped_mid_epoch = False

            for batch in train_loader:
                try:
                    xb, yb_qp, yb_sc = _unpack_batch_to_device(batch, dev)

                    if augment:
                        xb, yb_qp = _augment_batch_torch(xb, yb_qp, aug_rng)

                    optimizer.zero_grad(set_to_none=True)
                    with autocast_fn():
                        pred_qp, pred_sc = net(xb)
                        loss = _compute_oracle_perceptual_loss(xb, pred_qp, yb_qp, pred_sc, yb_sc, ce_fn)

                    if not torch.isfinite(loss):
                        print(
                            f"[WARN] Pérdida no finita ({float(loss.item())}) en época {current_epoch}; "
                            "omitiendo actualización de pesos/EMA en este lote.",
                            flush=True,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
                    scaler.step(optimizer)
                    scaler.update()

                    _update_ema(ema_model, net, decay=EMA_DECAY)
                    batch_losses.append(float(loss.item()))
                except RuntimeError as exc:
                    if use_cuda and "out of memory" in str(exc).lower():
                        optimizer.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        print(
                            f"[ERROR][VRAM] Memoria GPU insuficiente con batch_size={batch_size}. "
                            "Reduce Batch Size (ej. 32 o 16) e intenta de nuevo. "
                            "Mejor modelo ONNX y último checkpoint preservados intactos.",
                            flush=True,
                        )
                        raise
                    raise

                if stop_file is not None and stop_file.exists():
                    stopped_mid_epoch = True
                    break

            train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
            val_loss, val_acc, mean_dqp = _evaluate_loader_ema(ema_model, val_loader, dev, ce_fn, autocast_fn)
            epoch_losses.append(train_loss)

            prev_best = best_val_loss
            improved = bool(np.isfinite(val_loss) and val_loss < prev_best)
            significant_improvement = bool(
                np.isfinite(val_loss)
                and ((not np.isfinite(prev_best)) or (val_loss < (prev_best - min_delta)))
            )
            if improved:
                best_val_loss = val_loss

            if not stopped_mid_epoch:
                if significant_improvement:
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if improved:
                    overfit_streak = 0
                elif max_overfit_gap > 0.0 and np.isfinite(val_loss) and (val_loss - train_loss) > max_overfit_gap:
                    overfit_streak += 1
                else:
                    overfit_streak = 0

            early_stop_reason: Optional[str] = None
            if early_stop_enabled and not stopped_mid_epoch:
                if epochs_without_improvement >= patience_epochs:
                    early_stop_reason = (
                        f"Val(EMA) sin mejora >= {min_delta:.4f} durante "
                        f"{epochs_without_improvement} épocas ({patience_rounds} rondas) "
                        f"[Val(EMA): {val_loss:.4f}, Best: {best_val_loss:.4f}]."
                    )
                elif max_overfit_gap > 0.0 and overfit_streak >= overfit_patience_epochs:
                    gap_now = val_loss - train_loss
                    early_stop_reason = (
                        f"Sobreajuste detectado: brecha Val(EMA)-Train = {gap_now:.4f} > {max_overfit_gap:.4f} "
                        f"sostenida durante {overfit_streak} épocas (2 rondas) sin mejorar Best ({best_val_loss:.4f})."
                    )

            vram_mb = (
                float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
                if use_cuda
                else 0.0
            )
            if streaming_mode:
                cache_gb_now = _dir_size_bytes(cache_dir or DEFAULT_PATCH_CACHE_DIR) / (1024.0 ** 3)

            patience_suffix = (
                f" | Patience: {epochs_without_improvement}/{patience_epochs}"
                if early_stop_enabled
                else ""
            )
            print(
                f"[ROUND {current_round} | PATCHES {n_patches_now} | CACHE {cache_gb_now:.2f} GB] "
                f"[EPOCH {current_epoch}] Train: {train_loss:.4f} | Val(EMA): {val_loss:.4f} | "
                f"Best: {best_val_loss:.4f} | Mean dQP: {mean_dqp:+.3f} | "
                f"Acc: {val_acc:.1f}% | LR: {lr_now:.2e} | VRAM: {vram_mb:.0f} MB{patience_suffix}",
                flush=True,
            )

            # Rotate to next round after epochs_per_round in streaming mode
            next_round = current_round
            if streaming_mode and not stopped_mid_epoch and epochs_in_round >= epr:
                next_round = current_round + 1

            _save_checkpoint_atomic(
                checkpoint_path,
                net,
                ema_model,
                optimizer,
                scheduler,
                scaler,
                round_idx=next_round,
                epoch=current_epoch,
                best_val_loss=best_val_loss,
                save_pt=save_pt if (improved or not save_pt.is_file()) else None,
                epochs_without_improvement=epochs_without_improvement,
                overfit_streak=overfit_streak,
                early_stopped=early_stop_reason is not None,
                custom_samples_count=custom_samples_count,
            )

            if export_onnx is not None and (improved or not export_onnx.is_file()):
                _export_onnx_atomic(ema_model, export_onnx)
                print(f"[EXPORT] Updated EMA ONNX -> {export_onnx}", flush=True)

            if early_stop_reason is not None:
                if prefetcher is not None:
                    prefetcher.cancel_pending()
                print(
                    f"[EARLY STOP] {early_stop_reason} "
                    f"Checkpoint guardado -> {checkpoint_path}. "
                    f"Mejor modelo ONNX conservado intacto.",
                    flush=True,
                )
                break

            if stopped_mid_epoch:
                if prefetcher is not None:
                    prefetcher.cancel_pending()
                assert stop_file is not None
                stop_file.unlink(missing_ok=True)
                print(
                    f"[STOP] Graceful stop completed cleanly at round {current_round}, epoch {current_epoch}. "
                    f"Checkpoint saved -> {checkpoint_path}",
                    flush=True,
                )
                break

            if next_round != current_round:
                if train_dataset is not None:
                    train_dataset.close()
                if active_train_split is not None:
                    active_train_split.close()
                    active_train_split = None
                del train_loader, train_dataset
                train_loader = None
                train_dataset = None
                gc.collect()
                current_round = next_round
                epochs_in_round = 0
                if continuous_mode or current_epoch < target_end_epoch:
                    print(f"[ROUND {current_round}] Rotando caché de entrenamiento al siguiente bloque temporal...", flush=True)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if streaming_mode:
            if train_dataset is not None:
                train_dataset.close()
            if active_train_split is not None:
                active_train_split.close()
            if val_dataset is not None:
                val_dataset.close()
            if val_split is not None:
                val_split.close()
            del train_loader, train_dataset
        gc.collect()
        if use_cuda:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    return epoch_losses


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="IAV1-PerceptualNet v0.2 multi-round AV1-Oracle GPU trainer."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Total epochs to run (0 = continuous unlimited mode until stop file).",
    )
    parser.add_argument(
        "--epochs-per-round",
        type=int,
        default=8,
        help="Epochs trained per rotating train_round cache (default 8).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default 64).")
    parser.add_argument("--samples", type=int, default=24, help="Fallback synthetic frames if PyTorch unavailable.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device.",
    )
    parser.add_argument(
        "--custom-dir",
        default=str(DEFAULT_CUSTOM_DIR),
        help="custom_samples/ directory.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_PATCH_CACHE_DIR),
        help="Compact 10-bit memmap patch cache directory.",
    )
    parser.add_argument(
        "--max-cache-gb",
        type=float,
        default=4.0,
        help="Strict maximum total cache size (val_fixed + train_round) in GiB (default 4.0).",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force rebuild of val_fixed/ and train_round/ from custom_samples/.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from models/checkpoints/last_checkpoint.pt.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing checkpoint and round state and train from scratch.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="Rolling checkpoint path.",
    )
    parser.add_argument(
        "--stop-file",
        default=str(DEFAULT_STOP_FILE),
        help="Graceful stop flag file path.",
    )
    parser.add_argument(
        "--export-onnx",
        default=str(DEFAULT_MODELS_DIR / "iav1_perceptual_v02.onnx"),
        help="Output EMA ONNX file path.",
    )
    parser.add_argument(
        "--save-pt",
        default=str(DEFAULT_MODELS_DIR / "iav1_perceptual_v02.pt"),
        help="Output EMA PyTorch inference weights path.",
    )
    parser.add_argument(
        "--save-npz",
        default=str(DEFAULT_MODELS_DIR / "iav1_perceptual_v02.npz"),
        help="Output NumPy fallback weights path.",
    )
    parser.add_argument(
        "--early-stop-patience-rounds",
        type=int,
        default=6,
        help="Consecutive full rounds without Val(EMA) improvement >= min-delta before Early Stop (0 = disabled, default 6).",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.002,
        help="Minimum Val(EMA) improvement over best_val_loss to reset early stopping patience (default 0.002).",
    )
    parser.add_argument(
        "--overfit-gap",
        type=float,
        default=0.25,
        help="Maximum tolerated (Val(EMA) - Train) gap sustained for 2 rounds without best_val_loss improvement (default 0.25).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    try:
        import torch  # type: ignore[import-not-found] # noqa: F401

        losses = train_pytorch(
            epochs=args.epochs,
            epochs_per_round=max(1, int(args.epochs_per_round)),
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            save_pt=Path(args.save_pt),
            export_onnx=Path(args.export_onnx) if args.export_onnx else None,
            checkpoint_path=Path(args.checkpoint),
            resume=args.resume,
            reset=args.reset,
            stop_file=Path(args.stop_file) if args.stop_file else None,
            seed=args.seed,
            custom_dir=Path(args.custom_dir),
            cache_dir=Path(args.cache_dir),
            max_cache_gb=args.max_cache_gb,
            rebuild_cache=args.rebuild_cache,
            early_stop_patience_rounds=max(0, int(args.early_stop_patience_rounds)),
            early_stop_min_delta=max(0.0, float(args.early_stop_min_delta)),
            overfit_gap=float(args.overfit_gap),
        )
        final_loss = losses[-1] if losses else 0.0
        print(f"[PyTorch] Training session finished cleanly. Last train loss: {final_loss:.4f}", flush=True)
        return 0
    except ImportError:
        samples = _build_training_samples(
            num_samples=args.samples,
            custom_dir=Path(args.custom_dir),
        )
        _, losses = train_numpy_fallback(
            samples=samples,
            epochs=max(1, args.epochs),
            lr=max(args.lr, 0.01),
            save_npz=Path(args.save_npz),
        )
        print(
            f"[NumPy Fallback] PyTorch not installed; trained NumpyPerceptualNet. "
            f"Final loss: {losses[-1]:.4f}",
            flush=True,
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
