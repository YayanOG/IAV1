"""Continuous GPU training pipeline for IAV1-PerceptualNet (v0.2).

Features:
- Multi-format auto-dataset scanner for ``custom_samples/`` (``.mkv``, ``.mp4``,
  ``.mov``, ``.m2ts``, ``.ts``, ``.y4m``) with automatic SDR BT.709 / HDR10 PQ / HLG
  detection via ``ColorInspector``.
- Compact ``256x256`` (64x64-aligned) 10-bit patch cache in ``temp/patch_cache/``
  bounded by ``--max-cache-gb`` (default ``6.0`` GB) with ``--rebuild-cache`` and
  live data augmentation (90-degree rotations, H/V flips, exposure jitter).
- Perceptual multi-term loss:
  1. Dark-gradient anti-banding protection
  2. Fine contour / anime / text anti-ringing protection
  3. Rate-Budget Balance Loss (balances negative Delta-QP with positive Delta-QP
     on flat/defocused regions for equal-or-lower bitrate vs SVT-AV1)
  4. Auxiliary 4-class scene classification loss
- Infinite pause/resume on RTX 4050 (6 GB VRAM) using ``torch.amp`` FP16 mixed
  precision, 85/15 train/val split, ``--epochs 0`` continuous mode, ``--resume``,
  and graceful stop via ``--stop-file temp/STOP_TRAINING``.
"""

from __future__ import annotations

import argparse
import sys
import time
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
    PROJECT_ROOT,
    PatchCacheDataset,
    build_or_load_patch_cache,
)
from src.gpu_analyzer.analyzer import HybridPerceptualAnalyzer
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


@dataclass(frozen=True)
class PerceptualTrainingSample:
    """Single synthetic or custom training sample with teacher supervision."""

    channels_4d: np.ndarray       # (1, 4, H, W) float32
    sb_features: np.ndarray       # (R, C, 12) float32
    target_delta_qp: np.ndarray   # (R, C) float32
    scene_index: int              # 0..3


def _build_training_samples(
    num_samples: int,
    width: int = 384,
    height: int = 256,
    seed: int = 42,
    custom_dir: Optional[Path] = None,
) -> List[PerceptualTrainingSample]:
    """Generate on-the-fly 10-bit SDR & HDR10 PQ training pairs using the v0.1 teacher."""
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
    """Apply live geometric (90-deg rotations, H/V flips) & exposure augmentation."""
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

    # Mild exposure variation on perceptual luma & log-nits channels
    if float(rng.random()) < 0.7:
        gain = float(rng.uniform(0.90, 1.10))
        bias = float(rng.uniform(-0.025, 0.025))
        xb = xb.clone()
        xb[:, 0:1] = torch.clamp(xb[:, 0:1] * gain + bias, 0.0, 1.0)
        xb[:, 1:3] = torch.clamp(xb[:, 1:3] * gain, 0.0, 2.0)
        xb[:, 3:4] = torch.clamp(xb[:, 3:4] + (bias * 0.5), 0.0, 1.0)

    return xb, yb_qp


def _compute_perceptual_rate_budget_loss(
    xb: "torch.Tensor",
    pred_qp: "torch.Tensor",
    yb_qp: "torch.Tensor",
    pred_sc: "torch.Tensor",
    yb_sc: "torch.Tensor",
    ce_fn: "torch.nn.Module",
) -> "torch.Tensor":
    """Multi-term loss combining anti-banding, anti-ringing, Rate-Budget Balance, and scene CE."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    # Superblock (64x64) statistics aligned with pred_qp grid
    luma_mean = F.avg_pool2d(xb[:, 0:1], kernel_size=64, stride=64)
    luma_sq = F.avg_pool2d(xb[:, 0:1] ** 2, kernel_size=64, stride=64)
    luma_std = torch.sqrt(torch.clamp(luma_sq - luma_mean ** 2, min=1e-8))
    grad_mean = F.avg_pool2d(xb[:, 1:2], kernel_size=64, stride=64)
    grad_max = F.max_pool2d(xb[:, 1:2], kernel_size=64, stride=64)
    lap_max = F.max_pool2d(xb[:, 2:3], kernel_size=64, stride=64)

    # 1) Anti-banding protection on dark smooth gradients
    dark_grad = (luma_mean < 0.30) & (luma_std > 0.002) & (grad_max < 0.12)
    # 2) Anti-ringing protection on sharp anime contours and crisp text/UI
    ring_risk = (grad_max > 0.09) | (lap_max > 0.18)

    weights = torch.ones_like(pred_qp)
    weights = torch.where(dark_grad, weights * 2.2, weights)
    weights = torch.where(ring_risk, weights * 2.2, weights)
    loss_qp = torch.mean(weights * (pred_qp - yb_qp) ** 2)

    # 3) Rate-Budget Balance Loss:
    #    a) Enforce non-negative sample mean Delta-QP so negative QP offsets on
    #       important details are offset by positive QP offsets on flat/defocused blocks.
    #    b) Penalize negative Delta-QP on flat/low-detail blocks and encourage positive offset.
    flat_mask = ((luma_std < 0.015) & (grad_mean < 0.015)).to(pred_qp.dtype)
    sample_mean_qp = pred_qp.mean(dim=(1, 2, 3))
    loss_mean_balance = torch.mean(F.relu(-sample_mean_qp + 0.05)) + 0.15 * torch.mean(sample_mean_qp ** 2)
    loss_flat_push = torch.mean(flat_mask * F.relu(-pred_qp)) + 0.35 * torch.mean(
        flat_mask * F.relu(1.0 - pred_qp)
    )
    loss_rate_budget = 0.08 * loss_mean_balance + 0.06 * loss_flat_push

    # 4) Auxiliary 4-class scene classification loss
    loss_sc = ce_fn(pred_sc, yb_sc)

    return loss_qp + loss_rate_budget + 0.25 * loss_sc


def _export_onnx_atomic(net: IAV1PerceptualNet, export_onnx: Path) -> None:
    """Export ``IAV1PerceptualNet`` to ONNX atomically via a CPU clone."""
    import copy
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
    optimizer: Any,
    scaler: Any,
    epoch: int,
    best_val_loss: float,
    save_pt: Optional[Path] = None,
) -> None:
    """Atomically write training checkpoint (and optional inference ``.pt``)."""
    import torch  # type: ignore[import-not-found]

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = checkpoint_path.with_suffix(".pt.tmp")
    payload = {
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, tmp_ckpt)
    tmp_ckpt.replace(checkpoint_path)

    if save_pt is not None:
        save_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = save_pt.with_suffix(".pt.tmp")
        torch.save({"state_dict": net.state_dict(), "epoch": int(epoch), "best_val_loss": float(best_val_loss)}, tmp_pt)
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


def _evaluate_validation(
    net: IAV1PerceptualNet,
    x_val: "torch.Tensor",
    y_qp_val: "torch.Tensor",
    y_sc_val: "torch.Tensor",
    batch_size: int,
    dev: "torch.device",
    ce_fn: "torch.nn.Module",
    autocast_fn: Any,
) -> Tuple[float, float, float]:
    """Run validation pass and return ``(val_loss, val_acc_pct, mean_delta_qp)``."""
    import torch  # type: ignore[import-not-found]

    net.eval()
    n_val = int(x_val.shape[0])
    total_loss = 0.0
    total_correct = 0
    total_dqp = 0.0
    n_batches = 0

    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            xb = x_val[start : start + batch_size].to(dev, dtype=torch.float32)
            yb_qp = y_qp_val[start : start + batch_size].to(dev, dtype=torch.float32)
            yb_sc = y_sc_val[start : start + batch_size].to(dev)
            with autocast_fn():
                pred_qp, pred_sc = net(xb)
                loss = _compute_perceptual_rate_budget_loss(xb, pred_qp, yb_qp, pred_sc, yb_sc, ce_fn)
            total_loss += float(loss.item())
            total_correct += int((pred_sc.argmax(dim=1) == yb_sc).sum().item())
            total_dqp += float(pred_qp.mean().item())
            n_batches += 1

    val_loss = total_loss / max(1, n_batches)
    val_acc = 100.0 * float(total_correct) / max(1, n_val)
    mean_dqp = total_dqp / max(1, n_batches)
    return val_loss, val_acc, mean_dqp


def train_pytorch(
    samples: Optional[List[PerceptualTrainingSample]] = None,
    epochs: int = 5,
    batch_size: int = 32,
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
) -> List[float]:
    """Train ``IAV1PerceptualNet`` continuously with AMP, checkpointing, and graceful stop."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    use_cuda = (device in {"auto", "cuda"}) and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    if cache_dataset is not None:
        x_np = cache_dataset.channels.astype(np.float32)
        y_qp_np = cache_dataset.target_delta_qp[:, None, :, :].astype(np.float32)
        y_sc_np = cache_dataset.scene_indices.astype(np.int64)
    elif samples is not None:
        x_np = np.concatenate([s.channels_4d for s in samples], axis=0).astype(np.float32)
        y_qp_np = np.stack([s.target_delta_qp for s in samples], axis=0)[:, None, :, :].astype(np.float32)
        y_sc_np = np.array([s.scene_index for s in samples], dtype=np.int64)
    else:
        raise ValueError("Either samples or cache_dataset must be provided.")

    n_total = int(x_np.shape[0])
    if n_total == 0:
        raise ValueError("Empty dataset provided for training.")

    # Deterministic 85% train / 15% val split
    split_rng = np.random.default_rng(seed)
    perm_np = split_rng.permutation(n_total)
    if n_total >= 7:
        n_val = max(1, int(round(0.15 * n_total)))
        n_train = max(1, n_total - n_val)
        train_idx = perm_np[:n_train]
        val_idx = perm_np[n_train:]
    else:
        train_idx = perm_np
        val_idx = perm_np

    x_train = torch.from_numpy(x_np[train_idx])
    y_qp_train = torch.from_numpy(y_qp_np[train_idx])
    y_sc_train = torch.from_numpy(y_sc_np[train_idx])

    x_val = torch.from_numpy(x_np[val_idx])
    y_qp_val = torch.from_numpy(y_qp_np[val_idx])
    y_sc_val = torch.from_numpy(y_sc_np[val_idx])

    net = IAV1PerceptualNet().to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ce_fn = nn.CrossEntropyLoss()
    scaler, autocast_fn = _make_amp_objects(use_cuda)

    start_epoch = 0
    best_val_loss = float("inf")

    if reset and checkpoint_path.is_file():
        checkpoint_path.unlink(missing_ok=True)
        print("[TRAIN] Reset requested: cleared previous checkpoint.", flush=True)

    if resume and not reset and checkpoint_path.is_file():
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        net.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None and use_cuda:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception:
                pass
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(
            f"[RESUME] Loaded checkpoint at epoch {start_epoch} "
            f"(best val_loss: {best_val_loss:.4f}) on {dev}.",
            flush=True,
        )
    else:
        print(
            f"[TRAIN] Starting fresh on {dev} | Train: {len(x_train)} | Val: {len(x_val)} | "
            f"Batch: {batch_size} | AMP: {use_cuda}",
            flush=True,
        )

    # Clear stale stop file at startup only? No: if stop_file already exists before launch, respect or inform;
    # better: GUI clears stop_file before launch, CLI honors stop_file if created during training.
    aug_rng = np.random.default_rng(seed + start_epoch + 101)
    epoch_losses: List[float] = []
    n_train_samples = int(x_train.shape[0])
    continuous_mode = (epochs <= 0)
    target_end_epoch = start_epoch + epochs if not continuous_mode else 0
    current_epoch = start_epoch

    while continuous_mode or current_epoch < target_end_epoch:
        # Check stop file before starting next epoch
        if stop_file is not None and stop_file.exists():
            _save_checkpoint_atomic(checkpoint_path, net, optimizer, scaler, current_epoch, best_val_loss, save_pt)
            if export_onnx is not None and not export_onnx.is_file():
                _export_onnx_atomic(net, export_onnx)
            stop_file.unlink(missing_ok=True)
            print(f"[STOP] Graceful stop requested before epoch {current_epoch + 1}. Checkpoint saved.", flush=True)
            break

        current_epoch += 1
        net.train()
        perm = torch.randperm(n_train_samples)
        batch_losses: List[float] = []
        stopped_mid_epoch = False

        for start in range(0, n_train_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx].to(dev, dtype=torch.float32)
            yb_qp = y_qp_train[idx].to(dev, dtype=torch.float32)
            yb_sc = y_sc_train[idx].to(dev)

            if augment:
                xb, yb_qp = _augment_batch_torch(xb, yb_qp, aug_rng)

            optimizer.zero_grad(set_to_none=True)
            with autocast_fn():
                pred_qp, pred_sc = net(xb)
                loss = _compute_perceptual_rate_budget_loss(xb, pred_qp, yb_qp, pred_sc, yb_sc, ce_fn)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_losses.append(float(loss.item()))

            # Check graceful stop flag between batches
            if stop_file is not None and stop_file.exists():
                stopped_mid_epoch = True
                break

        train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
        val_loss, val_acc, mean_dqp = _evaluate_validation(
            net, x_val, y_qp_val, y_sc_val, batch_size, dev, ce_fn, autocast_fn
        )
        epoch_losses.append(train_loss)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss

        vram_mb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            if use_cuda
            else 0.0
        )

        print(
            f"[EPOCH {current_epoch}] Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
            f"Best: {best_val_loss:.4f} | Mean dQP: {mean_dqp:+.3f} | "
            f"Acc: {val_acc:.1f}% | VRAM: {vram_mb:.0f} MB",
            flush=True,
        )

        # Save rolling checkpoint every epoch
        _save_checkpoint_atomic(
            checkpoint_path,
            net,
            optimizer,
            scaler,
            current_epoch,
            best_val_loss,
            save_pt=save_pt if (improved or not save_pt.is_file()) else None,
        )

        if export_onnx is not None and (improved or not export_onnx.is_file()):
            _export_onnx_atomic(net, export_onnx)
            print(f"[EXPORT] Updated ONNX -> {export_onnx}", flush=True)

        if stopped_mid_epoch:
            assert stop_file is not None
            stop_file.unlink(missing_ok=True)
            print(
                f"[STOP] Graceful stop completed cleanly at epoch {current_epoch}. "
                f"Checkpoint saved -> {checkpoint_path}",
                flush=True,
            )
            break

    return epoch_losses


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="IAV1-PerceptualNet v0.2 continuous GPU trainer (Start/Stop + Auto-Cache)."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Number of epochs to run (0 = continuous unlimited mode until stop file).",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default 32).")
    parser.add_argument("--samples", type=int, default=24, help="Fallback synthetic frames if cache disabled.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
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
        help="Compact 256x256 patch cache directory.",
    )
    parser.add_argument(
        "--max-cache-gb",
        type=float,
        default=6.0,
        help="Maximum patch cache size in GiB (default 6.0).",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force rebuild of temp/patch_cache/ from custom_samples/.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from models/checkpoints/last_checkpoint.pt.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing checkpoint and train from scratch.",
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
        help="Output ONNX file path.",
    )
    parser.add_argument(
        "--save-pt",
        default=str(DEFAULT_MODELS_DIR / "iav1_perceptual_v02.pt"),
        help="Output PyTorch inference weights path.",
    )
    parser.add_argument(
        "--save-npz",
        default=str(DEFAULT_MODELS_DIR / "iav1_perceptual_v02.npz"),
        help="Output NumPy fallback weights path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    try:
        import torch  # type: ignore[import-not-found] # noqa: F401

        cache_ds = build_or_load_patch_cache(
            custom_dir=Path(args.custom_dir),
            cache_dir=Path(args.cache_dir),
            max_cache_gb=args.max_cache_gb,
            rebuild_cache=args.rebuild_cache,
            seed=args.seed,
        )

        losses = train_pytorch(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            save_pt=Path(args.save_pt),
            export_onnx=Path(args.export_onnx) if args.export_onnx else None,
            cache_dataset=cache_ds,
            checkpoint_path=Path(args.checkpoint),
            resume=args.resume,
            reset=args.reset,
            stop_file=Path(args.stop_file) if args.stop_file else None,
            seed=args.seed,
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
