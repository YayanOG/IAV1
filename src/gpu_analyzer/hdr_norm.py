"""HDR-aware transfer curves and perceptual luminance normalization.

Supports SDR (BT.709), HDR10 PQ (SMPTE ST 2084), and HLG (ARIB STD-B67)
on both NumPy arrays (CPU) and PyTorch tensors (CUDA/CPU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo, HDRFormat

# SMPTE ST 2084 (PQ) constants
PQ_M1: float = 2610.0 / 16384.0
PQ_M2: float = (2523.0 / 4096.0) * 128.0
PQ_C1: float = 3424.0 / 4096.0
PQ_C2: float = (2413.0 / 4096.0) * 32.0
PQ_C3: float = (2392.0 / 4096.0) * 32.0
PQ_MAX_NITS: float = 10000.0

# ARIB STD-B67 (HLG) constants
HLG_A: float = 0.17883277
HLG_B: float = 1.0 - 4.0 * HLG_A
HLG_C: float = 0.5 - HLG_A * float(np.log(4.0 * HLG_A))
PQ_1000_NITS_REF: float = float(
    np.power(
        (PQ_C1 + PQ_C2 * np.power(1000.0 / PQ_MAX_NITS, PQ_M1))
        / (1.0 + PQ_C3 * np.power(1000.0 / PQ_MAX_NITS, PQ_M1)),
        PQ_M2,
    )
)


@dataclass(frozen=True)
class NormalizedLuma:
    """Normalized perceptual and physical luminance representations of a frame."""

    signal_norm: np.ndarray     # Normalized non-linear code value in [0, 1]
    perceptual_luma: np.ndarray # Perceptually uniform lightness in [0, 1]
    nits: np.ndarray            # Estimated physical luminance in cd/m^2 (nits)


def normalize_code_values(
    luma: np.ndarray,
    bit_depth: int = 10,
    is_full_range: bool = False,
) -> np.ndarray:
    """Convert raw integer or float luma samples to normalized ``[0.0, 1.0]`` signal."""
    arr = np.asarray(luma, dtype=np.float32)
    if np.issubdtype(np.asarray(luma).dtype, np.floating) and float(np.max(arr)) <= 1.05:
        return np.clip(arr, 0.0, 1.0)

    if bit_depth <= 8:
        black, white, max_val = 16.0, 235.0, 255.0
    elif bit_depth == 10:
        black, white, max_val = 64.0, 940.0, 1023.0
    elif bit_depth == 12:
        black, white, max_val = 256.0, 3760.0, 4095.0
    else:
        max_val = float((1 << bit_depth) - 1)
        black, white = 0.0, max_val

    if is_full_range:
        norm = arr / max_val
    else:
        norm = (arr - black) / (white - black)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def pq_eotf_to_nits(pq_signal: np.ndarray) -> np.ndarray:
    """Apply SMPTE ST 2084 EOTF converting PQ code values ``[0, 1]`` to nits ``[0, 10000]``."""
    e = np.clip(np.asarray(pq_signal, dtype=np.float32), 0.0, 1.0)
    ep = np.power(e, 1.0 / PQ_M2, dtype=np.float32)
    num = np.maximum(ep - PQ_C1, 0.0)
    den = np.maximum(PQ_C2 - PQ_C3 * ep, 1e-7)
    linear = np.power(num / den, 1.0 / PQ_M1, dtype=np.float32)
    return np.clip(linear * PQ_MAX_NITS, 0.0, PQ_MAX_NITS).astype(np.float32)


def nits_to_pq_oetf(nits: np.ndarray) -> np.ndarray:
    """Apply inverse SMPTE ST 2084 (OETF) converting nits ``[0, 10000]`` to PQ ``[0, 1]``."""
    y = np.clip(np.asarray(nits, dtype=np.float32) / PQ_MAX_NITS, 0.0, 1.0)
    ym1 = np.power(y, PQ_M1, dtype=np.float32)
    num = PQ_C1 + PQ_C2 * ym1
    den = 1.0 + PQ_C3 * ym1
    return np.clip(np.power(num / den, PQ_M2, dtype=np.float32), 0.0, 1.0).astype(np.float32)


def hlg_inverse_oetf_to_nits(hlg_signal: np.ndarray, peak_nits: float = 1000.0) -> np.ndarray:
    """Apply ARIB STD-B67 inverse OETF + nominal display OOTF (gamma=1.2) to nits."""
    e = np.clip(np.asarray(hlg_signal, dtype=np.float32), 0.0, 1.0)
    scene_lin = np.where(
        e <= 0.5,
        (e * e) / 3.0,
        (np.exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0,
    ).astype(np.float32)
    # Apply BT.2100 nominal system gamma 1.2 for 1000-nit reference display
    display_lin = np.power(np.clip(scene_lin, 0.0, 1.0), 1.2, dtype=np.float32)
    return (display_lin * float(peak_nits)).astype(np.float32)


def sdr_bt709_to_nits(sdr_signal: np.ndarray, ref_white_nits: float = 100.0) -> np.ndarray:
    """Apply BT.1886 / BT.709 reference display EOTF (gamma 2.4) to nits."""
    e = np.clip(np.asarray(sdr_signal, dtype=np.float32), 0.0, 1.0)
    return (np.power(e, 2.4, dtype=np.float32) * float(ref_white_nits)).astype(np.float32)


def normalize_luma_hdr_aware(luma: np.ndarray, color_info: ColorInfo) -> NormalizedLuma:
    """Normalize a luma frame into HDR-aware perceptual lightness and physical nits.

    - For **PQ (HDR10)**: PQ code values are already designed around the Barten
      human contrast sensitivity curve, so ``perceptual_luma`` preserves PQ spacing
      while ``nits`` gives exact physical luminance via ST.2084 EOTF.
    - For **HLG**: Converts via ARIB STD-B67 inverse OETF + OOTF to nits, then maps
      into PQ-uniform perceptual space (scaled to 1000-nit display) for uniform
      shadow and gradient analysis.
    - For **SDR (BT.709)**: Uses BT.1886 display nits (0–100 nits) and preserves
      BT.709 gamma-encoded perceptual spacing.
    """
    sig = normalize_code_values(
        luma,
        bit_depth=color_info.bit_depth,
        is_full_range=color_info.is_full_range,
    )

    if color_info.is_pq:
        nits = pq_eotf_to_nits(sig)
        # Scale PQ so 1000 nits (~0.7518 PQ) spans high visibility while keeping [0,1]
        perceptual = sig
    elif color_info.is_hlg:
        nits = hlg_inverse_oetf_to_nits(sig, peak_nits=1000.0)
        # Re-encode to PQ perceptual domain normalized against 1000-nit reference
        perceptual = np.clip(nits_to_pq_oetf(nits) / max(PQ_1000_NITS_REF, 1e-6), 0.0, 1.0)
    else:
        nits = sdr_bt709_to_nits(sig, ref_white_nits=100.0)
        perceptual = sig

    return NormalizedLuma(signal_norm=sig, perceptual_luma=perceptual, nits=nits)


def normalize_luma_torch(
    luma_tensor: Any,
    color_info: ColorInfo,
) -> Tuple[Any, Any]:
    """PyTorch (CUDA/CPU) fast HDR-aware normalization returning ``(perceptual, nits)``."""
    import torch  # type: ignore[import-not-found]

    is_float_input = bool(luma_tensor.is_floating_point())
    t = luma_tensor.to(dtype=torch.float32)
    if (not is_float_input) or (float(t.max().item()) > 1.05):
        if color_info.bit_depth <= 8:
            black, white, max_val = 16.0, 235.0, 255.0
        elif color_info.bit_depth == 10:
            black, white, max_val = 64.0, 940.0, 1023.0
        elif color_info.bit_depth == 12:
            black, white, max_val = 256.0, 3760.0, 4095.0
        else:
            max_val = float((1 << color_info.bit_depth) - 1)
            black, white = 0.0, max_val
        if color_info.is_full_range:
            sig = torch.clamp(t / max_val, 0.0, 1.0)
        else:
            sig = torch.clamp((t - black) / (white - black), 0.0, 1.0)
    else:
        sig = torch.clamp(t, 0.0, 1.0)

    if color_info.is_pq:
        ep = torch.pow(sig, 1.0 / PQ_M2)
        num = torch.clamp(ep - PQ_C1, min=0.0)
        den = torch.clamp(PQ_C2 - PQ_C3 * ep, min=1e-7)
        nits = torch.clamp(torch.pow(num / den, 1.0 / PQ_M1) * PQ_MAX_NITS, 0.0, PQ_MAX_NITS)
        return sig, nits

    if color_info.is_hlg:
        scene_lin = torch.where(
            sig <= 0.5,
            (sig * sig) / 3.0,
            (torch.exp((sig - HLG_C) / HLG_A) + HLG_B) / 12.0,
        )
        nits = torch.pow(torch.clamp(scene_lin, 0.0, 1.0), 1.2) * 1000.0
        y = torch.clamp(nits / PQ_MAX_NITS, 0.0, 1.0)
        ym1 = torch.pow(y, PQ_M1)
        pq = torch.pow((PQ_C1 + PQ_C2 * ym1) / (1.0 + PQ_C3 * ym1), PQ_M2)
        perceptual = torch.clamp(pq / max(PQ_1000_NITS_REF, 1e-6), 0.0, 1.0)
        return perceptual, nits

    nits = torch.pow(sig, 2.4) * 100.0
    return sig, nits


_LOG1P_10000: float = float(math.log1p(10000.0))
_LUT_BITDEPTH_NUMPY: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
_LUT_10BIT_NUMPY: Tuple[np.ndarray, np.ndarray] | None = None
_LUT_BITDEPTH_TORCH_CACHE: Dict[Tuple[str, int], Tuple[Any, Any]] = {}


def _get_perceptual_luts_numpy(bit_depth: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact (6, 2^B) LUTs for (perceptual_luma, nits_log) via ``normalize_luma_hdr_aware``.

    Supports 8-bit (256), 10-bit (1024), and 12-bit (4096) integer luma codes.
    Row index = ``hdr_kind * 2 + is_full_range`` where ``hdr_kind`` in ``{0=SDR, 1=PQ, 2=HLG}``.
    Guarantees bit-exact parity with ``build_perceptual_input_channels`` (NumPy / ONNX inference).
    """
    bd = int(bit_depth)
    cached = _LUT_BITDEPTH_NUMPY.get(bd)
    if cached is not None:
        return cached

    n_codes = 1 << bd
    pix_fmt = "yuv420p" if bd <= 8 else (f"yuv420p{bd}le")
    codes = np.arange(n_codes, dtype=np.uint16 if bd > 8 else np.uint8)
    lut_perc = np.empty((6, n_codes), dtype=np.float32)
    lut_nits_log = np.empty((6, n_codes), dtype=np.float32)

    specs = [
        (0, False, ColorInfo("bt709", "bt709", "bt709", "tv", bd, pix_fmt, HDRFormat.SDR)),
        (0, True, ColorInfo("bt709", "bt709", "bt709", "pc", bd, pix_fmt, HDRFormat.SDR)),
        (1, False, ColorInfo("bt2020", "smpte2084", "bt2020nc", "tv", bd, pix_fmt, HDRFormat.HDR10)),
        (1, True, ColorInfo("bt2020", "smpte2084", "bt2020nc", "pc", bd, pix_fmt, HDRFormat.HDR10)),
        (2, False, ColorInfo("bt2020", "arib-std-b67", "bt2020nc", "tv", bd, pix_fmt, HDRFormat.HLG)),
        (2, True, ColorInfo("bt2020", "arib-std-b67", "bt2020nc", "pc", bd, pix_fmt, HDRFormat.HLG)),
    ]
    for hdr_kind, is_full, cinfo in specs:
        row = hdr_kind * 2 + (1 if is_full else 0)
        norm = normalize_luma_hdr_aware(codes, cinfo)
        lut_perc[row] = norm.perceptual_luma.astype(np.float32)
        lut_nits_log[row] = (np.log1p(np.maximum(norm.nits, 0.0)) / np.log1p(10000.0)).astype(np.float32)

    result = (lut_perc, lut_nits_log)
    _LUT_BITDEPTH_NUMPY[bd] = result
    if bd == 10:
        global _LUT_10BIT_NUMPY
        _LUT_10BIT_NUMPY = result
    return result


def _get_10bit_perceptual_luts_numpy() -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact (6, 1024) LUTs for (perceptual_luma, nits_log) via ``normalize_luma_hdr_aware``."""
    return _get_perceptual_luts_numpy(10)


def color_info_lut_row(color_info: ColorInfo) -> int:
    """Return LUT row index ``0..5`` matching ``color_info`` (SDR/PQ/HLG × limited/full)."""
    if color_info.is_pq:
        hdr_kind = 1
    elif color_info.is_hlg:
        hdr_kind = 2
    else:
        hdr_kind = 0
    return hdr_kind * 2 + (1 if color_info.is_full_range else 0)


def build_perceptual_input_channels_batch_torch(
    y_batch: Any,
    hdr_kinds: Any,
    is_full_range: Any,
    bit_depth: int = 10,
) -> Any:
    """Vectorized GPU/CPU batch builder for 4-channel perceptual input ``(B, 4, H, W)`` float32.

    Uses an L1-resident exact LUT derived directly from ``normalize_luma_hdr_aware``
    so SDR BT.709 (0), HDR10 PQ (1), and HLG (2) in limited/full range achieve ``< 1e-6``
    (bit-exact on luma & log-nits) parity with ``build_perceptual_input_channels`` / ONNX
    inference with zero CPU-GPU synchronization.
    """
    import torch  # type: ignore[import-not-found]

    bd = int(bit_depth)
    max_code = (1 << bd) - 1
    dev = y_batch.device
    cache_key = (str(dev), bd)
    cached = _LUT_BITDEPTH_TORCH_CACHE.get(cache_key)
    if cached is None:
        lp_np, ln_np = _get_perceptual_luts_numpy(bd)
        cached = (
            torch.from_numpy(lp_np).to(device=dev, dtype=torch.float32),
            torch.from_numpy(ln_np).to(device=dev, dtype=torch.float32),
        )
        _LUT_BITDEPTH_TORCH_CACHE[cache_key] = cached
    lut_perc, lut_nits_log = cached

    mode = (hdr_kinds.to(dtype=torch.long) * 2 + is_full_range.to(dtype=torch.long)).clamp_(0, 5)
    y_idx = y_batch.to(dtype=torch.long).clamp_(0, max_code)
    mode_3d = mode.view(-1, 1, 1)

    perceptual = lut_perc[mode_3d, y_idx]
    nits_log = lut_nits_log[mode_3d, y_idx]

    gx = torch.zeros_like(perceptual)
    gy = torch.zeros_like(perceptual)
    gx[:, :, 1:-1] = 0.5 * (perceptual[:, :, 2:] - perceptual[:, :, :-2])
    gy[:, 1:-1, :] = 0.5 * (perceptual[:, 2:, :] - perceptual[:, :-2, :])
    grad_mag = torch.sqrt(gx * gx + gy * gy)

    lap = torch.zeros_like(perceptual)
    lap[:, 1:-1, 1:-1] = torch.abs(
        perceptual[:, :-2, 1:-1]
        + perceptual[:, 2:, 1:-1]
        + perceptual[:, 1:-1, :-2]
        + perceptual[:, 1:-1, 2:]
        - 4.0 * perceptual[:, 1:-1, 1:-1]
    )

    h, w = int(perceptual.shape[1]), int(perceptual.shape[2])
    if h >= 3 and w >= 3:
        grad_mag[:, 0, :] = grad_mag[:, 1, :]
        grad_mag[:, -1, :] = grad_mag[:, -2, :]
        grad_mag[:, :, 0] = grad_mag[:, :, 1]
        grad_mag[:, :, -1] = grad_mag[:, :, -2]

        lap[:, 0, :] = lap[:, 1, :]
        lap[:, -1, :] = lap[:, -2, :]
        lap[:, :, 0] = lap[:, :, 1]
        lap[:, :, -1] = lap[:, :, -2]

    return torch.stack([perceptual, grad_mag, lap, nits_log], dim=1)


def build_perceptual_input_channels_uniform_torch(
    y_batch: Any,
    lut_row: int,
    bit_depth: int = 10,
    out: Any = None,
    input_8bit_to_10bit: bool = False,
) -> Any:
    """Zero-stack GPU/CPU batch builder for uniform colorimetry streams ``(B, 4, H, W)``.

    Writes directly into a single contiguous ``(B, 4, H, W)`` float32 buffer using
    ``int32`` LUT indexing (half the memory bandwidth of ``int64``) and in-place
    gradient/Laplacian kernels while maintaining exact ``max_diff = 0`` parity with
    ``build_perceptual_input_channels_batch_torch``.

    When ``input_8bit_to_10bit=True`` (for 8-bit sources upgraded to 10-bit via
    FFmpeg's exact ``y10 = y8 << 2``), indexes directly via a 256-entry slice
    ``lut_10bit[row, 0::4]`` for bit-exact ``max_diff = 0`` parity at half PCIe bandwidth.
    """
    import torch  # type: ignore[import-not-found]

    bd = int(bit_depth)
    row = max(0, min(5, int(lut_row)))
    dev = y_batch.device
    cache_key = (str(dev), bd)
    cached = _LUT_BITDEPTH_TORCH_CACHE.get(cache_key)
    if cached is None:
        lp_np, ln_np = _get_perceptual_luts_numpy(bd)
        cached = (
            torch.from_numpy(lp_np).to(device=dev, dtype=torch.float32),
            torch.from_numpy(ln_np).to(device=dev, dtype=torch.float32),
        )
        _LUT_BITDEPTH_TORCH_CACHE[cache_key] = cached
    lut_perc, lut_nits_log = cached

    b, h, w = int(y_batch.shape[0]), int(y_batch.shape[1]), int(y_batch.shape[2])
    if out is None or tuple(out.shape) != (b, 4, h, w) or out.device != dev or out.dtype != torch.float32:
        out = torch.empty((b, 4, h, w), dtype=torch.float32, device=dev)

    if input_8bit_to_10bit and bd == 10:
        # Exact FFmpeg yuv420p -> yuv420p10le mapping: y10 = y8 << 2 (indices 0, 4, 8, ..., 1020)
        y_flat = y_batch.to(dtype=torch.int32).clamp_(0, 255).reshape(-1)
        lut_p_row = lut_perc[row, 0::4].contiguous()
        lut_n_row = lut_nits_log[row, 0::4].contiguous()
    else:
        max_code = (1 << bd) - 1
        y_flat = y_batch.to(dtype=torch.int32).clamp_(0, max_code).reshape(-1)
        lut_p_row = lut_perc[row]
        lut_n_row = lut_nits_log[row]

    p = out[:, 0]
    grad = out[:, 1]
    lap = out[:, 2]
    nits_log = out[:, 3]

    torch.index_select(lut_p_row, 0, y_flat, out=p.reshape(-1))
    torch.index_select(lut_n_row, 0, y_flat, out=nits_log.reshape(-1))

    # Central-difference gradient magnitude directly in out[:, 1]
    grad.zero_()
    gx = 0.5 * (p[:, :, 2:] - p[:, :, :-2])
    grad[:, :, 1:-1].copy_(gx).mul_(gx)
    gy = 0.5 * (p[:, 2:, :] - p[:, :-2, :])
    grad[:, 1:-1, :].addcmul_(gy, gy)
    grad.sqrt_()

    # Absolute 4-neighbor Laplacian directly in out[:, 2]
    lap.zero_()
    lap_inner = lap[:, 1:-1, 1:-1]
    torch.add(p[:, :-2, 1:-1], p[:, 2:, 1:-1], out=lap_inner)
    lap_inner.add_(p[:, 1:-1, :-2])
    lap_inner.add_(p[:, 1:-1, 2:])
    lap_inner.add_(p[:, 1:-1, 1:-1], alpha=-4.0)
    lap_inner.abs_()

    if h >= 3 and w >= 3:
        grad[:, 0, :] = grad[:, 1, :]
        grad[:, -1, :] = grad[:, -2, :]
        grad[:, :, 0] = grad[:, :, 1]
        grad[:, :, -1] = grad[:, :, -2]

        lap[:, 0, :] = lap[:, 1, :]
        lap[:, -1, :] = lap[:, -2, :]
        lap[:, :, 0] = lap[:, :, 1]
        lap[:, :, -1] = lap[:, :, -2]

    return out
