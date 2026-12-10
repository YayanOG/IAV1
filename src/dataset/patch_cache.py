"""Codec-in-the-Loop AV1 Oracle & Streaming 10-bit Memmap Patch Cache for IAV1 v0.2.

Provides:
- Real AV1 distortion oracle (``bin/ffmpeg.exe -c:v libsvtav1 -preset 9 -crf 38``
  in ``yuv420p10le`` with ``keyint=1:aq-mode=0``) computing per-64x64 superblock
  ``Delta-QP`` targets from genuine AV1 shadow banding, edge ringing/sharpness loss,
  local structural (SSIM) error, and chroma error under SDR BT.709 / HDR10 PQ / HLG.
- Strict 85% / 15% temporal train/val split per media file (zero data leakage):
  - ``temp/patch_cache/val_fixed/``: immutable fixed validation set from the last 15%.
  - ``temp/patch_cache/train_round/``: rotating training round from the first 85%
    using deterministic Golden-Ratio timestamp rotation.
- Compact exact 10-bit ``uint16`` YUV420p10le ``.npy`` storage opened via
  ``np.load(..., mmap_mode='r')`` with strict ``--max-cache-gb`` disk budget guard
  and graceful ``--stop-file`` checks inside FFmpeg/AV1 extraction loops.
"""

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo, inspect_media
from src.dataset.auto_dataset import DEFAULT_CUSTOM_DIR, _synthesize_torture_frame_10bit
from src.encoder.binary_resolver import resolve_executable
from src.gpu_analyzer.analyzer import HybridPerceptualAnalyzer, _gradients_numpy
from src.gpu_analyzer.base import SceneType
from src.gpu_analyzer.hdr_norm import normalize_luma_hdr_aware
from src.gpu_analyzer.neural_model import SCENE_LABELS, build_perceptual_input_channels
from src.gpu_analyzer.scene_classifier import (
    classify_scene_from_features,
    extract_scene_features_numpy,
)
from src.profiles.loader import load_profile

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PATCH_CACHE_DIR = PROJECT_ROOT / "temp" / "patch_cache"
SUPPORTED_CUSTOM_EXTENSIONS: Tuple[str, ...] = (".mkv", ".mp4", ".mov", ".m2ts", ".ts", ".y4m")

PATCH_SIZE = 256
CHROMA_SIZE = PATCH_SIZE // 2  # 128
PACKED_YUV_ROWS = PATCH_SIZE + CHROMA_SIZE  # 384 (256 Y + 64 U + 64 V rows of width 256)
BLOCK_SIZE = 64
PATCH_BLOCKS = PATCH_SIZE // BLOCK_SIZE  # 4x4 superblocks per 256x256 patch
SCENE_TO_IDX: Dict[SceneType, int] = {sc: idx for idx, sc in enumerate(SCENE_LABELS)}

# Exact disk footprint per uint16 YUV420p10le patch + metadata (~192.1 KiB)
BYTES_PER_PATCH_EST: int = (PACKED_YUV_ROWS * PATCH_SIZE * 2) + (PATCH_BLOCKS * PATCH_BLOCKS * 4) + 16
GOLDEN_RATIO_CONJ: float = 0.6180339887498949
ORACLE_MIN_DQP: float = -8.0
ORACLE_MAX_DQP: float = 6.0


@dataclass(frozen=True)
class CustomMediaSummary:
    """Colorimetry and metadata summary for one discovered file in ``custom_samples/``."""

    path: Path
    color_label: str  # "SDR BT.709", "HDR10 PQ", or "HLG"
    hdr_format: str
    width: int
    height: int
    duration_sec: float
    fps: float
    is_full_range: bool = False


class MemmapPatchSplit:
    """Memory-mapped view over a compact 10-bit ``uint16`` ``.npy`` patch split."""

    def __init__(
        self,
        split_dir: Path,
        round_idx: int,
        media_summaries: Tuple[CustomMediaSummary, ...],
        cache_bytes: int,
        reused_cache: bool,
        oracle_patches: int,
        stopped_early: bool = False,
        empty_stopped: bool = False,
    ) -> None:
        self.split_dir = split_dir
        self.round_idx = int(round_idx)
        self.media_summaries = media_summaries
        self.cache_bytes = int(cache_bytes)
        self.reused_cache = bool(reused_cache)
        self.oracle_patches = int(oracle_patches)
        self.stopped_early = bool(stopped_early)

        if empty_stopped:
            self.yuv = None  # type: ignore[assignment]
            self.target_delta_qp = None  # type: ignore[assignment]
            self.scene_indices = None  # type: ignore[assignment]
            self.hdr_kinds = None  # type: ignore[assignment]
            self.is_full_range = None  # type: ignore[assignment]
            self.oracle_mask = None
            self._num_patches = 0
            return

        self.yuv: np.ndarray = np.load(split_dir / "yuv.npy", mmap_mode="r")
        self.target_delta_qp: np.ndarray = np.load(split_dir / "target_qp.npy", mmap_mode="r")
        self.scene_indices: np.ndarray = np.load(split_dir / "scene_idx.npy", mmap_mode="r")
        self.hdr_kinds: np.ndarray = np.load(split_dir / "hdr_kind.npy", mmap_mode="r")
        self.is_full_range: np.ndarray = np.load(split_dir / "is_full_range.npy", mmap_mode="r")
        oracle_mask_path = split_dir / "oracle_mask.npy"
        self.oracle_mask: Optional[np.ndarray] = (
            np.load(oracle_mask_path, mmap_mode="r") if oracle_mask_path.is_file() else None
        )
        self._num_patches: int = int(self.yuv.shape[0])

    def __len__(self) -> int:
        return self._num_patches

    def close(self) -> None:
        """Close underlying mmap file descriptors and release array references (required on Windows)."""
        for attr in (
            "yuv",
            "target_delta_qp",
            "scene_indices",
            "hdr_kinds",
            "is_full_range",
            "oracle_mask",
        ):
            arr = getattr(self, attr, None)
            if arr is not None:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
                setattr(self, attr, None)


@dataclass(frozen=True)
class PatchCacheDataset:
    """Backward-compatible wrapper combining ``val_fixed`` and current ``train_round``."""

    train_split: MemmapPatchSplit
    val_split: MemmapPatchSplit
    cache_bytes: int
    reused_cache: bool

    @property
    def media_summaries(self) -> Tuple[CustomMediaSummary, ...]:
        return self.train_split.media_summaries or self.val_split.media_summaries

    def close(self) -> None:
        self.train_split.close()
        self.val_split.close()


def discover_custom_media(custom_dir: Path = DEFAULT_CUSTOM_DIR) -> List[Path]:
    """Return sorted media files in ``custom_dir`` matching supported training formats."""
    custom_dir.mkdir(parents=True, exist_ok=True)
    ext_set = set(SUPPORTED_CUSTOM_EXTENSIONS)
    return sorted(
        p
        for p in custom_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in ext_set
    )


def classify_color_label(color: ColorInfo) -> Tuple[str, int]:
    """Return human-readable colorimetry label and integer code (0=SDR, 1=PQ, 2=HLG)."""
    if color.is_hlg:
        return ("HLG", 2)
    if color.is_pq:
        return ("HDR10 PQ", 1)
    return ("SDR BT.709", 0)


def color_info_from_meta(hdr_kind: int, is_full_range: bool = False) -> ColorInfo:
    """Reconstruct exact 10-bit ``ColorInfo`` from stored ``hdr_kind`` and range flag."""
    c_range = "pc" if is_full_range else "tv"
    if int(hdr_kind) == 2:
        return ColorInfo("bt2020", "arib-std-b67", "bt2020nc", c_range, 10, "yuv420p10le", HDRFormat.HLG)
    if int(hdr_kind) == 1:
        return ColorInfo("bt2020", "smpte2084", "bt2020nc", c_range, 10, "yuv420p10le", HDRFormat.HDR10)
    return ColorInfo("bt709", "bt709", "bt709", c_range, 10, "yuv420p10le", HDRFormat.SDR)


def pack_yuv420p10_patch(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pack ``Y(256,256)``, ``U(128,128)``, ``V(128,128)`` uint16 into ``(384, 256)`` uint16."""
    packed = np.empty((PACKED_YUV_ROWS, PATCH_SIZE), dtype=np.uint16)
    packed[:PATCH_SIZE, :] = y
    packed[PATCH_SIZE : PATCH_SIZE + 64, :] = u.reshape(64, PATCH_SIZE)
    packed[PATCH_SIZE + 64 :, :] = v.reshape(64, PATCH_SIZE)
    return packed


def unpack_yuv420p10_patch(packed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack ``(384, 256)`` uint16 into ``(Y(256,256), U(128,128), V(128,128))`` views."""
    y = packed[:PATCH_SIZE, :]
    u = packed[PATCH_SIZE : PATCH_SIZE + 64, :].reshape(CHROMA_SIZE, CHROMA_SIZE)
    v = packed[PATCH_SIZE + 64 :, :].reshape(CHROMA_SIZE, CHROMA_SIZE)
    return y, u, v


def compute_temporal_split_bounds(duration_sec: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return strict non-overlapping ``((train_start, train_end), (val_start, val_end))``.

    First 85% of duration is reserved exclusively for rotating training rounds;
    last 15% is reserved exclusively for ``val_fixed`` (zero temporal data leakage).
    """
    dur = max(0.5, float(duration_sec))
    split_point = dur * 0.85
    return (0.0, split_point), (split_point, dur)


def sample_round_timestamps(
    start_sec: float,
    end_sec: float,
    n_windows: int,
    round_idx: int,
    clip_seed: int,
    window_sec: float = 1.5,
) -> List[float]:
    """Sample deterministic quasi-random (Golden Ratio) timestamps rotating across rounds."""
    if n_windows <= 0:
        return []
    span = max(0.0, float(end_sec) - float(start_sec))
    usable = max(0.0, span - min(window_sec, span * 0.25))
    if usable <= 1e-3:
        return [float(start_sec)]

    base_offset = ((int(clip_seed) & 0xFFFF) / 65536.0)
    base_idx = int(round_idx) * int(n_windows)
    ts: List[float] = []
    for k in range(int(n_windows)):
        u = (base_offset + (base_idx + k + 1) * GOLDEN_RATIO_CONJ) % 1.0
        ts.append(float(start_sec) + u * usable)
    return sorted(ts)


def _estimate_y4m_duration(path: Path, info: VideoStreamInfo) -> float:
    if info.duration_sec > 0.0:
        return info.duration_sec
    if info.nb_frames > 0 and info.fps > 0.0:
        return float(info.nb_frames) / float(info.fps)
    try:
        file_size = path.stat().st_size
        cw = (info.width + 1) // 2
        ch = (info.height + 1) // 2
        bps = 2 if info.color.bit_depth > 8 else 1
        frame_bytes = max(1, (info.width * info.height + 2 * cw * ch) * bps + 6)
        est_frames = max(1, file_size // frame_bytes)
        return float(est_frames) / max(info.fps, 1.0)
    except OSError:
        return 10.0


def _stop_requested(
    stop_file: Optional[Path],
    cancel_event: Optional[threading.Event] = None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return True
    return stop_file is not None and stop_file.exists()


def _default_parallel_workers() -> int:
    """Balanced worker count for FFmpeg/SVT-AV1 without thrashing CPU/RAM."""
    cpu = os.cpu_count() or 4
    return max(2, min(4, cpu // 4))


def get_train_round_slot_name(round_idx: int) -> str:
    """Return alternating double-buffer slot directory name (``train_round_a`` / ``train_round_b``)."""
    return "train_round_a" if (int(round_idx) % 2) == 0 else "train_round_b"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _decode_window_yuv420p10le_planes(
    video_path: Path,
    ffmpeg_bin: Path,
    width: int,
    height: int,
    start_sec: float,
    max_frames: int = 3,
    window_sec: float = 1.5,
    threads: int = 2,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode a tiny burst of 10-bit ``(Y, U, V)`` planes via FFmpeg pipe without disk writes.

    Uses fast input seeking (``-ss`` before ``-i``) and deterministic frame selection
    (``eq(n,0)+eq(n,2)+eq(n,4)``) so FFmpeg decodes only ~5 frames instead of scanning
    the entire window for a scene cut, while preserving exact 10-bit ``yuv420p10le`` planes.
    """
    if width < PATCH_SIZE or height < PATCH_SIZE:
        return []

    cw = (width + 1) // 2
    ch = (height + 1) // 2
    y_elems = width * height
    uv_elems = cw * ch
    frame_bytes = (y_elems + 2 * uv_elems) * 2
    dec_threads = str(max(1, int(threads)))

    vf_select = "select='eq(n,0)+eq(n,2)+eq(n,4)'"
    cmd = [
        str(ffmpeg_bin),
        "-hide_banner",
        "-v",
        "error",
        "-threads",
        dec_threads,
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{max(0.4, window_sec):.2f}",
        "-i",
        str(video_path),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        vf_select,
        "-vsync",
        "vfr",
        "-frames:v",
        str(max_frames),
        "-pix_fmt",
        "yuv420p10le",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(cmd, capture_output=True, timeout=90, creationflags=creationflags)
    if proc.returncode != 0 or not proc.stdout:
        cmd_simple = [
            str(ffmpeg_bin),
            "-hide_banner",
            "-v",
            "error",
            "-threads",
            dec_threads,
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(video_path),
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            str(min(2, max_frames)),
            "-pix_fmt",
            "yuv420p10le",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        proc = subprocess.run(cmd_simple, capture_output=True, timeout=90, creationflags=creationflags)
        if proc.returncode != 0 or not proc.stdout:
            return []

    raw = proc.stdout
    n_decoded = len(raw) // frame_bytes
    planes: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    y_bytes = y_elems * 2
    uv_bytes = uv_elems * 2
    for idx in range(n_decoded):
        offset = idx * frame_bytes
        y_arr = np.frombuffer(raw, dtype="<u2", count=y_elems, offset=offset).reshape(height, width).copy()
        u_off = offset + y_bytes
        u_arr = np.frombuffer(raw, dtype="<u2", count=uv_elems, offset=u_off).reshape(ch, cw).copy()
        v_off = u_off + uv_bytes
        v_arr = np.frombuffer(raw, dtype="<u2", count=uv_elems, offset=v_off).reshape(ch, cw).copy()
        planes.append((y_arr, u_arr, v_arr))
    return planes


def _select_diverse_patch_coords_from_maps(
    p_luma: np.ndarray,
    grad: np.ndarray,
    lap: np.ndarray,
    max_patches: int,
    rng: np.random.Generator,
    scale: int = 1,
    orig_h: Optional[int] = None,
    orig_w: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Select diverse 64x64-aligned ``256x256`` crops balancing dark/gradient, edges/text, flat, random."""
    h_map, w_map = p_luma.shape
    patch_map = PATCH_SIZE // scale
    blk_map = BLOCK_SIZE // scale
    full_h = orig_h if orig_h is not None else h_map * scale
    full_w = orig_w if orig_w is not None else w_map * scale

    max_row_blk = min((h_map - patch_map) // blk_map, (full_h - PATCH_SIZE) // BLOCK_SIZE)
    max_col_blk = min((w_map - patch_map) // blk_map, (full_w - PATCH_SIZE) // BLOCK_SIZE)
    if max_row_blk < 0 or max_col_blk < 0:
        return []

    candidates: List[Tuple[int, int, float, float, float]] = []
    step_r = max(1, (max_row_blk + 1) // 6)
    step_c = max(1, (max_col_blk + 1) // 6)
    sub = 2 if patch_map >= 256 else 1
    for rb in range(0, max_row_blk + 1, step_r):
        ym = rb * blk_map
        y0 = rb * BLOCK_SIZE
        for cb in range(0, max_col_blk + 1, step_c):
            xm = cb * blk_map
            x0 = cb * BLOCK_SIZE
            pl = p_luma[ym : ym + patch_map : sub, xm : xm + patch_map : sub]
            gr = grad[ym : ym + patch_map : sub, xm : xm + patch_map : sub]
            lp = lap[ym : ym + patch_map : sub, xm : xm + patch_map : sub]
            mean_l = float(np.mean(pl))
            std_l = float(np.std(pl))
            edge_score = float(np.percentile(gr, 95) + 1.5 * np.mean(lp > 0.14))
            dark_grad_score = (1.0 - min(mean_l / 0.35, 1.0)) * min(std_l * 25.0, 1.0)
            flat_score = 1.0 / (1.0 + std_l * 100.0 + float(np.mean(gr)) * 100.0)
            candidates.append((y0, x0, dark_grad_score, edge_score, flat_score))

    if not candidates:
        return [(0, 0)]

    chosen: List[Tuple[int, int]] = []
    for key_idx in (2, 3, 4):
        best = max(candidates, key=lambda c: c[key_idx])
        coord = (best[0], best[1])
        if coord not in chosen:
            chosen.append(coord)

    perm = rng.permutation(len(candidates))
    for idx in perm:
        if len(chosen) >= max_patches:
            break
        coord = (candidates[int(idx)][0], candidates[int(idx)][1])
        if coord not in chosen:
            chosen.append(coord)

    return chosen[:max_patches]


def _select_diverse_patch_coords(
    channels_4d: np.ndarray,
    max_patches: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """Select 4-6 64x64-aligned ``256x256`` crops balancing dark/gradient, edges/text, flat, random."""
    return _select_diverse_patch_coords_from_maps(
        p_luma=channels_4d[0, 0],
        grad=channels_4d[0, 1],
        lap=channels_4d[0, 2],
        max_patches=max_patches,
        rng=rng,
        scale=1,
    )


def _run_av1_roundtrip_10bit(
    y_batch: np.ndarray,
    u_batch: np.ndarray,
    v_batch: np.ndarray,
    ffmpeg_bin: Path,
    preset: int = 9,
    crf: int = 38,
    lp: int = 2,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run real 10-bit SVT-AV1 encode + decode roundtrip on ``(N, 256, 256)`` YUV420p10le patches.

    Uses ``-c:v libsvtav1 -preset 9 -crf 38 -svtav1-params keyint=1:aq-mode=0:lp=<lp>`` so every
    patch is independently encoded at flat base QP without thread oversubscription when parallelized.
    The single temporary ``.ivf`` file is unconditionally deleted in ``try/finally``.
    """
    n = int(y_batch.shape[0])
    if n == 0:
        return None

    chunks: List[bytes] = []
    for i in range(n):
        chunks.append(np.ascontiguousarray(y_batch[i], dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(u_batch[i], dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(v_batch[i], dtype="<u2").tobytes())
    raw_in = b"".join(chunks)

    env = os.environ.copy()
    env["SVT_LOG"] = "0"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    svt_params = f"keyint=1:aq-mode=0:lp={max(1, int(lp))}"

    tmp_ivf: Optional[Path] = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix="iav1_oracle_", suffix=".ivf")
        os.close(fd)
        tmp_ivf = Path(tmp_name)

        enc_cmd = [
            str(ffmpeg_bin),
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p10le",
            "-s",
            f"{PATCH_SIZE}x{PATCH_SIZE}",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-c:v",
            "libsvtav1",
            "-preset",
            str(int(preset)),
            "-crf",
            str(int(crf)),
            "-svtav1-params",
            svt_params,
            "-pix_fmt",
            "yuv420p10le",
            "-f",
            "ivf",
            str(tmp_ivf),
        ]
        p_enc = subprocess.run(
            enc_cmd, input=raw_in, capture_output=True, timeout=120, env=env, creationflags=creationflags
        )
        if p_enc.returncode != 0 or not tmp_ivf.is_file() or tmp_ivf.stat().st_size == 0:
            return None

        dec_cmd = [
            str(ffmpeg_bin),
            "-hide_banner",
            "-v",
            "error",
            "-threads",
            str(max(1, int(lp))),
            "-i",
            str(tmp_ivf),
            "-pix_fmt",
            "yuv420p10le",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        p_dec = subprocess.run(
            dec_cmd, capture_output=True, timeout=120, env=env, creationflags=creationflags
        )
        if p_dec.returncode != 0 or len(p_dec.stdout) != len(raw_in):
            return None

        raw_out = p_dec.stdout
        y_bytes = PATCH_SIZE * PATCH_SIZE * 2
        uv_bytes = CHROMA_SIZE * CHROMA_SIZE * 2
        frame_bytes = y_bytes + 2 * uv_bytes

        rec_y = np.empty((n, PATCH_SIZE, PATCH_SIZE), dtype=np.uint16)
        rec_u = np.empty((n, CHROMA_SIZE, CHROMA_SIZE), dtype=np.uint16)
        rec_v = np.empty((n, CHROMA_SIZE, CHROMA_SIZE), dtype=np.uint16)
        for i in range(n):
            off = i * frame_bytes
            rec_y[i] = np.frombuffer(raw_out, dtype="<u2", count=PATCH_SIZE * PATCH_SIZE, offset=off).reshape(PATCH_SIZE, PATCH_SIZE)
            u_off = off + y_bytes
            rec_u[i] = np.frombuffer(raw_out, dtype="<u2", count=CHROMA_SIZE * CHROMA_SIZE, offset=u_off).reshape(CHROMA_SIZE, CHROMA_SIZE)
            v_off = u_off + uv_bytes
            rec_v[i] = np.frombuffer(raw_out, dtype="<u2", count=CHROMA_SIZE * CHROMA_SIZE, offset=v_off).reshape(CHROMA_SIZE, CHROMA_SIZE)
        return rec_y, rec_u, rec_v
    except Exception:
        return None
    finally:
        if tmp_ivf is not None:
            try:
                tmp_ivf.unlink(missing_ok=True)
            except OSError:
                pass


def _compute_local_ssim_error_64x64(orig_p: np.ndarray, rec_p: np.ndarray) -> np.ndarray:
    """Compute local 8x8-windowed SSIM dissimilarity ``(1 - SSIM)`` averaged per 64x64 superblock."""
    # Reshape (256, 256) -> (4, 8, 8, 4, 8, 8) -> (4, 4, 64, 64_pixels_per_8x8)
    o = orig_p.reshape(PATCH_BLOCKS, 8, 8, PATCH_BLOCKS, 8, 8).transpose(0, 3, 1, 4, 2, 5).reshape(PATCH_BLOCKS, PATCH_BLOCKS, 64, 64)
    r = rec_p.reshape(PATCH_BLOCKS, 8, 8, PATCH_BLOCKS, 8, 8).transpose(0, 3, 1, 4, 2, 5).reshape(PATCH_BLOCKS, PATCH_BLOCKS, 64, 64)

    mu_o = np.mean(o, axis=-1)
    mu_r = np.mean(r, axis=-1)
    var_o = np.var(o, axis=-1)
    var_r = np.var(r, axis=-1)
    cov = np.mean((o - mu_o[..., None]) * (r - mu_r[..., None]), axis=-1)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_num = (2.0 * mu_o * mu_r + c1) * (2.0 * cov + c2)
    ssim_den = (mu_o * mu_o + mu_r * mu_r + c1) * (var_o + var_r + c2)
    ssim = np.clip(ssim_num / np.maximum(ssim_den, 1e-8), -1.0, 1.0)
    return np.mean(1.0 - ssim, axis=-1).astype(np.float32)


def _compute_vulnerability_map_64x64(
    orig_y: np.ndarray,
    orig_u: np.ndarray,
    orig_v: np.ndarray,
    rec_y: np.ndarray,
    rec_u: np.ndarray,
    rec_v: np.ndarray,
    color_info: ColorInfo,
) -> np.ndarray:
    """Compute ``(4, 4)`` superblock perceptual AV1 distortion vulnerability map."""
    orig_norm = normalize_luma_hdr_aware(orig_y, color_info)
    rec_norm = normalize_luma_hdr_aware(rec_y, color_info)
    op = orig_norm.perceptual_luma
    rp = rec_norm.perceptual_luma

    og, ol = _gradients_numpy(op)
    rg, rl = _gradients_numpy(rp)

    abs_luma_err = np.abs(op - rp)
    abs_grad_err = np.abs(og - rg)
    abs_lap_err = np.abs(ol - rl)
    ring_overshoot = np.maximum(rl - ol, 0.0)
    edge_blur = np.maximum(og - rg, 0.0)

    # 1) Shadow Banding Error: smooth dark gradients where AV1 introduces steps/contours
    w_dark = np.clip((0.38 - op) / 0.38, 0.0, 1.0) * np.clip(1.0 - og / 0.08, 0.0, 1.0)
    banding_px = w_dark * (1.8 * abs_luma_err + 2.4 * abs_grad_err)
    banding_blk = banding_px.reshape(PATCH_BLOCKS, BLOCK_SIZE, PATCH_BLOCKS, BLOCK_SIZE).mean(axis=(1, 3))

    # Boost blocks where a subtle original gradient exists (std > 0.002) and dark ratio is significant
    op_blk = op.reshape(PATCH_BLOCKS, BLOCK_SIZE, PATCH_BLOCKS, BLOCK_SIZE)
    og_blk = og.reshape(PATCH_BLOCKS, BLOCK_SIZE, PATCH_BLOCKS, BLOCK_SIZE)
    blk_std = np.std(op_blk, axis=(1, 3))
    blk_dark = np.mean(op_blk < 0.35, axis=(1, 3))
    banding_boost = np.where((blk_dark > 0.20) & (blk_std > 0.002), 1.45, 1.0)
    err_banding = (banding_blk * banding_boost).astype(np.float32)

    # 2) Edge Ringing & Sharpness Loss: fine contours, anime lineart, text/HUD
    w_edge = np.clip((og + 0.5 * ol) / 0.14, 0.10, 3.0)
    ring_px = w_edge * (1.2 * edge_blur + 1.5 * ring_overshoot + 0.6 * abs_lap_err)
    err_ringing = ring_px.reshape(PATCH_BLOCKS, BLOCK_SIZE, PATCH_BLOCKS, BLOCK_SIZE).mean(axis=(1, 3)).astype(np.float32)

    # 3) Local Structural (SSIM) + Chroma Fidelity
    err_ssim = _compute_local_ssim_error_64x64(op, rp)

    if color_info.is_full_range:
        ou_n = orig_u.astype(np.float32) / 1023.0
        ov_n = orig_v.astype(np.float32) / 1023.0
        ru_n = rec_u.astype(np.float32) / 1023.0
        rv_n = rec_v.astype(np.float32) / 1023.0
    else:
        ou_n = np.clip((orig_u.astype(np.float32) - 64.0) / 896.0, 0.0, 1.0)
        ov_n = np.clip((orig_v.astype(np.float32) - 64.0) / 896.0, 0.0, 1.0)
        ru_n = np.clip((rec_u.astype(np.float32) - 64.0) / 896.0, 0.0, 1.0)
        rv_n = np.clip((rec_v.astype(np.float32) - 64.0) / 896.0, 0.0, 1.0)

    chroma_sat = 1.0 + 1.5 * (np.abs(ou_n - 0.5) + np.abs(ov_n - 0.5))
    chroma_px = chroma_sat * 0.5 * (np.abs(ou_n - ru_n) + np.abs(ov_n - rv_n))
    err_chroma = chroma_px.reshape(PATCH_BLOCKS, 32, PATCH_BLOCKS, 32).mean(axis=(1, 3)).astype(np.float32)

    # Psychovisual contrast/texture masking: busy noisy textures mask quantization error more than clean surfaces
    med_grad = np.median(og_blk, axis=(1, 3))
    texture_mask = (1.0 / (1.0 + 4.5 * med_grad)).astype(np.float32)

    # Combined perceptual vulnerability score (higher = AV1 degraded this block more)
    vuln = (
        18.0 * err_banding
        + 9.0 * err_ringing
        + 4.5 * err_ssim
        + 5.0 * err_chroma
    ) * texture_mask
    return vuln.astype(np.float32)


def _vulnerability_to_zero_mean_dqp(vuln_batch: np.ndarray) -> np.ndarray:
    """Convert ``(N, 4, 4)`` vulnerability scores into budget-neutral ``[-8.0, +6.0]`` Delta-QP."""
    n = int(vuln_batch.shape[0])
    if n == 0:
        return np.empty((0, PATCH_BLOCKS, PATCH_BLOCKS), dtype=np.float32)

    # Log-compress heavy tails so one extreme outlier does not flatten the rest of the scene
    v_log = np.log1p(np.maximum(vuln_batch, 0.0) * 12.0)

    scene_mean = float(np.mean(v_log))
    scene_std = float(np.std(v_log))
    z_scene = (v_log - scene_mean) / max(scene_std, 1e-5)

    patch_mean = np.mean(v_log, axis=(1, 2), keepdims=True)
    patch_std = np.std(v_log, axis=(1, 2), keepdims=True)
    z_patch = (v_log - patch_mean) / np.maximum(patch_std, 1e-5)

    # Blend scene-level difficulty (65%) with local intra-patch contrast (35%)
    z = 0.65 * z_scene + 0.35 * z_patch

    # High vulnerability (z > 0) -> negative Delta-QP (more bits); low vulnerability -> positive Delta-QP
    dqp = -2.4 * z
    dqp = dqp - float(np.mean(dqp))
    dqp = np.clip(dqp, ORACLE_MIN_DQP, ORACLE_MAX_DQP)

    # Gentle re-centering if asymmetric clipping shifted global mean
    drift = float(np.mean(dqp))
    if abs(drift) > 0.02:
        dqp = np.clip(dqp - drift, ORACLE_MIN_DQP, ORACLE_MAX_DQP)

    return dqp.astype(np.float32)


def _compute_psychovisual_fallback_dqp(
    y_batch: np.ndarray,
    color_info: ColorInfo,
    teacher: HybridPerceptualAnalyzer,
) -> np.ndarray:
    """Rigorous psychovisual fallback when AV1 oracle pipe fails on a specific clip/batch."""
    n = int(y_batch.shape[0])
    out = np.empty((n, PATCH_BLOCKS, PATCH_BLOCKS), dtype=np.float32)
    for i in range(n):
        teacher.reset()
        t_out = teacher.analyze_frame(y_batch[i], color_info)
        out[i] = t_out.delta_qp_map[:PATCH_BLOCKS, :PATCH_BLOCKS].astype(np.float32)
    # Zero-mean center & clip to match Oracle budget-neutral contract
    out = out - float(np.mean(out))
    return np.clip(out, ORACLE_MIN_DQP, ORACLE_MAX_DQP).astype(np.float32)


def compute_av1_oracle_delta_qp(
    y_batch: np.ndarray,
    u_batch: np.ndarray,
    v_batch: np.ndarray,
    color_info: ColorInfo,
    ffmpeg_bin: Optional[Path] = None,
    preset: int = 9,
    crf: int = 38,
    teacher_fallback: Optional[HybridPerceptualAnalyzer] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[np.ndarray, bool]:
    """Compute real AV1 Codec-in-the-Loop ``Delta-QP`` targets ``(N, 4, 4)`` in ``[-8.0, +6.0]``.

    Returns ``(delta_qp_maps, used_real_oracle)``. Falls back gracefully with a warning
    if the local AV1 encoder fails.
    """
    n = int(y_batch.shape[0])
    if n == 0:
        return np.empty((0, PATCH_BLOCKS, PATCH_BLOCKS), dtype=np.float32), False

    ff = ffmpeg_bin or resolve_executable("ffmpeg", required=False)
    rec = _run_av1_roundtrip_10bit(y_batch, u_batch, v_batch, ff, preset=preset, crf=crf) if ff is not None else None

    if rec is not None:
        rec_y, rec_u, rec_v = rec
        vuln = np.empty((n, PATCH_BLOCKS, PATCH_BLOCKS), dtype=np.float32)
        for i in range(n):
            vuln[i] = _compute_vulnerability_map_64x64(
                y_batch[i],
                u_batch[i],
                v_batch[i],
                rec_y[i],
                rec_u[i],
                rec_v[i],
                color_info,
            )
        return _vulnerability_to_zero_mean_dqp(vuln), True

    if log_fn is not None:
        log_fn("[ORACLE][WARN] Pipe AV1 falló en este lote; usando respaldo psicovisual riguroso.")
    fb_teacher = teacher_fallback or HybridPerceptualAnalyzer(config=load_profile("vod").analyzer, device="cpu")
    return _compute_psychovisual_fallback_dqp(y_batch, color_info, fb_teacher), False


def _synthesize_hlg_yuv_10bit(
    frame_idx: int, width: int, height: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize 10-bit HLG studio YUV420p10le planes for synthetic coverage."""
    y_pq, u_pq, v_pq = _synthesize_torture_frame_10bit(
        frame_idx=frame_idx, width=width, height=height, is_hdr10=True, rng=rng
    )
    sig = np.clip((y_pq.astype(np.float32) - 64.0) / 876.0, 0.0, 1.0)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * float(np.log(4.0 * a))
    e_lin = np.power(sig, 1.8)
    hlg = np.where(
        e_lin <= (1.0 / 12.0),
        np.sqrt(3.0 * e_lin),
        a * np.log(np.maximum(12.0 * e_lin - b, 1e-6)) + c,
    )
    y_hlg = np.clip(np.rint(64.0 + hlg * 876.0), 64, 940).astype(np.uint16)
    return y_hlg, u_pq.astype(np.uint16), v_pq.astype(np.uint16)


class _MemmapSplitWriter:
    """Streams patches directly into disk-backed ``.npy`` files with minimal RAM usage."""

    def __init__(self, split_dir: Path, max_patches: int) -> None:
        self.split_dir = split_dir
        self.max_patches = max(1, int(max_patches))
        self.count = 0
        self.oracle_count = 0
        self._staging = split_dir / "_staging"
        if self._staging.exists():
            shutil.rmtree(self._staging, ignore_errors=True)
        self._staging.mkdir(parents=True, exist_ok=True)

        self._yuv = np.lib.format.open_memmap(
            self._staging / "yuv.npy", mode="w+", dtype=np.uint16, shape=(self.max_patches, PACKED_YUV_ROWS, PATCH_SIZE)
        )
        self._qp = np.lib.format.open_memmap(
            self._staging / "target_qp.npy", mode="w+", dtype=np.float32, shape=(self.max_patches, PATCH_BLOCKS, PATCH_BLOCKS)
        )
        self._sc = np.lib.format.open_memmap(
            self._staging / "scene_idx.npy", mode="w+", dtype=np.int64, shape=(self.max_patches,)
        )
        self._hdr = np.lib.format.open_memmap(
            self._staging / "hdr_kind.npy", mode="w+", dtype=np.int8, shape=(self.max_patches,)
        )
        self._rng_flag = np.lib.format.open_memmap(
            self._staging / "is_full_range.npy", mode="w+", dtype=np.uint8, shape=(self.max_patches,)
        )
        self._omask = np.lib.format.open_memmap(
            self._staging / "oracle_mask.npy", mode="w+", dtype=np.uint8, shape=(self.max_patches,)
        )

    @property
    def remaining(self) -> int:
        return max(0, self.max_patches - self.count)

    def append_batch(
        self,
        y_batch: np.ndarray,
        u_batch: np.ndarray,
        v_batch: np.ndarray,
        qp_batch: np.ndarray,
        sc_batch: Sequence[int],
        hdr_kind: int,
        is_full_range: bool,
        used_oracle: bool,
    ) -> int:
        n = min(int(y_batch.shape[0]), self.remaining)
        if n <= 0:
            return 0
        start = self.count
        for i in range(n):
            self._yuv[start + i] = pack_yuv420p10_patch(y_batch[i], u_batch[i], v_batch[i])
        self._qp[start : start + n] = qp_batch[:n]
        self._sc[start : start + n] = np.asarray(sc_batch[:n], dtype=np.int64)
        self._hdr[start : start + n] = int(hdr_kind)
        self._rng_flag[start : start + n] = 1 if is_full_range else 0
        self._omask[start : start + n] = 1 if used_oracle else 0
        self.count += n
        if used_oracle:
            self.oracle_count += n
        return n

    def _close_staging(self) -> None:
        for attr in ("_yuv", "_qp", "_sc", "_hdr", "_rng_flag", "_omask"):
            arr = getattr(self, attr, None)
            if arr is not None:
                try:
                    arr.flush()
                except Exception:
                    pass
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
                setattr(self, attr, None)

    def finalize(self) -> int:
        """Finalize staging arrays to exact ``count`` under ``split_dir`` and delete staging."""
        self._close_staging()
        gc.collect()
        n = self.count
        try:
            if n <= 0:
                return 0
            specs = [
                ("yuv.npy", np.uint16, (n, PACKED_YUV_ROWS, PATCH_SIZE)),
                ("target_qp.npy", np.float32, (n, PATCH_BLOCKS, PATCH_BLOCKS)),
                ("scene_idx.npy", np.int64, (n,)),
                ("hdr_kind.npy", np.int8, (n,)),
                ("is_full_range.npy", np.uint8, (n,)),
                ("oracle_mask.npy", np.uint8, (n,)),
            ]
            # Fast zero-copy path when staging is completely filled
            if n == self.max_patches:
                for fname, _, _ in specs:
                    src_path = self._staging / fname
                    target_path = self.split_dir / fname
                    try:
                        os.replace(src_path, target_path)
                    except OSError:
                        target_path.unlink(missing_ok=True)
                        os.replace(src_path, target_path)
                return n

            chunk = 512
            for fname, dtype, shape in specs:
                target_path = self.split_dir / fname
                tmp_path = self.split_dir / f".{fname}.tmp"
                tmp_path.unlink(missing_ok=True)
                src = np.load(self._staging / fname, mmap_mode="r")
                dst = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=dtype, shape=shape)
                try:
                    for off in range(0, n, chunk):
                        end = min(n, off + chunk)
                        dst[off:end] = src[off:end]
                    dst.flush()
                finally:
                    for a in (src, dst):
                        mm = getattr(a, "_mmap", None)
                        if mm is not None:
                            try:
                                mm.close()
                            except Exception:
                                pass
                    del src, dst
                try:
                    os.replace(tmp_path, target_path)
                except OSError:
                    gc.collect()
                    target_path.unlink(missing_ok=True)
                    os.replace(tmp_path, target_path)
            gc.collect()
            return n
        finally:
            shutil.rmtree(self._staging, ignore_errors=True)

    def abort(self) -> None:
        self._close_staging()
        shutil.rmtree(self._staging, ignore_errors=True)


def _probe_custom_media(
    custom_dir: Path,
    ffprobe_bin: Path,
    log: Callable[[str], None],
) -> List[Tuple[CustomMediaSummary, VideoStreamInfo]]:
    videos = discover_custom_media(custom_dir)
    results: List[Tuple[CustomMediaSummary, VideoStreamInfo]] = []
    for vid in videos:
        try:
            info = inspect_media(vid, ffprobe_path=ffprobe_bin, probe_first_frame=True)
        except Exception as exc:
            log(f"[CACHE] Omitiendo {vid.name} (ffprobe error: {exc})")
            continue
        color_label, _ = classify_color_label(info.color)
        duration = _estimate_y4m_duration(vid, info) if vid.suffix.lower() == ".y4m" else info.duration_sec
        if duration <= 0.0:
            duration = 10.0
        summary = CustomMediaSummary(
            path=vid,
            color_label=color_label,
            hdr_format=info.color.hdr_format.value,
            width=info.width,
            height=info.height,
            duration_sec=duration,
            fps=info.fps,
            is_full_range=info.color.is_full_range,
        )
        results.append((summary, info))
    return results


def _append_synthetic_supplement(
    writer: _MemmapSplitWriter,
    hdr_counts: Dict[int, int],
    min_per_hdr: int,
    seed: int,
    ffmpeg_bin: Optional[Path],
    teacher: HybridPerceptualAnalyzer,
    stop_file: Optional[Path],
    log: Callable[[str], None],
    cancel_event: Optional[threading.Event] = None,
) -> bool:
    """Add synthetic 10-bit SDR/HDR10/HLG patches processed through the AV1 Oracle if needed."""
    rng = np.random.default_rng(seed)
    for hdr_kind in (0, 1, 2):
        if _stop_requested(stop_file, cancel_event) or writer.remaining <= 0:
            return _stop_requested(stop_file, cancel_event)
        needed = min(max(0, min_per_hdr - hdr_counts.get(hdr_kind, 0)), writer.remaining)
        if needed <= 0:
            continue
        color = color_info_from_meta(hdr_kind, is_full_range=False)
        y_list: List[np.ndarray] = []
        u_list: List[np.ndarray] = []
        v_list: List[np.ndarray] = []
        sc_list: List[int] = []
        for idx in range(needed):
            if hdr_kind == 2:
                yp, up, vp = _synthesize_hlg_yuv_10bit(idx * 7 + seed, 512, 512, rng)
            else:
                yp, up, vp = _synthesize_torture_frame_10bit(
                    frame_idx=idx * 7 + seed,
                    width=512,
                    height=512,
                    is_hdr10=(hdr_kind == 1),
                    rng=rng,
                )
            q = idx % 4
            y0 = 0 if q < 2 else 256
            x0 = 0 if (q % 2) == 0 else 256
            y_list.append(yp[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].astype(np.uint16))
            u_list.append(up[y0 // 2 : y0 // 2 + CHROMA_SIZE, x0 // 2 : x0 // 2 + CHROMA_SIZE].astype(np.uint16))
            v_list.append(vp[y0 // 2 : y0 // 2 + CHROMA_SIZE, x0 // 2 : x0 // 2 + CHROMA_SIZE].astype(np.uint16))
            sc_list.append(q % len(SCENE_LABELS))

        y_arr = np.stack(y_list, axis=0)
        u_arr = np.stack(u_list, axis=0)
        v_arr = np.stack(v_list, axis=0)
        qp_arr, used_oracle = compute_av1_oracle_delta_qp(
            y_arr, u_arr, v_arr, color, ffmpeg_bin=ffmpeg_bin, teacher_fallback=teacher, log_fn=log
        )
        added = writer.append_batch(y_arr, u_arr, v_arr, qp_arr, sc_list, hdr_kind, False, used_oracle)
        hdr_counts[hdr_kind] = hdr_counts.get(hdr_kind, 0) + added
    return False


def _load_existing_split(split_dir: Path) -> Optional[MemmapPatchSplit]:
    manifest_path = split_dir / "manifest.json"
    required_files = ("yuv.npy", "target_qp.npy", "scene_idx.npy", "hdr_kind.npy", "is_full_range.npy")
    if not manifest_path.is_file() or not all((split_dir / f).is_file() for f in required_files):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(manifest.get("num_patches", 0)) <= 0:
            return None
        summaries = tuple(
            CustomMediaSummary(
                path=Path(item["path"]),
                color_label=item["color_label"],
                hdr_format=item["hdr_format"],
                width=int(item["width"]),
                height=int(item["height"]),
                duration_sec=float(item["duration_sec"]),
                fps=float(item["fps"]),
                is_full_range=bool(item.get("is_full_range", False)),
            )
            for item in manifest.get("media", [])
        )
        return MemmapPatchSplit(
            split_dir=split_dir,
            round_idx=int(manifest.get("round_idx", 0)),
            media_summaries=summaries,
            cache_bytes=_dir_size_bytes(split_dir),
            reused_cache=True,
            oracle_patches=int(manifest.get("oracle_patches", 0)),
        )
    except Exception:
        return None


def _extract_crops_from_window(
    video_path: Path,
    ffmpeg_bin: Path,
    width: int,
    height: int,
    color_info: ColorInfo,
    start_sec: float,
    patches_per_frame: int,
    window_seed: int,
    stop_file: Optional[Path],
    cancel_event: Optional[threading.Event],
    decode_threads: int = 2,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]:
    """Decode one temporal window and extract diverse full-res 10-bit 256x256 crops + scene labels."""
    if _stop_requested(stop_file, cancel_event):
        return [], [], [], []

    frames = _decode_window_yuv420p10le_planes(
        video_path=video_path,
        ffmpeg_bin=ffmpeg_bin,
        width=width,
        height=height,
        start_sec=start_sec,
        max_frames=3,
        window_sec=1.2,
        threads=decode_threads,
    )
    if not frames:
        return [], [], [], []

    rng = np.random.default_rng(window_seed)
    out_y: List[np.ndarray] = []
    out_u: List[np.ndarray] = []
    out_v: List[np.ndarray] = []
    out_sc: List[int] = []

    # Use 2x stride on >1080p frames for fast scene classification & crop selection,
    # while ALWAYS cropping exact full-resolution 10-bit 256x256 Y/U/V patches.
    scale = 2 if (height > 1080 or width > 1920) else 1
    prev_p: Optional[np.ndarray] = None

    for f_idx, (y_plane, u_plane, v_plane) in enumerate(frames):
        if _stop_requested(stop_file, cancel_event):
            break

        work_y = y_plane[::scale, ::scale] if scale > 1 else y_plane
        norm = normalize_luma_hdr_aware(work_y, color_info)
        curr_p = norm.perceptual_luma

        # First frame in multi-frame burst only provides temporal reference for motion_mad
        if len(frames) > 1 and f_idx == 0:
            prev_p = curr_p
            continue

        motion_mad = 0.0
        if prev_p is not None and prev_p.shape == curr_p.shape:
            motion_mad = float(np.mean(np.abs(curr_p - prev_p)))
        prev_p = curr_p

        grad_mag, lap_abs = _gradients_numpy(curr_p)
        feats = extract_scene_features_numpy(curr_p, grad_mag, lap_abs, motion_mad=motion_mad)
        scene_type = classify_scene_from_features(feats)
        sc_idx = SCENE_TO_IDX.get(scene_type, 0)

        coords = _select_diverse_patch_coords_from_maps(
            p_luma=curr_p,
            grad=grad_mag,
            lap=lap_abs,
            max_patches=patches_per_frame,
            rng=rng,
            scale=scale,
            orig_h=height,
            orig_w=width,
        )
        for y0, x0 in coords:
            out_y.append(y_plane[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].copy())
            out_u.append(u_plane[y0 // 2 : y0 // 2 + CHROMA_SIZE, x0 // 2 : x0 // 2 + CHROMA_SIZE].copy())
            out_v.append(v_plane[y0 // 2 : y0 // 2 + CHROMA_SIZE, x0 // 2 : x0 // 2 + CHROMA_SIZE].copy())
            out_sc.append(sc_idx)

        if f_idx >= 2:
            break

    return out_y, out_u, out_v, out_sc


def _build_split_cache(
    split_name: str,
    split_dir: Path,
    custom_dir: Path,
    budget_bytes: int,
    round_idx: int,
    target_patches: int,
    patches_per_frame: int,
    min_synthetic_per_hdr: int,
    seed: int,
    stop_file: Optional[Path],
    log: Callable[[str], None],
    cancel_event: Optional[threading.Event] = None,
    max_workers: Optional[int] = None,
) -> MemmapPatchSplit:
    """Build either ``val_fixed`` (last 15% of each clip) or ``train_round`` (first 85%)."""
    is_val = split_name == "val_fixed"
    tag = "[VAL_FIXED]" if is_val else f"[ROUND {round_idx}]"

    # Check free disk space with safety margin before writing
    split_dir.parent.mkdir(parents=True, exist_ok=True)
    if split_dir.exists():
        shutil.rmtree(split_dir, ignore_errors=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    try:
        free_bytes = shutil.disk_usage(split_dir).free
        safe_free = max(64 * 1024 * 1024, free_bytes - int(1.0 * (1024 ** 3)))
        effective_budget = min(int(budget_bytes), safe_free)
    except OSError:
        effective_budget = int(budget_bytes)

    max_patches_by_disk = max(16, int(effective_budget // BYTES_PER_PATCH_EST))
    max_patches = min(int(target_patches), max_patches_by_disk)

    ffmpeg_bin = resolve_executable("ffmpeg", required=True)
    ffprobe_bin = resolve_executable("ffprobe", required=True)
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    probed = _probe_custom_media(custom_dir, ffprobe_bin, log)
    summaries = [m for m, _ in probed]
    n_workers = max(1, int(max_workers)) if max_workers is not None else _default_parallel_workers()
    log(
        f"{tag} Construyendo caché 10-bit uint16 (Oráculo AV1, {n_workers} workers) | clips={len(probed)} | "
        f"objetivo={max_patches} parches (tope {effective_budget / (1024 ** 3):.2f} GB)"
    )

    cfg = load_profile("vod").analyzer
    teacher = HybridPerceptualAnalyzer(config=cfg, device="cpu")
    writer = _MemmapSplitWriter(split_dir, max_patches=max_patches)
    hdr_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    stopped_early = False

    # Distribute target patches balanced across discovered clips
    n_clips = max(1, len(probed))
    per_clip_quota = max(patches_per_frame, max_patches // n_clips)

    oracle_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=n_workers, thread_name_prefix="iav1-oracle"
    )
    decode_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=n_workers, thread_name_prefix="iav1-decode"
    )
    pending_oracle: List[
        Tuple[
            concurrent.futures.Future[Tuple[np.ndarray, bool]],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            List[int],
            int,
            bool,
        ]
    ] = []

    def _drain_oracle_futures(wait_all: bool = False) -> None:
        nonlocal pending_oracle
        still_pending = []
        for fut, y_arr, u_arr, v_arr, sc_list, hk, is_full in pending_oracle:
            if wait_all or fut.done():
                qp_arr, used_oracle = fut.result()
                added = writer.append_batch(
                    y_arr, u_arr, v_arr, qp_arr, sc_list, hk, is_full, used_oracle
                )
                hdr_counts[hk] = hdr_counts.get(hk, 0) + added
            else:
                still_pending.append((fut, y_arr, u_arr, v_arr, sc_list, hk, is_full))
        pending_oracle = still_pending

    def _submit_oracle_chunk(
        buf_y: List[np.ndarray],
        buf_u: List[np.ndarray],
        buf_v: List[np.ndarray],
        buf_sc: List[int],
        color_info: ColorInfo,
        hk: int,
    ) -> None:
        if not buf_y:
            return
        y_arr = np.stack(buf_y, axis=0)
        u_arr = np.stack(buf_u, axis=0)
        v_arr = np.stack(buf_v, axis=0)
        sc_copy = list(buf_sc)
        fut = oracle_pool.submit(
            compute_av1_oracle_delta_qp,
            y_arr,
            u_arr,
            v_arr,
            color_info,
            ffmpeg_bin=ffmpeg_bin,
            teacher_fallback=None,
            log_fn=log,
        )
        pending_oracle.append((fut, y_arr, u_arr, v_arr, sc_copy, hk, color_info.is_full_range))
        # Backpressure: keep at most 2 * n_workers oracle chunks in flight to bound RAM
        if len(pending_oracle) >= max(2, n_workers * 2):
            first = pending_oracle.pop(0)
            qp_arr, used_oracle = first[0].result()
            added = writer.append_batch(
                first[1], first[2], first[3], qp_arr, first[4], first[5], first[6], used_oracle
            )
            hdr_counts[first[5]] = hdr_counts.get(first[5], 0) + added

    try:
        for clip_idx, (summary, info) in enumerate(probed):
            if _stop_requested(stop_file, cancel_event):
                stopped_early = True
                log(f"{tag} [STOP] Parada segura detectada durante extracción.")
                break

            _drain_oracle_futures(wait_all=False)
            in_flight_patches = sum(int(item[1].shape[0]) for item in pending_oracle)
            effective_remaining = writer.remaining - in_flight_patches
            if effective_remaining <= 0:
                break

            _, hdr_kind = classify_color_label(info.color)
            train_bounds, val_bounds = compute_temporal_split_bounds(summary.duration_sec)
            t_start, t_end = val_bounds if is_val else train_bounds

            clip_hash = int(hashlib.sha1(summary.path.name.encode("utf-8")).hexdigest()[:8], 16)

            # Determine number of temporal windows for this clip
            clip_quota = min(
                effective_remaining,
                per_clip_quota if clip_idx < n_clips - 1 else effective_remaining,
            )
            frames_needed = max(1, (clip_quota + patches_per_frame - 1) // patches_per_frame)
            # Each window yields ~2 usable frames
            n_windows = max(1, min((frames_needed + 1) // 2 + 1, 24 if not is_val else 10))
            timestamps = sample_round_timestamps(
                start_sec=t_start,
                end_sec=t_end,
                n_windows=n_windows,
                round_idx=0 if is_val else round_idx,
                clip_seed=clip_hash,
                window_sec=1.2,
            )

            log(
                f"{tag} [ORACLE] {summary.path.name} ({summary.color_label}) | "
                f"rango=[{t_start:.1f}s..{t_end:.1f}s] | ventanas={len(timestamps)}"
            )

            buf_y: List[np.ndarray] = []
            buf_u: List[np.ndarray] = []
            buf_v: List[np.ndarray] = []
            buf_sc: List[int] = []
            clip_collected = 0

            # Submit windows for this clip in parallel to decode_pool
            win_futures: List[
                concurrent.futures.Future[Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]]
            ] = []
            for w_idx, ts in enumerate(timestamps):
                if _stop_requested(stop_file, cancel_event):
                    stopped_early = True
                    break
                win_seed = seed + round_idx * 997 + clip_hash + w_idx * 31
                win_futures.append(
                    decode_pool.submit(
                        _extract_crops_from_window,
                        summary.path,
                        ffmpeg_bin,
                        summary.width,
                        summary.height,
                        info.color,
                        float(ts),
                        patches_per_frame,
                        win_seed,
                        stop_file,
                        cancel_event,
                        2,
                    )
                )

            for fut in concurrent.futures.as_completed(win_futures):
                if _stop_requested(stop_file, cancel_event):
                    stopped_early = True
                    log(f"{tag} [STOP] Parada segura solicitada durante decodificación FFmpeg.")
                    for rem_f in win_futures:
                        rem_f.cancel()
                    break

                wy, wu, wv, wsc = fut.result()
                if not wy:
                    continue

                rem_clip = min(clip_quota - clip_collected, effective_remaining - clip_collected)
                if rem_clip <= 0:
                    for rem_f in win_futures:
                        rem_f.cancel()
                    break

                take = min(len(wy), rem_clip)
                buf_y.extend(wy[:take])
                buf_u.extend(wu[:take])
                buf_v.extend(wv[:take])
                buf_sc.extend(wsc[:take])
                clip_collected += take

                # Flush AV1 Oracle in chunks of 24 patches to parallel oracle_pool
                while len(buf_y) >= 24:
                    _submit_oracle_chunk(buf_y[:24], buf_u[:24], buf_v[:24], buf_sc[:24], info.color, hdr_kind)
                    buf_y = buf_y[24:]
                    buf_u = buf_u[24:]
                    buf_v = buf_v[24:]
                    buf_sc = buf_sc[24:]

                if clip_collected >= clip_quota:
                    for rem_f in win_futures:
                        rem_f.cancel()
                    break

            if not stopped_early and buf_y:
                _submit_oracle_chunk(buf_y, buf_u, buf_v, buf_sc, info.color, hdr_kind)

        # Drain all in-flight AV1 Oracle jobs (unless cancelled/stopped)
        if stopped_early:
            for item in pending_oracle:
                item[0].cancel()
            pending_oracle.clear()
        else:
            _drain_oracle_futures(wait_all=True)

        # Supplement missing SDR/HDR10/HLG balance if needed (and not stopped)
        if not stopped_early and writer.remaining > 0 and min_synthetic_per_hdr > 0:
            stopped_early = _append_synthetic_supplement(
                writer=writer,
                hdr_counts=hdr_counts,
                min_per_hdr=min_synthetic_per_hdr,
                seed=seed + round_idx * 131 + (17 if is_val else 0),
                ffmpeg_bin=ffmpeg_bin,
                teacher=teacher,
                stop_file=stop_file,
                log=log,
                cancel_event=cancel_event,
            )

        if writer.count == 0:
            if not stopped_early:
                _append_synthetic_supplement(
                    writer=writer,
                    hdr_counts=hdr_counts,
                    min_per_hdr=max(8, min_synthetic_per_hdr),
                    seed=seed + round_idx * 131,
                    ffmpeg_bin=ffmpeg_bin,
                    teacher=teacher,
                    stop_file=stop_file,
                    log=log,
                    cancel_event=cancel_event,
                )

        if stopped_early:
            writer.abort()
            shutil.rmtree(split_dir, ignore_errors=True)
            return MemmapPatchSplit(
                split_dir=split_dir,
                round_idx=round_idx,
                media_summaries=tuple(summaries),
                cache_bytes=0,
                reused_cache=False,
                oracle_patches=0,
                stopped_early=True,
                empty_stopped=True,
            )

        n_saved = writer.finalize()
    except Exception:
        for item in pending_oracle:
            item[0].cancel()
        writer.abort()
        raise
    finally:
        decode_pool.shutdown(wait=True, cancel_futures=True)
        oracle_pool.shutdown(wait=True, cancel_futures=True)

    if n_saved <= 0:
        raise RuntimeError(f"{tag} No se extrajeron parches (parada temprana={stopped_early}).")

    cache_bytes = _dir_size_bytes(split_dir)
    manifest_payload = {
        "split": split_name,
        "round_idx": int(round_idx),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_patches": int(n_saved),
        "oracle_patches": int(writer.oracle_count),
        "cache_bytes": int(cache_bytes),
        "hdr_counts": hdr_counts,
        "media": [
            {
                "path": str(m.path),
                "color_label": m.color_label,
                "hdr_format": m.hdr_format,
                "width": m.width,
                "height": m.height,
                "duration_sec": m.duration_sec,
                "fps": m.fps,
                "is_full_range": m.is_full_range,
            }
            for m in summaries
        ],
    }
    (split_dir / "manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    log(
        f"{tag} Listo: {n_saved} parches 10-bit uint16 (Oráculo AV1: {writer.oracle_count}/{n_saved}) | "
        f"{cache_bytes / (1024 ** 2):.1f} MiB | HDR={hdr_counts}"
    )

    return MemmapPatchSplit(
        split_dir=split_dir,
        round_idx=round_idx,
        media_summaries=tuple(summaries),
        cache_bytes=cache_bytes,
        reused_cache=False,
        oracle_patches=writer.oracle_count,
        stopped_early=stopped_early,
    )


def build_or_load_fixed_val(
    custom_dir: Path = DEFAULT_CUSTOM_DIR,
    cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
    max_cache_gb: float = 4.0,
    rebuild_cache: bool = False,
    target_val_patches: int = 1200,
    patches_per_frame: int = 4,
    min_synthetic_per_hdr: int = 12,
    seed: int = 42,
    stop_file: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> MemmapPatchSplit:
    """Build once or load immutable ``val_fixed/`` from the last 15% of every clip."""
    log = log_fn or (lambda msg: print(msg, flush=True))
    val_dir = cache_dir / "val_fixed"
    max_bytes = max(int(max_cache_gb * (1024 ** 3)), 64 * 1024 * 1024)
    val_budget = min(int(max_bytes * 0.28), int(target_val_patches * BYTES_PER_PATCH_EST * 1.15))

    if not rebuild_cache:
        existing = _load_existing_split(val_dir)
        if existing is not None and existing.cache_bytes <= int(max_bytes * 0.45):
            log(
                f"[VAL_FIXED] Reutilizando validación fija inmutable: {len(existing)} parches "
                f"({existing.cache_bytes / (1024 ** 2):.1f} MiB)."
            )
            return existing
        if existing is not None:
            existing.close()
            del existing
            gc.collect()

    return _build_split_cache(
        split_name="val_fixed",
        split_dir=val_dir,
        custom_dir=custom_dir,
        budget_bytes=val_budget,
        round_idx=0,
        target_patches=target_val_patches,
        patches_per_frame=patches_per_frame,
        min_synthetic_per_hdr=min_synthetic_per_hdr,
        seed=seed,
        stop_file=stop_file,
        log=log,
        cancel_event=cancel_event,
    )


def build_or_load_train_round(
    round_idx: int,
    custom_dir: Path = DEFAULT_CUSTOM_DIR,
    cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
    max_cache_gb: float = 4.0,
    force_rebuild: bool = False,
    target_round_patches: int = 6000,
    patches_per_frame: int = 5,
    min_synthetic_per_hdr: int = 16,
    seed: int = 42,
    stop_file: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    slot_name: str = "train_round",
    budget_fraction: float = 1.0,
    cancel_event: Optional[threading.Event] = None,
) -> MemmapPatchSplit:
    """Build or reuse rotating training round (``train_round/`` or double-buffered ``train_round_a/b``)."""
    log = log_fn or (lambda msg: print(msg, flush=True))
    train_dir = cache_dir / slot_name
    val_dir = cache_dir / "val_fixed"

    max_bytes = max(int(max_cache_gb * (1024 ** 3)), 64 * 1024 * 1024)
    val_bytes = _dir_size_bytes(val_dir)
    frac = max(0.25, min(1.0, float(budget_fraction)))
    avail_for_train = max(32 * 1024 * 1024, max_bytes - val_bytes - 24 * 1024 * 1024)
    train_budget = max(32 * 1024 * 1024, int(avail_for_train * frac))

    if not force_rebuild:
        existing = _load_existing_split(train_dir)
        if (
            existing is not None
            and existing.round_idx == int(round_idx)
            and existing.cache_bytes <= train_budget + 8 * 1024 * 1024
            and (val_bytes + existing.cache_bytes) <= max_bytes
        ):
            log(
                f"[ROUND {round_idx}] Reutilizando ronda en caché ({slot_name}): {len(existing)} parches "
                f"({(val_bytes + existing.cache_bytes) / (1024 ** 3):.2f} GB total)."
            )
            return existing
        if existing is not None:
            existing.close()
            del existing
            gc.collect()

    return _build_split_cache(
        split_name=slot_name,
        split_dir=train_dir,
        custom_dir=custom_dir,
        budget_bytes=train_budget,
        round_idx=int(round_idx),
        target_patches=target_round_patches,
        patches_per_frame=patches_per_frame,
        min_synthetic_per_hdr=min_synthetic_per_hdr,
        seed=seed,
        stop_file=stop_file,
        log=log,
        cancel_event=cancel_event,
    )


def build_or_load_patch_cache(
    custom_dir: Path = DEFAULT_CUSTOM_DIR,
    cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
    max_cache_gb: float = 4.0,
    rebuild_cache: bool = False,
    round_idx: int = 0,
    target_val_patches: int = 1200,
    target_round_patches: int = 6000,
    patches_per_frame: int = 5,
    min_synthetic_per_hdr: int = 16,
    seed: int = 42,
    stop_file: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> PatchCacheDataset:
    """Build or load both ``val_fixed`` and ``train_round`` within ``--max-cache-gb``."""
    val_split = build_or_load_fixed_val(
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=max_cache_gb,
        rebuild_cache=rebuild_cache,
        target_val_patches=target_val_patches,
        patches_per_frame=max(4, patches_per_frame - 1),
        min_synthetic_per_hdr=min_synthetic_per_hdr,
        seed=seed,
        stop_file=stop_file,
        log_fn=log_fn,
    )
    train_split = build_or_load_train_round(
        round_idx=round_idx,
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=max_cache_gb,
        force_rebuild=rebuild_cache,
        target_round_patches=target_round_patches,
        patches_per_frame=patches_per_frame,
        min_synthetic_per_hdr=min_synthetic_per_hdr,
        seed=seed,
        stop_file=stop_file,
        log_fn=log_fn,
    )
    total_bytes = _dir_size_bytes(cache_dir)
    return PatchCacheDataset(
        train_split=train_split,
        val_split=val_split,
        cache_bytes=total_bytes,
        reused_cache=(val_split.reused_cache and train_split.reused_cache),
    )
