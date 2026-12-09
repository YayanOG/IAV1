"""Smart multi-format 10-bit patch extraction & compact cache for IAV1-PerceptualNet.

Scans ``custom_samples/`` for ``.mkv``, ``.mp4``, ``.mov``, ``.m2ts``, ``.ts``,
and ``.y4m`` media, inspects colorimetry (SDR BT.709, HDR10 PQ, HLG) via
``ColorInspector``, samples spaced + scene-change frames via ``bin/ffmpeg.exe``
in ``yuv420p10le`` over a memory pipe (zero raw video files written to SSD),
crops 64x64-aligned ``256x256`` patches, and stores compact ``.npz`` shards
under ``temp/patch_cache/`` bounded by ``--max-cache-gb``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo, inspect_media
from src.dataset.auto_dataset import DEFAULT_CUSTOM_DIR, _synthesize_torture_frame_10bit
from src.encoder.binary_resolver import resolve_executable
from src.gpu_analyzer.analyzer import HybridPerceptualAnalyzer
from src.gpu_analyzer.base import SceneType
from src.gpu_analyzer.hdr_norm import nits_to_pq_oetf
from src.gpu_analyzer.neural_model import SCENE_LABELS, build_perceptual_input_channels
from src.profiles.loader import load_profile

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PATCH_CACHE_DIR = PROJECT_ROOT / "temp" / "patch_cache"
SUPPORTED_CUSTOM_EXTENSIONS: Tuple[str, ...] = (".mkv", ".mp4", ".mov", ".m2ts", ".ts", ".y4m")
PATCH_SIZE = 256
BLOCK_SIZE = 64
PATCH_BLOCKS = PATCH_SIZE // BLOCK_SIZE  # 4x4 superblocks per 256x256 patch
SCENE_TO_IDX: Dict[SceneType, int] = {sc: idx for idx, sc in enumerate(SCENE_LABELS)}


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


@dataclass(frozen=True)
class PatchCacheDataset:
    """In-memory / lazily-indexed view of cached 256x256 perceptual patches."""

    channels: np.ndarray       # (N, 4, 256, 256) float16
    target_delta_qp: np.ndarray  # (N, 4, 4) float32
    scene_indices: np.ndarray  # (N,) int64
    hdr_kinds: np.ndarray      # (N,) int8 (0=SDR, 1=HDR10 PQ, 2=HLG)
    media_summaries: Tuple[CustomMediaSummary, ...]
    cache_bytes: int
    reused_cache: bool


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


def _estimate_y4m_duration(path: Path, info: VideoStreamInfo) -> float:
    if info.duration_sec > 0.0:
        return info.duration_sec
    if info.nb_frames > 0 and info.fps > 0.0:
        return float(info.nb_frames) / float(info.fps)
    # Fallback estimate from uncompressed file size for Y4M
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


def _decode_window_yuv420p10le(
    video_path: Path,
    ffmpeg_bin: Path,
    width: int,
    height: int,
    start_sec: float,
    max_frames: int = 4,
    window_sec: float = 2.5,
) -> List[np.ndarray]:
    """Decode a tiny burst of 10-bit luma planes via FFmpeg pipe without disk writes."""
    if width < PATCH_SIZE or height < PATCH_SIZE:
        return []

    cw = (width + 1) // 2
    ch = (height + 1) // 2
    y_elems = width * height
    uv_elems = 2 * cw * ch
    frame_bytes = (y_elems + uv_elems) * 2

    # Combine spaced temporal positioning + scene-change/burst selection
    vf_select = "select='eq(n,0)+eq(n,1)+gt(scene,0.25)+eq(n,18)'"
    cmd = [
        str(ffmpeg_bin),
        "-hide_banner",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{max(0.5, window_sec):.2f}",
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
    proc = subprocess.run(cmd, capture_output=True, timeout=90)
    if proc.returncode != 0 or not proc.stdout:
        # Retry without select filter for short/unusual streams (e.g. single-GOP Y4M)
        cmd_simple = [
            str(ffmpeg_bin),
            "-hide_banner",
            "-v",
            "error",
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
        proc = subprocess.run(cmd_simple, capture_output=True, timeout=90)
        if proc.returncode != 0 or not proc.stdout:
            return []

    raw = proc.stdout
    n_decoded = len(raw) // frame_bytes
    planes: List[np.ndarray] = []
    for idx in range(n_decoded):
        offset = idx * frame_bytes
        y_buf = raw[offset : offset + y_elems * 2]
        y_arr = np.frombuffer(y_buf, dtype="<u2").reshape(height, width).copy()
        planes.append(y_arr)
    return planes


def _select_diverse_patch_coords(
    channels_4d: np.ndarray,
    max_patches: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """Select 64x64-aligned ``256x256`` crop coordinates covering diverse perceptual regimes."""
    _, _, h, w = channels_4d.shape
    max_row_blk = (h - PATCH_SIZE) // BLOCK_SIZE
    max_col_blk = (w - PATCH_SIZE) // BLOCK_SIZE
    if max_row_blk < 0 or max_col_blk < 0:
        return []

    p_luma = channels_4d[0, 0]
    grad = channels_4d[0, 1]
    lap = channels_4d[0, 2]

    candidates: List[Tuple[int, int, float, float, float]] = []
    step_r = max(1, (max_row_blk + 1) // 4)
    step_c = max(1, (max_col_blk + 1) // 4)
    for rb in range(0, max_row_blk + 1, step_r):
        for cb in range(0, max_col_blk + 1, step_c):
            y0 = rb * BLOCK_SIZE
            x0 = cb * BLOCK_SIZE
            pl = p_luma[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
            gr = grad[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
            lp = lap[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
            mean_l = float(np.mean(pl))
            std_l = float(np.std(pl))
            edge_score = float(np.percentile(gr, 95) + np.mean(lp > 0.14))
            dark_grad_score = (1.0 - min(mean_l / 0.35, 1.0)) * min(std_l * 25.0, 1.0)
            flat_score = 1.0 / (1.0 + std_l * 100.0 + float(np.mean(gr)) * 100.0)
            candidates.append((y0, x0, dark_grad_score, edge_score, flat_score))

    if not candidates:
        return [(0, 0)]

    chosen: List[Tuple[int, int]] = []
    # Pick top dark-gradient (anti-banding), top edge/text (anti-ringing), top flat (rate-budget)
    for key_idx in (2, 3, 4):
        best = max(candidates, key=lambda c: c[key_idx])
        coord = (best[0], best[1])
        if coord not in chosen:
            chosen.append(coord)

    # Fill remainder with random non-duplicate coordinates
    perm = rng.permutation(len(candidates))
    for idx in perm:
        if len(chosen) >= max_patches:
            break
        coord = (candidates[int(idx)][0], candidates[int(idx)][1])
        if coord not in chosen:
            chosen.append(coord)

    return chosen[:max_patches]


def _synthesize_hlg_luma_10bit(
    frame_idx: int, width: int, height: int, rng: np.random.Generator
) -> np.ndarray:
    """Convert synthesized PQ torture luma into approximate 10-bit HLG studio codes."""
    y_pq, _, _ = _synthesize_torture_frame_10bit(
        frame_idx=frame_idx, width=width, height=height, is_hdr10=True, rng=rng
    )
    sig = np.clip((y_pq.astype(np.float32) - 64.0) / 876.0, 0.0, 1.0)
    # Approximate HLG encoding curve for synthetic coverage when no real HLG clip exists
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * float(np.log(4.0 * a))
    e_lin = np.power(sig, 1.8)
    hlg = np.where(
        e_lin <= (1.0 / 12.0),
        np.sqrt(3.0 * e_lin),
        a * np.log(np.maximum(12.0 * e_lin - b, 1e-6)) + c,
    )
    return np.clip(np.rint(64.0 + hlg * 876.0), 64, 940).astype(np.uint16)


def _generate_synthetic_patches(
    min_per_hdr: int = 16,
    seed: int = 42,
    existing_hdr_counts: Optional[Dict[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 10-bit synthetic 256x256 patches to balance SDR / HDR10 PQ / HLG."""
    counts = dict(existing_hdr_counts or {0: 0, 1: 0, 2: 0})
    rng = np.random.default_rng(seed)
    cfg = load_profile("vod").analyzer
    teacher = HybridPerceptualAnalyzer(config=cfg, device="cpu")

    colors = {
        0: ColorInfo("bt709", "bt709", "bt709", "tv", 10, "yuv420p10le", HDRFormat.SDR),
        1: ColorInfo("bt2020", "smpte2084", "bt2020nc", "tv", 10, "yuv420p10le", HDRFormat.HDR10),
        2: ColorInfo("bt2020", "arib-std-b67", "bt2020nc", "tv", 10, "yuv420p10le", HDRFormat.HLG),
    }

    ch_list: List[np.ndarray] = []
    qp_list: List[np.ndarray] = []
    sc_list: List[int] = []
    hdr_list: List[int] = []

    for hdr_kind, color in colors.items():
        needed = max(0, min_per_hdr - counts.get(hdr_kind, 0))
        prev_p: Optional[np.ndarray] = None
        teacher.reset()
        for idx in range(needed):
            if hdr_kind == 2:
                y_plane = _synthesize_hlg_luma_10bit(idx * 5, 512, 512, rng)
            else:
                y_plane, _, _ = _synthesize_torture_frame_10bit(
                    frame_idx=idx * 5,
                    width=512,
                    height=512,
                    is_hdr10=(hdr_kind == 1),
                    rng=rng,
                )
            t_out = teacher.analyze_frame(y_plane, color)
            ch_4d, curr_p, _ = build_perceptual_input_channels(
                y_plane, color, prev_perceptual=prev_p
            )
            prev_p = curr_p

            # Pick one of the 4 quadrants (256x256, aligned to 64x64)
            q = idx % 4
            y0 = 0 if q < 2 else 256
            x0 = 0 if (q % 2) == 0 else 256
            by0 = y0 // BLOCK_SIZE
            bx0 = x0 // BLOCK_SIZE

            ch_list.append(ch_4d[0, :, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].astype(np.float16))
            qp_list.append(
                t_out.delta_qp_map[by0 : by0 + PATCH_BLOCKS, bx0 : bx0 + PATCH_BLOCKS].astype(np.float32)
            )
            # Cycle auxiliary synthetic scene labels across quadrants for balanced training
            sc_idx = q if q < len(SCENE_LABELS) else SCENE_TO_IDX.get(t_out.scene_type, 0)
            sc_list.append(sc_idx)
            hdr_list.append(hdr_kind)

    if not ch_list:
        return (
            np.empty((0, 4, PATCH_SIZE, PATCH_SIZE), dtype=np.float16),
            np.empty((0, PATCH_BLOCKS, PATCH_BLOCKS), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int8),
        )

    return (
        np.stack(ch_list, axis=0),
        np.stack(qp_list, axis=0),
        np.array(sc_list, dtype=np.int64),
        np.array(hdr_list, dtype=np.int8),
    )


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build_or_load_patch_cache(
    custom_dir: Path = DEFAULT_CUSTOM_DIR,
    cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
    max_cache_gb: float = 6.0,
    rebuild_cache: bool = False,
    windows_per_video: int = 8,
    patches_per_window: int = 4,
    min_synthetic_per_hdr: int = 24,
    seed: int = 42,
    log_fn: Optional[Callable[[str], None]] = None,
) -> PatchCacheDataset:
    """Load existing ``temp/patch_cache/`` or extract compact 256x256 10-bit patches."""
    log = log_fn or (lambda msg: print(msg, flush=True))
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    max_bytes = max(int(max_cache_gb * (1024 ** 3)), 64 * 1024 * 1024)

    if rebuild_cache and cache_dir.exists():
        log(f"[CACHE] Rebuilding cache at {cache_dir} ...")
        for item in cache_dir.iterdir():
            if item.is_file():
                item.unlink(missing_ok=True)
            elif item.is_dir():
                shutil.rmtree(item, ignore_errors=True)

    # Reuse existing cache when valid and --rebuild-cache is not requested
    if not rebuild_cache and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            shard_paths = [cache_dir / name for name in manifest.get("shards", [])]
            if shard_paths and all(sp.is_file() for sp in shard_paths):
                ch_parts, qp_parts, sc_parts, hdr_parts = [], [], [], []
                for sp in shard_paths:
                    with np.load(sp) as npz:
                        ch_parts.append(npz["channels"])
                        qp_parts.append(npz["target_qp"])
                        sc_parts.append(npz["scene_idx"])
                        hdr_parts.append(npz["hdr_kind"])
                summaries = tuple(
                    CustomMediaSummary(
                        path=Path(item["path"]),
                        color_label=item["color_label"],
                        hdr_format=item["hdr_format"],
                        width=int(item["width"]),
                        height=int(item["height"]),
                        duration_sec=float(item["duration_sec"]),
                        fps=float(item["fps"]),
                    )
                    for item in manifest.get("media", [])
                )
                total_bytes = _dir_size_bytes(cache_dir)
                total_n = sum(c.shape[0] for c in ch_parts)
                log(
                    f"[CACHE] Reused existing patch cache: {total_n} patches from "
                    f"{len(summaries)} custom clips ({total_bytes / (1024 ** 2):.1f} MiB)."
                )
                return PatchCacheDataset(
                    channels=np.concatenate(ch_parts, axis=0),
                    target_delta_qp=np.concatenate(qp_parts, axis=0),
                    scene_indices=np.concatenate(sc_parts, axis=0),
                    hdr_kinds=np.concatenate(hdr_parts, axis=0),
                    media_summaries=summaries,
                    cache_bytes=total_bytes,
                    reused_cache=True,
                )
        except Exception as exc:
            log(f"[CACHE] Existing cache unreadable ({exc}); rebuilding...")

    ffmpeg_bin = resolve_executable("ffmpeg", required=True)
    ffprobe_bin = resolve_executable("ffprobe", required=True)
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    videos = discover_custom_media(custom_dir)
    log(f"[CACHE] Scanning {len(videos)} media files in {custom_dir} ...")

    cfg = load_profile("vod").analyzer
    teacher = HybridPerceptualAnalyzer(config=cfg, device="auto")
    rng = np.random.default_rng(seed)

    summaries: List[CustomMediaSummary] = []
    shard_names: List[str] = []
    hdr_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}
    used_bytes = 0

    for vid in videos:
        try:
            info = inspect_media(vid, ffprobe_path=ffprobe_bin, probe_first_frame=True)
        except Exception as exc:
            log(f"[CACHE] Skipping {vid.name} (ffprobe error: {exc})")
            continue

        color_label, hdr_kind = classify_color_label(info.color)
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
        )
        summaries.append(summary)
        log(
            f"[CACHE] Extracting {vid.name} | {info.width}x{info.height} | "
            f"{info.color.bit_depth}-bit | {color_label} | {duration:.1f}s"
        )

        # Respect cache limit before decoding more videos
        if used_bytes >= int(max_bytes * 0.92):
            log(f"[CACHE] Reached cache budget ({max_cache_gb:.2f} GiB); stopping further extraction.")
            break

        n_win = max(2, min(windows_per_video, int(max(2.0, duration / 2.0))))
        if duration <= 4.0:
            timestamps = [0.0]
        else:
            timestamps = list(np.linspace(0.03 * duration, max(0.05 * duration, duration - 2.5), n_win))

        vid_ch: List[np.ndarray] = []
        vid_qp: List[np.ndarray] = []
        vid_sc: List[int] = []
        vid_hdr: List[int] = []

        for ts in timestamps:
            frames = _decode_window_yuv420p10le(
                video_path=vid,
                ffmpeg_bin=ffmpeg_bin,
                width=info.width,
                height=info.height,
                start_sec=float(ts),
                max_frames=4,
                window_sec=2.0,
            )
            if not frames:
                continue

            teacher.reset()
            prev_p: Optional[np.ndarray] = None
            # Analyze consecutive frames so motion_mad is populated on frame >= 1
            for f_idx, y_plane in enumerate(frames):
                t_out = teacher.analyze_frame(y_plane, info.color)
                ch_4d, curr_p, _ = build_perceptual_input_channels(
                    y_plane, info.color, prev_perceptual=prev_p
                )
                prev_p = curr_p

                # Prefer frames after index 0 when multiple exist (includes motion_mad),
                # or index 0 if only 1 frame decoded.
                if len(frames) > 1 and f_idx == 0:
                    continue

                coords = _select_diverse_patch_coords(ch_4d, max_patches=patches_per_window, rng=rng)
                sc_idx = SCENE_TO_IDX.get(t_out.scene_type, 0)
                for y0, x0 in coords:
                    by0 = y0 // BLOCK_SIZE
                    bx0 = x0 // BLOCK_SIZE
                    patch_ch = ch_4d[0, :, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].astype(np.float16)
                    patch_qp = t_out.delta_qp_map[
                        by0 : by0 + PATCH_BLOCKS, bx0 : bx0 + PATCH_BLOCKS
                    ].astype(np.float32)
                    vid_ch.append(patch_ch)
                    vid_qp.append(patch_qp)
                    vid_sc.append(sc_idx)
                    vid_hdr.append(hdr_kind)
                # Take up to 2 analyzed frames per burst to keep cache fast & diverse
                if f_idx >= 2:
                    break

        if vid_ch:
            digest = hashlib.sha1(vid.name.encode("utf-8")).hexdigest()[:8]
            shard_name = f"shard_{digest}.npz"
            shard_path = cache_dir / shard_name
            arr_ch = np.stack(vid_ch, axis=0)
            arr_qp = np.stack(vid_qp, axis=0)
            arr_sc = np.array(vid_sc, dtype=np.int64)
            arr_hdr = np.array(vid_hdr, dtype=np.int8)

            # Check estimated size against remaining budget
            est_bytes = arr_ch.nbytes + arr_qp.nbytes + arr_sc.nbytes + arr_hdr.nbytes
            if used_bytes + est_bytes > max_bytes and len(shard_names) > 0:
                max_keep = max(4, int((max_bytes - used_bytes) / max(1, est_bytes // len(vid_ch))))
                arr_ch = arr_ch[:max_keep]
                arr_qp = arr_qp[:max_keep]
                arr_sc = arr_sc[:max_keep]
                arr_hdr = arr_hdr[:max_keep]

            np.savez(
                shard_path,
                channels=arr_ch,
                target_qp=arr_qp,
                scene_idx=arr_sc,
                hdr_kind=arr_hdr,
            )
            used_bytes += shard_path.stat().st_size
            shard_names.append(shard_name)
            hdr_counts[hdr_kind] = hdr_counts.get(hdr_kind, 0) + int(arr_ch.shape[0])
            log(f"[CACHE] Saved {arr_ch.shape[0]} patches -> {shard_name} ({used_bytes / (1024 ** 2):.1f} MiB total)")

    # Supplement missing SDR / HDR10 PQ / HLG coverage with lossless 10-bit synthetic patches
    syn_ch, syn_qp, syn_sc, syn_hdr = _generate_synthetic_patches(
        min_per_hdr=min_synthetic_per_hdr,
        seed=seed,
        existing_hdr_counts=hdr_counts,
    )
    if syn_ch.shape[0] > 0:
        syn_name = "shard_synthetic_supplement.npz"
        syn_path = cache_dir / syn_name
        np.savez(
            syn_path,
            channels=syn_ch,
            target_qp=syn_qp,
            scene_idx=syn_sc,
            hdr_kind=syn_hdr,
        )
        shard_names.append(syn_name)
        used_bytes += syn_path.stat().st_size
        log(f"[CACHE] Added {syn_ch.shape[0]} synthetic 10-bit balance patches -> {syn_name}")

    manifest_payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_cache_gb": max_cache_gb,
        "shards": shard_names,
        "media": [
            {
                "path": str(m.path),
                "color_label": m.color_label,
                "hdr_format": m.hdr_format,
                "width": m.width,
                "height": m.height,
                "duration_sec": m.duration_sec,
                "fps": m.fps,
            }
            for m in summaries
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    # Load assembled dataset
    ch_parts, qp_parts, sc_parts, hdr_parts = [], [], [], []
    for sp in [cache_dir / s for s in shard_names]:
        with np.load(sp) as npz:
            ch_parts.append(npz["channels"])
            qp_parts.append(npz["target_qp"])
            sc_parts.append(npz["scene_idx"])
            hdr_parts.append(npz["hdr_kind"])

    total_bytes = _dir_size_bytes(cache_dir)
    return PatchCacheDataset(
        channels=np.concatenate(ch_parts, axis=0),
        target_delta_qp=np.concatenate(qp_parts, axis=0),
        scene_indices=np.concatenate(sc_parts, axis=0),
        hdr_kinds=np.concatenate(hdr_parts, axis=0),
        media_summaries=tuple(summaries),
        cache_bytes=total_bytes,
        reused_cache=False,
    )
