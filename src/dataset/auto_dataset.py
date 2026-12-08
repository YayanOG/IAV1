"""Local lossless 10-bit torture-clip generator, surgical byte-range fetcher, and custom sample discovery."""

from __future__ import annotations

import subprocess
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.encoder.binary_resolver import resolve_executable
from src.gpu_analyzer.hdr_norm import nits_to_pq_oetf

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SYNTHETIC_DIR = PROJECT_ROOT / "synthetic_samples"
DEFAULT_CUSTOM_DIR = PROJECT_ROOT / "custom_samples"

# Public open-license Y4M/HEVC test sequences (never YouTube)
OPEN_MASTER_CATALOG: Dict[str, Dict[str, str]] = {
    "xiph_crowd_run_y4m": {
        "url": "https://media.xiph.org/video/derf/y4m/crowd_run_1080p50.y4m",
        "format": "y4m",
        "description": "Xiph Derf lossless 1080p50 Y4M (high detail + motion)",
    },
    "xiph_park_joy_y4m": {
        "url": "https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m",
        "format": "y4m",
        "description": "Xiph Derf lossless 1080p50 Y4M (foliage + camera pan)",
    },
}

_FORBIDDEN_HOSTS = (
    "youtube.com",
    "youtu.be",
    "googlevideo.com",
    "youtube-nocookie.com",
)

# Minimal crisp 5x7 pixel bitmap font for synthetic UI/text stress test
_FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
}


@dataclass(frozen=True)
class SyntheticClipReport:
    """Metadata describing a locally generated lossless 10-bit torture clip."""

    path: Path
    hdr_mode: str  # "sdr" or "hdr10"
    width: int
    height: int
    fps: int
    duration_sec: float
    frames: int


def _validate_non_youtube_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if any(bad in host for bad in _FORBIDDEN_HOSTS):
        raise ValueError(
            "YouTube URLs are strictly prohibited by IAV1 policy to prevent "
            "generational compression loss. Use synthetic lossless clips or open Y4M/HEVC masters."
        )


def _render_bitmap_text(
    plane: np.ndarray,
    text: str,
    y0: int,
    x_offset: int,
    fg_value: int,
    scale: int = 2,
) -> None:
    """Blit crisp pixel-aligned scrolling bitmap text onto ``plane``."""
    h, w = plane.shape
    char_step = 6 * scale
    for idx, ch in enumerate(text.upper()):
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        cx = x_offset + idx * char_step
        for gy, row_bits in enumerate(glyph):
            py0 = y0 + gy * scale
            py1 = py0 + scale
            if py1 <= 0 or py0 >= h:
                continue
            for gx, bit in enumerate(row_bits):
                if bit == "1":
                    px0 = cx + gx * scale
                    px1 = px0 + scale
                    if px1 <= 0 or px0 >= w:
                        continue
                    plane[max(0, py0) : min(h, py1), max(0, px0) : min(w, px1)] = fg_value


def _synthesize_torture_frame_10bit(
    frame_idx: int,
    width: int,
    height: int,
    is_hdr10: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one 10-bit studio-range ``(Y, U, V)`` torture frame with 4 perceptual quadrants.

    Quadrants:
    - Top-Left: Smooth dark gradient (anti-banding test).
    - Top-Right: Thin moving black anime-style outlines over flat cel regions (anti-ringing).
    - Bottom-Left: Fast-scrolling small crisp text/UI overlay (YouTube/Live text test).
    - Bottom-Right: Fine film grain over low-mid tone ramp (cinema grain retention).
    """
    mid_h = (height // 2) & ~1
    mid_w = (width // 2) & ~1
    cw = width // 2
    ch = height // 2

    y_plane = np.full((height, width), 64, dtype=np.uint16)
    u_plane = np.full((ch, cw), 512, dtype=np.uint16)
    v_plane = np.full((ch, cw), 512, dtype=np.uint16)

    # 1. Top-Left: Dark smooth gradient (anti-banding)
    x_ramp = np.linspace(0.0, 1.0, mid_w, dtype=np.float32)
    y_ramp = np.linspace(0.0, 1.0, mid_h, dtype=np.float32)
    shift = 0.08 * float(np.sin(frame_idx * 0.09))
    grad_2d = np.clip(0.65 * x_ramp[None, :] + 0.35 * y_ramp[:, None] + shift, 0.0, 1.0)
    if is_hdr10:
        # 0.05 to 18 nits in PQ domain (prime HDR shadow banding zone)
        nits_q1 = 0.05 + grad_2d * 18.0
        pq_q1 = nits_to_pq_oetf(nits_q1)
        y_q1 = np.rint(64.0 + pq_q1 * 876.0).astype(np.uint16)
    else:
        # SDR studio dark shadows (10-bit code values 68..260)
        y_q1 = np.rint(68.0 + grad_2d * 192.0).astype(np.uint16)
    y_plane[:mid_h, :mid_w] = y_q1
    # Subtle cool shadow tint
    u_plane[: mid_h // 2, : mid_w // 2] = 532
    v_plane[: mid_h // 2, : mid_w // 2] = 500

    # 2. Top-Right: Thin moving black anime-style lines over vivid flat cel regions
    q2_w = width - mid_w
    cel_bg = 640 if not is_hdr10 else 560
    cel_fg = 780 if not is_hdr10 else 680
    q2 = np.full((mid_h, q2_w), cel_bg, dtype=np.uint16)
    # Cel-shaded geometric flat block moving horizontally
    box_x = int((frame_idx * 3) % max(q2_w - 60, 1))
    box_y = max(12, mid_h // 5)
    box_h = max(24, mid_h // 2)
    box_w = min(84, q2_w // 2)
    q2[box_y : box_y + box_h, box_x : min(q2_w, box_x + box_w)] = cel_fg
    # 2-pixel crisp black anime outlines around the cel block + diagonal lineart
    outline_val = 68
    q2[box_y : box_y + 2, box_x : min(q2_w, box_x + box_w)] = outline_val
    q2[max(0, box_y + box_h - 2) : box_y + box_h, box_x : min(q2_w, box_x + box_w)] = outline_val
    q2[box_y : box_y + box_h, box_x : min(q2_w, box_x + 2)] = outline_val
    if box_x + box_w - 2 < q2_w:
        q2[box_y : box_y + box_h, max(0, box_x + box_w - 2) : min(q2_w, box_x + box_w)] = outline_val
    # Sweeping 1-pixel diagonal anime stroke
    diag_shift = (frame_idx * 4) % max(q2_w, 1)
    for row in range(0, mid_h):
        col = (row + diag_shift) % q2_w
        q2[row, col] = outline_val
        if col + 1 < q2_w:
            q2[row, col + 1] = outline_val
    y_plane[:mid_h, mid_w:] = q2
    u_plane[: mid_h // 2, mid_w // 2 :] = 460
    v_plane[: mid_h // 2, mid_w // 2 :] = 590

    # 3. Bottom-Left: Fast-scrolling small crisp text/UI overlay
    q3_h = height - mid_h
    q3 = np.full((q3_h, mid_w), 110, dtype=np.uint16)
    # Crisp 1px UI border & header bar
    q3[0:2, :] = 480
    q3[8:26, 8 : max(10, mid_w - 8)] = 160
    text_fg = 880 if not is_hdr10 else 720  # ~200-400 nit crisp HDR UI text
    scroll_x = mid_w - ((frame_idx * 7) % (mid_w + 260))
    label = "IAV1 HDR10 10BIT" if is_hdr10 else "IAV1 SDR 10BIT"
    _render_bitmap_text(q3, label, y0=max(12, q3_h // 3), x_offset=scroll_x, fg_value=text_fg, scale=2)
    _render_bitmap_text(
        q3,
        "10-BIT ANTI-BANDING",
        y0=max(32, (2 * q3_h) // 3),
        x_offset=scroll_x + 24,
        fg_value=text_fg,
        scale=1,
    )
    y_plane[mid_h:, :mid_w] = q3
    u_plane[mid_h // 2 :, : mid_w // 2] = 520
    v_plane[mid_h // 2 :, : mid_w // 2] = 512

    # 4. Bottom-Right: Fine film grain over low-mid cinema ramp
    q4_h = height - mid_h
    q4_w = width - mid_w
    base_q4 = np.linspace(140.0, 380.0, q4_w, dtype=np.float32)[None, :]
    base_q4 = np.broadcast_to(base_q4, (q4_h, q4_w)).copy()
    grain = rng.normal(0.0, 14.0, size=(q4_h, q4_w)).astype(np.float32)
    q4 = np.clip(np.rint(base_q4 + grain), 64, 940).astype(np.uint16)
    y_plane[mid_h:, mid_w:] = q4
    u_plane[mid_h // 2 :, mid_w // 2 :] = 496
    v_plane[mid_h // 2 :, mid_w // 2 :] = 524

    return y_plane, u_plane, v_plane


def generate_synthetic_clip(
    output_path: Path,
    hdr_mode: str = "sdr",
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    duration_sec: float = 5.0,
    ffmpeg_path: Optional[Path | str] = None,
    seed: int = 42,
) -> SyntheticClipReport:
    """Generate a local lossless 10-bit FFV1 MKV torture clip (0 MB network download).

    Args:
        output_path: Target ``.mkv`` file path.
        hdr_mode: ``"sdr"`` (BT.709 10-bit) or ``"hdr10"`` (BT.2020 + PQ ST.2084 10-bit).
        width: Frame width (rounded to even).
        height: Frame height (rounded to even).
        fps: Frame rate.
        duration_sec: Clip duration in seconds (default 5.0 s).
    """
    ffmpeg_bin = Path(ffmpeg_path) if ffmpeg_path else resolve_executable("ffmpeg", required=True)
    assert ffmpeg_bin is not None

    w = max(128, int(width) & ~1)
    h = max(128, int(height) & ~1)
    n_frames = max(1, int(round(fps * duration_sec)))
    is_hdr10 = hdr_mode.lower() in {"hdr10", "pq", "hdr"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if is_hdr10:
        # Use lossless 10-bit HEVC so ffprobe and players see full VUI + HDR10 static SEI
        # (BT.2020 primaries, PQ ST.2084 transfer, Mastering Display 1000/0.005 nits, MaxCLL/MaxFALL).
        color_args = [
            "-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv",
            "-color_primaries", "bt2020",
            "-color_trc", "smpte2084",
            "-colorspace", "bt2020nc",
            "-color_range", "tv",
        ]
        enc_args = [
            "-c:v", "libx265",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p10le",
            "-x265-params",
            (
                "lossless=1:hdr-opt=1:repeat-headers=1:colorprim=bt2020:"
                "transfer=smpte2084:colormatrix=bt2020nc:range=limited:"
                "master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50):"
                "max-cll=1000,400:log-level=error"
            ),
        ]
    else:
        color_args = [
            "-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-color_range", "tv",
        ]
        enc_args = [
            "-c:v", "ffv1",
            "-level", "3",
            "-coder", "1",
            "-context", "1",
            "-slicecrc", "0",
            "-pix_fmt", "yuv420p10le",
        ]

    cmd = [
        str(ffmpeg_bin),
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "yuv420p10le",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "pipe:0",
        *enc_args,
        *color_args,
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx in range(n_frames):
            y, u, v = _synthesize_torture_frame_10bit(idx, w, h, is_hdr10=is_hdr10, rng=rng)
            proc.stdin.write(y.astype("<u2").tobytes())
            proc.stdin.write(u.astype("<u2").tobytes())
            proc.stdin.write(v.astype("<u2").tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()

    if rc != 0 or not output_path.exists():
        raise RuntimeError(f"Synthetic clip generation failed (rc={rc}): {stderr.strip()}")

    return SyntheticClipReport(
        path=output_path,
        hdr_mode="hdr10" if is_hdr10 else "sdr",
        width=w,
        height=h,
        fps=fps,
        duration_sec=duration_sec,
        frames=n_frames,
    )


def generate_synthetic_suite(
    output_dir: Path = DEFAULT_SYNTHETIC_DIR,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    duration_sec: float = 5.0,
    ffmpeg_path: Optional[Path | str] = None,
) -> List[SyntheticClipReport]:
    """Generate both SDR 10-bit and HDR10 PQ 10-bit lossless torture clips locally."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sdr = generate_synthetic_clip(
        output_path=output_dir / "synthetic_sdr_10bit_torture.mkv",
        hdr_mode="sdr",
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
        ffmpeg_path=ffmpeg_path,
    )
    hdr = generate_synthetic_clip(
        output_path=output_dir / "synthetic_hdr10_pq_10bit_torture.mkv",
        hdr_mode="hdr10",
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
        ffmpeg_path=ffmpeg_path,
    )
    return [sdr, hdr]


def fetch_sample_slice(
    url: str,
    output_path: Path,
    duration_sec: float = 8.0,
    max_download_mb: int = 40,
    keep_temp: bool = False,
    ffmpeg_path: Optional[Path | str] = None,
    timeout: int = 45,
) -> Path:
    """Surgically download an 8–10 s slice of an open ``.y4m`` or HEVC master via HTTP Range.

    Strictly rejects YouTube URLs. Automatically deletes raw temporary downloads
    after trimming unless ``keep_temp=True``.
    """
    _validate_non_youtube_url(url)
    ffmpeg_bin = Path(ffmpeg_path) if ffmpeg_path else resolve_executable("ffmpeg", required=True)
    assert ffmpeg_bin is not None

    duration_clamped = max(1.0, min(15.0, float(duration_sec)))
    max_bytes = max(1, int(max_download_mb)) * 1024 * 1024

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="iav1_slice_"))
    suffix = Path(urllib.parse.urlparse(url).path).suffix or ".bin"
    raw_slice = tmp_dir / f"raw_range_slice{suffix}"

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "IAV1-DatasetFetcher/0.1",
                "Range": f"bytes=0-{max_bytes - 1}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with raw_slice.open("wb") as fh:
                written = 0
                while written < max_bytes:
                    chunk = resp.read(min(256 * 1024, max_bytes - written))
                    if not chunk:
                        break
                    fh.write(chunk)
                    written += len(chunk)

        # Remux/trim exact duration losslessly to 10-bit FFV1 MKV (or stream copy)
        cmd = [
            str(ffmpeg_bin),
            "-y",
            "-v", "error",
            "-i", str(raw_slice),
            "-t", f"{duration_clamped:.2f}",
            "-c:v", "ffv1",
            "-level", "3",
            "-pix_fmt", "yuv420p10le",
            "-an",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not output_path.exists():
            raise RuntimeError(f"FFmpeg slice trim failed: {proc.stderr.strip()}")
        return output_path
    finally:
        if not keep_temp:
            raw_slice.unlink(missing_ok=True)
            try:
                tmp_dir.rmdir()
            except OSError:
                pass


def list_custom_samples(custom_dir: Path = DEFAULT_CUSTOM_DIR) -> List[Path]:
    """Return user-supplied media clips placed inside ``custom_samples/``."""
    custom_dir.mkdir(parents=True, exist_ok=True)
    exts = {".mkv", ".mp4", ".y4m", ".mov", ".ts", ".m2ts", ".hevc", ".ivf"}
    return sorted(p for p in custom_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
