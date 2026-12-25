"""IAV1 Studio — Lightweight local HTTP backend and native desktop launcher.

Author: YayanOG
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import __version__ as IAV1_VERSION
from src.encoder.progress import (
    build_progress_payload,
    iter_unbuffered_lines,
    parse_ffmpeg_progress_line,
    parse_svt_progress_line,
)

UI_DIR = PROJECT_ROOT / "src" / "studio_ui"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "iav1_perceptual_v02.onnx"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "models_manifest.json"
DEFAULT_RELEASES_DIR = PROJECT_ROOT / "models" / "releases"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "last_checkpoint.pt"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "temp" / "studio_benchmarks.json"
DEFAULT_QUEUE_PATH = PROJECT_ROOT / "temp" / "studio_queue.json"
DEFAULT_PRESETS_PATH = PROJECT_ROOT / "temp" / "studio_presets.json"
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "temp" / "studio_frames"
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "temp" / "studio_clips"
DEFAULT_BENCH_VIDEOS_DIR = PROJECT_ROOT / "temp" / "studio_bench_videos"
DEFAULT_BENCH_RESULTS_DIR = PROJECT_ROOT / "benchmark_results"
DEFAULT_CUSTOM_SAMPLES_DIR = PROJECT_ROOT / "custom_samples"
DEFAULT_SYNTHETIC_SAMPLES_DIR = PROJECT_ROOT / "synthetic_samples"
DEFAULT_IAV1_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "iav1.exe"
DEFAULT_FFMPEG_EXE = PROJECT_ROOT / "bin" / "ffmpeg.exe"
DEFAULT_FFPROBE_EXE = PROJECT_ROOT / "bin" / "ffprobe.exe"

SUPPORTED_VIDEO_EXTS = {
    ".mkv",
    ".mp4",
    ".mov",
    ".y4m",
    ".avi",
    ".webm",
    ".ts",
    ".m2ts",
    ".ivf",
    ".hevc",
}

_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_TK_LOCK = threading.Lock()
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_TEXT_SUB_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "webvtt",
    "mov_text",
    "text",
    "utf8",
}

FACTORY_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "factory_iav1_general",
        "name": "IAV1 General",
        "category": "Fábrica IAV1",
        "builtin": True,
        "description": "Default universal: MKV 10-bit, Preset 6, CRF 24. Conserva resolución, FPS, SDR/HDR10/HLG y pistas originales.",
        "config": {
            "engine": "iav1_neural",
            "mode": "vod",
            "preset": 6,
            "crf": 24,
            "bit_depth": 10,
            "device": "auto",
            "range_mode": "full",
            "options": {
                "container": "mkv",
                "web_optimized": False,
                "preserve_metadata": True,
                "resolution_limit": "none",
                "keep_aspect": True,
                "deinterlace": "off",
                "denoise": "off",
                "sharpen": "off",
                "deblock": "off",
                "fps_mode": "same",
                "fps_pacing": "cfr",
                "tune": "auto",
                "fast_decode": 0,
                "create_chapters": True,
            },
        },
    },
    {
        "id": "factory_iav1_max_fidelity",
        "name": "IAV1 Máxima Fidelidad",
        "category": "Fábrica IAV1",
        "builtin": True,
        "description": "Máxima preservación perceptual: MKV 10-bit, Preset 4, CRF 18. Resolución, FPS, HDR y pistas en Passthru.",
        "config": {
            "engine": "iav1_neural",
            "mode": "vod",
            "preset": 4,
            "crf": 18,
            "bit_depth": 10,
            "device": "auto",
            "range_mode": "full",
            "options": {
                "container": "mkv",
                "web_optimized": False,
                "preserve_metadata": True,
                "resolution_limit": "none",
                "keep_aspect": True,
                "deinterlace": "off",
                "denoise": "off",
                "sharpen": "off",
                "deblock": "off",
                "fps_mode": "same",
                "fps_pacing": "cfr",
                "tune": "auto",
                "fast_decode": 0,
                "create_chapters": True,
            },
        },
    },
    {
        "id": "factory_iav1_fast",
        "name": "IAV1 Rápido",
        "category": "Fábrica IAV1",
        "builtin": True,
        "description": "Alta velocidad con guía perceptual: MKV 10-bit, Preset 8, CRF 26. Sin escalado y pistas en Passthru.",
        "config": {
            "engine": "iav1_neural",
            "mode": "vod",
            "preset": 8,
            "crf": 26,
            "bit_depth": 10,
            "device": "auto",
            "range_mode": "full",
            "options": {
                "container": "mkv",
                "web_optimized": False,
                "preserve_metadata": True,
                "resolution_limit": "none",
                "keep_aspect": True,
                "deinterlace": "off",
                "denoise": "off",
                "sharpen": "off",
                "deblock": "off",
                "fps_mode": "same",
                "fps_pacing": "cfr",
                "tune": "auto",
                "fast_decode": 0,
                "create_chapters": True,
            },
        },
    },
    {
        "id": "factory_iav1_test_15s",
        "name": "IAV1 Prueba 15s",
        "category": "Fábrica IAV1",
        "builtin": True,
        "description": "Evaluación rápida de 0 a 15 s en configuración IAV1 General (MKV, Preset 6, CRF 24).",
        "config": {
            "engine": "iav1_neural",
            "mode": "vod",
            "preset": 6,
            "crf": 24,
            "bit_depth": 10,
            "device": "auto",
            "range_mode": "seconds",
            "range_start": 0,
            "range_end": 15,
            "options": {
                "container": "mkv",
                "web_optimized": False,
                "preserve_metadata": True,
                "resolution_limit": "none",
                "keep_aspect": True,
                "deinterlace": "off",
                "denoise": "off",
                "sharpen": "off",
                "deblock": "off",
                "fps_mode": "same",
                "fps_pacing": "cfr",
                "tune": "auto",
                "fast_decode": 0,
                "create_chapters": True,
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without GPU or heavy encoding)
# ---------------------------------------------------------------------------


def format_duration(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_color_badge(color: Any) -> str:
    """Map ColorInfo to a concise HandBrake-style color space badge."""
    hdr_val = str(getattr(color.hdr_format, "value", color.hdr_format) or "sdr").lower()
    if hdr_val == "dolby_vision":
        return "Dolby Vision"
    if hdr_val == "hdr10+":
        return "HDR10+"
    if hdr_val == "hdr10" or getattr(color, "is_pq", False):
        return "HDR10 PQ"
    if hdr_val == "hlg" or getattr(color, "is_hlg", False):
        return "HLG"
    primaries = (getattr(color, "color_primaries", None) or "bt709").lower()
    if "709" in primaries or primaries in {"unknown", "unspecified", ""}:
        return "SDR BT.709"
    return f"SDR {primaries.upper()}"


def get_model_info(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Inspect the active ONNX perceptual model file."""
    path = Path(model_path)
    if not path.is_file():
        return {
            "exists": False,
            "path": str(path),
            "filename": path.name,
            "size_bytes": 0,
            "size_mb": 0.0,
            "updated_utc": None,
            "updated_display": None,
            "status_label": "Modelo ONNX no encontrado",
        }

    stat = path.stat()
    mtime_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    mtime_local = datetime.fromtimestamp(stat.st_mtime)
    return {
        "exists": True,
        "path": str(path),
        "filename": path.name,
        "size_bytes": stat.st_size,
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "updated_utc": mtime_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_display": mtime_local.strftime("%Y-%m-%d %H:%M"),
        "status_label": "IAV1 General v0.2 listo",
    }


def suggest_output_path(
    input_path: Path,
    engine: str = "iav1_neural",
    container: str = "mkv",
) -> str:
    """Generate an automatic HandBrake-style output path next to the input video."""
    suffix_tag = "iav1" if engine != "svt_standard" else "svtav1"
    ext = container.lower().lstrip(".") if container else "mkv"
    if ext not in {"mkv", "mp4", "webm", "ivf"}:
        ext = "mkv"
    return str(input_path.with_name(f"{input_path.stem}_{suffix_tag}.{ext}"))


def parse_extended_ffprobe(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Parse audio tracks, subtitle tracks, and chapters from raw ffprobe JSON."""
    streams = payload.get("streams") or []
    audio_tracks: List[Dict[str, Any]] = []
    subtitle_tracks: List[Dict[str, Any]] = []
    audio_idx = 0
    sub_idx = 0

    for s in streams:
        ctype = str(s.get("codec_type") or "").lower()
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        lang = str(tags.get("language") or tags.get("LANGUAGE") or "und")
        title = str(tags.get("title") or tags.get("TITLE") or "")
        codec = str(s.get("codec_name") or "unknown").lower()

        if ctype == "audio":
            sr_raw = s.get("sample_rate")
            sr = int(sr_raw) if sr_raw and str(sr_raw).isdigit() else 48000
            br_raw = s.get("bit_rate") or tags.get("BPS")
            br_kbps = round(int(br_raw) / 1000.0) if br_raw and str(br_raw).isdigit() else None
            channels = int(s.get("channels") or 2)
            layout = str(s.get("channel_layout") or (f"{channels}ch"))
            audio_tracks.append(
                {
                    "index": int(s.get("index", audio_idx)),
                    "audio_index": audio_idx,
                    "codec": codec,
                    "language": lang,
                    "channels": channels,
                    "channel_layout": layout,
                    "sample_rate": sr,
                    "bitrate_kbps": br_kbps,
                    "title": title,
                    "default": bool(disp.get("default", 0)),
                    "forced": bool(disp.get("forced", 0)),
                }
            )
            audio_idx += 1
        elif ctype == "subtitle":
            subtitle_tracks.append(
                {
                    "index": int(s.get("index", sub_idx)),
                    "sub_index": sub_idx,
                    "codec": codec,
                    "language": lang,
                    "title": title,
                    "default": bool(disp.get("default", 0)),
                    "forced": bool(disp.get("forced", 0)),
                    "is_text": codec in _TEXT_SUB_CODECS,
                }
            )
            sub_idx += 1

    chapters: List[Dict[str, Any]] = []
    for i, ch in enumerate(payload.get("chapters") or [], start=1):
        try:
            start_sec = float(ch.get("start_time") or 0.0)
            end_sec = float(ch.get("end_time") or start_sec)
        except (TypeError, ValueError):
            start_sec, end_sec = 0.0, 0.0
        dur_sec = max(0.0, end_sec - start_sec)
        ch_tags = ch.get("tags") or {}
        ch_title = str(ch_tags.get("title") or ch_tags.get("TITLE") or f"Capítulo {i}")
        chapters.append(
            {
                "index": i,
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "duration_sec": round(dur_sec, 3),
                "start_formatted": format_duration(start_sec),
                "end_formatted": format_duration(end_sec),
                "duration_formatted": format_duration(dur_sec),
                "title": ch_title,
            }
        )

    return {
        "audio_tracks": audio_tracks,
        "subtitle_tracks": subtitle_tracks,
        "chapters": chapters,
    }


def _probe_streams_and_chapters(video_path: Path, ffprobe_bin: Path) -> Dict[str, Any]:
    """Run ffprobe to inspect audio tracks, subtitle tracks, and chapters safely."""
    cmd = [
        str(ffprobe_bin),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_chapters",
        str(video_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"audio_tracks": [], "subtitle_tracks": [], "chapters": []}
        payload = json.loads(proc.stdout)
        return parse_extended_ffprobe(payload)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        return {"audio_tracks": [], "subtitle_tracks": [], "chapters": []}


def detect_auto_crop(
    video_path: str | Path,
    *,
    width: int = 0,
    height: int = 0,
    duration_sec: float = 0.0,
    ffmpeg_exe: Path = DEFAULT_FFMPEG_EXE,
) -> Dict[str, int]:
    """Run a fast FFmpeg ``cropdetect`` pass to suggest top/bottom/left/right crop values."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video no encontrado: {path}")
    if not ffmpeg_exe.is_file():
        raise FileNotFoundError(f"ffmpeg.exe no encontrado en {ffmpeg_exe}")

    seek_sec = round(duration_sec * 0.25, 2) if duration_sec > 4.0 else 0.0
    cmd = [
        str(ffmpeg_exe),
        "-v",
        "info",
        "-ss",
        f"{seek_sec:.2f}",
        "-i",
        str(path),
        "-frames:v",
        "12",
        "-vf",
        "cropdetect=24:2:0",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
        creationflags=_NO_WINDOW_FLAGS,
    )
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", proc.stderr or "")
    if not matches:
        return {"top": 0, "bottom": 0, "left": 0, "right": 0}

    cw, ch, cx, cy = (int(v) for v in matches[-1])
    src_w = width if width > 0 else (cw + cx * 2)
    src_h = height if height > 0 else (ch + cy * 2)
    return {
        "top": max(0, cy),
        "bottom": max(0, src_h - ch - cy),
        "left": max(0, cx),
        "right": max(0, src_w - cw - cx),
    }


def inspect_media(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ``src.color_hdr.inspector.inspect_media``."""
    from src.color_hdr.inspector import inspect_media as _inspect_media

    return _inspect_media(*args, **kwargs)


def probe_media_file(
    video_path: str | Path,
    ffprobe_path: Optional[Path] = None,
    *,
    detect_crop: bool = False,
    ffmpeg_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Probe a local video file using bin/ffprobe.exe and IAV1's color inspector."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video no encontrado: {path}")

    ffprobe_bin = ffprobe_path or DEFAULT_FFPROBE_EXE
    if not ffprobe_bin.is_file():
        resolved = shutil.which("ffprobe")
        if resolved:
            ffprobe_bin = Path(resolved)
        else:
            raise FileNotFoundError(f"ffprobe no encontrado en {ffprobe_bin}")

    info = inspect_media(path, ffprobe_path=ffprobe_bin)
    ext = _probe_streams_and_chapters(path, ffprobe_bin)
    size_bytes = path.stat().st_size
    color = info.color

    auto_crop: Optional[Dict[str, int]] = None
    if detect_crop:
        try:
            auto_crop = detect_auto_crop(
                path,
                width=info.width,
                height=info.height,
                duration_sec=info.duration_sec,
                ffmpeg_exe=ffmpeg_path or DEFAULT_FFMPEG_EXE,
            )
        except Exception:
            auto_crop = {"top": 0, "bottom": 0, "left": 0, "right": 0}

    return {
        "path": str(path.resolve()),
        "filename": path.name,
        "stem": path.stem,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "codec_name": info.codec_name,
        "width": info.width,
        "height": info.height,
        "resolution": f"{info.width}×{info.height}",
        "fps": round(info.fps, 3),
        "fps_label": f"{info.fps:.3f}".rstrip("0").rstrip(".") + " fps",
        "duration_sec": round(info.duration_sec, 3),
        "duration_formatted": format_duration(info.duration_sec),
        "nb_frames": info.nb_frames,
        "bit_depth": color.bit_depth,
        "bit_depth_label": f"{color.bit_depth}-bit",
        "pix_fmt": color.pix_fmt,
        "hdr_format": color.hdr_format.value,
        "color_label": format_color_badge(color),
        "color_primaries": color.color_primaries,
        "color_transfer": color.color_transfer,
        "color_matrix": color.color_matrix,
        "color_range": color.color_range,
        "has_audio": info.has_audio or bool(ext["audio_tracks"]),
        "has_subtitles": info.has_subtitles or bool(ext["subtitle_tracks"]),
        "audio_tracks": ext["audio_tracks"],
        "subtitle_tracks": ext["subtitle_tracks"],
        "chapters": ext["chapters"],
        "auto_crop": auto_crop,
        "warnings": list(info.warnings),
        "default_output_path": suggest_output_path(path.resolve()),
    }


def list_sample_videos(
    custom_dir: Path = DEFAULT_CUSTOM_SAMPLES_DIR,
    synthetic_dir: Path = DEFAULT_SYNTHETIC_SAMPLES_DIR,
) -> List[Dict[str, Any]]:
    """List video clips available in custom_samples/ and synthetic_samples/."""
    items: List[Dict[str, Any]] = []
    for group_name, folder in (("custom_samples", custom_dir), ("synthetic_samples", synthetic_dir)):
        if not folder.is_dir():
            continue
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if entry.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
                continue
            size_mb = round(entry.stat().st_size / (1024 * 1024), 2)
            items.append(
                {
                    "group": group_name,
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "size_mb": size_mb,
                    "ext": entry.suffix.lower(),
                }
            )
    return items


def build_encode_command(
    params: Dict[str, Any],
    iav1_exe: Path = DEFAULT_IAV1_EXE,
) -> List[str]:
    """Build an exact ``iav1.exe encode`` CLI command from Studio UI parameters."""
    input_path = str(params.get("input_path") or "").strip()
    output_path = str(params.get("output_path") or "").strip()
    if not input_path:
        raise ValueError("input_path es obligatorio.")
    if not output_path:
        raise ValueError("output_path es obligatorio.")

    mode = str(params.get("mode") or "vod").lower()
    if mode not in {"vod", "live"}:
        raise ValueError(f"Modo inválido: {mode}")

    rate_control = str(params.get("rate_control") or "").strip().lower()
    if rate_control and rate_control not in {"auto", "capped_crf", "crf", "vbr", "cbr"}:
        raise ValueError(f"rate_control inválido: {rate_control}")
    if rate_control == "cbr":
        mode = "live"
    elif rate_control in {"capped_crf", "crf", "vbr"}:
        mode = "vod"

    engine = str(params.get("engine") or "iav1_neural").lower()
    if engine not in {"iav1_neural", "iav1_auto", "iav1_heuristic", "svt_standard"}:
        raise ValueError(f"Motor inválido: {engine}")

    bit_depth = int(params.get("bit_depth", 10))
    if bit_depth not in {8, 10}:
        raise ValueError(f"bit_depth inválido: {bit_depth}")

    device = str(params.get("device") or "auto").lower()
    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"device inválido: {device}")

    cmd: List[str] = [
        str(iav1_exe),
        "encode",
        input_path,
        "-o",
        output_path,
        "--mode",
        mode,
        "--bit-depth",
        str(bit_depth),
        "--device",
        device,
    ]

    if rate_control and rate_control != "auto":
        cmd.extend(["--rate-control", rate_control])

    preset = params.get("preset")
    if preset is not None and str(preset) != "":
        preset_int = int(preset)
        if not (-1 <= preset_int <= 13):
            raise ValueError(f"preset fuera de rango (-1..13): {preset_int}")
        cmd.extend(["--preset", str(preset_int)])

    effective_rc = rate_control if rate_control in {"capped_crf", "crf", "vbr", "cbr"} else (
        "cbr" if mode == "live" else "crf"
    )
    if effective_rc == "capped_crf":
        crf = params.get("crf")
        if crf is not None and str(crf) != "":
            crf_int = int(crf)
            if not (1 <= crf_int <= 70):
                raise ValueError(f"crf fuera de rango (1..70): {crf_int}")
            cmd.extend(["--crf", str(crf_int)])
        mbr = params.get("max_bitrate")
        if mbr is None or str(mbr) == "":
            mbr = params.get("bitrate")
        if mbr is not None and str(mbr) != "":
            mbr_int = int(mbr)
            if not (200 <= mbr_int <= 100000):
                raise ValueError(f"bitrate máximo fuera de rango (200..100000 kbps): {mbr_int}")
            cmd.extend(["--max-bitrate", str(mbr_int)])
    elif effective_rc == "crf":
        crf = params.get("crf")
        if crf is not None and str(crf) != "":
            crf_int = int(crf)
            if not (1 <= crf_int <= 70):
                raise ValueError(f"crf fuera de rango (1..70): {crf_int}")
            cmd.extend(["--crf", str(crf_int)])
    elif effective_rc == "vbr":
        bitrate = params.get("bitrate")
        if bitrate is not None and str(bitrate) != "":
            bitrate_int = int(bitrate)
            if not (200 <= bitrate_int <= 100000):
                raise ValueError(f"bitrate fuera de rango (200..100000 kbps): {bitrate_int}")
            cmd.extend(["--bitrate", str(bitrate_int)])
        passes_raw = params.get("passes")
        if passes_raw is not None and str(passes_raw) != "":
            passes_int = int(passes_raw)
            if passes_int not in {1, 2}:
                raise ValueError(f"passes inválido (1 o 2): {passes_int}")
            if passes_int == 2:
                cmd.extend(["--passes", "2"])
    else:
        bitrate = params.get("bitrate")
        if bitrate is not None and str(bitrate) != "":
            bitrate_int = int(bitrate)
            if not (200 <= bitrate_int <= 100000):
                raise ValueError(f"bitrate fuera de rango (200..100000 kbps): {bitrate_int}")
            cmd.extend(["--bitrate", str(bitrate_int)])

    roi_strength = str(params.get("roi_strength") or "").strip().lower().rstrip("%")
    if roi_strength:
        if roi_strength not in {"auto", "100", "75", "50"}:
            raise ValueError(f"roi_strength inválido: {roi_strength}")
        cmd.extend(["--roi-strength", roi_strength])

    hwaccel = str(params.get("hwaccel") or "").strip().lower()
    if hwaccel:
        if hwaccel not in {"auto", "cuda", "cpu"}:
            raise ValueError(f"hwaccel inválido: {hwaccel}")
        cmd.extend(["--hwaccel", hwaccel])

    range_mode = str(params.get("range_mode") or "full").strip().lower()
    if range_mode in {"seconds", "chapters"}:
        r_start = float(params.get("range_start", 0.0))
        r_end = float(params.get("range_end", 0.0))
        if r_start < 0:
            raise ValueError("El segundo inicial del rango no puede ser negativo.")
        if r_end <= r_start:
            raise ValueError("El segundo final del rango debe ser mayor que el inicial.")

    if params.get("archival_12bit"):
        cmd.append("--archival-12bit")

    if engine == "svt_standard":
        cmd.extend(["--no-roi", "--no-psy"])
    elif engine == "iav1_neural":
        cmd.extend(["--analyzer", "neural"])
    elif engine == "iav1_heuristic":
        cmd.extend(["--analyzer", "heuristic"])
    else:
        cmd.extend(["--analyzer", "auto"])

    model_path = str(params.get("model_path") or "").strip()
    if model_path and engine != "svt_standard":
        cmd.extend(["--model-path", model_path])

    options_json = str(params.get("options_json") or "").strip()
    if options_json:
        cmd.extend(["--options-json", options_json])

    return cmd


def build_benchmark_command(
    params: Dict[str, Any],
    iav1_exe: Path = DEFAULT_IAV1_EXE,
) -> List[str]:
    """Build an exact ``iav1.exe benchmark`` CLI command from Studio UI parameters."""
    input_path = str(params.get("input_path") or "").strip()
    if not input_path:
        raise ValueError("input_path es obligatorio para benchmark.")

    raw_crfs = params.get("crfs", "30")
    if isinstance(raw_crfs, list):
        crf_vals = [int(c) for c in raw_crfs]
    else:
        crf_vals = [int(x.strip()) for x in str(raw_crfs).split(",") if x.strip()]
    if not crf_vals:
        raise ValueError("Debe indicar al menos un valor CRF.")
    for c in crf_vals:
        if not (1 <= c <= 70):
            raise ValueError(f"CRF fuera de rango (1..70): {c}")

    preset = int(params.get("preset", 8))
    if not (-1 <= preset <= 13):
        raise ValueError(f"preset fuera de rango (-1..13): {preset}")

    mode = str(params.get("mode") or "vod").lower()
    if mode not in {"vod", "live"}:
        raise ValueError(f"Modo inválido: {mode}")

    bit_depth = int(params.get("bit_depth", 10))
    if bit_depth not in {8, 10}:
        raise ValueError(f"bit_depth inválido: {bit_depth}")

    device = str(params.get("device") or "auto").lower()
    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"device inválido: {device}")

    output_dir = str(params.get("output_dir") or DEFAULT_BENCH_RESULTS_DIR)

    cmd: List[str] = [
        str(iav1_exe),
        "benchmark",
        input_path,
        "--crfs",
        ",".join(str(c) for c in crf_vals),
        "--preset",
        str(preset),
        "--mode",
        mode,
        "--bit-depth",
        str(bit_depth),
        "--device",
        device,
        "--output-dir",
        output_dir,
    ]

    save_videos_dir = params.get("save_videos_dir")
    if save_videos_dir:
        cmd.extend(["--save-videos-dir", str(save_videos_dir)])

    model_path = str(params.get("model_path") or "").strip()
    if model_path:
        cmd.extend(["--model-path", model_path])

    return cmd


def _avg_non_null(values: Sequence[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 3)


def parse_benchmark_report(
    report_data: Dict[str, Any],
    source_label: Optional[str] = None,
    original_video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse ``benchmark_*.json`` output into structured Studio cards, deltas, and chart data."""
    std_points = list(report_data.get("standard_points") or [])
    iav1_points = list(report_data.get("iav1_points") or [])

    std_by_crf = {int(p["crf"]): p for p in std_points if "crf" in p}
    iav1_by_crf = {int(p["crf"]): p for p in iav1_points if "crf" in p}
    all_crfs = sorted(set(std_by_crf.keys()) | set(iav1_by_crf.keys()))

    pairs: List[Dict[str, Any]] = []
    comparison_videos: List[Dict[str, str]] = []

    input_path = original_video_path or str(report_data.get("input_path") or "")
    clip_name = source_label or (Path(input_path).name if input_path else "Clip")
    if input_path:
        comparison_videos.append({"label": f"Original ({clip_name})", "path": input_path})

    for crf in all_crfs:
        sp = std_by_crf.get(crf)
        ip = iav1_by_crf.get(crf)

        std_ss2 = sp.get("ssimulacra2") if sp else None
        iav1_ss2 = ip.get("ssimulacra2") if ip else None
        ss2_delta = (
            round(float(iav1_ss2) - float(std_ss2), 3)
            if (std_ss2 is not None and iav1_ss2 is not None)
            else None
        )

        std_br = float(sp["bitrate_kbps"]) if (sp and sp.get("bitrate_kbps") is not None) else None
        iav1_br = float(ip["bitrate_kbps"]) if (ip and ip.get("bitrate_kbps") is not None) else None
        br_delta_pct = (
            round(((iav1_br - std_br) / std_br) * 100.0, 2)
            if (std_br and iav1_br is not None)
            else None
        )

        std_mb = float(sp["size_mb"]) if (sp and sp.get("size_mb") is not None) else None
        iav1_mb = float(ip["size_mb"]) if (ip and ip.get("size_mb") is not None) else None
        mb_delta_pct = (
            round(((iav1_mb - std_mb) / std_mb) * 100.0, 2)
            if (std_mb and iav1_mb is not None)
            else None
        )

        std_time = float(sp["elapsed_sec"]) if (sp and sp.get("elapsed_sec") is not None) else None
        iav1_time = float(ip["elapsed_sec"]) if (ip and ip.get("elapsed_sec") is not None) else None
        time_delta = (
            round(iav1_time - std_time, 2)
            if (std_time is not None and iav1_time is not None)
            else None
        )

        std_video = sp.get("output_path") if sp else None
        iav1_video = ip.get("output_path") if ip else None
        if std_video:
            comparison_videos.append({"label": f"SVT-AV1 Estándar (CRF {crf})", "path": str(std_video)})
        if iav1_video:
            comparison_videos.append({"label": f"IAV1 Neural (CRF {crf})", "path": str(iav1_video)})

        pairs.append(
            {
                "crf": crf,
                "std": sp,
                "iav1": ip,
                "ssimulacra2_delta": ss2_delta,
                "bitrate_delta_pct": br_delta_pct,
                "size_delta_pct": mb_delta_pct,
                "time_delta_sec": time_delta,
            }
        )

    avg_std_ss2 = _avg_non_null([p.get("ssimulacra2") for p in std_points])
    avg_iav1_ss2 = _avg_non_null([p.get("ssimulacra2") for p in iav1_points])
    avg_ss2_delta = (
        round(avg_iav1_ss2 - avg_std_ss2, 3)
        if (avg_std_ss2 is not None and avg_iav1_ss2 is not None)
        else None
    )

    avg_std_br = _avg_non_null([p.get("bitrate_kbps") for p in std_points])
    avg_iav1_br = _avg_non_null([p.get("bitrate_kbps") for p in iav1_points])
    avg_br_delta_pct = (
        round(((avg_iav1_br - avg_std_br) / avg_std_br) * 100.0, 2)
        if (avg_std_br and avg_iav1_br is not None)
        else None
    )

    avg_std_mb = _avg_non_null([p.get("size_mb") for p in std_points])
    avg_iav1_mb = _avg_non_null([p.get("size_mb") for p in iav1_points])
    avg_mb_delta_pct = (
        round(((avg_iav1_mb - avg_std_mb) / avg_std_mb) * 100.0, 2)
        if (avg_std_mb and avg_iav1_mb is not None)
        else None
    )

    total_std_time = round(sum(float(p.get("elapsed_sec") or 0.0) for p in std_points), 2)
    total_iav1_time = round(sum(float(p.get("elapsed_sec") or 0.0) for p in iav1_points), 2)

    return {
        "clip_name": clip_name,
        "input_path": input_path,
        "mode": report_data.get("mode", "vod"),
        "preset": report_data.get("preset", 8),
        "crfs": all_crfs,
        "timestamp_utc": report_data.get("timestamp_utc")
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "std_ssimulacra2": avg_std_ss2,
            "iav1_ssimulacra2": avg_iav1_ss2,
            "ssimulacra2_delta": avg_ss2_delta,
            "std_bitrate_kbps": avg_std_br,
            "iav1_bitrate_kbps": avg_iav1_br,
            "bitrate_delta_pct": avg_br_delta_pct,
            "std_size_mb": avg_std_mb,
            "iav1_size_mb": avg_iav1_mb,
            "size_delta_pct": avg_mb_delta_pct,
            "std_time_sec": total_std_time,
            "iav1_time_sec": total_iav1_time,
            "time_delta_sec": round(total_iav1_time - total_std_time, 2),
            "bd_rate_ssimulacra2_pct": report_data.get("bd_rate_ssimulacra2_pct"),
            "bd_rate_vmaf_neg_pct": report_data.get("bd_rate_vmaf_neg_pct"),
            "bd_rate_psnr_pct": report_data.get("bd_rate_psnr_pct"),
            "bd_rate_ssim_pct": report_data.get("bd_rate_ssim_pct"),
        },
        "pairs": pairs,
        "comparison_videos": comparison_videos,
    }


class BenchmarkHistoryStore:
    """Thread-safe JSON persistence for Studio benchmark history."""

    def __init__(self, history_path: Path = DEFAULT_HISTORY_PATH) -> None:
        self.history_path = Path(history_path)
        self._lock = threading.Lock()

    def load(self) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.history_path.is_file():
                return []
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                return data if isinstance(data, list) else []
            except (OSError, json.JSONDecodeError):
                return []

    def append(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            entries: List[Dict[str, Any]] = []
            if self.history_path.is_file():
                try:
                    existing = json.loads(self.history_path.read_text(encoding="utf-8"))
                    if isinstance(existing, list):
                        entries = existing
                except (OSError, json.JSONDecodeError):
                    entries = []

            record = dict(entry)
            record.setdefault("id", uuid.uuid4().hex[:10])
            record.setdefault(
                "recorded_utc",
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
            entries.insert(0, record)
            entries = entries[:100]

            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = self.history_path.with_suffix(".json.tmp")
            tmp_file.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_file.replace(self.history_path)
            return record

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            if not self.history_path.is_file():
                return False
            try:
                existing = json.loads(self.history_path.read_text(encoding="utf-8"))
                if not isinstance(existing, list):
                    return False
            except (OSError, json.JSONDecodeError):
                return False

            new_list = [e for e in existing if e.get("id") != entry_id]
            if len(new_list) == len(existing):
                return False

            self.history_path.write_text(
                json.dumps(new_list, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return True


class StudioQueueStore:
    """Thread-safe JSON persistence for the IAV1 Studio encoding queue."""

    def __init__(self, queue_path: Path = DEFAULT_QUEUE_PATH) -> None:
        self.queue_path = Path(queue_path)
        self._lock = threading.Lock()

    def _read_unlocked(self) -> List[Dict[str, Any]]:
        if not self.queue_path.is_file():
            return []
        try:
            data = json.loads(self.queue_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_unlocked(self, items: List[Dict[str, Any]]) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.queue_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.queue_path)

    def list_items(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(x) for x in self._read_unlocked()]

    def add(self, payload: Dict[str, Any], title: Optional[str] = None) -> Dict[str, Any]:
        # Validate core encode parameters before enqueueing
        build_encode_command(payload)
        with self._lock:
            items = self._read_unlocked()
            in_name = Path(str(payload.get("input_path", ""))).name or "video"
            out_name = Path(str(payload.get("output_path", ""))).name or "output.mkv"
            item = {
                "id": uuid.uuid4().hex[:10],
                "title": title or f"{in_name} → {out_name}",
                "status": "pending",
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "payload": dict(payload),
                "error": None,
                "result": None,
            }
            items.append(item)
            self._write_unlocked(items)
            return dict(item)

    def remove(self, item_id: str) -> bool:
        with self._lock:
            items = self._read_unlocked()
            new_items = [x for x in items if x.get("id") != item_id]
            if len(new_items) == len(items):
                return False
            self._write_unlocked(new_items)
            return True

    def reorder(self, item_id: Optional[str] = None, direction: Optional[str] = None, order: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = self._read_unlocked()
            if isinstance(order, list) and order:
                by_id = {x["id"]: x for x in items if "id" in x}
                reordered = [by_id[i] for i in order if i in by_id]
                remaining = [x for x in items if x.get("id") not in set(order)]
                items = reordered + remaining
            elif item_id and direction in {"up", "down"}:
                idx = next((i for i, x in enumerate(items) if x.get("id") == item_id), -1)
                if idx >= 0:
                    target = idx - 1 if direction == "up" else idx + 1
                    if 0 <= target < len(items):
                        items[idx], items[target] = items[target], items[idx]
            self._write_unlocked(items)
            return [dict(x) for x in items]

    def update_status(
        self,
        item_id: str,
        status: str,
        *,
        error: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            items = self._read_unlocked()
            updated = None
            for item in items:
                if item.get("id") == item_id:
                    item["status"] = status
                    if error is not None:
                        item["error"] = error
                    if result is not None:
                        item["result"] = result
                    updated = dict(item)
                    break
            if updated is not None:
                self._write_unlocked(items)
            return updated

    def clear(self, mode: str = "completed") -> int:
        with self._lock:
            items = self._read_unlocked()
            if mode == "all":
                new_items = [x for x in items if x.get("status") == "running"]
            else:
                new_items = [x for x in items if x.get("status") not in {"completed", "failed", "cancelled"}]
            removed = len(items) - len(new_items)
            self._write_unlocked(new_items)
            return removed


class StudioPresetStore:
    """Thread-safe JSON persistence for custom IAV1 Studio presets + built-in factory presets."""

    def __init__(self, presets_path: Path = DEFAULT_PRESETS_PATH) -> None:
        self.presets_path = Path(presets_path)
        self._lock = threading.Lock()

    def _read_custom_unlocked(self) -> List[Dict[str, Any]]:
        if not self.presets_path.is_file():
            return []
        try:
            data = json.loads(self.presets_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_custom_unlocked(self, items: List[Dict[str, Any]]) -> None:
        self.presets_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.presets_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.presets_path)

    def list_presets(self) -> List[Dict[str, Any]]:
        with self._lock:
            custom = self._read_custom_unlocked()
            return [dict(p) for p in FACTORY_PRESETS] + [dict(p) for p in custom]

    def save(self, name: str, config: Dict[str, Any], description: str = "") -> Dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("El nombre del preajuste es obligatorio.")
        if not isinstance(config, dict):
            raise ValueError("La configuración del preajuste debe ser un objeto JSON.")
        with self._lock:
            custom = self._read_custom_unlocked()
            existing_idx = next(
                (i for i, p in enumerate(custom) if str(p.get("name", "")).lower() == clean_name.lower()),
                -1,
            )
            preset_obj = {
                "id": custom[existing_idx]["id"] if existing_idx >= 0 else f"user_{uuid.uuid4().hex[:8]}",
                "name": clean_name,
                "category": "Personalizados",
                "builtin": False,
                "description": (description or "").strip() or "Preajuste personalizado de IAV1 Studio.",
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "config": dict(config),
            }
            if existing_idx >= 0:
                custom[existing_idx] = preset_obj
            else:
                custom.append(preset_obj)
            self._write_custom_unlocked(custom)
            return dict(preset_obj)

    def delete(self, preset_id: str) -> bool:
        if any(p["id"] == preset_id for p in FACTORY_PRESETS):
            raise ValueError("No se pueden eliminar los preajustes de fábrica de IAV1.")
        with self._lock:
            custom = self._read_custom_unlocked()
            new_custom = [p for p in custom if p.get("id") != preset_id]
            if len(new_custom) == len(custom):
                return False
            self._write_custom_unlocked(new_custom)
            return True


# ---------------------------------------------------------------------------
# FFmpeg utilities (trimming, 10-frame preview & lossless PNG extraction)
# ---------------------------------------------------------------------------


def cleanup_directory(folder: Path, keep_latest: int = 0) -> None:
    """Delete files and preview_* subfolders in a temp directory."""
    if not folder.is_dir():
        return
    files = sorted(
        (p for p in folder.iterdir() if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_file in files[keep_latest:]:
        try:
            old_file.unlink(missing_ok=True)
        except OSError:
            pass

    preview_dirs = sorted(
        (p for p in folder.iterdir() if p.is_dir() and p.name.startswith("preview_")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    keep_dirs = 0 if keep_latest == 0 else min(2, keep_latest)
    for old_dir in preview_dirs[keep_dirs:]:
        shutil.rmtree(old_dir, ignore_errors=True)


def extract_preview_frames(
    video_path: str | Path,
    *,
    count: int = 10,
    duration_sec: float = 0.0,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    ffmpeg_exe: Path = DEFAULT_FFMPEG_EXE,
) -> Dict[str, Any]:
    """Extract up to ``count`` evenly distributed preview frames for the Summary viewer."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video no encontrado: {path}")
    if not ffmpeg_exe.is_file():
        raise FileNotFoundError(f"ffmpeg.exe no encontrado en {ffmpeg_exe}")

    n_frames = max(1, min(10, int(count)))
    frames_dir.mkdir(parents=True, exist_ok=True)
    cleanup_directory(frames_dir, keep_latest=8)

    session = f"preview_{uuid.uuid4().hex[:8]}"
    out_dir = frames_dir / session
    out_dir.mkdir(parents=True, exist_ok=True)

    dur = max(0.0, float(duration_sec))
    if dur <= 0.5:
        timestamps = [0.0]
    else:
        start = dur * 0.05
        end = dur * 0.95
        if n_frames == 1 or end <= start:
            timestamps = [round(dur * 0.5, 3)]
        else:
            step = (end - start) / float(n_frames - 1)
            timestamps = [round(start + i * step, 3) for i in range(n_frames)]

    def _extract_one(idx_ts: Tuple[int, float]) -> Optional[Dict[str, Any]]:
        idx, ts = idx_ts
        fname = f"frame_{idx:02d}.jpg"
        dst = out_dir / fname
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-v",
            "error",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            "scale='min(960,iw)':-2",
            "-q:v",
            "3",
            str(dst),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
            creationflags=_NO_WINDOW_FLAGS,
        )
        if res.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            return {
                "timestamp_sec": ts,
                "timestamp_formatted": format_duration(ts),
                "url": f"/api/preview-frame/{session}/{fname}",
            }
        return None

    workers = max(1, min(4, len(timestamps)))
    if workers == 1:
        raw_results = [_extract_one((1, timestamps[0]))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            raw_results = list(pool.map(_extract_one, enumerate(timestamps, start=1)))

    extracted: List[Dict[str, Any]] = []
    for item in raw_results:
        if item is not None:
            item["index"] = len(extracted) + 1
            extracted.append(item)

    if not extracted:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise RuntimeError("No se pudieron extraer fotogramas de previsualización.")

    return {
        "session": session,
        "total": len(extracted),
        "frames": extracted,
    }


def trim_clip_range(
    input_path: Path,
    start_sec: float,
    end_sec: float,
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    ffmpeg_exe: Path = DEFAULT_FFMPEG_EXE,
    proc_callback: Optional[Any] = None,
) -> Path:
    """Trim an exact time slice [start_sec, end_sec] into a temporary lossless clip preserving audio/subs."""
    if start_sec < 0:
        raise ValueError("El segundo inicial debe ser >= 0.")
    if end_sec <= start_sec:
        raise ValueError("El segundo final debe ser mayor que el inicial.")
    if not ffmpeg_exe.is_file():
        raise FileNotFoundError(f"ffmpeg.exe no encontrado en {ffmpeg_exe}")

    clips_dir.mkdir(parents=True, exist_ok=True)
    duration = round(end_sec - start_sec, 3)
    tag = uuid.uuid4().hex[:8]

    def _run_cancellable(cmd: List[str]) -> Tuple[int, str]:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW_FLAGS,
        )
        if callable(proc_callback):
            proc_callback(proc)
        try:
            _, err = proc.communicate()
            return int(proc.returncode or 0), err or ""
        finally:
            if callable(proc_callback):
                proc_callback(None)

    # Two-stage hybrid seek: fast coarse input seek (>5s) + frame/audio-accurate output seek
    coarse_seek = max(0.0, start_sec - 5.0) if start_sec > 5.0 else 0.0
    fine_seek = start_sec - coarse_seek
    pre_input_args = ["-ss", f"{coarse_seek:.3f}"] if coarse_seek > 0.0 else []
    post_input_args = ["-ss", f"{fine_seek:.3f}", "-t", f"{duration:.3f}"]

    if input_path.suffix.lower() == ".y4m":
        out_path = clips_dir / f"{input_path.stem}_slice_{tag}.y4m"
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-v",
            "error",
            *pre_input_args,
            "-i",
            str(input_path),
            *post_input_args,
            "-f",
            "yuv4mpegpipe",
            str(out_path),
        ]
        rc, err = _run_cancellable(cmd)
        if rc != 0 or not out_path.is_file():
            raise RuntimeError(f"Error recortando Y4M: {err.strip()}")
        return out_path

    # Frame-accurate lossless FFV1 slice preserving exact duration, bit depth, colorimetry, and audio/sub passthrough
    out_mkv = clips_dir / f"{input_path.stem}_slice_{tag}.mkv"
    cmd_exact = [
        str(ffmpeg_exe),
        "-y",
        "-v",
        "error",
        *pre_input_args,
        "-i",
        str(input_path),
        *post_input_args,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map",
        "0:s?",
        "-c:v",
        "ffv1",
        "-level",
        "3",
        "-g",
        "1",
        "-c:a",
        "copy",
        "-c:s",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(out_mkv),
    ]
    rc, err = _run_cancellable(cmd_exact)
    if rc == 0 and out_mkv.is_file() and out_mkv.stat().st_size > 0:
        return out_mkv

    # Fallback without subtitle stream copy (e.g. mov_text in MP4 -> MKV incompatibilities)
    cmd_fallback = [
        str(ffmpeg_exe),
        "-y",
        "-v",
        "error",
        *pre_input_args,
        "-i",
        str(input_path),
        *post_input_args,
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "ffv1",
        "-level",
        "3",
        "-g",
        "1",
        "-c:a",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(out_mkv),
    ]
    rc2, err2 = _run_cancellable(cmd_fallback)
    if rc2 != 0 or not out_mkv.is_file():
        raise RuntimeError(f"Error recortando fragmento: {(err2 or err).strip()}")
    return out_mkv


def extract_comparison_frames(
    video_a: str | Path,
    video_b: str | Path,
    timestamp_sec: float,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    ffmpeg_exe: Path = DEFAULT_FFMPEG_EXE,
) -> Dict[str, Any]:
    """Extract lossless PNG frames from two videos at the exact timestamp."""
    path_a = Path(video_a)
    path_b = Path(video_b)
    if not path_a.is_file():
        raise FileNotFoundError(f"Video A no encontrado: {path_a}")
    if not path_b.is_file():
        raise FileNotFoundError(f"Video B no encontrado: {path_b}")
    if timestamp_sec < 0:
        raise ValueError("El segundo debe ser >= 0.")
    if not ffmpeg_exe.is_file():
        raise FileNotFoundError(f"ffmpeg.exe no encontrado en {ffmpeg_exe}")

    frames_dir.mkdir(parents=True, exist_ok=True)
    cleanup_directory(frames_dir, keep_latest=8)

    token = uuid.uuid4().hex[:8]
    out_a = frames_dir / f"frame_a_{token}.png"
    out_b = frames_dir / f"frame_b_{token}.png"

    def _extract_pair_one(args: Tuple[str, Path, Path]) -> None:
        label, src, dst = args
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-v",
            "error",
            "-ss",
            f"{timestamp_sec:.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-c:v",
            "png",
            str(dst),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        if res.returncode != 0 or not dst.is_file():
            raise RuntimeError(
                f"No se pudo extraer fotograma del Video {label} en {timestamp_sec:.2f}s: {res.stderr.strip()}"
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_extract_pair_one, (("A", path_a, out_a), ("B", path_b, out_b))))

    return {
        "timestamp_sec": round(timestamp_sec, 3),
        "frame_a_url": f"/api/frame/{out_a.name}",
        "frame_b_url": f"/api/frame/{out_b.name}",
        "video_a_name": path_a.name,
        "video_b_name": path_b.name,
    }


# ---------------------------------------------------------------------------
# Native Windows File/Folder Pickers (tkinter on safe serialized thread)
# ---------------------------------------------------------------------------


def pick_native_file(
    mode: str = "open",
    initial_dir: Optional[str] = None,
    default_name: Optional[str] = None,
    title: Optional[str] = None,
) -> Optional[str]:
    """Open native Windows file dialog without copying large video files."""
    import tkinter as tk
    from tkinter import filedialog

    init_dir = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else str(PROJECT_ROOT)
    filetypes = [
        ("Videos compatibles", "*.mkv *.mp4 *.mov *.y4m *.avi *.webm *.ts *.m2ts *.ivf"),
        ("Matroska (*.mkv)", "*.mkv"),
        ("MP4 / MOV (*.mp4 *.mov)", "*.mp4 *.mov"),
        ("Y4M Raw (*.y4m)", "*.y4m"),
        ("Todos los archivos", "*.*"),
    ]

    with _TK_LOCK:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            root.update()
            if mode == "save":
                chosen = filedialog.asksaveasfilename(
                    parent=root,
                    title=title or "Guardar video codificado como...",
                    initialdir=init_dir,
                    initialfile=default_name or "output_iav1.mkv",
                    defaultextension=".mkv",
                    filetypes=[
                        ("Matroska (*.mkv)", "*.mkv"),
                        ("MP4 (*.mp4)", "*.mp4"),
                        ("WebM (*.webm)", "*.webm"),
                        ("IVF (*.ivf)", "*.ivf"),
                    ],
                )
            elif mode == "subtitle":
                chosen = filedialog.askopenfilename(
                    parent=root,
                    title=title or "Importar subtítulo externo (.srt, .ass, .vtt)",
                    initialdir=init_dir,
                    filetypes=[
                        ("Subtítulos (*.srt *.ass *.ssa *.vtt)", "*.srt *.ass *.ssa *.vtt"),
                        ("Todos los archivos", "*.*"),
                    ],
                )
            else:
                chosen = filedialog.askopenfilename(
                    parent=root,
                    title=title or "Abrir video para IAV1 Studio",
                    initialdir=init_dir,
                    filetypes=filetypes,
                )
            return str(Path(chosen)) if chosen else None
        finally:
            root.destroy()


def pick_native_folder(
    initial_dir: Optional[str] = None,
    title: Optional[str] = None,
) -> Optional[str]:
    """Open native Windows folder picker dialog."""
    import tkinter as tk
    from tkinter import filedialog

    init_dir = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else str(PROJECT_ROOT)
    with _TK_LOCK:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            root.update()
            chosen = filedialog.askdirectory(
                parent=root,
                title=title or "Seleccionar carpeta de salida",
                initialdir=init_dir,
            )
            return str(Path(chosen)) if chosen else None
        finally:
            root.destroy()


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Cleanly terminate a subprocess and all of its child processes (FFmpeg/SVT-AV1)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=5.0,
                check=False,
            )
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            return
        except Exception:
            pass
    try:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    except OSError:
        pass


class StudioDesktopApi:
    """JS-exposed native desktop API for pywebview file/folder dialogs with tkinter fallback."""

    def __init__(self) -> None:
        self._window: Any = None

    def attach_window(self, window: Any) -> None:
        self._window = window

    def pick_file(
        self,
        mode: str = "open",
        initial_dir: Optional[str] = None,
        default_name: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Optional[str]:
        if self._window is not None:
            try:
                import webview  # type: ignore[import-not-found]

                init_dir = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else str(PROJECT_ROOT)
                dlg_enum = getattr(webview, "FileDialog", None)
                if mode == "save":
                    dlg_type = dlg_enum.SAVE if dlg_enum is not None else getattr(webview, "SAVE_DIALOG", 30)
                    res = self._window.create_file_dialog(
                        dlg_type,
                        directory=init_dir,
                        save_filename=default_name or "output_iav1.mkv",
                        file_types=(
                            "Matroska (*.mkv)",
                            "MP4 (*.mp4)",
                            "WebM (*.webm)",
                            "IVF (*.ivf)",
                        ),
                    )
                elif mode == "subtitle":
                    dlg_type = dlg_enum.OPEN if dlg_enum is not None else getattr(webview, "OPEN_DIALOG", 10)
                    res = self._window.create_file_dialog(
                        dlg_type,
                        directory=init_dir,
                        allow_multiple=False,
                        file_types=(
                            "Subtítulos (*.srt;*.ass;*.ssa;*.vtt)",
                            "Todos los archivos (*.*)",
                        ),
                    )
                else:
                    dlg_type = dlg_enum.OPEN if dlg_enum is not None else getattr(webview, "OPEN_DIALOG", 10)
                    res = self._window.create_file_dialog(
                        dlg_type,
                        directory=init_dir,
                        allow_multiple=False,
                        file_types=(
                            "Videos compatibles (*.mkv;*.mp4;*.mov;*.y4m;*.avi;*.webm;*.ts;*.m2ts;*.ivf)",
                            "Todos los archivos (*.*)",
                        ),
                    )
                if isinstance(res, (list, tuple)):
                    chosen = res[0] if res else None
                else:
                    chosen = res
                return str(Path(chosen)) if chosen else None
            except Exception:
                pass
        return pick_native_file(
            mode=mode,
            initial_dir=initial_dir,
            default_name=default_name,
            title=title,
        )

    def pick_folder(
        self,
        initial_dir: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Optional[str]:
        if self._window is not None:
            try:
                import webview  # type: ignore[import-not-found]

                init_dir = initial_dir if (initial_dir and Path(initial_dir).is_dir()) else str(PROJECT_ROOT)
                dlg_enum = getattr(webview, "FileDialog", None)
                dlg_type = dlg_enum.FOLDER if dlg_enum is not None else getattr(webview, "FOLDER_DIALOG", 20)
                res = self._window.create_file_dialog(dlg_type, directory=init_dir)
                if isinstance(res, (list, tuple)):
                    chosen = res[0] if res else None
                else:
                    chosen = res
                return str(Path(chosen)) if chosen else None
            except Exception:
                pass
        return pick_native_folder(initial_dir=initial_dir, title=title)


def open_folder_in_explorer(folder: Path) -> str:
    """Create folder if needed and open it in the native OS file explorer."""
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(target.resolve()))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target.resolve())])
    else:
        subprocess.Popen(["xdg-open", str(target.resolve())])
    return str(target.resolve())


# ---------------------------------------------------------------------------
# Subprocess Job Manager (real .venv\Scripts\iav1.exe execution)
# ---------------------------------------------------------------------------


class StudioJobManager:
    """Manages active IAV1 encode/benchmark subprocesses with live progress and logs."""

    def __init__(
        self,
        history_store: BenchmarkHistoryStore,
        iav1_exe: Path = DEFAULT_IAV1_EXE,
        ffmpeg_exe: Path = DEFAULT_FFMPEG_EXE,
        clips_dir: Path = DEFAULT_CLIPS_DIR,
        bench_videos_dir: Path = DEFAULT_BENCH_VIDEOS_DIR,
        bench_results_dir: Path = DEFAULT_BENCH_RESULTS_DIR,
        active_model_path: Path = DEFAULT_MODEL_PATH,
        releases_dir: Path = DEFAULT_RELEASES_DIR,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        queue_store: Optional[StudioQueueStore] = None,
    ) -> None:
        self.history_store = history_store
        self.queue_store = queue_store
        self.iav1_exe = Path(iav1_exe)
        self.ffmpeg_exe = Path(ffmpeg_exe)
        self.clips_dir = Path(clips_dir)
        self.bench_videos_dir = Path(bench_videos_dir)
        self.bench_results_dir = Path(bench_results_dir)
        self.active_model_path = Path(active_model_path)
        self.releases_dir = Path(releases_dir)
        self.manifest_path = Path(manifest_path)

        self._lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[str]] = None
        self._cancel_requested = False
        self._recent_videos: List[Dict[str, str]] = []
        self._log_seq: int = 0
        self._logged_accelerator: Optional[str] = None
        self._state: Dict[str, Any] = {
            "status": "idle",
            "job_id": None,
            "job_type": None,
            "stage": "Listo",
            "progress": 0.0,
            "percent": 0.0,
            "current_frame": 0,
            "total_frames": 0,
            "fps": 0.0,
            "speed_x": None,
            "source_fps": None,
            "eta_sec": None,
            "indeterminate": False,
            "elapsed_sec": 0.0,
            "started_at": None,
            "command": [],
            "logs": [],
            "log_count": 0,
            "accelerator": None,
            "result": None,
            "error": None,
        }

    def register_recent_video(self, label: str, path: str) -> None:
        with self._lock:
            self._recent_videos = [v for v in self._recent_videos if v["path"] != path]
            self._recent_videos.insert(0, {"label": label, "path": path})
            self._recent_videos = self._recent_videos[:20]

    def get_status(self, since_log: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["log_count"] = self._log_seq
            if since_log is not None and since_log == self._log_seq:
                snap["logs"] = None
            else:
                snap["logs"] = list(self._state["logs"])
            snap["recent_videos"] = list(self._recent_videos)
            if snap["status"] == "running" and snap["started_at"]:
                snap["elapsed_sec"] = round(time.time() - snap["started_at"], 1)
            return snap

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self._state["logs"].append(clean)
            if len(self._state["logs"]) > 400:
                self._state["logs"] = self._state["logs"][-400:]
            self._log_seq += 1
            self._state["log_count"] = self._log_seq

    def start_encode(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("Ya hay un trabajo en ejecución. Detén el actual primero.")

        # Validate params up front before starting thread
        build_encode_command(payload, iav1_exe=self.iav1_exe)

        job_id = uuid.uuid4().hex[:8]
        with self._lock:
            self._cancel_requested = False
            self._logged_accelerator = None
            self._log_seq += 1
            self._state = {
                "status": "running",
                "job_id": job_id,
                "job_type": "encode",
                "stage": "Decodificando + IA",
                "progress": 0.0,
                "percent": 0.0,
                "current_frame": 0,
                "total_frames": 0,
                "fps": 0.0,
                "eta_sec": None,
                "indeterminate": True,
                "elapsed_sec": 0.0,
                "started_at": time.time(),
                "command": [],
                "logs": [],
                "log_count": self._log_seq,
                "accelerator": None,
                "result": None,
                "error": None,
            }

        t = threading.Thread(target=self._run_encode_worker, args=(job_id, dict(payload)), daemon=True)
        t.start()
        return self.get_status()

    def start_benchmark(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("Ya hay un trabajo en ejecución. Detén el actual primero.")

        build_benchmark_command(payload, iav1_exe=self.iav1_exe)

        job_id = uuid.uuid4().hex[:8]
        with self._lock:
            self._cancel_requested = False
            self._logged_accelerator = None
            self._log_seq += 1
            self._state = {
                "status": "running",
                "job_id": job_id,
                "job_type": "benchmark",
                "stage": "Preparando benchmark AV1 vs IAV1...",
                "progress": 0.0,
                "percent": 0.0,
                "current_frame": 0,
                "total_frames": 0,
                "fps": 0.0,
                "eta_sec": None,
                "indeterminate": True,
                "elapsed_sec": 0.0,
                "started_at": time.time(),
                "command": [],
                "logs": [],
                "log_count": self._log_seq,
                "accelerator": None,
                "result": None,
                "error": None,
            }

        t = threading.Thread(target=self._run_benchmark_worker, args=(job_id, dict(payload)), daemon=True)
        t.start()
        return self.get_status()

    def cancel(self) -> Dict[str, Any]:
        with self._lock:
            self._cancel_requested = True
            proc = self._active_proc
            if self._state["status"] == "running":
                self._state["stage"] = "Deteniendo proceso..."
        if proc is not None and proc.poll() is None:
            _terminate_process_tree(proc)
        return self.get_status()

    def _maybe_trim(self, payload: Dict[str, Any]) -> Tuple[Path, Optional[Path]]:
        orig_path = Path(str(payload["input_path"]))
        rmode = str(payload.get("range_mode") or "full").lower()
        if rmode not in {"seconds", "chapters"}:
            return orig_path, None

        start_sec = float(payload.get("range_start", 0.0))
        end_sec = float(payload.get("range_end", 15.0))
        if end_sec <= start_sec:
            return orig_path, None

        with self._lock:
            self._state["stage"] = f"Recortando fragmento ({start_sec:.1f}s → {end_sec:.1f}s)..."
        self._append_log(f"[Studio] Recortando fragmento exacto {start_sec:.1f}s a {end_sec:.1f}s con ffmpeg.exe...")

        def _track_trim_proc(proc: Any) -> None:
            with self._lock:
                self._active_proc = proc

        trimmed = trim_clip_range(
            input_path=orig_path,
            start_sec=start_sec,
            end_sec=end_sec,
            clips_dir=self.clips_dir,
            ffmpeg_exe=self.ffmpeg_exe,
            proc_callback=_track_trim_proc,
        )
        self._append_log(f"[Studio] Fragmento listo: {trimmed.name}")
        return trimmed, trimmed

    def _execute_encode_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        trimmed_file: Optional[Path] = None
        options_file: Optional[Path] = None
        try:
            effective_input, trimmed_file = self._maybe_trim(payload)
            if self._cancel_requested:
                raise InterruptedError("Cancelado por el usuario.")

            run_params = dict(payload)
            run_params["input_path"] = str(effective_input)
            if trimmed_file is not None:
                run_params["range_mode"] = "full"
                run_params.pop("range_start", None)
                run_params.pop("range_end", None)
            opts_dict = payload.get("options")
            if isinstance(opts_dict, dict) and opts_dict:
                self.clips_dir.mkdir(parents=True, exist_ok=True)
                options_file = self.clips_dir / f"studio_opts_{uuid.uuid4().hex[:8]}.json"
                options_file.write_text(
                    json.dumps(opts_dict, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                run_params["options_json"] = str(options_file)

            cmd = build_encode_command(run_params, iav1_exe=self.iav1_exe)

            with self._lock:
                self._state["stage"] = "Decodificando + IA"
                self._state["progress"] = 0.0
                self._state["percent"] = 0.0
                self._state["current_frame"] = 0
                self._state["total_frames"] = 0
                self._state["fps"] = 0.0
                self._state["eta_sec"] = None
                self._state["indeterminate"] = True

            rc = self._run_subprocess(cmd)
            if self._cancel_requested:
                raise InterruptedError("Cancelado por el usuario.")
            if rc != 0:
                raise RuntimeError(f"iav1.exe finalizó con código {rc}")

            out_path = Path(str(payload["output_path"]))
            size_mb = round(out_path.stat().st_size / (1024 * 1024), 3) if out_path.is_file() else 0.0
            self.register_recent_video(f"Codificado ({out_path.name})", str(out_path))
            return {
                "output_path": str(out_path),
                "output_name": out_path.name,
                "size_mb": size_mb,
                "engine": payload.get("engine", "iav1_neural"),
            }
        finally:
            if trimmed_file is not None:
                trimmed_file.unlink(missing_ok=True)
            if options_file is not None:
                options_file.unlink(missing_ok=True)

    def start_queue(self) -> Dict[str, Any]:
        if self.queue_store is None:
            raise RuntimeError("Cola no configurada.")
        pending = [x for x in self.queue_store.list_items() if x.get("status") == "pending"]
        if not pending:
            raise ValueError("No hay trabajos pendientes en la cola.")
        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("Ya hay un trabajo en ejecución. Detén el actual primero.")
            job_id = uuid.uuid4().hex[:8]
            self._cancel_requested = False
            self._logged_accelerator = None
            self._log_seq += 1
            self._state = {
                "status": "running",
                "job_id": job_id,
                "job_type": "queue",
                "stage": f"Iniciando cola ({len(pending)} trabajos)...",
                "progress": 0.0,
                "percent": 0.0,
                "current_frame": 0,
                "total_frames": 0,
                "fps": 0.0,
                "eta_sec": None,
                "indeterminate": False,
                "elapsed_sec": 0.0,
                "started_at": time.time(),
                "command": [],
                "logs": [],
                "log_count": self._log_seq,
                "accelerator": None,
                "result": None,
                "error": None,
            }
        t = threading.Thread(target=self._run_queue_worker, args=(job_id,), daemon=True)
        t.start()
        return self.get_status()

    def _run_queue_worker(self, job_id: str) -> None:
        assert self.queue_store is not None
        completed_items: List[Dict[str, Any]] = []
        failed_count = 0
        try:
            pending = [x for x in self.queue_store.list_items() if x.get("status") == "pending"]
            total = max(1, len(pending))
            for idx, item in enumerate(pending, start=1):
                if self._cancel_requested:
                    raise InterruptedError("Cola detenida por el usuario.")
                item_id = item["id"]
                self.queue_store.update_status(item_id, "running")
                with self._lock:
                    self._state["stage"] = f"Cola ({idx}/{total}): {item.get('title', item_id)}"
                    self._state["progress"] = int(((idx - 1) / total) * 100)
                self._append_log(f"=== [Cola {idx}/{total}] {item.get('title', item_id)} ===")
                try:
                    res = self._execute_encode_payload(item["payload"])
                    self.queue_store.update_status(item_id, "completed", result=res)
                    completed_items.append(res)
                except InterruptedError:
                    self.queue_store.update_status(item_id, "cancelled", error="Cancelado")
                    raise
                except Exception as exc:
                    failed_count += 1
                    self._append_log(f"[ERROR Cola] {exc}")
                    self.queue_store.update_status(item_id, "failed", error=str(exc))

            elapsed = round(time.time() - (self._state["started_at"] or time.time()), 2)
            with self._lock:
                self._state.update(
                    status="completed",
                    stage=f"Cola finalizada ({len(completed_items)} OK, {failed_count} error)",
                    progress=100,
                    indeterminate=False,
                    elapsed_sec=elapsed,
                    result={
                        "completed": len(completed_items),
                        "failed": failed_count,
                        "items": completed_items,
                        "output_path": completed_items[-1]["output_path"] if completed_items else None,
                    },
                )
        except InterruptedError:
            elapsed = round(time.time() - (self._state["started_at"] or time.time()), 2)
            with self._lock:
                self._state.update(
                    status="cancelled",
                    stage="Cola detenida",
                    indeterminate=False,
                    elapsed_sec=elapsed,
                )
        except Exception as exc:
            self._append_log(f"[ERROR] {exc}")
            with self._lock:
                self._state.update(
                    status="failed",
                    stage="Error en cola",
                    indeterminate=False,
                    error=str(exc),
                )

    def _apply_progress_update(self, prog: Dict[str, Any]) -> None:
        """Apply a structured live-progress update onto job state."""
        pct = float(prog.get("percent", 0.0) or 0.0)
        curr = int(prog.get("current_frame", 0) or 0)
        total = int(prog.get("total_frames", 0) or 0)
        fps = float(prog.get("fps", 0.0) or 0.0)
        speed_x = prog.get("speed_x")
        source_fps = prog.get("source_fps")
        eta = prog.get("eta_sec")
        stage = str(prog.get("stage") or self._state.get("stage") or "Codificando IAV1")
        accel = prog.get("accelerator")
        hwaccel = prog.get("hwaccel")
        accel_msg: Optional[str] = None
        with self._lock:
            self._state["stage"] = stage
            self._state["progress"] = round(pct, 1)
            self._state["percent"] = round(pct, 1)
            self._state["current_frame"] = curr
            self._state["total_frames"] = total
            self._state["fps"] = round(fps, 1)
            if source_fps is not None and float(source_fps) > 0:
                self._state["source_fps"] = round(float(source_fps), 3)
            if speed_x is not None:
                self._state["speed_x"] = round(float(speed_x), 2)
            elif fps > 0 and self._state.get("source_fps"):
                self._state["speed_x"] = round(fps / float(self._state["source_fps"]), 2)
            self._state["eta_sec"] = round(float(eta), 1) if eta is not None else None
            self._state["indeterminate"] = False
            if accel:
                self._state["accelerator"] = str(accel)
                if self._logged_accelerator != str(accel):
                    self._logged_accelerator = str(accel)
                    hw_tag = f" | Decodificador: {str(hwaccel).upper()}" if hwaccel else ""
                    accel_msg = f"[Studio] Acelerador IA activo: {accel}{hw_tag}"
        if accel_msg:
            self._append_log(accel_msg)

    def _run_subprocess(self, cmd: List[str]) -> int:
        with self._lock:
            self._state["command"] = cmd
        self._append_log("$ " + subprocess.list2cmdline(cmd))

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
            creationflags=creationflags,
        )
        with self._lock:
            self._active_proc = proc

        assert proc.stdout is not None
        try:
            for line in iter_unbuffered_lines(proc.stdout):
                if line.startswith("[IAV1_PROGRESS]"):
                    raw_json = line[len("[IAV1_PROGRESS]") :].strip()
                    try:
                        prog = json.loads(raw_json)
                        if isinstance(prog, dict):
                            self._apply_progress_update(prog)
                    except json.JSONDecodeError:
                        pass
                    continue

                parsed = parse_svt_progress_line(line) or parse_ffmpeg_progress_line(line)
                if parsed is not None:
                    with self._lock:
                        started = self._state.get("started_at") or time.time()
                        known_total = int(self._state.get("total_frames") or 0)
                    tot = int(parsed.get("total_frames") or known_total or parsed["current_frame"] or 1)
                    self._apply_progress_update(
                        build_progress_payload(
                            stage="Codificando IAV1",
                            current_frame=int(parsed["current_frame"]),
                            total_frames=tot,
                            elapsed_sec=max(0.0, time.time() - started),
                            fps_override=parsed.get("fps"),
                        )
                    )
                    continue

                self._append_log(line)
                if "Encode Complete" in line:
                    with self._lock:
                        self._state["progress"] = 99.0
                        self._state["percent"] = 99.0
                        self._state["stage"] = "Muxing"
                        self._state["indeterminate"] = False
            rc = proc.wait()
        finally:
            proc.stdout.close()
            with self._lock:
                self._active_proc = None
        return rc

    def _run_encode_worker(self, job_id: str, payload: Dict[str, Any]) -> None:
        try:
            res = self._execute_encode_payload(payload)
            elapsed = round(time.time() - (self._state["started_at"] or time.time()), 2)
            res["elapsed_sec"] = elapsed

            with self._lock:
                self._state.update(
                    status="completed",
                    stage="Codificación completada",
                    progress=100.0,
                    percent=100.0,
                    eta_sec=0.0,
                    indeterminate=False,
                    elapsed_sec=elapsed,
                    result=res,
                )
        except InterruptedError:
            elapsed = round(time.time() - (self._state["started_at"] or time.time()), 2)
            with self._lock:
                self._state.update(
                    status="cancelled",
                    stage="Codificación detenida",
                    indeterminate=False,
                    elapsed_sec=elapsed,
                )
        except Exception as exc:
            self._append_log(f"[ERROR] {exc}")
            with self._lock:
                self._state.update(
                    status="failed",
                    stage="Error en codificación",
                    indeterminate=False,
                    error=str(exc),
                )
        finally:
            cleanup_directory(self.clips_dir, keep_latest=0)
            gc.collect()

    def _run_benchmark_worker(self, job_id: str, payload: Dict[str, Any]) -> None:
        trimmed_file: Optional[Path] = None
        try:
            orig_input = Path(str(payload["input_path"]))
            effective_input, trimmed_file = self._maybe_trim(payload)
            if self._cancel_requested:
                raise InterruptedError("Cancelado por el usuario.")

            run_out_dir = self.bench_results_dir / f"studio_{job_id}"
            save_vid_dir = self.bench_videos_dir / f"studio_{job_id}"
            run_params = dict(payload)
            run_params["input_path"] = str(effective_input)
            if trimmed_file is not None:
                run_params["range_mode"] = "full"
                run_params.pop("range_start", None)
                run_params.pop("range_end", None)
            run_params["output_dir"] = str(run_out_dir)
            run_params["save_videos_dir"] = str(save_vid_dir)

            cmd = build_benchmark_command(run_params, iav1_exe=self.iav1_exe)

            with self._lock:
                self._state["stage"] = "Ejecutando Benchmark AV1 vs IAV1..."
                self._state["progress"] = 20

            rc = self._run_subprocess(cmd)
            elapsed = round(time.time() - (self._state["started_at"] or time.time()), 2)

            if self._cancel_requested:
                with self._lock:
                    self._state.update(
                        status="cancelled",
                        stage="Benchmark detenido",
                        indeterminate=False,
                        elapsed_sec=elapsed,
                    )
                return

            if rc != 0:
                raise RuntimeError(f"iav1.exe benchmark finalizó con código {rc}")

            json_file = run_out_dir / f"benchmark_{effective_input.stem}.json"
            if not json_file.is_file():
                candidates = sorted(run_out_dir.glob("benchmark_*.json"))
                if not candidates:
                    raise FileNotFoundError("No se generó el reporte JSON del benchmark.")
                json_file = candidates[0]

            raw_report = json.loads(json_file.read_text(encoding="utf-8"))

            # If we trimmed a slice, keep a copy in save_vid_dir so A/B comparison aligns with the slice!
            compare_orig = str(orig_input)
            if trimmed_file is not None and trimmed_file.is_file():
                kept_orig = save_vid_dir / f"original_slice{trimmed_file.suffix}"
                save_vid_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(trimmed_file, kept_orig)
                compare_orig = str(kept_orig)

            parsed = parse_benchmark_report(
                raw_report,
                source_label=orig_input.name,
                original_video_path=compare_orig,
            )
            parsed["elapsed_total_sec"] = elapsed
            req_model_path = str(payload.get("model_path") or "").strip() or None
            parsed["model_path"] = req_model_path or str(self.active_model_path)
            from src.models_registry import resolve_model_label

            parsed["model_name"] = (
                str(payload.get("model_name") or "").strip()
                or resolve_model_label(
                    req_model_path,
                    active_model_path=self.active_model_path,
                    releases_dir=self.releases_dir,
                    manifest_path=self.manifest_path,
                )
            )
            if payload.get("range_mode") == "seconds":
                parsed["range_label"] = f"{payload.get('range_start', 0)}s–{payload.get('range_end', 15)}s"
            else:
                parsed["range_label"] = "Completo"

            saved_record = self.history_store.append(parsed)
            for v in parsed.get("comparison_videos", []):
                self.register_recent_video(v["label"], v["path"])

            with self._lock:
                self._state.update(
                    status="completed",
                    stage="Benchmark completado",
                    progress=100,
                    indeterminate=False,
                    elapsed_sec=elapsed,
                    result=saved_record,
                )
        except InterruptedError:
            with self._lock:
                self._state.update(status="cancelled", stage="Detenido", indeterminate=False)
        except Exception as exc:
            self._append_log(f"[ERROR] {exc}")
            with self._lock:
                self._state.update(
                    status="failed",
                    stage="Error en benchmark",
                    indeterminate=False,
                    error=str(exc),
                )
        finally:
            if trimmed_file is not None:
                trimmed_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# HTTP Server
# ---------------------------------------------------------------------------


class StudioServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding Studio backend dependencies."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        *,
        ui_dir: Path = UI_DIR,
        model_path: Path = DEFAULT_MODEL_PATH,
        releases_dir: Path = DEFAULT_RELEASES_DIR,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        checkpoint_path: Optional[Path] = DEFAULT_CHECKPOINT_PATH,
        history_path: Path = DEFAULT_HISTORY_PATH,
        queue_path: Path = DEFAULT_QUEUE_PATH,
        presets_path: Path = DEFAULT_PRESETS_PATH,
        frames_dir: Path = DEFAULT_FRAMES_DIR,
        clips_dir: Path = DEFAULT_CLIPS_DIR,
        bench_videos_dir: Path = DEFAULT_BENCH_VIDEOS_DIR,
        bench_results_dir: Path = DEFAULT_BENCH_RESULTS_DIR,
        custom_samples_dir: Path = DEFAULT_CUSTOM_SAMPLES_DIR,
        synthetic_samples_dir: Path = DEFAULT_SYNTHETIC_SAMPLES_DIR,
        iav1_exe: Path = DEFAULT_IAV1_EXE,
        ffmpeg_exe: Path = DEFAULT_FFMPEG_EXE,
        ffprobe_exe: Path = DEFAULT_FFPROBE_EXE,
    ) -> None:
        self.ui_dir = Path(ui_dir)
        self.model_path = Path(model_path)
        self.releases_dir = Path(releases_dir)
        self.manifest_path = Path(manifest_path)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.frames_dir = Path(frames_dir)
        self.custom_samples_dir = Path(custom_samples_dir)
        self.synthetic_samples_dir = Path(synthetic_samples_dir)
        self.ffmpeg_exe = Path(ffmpeg_exe)
        self.ffprobe_exe = Path(ffprobe_exe)
        self.history_store = BenchmarkHistoryStore(history_path)
        self.queue_store = StudioQueueStore(queue_path)
        self.preset_store = StudioPresetStore(presets_path)
        self.job_manager = StudioJobManager(
            history_store=self.history_store,
            iav1_exe=iav1_exe,
            ffmpeg_exe=ffmpeg_exe,
            clips_dir=clips_dir,
            bench_videos_dir=bench_videos_dir,
            bench_results_dir=bench_results_dir,
            active_model_path=self.model_path,
            releases_dir=self.releases_dir,
            manifest_path=self.manifest_path,
            queue_store=self.queue_store,
        )
        super().__init__(server_address, StudioRequestHandler)


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP API & static asset handler for IAV1 Studio."""

    server: StudioServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console quiet in desktop app mode
        return

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(
        self,
        file_path: Path,
        content_type: Optional[str] = None,
        cache_control: str = "no-store",
    ) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Archivo no encontrado"}, status=HTTPStatus.NOT_FOUND)
            return
        ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        raw = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Encabezado Content-Length inválido.") from exc
        if length < 0 or length > 4 * 1024 * 1024:
            raise ValueError("Cuerpo de petición fuera de rango permitido.")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("El cuerpo JSON debe ser un objeto.")
        return data

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(self.server.ui_dir / "index.html", "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            if not _SAFE_FILENAME_RE.match(rel):
                self._send_json({"error": "Nombre de recurso inválido"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_file(self.server.ui_dir / rel, cache_control="max-age=60")
            return

        if path.startswith("/assets/"):
            rel = path[len("/assets/") :]
            if not _SAFE_FILENAME_RE.match(rel):
                self._send_json({"error": "Nombre de recurso inválido"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_file(PROJECT_ROOT / "assets" / rel, cache_control="max-age=60")
            return

        if path.startswith("/api/frame/"):
            fname = path[len("/api/frame/") :]
            if not _SAFE_FILENAME_RE.match(fname) or not fname.endswith(".png"):
                self._send_json({"error": "Fotograma inválido"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_file(self.server.frames_dir / fname, "image/png")
            return

        if path.startswith("/api/preview-frame/"):
            parts = path[len("/api/preview-frame/") :].split("/")
            if (
                len(parts) != 2
                or not parts[0].startswith("preview_")
                or not _SAFE_FILENAME_RE.match(parts[0])
                or not _SAFE_FILENAME_RE.match(parts[1])
                or not (parts[1].endswith(".jpg") or parts[1].endswith(".png"))
            ):
                self._send_json({"error": "Previsualización inválida"}, status=HTTPStatus.BAD_REQUEST)
                return
            ctype = "image/jpeg" if parts[1].endswith(".jpg") else "image/png"
            self._send_file(self.server.frames_dir / parts[0] / parts[1], ctype)
            return

        if path == "/api/queue":
            items = self.server.queue_store.list_items()
            st = self.server.job_manager.get_status()
            self._send_json(
                {
                    "items": items,
                    "pending_count": sum(1 for x in items if x.get("status") == "pending"),
                    "running": st.get("status") == "running" and st.get("job_type") == "queue",
                }
            )
            return

        if path == "/api/presets":
            self._send_json({"presets": self.server.preset_store.list_presets()})
            return

        if path == "/api/health":
            self._send_json({"ok": True, "version": IAV1_VERSION, "author": "YayanOG"})
            return

        if path == "/api/model-info":
            self._send_json(get_model_info(self.server.model_path))
            return

        if path == "/api/bootstrap":
            from src.models_registry import list_models_catalog

            queue_items = self.server.queue_store.list_items()
            job_status = self.server.job_manager.get_status()
            self._send_json(
                {
                    "presets": self.server.preset_store.list_presets(),
                    "queue": {
                        "items": queue_items,
                        "pending_count": sum(1 for x in queue_items if x.get("status") == "pending"),
                        "running": job_status.get("status") == "running"
                        and job_status.get("job_type") == "queue",
                    },
                    "status": job_status,
                    "samples": list_sample_videos(
                        self.server.custom_samples_dir,
                        self.server.synthetic_samples_dir,
                    ),
                    "models": list_models_catalog(
                        active_model_path=self.server.model_path,
                        releases_dir=self.server.releases_dir,
                        manifest_path=self.server.manifest_path,
                        checkpoint_path=self.server.checkpoint_path,
                    ),
                    "history": self.server.history_store.load(),
                }
            )
            return

        if path == "/api/models":
            from src.models_registry import list_models_catalog

            self._send_json(
                list_models_catalog(
                    active_model_path=self.server.model_path,
                    releases_dir=self.server.releases_dir,
                    manifest_path=self.server.manifest_path,
                    checkpoint_path=self.server.checkpoint_path,
                )
            )
            return

        if path == "/api/samples":
            self._send_json(
                {
                    "samples": list_sample_videos(
                        self.server.custom_samples_dir,
                        self.server.synthetic_samples_dir,
                    )
                }
            )
            return

        if path in {"/api/job/status", "/api/status"}:
            qs = urllib.parse.parse_qs(parsed.query)
            since_raw = qs.get("since_log", [None])[0]
            since_log: Optional[int] = None
            if since_raw is not None:
                try:
                    since_log = int(since_raw)
                except ValueError:
                    since_log = None
            self._send_json(self.server.job_manager.get_status(since_log=since_log))
            return

        if path == "/api/benchmarks/history":
            self._send_json({"history": self.server.history_store.load()})
            return

        self._send_json({"error": f"Ruta no encontrada: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except (json.JSONDecodeError, ValueError) as exc:
            self._send_json({"error": f"JSON inválido: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/api/pick-file":
                chosen = pick_native_file(
                    mode=str(body.get("mode", "open")),
                    initial_dir=body.get("initial_dir"),
                    default_name=body.get("default_name"),
                    title=body.get("title"),
                )
                self._send_json({"path": chosen})
                return

            if path == "/api/pick-folder":
                chosen = pick_native_folder(
                    initial_dir=body.get("initial_dir"),
                    title=body.get("title"),
                )
                self._send_json({"path": chosen})
                return

            if path == "/api/probe":
                target = str(body.get("path") or "").strip()
                if not target:
                    self._send_json({"error": "Se requiere 'path'."}, status=HTTPStatus.BAD_REQUEST)
                    return
                info = probe_media_file(
                    target,
                    ffprobe_path=self.server.ffprobe_exe,
                    detect_crop=bool(body.get("detect_crop", False)),
                    ffmpeg_path=self.server.ffmpeg_exe,
                )
                self.server.job_manager.register_recent_video(
                    f"Origen ({info['filename']})", info["path"]
                )
                self._send_json(info)
                return

            if path == "/api/probe/cropdetect":
                target = str(body.get("path") or "").strip()
                if not target:
                    self._send_json({"error": "Se requiere 'path'."}, status=HTTPStatus.BAD_REQUEST)
                    return
                crop = detect_auto_crop(
                    target,
                    width=int(body.get("width") or 0),
                    height=int(body.get("height") or 0),
                    duration_sec=float(body.get("duration_sec") or 0.0),
                    ffmpeg_exe=self.server.ffmpeg_exe,
                )
                self._send_json({"crop": crop})
                return

            if path == "/api/preview-frames":
                target = str(body.get("path") or "").strip()
                if not target:
                    self._send_json({"error": "Se requiere 'path'."}, status=HTTPStatus.BAD_REQUEST)
                    return
                res = extract_preview_frames(
                    target,
                    count=int(body.get("count") or 10),
                    duration_sec=float(body.get("duration_sec") or 0.0),
                    frames_dir=self.server.frames_dir,
                    ffmpeg_exe=self.server.ffmpeg_exe,
                )
                self._send_json(res)
                return

            if path == "/api/queue/add":
                payload = body.get("payload") if isinstance(body.get("payload"), dict) else body
                item = self.server.queue_store.add(payload, title=body.get("title"))
                self._send_json(
                    {"item": item, "items": self.server.queue_store.list_items()},
                    status=HTTPStatus.CREATED,
                )
                return

            if path == "/api/queue/remove":
                item_id = str(body.get("id") or "")
                removed = self.server.queue_store.remove(item_id)
                self._send_json({"removed": removed, "items": self.server.queue_store.list_items()})
                return

            if path == "/api/queue/reorder":
                items = self.server.queue_store.reorder(
                    item_id=body.get("id"),
                    direction=body.get("direction"),
                    order=body.get("order") if isinstance(body.get("order"), list) else None,
                )
                self._send_json({"items": items})
                return

            if path == "/api/queue/clear":
                removed = self.server.queue_store.clear(mode=str(body.get("mode") or "completed"))
                self._send_json({"removed": removed, "items": self.server.queue_store.list_items()})
                return

            if path == "/api/queue/start":
                status = self.server.job_manager.start_queue()
                self._send_json(status, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/presets/save":
                preset = self.server.preset_store.save(
                    name=str(body.get("name") or ""),
                    config=body.get("config") if isinstance(body.get("config"), dict) else {},
                    description=str(body.get("description") or ""),
                )
                self._send_json(
                    {"preset": preset, "presets": self.server.preset_store.list_presets()},
                    status=HTTPStatus.CREATED,
                )
                return

            if path == "/api/presets/delete":
                preset_id = str(body.get("id") or "")
                deleted = self.server.preset_store.delete(preset_id)
                self._send_json({"deleted": deleted, "presets": self.server.preset_store.list_presets()})
                return

            if path == "/api/open-folder":
                raw_path = str(body.get("path") or "").strip()
                if not raw_path:
                    self._send_json({"error": "Se requiere 'path'."}, status=HTTPStatus.BAD_REQUEST)
                    return
                p = Path(raw_path)
                target_dir = p if p.is_dir() else p.parent
                opened = open_folder_in_explorer(target_dir)
                self._send_json({"opened": opened})
                return

            if path == "/api/encode/start":
                status = self.server.job_manager.start_encode(body)
                self._send_json(status, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/benchmark/start":
                status = self.server.job_manager.start_benchmark(body)
                self._send_json(status, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/job/cancel":
                status = self.server.job_manager.cancel()
                self._send_json(status)
                return

            if path == "/api/compare/extract":
                res = extract_comparison_frames(
                    video_a=str(body.get("video_a") or ""),
                    video_b=str(body.get("video_b") or ""),
                    timestamp_sec=float(body.get("timestamp_sec", 0.0)),
                    frames_dir=self.server.frames_dir,
                    ffmpeg_exe=self.server.ffmpeg_exe,
                )
                self._send_json(res)
                return

            if path == "/api/benchmarks/delete":
                entry_id = str(body.get("id") or "")
                deleted = self.server.history_store.delete(entry_id)
                self._send_json({"deleted": deleted})
                return

            if path == "/api/models/package":
                from src.models_registry import package_current_model

                res = package_current_model(
                    version=str(body.get("version") or ""),
                    codename=str(body.get("codename") or ""),
                    notes=str(body.get("notes") or ""),
                    source_model_path=self.server.model_path,
                    releases_dir=self.server.releases_dir,
                    manifest_path=self.server.manifest_path,
                    checkpoint_path=self.server.checkpoint_path,
                    metrics_override=body.get("metrics") if isinstance(body.get("metrics"), dict) else None,
                )
                self._send_json(res, status=HTTPStatus.CREATED)
                return

            if path == "/api/models/publish-gh":
                from src.models_registry import publish_model_to_github

                model_id = str(body.get("model_id") or body.get("id") or "").strip()
                if not model_id:
                    self._send_json({"error": "Se requiere 'model_id'."}, status=HTTPStatus.BAD_REQUEST)
                    return
                res = publish_model_to_github(
                    model_id=model_id,
                    releases_dir=self.server.releases_dir,
                    manifest_path=self.server.manifest_path,
                )
                self._send_json(res)
                return

            if path == "/api/models/open-releases-dir":
                opened = open_folder_in_explorer(self.server.releases_dir)
                self._send_json({"opened": opened})
                return

            self._send_json({"error": f"Ruta no encontrada: {path}"}, status=HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
        except (ValueError, RuntimeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_studio_server(host: str = "127.0.0.1", port: int = 0, **kwargs: Any) -> StudioServer:
    """Create a configured StudioServer bound to a free local port."""
    return StudioServer((host, port), **kwargs)


def find_app_browser() -> Optional[Path]:
    """Locate Microsoft Edge or Google Chrome on Windows for native --app mode."""
    candidates: List[Path] = []
    for env_var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        base = os.environ.get(env_var)
        if not base:
            continue
        b = Path(base)
        candidates.extend(
            [
                b / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                b / "Google" / "Chrome" / "Application" / "chrome.exe",
            ]
        )
    for c in candidates:
        if c.is_file():
            return c
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def launch_studio_window(
    url: str,
    server: StudioServer,
    *,
    use_browser: bool = False,
    webview_module: Any = None,
    server_thread: Optional[threading.Thread] = None,
) -> str:
    """Launch IAV1 Studio Pro in native pywebview desktop mode (or manual --browser fallback).

    Returns ``"desktop"`` or ``"browser"`` indicating the active launcher mode.
    """
    if not use_browser:
        wv = webview_module
        if wv is None:
            try:
                import webview as _wv  # type: ignore[import-not-found]

                wv = _wv
            except ImportError:
                wv = None

        if wv is not None:
            desktop_api = StudioDesktopApi()
            window = wv.create_window(
                "IAV1 Studio Pro",
                url,
                js_api=desktop_api,
                width=1380,
                height=860,
                min_size=(1060, 700),
                background_color="#000000",
            )
            desktop_api.attach_window(window)

            def _on_closed() -> None:
                server.job_manager.cancel()

            events = getattr(window, "events", None)
            closed_event = getattr(events, "closed", None) if events is not None else None
            if closed_event is not None:
                try:
                    closed_event += _on_closed
                except Exception:
                    pass

            if sys.platform == "win32":
                try:
                    wv.start(gui="edgechromium")
                except TypeError:
                    wv.start()
            else:
                wv.start()
            return "desktop"

    # Manual --browser fallback (or when pywebview is unavailable)
    browser = find_app_browser()
    if browser is not None:
        with tempfile.TemporaryDirectory(prefix="iav1_studio_profile_") as profile_dir:
            proc = subprocess.Popen(
                [
                    str(browser),
                    f"--app={url}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1380,860",
                    "--no-first-run",
                    "--no-default-browser-check",
                ]
            )
            proc.wait()
    else:
        webbrowser.open(url)
        print(f"IAV1 Studio Pro disponible en {url} (Ctrl+C para salir)")
        while server_thread is None or server_thread.is_alive():
            time.sleep(0.5)
    return "browser"


def build_studio_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IAV1 Studio Pro — Native Desktop App.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 selects an automatic free port.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--desktop",
        action="store_true",
        help="Abrir ventana nativa de escritorio con pywebview (modo por defecto).",
    )
    mode_group.add_argument(
        "--browser",
        action="store_true",
        help="Fallback manual: abrir en navegador externo si pywebview no está disponible.",
    )
    mode_group.add_argument(
        "--server-only",
        action="store_true",
        help="Ejecutar solo el servidor HTTP local sin abrir ventana.",
    )
    # Legacy alias kept for backward compatibility
    parser.add_argument("--launch-app", action="store_true", help=argparse.SUPPRESS)
    return parser


def _deferred_startup_cleanup(
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    delay_sec: float = 1.5,
) -> None:
    """Clean stale preview frames in a background daemon thread after window startup."""
    time.sleep(max(0.0, float(delay_sec)))
    try:
        cleanup_directory(frames_dir, keep_latest=0)
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_studio_arg_parser()
    args = parser.parse_args(argv)

    server = create_studio_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    threading.Thread(
        target=_deferred_startup_cleanup,
        args=(DEFAULT_FRAMES_DIR, 1.5),
        name="iav1-studio-deferred-cleanup",
        daemon=True,
    ).start()

    try:
        if args.server_only:
            print(f"IAV1 Studio Pro server listening at {url}")
            while server_thread.is_alive():
                time.sleep(0.5)
        else:
            launch_studio_window(
                url,
                server,
                use_browser=bool(args.browser),
                server_thread=server_thread,
            )
    except KeyboardInterrupt:
        pass
    finally:
        server.job_manager.cancel()
        server.shutdown()
        server.server_close()
        cleanup_directory(DEFAULT_FRAMES_DIR, keep_latest=0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
