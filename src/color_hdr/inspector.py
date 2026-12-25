"""Media colorimetry, bit-depth, and HDR/Dolby Vision inspection via ``ffprobe``."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


class HDRFormat(str, Enum):
    """Detected dynamic range / HDR signaling category."""

    SDR = "sdr"
    HDR10 = "hdr10"
    HLG = "hlg"
    HDR10_PLUS = "hdr10+"
    DOLBY_VISION = "dolby_vision"


@dataclass(frozen=True)
class MasteringDisplayInfo:
    """SMPTE ST 2086 Mastering Display Color Volume metadata."""

    red_x: float
    red_y: float
    green_x: float
    green_y: float
    blue_x: float
    blue_y: float
    white_point_x: float
    white_point_y: float
    min_luminance: float
    max_luminance: float

    def to_svt_string(self) -> str:
        """Format as SVT-AV1 ``--mastering-display`` specification string.

        SVT-AV1 format: ``G(x,y)B(x,y)R(x,y)WP(x,y)L(max,min)`` with normalized
        chromaticities in ``[0, 1]`` and luminances in nits (cd/m^2).
        """
        return (
            f"G({self.green_x:.4f},{self.green_y:.4f})"
            f"B({self.blue_x:.4f},{self.blue_y:.4f})"
            f"R({self.red_x:.4f},{self.red_y:.4f})"
            f"WP({self.white_point_x:.4f},{self.white_point_y:.4f})"
            f"L({self.max_luminance:.4f},{self.min_luminance:.4f})"
        )


@dataclass(frozen=True)
class ContentLightLevel:
    """CEA-861.3 Content Light Level metadata (MaxCLL / MaxFALL in nits)."""

    max_cll: int
    max_fall: int

    def to_svt_string(self) -> str:
        """Format as SVT-AV1 ``--content-light`` value ``max_cll,max_fall``."""
        return f"{self.max_cll},{self.max_fall}"


@dataclass(frozen=True)
class DolbyVisionInfo:
    """Parsed Dolby Vision configuration record from container/stream side data."""

    dv_profile: int
    dv_level: int = 0
    rpu_present: bool = True
    el_present: bool = False
    bl_present: bool = True
    bl_signal_compatibility_id: int = 1
    is_profile_7_fel_candidate: bool = False

    @property
    def warning_message(self) -> Optional[str]:
        """Return an explicit warning when Profile 7 (potential FEL) is detected."""
        if self.dv_profile == 7:
            return (
                "Dolby Vision Profile 7 detected (EL present={el}). "
                "AV1 Dolby Vision Profile 10.1 is single-layer and cannot retain a "
                "Full Enhancement Layer (FEL) losslessly; IAV1 will extract RPU "
                "metadata and preserve the HDR10 base layer as a safe fallback."
            ).format(el=self.el_present)
        return None


@dataclass(frozen=True)
class ColorInfo:
    """Canonical colorimetry and HDR metadata for a video stream."""

    color_primaries: str = "bt709"
    color_transfer: str = "bt709"
    color_matrix: str = "bt709"
    color_range: str = "tv"
    bit_depth: int = 8
    pix_fmt: str = "yuv420p"
    hdr_format: HDRFormat = HDRFormat.SDR
    mastering_display: Optional[MasteringDisplayInfo] = None
    content_light: Optional[ContentLightLevel] = None
    has_hdr10_plus: bool = False
    dolby_vision: Optional[DolbyVisionInfo] = None

    @property
    def is_hdr(self) -> bool:
        """Return True for any non-SDR transfer or HDR metadata signaling."""
        return self.hdr_format != HDRFormat.SDR

    @property
    def is_pq(self) -> bool:
        """Return True if transfer characteristics use SMPTE ST 2084 (PQ)."""
        return self.color_transfer.lower() in {"smpte2084", "pq", "smpte-st-2084"}

    @property
    def is_hlg(self) -> bool:
        """Return True if transfer characteristics use ARIB STD-B67 (HLG)."""
        return self.color_transfer.lower() in {"arib-std-b67", "hlg"}

    @property
    def is_full_range(self) -> bool:
        """Return True if signal range is full (PC / JPEG)."""
        return self.color_range.lower() in {"pc", "full", "jpeg"}

    def to_dict(self) -> Dict[str, Any]:
        """Serialize color metadata to plain JSON-compatible dictionary."""
        data = asdict(self)
        data["hdr_format"] = self.hdr_format.value
        return data


@dataclass(frozen=True)
class VideoStreamInfo:
    """Full stream inspection result for an input media file."""

    path: str
    codec_name: str
    width: int
    height: int
    fps_num: int
    fps_den: int
    duration_sec: float
    nb_frames: int
    color: ColorInfo
    has_audio: bool = False
    has_subtitles: bool = False
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def fps(self) -> float:
        """Floating-point frame rate."""
        return float(self.fps_num) / float(self.fps_den) if self.fps_den > 0 else 24.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize stream info to JSON-compatible dictionary."""
        return {
            "path": self.path,
            "codec_name": self.codec_name,
            "width": self.width,
            "height": self.height,
            "fps_num": self.fps_num,
            "fps_den": self.fps_den,
            "fps": round(self.fps, 4),
            "duration_sec": round(self.duration_sec, 4),
            "nb_frames": self.nb_frames,
            "has_audio": self.has_audio,
            "has_subtitles": self.has_subtitles,
            "color": self.color.to_dict(),
            "warnings": list(self.warnings),
        }


def _parse_rational(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"n/a", "unknown"}:
        return default
    if "/" in text:
        try:
            num_s, den_s = text.split("/", 1)
            den = float(den_s)
            return float(num_s) / den if den != 0 else default
        except ValueError:
            return default
    try:
        return float(text)
    except ValueError:
        return default


def _parse_fps(rate_str: Optional[str]) -> Tuple[int, int]:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return (24, 1)
    try:
        frac = Fraction(rate_str).limit_denominator(100000)
        if frac.numerator <= 0 or frac.denominator <= 0:
            return (24, 1)
        return (int(frac.numerator), int(frac.denominator))
    except Exception:
        return (24, 1)


def infer_bit_depth(pix_fmt: str, bits_per_raw_sample: Optional[str] = None) -> int:
    """Infer component bit depth (8, 10, or 12) from ``ffprobe`` metadata."""
    if bits_per_raw_sample and str(bits_per_raw_sample).isdigit():
        val = int(bits_per_raw_sample)
        if val in (8, 10, 12, 14, 16):
            return val
    fmt = (pix_fmt or "").lower()
    if "12" in fmt:
        return 12
    if "10" in fmt or "p010" in fmt:
        return 10
    if "16" in fmt:
        return 16
    return 8


def _extract_side_data_entries(payload: Dict[str, Any], video_stream: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for item in video_stream.get("side_data_list") or []:
        if isinstance(item, dict):
            entries.append(item)
    for frame in payload.get("frames") or []:
        if isinstance(frame, dict):
            for item in frame.get("side_data_list") or []:
                if isinstance(item, dict):
                    entries.append(item)
    return entries


def parse_ffprobe_payload(payload: Dict[str, Any], source_path: str = "") -> VideoStreamInfo:
    """Parse raw ``ffprobe`` JSON output into a typed ``VideoStreamInfo`` object."""
    streams = payload.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in media: {source_path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    has_subtitles = any(s.get("codec_type") == "subtitle" for s in streams)

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps_num, fps_den = _parse_fps(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
    )

    fmt_section = payload.get("format") or {}
    duration_sec = _parse_rational(
        video_stream.get("duration") or fmt_section.get("duration"),
        default=0.0,
    )
    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    elif duration_sec > 0 and fps_den > 0:
        nb_frames = max(1, int(round(duration_sec * (fps_num / fps_den))))
    else:
        nb_frames = 0

    pix_fmt = str(video_stream.get("pix_fmt") or "yuv420p")
    bit_depth = infer_bit_depth(pix_fmt, video_stream.get("bits_per_raw_sample"))

    primaries = str(video_stream.get("color_primaries") or "unknown").lower()
    transfer = str(video_stream.get("color_transfer") or "unknown").lower()
    matrix = str(video_stream.get("color_space") or "unknown").lower()
    color_range = str(video_stream.get("color_range") or "tv").lower()

    if primaries == "unknown":
        primaries = "bt2020" if transfer in {"smpte2084", "arib-std-b67"} else "bt709"
    if transfer == "unknown":
        transfer = "bt709"
    if matrix == "unknown":
        matrix = "bt2020nc" if primaries == "bt2020" else "bt709"
    if color_range == "unknown":
        color_range = "tv"

    mastering: Optional[MasteringDisplayInfo] = None
    content_light: Optional[ContentLightLevel] = None
    has_hdr10_plus = False
    dolby_vision: Optional[DolbyVisionInfo] = None
    warnings: List[str] = []

    for sd in _extract_side_data_entries(payload, video_stream):
        sd_type = str(sd.get("side_data_type") or "").lower()
        if "mastering display" in sd_type and mastering is None:
            mastering = MasteringDisplayInfo(
                red_x=_parse_rational(sd.get("red_x"), 0.708),
                red_y=_parse_rational(sd.get("red_y"), 0.292),
                green_x=_parse_rational(sd.get("green_x"), 0.170),
                green_y=_parse_rational(sd.get("green_y"), 0.797),
                blue_x=_parse_rational(sd.get("blue_x"), 0.131),
                blue_y=_parse_rational(sd.get("blue_y"), 0.046),
                white_point_x=_parse_rational(sd.get("white_point_x"), 0.3127),
                white_point_y=_parse_rational(sd.get("white_point_y"), 0.3290),
                min_luminance=_parse_rational(sd.get("min_luminance"), 0.005),
                max_luminance=_parse_rational(sd.get("max_luminance"), 1000.0),
            )
        elif "content light level" in sd_type and content_light is None:
            max_cll = int(_parse_rational(sd.get("max_content"), 0))
            max_fall = int(_parse_rational(sd.get("max_average"), 0))
            if max_cll > 0 or max_fall > 0:
                content_light = ContentLightLevel(max_cll=max_cll, max_fall=max_fall)
        elif "2094-40" in sd_type or "hdr10+" in sd_type or "hdr dynamic metadata" in sd_type:
            has_hdr10_plus = True
        elif "dovi" in sd_type or "dolby vision" in sd_type:
            dv_profile = int(sd.get("dv_profile") or 0)
            dv_level = int(sd.get("dv_level") or 0)
            el_present = bool(sd.get("el_present_flag", 0))
            rpu_present = bool(sd.get("rpu_present_flag", 1))
            bl_present = bool(sd.get("bl_present_flag", 1))
            compat_id = int(sd.get("dv_bl_signal_compatibility_id") or 0)
            if dv_profile > 0 or "rpu" in sd_type:
                dolby_vision = DolbyVisionInfo(
                    dv_profile=dv_profile or 8,
                    dv_level=dv_level,
                    rpu_present=rpu_present,
                    el_present=el_present,
                    bl_present=bl_present,
                    bl_signal_compatibility_id=compat_id,
                    is_profile_7_fel_candidate=(dv_profile == 7 and el_present),
                )

    if dolby_vision is not None:
        hdr_format = HDRFormat.DOLBY_VISION
        if dolby_vision.warning_message:
            warnings.append(dolby_vision.warning_message)
    elif has_hdr10_plus:
        hdr_format = HDRFormat.HDR10_PLUS
    elif transfer == "smpte2084":
        hdr_format = HDRFormat.HDR10
    elif transfer == "arib-std-b67":
        hdr_format = HDRFormat.HLG
    else:
        hdr_format = HDRFormat.SDR

    if bit_depth >= 12:
        warnings.append(
            "12-bit input detected: SVT-AV1 encodes at 10-bit max so high-precision "
            "error-diffusion dithering to yuv420p10le will be used unless --archival-12bit is set."
        )

    color = ColorInfo(
        color_primaries=primaries,
        color_transfer=transfer,
        color_matrix=matrix,
        color_range=color_range,
        bit_depth=bit_depth,
        pix_fmt=pix_fmt,
        hdr_format=hdr_format,
        mastering_display=mastering,
        content_light=content_light,
        has_hdr10_plus=has_hdr10_plus,
        dolby_vision=dolby_vision,
    )

    return VideoStreamInfo(
        path=source_path,
        codec_name=str(video_stream.get("codec_name") or "unknown"),
        width=width,
        height=height,
        fps_num=fps_num,
        fps_den=fps_den,
        duration_sec=duration_sec,
        nb_frames=nb_frames,
        color=color,
        has_audio=has_audio,
        has_subtitles=has_subtitles,
        warnings=tuple(warnings),
    )


def inspect_media(
    media_path: Path | str,
    ffprobe_path: Path | str = "ffprobe",
    probe_first_frame: bool = True,
) -> VideoStreamInfo:
    """Inspect a media file using ``ffprobe`` including first-frame HDR side data."""
    path_str = str(media_path)
    cmd = [
        str(ffprobe_path),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ]
    if probe_first_frame:
        cmd.extend(["-read_intervals", "%+#1", "-show_frames", "-select_streams", "v:0"])
    cmd.append(path_str)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        creationflags=_NO_WINDOW_FLAGS,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path_str}: {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    return parse_ffprobe_payload(payload, source_path=path_str)
