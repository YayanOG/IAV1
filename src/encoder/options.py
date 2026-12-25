"""Structured encoding options, FFmpeg filter chains, track mapping, and chapters for IAV1.

Author: YayanOG
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SAFE_COLOR_RE = re.compile(r"^(?:[A-Za-z]{3,20}|0x[0-9A-Fa-f]{6}|#[0-9A-Fa-f]{6})$")
_SAFE_SVT_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
_SAFE_SVT_VAL_RE = re.compile(r"^[A-Za-z0-9._:/+-]{1,80}$")

_RESOLUTION_LIMITS: Dict[str, Tuple[int, int]] = {
    "4320p": (7680, 4320),
    "2160p": (3840, 2160),
    "1440p": (2560, 1440),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
    "576p": (1024, 576),
    "480p": (854, 480),
}

_DEINTERLACE_FILTERS: Dict[str, str] = {
    "bwdif": "bwdif=mode=send_frame:parity=auto:deint=interlaced",
    "bwdif_bob": "bwdif=mode=send_field:parity=auto:deint=interlaced",
    "yadif": "yadif=mode=0:parity=-1:deint=1",
    "yadif_bob": "yadif=mode=1:parity=-1:deint=1",
}

_DENOISE_FILTERS: Dict[str, str] = {
    "hqdn3d_light": "hqdn3d=2:1.5:3:2.25",
    "hqdn3d_medium": "hqdn3d=4:3:6:4.5",
    "hqdn3d_strong": "hqdn3d=7:5:9:6.75",
    "nlmeans_light": "nlmeans=s=2.0:p=5:r=9",
}

_SHARPEN_FILTERS: Dict[str, str] = {
    "light": "unsharp=5:5:0.4:5:5:0.0",
    "medium": "unsharp=5:5:0.8:5:5:0.0",
    "strong": "unsharp=5:5:1.25:5:5:0.0",
}

_DEBLOCK_FILTERS: Dict[str, str] = {
    "ultralight": "deblock=filter=weak:block=4:alpha=0.05:beta=0.04",
    "light": "deblock=filter=weak:block=4",
    "medium": "deblock=filter=strong:block=4",
    "strong": "deblock=filter=strong:block=8",
}

_TUNE_NAME_TO_INT: Dict[str, int] = {
    "vq": 0,
    "psnr": 1,
    "ssim": 2,
    "subjective_ssim": 3,
}

_PROFILE_NAME_TO_INT: Dict[str, int] = {
    "main": 0,
    "high": 1,
    "professional": 2,
}

_MIXDOWN_CHANNELS: Dict[str, int] = {
    "mono": 1,
    "stereo": 2,
    "5.1": 6,
    "7.1": 8,
}

_AUDIO_CODEC_MAP: Dict[str, str] = {
    "copy": "copy",
    "passthru": "copy",
    "flac": "flac",
    "opus": "libopus",
    "aac": "aac",
}


def _even(value: int) -> int:
    return max(2, int(value) & ~1)


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escape a filesystem path for use inside an FFmpeg filtergraph option."""
    text = str(path).replace("\\", "/")
    text = text.replace(":", r"\:")
    text = text.replace("'", r"\'")
    return text


@dataclass
class AudioTrackOption:
    """Configuration for a single output audio track."""

    source_index: int = 0
    codec: str = "copy"  # copy | flac | opus | aac
    bitrate_kbps: Optional[int] = 192
    mixdown: str = "original"  # original | mono | stereo | 5.1
    sample_rate: Optional[int] = None  # None = auto/original
    gain_db: float = 0.0
    language: str = ""
    title: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioTrackOption":
        sr_raw = data.get("sample_rate")
        sr = int(sr_raw) if sr_raw not in (None, "", "auto", 0, "0") else None
        br_raw = data.get("bitrate_kbps")
        br = int(br_raw) if br_raw not in (None, "", 0, "0") else None
        gain_val = max(-20.0, min(20.0, float(data.get("gain_db") or 0.0)))
        if br is not None:
            br = max(32, min(1536, br))
        return cls(
            source_index=max(0, int(data.get("source_index", 0))),
            codec=str(data.get("codec") or "copy").strip().lower(),
            bitrate_kbps=br,
            mixdown=str(data.get("mixdown") or "original").strip().lower(),
            sample_rate=sr,
            gain_db=gain_val,
            language=str(data.get("language") or "").strip(),
            title=str(data.get("title") or "").strip(),
        )


@dataclass
class SubtitleTrackOption:
    """Configuration for a single output subtitle track."""

    source_type: str = "embedded"  # embedded | external
    source_index: int = 0
    file_path: str = ""
    forced: bool = False
    default: bool = False
    burn_in: bool = False
    language: str = ""
    title: str = ""
    codec: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubtitleTrackOption":
        return cls(
            source_type=str(data.get("source_type") or "embedded").strip().lower(),
            source_index=max(0, int(data.get("source_index", 0))),
            file_path=str(data.get("file_path") or "").strip(),
            forced=bool(data.get("forced", False)),
            default=bool(data.get("default", False)),
            burn_in=bool(data.get("burn_in", False)),
            language=str(data.get("language") or "").strip(),
            title=str(data.get("title") or "").strip(),
            codec=str(data.get("codec") or "").strip().lower(),
        )


@dataclass
class ChapterMarker:
    """A single chapter marker entry."""

    index: int
    start_sec: float
    end_sec: float
    title: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any], fallback_idx: int = 1) -> "ChapterMarker":
        return cls(
            index=int(data.get("index", fallback_idx)),
            start_sec=max(0.0, float(data.get("start_sec", 0.0))),
            end_sec=max(0.0, float(data.get("end_sec", 0.0))),
            title=str(data.get("title") or f"Capítulo {fallback_idx}").strip(),
        )


@dataclass
class EncodeOptions:
    """Complete HandBrake-style encoding options for IAV1 Studio & pipeline."""

    # Container & Summary
    container: str = "mkv"  # mkv | mp4 | webm
    web_optimized: bool = False
    preserve_metadata: bool = True

    # Dimensions
    hflip: bool = False
    rotate: int = 0  # 0 | 90 | 180 | 270
    crop_top: int = 0
    crop_bottom: int = 0
    crop_left: int = 0
    crop_right: int = 0
    resolution_limit: str = "none"  # none | 2160p | 1440p | 1080p | 720p | 480p
    scale_width: Optional[int] = None
    scale_height: Optional[int] = None
    keep_aspect: bool = True
    allow_upscale: bool = False
    pad_top: int = 0
    pad_bottom: int = 0
    pad_left: int = 0
    pad_right: int = 0
    pad_color: str = "black"

    # Filters
    deinterlace: str = "off"  # off | bwdif | bwdif_bob | yadif | yadif_bob
    denoise: str = "off"  # off | hqdn3d_light | hqdn3d_medium | hqdn3d_strong | nlmeans_light
    sharpen: str = "off"  # off | light | medium | strong
    deblock: str = "off"  # off | ultralight | light | medium | strong
    colorspace: str = "off"  # off | bt709 | bt2020nc | bt601
    grayscale: bool = False

    # Video / SVT-AV1
    hwaccel: str = "auto"  # auto | cuda | cpu
    rate_control: str = "auto"  # auto | capped_crf | crf | vbr | cbr
    max_bitrate_kbps: Optional[int] = None  # MBR cap for Capped CRF
    passes: int = 1  # 1 | 2 (2-pass supported for VBR)
    roi_strength: str = "auto"  # auto | 100 | 75 | 50
    fps_mode: str = "same"  # same | 23.976 | 24 | 25 | 29.97 | 30 | 50 | 59.94 | 60
    fps_pacing: str = "cfr"  # cfr | vfr
    color_range: str = "auto"  # auto | limited | full
    tune: str = "auto"  # auto | vq | psnr | ssim | subjective_ssim
    fast_decode: int = 0  # 0..3
    encoder_profile: str = "auto"  # auto | main | high | professional
    encoder_level: str = "auto"  # auto | 3.0 | 4.0 | 4.1 | 5.0 | 5.1 | 6.0 | 6.1
    extra_options: str = ""

    # Tracks & Chapters (None = legacy passthrough all)
    audio_tracks: Optional[List[AudioTrackOption]] = None
    subtitle_tracks: Optional[List[SubtitleTrackOption]] = None
    create_chapters: bool = True
    chapters: Optional[List[ChapterMarker]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EncodeOptions":
        if not data:
            return cls()

        def _opt_dim(val: Any) -> Optional[int]:
            if val in (None, "", 0, "0"):
                return None
            iv = int(val)
            if iv < 16 or iv > 16384:
                raise ValueError(f"Dimensión fuera de rango (16..16384): {iv}")
            return iv

        audio_raw = data.get("audio_tracks")
        audio_tracks = (
            [AudioTrackOption.from_dict(x) for x in audio_raw if isinstance(x, dict)]
            if isinstance(audio_raw, list)
            else None
        )

        sub_raw = data.get("subtitle_tracks")
        subtitle_tracks = (
            [SubtitleTrackOption.from_dict(x) for x in sub_raw if isinstance(x, dict)]
            if isinstance(sub_raw, list)
            else None
        )

        chap_raw = data.get("chapters")
        chapters = (
            [
                ChapterMarker.from_dict(x, fallback_idx=i + 1)
                for i, x in enumerate(chap_raw)
                if isinstance(x, dict)
            ]
            if isinstance(chap_raw, list)
            else None
        )

        rotate_val = int(data.get("rotate", 0) or 0)
        if rotate_val not in (0, 90, 180, 270):
            rotate_val = 0

        pad_color = str(data.get("pad_color") or "black").strip()
        if not _SAFE_COLOR_RE.match(pad_color):
            pad_color = "black"

        hwaccel_val = str(data.get("hwaccel") or "auto").strip().lower()
        if hwaccel_val not in ("auto", "cuda", "cpu"):
            hwaccel_val = "auto"

        rc_val = str(data.get("rate_control") or "auto").strip().lower()
        if rc_val not in ("auto", "capped_crf", "crf", "vbr", "cbr"):
            rc_val = "auto"

        mbr_raw = data.get("max_bitrate_kbps")
        mbr_val: Optional[int] = None
        if mbr_raw not in (None, "", 0, "0"):
            mbr_int = int(mbr_raw)
            if not (200 <= mbr_int <= 100000):
                raise ValueError(f"max_bitrate_kbps fuera de rango (200..100000): {mbr_int}")
            mbr_val = mbr_int

        passes_val = int(data.get("passes", 1) or 1)
        if passes_val not in (1, 2):
            passes_val = 1

        roi_str_val = str(data.get("roi_strength") or "auto").strip().lower().rstrip("%")
        if roi_str_val not in ("auto", "100", "75", "50"):
            roi_str_val = "auto"

        return cls(
            container=str(data.get("container") or "mkv").strip().lower(),
            web_optimized=bool(data.get("web_optimized", False)),
            preserve_metadata=bool(data.get("preserve_metadata", True)),
            hflip=bool(data.get("hflip", False)),
            rotate=rotate_val,
            crop_top=max(0, min(4096, int(data.get("crop_top", 0) or 0))),
            crop_bottom=max(0, min(4096, int(data.get("crop_bottom", 0) or 0))),
            crop_left=max(0, min(4096, int(data.get("crop_left", 0) or 0))),
            crop_right=max(0, min(4096, int(data.get("crop_right", 0) or 0))),
            resolution_limit=str(data.get("resolution_limit") or "none").strip().lower(),
            scale_width=_opt_dim(data.get("scale_width")),
            scale_height=_opt_dim(data.get("scale_height")),
            keep_aspect=bool(data.get("keep_aspect", True)),
            allow_upscale=bool(data.get("allow_upscale", False)),
            pad_top=max(0, min(4096, int(data.get("pad_top", 0) or 0))),
            pad_bottom=max(0, min(4096, int(data.get("pad_bottom", 0) or 0))),
            pad_left=max(0, min(4096, int(data.get("pad_left", 0) or 0))),
            pad_right=max(0, min(4096, int(data.get("pad_right", 0) or 0))),
            pad_color=pad_color,
            deinterlace=str(data.get("deinterlace") or "off").strip().lower(),
            denoise=str(data.get("denoise") or "off").strip().lower(),
            sharpen=str(data.get("sharpen") or "off").strip().lower(),
            deblock=str(data.get("deblock") or "off").strip().lower(),
            colorspace=str(data.get("colorspace") or "off").strip().lower(),
            grayscale=bool(data.get("grayscale", False)),
            hwaccel=hwaccel_val,
            rate_control=rc_val,
            max_bitrate_kbps=mbr_val,
            passes=passes_val,
            roi_strength=roi_str_val,
            fps_mode=str(data.get("fps_mode") or "same").strip().lower(),
            fps_pacing=str(data.get("fps_pacing") or "cfr").strip().lower(),
            color_range=str(data.get("color_range") or "auto").strip().lower(),
            tune=str(data.get("tune") or "auto").strip().lower(),
            fast_decode=max(0, min(3, int(data.get("fast_decode", 0) or 0))),
            encoder_profile=str(data.get("encoder_profile") or "auto").strip().lower(),
            encoder_level=str(data.get("encoder_level") or "auto").strip().lower(),
            extra_options=str(data.get("extra_options") or "").strip(),
            audio_tracks=audio_tracks,
            subtitle_tracks=subtitle_tracks,
            create_chapters=bool(data.get("create_chapters", True)),
            chapters=chapters,
        )

    @classmethod
    def from_json_file(cls, path: Path | str) -> "EncodeOptions":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("El archivo JSON de opciones debe ser un objeto.")
        return cls.from_dict(raw)


def build_video_filter_chain(
    options: Optional[EncodeOptions],
    source_width: int,
    source_height: int,
    base_vf_chain: Sequence[str] = (),
    source_path: Optional[Path | str] = None,
) -> Tuple[List[str], int, int]:
    """Build the ordered FFmpeg ``-vf`` filter list and compute post-filter ``(width, height)``.

    Filters are applied before IAV1 perceptual analysis and SVT-AV1 encoding so
    the ROI map dimensions always match the encoded frame dimensions.
    """
    cur_w = max(2, int(source_width))
    cur_h = max(2, int(source_height))
    filters: List[str] = []

    if options is None:
        return list(base_vf_chain), cur_w, cur_h

    # 1. Deinterlace
    if options.deinterlace in _DEINTERLACE_FILTERS:
        filters.append(_DEINTERLACE_FILTERS[options.deinterlace])

    # 2. Deblock
    if options.deblock in _DEBLOCK_FILTERS:
        filters.append(_DEBLOCK_FILTERS[options.deblock])

    # 3. Denoise
    if options.denoise in _DENOISE_FILTERS:
        filters.append(_DENOISE_FILTERS[options.denoise])

    # 4. Flip & Rotate
    if options.hflip and options.rotate == 180:
        filters.append("vflip")
    else:
        if options.hflip:
            filters.append("hflip")
        if options.rotate == 90:
            filters.append("transpose=1")
            cur_w, cur_h = cur_h, cur_w
        elif options.rotate == 180:
            filters.extend(["hflip", "vflip"])
        elif options.rotate == 270:
            filters.append("transpose=2")
            cur_w, cur_h = cur_h, cur_w

    # 5. Crop
    ct, cb, cl, cr = options.crop_top, options.crop_bottom, options.crop_left, options.crop_right
    if ct > 0 or cb > 0 or cl > 0 or cr > 0:
        cw = _even(max(2, cur_w - cl - cr))
        ch = _even(max(2, cur_h - ct - cb))
        if cw < cur_w or ch < cur_h:
            filters.append(f"crop={cw}:{ch}:{cl}:{ct}")
            cur_w, cur_h = cw, ch

    # 6. Scale (respecting aspect ratio and resolution limit)
    target_w = options.scale_width
    target_h = options.scale_height

    if options.resolution_limit in _RESOLUTION_LIMITS:
        lim_w, lim_h = _RESOLUTION_LIMITS[options.resolution_limit]
        if target_w is None and target_h is None:
            if cur_w > lim_w or cur_h > lim_h:
                ratio = min(lim_w / float(cur_w), lim_h / float(cur_h))
                target_w = _even(int(round(cur_w * ratio)))
                target_h = _even(int(round(cur_h * ratio)))
        else:
            if target_w is not None:
                target_w = min(target_w, lim_w)
            if target_h is not None:
                target_h = min(target_h, lim_h)

    if target_w is not None or target_h is not None:
        if options.keep_aspect:
            if target_w is not None and target_h is not None:
                ratio = min(target_w / float(cur_w), target_h / float(cur_h))
                if not options.allow_upscale:
                    ratio = min(ratio, 1.0)
                new_w = _even(int(round(cur_w * ratio)))
                new_h = _even(int(round(cur_h * ratio)))
            elif target_w is not None:
                ratio = target_w / float(cur_w)
                if not options.allow_upscale:
                    ratio = min(ratio, 1.0)
                new_w = _even(int(round(cur_w * ratio)))
                new_h = _even(int(round(cur_h * ratio)))
            else:
                assert target_h is not None
                ratio = target_h / float(cur_h)
                if not options.allow_upscale:
                    ratio = min(ratio, 1.0)
                new_w = _even(int(round(cur_w * ratio)))
                new_h = _even(int(round(cur_h * ratio)))
        else:
            new_w = _even(target_w if target_w is not None else cur_w)
            new_h = _even(target_h if target_h is not None else cur_h)
            if not options.allow_upscale:
                new_w = min(new_w, cur_w)
                new_h = min(new_h, cur_h)

        if new_w != cur_w or new_h != cur_h:
            filters.append(f"scale={new_w}:{new_h}:flags=lanczos")
            cur_w, cur_h = new_w, new_h

    # 7. Pad / Borders
    pt, pb, pl, pr = options.pad_top, options.pad_bottom, options.pad_left, options.pad_right
    if pt > 0 or pb > 0 or pl > 0 or pr > 0:
        pw = _even(cur_w + pl + pr)
        ph = _even(cur_h + pt + pb)
        color = options.pad_color if _SAFE_COLOR_RE.match(options.pad_color) else "black"
        filters.append(f"pad={pw}:{ph}:{pl}:{pt}:color={color}")
        cur_w, cur_h = pw, ph

    # 8. Sharpen
    if options.sharpen in _SHARPEN_FILTERS:
        filters.append(_SHARPEN_FILTERS[options.sharpen])

    # 9. Colorspace & Grayscale
    if options.colorspace in {"bt709", "bt2020nc", "bt601"}:
        cs_target = "smpte170m" if options.colorspace == "bt601" else options.colorspace
        filters.append(f"colorspace=all={cs_target}:fast=1")

    if options.grayscale:
        filters.append("hue=s=0")

    # 10. Burn-in Subtitles (first burn_in track only, matching HandBrake behavior)
    if options.subtitle_tracks:
        burn_track = next((s for s in options.subtitle_tracks if s.burn_in), None)
        if burn_track is not None:
            if burn_track.source_type == "external" and burn_track.file_path:
                esc = escape_ffmpeg_filter_path(burn_track.file_path)
                filters.append(f"subtitles='{esc}'")
            elif burn_track.source_type == "embedded" and source_path is not None:
                esc = escape_ffmpeg_filter_path(source_path)
                filters.append(f"subtitles='{esc}':si={burn_track.source_index}")

    # 11. Frame Rate (CFR fixed FPS)
    if options.fps_mode and options.fps_mode != "same":
        if re.match(r"^\d+(?:\.\d+)?(?:/\d+)?$", options.fps_mode):
            filters.append(f"fps={options.fps_mode}")

    # 12. Base pixel pipeline filters (bit depth / dithering)
    filters.extend(base_vf_chain)
    return filters, cur_w, cur_h


def parse_extra_svt_options(raw_text: str) -> List[Tuple[str, str]]:
    """Safely parse HandBrake-style SVT-AV1 extra options.

    Supports both colon-separated HandBrake syntax (``film-grain=8:enable-overlays=1``)
    and CLI flag syntax (``--film-grain 8 --enable-overlays 1``).
    Rejects unsafe characters or malformed tokens.
    """
    text = (raw_text or "").strip()
    if not text:
        return []

    pairs: List[Tuple[str, str]] = []
    if "--" in text:
        tokens = shlex.split(text)
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if not tok.startswith("--"):
                raise ValueError(f"Opción SVT-AV1 inválida: {tok}")
            key = tok[2:].strip().lower()
            if not _SAFE_SVT_KEY_RE.match(key):
                raise ValueError(f"Nombre de parámetro SVT-AV1 no permitido: {key}")
            if idx + 1 >= len(tokens) or tokens[idx + 1].startswith("--"):
                raise ValueError(f"Falta valor para --{key}")
            val = tokens[idx + 1].strip()
            if not _SAFE_SVT_VAL_RE.match(val):
                raise ValueError(f"Valor no permitido para --{key}: {val}")
            pairs.append((f"--{key}", val))
            idx += 2
    else:
        for chunk in re.split(r"[:,\s]+", text):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "=" not in chunk:
                raise ValueError(f"Formato esperado clave=valor en opciones avanzadas: {chunk}")
            raw_k, raw_v = chunk.split("=", 1)
            key = raw_k.strip().lstrip("-").lower()
            val = raw_v.strip()
            if not _SAFE_SVT_KEY_RE.match(key):
                raise ValueError(f"Nombre de parámetro SVT-AV1 no permitido: {key}")
            if not _SAFE_SVT_VAL_RE.match(val):
                raise ValueError(f"Valor no permitido para {key}: {val}")
            pairs.append((f"--{key}", val))

    return pairs


def resolve_tune_int(tune_name: str) -> Optional[int]:
    return _TUNE_NAME_TO_INT.get((tune_name or "").strip().lower())


def resolve_profile_int(profile_name: str) -> Optional[int]:
    return _PROFILE_NAME_TO_INT.get((profile_name or "").strip().lower())


def resolve_audio_codec(codec_name: str) -> str:
    return _AUDIO_CODEC_MAP.get((codec_name or "copy").strip().lower(), "copy")


def resolve_mixdown_channels(mixdown: str) -> Optional[int]:
    return _MIXDOWN_CHANNELS.get((mixdown or "original").strip().lower())


def write_ffmetadata_chapters(chapters: Sequence[ChapterMarker], output_path: Path) -> Path:
    """Write an FFmpeg ``ffmetadata`` file defining chapter markers."""
    lines = [";FFMETADATA1"]
    for ch in chapters:
        start_ms = max(0, int(round(ch.start_sec * 1000.0)))
        end_ms = max(start_ms + 1, int(round(ch.end_sec * 1000.0)))
        safe_title = (
            (ch.title or f"Capítulo {ch.index}")
            .replace("\\", "\\\\")
            .replace("=", "\\=")
            .replace(";", "\\;")
            .replace("#", "\\#")
            .replace("\n", " ")
        )
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={start_ms}",
                f"END={end_ms}",
                f"title={safe_title}",
            ]
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
