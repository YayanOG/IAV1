"""Command-line builders for SVT-AV1-PSY, FFmpeg libaom-av1 (12-bit archival), and muxing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.color_hdr.inspector import ColorInfo, VideoStreamInfo
from src.color_hdr.pixel_format import PixelPipelinePlan
from src.profiles.loader import EncodingProfile

from .capabilities import EncoderCapabilities
from .options import (
    EncodeOptions,
    parse_extra_svt_options,
    resolve_audio_codec,
    resolve_mixdown_channels,
    resolve_profile_int,
    resolve_tune_int,
)

# Canonical mapping from ffprobe color strings to SVT-AV1 --color-help names
_SVT_PRIMARIES: Dict[str, str] = {
    "bt709": "bt709",
    "bt470m": "bt470m",
    "bt470bg": "bt470bg",
    "smpte170m": "bt601",
    "bt601": "bt601",
    "smpte240m": "smpte240",
    "film": "film",
    "bt2020": "bt2020",
    "smpte428": "xyz",
    "smpte431": "smpte431",
    "smpte432": "smpte432",
    "ebu3213": "ebu3213",
}

_SVT_TRANSFER: Dict[str, str] = {
    "bt709": "bt709",
    "gamma22": "bt470m",
    "gamma28": "bt470bg",
    "smpte170m": "bt601",
    "smpte240m": "smpte240",
    "linear": "linear",
    "iec61966-2-1": "srgb",
    "bt2020-10": "bt2020-10",
    "bt2020-12": "bt2020-12",
    "smpte2084": "smpte2084",
    "arib-std-b67": "hlg",
    "hlg": "hlg",
}

_SVT_MATRIX: Dict[str, str] = {
    "rgb": "identity",
    "bt709": "bt709",
    "fcc": "fcc",
    "bt470bg": "bt470bg",
    "smpte170m": "bt601",
    "smpte240m": "smpte240",
    "ycgco": "ycgco",
    "bt2020nc": "bt2020-ncl",
    "bt2020-ncl": "bt2020-ncl",
    "bt2020c": "bt2020-cl",
    "bt2020-cl": "bt2020-cl",
    "smpte2085": "smpte2085",
    "chroma-derived-nc": "chroma-ncl",
    "ictcp": "ictcp",
}


@dataclass(frozen=True)
class EncodeOverrides:
    """User CLI overrides applied on top of a loaded ``EncodingProfile``."""

    crf: Optional[int] = None
    preset: Optional[int] = None
    target_bitrate_kbps: Optional[int] = None
    use_psy_tuning: bool = True
    use_roi_map: bool = True


def _color_flags_for_svt(
    color: ColorInfo,
    capabilities: EncoderCapabilities,
) -> List[str]:
    flags: List[str] = []
    prim = _SVT_PRIMARIES.get(color.color_primaries.lower(), "bt709")
    trc = _SVT_TRANSFER.get(color.color_transfer.lower(), "bt709")
    mat = _SVT_MATRIX.get(color.color_matrix.lower(), "bt709")
    rng = "1" if color.is_full_range else "0"

    if capabilities.supports("--color-primaries"):
        flags.extend(["--color-primaries", prim])
    if capabilities.supports("--transfer-characteristics"):
        flags.extend(["--transfer-characteristics", trc])
    if capabilities.supports("--matrix-coefficients"):
        flags.extend(["--matrix-coefficients", mat])
    if capabilities.supports("--color-range"):
        flags.extend(["--color-range", rng])

    if color.is_hdr and capabilities.supports("--enable-hdr"):
        flags.extend(["--enable-hdr", "1"])

    if color.mastering_display and capabilities.supports("--mastering-display"):
        flags.extend(["--mastering-display", color.mastering_display.to_svt_string()])
    if color.content_light and capabilities.supports("--content-light"):
        flags.extend(["--content-light", color.content_light.to_svt_string()])

    return flags


def build_svt_av1_command(
    svt_binary: Path | str,
    output_ivf: Path | str,
    stream_info: VideoStreamInfo,
    pixel_plan: PixelPipelinePlan,
    profile: EncodingProfile,
    capabilities: EncoderCapabilities,
    overrides: Optional[EncodeOverrides] = None,
    roi_map_path: Optional[Path] = None,
    hdr10plus_json_path: Optional[Path] = None,
    dovi_rpu_path: Optional[Path] = None,
    input_source: str = "stdin",
    encode_options: Optional[EncodeOptions] = None,
) -> Tuple[List[str], List[str]]:
    """Construct the ``SvtAv1EncApp`` command line using dynamically detected capabilities.

    Returns:
        Tuple of ``(command_args, warnings)``.
    """
    ov = overrides or EncodeOverrides()
    enc = profile.encoder
    warnings: List[str] = []

    preset = ov.preset if ov.preset is not None else enc.preset
    crf = ov.crf if ov.crf is not None else enc.crf
    tbr = ov.target_bitrate_kbps if ov.target_bitrate_kbps is not None else enc.target_bitrate_kbps

    cmd: List[str] = [
        str(svt_binary),
        "-i",
        str(input_source),
        "-b",
        str(output_ivf),
        "--preset",
        str(preset),
        "--input-depth",
        str(pixel_plan.target_bit_depth),
        "--keyint",
        str(enc.keyint),
    ]

    # Rate control: CRF vs CBR/VBR (e.g. Live mode)
    if crf is not None and (ov.crf is not None or enc.rc_mode == 0):
        cmd.extend(["--rc", "0", "--crf", str(crf)])
    else:
        rc_mode = enc.rc_mode if enc.rc_mode in (1, 2) else 2
        bitrate = tbr or 6000
        cmd.extend(["--rc", str(rc_mode), "--tbr", str(bitrate)])
        # SVT-AV1 requires low-delay prediction structure (--pred-struct 1) for CBR (--rc 2)
        if rc_mode == 2 and capabilities.supports("--pred-struct"):
            cmd.extend(["--pred-struct", "1"])
        if enc.undershoot_pct is not None and capabilities.supports("--undershoot-pct"):
            cmd.extend(["--undershoot-pct", str(enc.undershoot_pct)])
        if enc.overshoot_pct is not None and capabilities.supports("--overshoot-pct"):
            cmd.extend(["--overshoot-pct", str(enc.overshoot_pct)])

    if capabilities.supports("--aq-mode"):
        cmd.extend(["--aq-mode", str(enc.aq_mode)])

    if capabilities.supports("--lookahead"):
        cmd.extend(["--lookahead", str(enc.lookahead)])

    # Quantization matrices
    if capabilities.supports("--enable-qm"):
        cmd.extend(["--enable-qm", str(enc.enable_qm)])
        if enc.enable_qm:
            if capabilities.supports("--qm-min"):
                cmd.extend(["--qm-min", str(enc.qm_min)])
            if capabilities.supports("--qm-max"):
                cmd.extend(["--qm-max", str(enc.qm_max)])

    # SVT-AV1-PSY psychovisual parameters (applied ONLY when supported by binary)
    explicit_tune = resolve_tune_int(encode_options.tune) if encode_options else None
    if ov.use_psy_tuning:
        desired_tune = explicit_tune if explicit_tune is not None else enc.tune
        if capabilities.supports_tune(desired_tune):
            cmd.extend(["--tune", str(desired_tune)])
        elif capabilities.supports("--tune"):
            fallback_tune = min(desired_tune, capabilities.max_tune)
            cmd.extend(["--tune", str(fallback_tune)])
            warnings.append(
                f"Binary does not support --tune {desired_tune}; fell back to --tune {fallback_tune}."
            )

        if capabilities.supports("--variance-boost-strength"):
            cmd.extend(["--variance-boost-strength", str(enc.variance_boost_strength)])
        if capabilities.supports("--variance-boost-curve"):
            cmd.extend(["--variance-boost-curve", str(enc.variance_boost_curve)])
        if capabilities.supports("--psy-rd"):
            cmd.extend(["--psy-rd", f"{enc.psy_rd:.2f}"])
        if capabilities.supports("--sharpness"):
            cmd.extend(["--sharpness", str(enc.sharpness)])
        if capabilities.supports("--tf-strength"):
            cmd.extend(["--tf-strength", str(enc.tf_strength)])
        if capabilities.supports("--noise-norm-strength"):
            cmd.extend(["--noise-norm-strength", str(enc.noise_norm_strength)])
        if enc.luminance_qp_bias > 0 and capabilities.supports("--luminance-qp-bias"):
            cmd.extend(["--luminance-qp-bias", str(enc.luminance_qp_bias)])
    elif explicit_tune is not None:
        if capabilities.supports_tune(explicit_tune):
            cmd.extend(["--tune", str(explicit_tune)])
        elif capabilities.supports("--tune"):
            fallback_tune = min(explicit_tune, capabilities.max_tune)
            cmd.extend(["--tune", str(fallback_tune)])

    # Additional HandBrake-style SVT-AV1 encoder options
    if encode_options is not None:
        if encode_options.fast_decode > 0 and capabilities.supports("--fast-decode"):
            cmd.extend(["--fast-decode", str(encode_options.fast_decode)])
        prof_int = resolve_profile_int(encode_options.encoder_profile)
        if prof_int is not None and capabilities.supports("--profile"):
            cmd.extend(["--profile", str(prof_int)])
        if encode_options.encoder_level and encode_options.encoder_level != "auto":
            if capabilities.supports("--level"):
                cmd.extend(["--level", str(encode_options.encoder_level)])
        if encode_options.extra_options:
            for flag, val in parse_extra_svt_options(encode_options.extra_options):
                if capabilities.supports(flag):
                    cmd.extend([flag, val])
                else:
                    warnings.append(f"Omitted unsupported SVT-AV1 option: {flag} {val}")

    # Colorimetry and HDR static metadata
    effective_color = stream_info.color
    if encode_options is not None:
        if encode_options.color_range == "full":
            effective_color = replace(effective_color, color_range="pc")
        elif encode_options.color_range == "limited":
            effective_color = replace(effective_color, color_range="tv")
    cmd.extend(_color_flags_for_svt(effective_color, capabilities))

    # Dynamic HDR10+ metadata
    if hdr10plus_json_path is not None:
        if capabilities.supports("--hdr10plus-json"):
            cmd.extend(["--hdr10plus-json", str(hdr10plus_json_path)])
        else:
            warnings.append(
                "Installed SvtAv1EncApp does not expose --hdr10plus-json; "
                "preserving HDR10 static metadata fallback."
            )

    # Dynamic Dolby Vision RPU (Profile 10.1)
    if dovi_rpu_path is not None:
        if capabilities.supports("--dolby-vision-rpu"):
            cmd.extend(["--dolby-vision-rpu", str(dovi_rpu_path)])
        else:
            warnings.append(
                "Installed SvtAv1EncApp was not built with libdovi (--dolby-vision-rpu); "
                "preserving HDR10 base layer fallback."
            )

    # Frame-aligned perceptual ROI Delta-QP map
    if ov.use_roi_map and roi_map_path is not None:
        if capabilities.supports("--roi-map-file"):
            cmd.extend(["--roi-map-file", str(roi_map_path)])
        else:
            warnings.append("Installed SvtAv1EncApp does not support --roi-map-file.")

    return cmd, warnings


def build_ffmpeg_decode_y4m_command(
    ffmpeg_binary: Path | str,
    input_path: Path | str,
    pixel_plan: PixelPipelinePlan,
    vf_chain: Optional[Sequence[str]] = None,
) -> List[str]:
    """Build FFmpeg command decoding ``input_path`` to a YUV4MPEG2 stream on stdout."""
    cmd: List[str] = [
        str(ffmpeg_binary),
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
    ]
    active_vf = list(vf_chain) if vf_chain is not None else list(pixel_plan.ffmpeg_vf_chain)
    if active_vf:
        cmd.extend(["-vf", ",".join(active_vf)])
    cmd.extend(
        [
            "-pix_fmt",
            pixel_plan.target_pix_fmt,
            "-strict",
            "-1",
            "-f",
            "yuv4mpegpipe",
            "pipe:1",
        ]
    )
    return cmd


def build_ffmpeg_mux_command(
    ffmpeg_binary: Path | str,
    encoded_ivf: Path | str,
    original_input: Path | str,
    output_path: Path | str,
    stream_info: VideoStreamInfo,
    encode_options: Optional[EncodeOptions] = None,
    chapters_meta_path: Optional[Path] = None,
) -> List[str]:
    """Build FFmpeg muxing command copying AV1 bitstream, audio, subtitles, chapters, and color tags."""
    color = stream_info.color
    if encode_options is not None:
        if encode_options.color_range == "full":
            color = replace(color, color_range="pc")
        elif encode_options.color_range == "limited":
            color = replace(color, color_range="tv")

    # Fast legacy path when no HandBrake Studio options are supplied
    if encode_options is None and chapters_meta_path is None:
        return [
            str(ffmpeg_binary),
            "-y",
            "-v",
            "error",
            "-i",
            str(encoded_ivf),
            "-i",
            str(original_input),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-map",
            "1:s?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-c:s",
            "copy",
            "-color_primaries",
            color.color_primaries,
            "-color_trc",
            color.color_transfer,
            "-colorspace",
            color.color_matrix,
            "-color_range",
            "pc" if color.is_full_range else "tv",
            str(output_path),
        ]

    opts = encode_options or EncodeOptions()
    out_ext = Path(output_path).suffix.lower()

    cmd: List[str] = [
        str(ffmpeg_binary),
        "-y",
        "-v",
        "error",
        "-i",
        str(encoded_ivf),
        "-i",
        str(original_input),
    ]

    # Collect external subtitle inputs
    next_input_idx = 2
    ext_sub_inputs: List[Tuple[int, Any]] = []
    soft_subs = [s for s in (opts.subtitle_tracks or []) if not s.burn_in]
    if opts.subtitle_tracks is not None:
        for sub in soft_subs:
            if sub.source_type == "external" and sub.file_path:
                cmd.extend(["-i", sub.file_path])
                ext_sub_inputs.append((next_input_idx, sub))
                next_input_idx += 1

    # Optional chapters ffmetadata input
    chapters_input_idx: Optional[int] = None
    if opts.create_chapters and chapters_meta_path is not None:
        cmd.extend(["-i", str(chapters_meta_path)])
        chapters_input_idx = next_input_idx
        next_input_idx += 1

    # Video stream (always copy encoded AV1)
    cmd.extend(["-map", "0:v:0", "-c:v", "copy"])

    # Audio streams
    if opts.audio_tracks is None:
        cmd.extend(["-map", "1:a?", "-c:a", "copy"])
    else:
        for out_idx, atr in enumerate(opts.audio_tracks):
            cmd.extend(["-map", f"1:a:{atr.source_index}"])
            ff_codec = resolve_audio_codec(atr.codec)
            cmd.extend([f"-c:a:{out_idx}", ff_codec])
            if ff_codec != "copy":
                if atr.bitrate_kbps and ff_codec != "flac":
                    cmd.extend([f"-b:a:{out_idx}", f"{atr.bitrate_kbps}k"])
                ch = resolve_mixdown_channels(atr.mixdown)
                if ch is not None:
                    cmd.extend([f"-ac:a:{out_idx}", str(ch)])
                if atr.sample_rate:
                    cmd.extend([f"-ar:a:{out_idx}", str(atr.sample_rate)])
                if abs(atr.gain_db) >= 0.05:
                    cmd.extend([f"-filter:a:{out_idx}", f"volume={atr.gain_db:+.1f}dB"])
            if atr.language:
                cmd.extend([f"-metadata:s:a:{out_idx}", f"language={atr.language}"])
            if atr.title:
                cmd.extend([f"-metadata:s:a:{out_idx}", f"title={atr.title}"])

    # Subtitle streams
    if opts.subtitle_tracks is None:
        if out_ext != ".webm":
            cmd.extend(["-map", "1:s?", "-c:s", "mov_text" if out_ext == ".mp4" else "copy"])
    else:
        ext_map = {id(sub): inp_idx for inp_idx, sub in ext_sub_inputs}
        sub_out_idx = 0
        for sub in soft_subs:
            if sub.source_type == "external":
                inp_idx = ext_map.get(id(sub))
                if inp_idx is None:
                    continue
                cmd.extend(["-map", f"{inp_idx}:0"])
            else:
                cmd.extend(["-map", f"1:s:{sub.source_index}"])

            if out_ext == ".mp4":
                sub_codec = "mov_text"
            elif out_ext == ".webm":
                sub_codec = "webvtt"
            else:
                sub_codec = "copy"
            cmd.extend([f"-c:s:{sub_out_idx}", sub_codec])

            disps: List[str] = []
            if sub.default:
                disps.append("default")
            if sub.forced:
                disps.append("forced")
            cmd.extend([f"-disposition:s:{sub_out_idx}", "+".join(disps) if disps else "0"])

            if sub.language:
                cmd.extend([f"-metadata:s:s:{sub_out_idx}", f"language={sub.language}"])
            if sub.title:
                cmd.extend([f"-metadata:s:s:{sub_out_idx}", f"title={sub.title}"])
            sub_out_idx += 1

    # Metadata & Chapters
    if opts.preserve_metadata:
        cmd.extend(["-map_metadata", "1"])
    else:
        cmd.extend(["-map_metadata", "-1"])

    if not opts.create_chapters:
        cmd.extend(["-map_chapters", "-1"])
    elif chapters_input_idx is not None:
        cmd.extend(["-map_chapters", str(chapters_input_idx)])
    else:
        cmd.extend(["-map_chapters", "1"])

    # Colorimetry tags
    cmd.extend(
        [
            "-color_primaries",
            color.color_primaries,
            "-color_trc",
            color.color_transfer,
            "-colorspace",
            color.color_matrix,
            "-color_range",
            "pc" if color.is_full_range else "tv",
        ]
    )

    if out_ext == ".mp4" and opts.web_optimized:
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(output_path))
    return cmd


def build_libaom_12bit_command(
    ffmpeg_binary: Path | str,
    input_path: Path | str,
    output_path: Path | str,
    stream_info: VideoStreamInfo,
    crf: int = 24,
    cpu_used: int = 6,
) -> List[str]:
    """Build FFmpeg ``libaom-av1`` command for ``--archival-12bit`` encoding."""
    color = stream_info.color
    cmd: List[str] = [
        str(ffmpeg_binary),
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map",
        "0:s?",
        "-c:v",
        "libaom-av1",
        "-pix_fmt",
        "yuv420p12le",
        "-crf",
        str(crf),
        "-b:v",
        "0",
        "-cpu-used",
        str(max(0, min(8, cpu_used))),
        "-row-mt",
        "1",
        "-color_primaries",
        color.color_primaries,
        "-color_trc",
        color.color_transfer,
        "-colorspace",
        color.color_matrix,
        "-color_range",
        "pc" if color.is_full_range else "tv",
        "-c:a",
        "copy",
        "-c:s",
        "copy",
        str(output_path),
    ]
    return cmd
