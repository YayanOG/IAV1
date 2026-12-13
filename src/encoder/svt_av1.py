"""Command-line builders for SVT-AV1-PSY, FFmpeg libaom-av1 (12-bit archival), and muxing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo
from src.color_hdr.pixel_format import PixelPipelinePlan
from src.profiles.loader import EncodingProfile

from .capabilities import EncoderCapabilities
from .options import (
    EncodeOptions,
    build_video_filter_chain,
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
    max_bitrate_kbps: Optional[int] = None
    rate_control: Optional[str] = None  # None/"auto" | "capped_crf" | "crf" | "vbr" | "cbr"
    passes: int = 1
    use_psy_tuning: bool = True
    use_roi_map: bool = True


def resolve_effective_rate_control(
    profile: EncodingProfile,
    overrides: Optional[EncodeOverrides] = None,
    encode_options: Optional[EncodeOptions] = None,
) -> Tuple[str, Optional[int], int]:
    """Resolve effective ``(rc_name, effective_bitrate_kbps, passes)``.

    ``rc_name`` is one of ``"capped_crf"``, ``"crf"``, ``"vbr"``, ``"cbr"``.
    """
    ov = overrides or EncodeOverrides()
    enc = profile.encoder

    req_rc = (ov.rate_control or "").strip().lower()
    if (not req_rc or req_rc == "auto") and encode_options is not None:
        opt_rc = (encode_options.rate_control or "").strip().lower()
        if opt_rc and opt_rc != "auto":
            req_rc = opt_rc

    mbr = (
        ov.max_bitrate_kbps
        if ov.max_bitrate_kbps is not None
        else (
            encode_options.max_bitrate_kbps
            if encode_options is not None and encode_options.max_bitrate_kbps is not None
            else enc.max_bitrate_kbps
        )
    )
    tbr = ov.target_bitrate_kbps if ov.target_bitrate_kbps is not None else enc.target_bitrate_kbps

    if req_rc not in {"capped_crf", "crf", "vbr", "cbr"}:
        if ov.max_bitrate_kbps is not None or (
            encode_options is not None and encode_options.max_bitrate_kbps is not None
        ):
            req_rc = "capped_crf"
        elif ov.crf is not None:
            req_rc = "crf"
        elif enc.rc_mode == 2:
            req_rc = "cbr"
        elif enc.rc_mode == 1:
            req_rc = "vbr"
        elif ov.target_bitrate_kbps is not None and enc.rc_mode == 0:
            # Bitrate specified under VOD profile -> default to Capped CRF (Tope Inteligente)
            req_rc = "capped_crf"
        else:
            req_rc = "crf"

    req_passes = ov.passes if ov.passes in (1, 2) else 1
    if req_passes == 1 and encode_options is not None and encode_options.passes == 2:
        req_passes = 2
    eff_passes = 2 if (req_rc == "vbr" and req_passes == 2) else 1

    if req_rc == "capped_crf":
        eff_br = mbr or tbr or 3000
    elif req_rc == "vbr":
        eff_br = tbr or mbr or 3000
    elif req_rc == "cbr":
        eff_br = tbr or 6000
    else:
        eff_br = None

    return req_rc, eff_br, eff_passes


def resolve_effective_color_info(
    color: ColorInfo,
    encode_options: Optional[EncodeOptions] = None,
    target_bit_depth: Optional[int] = None,
) -> ColorInfo:
    """Resolve effective ``ColorInfo`` synchronized across perceptual analysis, SVT-AV1, and muxing."""
    eff = color
    if encode_options is not None:
        cr = str(encode_options.color_range or "auto").strip().lower()
        if cr == "full":
            eff = replace(eff, color_range="pc")
        elif cr == "limited":
            eff = replace(eff, color_range="tv")

        cs = str(encode_options.colorspace or "off").strip().lower()
        if cs == "bt709":
            eff = replace(
                eff,
                color_primaries="bt709",
                color_transfer="bt709",
                color_matrix="bt709",
                hdr_format=HDRFormat.SDR,
            )
        elif cs == "bt601":
            eff = replace(
                eff,
                color_primaries="smpte170m",
                color_transfer="smpte170m",
                color_matrix="smpte170m",
                hdr_format=HDRFormat.SDR,
            )
        elif cs == "bt2020nc":
            if eff.is_pq or eff.is_hlg:
                eff = replace(eff, color_primaries="bt2020", color_matrix="bt2020nc")
            else:
                bd_hint = int(target_bit_depth) if target_bit_depth is not None else eff.bit_depth
                trc = "bt2020-12" if bd_hint >= 12 else "bt2020-10"
                eff = replace(
                    eff,
                    color_primaries="bt2020",
                    color_transfer=trc,
                    color_matrix="bt2020nc",
                )

    if target_bit_depth is not None and eff.bit_depth != int(target_bit_depth):
        eff = replace(eff, bit_depth=int(target_bit_depth))
    return eff


def _merge_duplicate_scale_filters(vf_chain: Sequence[str]) -> List[str]:
    """Merge adjacent resize + bit-depth dither ``scale=`` filters to avoid duplicate swscale passes."""
    items = [str(f).strip() for f in vf_chain if str(f).strip()]
    if len(items) < 2:
        return items
    last = items[-1]
    prev = items[-2]
    if prev.startswith("scale=") and last.startswith("scale=flags="):
        parts = [p.strip() for p in last.split(",") if p.strip()]
        scale_part = parts[0]
        trailing = parts[1:]
        dither_match = re.search(r"sws_dither=([A-Za-z0-9_]+)", scale_part)
        flags_match = re.search(r"flags=([^:,]+)", scale_part)
        merged = prev
        if flags_match:
            extra_flags = flags_match.group(1)
            prev_flags = re.search(r"flags=([^:,]+)", merged)
            if prev_flags:
                cur_tokens = prev_flags.group(1).split("+")
                add_tokens = [t for t in extra_flags.split("+") if t and t not in cur_tokens]
                if add_tokens:
                    new_flags = "+".join(cur_tokens + add_tokens)
                    merged = merged[: prev_flags.start(1)] + new_flags + merged[prev_flags.end(1) :]
            else:
                merged = f"{merged}:flags={extra_flags}"
        if dither_match and "sws_dither=" not in merged:
            merged = f"{merged}:sws_dither={dither_match.group(1)}"
        out = items[:-2] + [merged]
        out.extend(trailing)
        return out
    return items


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
    output_ivf: Optional[Path | str],
    stream_info: VideoStreamInfo,
    pixel_plan: PixelPipelinePlan,
    profile: EncodingProfile,
    capabilities: EncoderCapabilities,
    overrides: Optional[EncodeOverrides] = None,
    roi_map_path: Optional[Path | str] = None,
    hdr10plus_json_path: Optional[Path] = None,
    dovi_rpu_path: Optional[Path] = None,
    input_source: str = "stdin",
    encode_options: Optional[EncodeOptions] = None,
    pass_number: Optional[int] = None,
    stats_file: Optional[Path] = None,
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
    rc_name, eff_bitrate, _ = resolve_effective_rate_control(
        profile=profile,
        overrides=ov,
        encode_options=encode_options,
    )

    eff_w = max(2, int(stream_info.width))
    eff_h = max(2, int(stream_info.height))
    if encode_options is not None:
        _, eff_w, eff_h = build_video_filter_chain(
            options=encode_options,
            source_width=eff_w,
            source_height=eff_h,
        )

    eff_fps = float(stream_info.fps or 24.0)
    if encode_options is not None:
        fm = str(encode_options.fps_mode or "same").strip().lower()
        if fm and fm != "same":
            try:
                parsed_fps = float(fm)
                if parsed_fps > 0:
                    eff_fps = parsed_fps
            except ValueError:
                pass
        elif str(encode_options.deinterlace or "").endswith("_bob") and eff_fps > 0:
            eff_fps *= 2.0

    bpp: Optional[float] = None
    if eff_bitrate is not None and eff_w > 0 and eff_h > 0 and eff_fps > 0:
        bpp = (float(eff_bitrate) * 1000.0) / (float(eff_w) * float(eff_h) * float(eff_fps))

    extra_pairs: List[Tuple[str, str]] = (
        parse_extra_svt_options(encode_options.extra_options)
        if (encode_options is not None and encode_options.extra_options)
        else []
    )
    extra_flag_names = {flag for flag, _ in extra_pairs}

    if enc.keyint == 240 and "--keyint" not in extra_flag_names:
        eff_keyint = max(120, min(300, int(round(eff_fps * 10.0))))
    else:
        eff_keyint = enc.keyint

    cmd: List[str] = [
        str(svt_binary),
        "-i",
        str(input_source),
    ]
    # Pass 1 of 2-pass VBR writes only --stats (no output bitstream required)
    if pass_number != 1 and output_ivf is not None:
        cmd.extend(["-b", str(output_ivf)])

    cmd.extend(
        [
            "--preset",
            str(preset),
            "--input-depth",
            str(pixel_plan.target_bit_depth),
            "--keyint",
            str(eff_keyint),
        ]
    )

    # Saturate all logical CPU cores unless user explicitly sets --lp in extra_options
    if capabilities.supports("--lp") and "--lp" not in extra_flag_names:
        cmd.extend(["--lp", "0"])

    # Rate control: Capped CRF | Pure CRF | VBR (1-pass / 2-pass) | Live CBR
    active_rc_mode = 0
    if rc_name == "capped_crf":
        active_rc_mode = 0
        if ov.crf is not None:
            base_crf = ov.crf
        elif bpp is not None:
            if bpp < 0.02:
                base_crf = 32
            elif bpp < 0.035:
                base_crf = 28
            elif bpp < 0.06:
                base_crf = 25
            else:
                base_crf = 22
        else:
            base_crf = 22
        mbr_kbps = eff_bitrate or 3000
        cmd.extend(["--rc", "0", "--crf", str(base_crf)])
        if capabilities.supports("--mbr"):
            cmd.extend(["--mbr", str(mbr_kbps)])
        else:
            warnings.append("Installed SvtAv1EncApp does not support --mbr (Capped CRF).")
    elif rc_name == "crf":
        active_rc_mode = 0
        use_crf = crf if crf is not None else 26
        cmd.extend(["--rc", "0", "--crf", str(use_crf)])
    elif rc_name == "vbr":
        active_rc_mode = 1
        bitrate = eff_bitrate or 3000
        cmd.extend(["--rc", "1", "--tbr", str(bitrate)])
        if pass_number in (1, 2):
            if capabilities.supports("--pass"):
                cmd.extend(["--pass", str(pass_number)])
            else:
                warnings.append("Installed SvtAv1EncApp does not support --pass multi-pass VBR.")
            if stats_file is not None and capabilities.supports("--stats"):
                cmd.extend(["--stats", str(stats_file)])
    else:
        # Live streaming CBR (--rc 2)
        active_rc_mode = 2
        bitrate = eff_bitrate or 6000
        cmd.extend(["--rc", "2", "--tbr", str(bitrate)])
        # SVT-AV1 requires low-delay prediction structure (--pred-struct 1) for CBR (--rc 2)
        if capabilities.supports("--pred-struct"):
            cmd.extend(["--pred-struct", "1"])
        if enc.undershoot_pct is not None and capabilities.supports("--undershoot-pct"):
            cmd.extend(["--undershoot-pct", str(enc.undershoot_pct)])
        if enc.overshoot_pct is not None and capabilities.supports("--overshoot-pct"):
            cmd.extend(["--overshoot-pct", str(enc.overshoot_pct)])

    roi_active = bool(ov.use_roi_map and roi_map_path is not None)
    is_low_bitrate = bool(
        eff_bitrate is not None
        and ((bpp is not None and bpp < 0.035) or int(eff_bitrate) <= 1600)
    )
    is_vod_profile = (profile.name or "").strip().lower() != "live" and active_rc_mode != 2

    if capabilities.supports("--progress"):
        cmd.extend(["--progress", "2"])

    if capabilities.supports("--aq-mode"):
        cmd.extend(["--aq-mode", str(enc.aq_mode)])

    if capabilities.supports("--lookahead"):
        if rc_name == "vbr":
            # Wide lookahead for VBR (42 max recommended by SVT-AV1 in 2-pass, 60 in 1-pass)
            lookahead_val = 42 if pass_number in (1, 2) else max(enc.lookahead, 60)
        elif rc_name == "capped_crf":
            lookahead_val = max(enc.lookahead, 40)
        else:
            lookahead_val = enc.lookahead
        cmd.extend(["--lookahead", str(lookahead_val)])

    # Quantization matrices
    if capabilities.supports("--enable-qm"):
        cmd.extend(["--enable-qm", str(enc.enable_qm)])
        if enc.enable_qm:
            eff_qm_min = max(enc.qm_min, 8) if is_low_bitrate else enc.qm_min
            if capabilities.supports("--qm-min"):
                cmd.extend(["--qm-min", str(eff_qm_min)])
            if capabilities.supports("--qm-max"):
                cmd.extend(["--qm-max", str(enc.qm_max)])

    # SVT-AV1-PSY psychovisual parameters (applied ONLY when supported by binary)
    explicit_tune = resolve_tune_int(encode_options.tune) if encode_options else None
    if ov.use_psy_tuning:
        desired_tune = explicit_tune if explicit_tune is not None else enc.tune
        # SVT-AV1-PSYEX --tune 3 (Subjective SSIM) only supports --rc 0 (CRF/Capped CRF)
        if active_rc_mode in (1, 2) and desired_tune == 3:
            desired_tune = 0
        if capabilities.supports_tune(desired_tune):
            cmd.extend(["--tune", str(desired_tune)])
        elif capabilities.supports("--tune"):
            fallback_tune = min(desired_tune, capabilities.max_tune)
            cmd.extend(["--tune", str(fallback_tune)])
            warnings.append(
                f"Binary does not support --tune {desired_tune}; fell back to --tune {fallback_tune}."
            )

        if active_rc_mode != 2:
            eff_var_boost = (
                min(enc.variance_boost_strength, 1) if roi_active else enc.variance_boost_strength
            )
            if roi_active and eff_var_boost > 0 and capabilities.supports("--enable-variance-boost"):
                cmd.extend(["--enable-variance-boost", "1"])
            if capabilities.supports("--variance-boost-strength"):
                cmd.extend(["--variance-boost-strength", str(eff_var_boost)])
            if capabilities.supports("--variance-boost-curve"):
                cmd.extend(["--variance-boost-curve", str(enc.variance_boost_curve)])

        eff_psy_rd = min(enc.psy_rd, 0.80) if is_low_bitrate else enc.psy_rd
        eff_sharpness = 0 if is_low_bitrate else enc.sharpness
        eff_tf_strength = (
            max(enc.tf_strength, 2) if (is_low_bitrate and is_vod_profile) else enc.tf_strength
        )
        if capabilities.supports("--psy-rd"):
            cmd.extend(["--psy-rd", f"{eff_psy_rd:.2f}"])
        if capabilities.supports("--sharpness"):
            cmd.extend(["--sharpness", str(eff_sharpness)])
        if capabilities.supports("--tf-strength"):
            cmd.extend(["--tf-strength", str(eff_tf_strength)])
        if capabilities.supports("--noise-norm-strength"):
            cmd.extend(["--noise-norm-strength", str(enc.noise_norm_strength)])
        if (
            not roi_active
            and enc.luminance_qp_bias > 0
            and capabilities.supports("--luminance-qp-bias")
        ):
            cmd.extend(["--luminance-qp-bias", str(enc.luminance_qp_bias)])
    elif explicit_tune is not None:
        safe_tune = 0 if (active_rc_mode in (1, 2) and explicit_tune == 3) else explicit_tune
        if capabilities.supports_tune(safe_tune):
            cmd.extend(["--tune", str(safe_tune)])
        elif capabilities.supports("--tune"):
            fallback_tune = min(safe_tune, capabilities.max_tune)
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
        if extra_pairs:
            for flag, val in extra_pairs:
                if capabilities.supports(flag):
                    cmd.extend([flag, val])
                else:
                    warnings.append(f"Omitted unsupported SVT-AV1 option: {flag} {val}")

    # Colorimetry and HDR static metadata
    effective_color = resolve_effective_color_info(
        stream_info.color,
        encode_options=encode_options,
        target_bit_depth=pixel_plan.target_bit_depth,
    )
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
    encode_options: Optional[EncodeOptions] = None,
) -> List[str]:
    """Build multithreaded FFmpeg command decoding ``input_path`` to YUV4MPEG2 on stdout."""
    cmd: List[str] = [
        str(ffmpeg_binary),
        "-v",
        "error",
        "-threads",
        "0",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
    ]
    fps_pacing = (encode_options.fps_pacing if encode_options is not None else "cfr").strip().lower()
    if fps_pacing != "vfr":
        cmd.extend(["-fps_mode", "cfr"])

    raw_vf = _merge_duplicate_scale_filters(
        vf_chain if vf_chain is not None else pixel_plan.ffmpeg_vf_chain
    )
    # Omit redundant pure `format=<target_pix_fmt>` filtergraph when no real filters are active:
    # `-pix_fmt <target_pix_fmt>` performs the exact same bit-exact conversion with lower overhead.
    redundant_fmt = f"format={pixel_plan.target_pix_fmt}"
    if len(raw_vf) == 1 and raw_vf[0].strip() == redundant_fmt:
        active_vf: List[str] = []
    else:
        active_vf = raw_vf

    if active_vf:
        cmd.extend(["-filter_threads", "0", "-vf", ",".join(active_vf)])
    if pixel_plan.ffmpeg_sws_flags:
        cmd.extend(["-sws_flags", pixel_plan.ffmpeg_sws_flags])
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
    color = resolve_effective_color_info(stream_info.color, encode_options=encode_options)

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


# ---------------------------------------------------------------------------
# Unbuffered progress readers & parsers (Windows \r / \n safe)
# ---------------------------------------------------------------------------

_SVT_ENCODING_FRAME_RE = re.compile(
    r"Encoding\s+frame\s+(\d+)(?:\s*/\s*(\d+))?(?:.*?([\d.]+)\s*kbps)?(?:.*?([\d.]+)\s*fps)?",
    re.IGNORECASE,
)
_SVT_ENCODING_RE = re.compile(r"Encoding:?\s+(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)
_BACKSPACE_RUN_RE = re.compile(r"\x08+")
_FFMPEG_FRAME_RE = re.compile(r"\bframe=\s*(\d+)")
_FFMPEG_FPS_RE = re.compile(r"\bfps=\s*([\d.]+)")
_FFMPEG_OUT_TIME_US_RE = re.compile(r"\bout_time_(?:us|ms)=\s*(\d+)")


def iter_unbuffered_lines(stream: Any, chunk_size: int = 256) -> Iterator[str]:
    """Yield decoded text segments split on ``\\r``, ``\\n``, and ``\\x08`` backspace runs.

    Works safely on Windows subprocess pipes (binary or text) as well as ``io.BytesIO``/``io.StringIO``,
    including SVT-AV1 ``--progress 1`` backspace updates and ``--progress 2`` ``\\r`` updates.
    """
    if stream is None:
        return
    read_fn = getattr(stream, "read1", None) or getattr(stream, "read", None)
    if read_fn is None:
        return

    buf = ""
    while True:
        chunk = read_fn(chunk_size)
        if not chunk:
            break
        if isinstance(chunk, bytes):
            text = chunk.decode("utf-8", errors="replace")
        else:
            text = str(chunk)
        if "\x08" in text:
            text = _BACKSPACE_RUN_RE.sub("\r", text)
        buf += text
        while True:
            idx_r = buf.find("\r")
            idx_n = buf.find("\n")
            if idx_r == -1 and idx_n == -1:
                break
            if idx_r == -1:
                idx = idx_n
            elif idx_n == -1:
                idx = idx_r
            else:
                idx = min(idx_r, idx_n)
            line = buf[:idx]
            if idx + 1 < len(buf) and buf[idx] == "\r" and buf[idx + 1] == "\n":
                buf = buf[idx + 2 :]
            else:
                buf = buf[idx + 1 :]
            if line:
                yield line
    if buf:
        yield buf


def parse_svt_progress_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse an SVT-AV1 progress line across ``--progress 1``, ``--progress 2``, and legacy formats."""
    m_frame = _SVT_ENCODING_FRAME_RE.search(line)
    if m_frame:
        info: Dict[str, Any] = {
            "current_frame": int(m_frame.group(1)),
            "total_frames": int(m_frame.group(2)) if m_frame.group(2) else None,
        }
        if m_frame.group(3):
            try:
                info["bitrate_kbps"] = float(m_frame.group(3))
            except ValueError:
                pass
        if m_frame.group(4):
            try:
                info["fps"] = float(m_frame.group(4))
            except ValueError:
                pass
        return info

    m = _SVT_ENCODING_RE.search(line)
    if not m:
        return None
    current = int(m.group(1))
    total = int(m.group(2)) if m.group(2) else None
    return {"current_frame": current, "total_frames": total}


def parse_ffmpeg_progress_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse an FFmpeg stderr/progress line containing ``frame=`` and optional ``fps=``."""
    m_frame = _FFMPEG_FRAME_RE.search(line)
    if not m_frame:
        return None
    info: Dict[str, Any] = {"current_frame": int(m_frame.group(1))}
    m_fps = _FFMPEG_FPS_RE.search(line)
    if m_fps:
        try:
            info["fps"] = float(m_fps.group(1))
        except ValueError:
            pass
    m_time = _FFMPEG_OUT_TIME_US_RE.search(line)
    if m_time:
        try:
            info["out_time_sec"] = int(m_time.group(1)) / 1_000_000.0
        except ValueError:
            pass
    return info


def estimate_total_frames(
    stream_info: VideoStreamInfo,
    encode_options: Optional[EncodeOptions] = None,
    duration_override_sec: Optional[float] = None,
) -> int:
    """Estimate total output frames from real duration (respecting trim) × output FPS."""
    out_fps = float(stream_info.fps or 0.0)
    if encode_options is not None:
        fps_mode = str(encode_options.fps_mode or "same").strip().lower()
        if fps_mode and fps_mode != "same":
            try:
                parsed_fps = float(fps_mode)
                if parsed_fps > 0:
                    out_fps = parsed_fps
            except ValueError:
                pass
        elif str(encode_options.deinterlace or "").endswith("_bob") and out_fps > 0:
            out_fps *= 2.0

    duration = (
        float(duration_override_sec)
        if duration_override_sec is not None and duration_override_sec > 0
        else float(stream_info.duration_sec or 0.0)
    )
    if duration > 0.0 and out_fps > 0.0:
        return max(1, int(round(duration * out_fps)))
    if stream_info.nb_frames and stream_info.nb_frames > 0:
        return int(stream_info.nb_frames)
    return 1


def build_progress_payload(
    *,
    stage: str,
    current_frame: int,
    total_frames: int,
    elapsed_sec: float,
    stage_elapsed_sec: Optional[float] = None,
    fps_override: Optional[float] = None,
    percent_override: Optional[float] = None,
    source_fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a normalized live-progress dictionary with percent, frames, fps, speed_x, elapsed, and ETA."""
    total = max(1, int(total_frames))
    curr = max(0, min(int(current_frame), total))
    elapsed = max(0.0, float(elapsed_sec))
    rate_elapsed = max(0.0, float(stage_elapsed_sec if stage_elapsed_sec is not None else elapsed))

    if fps_override is not None and fps_override > 0:
        fps = float(fps_override)
    elif curr > 0 and rate_elapsed > 0.05:
        fps = curr / rate_elapsed
    else:
        fps = 0.0

    if percent_override is not None:
        pct = max(0.0, min(100.0, float(percent_override)))
    else:
        pct = max(0.0, min(100.0, (curr / float(total)) * 100.0))

    eta_sec: Optional[float] = None
    if pct >= 100.0 or curr >= total:
        eta_sec = 0.0
    elif fps > 0.05:
        eta_sec = max(0.0, (total - curr) / fps)

    speed_x: Optional[float] = None
    if source_fps is not None and source_fps > 0.0 and fps > 0.0:
        speed_x = round(fps / float(source_fps), 2)

    payload: Dict[str, Any] = {
        "stage": stage,
        "percent": round(pct, 1),
        "current_frame": curr,
        "total_frames": total,
        "fps": round(fps, 1),
        "elapsed_sec": round(elapsed, 1),
        "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
    }
    if speed_x is not None:
        payload["speed_x"] = speed_x
    if source_fps is not None and source_fps > 0.0:
        payload["source_fps"] = round(float(source_fps), 3)
    return payload
