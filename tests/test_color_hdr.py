"""Unit tests for colorimetry inspection, HDR/Dolby Vision detection, and pixel format planning."""

from __future__ import annotations

import pytest

from src.color_hdr.inspector import ColorInfo, HDRFormat, parse_ffprobe_payload
from src.color_hdr.pixel_format import plan_pixel_pipeline


def _make_probe_payload(
    pix_fmt: str = "yuv420p",
    primaries: str = "bt709",
    transfer: str = "bt709",
    matrix: str = "bt709",
    color_range: str = "tv",
    side_data: list | None = None,
    frame_side_data: list | None = None,
) -> dict:
    return {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "24000/1001",
                "duration": "10.0",
                "nb_frames": "240",
                "pix_fmt": pix_fmt,
                "color_primaries": primaries,
                "color_transfer": transfer,
                "color_space": matrix,
                "color_range": color_range,
                "side_data_list": side_data or [],
            },
            {"codec_type": "audio", "codec_name": "aac"},
        ],
        "frames": [{"side_data_list": frame_side_data or []}],
        "format": {"duration": "10.0"},
    }


def test_inspect_sdr_8bit_and_default_10bit_pipeline() -> None:
    info = parse_ffprobe_payload(_make_probe_payload(), source_path="sdr.mkv")
    assert info.color.bit_depth == 8
    assert info.color.hdr_format == HDRFormat.SDR
    assert info.has_audio is True
    assert info.has_subtitles is False

    # Default internal pipeline MUST upgrade 8-bit input to 10-bit yuv420p10le
    plan = plan_pixel_pipeline(info.color, requested_bit_depth=10)
    assert plan.target_bit_depth == 10
    assert plan.target_pix_fmt == "yuv420p10le"
    assert plan.encoder_backend == "svt-av1"


def test_inspect_hdr10_static_metadata() -> None:
    payload = _make_probe_payload(
        pix_fmt="yuv420p10le",
        primaries="bt2020",
        transfer="smpte2084",
        matrix="bt2020nc",
        frame_side_data=[
            {
                "side_data_type": "Mastering display metadata",
                "red_x": "34000/50000",
                "red_y": "16000/50000",
                "green_x": "13250/50000",
                "green_y": "34500/50000",
                "blue_x": "7500/50000",
                "blue_y": "3000/50000",
                "white_point_x": "15635/50000",
                "white_point_y": "16450/50000",
                "min_luminance": "50/10000",
                "max_luminance": "10000000/10000",
            },
            {
                "side_data_type": "Content light level metadata",
                "max_content": 1000,
                "max_average": 400,
            },
        ],
    )
    info = parse_ffprobe_payload(payload, source_path="hdr10.mkv")
    assert info.color.hdr_format == HDRFormat.HDR10
    assert info.color.is_pq is True
    assert info.color.mastering_display is not None
    assert "L(1000.0000,0.0050)" in info.color.mastering_display.to_svt_string()
    assert info.color.content_light is not None
    assert info.color.content_light.to_svt_string() == "1000,400"


def test_inspect_hlg_and_hdr10_plus() -> None:
    hlg = parse_ffprobe_payload(
        _make_probe_payload(
            pix_fmt="yuv420p10le",
            primaries="bt2020",
            transfer="arib-std-b67",
            matrix="bt2020nc",
        )
    )
    assert hlg.color.hdr_format == HDRFormat.HLG
    assert hlg.color.is_hlg is True

    hdr10p = parse_ffprobe_payload(
        _make_probe_payload(
            pix_fmt="yuv420p10le",
            primaries="bt2020",
            transfer="smpte2084",
            matrix="bt2020nc",
            frame_side_data=[{"side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)"}],
        )
    )
    assert hdr10p.color.hdr_format == HDRFormat.HDR10_PLUS
    assert hdr10p.color.has_hdr10_plus is True


def test_inspect_dolby_vision_profile_7_fel_warning() -> None:
    payload = _make_probe_payload(
        pix_fmt="yuv420p10le",
        primaries="bt2020",
        transfer="smpte2084",
        matrix="bt2020nc",
        side_data=[
            {
                "side_data_type": "DOVI configuration record",
                "dv_profile": 7,
                "dv_level": 6,
                "rpu_present_flag": 1,
                "el_present_flag": 1,
                "bl_present_flag": 1,
                "dv_bl_signal_compatibility_id": 6,
            }
        ],
    )
    info = parse_ffprobe_payload(payload, source_path="dovi_p7.mkv")
    assert info.color.hdr_format == HDRFormat.DOLBY_VISION
    assert info.color.dolby_vision is not None
    assert info.color.dolby_vision.is_profile_7_fel_candidate is True
    assert any("Profile 7" in w and "FEL" in w for w in info.warnings)


def test_12bit_dithering_and_archival_12bit_routing() -> None:
    color_12 = ColorInfo(
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_matrix="bt2020nc",
        bit_depth=12,
        pix_fmt="yuv420p12le",
        hdr_format=HDRFormat.HDR10,
    )
    # Normal SVT-AV1 path dithers 12-bit -> 10-bit
    dither_plan = plan_pixel_pipeline(color_12, requested_bit_depth=10, archival_12bit=False)
    assert dither_plan.target_bit_depth == 10
    assert dither_plan.target_pix_fmt == "yuv420p10le"
    assert dither_plan.encoder_backend == "svt-av1"
    assert any("sws_dither=ed" in vf for vf in dither_plan.ffmpeg_vf_chain)

    # Archival 12-bit routes to libaom-av1 with explicit hardware decoder warning
    arch_plan = plan_pixel_pipeline(color_12, archival_12bit=True)
    assert arch_plan.target_bit_depth == 12
    assert arch_plan.target_pix_fmt == "yuv420p12le"
    assert arch_plan.encoder_backend == "libaom-av1"
    assert any("hardware decoders" in w for w in arch_plan.warnings)

    # Explicit 8-bit on HDR emits banding warning
    plan_8 = plan_pixel_pipeline(color_12, requested_bit_depth=8)
    assert plan_8.target_bit_depth == 8
    assert plan_8.target_pix_fmt == "yuv420p"
    assert len(plan_8.warnings) >= 1

    with pytest.raises(ValueError):
        plan_pixel_pipeline(color_12, requested_bit_depth=14)
