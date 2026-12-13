"""Regression tests for Capped CRF (--mbr), VBR 1/2-pass, CBR, roi_strength, and pipeline perf.

Author: YayanOG
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts import studio_server
from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo
from src.color_hdr.pixel_format import plan_pixel_pipeline
from src.encoder.capabilities import parse_svt_help_output
from src.encoder.options import EncodeOptions
from src.encoder.roi_writer import (
    apply_roi_strength,
    format_roi_line,
    normalize_roi_strength,
    resolve_roi_strength_scale,
)
from src.encoder.svt_av1 import (
    EncodeOverrides,
    build_ffmpeg_decode_y4m_command,
    build_progress_payload,
    build_svt_av1_command,
)
from src.gpu_analyzer.neural_model import (
    DEFAULT_MODEL_CANDIDATES,
    NeuralPerceptualAnalyzer,
)
from src.iav1_cli import build_parser
from src.profiles.loader import load_profile


def _full_psy_caps():
    return parse_svt_help_output(
        "--rc --crf --mbr --tbr --pass --stats --lp --pred-struct --progress "
        "--aq-mode --lookahead --enable-qm --qm-min --qm-max "
        "--tune [0-3] --variance-boost-strength --variance-boost-curve --psy-rd "
        "--sharpness --tf-strength --noise-norm-strength --luminance-qp-bias "
        "--roi-map-file --color-primaries --transfer-characteristics "
        "--matrix-coefficients --color-range",
        version_text="SVT-AV1-PSYEX v3.0.2-B",
    )


def _sample_stream() -> VideoStreamInfo:
    return VideoStreamInfo(
        path="clip_1080p30.mp4",
        codec_name="h264",
        width=1920,
        height=1080,
        fps_num=30,
        fps_den=1,
        duration_sec=8.0,
        nb_frames=240,
        color=ColorInfo(bit_depth=8, pix_fmt="yuv420p", hdr_format=HDRFormat.SDR),
    )


def test_four_rate_control_modes_svt_commands(tmp_path: Path) -> None:
    stream = _sample_stream()
    plan = plan_pixel_pipeline(stream.color, requested_bit_depth=10)
    vod = load_profile("vod")
    live = load_profile("live")
    caps = _full_psy_caps()
    roi = tmp_path / "roi.txt"
    stats = tmp_path / "2pass.stat"

    # 1. Capped CRF (Tope Inteligente): --rc 0 --crf 22 --mbr 900 + variance-boost + --lp 0
    cmd_ccrf, warn_ccrf = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "ccrf.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(
            rate_control="capped_crf",
            crf=22,
            max_bitrate_kbps=900,
            preset=6,
        ),
        roi_map_path=roi,
    )
    assert warn_ccrf == []
    assert cmd_ccrf[cmd_ccrf.index("--rc") + 1] == "0"
    assert cmd_ccrf[cmd_ccrf.index("--crf") + 1] == "22"
    assert cmd_ccrf[cmd_ccrf.index("--mbr") + 1] == "900"
    assert cmd_ccrf[cmd_ccrf.index("--lp") + 1] == "0"
    assert "--variance-boost-strength" in cmd_ccrf
    assert "--variance-boost-curve" in cmd_ccrf
    assert cmd_ccrf[cmd_ccrf.index("--tune") + 1] == "3"

    # 2. Pure CRF: --rc 0 --crf 24 without --mbr
    cmd_crf, warn_crf = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "crf.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="crf", crf=24, preset=6),
        roi_map_path=roi,
    )
    assert warn_crf == []
    assert cmd_crf[cmd_crf.index("--rc") + 1] == "0"
    assert cmd_crf[cmd_crf.index("--crf") + 1] == "24"
    assert "--mbr" not in cmd_crf

    # 3a. VBR 1-pass: --rc 1 --tbr 900, wide lookahead >= 60, tune clamped 3 -> 0
    cmd_vbr1, warn_vbr1 = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "vbr1.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="vbr", target_bitrate_kbps=900, preset=6, passes=1),
        roi_map_path=roi,
    )
    assert warn_vbr1 == []
    assert cmd_vbr1[cmd_vbr1.index("--rc") + 1] == "1"
    assert cmd_vbr1[cmd_vbr1.index("--tbr") + 1] == "900"
    assert int(cmd_vbr1[cmd_vbr1.index("--lookahead") + 1]) >= 60
    assert cmd_vbr1[cmd_vbr1.index("--tune") + 1] == "0"
    assert "--variance-boost-strength" in cmd_vbr1

    # 3b. VBR 2-pass: Pass 1 omits -b, sets --pass 1 --stats; Pass 2 sets -b --pass 2 --stats
    cmd_p1, _ = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=None,
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="vbr", target_bitrate_kbps=900, preset=6, passes=2),
        roi_map_path=roi,
        pass_number=1,
        stats_file=stats,
    )
    assert "-b" not in cmd_p1
    assert cmd_p1[cmd_p1.index("--pass") + 1] == "1"
    assert cmd_p1[cmd_p1.index("--stats") + 1] == str(stats)

    cmd_p2, _ = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "vbr2.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="vbr", target_bitrate_kbps=900, preset=6, passes=2),
        roi_map_path=roi,
        pass_number=2,
        stats_file=stats,
    )
    assert "-b" in cmd_p2
    assert cmd_p2[cmd_p2.index("--pass") + 1] == "2"
    assert cmd_p2[cmd_p2.index("--stats") + 1] == str(stats)

    # 4. Live CBR: --rc 2 --tbr 4500 --pred-struct 1 without variance-boost
    cmd_cbr, warn_cbr = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "cbr.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=live,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="cbr", target_bitrate_kbps=4500, preset=9),
    )
    assert warn_cbr == []
    assert cmd_cbr[cmd_cbr.index("--rc") + 1] == "2"
    assert cmd_cbr[cmd_cbr.index("--tbr") + 1] == "4500"
    assert cmd_cbr[cmd_cbr.index("--pred-struct") + 1] == "1"
    assert "--variance-boost-strength" not in cmd_cbr


def test_roi_strength_auto_low_bitrate_and_exact_identity() -> None:
    assert normalize_roi_strength("Automático") == "auto"
    assert normalize_roi_strength("100%") == "100"
    assert normalize_roi_strength("75%") == "75"
    assert normalize_roi_strength("50") == "50"
    with pytest.raises(ValueError):
        normalize_roi_strength("200")

    # Standard CRF or high bitrate (>=1500 kbps) -> exact 1.0 identity (max_diff = 0)
    assert resolve_roi_strength_scale("auto", None, "crf") == 1.0
    assert resolve_roi_strength_scale("auto", 1500, "capped_crf") == 1.0
    assert resolve_roi_strength_scale("auto", 3000, "vbr") == 1.0
    assert resolve_roi_strength_scale("100", 900, "capped_crf") == 1.0

    # Low bitrate (<1500 kbps) in auto mode -> smooth attenuation
    s900 = resolve_roi_strength_scale("auto", 900, "capped_crf")
    assert 0.65 <= s900 <= 0.75
    assert resolve_roi_strength_scale("auto", 400, "vbr") == 0.5
    assert resolve_roi_strength_scale("75", 3000, "crf") == 0.75
    assert resolve_roi_strength_scale("50", 3000, "crf") == 0.5

    dqp = np.array([[-8, -4, 0], [4, 8, -6]], dtype=np.int8)
    # Identity preserves exact values (max_diff = 0)
    id_out = apply_roi_strength(dqp, 1.0)
    assert int(np.max(np.abs(id_out - dqp.astype(np.int32)))) == 0

    # Attenuated values stay strictly within smaller amplitude
    att_out = apply_roi_strength(dqp, s900)
    assert int(np.max(np.abs(att_out))) < int(np.max(np.abs(dqp)))
    line = format_roi_line(0, dqp, expected_shape=(2, 3), strength_scale=s900)
    assert line.startswith("0 -6 ")


def test_ffmpeg_decode_threads_and_redundant_filter_omission() -> None:
    stream = _sample_stream()
    plan = plan_pixel_pipeline(stream.color, requested_bit_depth=10)

    # No user filters -> omit redundant `-vf format=yuv420p10le`, keep `-threads 0`
    cmd_clean = build_ffmpeg_decode_y4m_command("ffmpeg.exe", "in.mp4", plan)
    assert "-threads" in cmd_clean and cmd_clean[cmd_clean.index("-threads") + 1] == "0"
    assert "-vf" not in cmd_clean
    assert cmd_clean[cmd_clean.index("-pix_fmt") + 1] == "yuv420p10le"

    # Real filter active -> include `-filter_threads 0` and `-vf`
    cmd_filt = build_ffmpeg_decode_y4m_command(
        "ffmpeg.exe", "in.mp4", plan, vf_chain=["scale=1280:720:flags=lanczos", "format=yuv420p10le"]
    )
    assert "-filter_threads" in cmd_filt and cmd_filt[cmd_filt.index("-filter_threads") + 1] == "0"
    assert "-vf" in cmd_filt


def test_cli_studio_server_and_progress_speed_x() -> None:
    parser = build_parser()

    # Capped CRF via studio_server -> real iav1 CLI parser
    cmd_cc = studio_server.build_encode_command(
        {
            "input_path": "a.mp4",
            "output_path": "b.mkv",
            "rate_control": "capped_crf",
            "crf": 22,
            "max_bitrate": 900,
            "preset": 6,
            "roi_strength": "auto",
        },
        iav1_exe=Path("iav1.exe"),
    )
    ns_cc = parser.parse_args(cmd_cc[1:])
    assert ns_cc.rate_control == "capped_crf"
    assert ns_cc.crf == 22
    assert ns_cc.max_bitrate == 900
    assert ns_cc.roi_strength == "auto"

    # VBR 2-pass via studio_server -> real iav1 CLI parser
    cmd_vbr2 = studio_server.build_encode_command(
        {
            "input_path": "a.mp4",
            "output_path": "b.mkv",
            "rate_control": "vbr",
            "bitrate": 900,
            "passes": 2,
            "preset": 6,
            "roi_strength": "75",
        },
        iav1_exe=Path("iav1.exe"),
    )
    ns_vbr2 = parser.parse_args(cmd_vbr2[1:])
    assert ns_vbr2.rate_control == "vbr"
    assert ns_vbr2.bitrate == 900
    assert ns_vbr2.passes == 2
    assert ns_vbr2.roi_strength == "75"

    # EncodeOptions serialization
    opts = EncodeOptions.from_dict(
        {"rate_control": "capped_crf", "max_bitrate_kbps": 900, "passes": 2, "roi_strength": "75%"}
    )
    assert opts.rate_control == "capped_crf"
    assert opts.max_bitrate_kbps == 900
    assert opts.passes == 2
    assert opts.roi_strength == "75"

    # Progress payload speed_x calculation
    prog = build_progress_payload(
        stage="Pasada 1/2",
        current_frame=120,
        total_frames=240,
        elapsed_sec=3.0,
        fps_override=36.0,
        source_fps=30.0,
    )
    assert prog["speed_x"] == 1.2
    assert prog["source_fps"] == 30.0


def test_8bit_to_10bit_fastpath_zero_diff_delta_qp_parity() -> None:
    """Verify 8-bit uint8 luma fast-path matches 10-bit (y8 << 2) uint16 with max_diff = 0."""
    onnx_model = DEFAULT_MODEL_CANDIDATES[0]
    if not onnx_model.is_file():
        pytest.skip("Production ONNX model not present")

    rng = np.random.default_rng(77)
    color10 = ColorInfo(bit_depth=10, pix_fmt="yuv420p10le", hdr_format=HDRFormat.SDR)
    frames_u8 = [rng.integers(16, 236, size=(256, 256), dtype=np.uint8) for _ in range(4)]
    frames_u16 = [(f.astype(np.uint16) << 2) for f in frames_u8]

    a_u8 = NeuralPerceptualAnalyzer(device="auto", model_path=onnx_model)
    a_u16 = NeuralPerceptualAnalyzer(device="auto", model_path=onnx_model)

    res_u8 = a_u8.analyze_frames_batch(frames_u8, color10)
    res_u16 = a_u16.analyze_frames_batch(frames_u16, color10)

    max_diff = max(
        int(np.max(np.abs(r8.delta_qp_map.astype(np.int16) - r16.delta_qp_map.astype(np.int16))))
        for r8, r16 in zip(res_u8, res_u16)
    )
    assert max_diff == 0
