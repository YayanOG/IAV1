"""Unit tests for Phase 1 perceptual quality audit improvements.

Covers:
- Synchronized colorimetry (`resolve_effective_color_info`)
- Border-replicated gradient/Laplacian channels (no 1080p zero dead band) & exact parity
- CFR 1:1 frame alignment (`-fps_mode cfr`) & `-sws_flags` / merged `scale=` deduplication
- Pan-subtracted, shadow-protected motion weight in `roi_generator`
- Superblock `sb_motion` & `delta_qp_float` population in `NeuralPerceptualAnalyzer`
- BPP-based `resolve_roi_strength_scale`, `stabilize_and_balance_roi_sequence` (static cap,
  zero-mean budget centering, EMA + scene-cut reset), and Lloyd-Max 8-segment quantization
- Coordinated SVT-AV1-PSY v3.0.2-B low-bitrate / ROI / Capped CRF / FPS-scaled keyint tuning

Author: YayanOG
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo
from src.color_hdr.pixel_format import plan_pixel_pipeline
from src.encoder.capabilities import parse_svt_help_output
from src.encoder.options import EncodeOptions
from src.encoder.roi_writer import (
    quantize_to_av1_segments,
    resolve_roi_strength_scale,
    stabilize_and_balance_roi_sequence,
    write_roi_map_file,
)
from src.encoder.svt_av1 import (
    EncodeOverrides,
    build_ffmpeg_decode_y4m_command,
    build_svt_av1_command,
    resolve_effective_color_info,
)
from src.gpu_analyzer.base import FrameAnalysis, SceneType
from src.gpu_analyzer.hdr_norm import (
    build_perceptual_input_channels_batch_torch,
    build_perceptual_input_channels_uniform_torch,
    color_info_lut_row,
)
from src.gpu_analyzer.neural_model import (
    NeuralPerceptualAnalyzer,
    NumpyPerceptualNet,
    build_perceptual_input_channels,
)
from src.gpu_analyzer.roi_generator import generate_delta_qp_map_numpy
from src.profiles.loader import load_profile


def _psy_v3_caps():
    return parse_svt_help_output(
        "--rc --crf --mbr --tbr --pass --stats --lp --pred-struct --progress "
        "--aq-mode --lookahead --enable-qm --qm-min --qm-max "
        "--tune [0-3] --enable-variance-boost --variance-boost-strength --variance-boost-curve "
        "--psy-rd --sharpness --tf-strength --noise-norm-strength --luminance-qp-bias "
        "--roi-map-file --color-primaries --transfer-characteristics "
        "--matrix-coefficients --color-range --keyint",
        version_text="SVT-AV1-PSYEX v3.0.2-B",
    )


def _stream(width: int = 1920, height: int = 1080, fps_num: int = 30, fps_den: int = 1) -> VideoStreamInfo:
    return VideoStreamInfo(
        path="clip.mp4",
        codec_name="h264",
        width=width,
        height=height,
        fps_num=fps_num,
        fps_den=fps_den,
        duration_sec=8.0,
        nb_frames=240,
        color=ColorInfo(bit_depth=8, pix_fmt="yuv420p", hdr_format=HDRFormat.SDR),
    )


def test_resolve_effective_color_info_and_cfr_sws_flags() -> None:
    hdr_in = ColorInfo(
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_matrix="bt2020nc",
        color_range="tv",
        bit_depth=12,
        pix_fmt="yuv420p12le",
        hdr_format=HDRFormat.HDR10,
    )
    opts = EncodeOptions(color_range="full", colorspace="bt709", fps_pacing="cfr")
    eff = resolve_effective_color_info(hdr_in, encode_options=opts, target_bit_depth=10)
    assert eff.color_range == "pc"
    assert eff.is_full_range is True
    assert eff.color_primaries == "bt709"
    assert eff.color_transfer == "bt709"
    assert eff.color_matrix == "bt709"
    assert eff.hdr_format == HDRFormat.SDR
    assert eff.bit_depth == 10

    plan_12to10 = plan_pixel_pipeline(hdr_in, requested_bit_depth=10)
    cmd_cfr = build_ffmpeg_decode_y4m_command(
        "ffmpeg.exe",
        "in.mkv",
        plan_12to10,
        vf_chain=["scale=1280:720:flags=lanczos", *plan_12to10.ffmpeg_vf_chain],
        encode_options=opts,
    )
    assert "-fps_mode" in cmd_cfr and cmd_cfr[cmd_cfr.index("-fps_mode") + 1] == "cfr"
    assert "-sws_flags" in cmd_cfr and cmd_cfr[cmd_cfr.index("-sws_flags") + 1] == "accurate_rnd+full_chroma_int"
    vf_str = cmd_cfr[cmd_cfr.index("-vf") + 1]
    # Adjacent resize + dither scale filters merged into a single scale= pass
    assert vf_str.count("scale=") == 1
    assert "sws_dither=ed" in vf_str

    # VFR mode omits -fps_mode cfr
    cmd_vfr = build_ffmpeg_decode_y4m_command(
        "ffmpeg.exe",
        "in.mkv",
        plan_12to10,
        encode_options=EncodeOptions(fps_pacing="vfr"),
    )
    assert "-fps_mode" not in cmd_vfr


def test_perceptual_border_replication_eliminates_zero_band_with_exact_parity() -> None:
    rng = np.random.default_rng(123)
    luma = rng.integers(64, 940, size=(136, 192), dtype=np.uint16)
    color = ColorInfo(bit_depth=10, pix_fmt="yuv420p10le", hdr_format=HDRFormat.SDR)

    ch_np, _, _ = build_perceptual_input_channels(luma, color)
    # 1px borders of grad (ch 1) and lap (ch 2) must equal adjacent interior rows/cols (non-zero)
    np.testing.assert_array_equal(ch_np[0, 1, -1, :], ch_np[0, 1, -2, :])
    np.testing.assert_array_equal(ch_np[0, 1, 0, :], ch_np[0, 1, 1, :])
    np.testing.assert_array_equal(ch_np[0, 2, -1, :], ch_np[0, 2, -2, :])
    np.testing.assert_array_equal(ch_np[0, 2, :, -1], ch_np[0, 2, :, -2])
    assert float(np.mean(ch_np[0, 1, -1, :])) > 0.0
    assert float(np.mean(ch_np[0, 2, -1, :])) > 0.0

    torch = pytest.importorskip("torch")
    y_t = torch.from_numpy(luma.astype(np.int32)).unsqueeze(0)
    ch_batch = build_perceptual_input_channels_batch_torch(
        y_t,
        hdr_kinds=torch.tensor([0]),
        is_full_range=torch.tensor([0]),
        bit_depth=10,
    ).numpy()
    ch_unif = build_perceptual_input_channels_uniform_torch(
        y_t,
        lut_row=color_info_lut_row(color),
        bit_depth=10,
    ).numpy()

    np.testing.assert_allclose(ch_batch, ch_np, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(ch_unif, ch_np, atol=1e-6, rtol=0.0)


def test_roi_generator_pan_and_shadow_protection() -> None:
    cfg = load_profile("vod").analyzer
    color = ColorInfo(bit_depth=10, hdr_format=HDRFormat.SDR)
    h, w = 256, 256
    # Dark smooth ramp with uniform camera pan (all blocks move identically at 0.20)
    ramp = np.linspace(0.06, 0.22, w, dtype=np.float32)[None, :]
    luma = np.broadcast_to(ramp, (h, w)).copy()
    nits = (luma ** 2.4) * 100.0
    grad = np.full((h, w), 0.005, dtype=np.float32)
    lap = np.zeros((h, w), dtype=np.float32)
    uniform_pan = np.full((h, w), 0.20, dtype=np.float32)

    dqp_no_motion = generate_delta_qp_map_numpy(
        luma, nits, grad, lap, color, SceneType.CINEMA, cfg, temporal_diff=None
    )
    dqp_uniform_pan = generate_delta_qp_map_numpy(
        luma, nits, grad, lap, color, SceneType.CINEMA, cfg, temporal_diff=uniform_pan
    )
    # Global pan subtracted via median -> zero motion penalty on uniform pan
    np.testing.assert_array_equal(dqp_uniform_pan, dqp_no_motion)


def test_neural_analyzer_populates_delta_qp_float_and_sb_motion(tmp_path: Path) -> None:
    weights_path = tmp_path / "m.npz"
    NumpyPerceptualNet().save_npz(weights_path)
    analyzer = NeuralPerceptualAnalyzer(device="cpu", model_path=weights_path)
    color = ColorInfo(bit_depth=10, pix_fmt="yuv420p10le", hdr_format=HDRFormat.SDR)

    f0 = np.full((128, 192), 200, dtype=np.uint16)
    f1 = f0.copy()
    f1[:64, :64] = 800  # strong motion only in top-left superblock

    r0 = analyzer.analyze_frame(f0, color)
    r1 = analyzer.analyze_frame(f1, color)

    assert r0.delta_qp_float is not None and r0.delta_qp_float.shape == (2, 3)
    assert r0.sb_motion is not None and float(np.max(r0.sb_motion)) == 0.0
    assert r1.sb_motion is not None and r1.sb_motion.shape == (2, 3)
    assert float(r1.sb_motion[0, 0]) > 0.5
    assert float(r1.sb_motion[1, 2]) == pytest.approx(0.0, abs=1e-5)


def test_roi_bpp_scaling_ema_centering_static_cap_and_lloyd_max(tmp_path: Path) -> None:
    # 1. BPP scaling: 1080p30 @ 900 kbps (~0.0145 bpp) vs 3000 kbps (~0.0482 bpp)
    s_low = resolve_roi_strength_scale("auto", 900, "capped_crf", width=1920, height=1080, fps=30.0)
    s_vlow = resolve_roi_strength_scale("auto", 500, "vbr", width=1920, height=1080, fps=30.0)
    s_hi = resolve_roi_strength_scale("auto", 3000, "vbr", width=1920, height=1080, fps=30.0)
    assert s_vlow == 0.45
    assert 0.45 < s_low < 0.60
    assert s_hi == 1.0

    # 2. stabilize_and_balance_roi_sequence: static boost cap, zero-mean shift, EMA + scene-cut reset
    sb_mot_hi = np.full((4, 4), 0.08, dtype=np.float32)
    sb_mot_hi[0, 0] = 0.001  # static logo superblock

    raw0 = np.full((4, 4), -4.0, dtype=np.float32)
    raw0[0, 0] = -8.0  # static logo wanting huge negative boost

    raw1 = np.full((4, 4), 2.0, dtype=np.float32)
    raw2 = np.full((4, 4), -2.0, dtype=np.float32)

    frames = [
        FrameAnalysis(
            frame_index=0,
            scene_type=SceneType.HIGH_MOTION,
            delta_qp_map=raw0.astype(np.int8),
            delta_qp_float=raw0,
            sb_motion=sb_mot_hi,
            metrics={"motion_mad": 0.075},
        ),
        FrameAnalysis(
            frame_index=1,
            scene_type=SceneType.CINEMA,
            delta_qp_map=raw1.astype(np.int8),
            delta_qp_float=raw1,
            sb_motion=np.zeros((4, 4), dtype=np.float32),
            metrics={"motion_mad": 0.002},
        ),
        FrameAnalysis(
            frame_index=2,
            scene_type=SceneType.HIGH_MOTION,
            delta_qp_map=raw2.astype(np.int8),
            delta_qp_float=raw2,
            sb_motion=np.full((4, 4), 0.25, dtype=np.float32),
            metrics={"motion_mad": 0.25},  # Scene cut (> 0.14) -> reset EMA
        ),
    ]

    # Check static cap in CRF (no zero-mean shift)
    stab_crf = stabilize_and_balance_roi_sequence(
        frames, strength_scale=1.0, rate_control="crf", temporal_smoothing=True
    )
    assert float(stab_crf[0][0, 0]) == pytest.approx(-2.5, abs=1e-4)
    # Frame 1 has zero motion -> alpha = 0.30 -> smoothed blend between frame 0 and frame 1
    expected_f1_cell = 0.30 * 2.0 + 0.70 * (-4.0)
    assert float(stab_crf[1][1, 1]) == pytest.approx(expected_f1_cell, abs=1e-4)
    # Frame 2 is scene cut -> exact reset to raw2
    assert float(stab_crf[2][1, 1]) == pytest.approx(-2.0, abs=1e-4)

    # Check soft zero-mean budget centering in VBR
    stab_vbr = stabilize_and_balance_roi_sequence(
        frames, strength_scale=1.0, rate_control="vbr", temporal_smoothing=False
    )
    assert float(np.mean(stab_vbr[0])) >= -0.35 - 1e-4
    assert float(np.mean(stab_vbr[2])) >= -0.35 - 1e-4

    # 3. Lloyd-Max 8-segment quantization preserves minority (<6%) critical region
    grid = np.zeros((10, 10), dtype=np.int32)
    # 95% background spread over 10 values [0..9], 5% minority critical text/shadow at -8
    bg_vals = np.arange(0, 10, dtype=np.int32)
    grid = np.resize(bg_vals, (10, 10)).astype(np.int32)
    grid[0, :5] = -8  # 5% of frame
    q = quantize_to_av1_segments(grid, max_segments=8)
    assert np.unique(q).size <= 8
    # Minority -8 region MUST remain strongly negative (not crushed to 0)
    assert float(np.mean(q[0, :5])) <= -6.0

    out_roi = tmp_path / "roi.txt"
    n_written = write_roi_map_file(
        frames, out_roi, width=256, height=256, block_size=64, strength_scale=0.8, rate_control="vbr"
    )
    assert n_written == 3


def test_svt_av1_psy_v302_coordinated_low_bitrate_and_roi_tuning(tmp_path: Path) -> None:
    stream_30 = _stream(1920, 1080, 30, 1)
    plan = plan_pixel_pipeline(stream_30.color, requested_bit_depth=10)
    vod = load_profile("vod")
    caps = _psy_v3_caps()
    roi = tmp_path / "roi.txt"

    # Capped CRF without explicit CRF at 900 kbps 1080p30 (bpp ~0.0145 < 0.02 -> base_crf = 32)
    cmd_low, warn_low = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "low.ivf",
        stream_info=stream_30,
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="capped_crf", crf=None, max_bitrate_kbps=900, preset=6),
        roi_map_path=roi,
    )
    assert warn_low == []
    assert cmd_low[cmd_low.index("--crf") + 1] == "32"
    assert cmd_low[cmd_low.index("--mbr") + 1] == "900"
    assert cmd_low[cmd_low.index("--keyint") + 1] == "300"  # 30 fps * 10 = 300
    assert cmd_low[cmd_low.index("--enable-variance-boost") + 1] == "1"
    assert cmd_low[cmd_low.index("--variance-boost-strength") + 1] == "1"
    assert "--luminance-qp-bias" not in cmd_low
    assert float(cmd_low[cmd_low.index("--psy-rd") + 1]) <= 0.80
    assert cmd_low[cmd_low.index("--sharpness") + 1] == "0"
    assert int(cmd_low[cmd_low.index("--qm-min") + 1]) >= 8
    assert int(cmd_low[cmd_low.index("--tf-strength") + 1]) >= 2

    # Capped CRF at higher bpp tiers: ~0.024 -> 28, ~0.048 -> 25, ~0.080 -> 22
    for mbr, expected_crf in [(1500, "28"), (3000, "25"), (5000, "22")]:
        c_tier, _ = build_svt_av1_command(
            svt_binary="SvtAv1EncApp.exe",
            output_ivf=tmp_path / f"t_{mbr}.ivf",
            stream_info=stream_30,
            pixel_plan=plan,
            profile=vod,
            capabilities=caps,
            overrides=EncodeOverrides(rate_control="capped_crf", crf=None, max_bitrate_kbps=mbr),
        )
        assert c_tier[c_tier.index("--crf") + 1] == expected_crf

    # Without ROI map in standard CRF -> luminance-qp-bias and full variance-boost-strength preserved
    cmd_no_roi, _ = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "noroi.ivf",
        stream_info=_stream(1920, 1080, 24, 1),
        pixel_plan=plan,
        profile=vod,
        capabilities=caps,
        overrides=EncodeOverrides(rate_control="crf", crf=26, use_roi_map=False),
        roi_map_path=None,
    )
    assert cmd_no_roi[cmd_no_roi.index("--keyint") + 1] == "240"
    assert cmd_no_roi[cmd_no_roi.index("--variance-boost-strength") + 1] == "2"
    assert "--luminance-qp-bias" in cmd_no_roi
    assert float(cmd_no_roi[cmd_no_roi.index("--psy-rd") + 1]) == pytest.approx(1.4)
