"""Unit tests for VOD/Live profiles, dynamic SVT-AV1-PSY capability detection, ROI writer, and dataset policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.color_hdr.inspector import (
    ColorInfo,
    ContentLightLevel,
    HDRFormat,
    MasteringDisplayInfo,
    VideoStreamInfo,
)
from src.color_hdr.pixel_format import plan_pixel_pipeline
from src.dataset.auto_dataset import fetch_sample_slice
from src.encoder.capabilities import parse_svt_help_output
from src.encoder.roi_writer import expected_roi_grid_shape, format_roi_line, write_roi_map_file
from src.encoder.svt_av1 import (
    EncodeOverrides,
    build_ffmpeg_mux_command,
    build_libaom_12bit_command,
    build_svt_av1_command,
)
from src.gpu_analyzer.base import FrameAnalysis, SceneType
from src.profiles.loader import list_profiles, load_profile


def test_profiles_vod_and_live_characteristics() -> None:
    available = list_profiles()
    assert "vod" in available and "live" in available

    vod = load_profile("vod")
    assert vod.encoder.lookahead > 0
    assert vod.encoder.tune == 3
    assert vod.encoder.rc_mode == 0
    assert vod.analyzer.fast_path is False

    live = load_profile("live")
    assert live.encoder.lookahead == 0
    assert live.encoder.rc_mode == 2
    assert live.encoder.target_bitrate_kbps is not None
    assert live.analyzer.fast_path is True
    assert live.analyzer.frame_budget_ms <= 2.0


def test_dynamic_capability_detection_psy_vs_mainline() -> None:
    psy_help = """
      --crf                   CRF [1-70]
      --rc                    Rate control [0-2]
      --aq-mode               AQ [0-2]
      --lookahead             Lookahead [0-120]
      --enable-qm             QM [0-1]
      --qm-min                QM min [0-15]
      --qm-max                QM max [0-15]
      --roi-map-file          ROI map file
      --tune                  [0 = VQ, 1 = PSNR, 2 = SSIM, 3 = Subjective SSIM] [0-3]
      --variance-boost-strength  [1-4]
      --psy-rd                [PSY] [0.0-6.0]
      --sharpness             [0-7]
      --color-primaries       Primaries
      --transfer-characteristics Transfer
      --matrix-coefficients   Matrix
      --color-range           Range
      --mastering-display     MD
      --content-light         CL
      --hdr10plus-json        HDR10+ JSON
      --dolby-vision-rpu      DoVi RPU
    """
    psy_caps = parse_svt_help_output(psy_help, version_text="SVT-AV1-PSYEX v3.0.2-B")
    assert psy_caps.is_psy_build is True
    assert psy_caps.supports_tune(3) is True
    assert psy_caps.supports("--psy-rd") is True
    assert psy_caps.supports("--dolby-vision-rpu") is True

    mainline_help = """
      --crf                   CRF [1-63]
      --rc                    Rate control [0-2]
      --aq-mode               AQ [0-2]
      --lookahead             Lookahead [0-120]
      --tune                  [0 = VQ, 1 = PSNR, 2 = SSIM] [0-2]
      --color-primaries       Primaries
      --transfer-characteristics Transfer
      --matrix-coefficients   Matrix
      --color-range           Range
    """
    main_caps = parse_svt_help_output(mainline_help, version_text="SVT-AV1 v2.1.0")
    assert main_caps.is_psy_build is False
    assert main_caps.supports_tune(3) is False
    assert main_caps.supports("--psy-rd") is False
    assert main_caps.supports("--roi-map-file") is False


def test_build_svt_command_psy_and_fallback(tmp_path: Path) -> None:
    color = ColorInfo(
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_matrix="bt2020nc",
        color_range="tv",
        bit_depth=10,
        hdr_format=HDRFormat.HDR10,
        mastering_display=MasteringDisplayInfo(0.708, 0.292, 0.17, 0.797, 0.131, 0.046, 0.3127, 0.329, 0.005, 1000.0),
        content_light=ContentLightLevel(1000, 400),
    )
    stream = VideoStreamInfo(
        path="in.mkv",
        codec_name="hevc",
        width=1920,
        height=1080,
        fps_num=24,
        fps_den=1,
        duration_sec=5.0,
        nb_frames=120,
        color=color,
    )
    plan = plan_pixel_pipeline(color, requested_bit_depth=10)
    vod = load_profile("vod")

    psy_caps = parse_svt_help_output(
        "--rc --crf --aq-mode --lookahead --enable-qm --qm-min --qm-max "
        "--tune [0-3] --psy-rd --variance-boost-strength --sharpness "
        "--color-primaries --transfer-characteristics --matrix-coefficients --color-range "
        "--mastering-display --content-light --roi-map-file --hdr10plus-json --dolby-vision-rpu",
        version_text="SVT-AV1-PSY",
    )
    roi_p = tmp_path / "roi.txt"
    h10p = tmp_path / "hdr10p.json"
    rpu = tmp_path / "rpu.bin"

    cmd, warnings = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf="out.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=psy_caps,
        overrides=EncodeOverrides(crf=28, preset=7),
        roi_map_path=roi_p,
        hdr10plus_json_path=h10p,
        dovi_rpu_path=rpu,
    )
    assert "--tune" in cmd and cmd[cmd.index("--tune") + 1] == "3"
    assert "--psy-rd" in cmd
    assert "--roi-map-file" in cmd
    assert "--hdr10plus-json" in cmd
    assert "--dolby-vision-rpu" in cmd
    assert "--mastering-display" in cmd
    assert "--content-light" in cmd
    assert warnings == []

    # Minimal mainline binary should omit unsupported PSY/DoVi flags and warn cleanly
    minimal_caps = parse_svt_help_output(
        "--rc --crf --tune [0-2] --pred-struct --color-primaries --transfer-characteristics --matrix-coefficients --color-range",
        version_text="SVT-AV1",
    )
    cmd2, warn2 = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf="out.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=vod,
        capabilities=minimal_caps,
        roi_map_path=roi_p,
        dovi_rpu_path=rpu,
    )
    assert "--psy-rd" not in cmd2
    assert "--dolby-vision-rpu" not in cmd2
    assert "--roi-map-file" not in cmd2
    assert len(warn2) >= 2

    # Live CBR profile must automatically enable low-delay --pred-struct 1
    live = load_profile("live")
    live_cmd, _ = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf="live.ivf",
        stream_info=stream,
        pixel_plan=plan,
        profile=live,
        capabilities=minimal_caps,
    )
    assert "--rc" in live_cmd and live_cmd[live_cmd.index("--rc") + 1] == "2"
    assert "--pred-struct" in live_cmd and live_cmd[live_cmd.index("--pred-struct") + 1] == "1"


def test_roi_writer_alignment_and_clamping(tmp_path: Path) -> None:
    assert expected_roi_grid_shape(640, 360, 64) == (6, 10)
    grid = np.zeros((6, 10), dtype=np.int16)
    grid[0, 0] = -300  # must clamp to -255
    grid[5, 9] = 400   # must clamp to +255

    line = format_roi_line(0, grid, expected_shape=(6, 10))
    tokens = line.split()
    assert len(tokens) == 1 + 60
    assert tokens[0] == "0"
    assert tokens[1] == "-255"
    assert tokens[-1] == "255"

    # Verify AV1 MAX_SEGMENTS=8 enforcement when a frame has >8 distinct offsets
    many_vals = np.arange(-12, 12, dtype=np.int16).reshape(4, 6)
    q_line = format_roi_line(1, many_vals, expected_shape=(4, 6))
    q_offsets = [int(x) for x in q_line.split()[1:]]
    assert len(set(q_offsets)) <= 8

    out_file = tmp_path / "roi_map.txt"
    analyses = [
        FrameAnalysis(frame_index=i, scene_type=SceneType.CINEMA, delta_qp_map=grid)
        for i in range(3)
    ]
    written = write_roi_map_file(analyses, out_file, width=640, height=360, block_size=64)
    assert written == 3
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert lines[2].startswith("2 -255 ")


def test_mux_and_libaom_12bit_commands() -> None:
    color = ColorInfo(color_primaries="bt2020", color_transfer="smpte2084", color_matrix="bt2020nc", bit_depth=12)
    stream = VideoStreamInfo("in.mkv", "hevc", 1920, 1080, 24, 1, 5.0, 120, color, has_audio=True, has_subtitles=True)

    mux = build_ffmpeg_mux_command("ffmpeg", "enc.ivf", "in.mkv", "out.mkv", stream)
    assert "-c:a" in mux and "copy" in mux
    assert "-c:s" in mux
    assert "-color_trc" in mux and "smpte2084" in mux

    aom = build_libaom_12bit_command("ffmpeg", "in.mkv", "arch.mkv", stream, crf=22, cpu_used=5)
    assert "libaom-av1" in aom
    assert "yuv420p12le" in aom


def test_dataset_rejects_youtube_urls(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="YouTube"):
        fetch_sample_slice(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            output_path=tmp_path / "out.mkv",
        )
