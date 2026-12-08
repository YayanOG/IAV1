"""Unit tests for PQ/HLG HDR transfer curves, scene classification, and Delta-QP ROI maps."""

from __future__ import annotations

import numpy as np

from src.color_hdr.inspector import ColorInfo, HDRFormat
from src.gpu_analyzer.analyzer import HybridPerceptualAnalyzer
from src.gpu_analyzer.base import BasePerceptualAnalyzer, SceneType
from src.gpu_analyzer.hdr_norm import (
    hlg_inverse_oetf_to_nits,
    nits_to_pq_oetf,
    normalize_code_values,
    normalize_luma_hdr_aware,
    pq_eotf_to_nits,
)
from src.profiles.loader import load_profile


def test_pq_eotf_oetf_roundtrip() -> None:
    test_nits = np.array([0.005, 0.1, 1.0, 10.0, 100.0, 1000.0, 4000.0, 10000.0], dtype=np.float32)
    pq = nits_to_pq_oetf(test_nits)
    recovered = pq_eotf_to_nits(pq)
    assert np.all(np.diff(pq) > 0.0), "PQ curve must be strictly monotonic"
    np.testing.assert_allclose(recovered, test_nits, rtol=1e-3, atol=1e-3)
    # 100 nits is ~0.5081 in SMPTE ST 2084
    assert 0.50 <= float(pq[4]) <= 0.52


def test_hlg_curve_monotonic_and_bounded() -> None:
    sig = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    nits = hlg_inverse_oetf_to_nits(sig, peak_nits=1000.0)
    assert float(nits[0]) == 0.0
    assert abs(float(nits[-1]) - 1000.0) < 1e-2
    assert np.all(np.diff(nits) >= 0.0)


def test_studio_vs_full_range_normalization() -> None:
    studio = np.array([64, 502, 940], dtype=np.uint16)
    norm_tv = normalize_code_values(studio, bit_depth=10, is_full_range=False)
    assert abs(float(norm_tv[0]) - 0.0) < 1e-5
    assert abs(float(norm_tv[1]) - 0.5) < 1e-3
    assert abs(float(norm_tv[2]) - 1.0) < 1e-5

    full = np.array([0, 1023], dtype=np.uint16)
    norm_pc = normalize_code_values(full, bit_depth=10, is_full_range=True)
    assert abs(float(norm_pc[0]) - 0.0) < 1e-5
    assert abs(float(norm_pc[1]) - 1.0) < 1e-5


def test_delta_qp_protects_dark_gradients_and_compresses_flat_bg() -> None:
    vod = load_profile("vod")
    analyzer = HybridPerceptualAnalyzer(config=vod.analyzer, device="cpu")
    assert isinstance(analyzer, BasePerceptualAnalyzer)

    # 256x256 frame: top half dark smooth gradient (anti-banding), bottom half uniform bright flat
    frame = np.zeros((256, 256), dtype=np.uint16)
    ramp = np.linspace(75.0, 230.0, 256, dtype=np.float32)
    frame[:128, :] = np.rint(ramp[None, :]).astype(np.uint16)
    frame[128:, :] = 760  # Pure uniform bright flat background

    sdr_10 = ColorInfo(bit_depth=10, hdr_format=HDRFormat.SDR)
    result = analyzer.analyze_frame(frame, sdr_10)

    assert result.grid_shape == (4, 4)
    top_mean = float(np.mean(result.delta_qp_map[:2, :]))
    bottom_mean = float(np.mean(result.delta_qp_map[2:, :]))
    assert top_mean < 0.0, f"Expected negative Delta-QP on dark smooth gradient, got {top_mean}"
    assert bottom_mean > 0.0, f"Expected positive Delta-QP on flat uniform region, got {bottom_mean}"
    assert top_mean < bottom_mean


def test_hdr10_pq_dark_shadow_protection() -> None:
    vod = load_profile("vod")
    analyzer = HybridPerceptualAnalyzer(config=vod.analyzer, device="cpu")

    # 128x128 smooth HDR10 PQ shadow ramp from 0.2 to 10 nits
    nits_ramp = np.linspace(0.2, 10.0, 128, dtype=np.float32)[None, :]
    nits_2d = np.broadcast_to(nits_ramp, (128, 128))
    pq_codes = np.rint(64.0 + nits_to_pq_oetf(nits_2d) * 876.0).astype(np.uint16)

    hdr_info = ColorInfo(
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_matrix="bt2020nc",
        bit_depth=10,
        hdr_format=HDRFormat.HDR10,
    )
    norm = normalize_luma_hdr_aware(pq_codes, hdr_info)
    assert float(np.mean(norm.nits)) < 15.0

    analysis = analyzer.analyze_frame(pq_codes, hdr_info)
    assert analysis.grid_shape == (2, 2)
    assert float(np.mean(analysis.delta_qp_map)) < 0.0


def test_scene_classification_all_four_categories() -> None:
    vod = load_profile("vod")
    analyzer = HybridPerceptualAnalyzer(config=vod.analyzer, device="cpu")
    color = ColorInfo(bit_depth=10, hdr_format=HDRFormat.SDR)

    # 1. Anime: large flat cel areas + thin sharp black lines
    anime = np.full((256, 256), 720, dtype=np.uint16)
    anime[40:200, 40:200] = 520
    anime[40:42, 40:200] = 68
    anime[198:200, 40:200] = 68
    anime[40:200, 40:42] = 68
    anime[40:200, 198:200] = 68
    for i in range(256):
        anime[i, i] = 68
    res_anime = analyzer.analyze_frame(anime, color)
    assert res_anime.scene_type == SceneType.ANIME

    # 2. YouTube Text/UI: dense high-contrast 1-2px micro-strokes over clean dark UI
    analyzer.reset()
    ui = np.full((256, 256), 100, dtype=np.uint16)
    for y in range(20, 220, 10):
        for x in range(16, 240, 4):
            ui[y : y + 2, x : x + 2] = 900
    res_ui = analyzer.analyze_frame(ui, color)
    assert res_ui.scene_type == SceneType.YOUTUBE_TEXT_UI

    # 3. Cinema: naturalistic continuous textured mid-tones + grain
    analyzer.reset()
    rng = np.random.default_rng(7)
    xx, yy = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256))
    cinema = np.clip(
        200.0 + 380.0 * np.sin(xx * 6.0) * np.cos(yy * 5.0) + rng.normal(0.0, 28.0, (256, 256)),
        64,
        940,
    ).astype(np.uint16)
    res_cinema = analyzer.analyze_frame(cinema, color)
    assert res_cinema.scene_type == SceneType.CINEMA

    # 4. High motion: drastic frame-to-frame temporal change
    shifted = np.full((256, 256), 880, dtype=np.uint16)
    res_motion = analyzer.analyze_frame(shifted, color)
    assert res_motion.scene_type == SceneType.HIGH_MOTION


def test_non_multiple_of_64_grid_dimensions() -> None:
    live = load_profile("live")
    analyzer = HybridPerceptualAnalyzer(config=live.analyzer, device="cpu")
    frame = np.full((360, 640), 300, dtype=np.uint16)
    res = analyzer.analyze_frame(frame, ColorInfo(bit_depth=10))
    # ceil(360/64)=6, ceil(640/64)=10
    assert res.grid_shape == (6, 10)
