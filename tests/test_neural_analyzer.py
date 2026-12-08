"""Unit tests for v0.2-alpha neural perceptual analyzer, training pipeline, and CLI integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.train_perceptual_net import _build_training_samples, train_numpy_fallback
from src.color_hdr.inspector import ColorInfo, HDRFormat
from src.gpu_analyzer.base import FrameAnalysis, SceneType
from src.gpu_analyzer.neural_model import (
    NeuralPerceptualAnalyzer,
    NumpyPerceptualNet,
    build_perceptual_input_channels,
)
from src.iav1_cli import build_parser
from src.profiles.loader import load_profile


def _sdr_10bit() -> ColorInfo:
    return ColorInfo(
        color_primaries="bt709",
        color_transfer="bt709",
        color_matrix="bt709",
        color_range="tv",
        bit_depth=10,
        pix_fmt="yuv420p10le",
        hdr_format=HDRFormat.SDR,
    )


def _hdr10_10bit() -> ColorInfo:
    return ColorInfo(
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_matrix="bt2020nc",
        color_range="tv",
        bit_depth=10,
        pix_fmt="yuv420p10le",
        hdr_format=HDRFormat.HDR10,
    )


def test_neural_analyzer_fallback_when_no_weights(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.onnx"
    analyzer = NeuralPerceptualAnalyzer(device="cpu", model_path=missing)
    assert not analyzer.is_neural_active
    assert analyzer.backend_name.startswith("neural-fallback(")

    frame = np.full((256, 384), 120, dtype=np.uint16)
    res = analyzer.analyze_frame(frame, _sdr_10bit())
    assert isinstance(res, FrameAnalysis)
    assert res.grid_shape == (4, 6)
    assert res.delta_qp_map.dtype == np.int8
    assert isinstance(res.scene_type, SceneType)


def test_neural_analyzer_loads_npz_and_runs_sdr_hdr10(tmp_path: Path) -> None:
    weights_path = tmp_path / "test_model.npz"
    NumpyPerceptualNet().save_npz(weights_path)

    analyzer = NeuralPerceptualAnalyzer(device="cpu", model_path=weights_path)
    assert analyzer.is_neural_active
    assert analyzer.backend_name == "neural-numpy"

    rng = np.random.default_rng(7)
    sdr_frame = rng.integers(64, 940, size=(192, 320), dtype=np.uint16)
    hdr_frame = rng.integers(64, 940, size=(192, 320), dtype=np.uint16)

    out_sdr = analyzer.analyze_frame(sdr_frame, _sdr_10bit())
    out_hdr = analyzer.analyze_frame(hdr_frame, _hdr10_10bit())

    assert out_sdr.grid_shape == (3, 5)
    assert out_hdr.grid_shape == (3, 5)
    assert out_sdr.delta_qp_map.min() >= analyzer.config.min_delta_qp
    assert out_sdr.delta_qp_map.max() <= analyzer.config.max_delta_qp
    assert out_hdr.backend == "neural-numpy"


def test_build_perceptual_input_channels_4d() -> None:
    luma = np.linspace(64, 940, 128 * 192, dtype=np.float32).reshape(128, 192)
    ch, prev_p, mad = build_perceptual_input_channels(luma, _hdr10_10bit())
    assert ch.shape == (1, 4, 128, 192)
    assert ch.dtype == np.float32
    assert prev_p is not None and prev_p.shape == (128, 192)
    assert mad == 0.0


def test_training_pipeline_numpy_fallback(tmp_path: Path) -> None:
    samples = _build_training_samples(num_samples=4, width=256, height=192, seed=123)
    assert len(samples) == 4

    out_npz = tmp_path / "trained.npz"
    net, losses = train_numpy_fallback(samples, epochs=3, lr=0.02, save_npz=out_npz)
    assert out_npz.is_file()
    assert len(losses) == 3
    assert np.isfinite(losses[-1])

    analyzer = NeuralPerceptualAnalyzer(device="cpu", model_path=out_npz)
    assert analyzer.is_neural_active
    res = analyzer.analyze_frame(np.full((192, 256), 200, dtype=np.uint16), _sdr_10bit())
    assert res.grid_shape == (3, 4)


def test_cli_and_profiles_analyzer_mode() -> None:
    parser = build_parser()
    args = parser.parse_args(["encode", "in.mkv", "-o", "out.mkv", "--analyzer", "neural"])
    assert args.analyzer == "neural"

    vod = load_profile("vod")
    live = load_profile("live")
    assert vod.analyzer.analyzer_mode == "auto"
    assert live.analyzer.analyzer_mode == "auto"
