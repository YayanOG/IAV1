"""Lightweight unit tests for IAV1 Studio backend, CLI command builder, and benchmark history.

Author: YayanOG
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from scripts import studio_server
from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo
from src.iav1_cli import build_parser


def _http_json(
    url: str,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_model_info_present_and_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    info_missing = studio_server.get_model_info(missing)
    assert info_missing["exists"] is False
    assert info_missing["size_bytes"] == 0
    assert "no encontrado" in info_missing["status_label"].lower()

    present = tmp_path / "iav1_perceptual_v02.onnx"
    present.write_bytes(b"0" * (2 * 1024 * 1024))
    info_present = studio_server.get_model_info(present)
    assert info_present["exists"] is True
    assert info_present["size_mb"] == 2.0
    assert info_present["updated_utc"] is not None
    assert info_present["status_label"] == "IAV1 v0.2 listo"


def test_build_encode_command_matches_real_iav1_cli() -> None:
    parser = build_parser()
    iav1_exe = Path("C:/IAV1/.venv/Scripts/iav1.exe")

    # 1. IAV1 Neural VOD
    cmd_neural = studio_server.build_encode_command(
        {
            "input_path": "C:/videos/anime.mkv",
            "output_path": "C:/videos/anime_iav1.mkv",
            "engine": "iav1_neural",
            "mode": "vod",
            "preset": 6,
            "crf": 26,
            "bit_depth": 10,
            "device": "cuda",
        },
        iav1_exe=iav1_exe,
    )
    assert cmd_neural[0] == str(iav1_exe)
    parsed_neural = parser.parse_args(cmd_neural[1:])
    assert parsed_neural.command == "encode"
    assert parsed_neural.input == "C:/videos/anime.mkv"
    assert parsed_neural.output == "C:/videos/anime_iav1.mkv"
    assert parsed_neural.mode == "vod"
    assert parsed_neural.preset == 6
    assert parsed_neural.crf == 26
    assert parsed_neural.bit_depth == 10
    assert parsed_neural.device == "cuda"
    assert parsed_neural.analyzer == "neural"
    assert parsed_neural.no_roi is False
    assert parsed_neural.no_psy is False

    # 2. SVT-AV1 Standard Live
    cmd_std = studio_server.build_encode_command(
        {
            "input_path": "C:/videos/stream.y4m",
            "output_path": "C:/videos/stream_svt.mkv",
            "engine": "svt_standard",
            "mode": "live",
            "preset": 9,
            "bitrate": 6000,
            "bit_depth": 10,
            "device": "auto",
        },
        iav1_exe=iav1_exe,
    )
    parsed_std = parser.parse_args(cmd_std[1:])
    assert parsed_std.mode == "live"
    assert parsed_std.bitrate == 6000
    assert parsed_std.crf is None
    assert parsed_std.no_roi is True
    assert parsed_std.no_psy is True


def test_build_benchmark_command_matches_real_iav1_cli(tmp_path: Path) -> None:
    parser = build_parser()
    iav1_exe = Path("C:/IAV1/.venv/Scripts/iav1.exe")

    cmd = studio_server.build_benchmark_command(
        {
            "input_path": "C:/IAV1/custom_samples/CSGO.y4m",
            "crfs": "24,30,36",
            "preset": 8,
            "mode": "vod",
            "bit_depth": 10,
            "device": "auto",
            "output_dir": str(tmp_path / "results"),
            "save_videos_dir": str(tmp_path / "videos"),
        },
        iav1_exe=iav1_exe,
    )
    parsed = parser.parse_args(cmd[1:])
    assert parsed.command == "benchmark"
    assert parsed.input == "C:/IAV1/custom_samples/CSGO.y4m"
    assert parsed.crfs == "24,30,36"
    assert parsed.preset == 8
    assert parsed.mode == "vod"
    assert parsed.bit_depth == 10
    assert parsed.save_videos_dir == str(tmp_path / "videos")


def test_parse_benchmark_report_and_history_store(tmp_path: Path) -> None:
    raw_report = {
        "input_path": "C:/IAV1/custom_samples/Arcane.mkv",
        "mode": "vod",
        "preset": 8,
        "timestamp_utc": "2026-12-10T10:00:00Z",
        "bd_rate_ssimulacra2_pct": -6.42,
        "bd_rate_vmaf_neg_pct": -4.15,
        "standard_points": [
            {
                "variant": "svt_av1_standard",
                "crf": 30,
                "size_mb": 10.0,
                "bitrate_kbps": 5000.0,
                "elapsed_sec": 12.5,
                "fps": 28.0,
                "vmaf_neg": 92.1,
                "ssimulacra2": 78.4,
                "psnr_avg": 41.2,
                "ssim_all": 0.971,
                "output_path": "C:/temp/std_crf30.mkv",
            }
        ],
        "iav1_points": [
            {
                "variant": "iav1_v0_1",
                "crf": 30,
                "size_mb": 9.4,
                "bitrate_kbps": 4700.0,
                "elapsed_sec": 13.8,
                "fps": 25.4,
                "vmaf_neg": 93.3,
                "ssimulacra2": 81.9,
                "psnr_avg": 41.5,
                "ssim_all": 0.975,
                "avg_analysis_ms": 2.4,
                "output_path": "C:/temp/iav1_crf30.mkv",
            }
        ],
    }

    parsed = studio_server.parse_benchmark_report(raw_report)
    summary = parsed["summary"]
    assert parsed["clip_name"] == "Arcane.mkv"
    assert parsed["crfs"] == [30]
    assert summary["std_ssimulacra2"] == 78.4
    assert summary["iav1_ssimulacra2"] == 81.9
    assert summary["ssimulacra2_delta"] == 3.5
    assert summary["bitrate_delta_pct"] == -6.0
    assert summary["size_delta_pct"] == -6.0
    assert summary["time_delta_sec"] == 1.3
    assert len(parsed["comparison_videos"]) == 3

    store = studio_server.BenchmarkHistoryStore(tmp_path / "studio_benchmarks.json")
    assert store.load() == []
    saved = store.append(parsed)
    assert "id" in saved
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0]["clip_name"] == "Arcane.mkv"
    assert store.delete(saved["id"]) is True
    assert store.load() == []


def test_http_endpoints_model_info_and_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = tmp_path / "iav1_perceptual_v02.onnx"
    fake_model.write_bytes(b"onnx-stub" * 1024)
    fake_video = tmp_path / "clip_hdr.mkv"
    fake_video.write_bytes(b"video-stub" * 2048)
    fake_ffprobe = tmp_path / "ffprobe.exe"
    fake_ffprobe.write_bytes(b"stub")

    def _fake_inspect_media(path: Path | str, ffprobe_path: Path | None = None) -> VideoStreamInfo:
        return VideoStreamInfo(
            path=str(path),
            codec_name="hevc",
            width=3840,
            height=2160,
            fps_num=24000,
            fps_den=1001,
            duration_sec=125.4,
            nb_frames=3006,
            color=ColorInfo(
                color_primaries="bt2020",
                color_transfer="smpte2084",
                color_matrix="bt2020nc",
                color_range="tv",
                bit_depth=10,
                pix_fmt="yuv420p10le",
                hdr_format=HDRFormat.HDR10,
            ),
            has_audio=True,
            has_subtitles=False,
        )

    monkeypatch.setattr(studio_server, "inspect_media", _fake_inspect_media)

    server = studio_server.create_studio_server(
        host="127.0.0.1",
        port=0,
        model_path=fake_model,
        history_path=tmp_path / "studio_benchmarks.json",
        frames_dir=tmp_path / "studio_frames",
        ffprobe_exe=fake_ffprobe,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        status, model_data = _http_json(f"{base}/api/model-info")
        assert status == 200
        assert model_data["exists"] is True
        assert model_data["status_label"] == "IAV1 v0.2 listo"

        status, probe_data = _http_json(
            f"{base}/api/probe",
            method="POST",
            payload={"path": str(fake_video)},
        )
        assert status == 200
        assert probe_data["resolution"] == "3840×2160"
        assert probe_data["bit_depth"] == 10
        assert probe_data["color_label"] == "HDR10 PQ"
        assert probe_data["duration_formatted"] == "02:05"
        assert probe_data["default_output_path"].endswith("clip_hdr_iav1.mkv")

        status, missing_probe = _http_json(
            f"{base}/api/probe",
            method="POST",
            payload={"path": str(tmp_path / "nope.mkv")},
        )
        assert status == 404
        assert "error" in missing_probe

        status, hist_data = _http_json(f"{base}/api/benchmarks/history")
        assert status == 200
        assert hist_data["history"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
