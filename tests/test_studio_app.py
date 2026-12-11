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
    assert info_present["status_label"] == "IAV1 General v0.2 listo"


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
        "input_path": "C:/IAV1/custom_samples/sample_1080p.mkv",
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
    assert parsed["clip_name"] == "sample_1080p.mkv"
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
    assert loaded[0]["clip_name"] == "sample_1080p.mkv"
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
        assert model_data["status_label"] == "IAV1 General v0.2 listo"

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


def test_video_filter_chain_crop_scale_pad_and_filters() -> None:
    from src.encoder.options import EncodeOptions, build_video_filter_chain

    opts = EncodeOptions.from_dict(
        {
            "deinterlace": "bwdif",
            "deblock": "light",
            "denoise": "hqdn3d_light",
            "hflip": True,
            "rotate": 90,
            "crop_top": 20,
            "crop_bottom": 20,
            "crop_left": 10,
            "crop_right": 10,
            "resolution_limit": "720p",
            "keep_aspect": True,
            "pad_top": 10,
            "pad_bottom": 10,
            "pad_color": "black",
            "sharpen": "light",
            "grayscale": True,
            "fps_mode": "24",
        }
    )
    vf, out_w, out_h = build_video_filter_chain(
        opts,
        source_width=1920,
        source_height=1080,
        base_vf_chain=["format=yuv420p10le"],
    )
    joined = ",".join(vf)
    assert "bwdif=" in joined
    assert "deblock=" in joined
    assert "hqdn3d=" in joined
    assert "hflip" in vf
    assert "transpose=1" in vf
    assert "crop=1060:1880:10:20" in vf
    assert any(f.startswith("scale=") and "flags=lanczos" in f for f in vf)
    assert any(f.startswith("pad=") and "color=black" in f for f in vf)
    assert any(f.startswith("unsharp=") for f in vf)
    assert "hue=s=0" in vf
    assert "fps=24" in vf
    assert vf[-1] == "format=yuv420p10le"
    assert out_w % 2 == 0 and out_h % 2 == 0
    assert out_h <= 740


def test_mux_command_audio_subtitles_chapters_and_faststart(tmp_path: Path) -> None:
    from src.encoder.options import (
        EncodeOptions,
        write_ffmetadata_chapters,
    )
    from src.encoder.svt_av1 import build_ffmpeg_mux_command

    ext_srt = tmp_path / "subs_es.srt"
    ext_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nHola\n", encoding="utf-8")

    opts = EncodeOptions.from_dict(
        {
            "container": "mp4",
            "web_optimized": True,
            "preserve_metadata": True,
            "color_range": "full",
            "audio_tracks": [
                {"source_index": 0, "codec": "copy", "language": "jpn", "title": "Original"},
                {
                    "source_index": 1,
                    "codec": "opus",
                    "bitrate_kbps": 192,
                    "mixdown": "stereo",
                    "sample_rate": 48000,
                    "gain_db": 3.0,
                    "language": "spa",
                },
            ],
            "subtitle_tracks": [
                {"source_type": "embedded", "source_index": 0, "default": True, "forced": False, "language": "spa"},
                {"source_type": "external", "file_path": str(ext_srt), "default": False, "forced": True, "language": "spa"},
            ],
            "create_chapters": True,
            "chapters": [
                {"index": 1, "start_sec": 0.0, "end_sec": 60.0, "title": "Intro"},
                {"index": 2, "start_sec": 60.0, "end_sec": 180.0, "title": "Episodio"},
            ],
        }
    )

    ch_meta = write_ffmetadata_chapters(opts.chapters or [], tmp_path / "chapters.ffmeta")
    assert "[CHAPTER]" in ch_meta.read_text(encoding="utf-8")

    stream_info = VideoStreamInfo(
        path="input.mkv",
        codec_name="hevc",
        width=1920,
        height=1080,
        fps_num=24,
        fps_den=1,
        duration_sec=180.0,
        nb_frames=4320,
        color=ColorInfo(),
        has_audio=True,
        has_subtitles=True,
    )

    cmd = build_ffmpeg_mux_command(
        ffmpeg_binary="ffmpeg.exe",
        encoded_ivf=tmp_path / "enc.ivf",
        original_input=tmp_path / "input.mkv",
        output_path=tmp_path / "out.mp4",
        stream_info=stream_info,
        encode_options=opts,
        chapters_meta_path=ch_meta,
    )
    assert "-c:a:0" in cmd and "copy" in cmd
    assert "-c:a:1" in cmd and "libopus" in cmd
    assert "-b:a:1" in cmd and "192k" in cmd
    assert "-ac:a:1" in cmd and "2" in cmd
    assert "-ar:a:1" in cmd and "48000" in cmd
    assert "-filter:a:1" in cmd and "volume=+3.0dB" in cmd
    assert str(ext_srt) in cmd
    assert "-c:s:0" in cmd and "mov_text" in cmd
    assert "-disposition:s:0" in cmd and "default" in cmd
    assert "-disposition:s:1" in cmd and "forced" in cmd
    assert "-map_chapters" in cmd
    assert "-movflags" in cmd and "+faststart" in cmd
    assert "-color_range" in cmd and "pc" in cmd


def test_svt_extra_options_validation_and_cli_options_json(tmp_path: Path) -> None:
    from src.encoder.capabilities import EncoderCapabilities
    from src.encoder.options import EncodeOptions, parse_extra_svt_options
    from src.encoder.svt_av1 import EncodeOverrides, build_svt_av1_command
    from src.color_hdr.pixel_format import plan_pixel_pipeline
    from src.profiles.loader import load_profile

    parsed_pairs = parse_extra_svt_options("film-grain=8:enable-overlays=1")
    assert parsed_pairs == [("--film-grain", "8"), ("--enable-overlays", "1")]

    with pytest.raises(ValueError):
        parse_extra_svt_options("film-grain=8; rm -rf /")

    caps = EncoderCapabilities(
        flags=frozenset(
            {
                "--tune",
                "--fast-decode",
                "--profile",
                "--level",
                "--film-grain",
                "--color-range",
                "--color-primaries",
                "--transfer-characteristics",
                "--matrix-coefficients",
            }
        ),
        max_tune=3,
        is_psy_build=True,
    )
    stream_info = VideoStreamInfo(
        path="in.mkv",
        codec_name="h264",
        width=1920,
        height=1080,
        fps_num=24,
        fps_den=1,
        duration_sec=10.0,
        nb_frames=240,
        color=ColorInfo(),
    )
    opts = EncodeOptions.from_dict(
        {
            "tune": "ssim",
            "fast_decode": 2,
            "encoder_profile": "main",
            "encoder_level": "4.1",
            "extra_options": "film-grain=8",
        }
    )
    cmd, _ = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "out.ivf",
        stream_info=stream_info,
        pixel_plan=plan_pixel_pipeline(stream_info.color),
        profile=load_profile("vod"),
        capabilities=caps,
        overrides=EncodeOverrides(crf=28, preset=6),
        encode_options=opts,
    )
    assert "--tune" in cmd and cmd[cmd.index("--tune") + 1] == "2"
    assert "--fast-decode" in cmd and cmd[cmd.index("--fast-decode") + 1] == "2"
    assert "--profile" in cmd and cmd[cmd.index("--profile") + 1] == "0"
    assert "--level" in cmd and cmd[cmd.index("--level") + 1] == "4.1"
    assert "--film-grain" in cmd and cmd[cmd.index("--film-grain") + 1] == "8"

    # CLI accepts --options-json without breaking existing args
    parser = build_parser()
    cli_cmd = studio_server.build_encode_command(
        {
            "input_path": "a.mkv",
            "output_path": "b.mkv",
            "options_json": str(tmp_path / "opts.json"),
        },
        iav1_exe=Path("iav1.exe"),
    )
    ns = parser.parse_args(cli_cmd[1:])
    assert ns.options_json == str(tmp_path / "opts.json")


def test_http_queue_presets_and_extended_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_video = tmp_path / "movie.mkv"
    fake_video.write_bytes(b"stub" * 512)
    fake_ffprobe = tmp_path / "ffprobe.exe"
    fake_ffprobe.write_bytes(b"stub")

    def _fake_inspect(path: Path | str, ffprobe_path: Path | None = None) -> VideoStreamInfo:
        return VideoStreamInfo(
            path=str(path),
            codec_name="hevc",
            width=1920,
            height=1080,
            fps_num=24,
            fps_den=1,
            duration_sec=300.0,
            nb_frames=7200,
            color=ColorInfo(bit_depth=10, pix_fmt="yuv420p10le"),
            has_audio=True,
            has_subtitles=True,
        )

    def _fake_ext_probe(video_path: Path, ffprobe_bin: Path) -> Dict[str, Any]:
        return studio_server.parse_extended_ffprobe(
            {
                "streams": [
                    {
                        "index": 1,
                        "codec_type": "audio",
                        "codec_name": "flac",
                        "channels": 6,
                        "channel_layout": "5.1",
                        "sample_rate": "48000",
                        "tags": {"language": "jpn", "title": "Japonés 5.1"},
                        "disposition": {"default": 1, "forced": 0},
                    },
                    {
                        "index": 2,
                        "codec_type": "subtitle",
                        "codec_name": "ass",
                        "tags": {"language": "spa", "title": "Español"},
                        "disposition": {"default": 1, "forced": 0},
                    },
                ],
                "chapters": [
                    {"start_time": "0.0", "end_time": "90.0", "tags": {"title": "Opening"}},
                    {"start_time": "90.0", "end_time": "300.0", "tags": {"title": "Parte A"}},
                ],
            }
        )

    monkeypatch.setattr(studio_server, "inspect_media", _fake_inspect)
    monkeypatch.setattr(studio_server, "_probe_streams_and_chapters", _fake_ext_probe)

    server = studio_server.create_studio_server(
        host="127.0.0.1",
        port=0,
        history_path=tmp_path / "bench.json",
        queue_path=tmp_path / "queue.json",
        presets_path=tmp_path / "presets.json",
        frames_dir=tmp_path / "frames",
        ffprobe_exe=fake_ffprobe,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        # Extended /api/probe
        st, probe = _http_json(f"{base}/api/probe", "POST", {"path": str(fake_video)})
        assert st == 200
        assert len(probe["audio_tracks"]) == 1
        assert probe["audio_tracks"][0]["codec"] == "flac"
        assert probe["audio_tracks"][0]["language"] == "jpn"
        assert len(probe["subtitle_tracks"]) == 1
        assert probe["subtitle_tracks"][0]["is_text"] is True
        assert len(probe["chapters"]) == 2
        assert probe["chapters"][0]["title"] == "Opening"

        # Queue CRUD & reorder
        st, q0 = _http_json(f"{base}/api/queue")
        assert st == 200 and q0["items"] == []

        st, q_add1 = _http_json(
            f"{base}/api/queue/add",
            "POST",
            {"payload": {"input_path": str(fake_video), "output_path": str(tmp_path / "out1.mkv")}},
        )
        assert st == 201
        id1 = q_add1["item"]["id"]

        st, q_add2 = _http_json(
            f"{base}/api/queue/add",
            "POST",
            {"payload": {"input_path": str(fake_video), "output_path": str(tmp_path / "out2.mkv")}},
        )
        assert st == 201
        id2 = q_add2["item"]["id"]

        st, q_reord = _http_json(
            f"{base}/api/queue/reorder", "POST", {"id": id2, "direction": "up"}
        )
        assert st == 200
        assert [x["id"] for x in q_reord["items"]] == [id2, id1]

        st, q_rem = _http_json(f"{base}/api/queue/remove", "POST", {"id": id1})
        assert st == 200 and q_rem["removed"] is True
        assert len(q_rem["items"]) == 1

        st, q_clr = _http_json(f"{base}/api/queue/clear", "POST", {"mode": "all"})
        assert st == 200 and q_clr["items"] == []

        # Presets CRUD
        st, p0 = _http_json(f"{base}/api/presets")
        assert st == 200
        assert any(p["name"] == "IAV1 General" for p in p0["presets"])

        st, p_save = _http_json(
            f"{base}/api/presets/save",
            "POST",
            {"name": "Mi Preset Test", "description": "Custom", "config": {"crf": 24, "preset": 5}},
        )
        assert st == 201
        custom_id = p_save["preset"]["id"]

        # Factory preset deletion must be rejected
        st_bad, _ = _http_json(
            f"{base}/api/presets/delete", "POST", {"id": "factory_iav1_general"}
        )
        assert st_bad == 400

        st_del, p_del = _http_json(f"{base}/api/presets/delete", "POST", {"id": custom_id})
        assert st_del == 200 and p_del["deleted"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_unbuffered_cr_progress_parsing_and_eta() -> None:
    import io

    from src.encoder.options import EncodeOptions
    from src.encoder.svt_av1 import (
        build_progress_payload,
        estimate_total_frames,
        iter_unbuffered_lines,
        parse_ffmpeg_progress_line,
        parse_svt_progress_line,
    )

    # Simulate Windows SVT-AV1 CR-only progress output + FFmpeg status
    raw_stream = io.BytesIO(
        b"Svt[info]: Starting\rEncoding:    120\rEncoding:   240 / 480\rframe=  300 fps= 25.0\nDone\r\n"
    )
    lines = list(iter_unbuffered_lines(raw_stream, chunk_size=16))
    assert "Encoding:    120" in lines
    assert "Encoding:   240 / 480" in lines
    assert "frame=  300 fps= 25.0" in lines

    p1 = parse_svt_progress_line("Encoding:    120")
    assert p1 == {"current_frame": 120, "total_frames": None}

    p2 = parse_svt_progress_line("Encoding:   240 / 480")
    assert p2 == {"current_frame": 240, "total_frames": 480}

    pf = parse_ffmpeg_progress_line("frame=  300 fps= 25.0 q=24.0")
    assert pf is not None
    assert pf["current_frame"] == 300
    assert pf["fps"] == 25.0

    # Total frames respecting trim duration and output FPS
    stream_info = VideoStreamInfo(
        path="clip.mkv",
        codec_name="hevc",
        width=3840,
        height=2160,
        fps_num=24,
        fps_den=1,
        duration_sec=120.0,
        nb_frames=2880,
        color=ColorInfo(),
    )
    assert estimate_total_frames(stream_info, duration_override_sec=15.0) == 360
    assert estimate_total_frames(stream_info, encode_options=EncodeOptions(fps_mode="60"), duration_override_sec=10.0) == 600

    # Progress payload + ETA calculation
    payload = build_progress_payload(
        stage="Codificando IAV1",
        current_frame=12450,
        total_frames=29300,
        elapsed_sec=339.0,
        fps_override=24.8,
    )
    assert payload["stage"] == "Codificando IAV1"
    assert payload["percent"] == 42.5
    assert payload["current_frame"] == 12450
    assert payload["total_frames"] == 29300
    assert payload["fps"] == 24.8
    assert payload["eta_sec"] is not None
    assert 670.0 <= payload["eta_sec"] <= 685.0


def test_desktop_launcher_mode_and_browser_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = studio_server.create_studio_server(
        host="127.0.0.1",
        port=0,
        history_path=tmp_path / "bench.json",
        queue_path=tmp_path / "queue.json",
        presets_path=tmp_path / "presets.json",
        frames_dir=tmp_path / "frames",
    )
    try:
        # 1. Native --desktop mode with mocked pywebview
        created_kwargs: Dict[str, Any] = {}
        started = {"called": False}

        class _FakeEvents:
            def __init__(self) -> None:
                self.closed = []

        class _FakeWindow:
            def __init__(self) -> None:
                self.events = _FakeEvents()

        class _FakeWebview:
            def create_window(self, title: str, url: str, **kwargs: Any) -> _FakeWindow:
                created_kwargs["title"] = title
                created_kwargs["url"] = url
                created_kwargs.update(kwargs)
                return _FakeWindow()

            def start(self) -> None:
                started["called"] = True

        mode = studio_server.launch_studio_window(
            "http://127.0.0.1:9999",
            server,
            use_browser=False,
            webview_module=_FakeWebview(),
        )
        assert mode == "desktop"
        assert started["called"] is True
        assert created_kwargs["title"] == "IAV1 Studio Pro"
        assert created_kwargs["width"] == 1380
        assert created_kwargs["height"] == 860
        assert created_kwargs["min_size"] == (1060, 700)
        assert created_kwargs["background_color"] == "#000000"
        assert isinstance(created_kwargs["js_api"], studio_server.StudioDesktopApi)

        # 2. Manual --browser fallback
        browser_launched = {"cmd": None}

        class _FakeProc:
            def wait(self) -> int:
                return 0

        monkeypatch.setattr(studio_server, "find_app_browser", lambda: Path("C:/fake/msedge.exe"))
        monkeypatch.setattr(
            studio_server.subprocess,
            "Popen",
            lambda cmd, **kw: browser_launched.update({"cmd": cmd}) or _FakeProc(),
        )
        mode_fb = studio_server.launch_studio_window(
            "http://127.0.0.1:9999",
            server,
            use_browser=True,
        )
        assert mode_fb == "browser"
        assert browser_launched["cmd"] is not None
        assert "--app=http://127.0.0.1:9999" in browser_launched["cmd"]
    finally:
        server.server_close()


def test_iav1_general_v02_compatibility_and_universal_presets(tmp_path: Path) -> None:
    from src import models_registry

    # 1. Compatible loading of IAV1 General v0.2 via models/iav1_perceptual_v02.onnx alias
    onnx_file = tmp_path / "models" / "iav1_perceptual_v02.onnx"
    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    onnx_file.write_bytes(b"ONNX-GENERAL-V02" * 64)

    ckpt_file = tmp_path / "models" / "checkpoints" / "last_checkpoint.pt"
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    ckpt_file.write_bytes(b"ckpt")

    manifest_path = tmp_path / "models_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "repository": "YayanOG/IAV1",
                "models": [
                    {
                        "id": "v0.2-general",
                        "version": "v0.2",
                        "codename": "General",
                        "specialty": "general",
                        "display_name": "IAV1 General v0.2",
                        "filename": "iav1_perceptual_v02.onnx",
                        "aliases": ["models/iav1_perceptual_v02.onnx", "iav1_perceptual_v02.onnx"],
                        "github_release_tag": "v0.2",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    catalog = models_registry.list_models_catalog(
        active_model_path=onnx_file,
        releases_dir=tmp_path / "models" / "releases",
        manifest_path=manifest_path,
        checkpoint_path=ckpt_file,
    )
    assert catalog["active_model"]["display_name"] == "IAV1 General (Dev)"
    assert ".onnx" not in catalog["active_model"]["display_name"].lower()
    assert len(catalog["releases"]) == 1
    assert catalog["releases"][0]["display_name"] == "IAV1 General v0.2"
    assert catalog["releases"][0]["specialty"] == "general"
    assert catalog["releases"][0]["local_exists"] is True

    resolved = models_registry.resolve_model_path(
        "IAV1 General v0.2",
        active_model_path=onnx_file,
        releases_dir=tmp_path / "models" / "releases",
        manifest_path=manifest_path,
    )
    assert resolved == onnx_file.resolve()

    # 2. Universal factory presets without forced scaling or platform names
    names = [p["name"] for p in studio_server.FACTORY_PRESETS]
    assert names == [
        "IAV1 General",
        "IAV1 Máxima Fidelidad",
        "IAV1 Rápido",
        "IAV1 Prueba 15s",
    ]
    forbidden = ("web", "youtube", "1080p", "4k", "anime", "streaming")
    for p in studio_server.FACTORY_PRESETS:
        low = p["name"].lower()
        assert not any(bad in low for bad in forbidden), f"Unexpected preset name: {p['name']}"
        opts = p["config"]["options"]
        assert opts["resolution_limit"] == "none"
        assert opts["fps_mode"] == "same"
        assert opts["container"] == "mkv"
