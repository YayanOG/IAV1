"""Regression tests for Frame-0 deadlock fix, live progress, and Studio Pro / Trainer Studio audits.

Author: YayanOG
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from scripts import studio_server, trainer_gui
from src.color_hdr.inspector import ColorInfo, HDRFormat, VideoStreamInfo
from src.color_hdr.pixel_format import plan_pixel_pipeline
from src.encoder.capabilities import parse_svt_help_output
from src.encoder.options import AudioTrackOption, EncodeOptions
from src.encoder.pipeline import (
    ANALYSIS_BATCH_SIZE,
    OVERLAPPED_QUEUE_MAXSIZE,
    _safe_queue_maxsize,
    _start_stderr_drain_thread,
    _write_all_cancellable,
    run_overlapped_pipeline,
)
from src.encoder.svt_av1 import (
    EncodeOverrides,
    build_svt_av1_command,
    iter_unbuffered_lines,
    parse_svt_progress_line,
)
from src.gpu_analyzer.neural_model import DEFAULT_MODEL_CANDIDATES, NeuralPerceptualAnalyzer
from src.profiles.loader import load_profile


def _http_raw(
    url: str,
    method: str = "GET",
    raw_body: bytes | None = None,
) -> Tuple[int, Dict[str, Any]]:
    headers = {"Content-Type": "application/json"} if raw_body is not None else {}
    req = urllib.request.Request(url, data=raw_body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_live_900kbps_roi_command_and_progress_formats(tmp_path: Path) -> None:
    """Verify --mode live --bitrate 900 + ROI emits --progress 2, avoids CBR warnings, and parses live progress."""
    stream = VideoStreamInfo(
        path="clip.mp4",
        codec_name="h264",
        width=1920,
        height=1080,
        fps_num=30,
        fps_den=1,
        duration_sec=4.0,
        nb_frames=120,
        color=ColorInfo(),
    )
    caps = parse_svt_help_output(
        "--rc --tbr --pred-struct --progress --aq-mode --lookahead --enable-qm --qm-min --qm-max "
        "--tune [0-3] --variance-boost-strength --variance-boost-curve --psy-rd --sharpness "
        "--roi-map-file --color-primaries --transfer-characteristics --matrix-coefficients --color-range",
        version_text="SVT-AV1-PSY v3.0.2-B",
    )
    roi_path = tmp_path / "roi.txt"
    roi_path.write_text("0 0\n", encoding="ascii")

    cmd, warnings = build_svt_av1_command(
        svt_binary="SvtAv1EncApp.exe",
        output_ivf=tmp_path / "out.ivf",
        stream_info=stream,
        pixel_plan=plan_pixel_pipeline(stream.color, requested_bit_depth=10),
        profile=load_profile("live"),
        capabilities=caps,
        overrides=EncodeOverrides(preset=8, target_bitrate_kbps=900, use_psy_tuning=True, use_roi_map=True),
        roi_map_path=roi_path,
    )
    assert warnings == []
    assert cmd[cmd.index("--rc") + 1] == "2"
    assert cmd[cmd.index("--tbr") + 1] == "900"
    assert cmd[cmd.index("--pred-struct") + 1] == "1"
    assert cmd[cmd.index("--progress") + 1] == "2"
    assert "--roi-map-file" in cmd
    assert "--variance-boost-strength" not in cmd
    assert "--variance-boost-curve" not in cmd

    # Verify --progress 2 parsing (aomenc-style)
    p2_stream = io.BytesIO(
        b"Svt[info]: start\r\n"
        b"Encoding frame    1 920.86 kbps 23.50 fps  \r"
        b"Encoding frame   42 895.10 kbps 34.15 fps  \r"
        b"SUMMARY\r\n"
    )
    lines_p2 = list(iter_unbuffered_lines(p2_stream, chunk_size=32))
    parsed_frames = [parse_svt_progress_line(ln) for ln in lines_p2]
    parsed_frames = [p for p in parsed_frames if p is not None]
    assert len(parsed_frames) == 2
    assert parsed_frames[0]["current_frame"] == 1
    assert parsed_frames[0]["fps"] == pytest.approx(23.5)
    assert parsed_frames[1]["current_frame"] == 42
    assert parsed_frames[1]["fps"] == pytest.approx(34.15)
    assert parsed_frames[1]["bitrate_kbps"] == pytest.approx(895.1)

    # Verify --progress 1 backspace-delimited updates yield incrementally
    p1_stream = io.BytesIO(
        b"Encoding          \x08\x08\x08\x08\x08\x08\x08\x08\x08        7"
        b"\x08\x08\x08\x08\x08\x08\x08\x08\x08       14\r\n"
    )
    lines_p1 = [s.strip() for s in iter_unbuffered_lines(p1_stream, chunk_size=16)]
    assert "Encoding" in lines_p1
    assert "7" in lines_p1
    assert "14" in lines_p1


def test_chunked_writer_partial_writes_and_early_subprocess_exit_wakeup() -> None:
    """Verify partial-write safety, queue headroom, stderr drain, and instant wakeup on early exit."""
    assert _safe_queue_maxsize(OVERLAPPED_QUEUE_MAXSIZE, ANALYSIS_BATCH_SIZE + 4) >= ANALYSIS_BATCH_SIZE + 4

    class _PartialWriter:
        def __init__(self, max_per_write: int) -> None:
            self.max_per_write = max_per_write
            self.buf = bytearray()

        def write(self, data: Any) -> int:
            chunk = bytes(data[: self.max_per_write])
            self.buf.extend(chunk)
            return len(chunk)

    payload = bytes(range(256)) * 512  # 128 KiB
    writer = _PartialWriter(max_per_write=10000)
    cancel = threading.Event()
    ok = _write_all_cancellable(writer, payload, cancel, slice_size=32768)
    assert ok is True
    assert bytes(writer.buf) == payload

    # Early subprocess exit must abort write immediately without hanging
    class _ExitedProc:
        def poll(self) -> int:
            return 1

    cancel2 = threading.Event()
    ok2 = _write_all_cancellable(_PartialWriter(1024), payload, cancel2, proc=_ExitedProc())
    assert ok2 is False
    assert cancel2.is_set() is True

    # Blocked producer must wake immediately when consumer fails early via on_cancel hook
    unblock_prod = threading.Event()
    on_cancel_called = threading.Event()

    def _blocking_producer(emit: Any, c: threading.Event) -> None:
        emit(1)
        unblock_prod.wait(timeout=5.0)

    def _failing_consumer(_item: Any, _c: threading.Event) -> None:
        raise RuntimeError("Simulated early SvtAv1EncApp failure")

    def _on_cancel() -> None:
        on_cancel_called.set()
        unblock_prod.set()

    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="Simulated early SvtAv1EncApp failure"):
        run_overlapped_pipeline(
            producer_fn=_blocking_producer,
            consumer_fn=_failing_consumer,
            queue_maxsize=4,
            on_cancel=_on_cancel,
        )
    assert on_cancel_called.is_set() is True
    assert (time.perf_counter() - t0) < 1.5

    # Stderr drain thread handles >16 KiB without blocking
    big_stderr = io.BytesIO((b"[ffmpeg warn] line payload 0123456789abcdef\n") * 500)
    sink: deque[str] = deque(maxlen=200)
    t_drain = _start_stderr_drain_thread(big_stderr, sink, name="test-stderr-drain")
    assert t_drain is not None
    t_drain.join(timeout=2.0)
    assert not t_drain.is_alive()
    assert len(sink) == 200


def test_studio_pro_audit_validations_and_malformed_json(tmp_path: Path) -> None:
    """Verify aligned bitrate/range/audio validations and safe HTTP 400 on invalid JSON."""
    cmd_900 = studio_server.build_encode_command(
        {
            "input_path": "clip with spaces.mp4",
            "output_path": "out with spaces.mkv",
            "mode": "live",
            "bitrate": 900,
            "preset": 8,
            "hwaccel": "auto",
            "range_mode": "seconds",
            "range_start": 1.0,
            "range_end": 3.0,
        },
        iav1_exe=Path("iav1.exe"),
    )
    assert "--bitrate" in cmd_900 and cmd_900[cmd_900.index("--bitrate") + 1] == "900"
    assert "--hwaccel" in cmd_900 and cmd_900[cmd_900.index("--hwaccel") + 1] == "auto"

    with pytest.raises(ValueError, match="200..100000"):
        studio_server.build_encode_command(
            {"input_path": "a.mp4", "output_path": "b.mkv", "mode": "live", "bitrate": 150}
        )

    with pytest.raises(ValueError, match="mayor que el inicial"):
        studio_server.build_encode_command(
            {
                "input_path": "a.mp4",
                "output_path": "b.mkv",
                "range_mode": "seconds",
                "range_start": 5.0,
                "range_end": 3.0,
            }
        )

    # Audio gain_db clamped cleanly to [-20, 20]
    atr = AudioTrackOption.from_dict({"source_index": 0, "codec": "opus", "gain_db": 45.0, "bitrate_kbps": 192})
    assert atr.gain_db == 20.0
    atr_lo = AudioTrackOption.from_dict({"source_index": 0, "codec": "opus", "gain_db": -99.0})
    assert atr_lo.gain_db == -20.0

    # Non-dict JSON body returns HTTP 400 (never 500)
    server = studio_server.create_studio_server(
        host="127.0.0.1",
        port=0,
        history_path=tmp_path / "h.json",
        queue_path=tmp_path / "q.json",
        presets_path=tmp_path / "p.json",
        frames_dir=tmp_path / "frames",
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        st, body = _http_raw(f"http://127.0.0.1:{port}/api/probe", "POST", b"[1, 2, 3]")
        assert st == 400
        assert "error" in body
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_trainer_studio_http_api_validation_patience_and_pywebview(tmp_path: Path) -> None:
    """Verify Trainer Studio HTTP /api/* endpoints, parameter guards, patience parsing, and pywebview launcher."""
    # Telemetry patience parsing
    line_patience = (
        "[ROUND 3 | PATCHES 5120 | CACHE 2.10 GB] [EPOCH 25] "
        "Train: 0.3120 | Val(EMA): 0.2980 | Best: 0.2910 | "
        "Mean dQP: -0.004 | Acc: 89.2% | LR: 4.50e-04 | VRAM: 410 MB | Patience: 5/48"
    )
    parsed = trainer_gui.parse_telemetry_line(line_patience)
    assert parsed is not None
    assert parsed["patience_cur"] == "5"
    assert parsed["patience_max"] == "48"

    custom_dir = tmp_path / "custom_samples"
    custom_dir.mkdir()
    (custom_dir / "sample_10bit.mkv").write_bytes(b"stub-video" * 100)

    server = trainer_gui.create_trainer_server(
        host="127.0.0.1",
        port=0,
        custom_dir=custom_dir,
        cache_dir=tmp_path / "cache",
        stop_file=tmp_path / "STOP_TRAINING",
        checkpoint_path=tmp_path / "ckpt.pt",
        onnx_path=tmp_path / "model.onnx",
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st, health = _http_raw(f"{base}/api/health")
        assert st == 200 and health["ok"] is True and health["author"] == "YayanOG"

        st, status = _http_raw(f"{base}/api/status")
        assert st == 200
        assert status["running"] is False
        assert status["dataset"]["count"] == 1
        assert "gpu" in status and "checkpoint" in status and "onnx" in status

        st, rescan = _http_raw(f"{base}/api/samples/rescan", "POST", b"{}")
        assert st == 200 and rescan["count"] == 1

        # Validation guards: out-of-range batch_size & unconfirmed reset must fail with HTTP 400
        st_bad_bs, err_bs = _http_raw(
            f"{base}/api/train/start", "POST", json.dumps({"batch_size": 9999}).encode("utf-8")
        )
        assert st_bad_bs == 400 and "Batch Size" in err_bs["error"]

        st_reset, err_reset = _http_raw(
            f"{base}/api/train/start", "POST", json.dumps({"reset": True}).encode("utf-8")
        )
        assert st_reset == 400 and "confirm_reset" in err_reset["error"]

        # Verify pywebview desktop launcher contract (AMOLED #000000)
        captured: Dict[str, Any] = {}

        class _FakeEvents:
            def __init__(self) -> None:
                self.closed: List[Any] = []

        class _FakeWindow:
            def __init__(self) -> None:
                self.events = _FakeEvents()

        class _FakeWebview:
            def create_window(self, title: str, url: str, **kw: Any) -> _FakeWindow:
                captured["title"] = title
                captured["url"] = url
                captured.update(kw)
                return _FakeWindow()

            def start(self, **_kw: Any) -> None:
                captured["started"] = True

        mode = trainer_gui.launch_trainer_window(base, server, use_browser=False, webview_module=_FakeWebview())
        assert mode == "desktop"
        assert captured["started"] is True
        assert captured["title"] == "IAV1 Trainer Studio"
        assert captured["background_color"] == "#000000"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_delta_qp_exact_zero_diff_parity_on_production_onnx() -> None:
    """Ensure trained models/iav1_perceptual_v02.onnx maintains exact max_diff=0 Delta-QP parity."""
    onnx_model = DEFAULT_MODEL_CANDIDATES[0]
    if not onnx_model.is_file():
        pytest.skip("Production ONNX model not present")

    rng = np.random.default_rng(2026)
    color = ColorInfo(bit_depth=10, pix_fmt="yuv420p10le", hdr_format=HDRFormat.SDR)
    frames = [rng.integers(64, 940, size=(256, 256), dtype=np.uint16) for _ in range(4)]

    a_single = NeuralPerceptualAnalyzer(device="auto", model_path=onnx_model)
    a_batch = NeuralPerceptualAnalyzer(device="auto", model_path=onnx_model)

    single_maps = [a_single.analyze_frame(f, color).delta_qp_map for f in frames]
    batch_maps = [r.delta_qp_map for r in a_batch.analyze_frames_batch(frames, color)]

    max_diff = max(int(np.max(np.abs(s.astype(np.int16) - b.astype(np.int16)))) for s, b in zip(single_maps, batch_maps))
    assert max_diff == 0
