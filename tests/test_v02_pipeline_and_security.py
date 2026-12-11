"""Fast unit tests for IAV1 v0.2 NVDEC fallback, overlapped pipeline, and repository hygiene."""

from __future__ import annotations

import io
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, List

from src.encoder.options import EncodeOptions
from src.encoder.pipeline import (
    OVERLAPPED_QUEUE_MAXSIZE,
    build_ffmpeg_nvdec_command,
    open_ffmpeg_decoder_with_fallback,
    run_overlapped_pipeline,
    should_use_nvdec,
)
from src.iav1_cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeProc:
    def __init__(self, stdout_bytes: bytes, returncode: int = 0) -> None:
        self.stdout = io.BytesIO(stdout_bytes)
        self.stderr = io.BytesIO(b"")
        self._rc = returncode
        self.terminated = False

    def poll(self) -> int:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return self._rc


def test_nvdec_selection_and_silent_cpu_fallback() -> None:
    """Verify NVDEC codec/format gating, CLI/options wiring, and silent CUDA -> CPU fallback."""
    assert should_use_nvdec("auto", "hevc", "sample_4k_hdr10.mkv") is True
    assert should_use_nvdec("auto", "h264", "sample_1080p.mp4") is True
    assert should_use_nvdec("auto", "av1", "clip.mkv") is True
    assert should_use_nvdec("auto", "vp9", "clip.webm") is True
    assert should_use_nvdec("auto", "rawvideo", "clip.y4m") is False
    assert should_use_nvdec("auto", "prores", "master.mov") is False
    assert should_use_nvdec("cpu", "hevc", "sample_4k_hdr10.mkv") is False

    base_cmd = ["ffmpeg", "-v", "error", "-i", "sample_4k_hdr10.mkv", "-pix_fmt", "yuv420p10le", "pipe:1"]
    gpu_cmd = build_ffmpeg_nvdec_command(base_cmd, use_nvdec=True)
    assert gpu_cmd[3:6] == ["-hwaccel", "cuda", "-i"]

    calls: List[List[str]] = []

    def fake_popen(cmd: List[str], **_kwargs: Any) -> _FakeProc:
        calls.append(list(cmd))
        if "-hwaccel" in cmd:
            return _FakeProc(b"", returncode=1)  # Simulate NVDEC failure
        return _FakeProc(b"FRAME_10BIT_DATA", returncode=0)

    proc, first_chunk, actual = open_ffmpeg_decoder_with_fallback(
        base_cmd=base_cmd,
        first_read_fn=lambda s: s.read(16),
        use_nvdec=True,
        popen_fn=fake_popen,
    )
    assert actual == "cpu"
    assert first_chunk == b"FRAME_10BIT_DATA"
    assert len(calls) == 2
    assert "-hwaccel" in calls[0]
    assert "-hwaccel" not in calls[1]
    assert proc.poll() == 0

    opts = EncodeOptions.from_dict({"hwaccel": "cuda"})
    assert opts.hwaccel == "cuda"
    parsed = build_parser().parse_args(["encode", "sample_1080p.mkv", "-o", "out.mkv", "--hwaccel", "cpu"])
    assert parsed.hwaccel == "cpu"


def test_overlapped_pipeline_bounded_queue_and_clean_cancellation() -> None:
    """Verify bounded queue producer-consumer throughput and deadlock-free cancellation."""
    received: List[int] = []

    def prod_normal(emit: Any, _cancel: threading.Event) -> None:
        for i in range(12):
            assert emit(i) is True

    def cons_normal(item: int, _cancel: threading.Event) -> None:
        received.append(item)

    completed = run_overlapped_pipeline(
        producer_fn=prod_normal,
        consumer_fn=cons_normal,
        queue_maxsize=OVERLAPPED_QUEUE_MAXSIZE,
    )
    assert completed is True
    assert received == list(range(12))

    # Cancellation under full-queue backpressure must terminate cleanly without deadlock
    cancel_ev = threading.Event()
    consumed_before_cancel: List[int] = []

    def prod_heavy(emit: Any, cancel: threading.Event) -> None:
        for i in range(1000):
            if cancel.is_set() or not emit(i):
                break

    def cons_cancel(item: int, cancel: threading.Event) -> None:
        consumed_before_cancel.append(item)
        if len(consumed_before_cancel) >= 3:
            cancel.set()

    t0 = time.perf_counter()
    done = run_overlapped_pipeline(
        producer_fn=prod_heavy,
        consumer_fn=cons_cancel,
        queue_maxsize=OVERLAPPED_QUEUE_MAXSIZE,
        cancel_event=cancel_ev,
    )
    elapsed = time.perf_counter() - t0
    assert done is False
    assert len(consumed_before_cancel) == 3
    assert elapsed < 2.0


def test_tracked_files_have_no_secrets_or_copyright_references() -> None:
    """Ensure git-tracked files contain zero secrets, private paths, or copyrighted titles."""
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in ("custom_samples/", "temp/", ".env", "*.key", "*.pem"):
        assert required in gitignore_text, f"Missing {required} in .gitignore"

    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]

    forbidden_filename_re = re.compile(r"(^|/)\.env($|\.)|\.key$|\.pem$", re.IGNORECASE)
    forbidden_titles_re = re.compile(
        r"House\.Of\.The\.Dragon|Demon\.Slayer|Kimetsu|Violet\.Evergarden|Arcane|The\.Last\.of\.Us|"
        r"C:\\Users\\|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY",
        re.IGNORECASE,
    )
    forbidden_tags_re = re.compile(r"\b(?:REMUX|BluRay|WEB-DL)\b")
    binary_exts = {".png", ".jpg", ".jpeg", ".onnx", ".ico", ".woff", ".ttf", ".zip", ".exe", ".dll", ".svg"}

    for rel in tracked:
        assert not forbidden_filename_re.search(rel), f"Secret file tracked by git: {rel}"
        if rel == "tests/test_v02_pipeline_and_security.py":
            continue
        if rel.startswith(("third_party/", "custom_samples/", "models/")):
            continue
        path = REPO_ROOT / rel
        if not path.is_file() or path.suffix.lower() in binary_exts:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        assert not forbidden_titles_re.search(content), f"Forbidden reference in {rel}"
        assert not forbidden_tags_re.search(content), f"Forbidden release tag in {rel}"
