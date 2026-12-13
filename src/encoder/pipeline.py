"""End-to-end hybrid perceptual AV1 encoding pipeline with NVDEC and overlapped GPU/CPU execution."""

from __future__ import annotations

import gc
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.color_hdr.hdr_metadata import extract_dolby_vision_rpu, extract_hdr10plus_json
from src.color_hdr.inspector import VideoStreamInfo, inspect_media
from src.color_hdr.pixel_format import plan_pixel_pipeline
from src.gpu_analyzer.analyzer import HybridPerceptualAnalyzer
from src.gpu_analyzer.base import BasePerceptualAnalyzer, FrameAnalysis
from src.gpu_analyzer.neural_model import DEFAULT_MODEL_CANDIDATES, NeuralPerceptualAnalyzer
from src.profiles.loader import EncodingProfile, load_profile

from .binary_resolver import resolve_toolchain
from .capabilities import EncoderCapabilities, detect_encoder_capabilities
from .options import EncodeOptions, build_video_filter_chain, write_ffmetadata_chapters
from .roi_writer import resolve_roi_strength_scale, write_roi_map_file
from .svt_av1 import (
    EncodeOverrides,
    _merge_duplicate_scale_filters,
    build_ffmpeg_decode_y4m_command,
    build_ffmpeg_mux_command,
    build_libaom_12bit_command,
    build_progress_payload,
    build_svt_av1_command,
    estimate_total_frames,
    iter_unbuffered_lines,
    parse_ffmpeg_progress_line,
    parse_svt_progress_line,
    resolve_effective_color_info,
    resolve_effective_rate_control,
)


@dataclass
class EncodeResult:
    """Summary metrics and diagnostics produced by ``encode_video``."""

    input_path: str
    output_path: str
    mode: str
    encoder_backend: str
    frames_encoded: int
    elapsed_sec: float
    fps: float
    output_size_bytes: int
    bitrate_kbps: float
    analyzer_backend: str = "none"
    avg_analysis_ms: float = 0.0
    scene_distribution: Dict[str, int] = field(default_factory=dict)
    svt_command: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    hwaccel_used: str = "cpu"


_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
NVDEC_COMPATIBLE_CODECS = frozenset({"h264", "hevc", "h265", "av1", "vp9"})
NVDEC_INCOMPATIBLE_EXTENSIONS = frozenset({".y4m", ".yuv", ".y4m2"})
OVERLAPPED_QUEUE_MAXSIZE = 16
Y4M_QUEUE_MAXSIZE = 16
ANALYSIS_BATCH_SIZE = 8
STDIN_WRITE_CHUNK_BYTES = 1024 * 1024
FFMPEG_STDOUT_BUFSIZE = 4 * 1024 * 1024
_PIPELINE_SENTINEL = object()


def _safe_queue_maxsize(requested: int, min_headroom: int = 4) -> int:
    """Guarantee bounded queue capacity always exceeds GPU batch size headroom."""
    return max(1, int(requested), int(min_headroom))


def _start_stderr_drain_thread(
    pipe: Any,
    sink: "deque[str]",
    name: str,
    on_line: Optional[Callable[[str], None]] = None,
) -> Optional[threading.Thread]:
    """Continuously drain a subprocess stderr pipe to prevent Windows 4 KB buffer deadlocks."""
    if pipe is None:
        return None

    def _runner() -> None:
        try:
            for line in iter_unbuffered_lines(pipe):
                clean = line.strip()
                if clean:
                    sink.append(clean)
                    if on_line is not None:
                        try:
                            on_line(clean)
                        except Exception:
                            pass
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    t = threading.Thread(target=_runner, name=name, daemon=True)
    t.start()
    return t


def _write_all_cancellable(
    stream: Any,
    data: bytes,
    cancel: threading.Event,
    proc: Any = None,
    slice_size: int = STDIN_WRITE_CHUNK_BYTES,
) -> bool:
    """Write ``data`` to a raw/buffered stdin pipe in cancellable slices handling partial writes."""
    if stream is None:
        cancel.set()
        return False
    view = memoryview(data)
    total = len(view)
    offset = 0
    step = max(4096, int(slice_size))
    while offset < total:
        if cancel.is_set():
            return False
        if proc is not None:
            try:
                if proc.poll() is not None:
                    cancel.set()
                    return False
            except Exception:
                pass
        end = min(offset + step, total)
        sub = view[offset:end]
        try:
            written = stream.write(sub)
        except (BrokenPipeError, OSError, ValueError):
            cancel.set()
            return False
        if written is None:
            # Some custom/mocked streams return None on full write
            offset = end
        elif written <= 0:
            cancel.set()
            return False
        else:
            offset += int(written)
    return True


def _release_gpu_memory_quietly() -> None:
    """Free cached PyTorch CUDA memory before launching a separate NVDEC FFmpeg process."""
    gc.collect()
    try:
        import sys

        if "torch" in sys.modules:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception:
        pass


def should_use_nvdec(hwaccel: str, codec_name: str, input_path: Path | str) -> bool:
    """Return True when FFmpeg ``-hwaccel cuda`` (NVDEC) should be attempted."""
    mode = (hwaccel or "auto").strip().lower()
    if mode == "cpu":
        return False
    if Path(input_path).suffix.lower() in NVDEC_INCOMPATIBLE_EXTENSIONS:
        return False
    codec = (codec_name or "").strip().lower()
    if codec not in NVDEC_COMPATIBLE_CODECS:
        return False
    return mode in {"auto", "cuda"}


def build_ffmpeg_nvdec_command(base_cmd: Sequence[str], use_nvdec: bool) -> List[str]:
    """Insert ``-hwaccel cuda`` before ``-i`` when NVDEC is enabled."""
    cmd = list(base_cmd)
    if not use_nvdec or "-hwaccel" in cmd:
        return cmd
    try:
        idx = cmd.index("-i")
    except ValueError:
        return cmd
    return cmd[:idx] + ["-hwaccel", "cuda"] + cmd[idx:]


def _terminate_process_quietly(proc: Any) -> None:
    """Close pipes and terminate a subprocess without raising or leaking handles."""
    for pipe_name in ("stdin", "stdout", "stderr"):
        pipe = getattr(proc, pipe_name, None)
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
                proc.wait(timeout=2.0)
        else:
            proc.wait(timeout=1.0)
    except Exception:
        pass


def open_ffmpeg_decoder_with_fallback(
    base_cmd: Sequence[str],
    first_read_fn: Callable[[Any], bytes],
    use_nvdec: bool,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> Tuple[Any, bytes, str]:
    """Start FFmpeg with NVDEC when requested, silently falling back to CPU on failure.

    Attaches non-blocking stderr draining during the NVDEC probe so noisy GPU/CUDA
    startup messages cannot fill the 4 KB Windows pipe buffer and stall ``first_read_fn``.
    Returns ``(proc, first_chunk, actual_hwaccel)`` where ``actual_hwaccel`` is
    ``"cuda"`` or ``"cpu"``.
    """
    if use_nvdec:
        gpu_cmd = build_ffmpeg_nvdec_command(base_cmd, use_nvdec=True)
        proc_gpu: Any = None
        try:
            popen_kw: Dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
            if popen_fn is subprocess.Popen:
                popen_kw["bufsize"] = FFMPEG_STDOUT_BUFSIZE
                if _NO_WINDOW_FLAGS:
                    popen_kw["creationflags"] = _NO_WINDOW_FLAGS
            proc_gpu = popen_fn(gpu_cmd, **popen_kw)
            gpu_stderr_sink: deque[str] = deque(maxlen=200)
            gpu_stderr_thread = _start_stderr_drain_thread(
                getattr(proc_gpu, "stderr", None),
                gpu_stderr_sink,
                name="iav1-ffmpeg-nvdec-stderr",
            )
            if proc_gpu.stdout is not None:
                first_chunk = first_read_fn(proc_gpu.stdout)
                if first_chunk:
                    try:
                        proc_gpu._iav1_stderr_sink = gpu_stderr_sink
                        proc_gpu._iav1_stderr_thread = gpu_stderr_thread
                    except Exception:
                        pass
                    return proc_gpu, first_chunk, "cuda"
        except Exception:
            pass
        if proc_gpu is not None:
            _terminate_process_quietly(proc_gpu)

    cpu_cmd = build_ffmpeg_nvdec_command(base_cmd, use_nvdec=False)
    popen_kw_cpu: Dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if popen_fn is subprocess.Popen:
        popen_kw_cpu["bufsize"] = FFMPEG_STDOUT_BUFSIZE
        if _NO_WINDOW_FLAGS:
            popen_kw_cpu["creationflags"] = _NO_WINDOW_FLAGS
    proc_cpu = popen_fn(cpu_cmd, **popen_kw_cpu)
    cpu_stderr_sink: deque[str] = deque(maxlen=200)
    cpu_stderr_thread = _start_stderr_drain_thread(
        getattr(proc_cpu, "stderr", None),
        cpu_stderr_sink,
        name="iav1-ffmpeg-cpu-stderr",
    )
    first_chunk = first_read_fn(proc_cpu.stdout) if proc_cpu.stdout is not None else b""
    try:
        proc_cpu._iav1_stderr_sink = cpu_stderr_sink
        proc_cpu._iav1_stderr_thread = cpu_stderr_thread
    except Exception:
        pass
    return proc_cpu, first_chunk, "cpu"


def _collect_drained_stderr(proc: Any) -> str:
    """Join lines collected by ``_start_stderr_drain_thread`` (or fall back to pipe read)."""
    drain_thread = getattr(proc, "_iav1_stderr_thread", None)
    if drain_thread is not None:
        try:
            drain_thread.join(timeout=2.0)
        except Exception:
            pass
    sink = getattr(proc, "_iav1_stderr_sink", None)
    if sink is not None:
        return "\n".join(sink).strip()
    pipe = getattr(proc, "stderr", None)
    if pipe is not None:
        try:
            data = pipe.read()
            return data.decode("utf-8", errors="replace").strip() if isinstance(data, bytes) else str(data).strip()
        except Exception:
            return ""
        finally:
            try:
                pipe.close()
            except Exception:
                pass
    return ""


def run_overlapped_pipeline(
    producer_fn: Callable[[Callable[[Any], bool], threading.Event], None],
    consumer_fn: Callable[[Any, threading.Event], None],
    queue_maxsize: int = OVERLAPPED_QUEUE_MAXSIZE,
    cancel_event: Optional[threading.Event] = None,
    on_cancel: Optional[Callable[[], None]] = None,
) -> bool:
    """Run a bounded producer-consumer pipeline with deadlock-free cancellation.

    The producer thread (e.g. FFmpeg NVDEC + GPU ONNX analysis) runs ahead up to
    ``queue_maxsize`` items while the consumer thread (e.g. CPU SVT-AV1) drains
    continuously. Returns ``True`` if completed normally or ``False`` if cancelled.
    """
    cancel = cancel_event if cancel_event is not None else threading.Event()
    work_q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_maxsize)))
    errors: List[BaseException] = []
    err_lock = threading.Lock()
    cancel_hook_fired = threading.Event()

    def _trigger_cancel_hook() -> None:
        if on_cancel is not None and not cancel_hook_fired.is_set():
            cancel_hook_fired.set()
            try:
                on_cancel()
            except Exception:
                pass

    def _record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        cancel.set()
        _trigger_cancel_hook()

    def _drain_queue() -> None:
        while True:
            try:
                work_q.get_nowait()
            except queue.Empty:
                break

    def _emit(item: Any) -> bool:
        while not cancel.is_set():
            try:
                work_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _producer_wrapper() -> None:
        try:
            producer_fn(_emit, cancel)
        except BaseException as exc:
            _record_error(exc)
        finally:
            # Always notify consumer without blocking indefinitely
            while True:
                try:
                    work_q.put(_PIPELINE_SENTINEL, timeout=0.05)
                    break
                except queue.Full:
                    if cancel.is_set():
                        _drain_queue()
                        try:
                            work_q.put_nowait(_PIPELINE_SENTINEL)
                        except queue.Full:
                            pass
                        break

    def _consumer_wrapper() -> None:
        try:
            while not cancel.is_set():
                try:
                    item = work_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is _PIPELINE_SENTINEL:
                    break
                consumer_fn(item, cancel)
        except BaseException as exc:
            _record_error(exc)
        finally:
            if cancel.is_set():
                _drain_queue()
                _trigger_cancel_hook()

    t_prod = threading.Thread(target=_producer_wrapper, name="iav1-producer", daemon=True)
    t_cons = threading.Thread(target=_consumer_wrapper, name="iav1-consumer", daemon=True)
    t_prod.start()
    t_cons.start()

    try:
        while t_prod.is_alive() or t_cons.is_alive():
            if cancel.is_set():
                _drain_queue()
                _trigger_cancel_hook()
                t_prod.join(timeout=0.1)
                t_cons.join(timeout=0.1)
            else:
                t_prod.join(timeout=0.1)
                if not t_prod.is_alive():
                    t_cons.join(timeout=0.1)
    except KeyboardInterrupt:
        cancel.set()
        _drain_queue()
        _trigger_cancel_hook()
        t_prod.join(timeout=2.0)
        t_cons.join(timeout=2.0)
        raise

    if errors:
        raise errors[0]
    return not cancel.is_set()


def _read_exact(stream: Any, size: int) -> bytes:
    """Read exactly ``size`` bytes from a binary stream (or fewer at EOF)."""
    if stream is None or size <= 0:
        return b""
    first = stream.read(size)
    if not first:
        return b""
    if len(first) == size:
        return first
    chunks: List[bytes] = [first]
    remaining = size - len(first)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    return data if len(data) == size else b""


def _run_perceptual_analysis_pass(
    ffmpeg_bin: Path,
    input_path: Path,
    stream_info: VideoStreamInfo,
    target_bit_depth: int,
    vf_chain: List[str],
    analyzer: BasePerceptualAnalyzer,
    effective_width: Optional[int] = None,
    effective_height: Optional[int] = None,
    hwaccel: str = "auto",
    cancel_event: Optional[threading.Event] = None,
    total_frames_hint: int = 1,
    t_pipeline_start: Optional[float] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    encode_options: Optional[EncodeOptions] = None,
    sws_flags: Optional[str] = None,
) -> Tuple[List[FrameAnalysis], str]:
    """Decode luma frames via FFmpeg (NVDEC with CPU fallback) overlapped with GPU/CPU analysis."""
    width = effective_width if effective_width is not None else stream_info.width
    height = effective_height if effective_height is not None else stream_info.height
    vf_chain = _merge_duplicate_scale_filters(vf_chain)
    # Fast path: 8-bit source promoted to 10-bit with no real filters. FFmpeg's
    # yuv420p -> yuv420p10le luma conversion is exactly ``y10 = y8 << 2`` (verified
    # max_diff = 0), so decode 8-bit luma (half the pipe/RAM traffic) and let the
    # neural analyzer index its 10-bit LUT at ``0::4`` (bit-exact Delta-QP parity).
    source_is_8bit_yuv = (
        stream_info.color.bit_depth == 8 and str(stream_info.color.pix_fmt).lower().startswith("yuv")
    )
    only_format_filter = len(vf_chain) == 1 and vf_chain[0].strip() == "format=yuv420p10le"
    use_8bit_luma_path = bool(
        target_bit_depth == 10
        and source_is_8bit_yuv
        and only_format_filter
        and isinstance(analyzer, NeuralPerceptualAnalyzer)
        and getattr(analyzer, "_ort_session", None) is not None
        and getattr(analyzer, "_ort_dynamic_batch", False)
    )
    if use_8bit_luma_path:
        vf_chain = []
        out_pix_fmt = "gray"
        bytes_per_sample = 1
        dtype = np.dtype("u1")
    elif target_bit_depth > 8:
        out_pix_fmt = "gray10le" if target_bit_depth == 10 else "gray12le"
        bytes_per_sample = 2
        dtype = np.dtype("<u2")
    else:
        out_pix_fmt = "gray"
        bytes_per_sample = 1
        dtype = np.dtype("u1")

    frame_bytes = width * height * bytes_per_sample
    full_vf = [*vf_chain, "extractplanes=y"]
    base_cmd = [
        str(ffmpeg_bin),
        "-v",
        "error",
        "-threads",
        "0",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
    ]
    fps_pacing = (encode_options.fps_pacing if encode_options is not None else "cfr").strip().lower()
    if fps_pacing != "vfr":
        base_cmd.extend(["-fps_mode", "cfr"])
    base_cmd.extend(
        [
            "-filter_threads",
            "0",
            "-vf",
            ",".join(full_vf),
        ]
    )
    if sws_flags and not use_8bit_luma_path:
        base_cmd.extend(["-sws_flags", sws_flags])
    base_cmd.extend(
        [
            "-pix_fmt",
            out_pix_fmt,
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )

    # Synchronize ColorInfo with SVT-AV1 encoder (color_range, colorspace, target bit depth)
    effective_color = resolve_effective_color_info(
        stream_info.color,
        encode_options=encode_options,
        target_bit_depth=target_bit_depth,
    )

    analyzer.reset()
    analyses: List[FrameAnalysis] = []

    use_nvdec = should_use_nvdec(hwaccel, stream_info.codec_name, input_path)
    proc, first_raw, actual_hwaccel = open_ffmpeg_decoder_with_fallback(
        base_cmd=base_cmd,
        first_read_fn=lambda s: _read_exact(s, frame_bytes),
        use_nvdec=use_nvdec,
    )

    def _produce_luma(emit: Callable[[Any], bool], cancel: threading.Event) -> None:
        if first_raw and not emit(first_raw):
            return
        assert proc.stdout is not None
        while not cancel.is_set():
            raw = _read_exact(proc.stdout, frame_bytes)
            if not raw:
                break
            if not emit(raw):
                break

    t_stage_start = time.perf_counter()
    t_ref = t_pipeline_start if t_pipeline_start is not None else t_stage_start
    last_emit = 0.0
    est_total = max(1, int(total_frames_hint))

    accel_label = getattr(analyzer, "accelerator_label", None) or getattr(analyzer, "backend_name", "unknown")

    if progress_callback is not None:
        try:
            init_payload = build_progress_payload(
                stage="Decodificando + IA",
                current_frame=0,
                total_frames=est_total,
                elapsed_sec=time.perf_counter() - t_ref,
                stage_elapsed_sec=0.0,
            )
            init_payload["accelerator"] = str(accel_label)
            init_payload["hwaccel"] = str(actual_hwaccel)
            progress_callback(init_payload)
        except Exception:
            pass

    batch_lumas: List[np.ndarray] = []

    def _flush_batch() -> None:
        nonlocal last_emit
        if not batch_lumas:
            return
        batch_res = analyzer.analyze_frames_batch(batch_lumas, effective_color)
        analyses.extend(batch_res)
        batch_lumas.clear()
        if progress_callback is not None:
            now = time.perf_counter()
            if (now - last_emit) >= 0.5:
                last_emit = now
                try:
                    progress_callback(
                        build_progress_payload(
                            stage="Decodificando + IA",
                            current_frame=len(analyses),
                            total_frames=max(est_total, len(analyses)),
                            elapsed_sec=now - t_ref,
                            stage_elapsed_sec=now - t_stage_start,
                        )
                    )
                except Exception:
                    pass

    def _consume_luma(raw: bytes, _cancel: threading.Event) -> None:
        luma = np.frombuffer(raw, dtype=dtype).reshape((height, width))
        batch_lumas.append(luma)
        if len(batch_lumas) >= ANALYSIS_BATCH_SIZE:
            _flush_batch()

    stderr_text = ""
    try:
        run_overlapped_pipeline(
            producer_fn=_produce_luma,
            consumer_fn=_consume_luma,
            queue_maxsize=_safe_queue_maxsize(OVERLAPPED_QUEUE_MAXSIZE, ANALYSIS_BATCH_SIZE + 4),
            cancel_event=cancel_event,
            on_cancel=lambda: _terminate_process_quietly(proc),
        )
        if batch_lumas and (cancel_event is None or not cancel_event.is_set()):
            _flush_batch()
    finally:
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.poll() is None:
            _terminate_process_quietly(proc)
        stderr_text = _collect_drained_stderr(proc)
        rc = proc.wait()

    if rc != 0 and not analyses:
        raise RuntimeError(f"FFmpeg luma extraction failed: {stderr_text.strip()}")
    if progress_callback is not None and analyses:
        now = time.perf_counter()
        try:
            progress_callback(
                build_progress_payload(
                    stage="Decodificando + IA",
                    current_frame=len(analyses),
                    total_frames=max(est_total, len(analyses)),
                    elapsed_sec=now - t_ref,
                    stage_elapsed_sec=now - t_stage_start,
                )
            )
        except Exception:
            pass
    return analyses, actual_hwaccel


def _create_perceptual_analyzer(
    profile: EncodingProfile,
    device: str,
    analyzer_mode: str,
    analyzer: Optional[BasePerceptualAnalyzer],
    model_path: Optional[Path | str],
) -> BasePerceptualAnalyzer:
    selected_mode = (analyzer_mode or profile.analyzer.analyzer_mode or "auto").lower()
    has_explicit_model = model_path is not None and Path(model_path).is_file()
    if analyzer is not None:
        return analyzer
    if selected_mode == "neural":
        return NeuralPerceptualAnalyzer(
            config=profile.analyzer,
            device=device,
            model_path=model_path,
        )
    if selected_mode == "auto" and (
        has_explicit_model or any(p.is_file() for p in DEFAULT_MODEL_CANDIDATES)
    ):
        return NeuralPerceptualAnalyzer(
            config=profile.analyzer,
            device=device,
            model_path=model_path,
        )
    return HybridPerceptualAnalyzer(
        config=profile.analyzer,
        device=device,
    )


def _run_svt_encode_pass(
    *,
    svt_cmd: List[str],
    y4m_cmd: List[str],
    eff_w: int,
    eff_h: int,
    target_bit_depth: int,
    stream_info: VideoStreamInfo,
    input_path: Path,
    effective_hwaccel: str,
    work_dir: Path,
    est_total_frames: int,
    t_pipeline_start: float,
    stage_label: str,
    source_fps: float,
    percent_range: Tuple[float, float],
    warnings: List[str],
    cancel_event: Optional[threading.Event],
    emit_progress: Callable[[Dict[str, Any]], None],
    pass_tag: str = "single",
) -> Dict[str, Any]:
    """Execute one SVT-AV1 encode pass: FFmpeg (NVDEC/CPU) -> bounded queue -> SvtAv1EncApp stdin.

    SvtAv1EncApp consumes its ``--roi-map-file`` entirely at start-up (verified: it blocks
    until EOF before reading stdin), so the perceptual ROI map must be complete before the
    encode starts; therefore the cheap luma-only analysis pass runs first and every encode
    pass here only decodes the source once.
    """
    use_nvdec_encode = should_use_nvdec(effective_hwaccel, stream_info.codec_name, input_path)
    y4m_chunk_size = max(1024 * 1024, eff_w * eff_h * (3 if target_bit_depth > 8 else 2))
    dec_proc, first_y4m_chunk, hwaccel_used = open_ffmpeg_decoder_with_fallback(
        base_cmd=y4m_cmd,
        first_read_fn=lambda s: s.read(y4m_chunk_size) if s is not None else b"",
        use_nvdec=use_nvdec_encode,
    )

    svt_stdout_log = work_dir / f"svt_stdout_{pass_tag}.log"
    svt_stderr_log = work_dir / f"svt_stderr_{pass_tag}.log"
    t_encode_start = time.perf_counter()
    pct_lo, pct_hi = percent_range
    pct_span = max(0.0, pct_hi - pct_lo)
    emit_progress(
        build_progress_payload(
            stage=stage_label,
            current_frame=0,
            total_frames=est_total_frames,
            elapsed_sec=t_encode_start - t_pipeline_start,
            stage_elapsed_sec=0.0,
            percent_override=pct_lo,
            source_fps=source_fps,
        )
    )

    with svt_stdout_log.open("wb") as svt_out_fh, svt_stderr_log.open("wb") as svt_err_fh:
        enc_proc = subprocess.Popen(
            svt_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=_NO_WINDOW_FLAGS,
        )

        prog_lock = threading.Lock()
        prog_state: Dict[str, Any] = {"last_emit": 0.0, "last_frame": 0, "svt_encoding_seen": False}
        pipe_cancel = threading.Event()

        def _abort_encode_pipes() -> None:
            pipe_cancel.set()
            if enc_proc.stdin is not None:
                try:
                    enc_proc.stdin.close()
                except Exception:
                    pass
            if dec_proc.stdout is not None:
                try:
                    dec_proc.stdout.close()
                except Exception:
                    pass
            if dec_proc.poll() is None:
                _terminate_process_quietly(dec_proc)
            if cancel_event is not None and cancel_event.is_set() and enc_proc.poll() is None:
                _terminate_process_quietly(enc_proc)

        def _drain_svt_stream(pipe: Any, log_fh: Any, is_stderr: bool = False) -> None:
            if pipe is None:
                return
            try:
                for line in iter_unbuffered_lines(pipe):
                    try:
                        log_fh.write((line + "\n").encode("utf-8", errors="replace"))
                    except Exception:
                        pass
                    stripped = line.strip()
                    parsed = parse_svt_progress_line(line) or parse_ffmpeg_progress_line(line)
                    if parsed is None:
                        if stripped.lower().startswith("encoding"):
                            with prog_lock:
                                prog_state["svt_encoding_seen"] = True
                        elif stripped.isdigit():
                            with prog_lock:
                                seen = bool(prog_state["svt_encoding_seen"])
                            if seen:
                                parsed = {"current_frame": int(stripped), "total_frames": None}
                    if parsed is not None:
                        curr_f = int(parsed["current_frame"])
                        tot_f = int(parsed.get("total_frames") or est_total_frames)
                        tot_f = max(tot_f, est_total_frames, curr_f, 1)
                        now = time.perf_counter()
                        should_emit = False
                        with prog_lock:
                            if curr_f > prog_state["last_frame"]:
                                prog_state["last_frame"] = curr_f
                            if (
                                (now - prog_state["last_emit"]) >= 0.35
                                or curr_f >= tot_f
                                or (curr_f > 0 and prog_state["last_emit"] == 0.0)
                            ):
                                prog_state["last_emit"] = now
                                should_emit = True
                        if should_emit:
                            frac = max(0.0, min(1.0, curr_f / float(tot_f)))
                            emit_progress(
                                build_progress_payload(
                                    stage=stage_label,
                                    current_frame=curr_f,
                                    total_frames=tot_f,
                                    elapsed_sec=now - t_pipeline_start,
                                    stage_elapsed_sec=now - t_encode_start,
                                    fps_override=parsed.get("fps"),
                                    percent_override=pct_lo + frac * pct_span,
                                    source_fps=source_fps,
                                )
                            )
                    elif is_stderr and ("Svt[error]" in stripped or "Error" in stripped):
                        warnings.append(stripped)
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass
                # If SVT-AV1 exited early before EOF on stdin, wake up decoder & consumer immediately
                if is_stderr and enc_proc.poll() is not None and not pipe_cancel.is_set():
                    _abort_encode_pipes()

        t_svt_out = threading.Thread(
            target=_drain_svt_stream,
            args=(enc_proc.stdout, svt_out_fh, False),
            name=f"iav1-svt-stdout-{pass_tag}",
            daemon=True,
        )
        t_svt_err = threading.Thread(
            target=_drain_svt_stream,
            args=(enc_proc.stderr, svt_err_fh, True),
            name=f"iav1-svt-stderr-{pass_tag}",
            daemon=True,
        )
        t_svt_out.start()
        t_svt_err.start()

        def _produce_y4m(emit: Callable[[Any], bool], cancel: threading.Event) -> None:
            if first_y4m_chunk and not emit(first_y4m_chunk):
                return
            assert dec_proc.stdout is not None
            while not cancel.is_set() and not pipe_cancel.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    cancel.set()
                    break
                if enc_proc.poll() is not None:
                    cancel.set()
                    break
                try:
                    chunk = dec_proc.stdout.read(y4m_chunk_size)
                except (OSError, ValueError):
                    break
                if not chunk:
                    break
                if not emit(chunk):
                    break

        def _consume_y4m(chunk: bytes, cancel: threading.Event) -> None:
            if cancel_event is not None and cancel_event.is_set():
                cancel.set()
                return
            if not _write_all_cancellable(enc_proc.stdin, chunk, cancel, proc=enc_proc):
                pipe_cancel.set()

        try:
            run_overlapped_pipeline(
                producer_fn=_produce_y4m,
                consumer_fn=_consume_y4m,
                queue_maxsize=_safe_queue_maxsize(Y4M_QUEUE_MAXSIZE, 8),
                cancel_event=pipe_cancel,
                on_cancel=_abort_encode_pipes,
            )
        finally:
            if enc_proc.stdin is not None:
                try:
                    enc_proc.stdin.close()
                except Exception:
                    pass
            if dec_proc.stdout is not None:
                try:
                    dec_proc.stdout.close()
                except Exception:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            _terminate_process_quietly(enc_proc)
            _terminate_process_quietly(dec_proc)
            t_svt_out.join(timeout=2.0)
            t_svt_err.join(timeout=2.0)
            raise InterruptedError("Encoding cancelled by user.")

        enc_rc = enc_proc.wait()
        t_svt_out.join(timeout=2.0)
        t_svt_err.join(timeout=2.0)
        if dec_proc.poll() is None:
            _terminate_process_quietly(dec_proc)
        dec_msg = _collect_drained_stderr(dec_proc)
        dec_rc = dec_proc.wait()

    enc_stderr = svt_stderr_log.read_bytes() if svt_stderr_log.exists() else b""
    return {
        "hwaccel_used": hwaccel_used,
        "enc_rc": enc_rc,
        "dec_rc": dec_rc,
        "enc_stderr": enc_stderr.decode("utf-8", errors="replace").strip(),
        "dec_stderr": dec_msg,
    }



def encode_video(
    input_path: Path | str,
    output_path: Path | str,
    mode: str = "vod",
    crf: Optional[int] = None,
    preset: Optional[int] = None,
    target_bitrate_kbps: Optional[int] = None,
    max_bitrate_kbps: Optional[int] = None,
    rate_control: Optional[str] = None,
    passes: int = 1,
    roi_strength: str = "auto",
    bit_depth: int = 10,
    archival_12bit: bool = False,
    device: str = "auto",
    enable_roi: bool = True,
    use_psy_tuning: bool = True,
    analyzer_mode: str = "auto",
    analyzer: Optional[BasePerceptualAnalyzer] = None,
    model_path: Optional[Path | str] = None,
    bin_dir: Optional[Path] = None,
    encode_options: Optional[EncodeOptions] = None,
    hwaccel: str = "auto",
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    duration_override_sec: Optional[float] = None,
) -> EncodeResult:
    """Execute the complete IAV1 encoding pipeline from inspection to muxed AV1 output."""
    in_path = Path(input_path).resolve()
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    toolchain = resolve_toolchain(bin_dir=bin_dir)
    ffmpeg_bin = toolchain["ffmpeg"]
    ffprobe_bin = toolchain["ffprobe"]
    svt_bin = toolchain["svt_av1"]

    if ffmpeg_bin is None or ffprobe_bin is None:
        raise FileNotFoundError(
            "ffmpeg and ffprobe are required. Run 'python scripts/setup_bins.py'."
        )

    profile: EncodingProfile = load_profile(mode)
    stream_info: VideoStreamInfo = inspect_media(in_path, ffprobe_path=ffprobe_bin)
    pixel_plan = plan_pixel_pipeline(
        stream_info.color,
        requested_bit_depth=bit_depth,
        archival_12bit=archival_12bit,
    )

    warnings: List[str] = list(stream_info.warnings) + list(pixel_plan.warnings)
    t_start = time.perf_counter()
    est_total_frames = estimate_total_frames(
        stream_info,
        encode_options=encode_options,
        duration_override_sec=duration_override_sec,
    )

    def _emit_progress(payload: Dict[str, Any]) -> None:
        if progress_callback is not None:
            try:
                progress_callback(payload)
            except Exception:
                pass

    # Path A: 12-bit archival via libaom-av1
    if pixel_plan.encoder_backend == "libaom-av1":
        aom_crf = crf if crf is not None else (profile.encoder.crf or 24)
        aom_cpu = preset if preset is not None else min(8, max(2, profile.encoder.preset))
        aom_cmd = build_libaom_12bit_command(
            ffmpeg_binary=ffmpeg_bin,
            input_path=in_path,
            output_path=out_path,
            stream_info=stream_info,
            crf=aom_crf,
            cpu_used=aom_cpu,
        )
        _emit_progress(
            build_progress_payload(
                stage="Codificando IAV1",
                current_frame=0,
                total_frames=est_total_frames,
                elapsed_sec=0.0,
            )
        )
        aom_proc = subprocess.Popen(
            aom_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=_NO_WINDOW_FLAGS,
        )
        stderr_lines: List[str] = []
        last_aom_emit = 0.0
        assert aom_proc.stderr is not None
        for line in iter_unbuffered_lines(aom_proc.stderr):
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_quietly(aom_proc)
                raise InterruptedError("Encoding cancelled by user.")
            stderr_lines.append(line)
            parsed = parse_ffmpeg_progress_line(line)
            if parsed is not None:
                now = time.perf_counter()
                if (now - last_aom_emit) >= 0.5:
                    last_aom_emit = now
                    _emit_progress(
                        build_progress_payload(
                            stage="Codificando IAV1",
                            current_frame=parsed["current_frame"],
                            total_frames=est_total_frames,
                            elapsed_sec=now - t_start,
                            fps_override=parsed.get("fps"),
                        )
                    )
        aom_rc = aom_proc.wait()
        if aom_rc != 0:
            raise RuntimeError(f"libaom-av1 archival 12-bit encode failed: {' '.join(stderr_lines).strip()}")
        elapsed = max(time.perf_counter() - t_start, 1e-6)
        size_bytes = out_path.stat().st_size
        frames = stream_info.nb_frames or est_total_frames
        duration = stream_info.duration_sec or (frames / max(stream_info.fps, 1.0))
        _emit_progress(
            build_progress_payload(
                stage="Codificando IAV1",
                current_frame=frames,
                total_frames=frames,
                elapsed_sec=elapsed,
                percent_override=100.0,
            )
        )
        return EncodeResult(
            input_path=str(in_path),
            output_path=str(out_path),
            mode=profile.name,
            encoder_backend="libaom-av1",
            frames_encoded=frames,
            elapsed_sec=round(elapsed, 3),
            fps=round(frames / elapsed, 2),
            output_size_bytes=size_bytes,
            bitrate_kbps=round((size_bytes * 8.0) / max(duration, 1e-3) / 1000.0, 2),
            analyzer_backend="bypassed-archival-12bit",
            svt_command=aom_cmd,
            warnings=warnings,
        )

    # Path B: SVT-AV1 / SVT-AV1-PSY guided by GPU/CPU perceptual ROI map
    if svt_bin is None:
        raise FileNotFoundError(
            "SvtAv1EncApp is required for AV1 encoding. Run 'python scripts/setup_bins.py'."
        )

    capabilities: EncoderCapabilities = detect_encoder_capabilities(svt_bin)

    with tempfile.TemporaryDirectory(prefix="iav1_enc_") as tmp_str:
        work_dir = Path(tmp_str)
        hdr10plus_json: Optional[Path] = None
        dovi_rpu: Optional[Path] = None

        if stream_info.color.has_hdr10_plus:
            h10p = extract_hdr10plus_json(
                stream_info=stream_info,
                work_dir=work_dir,
                ffmpeg_path=ffmpeg_bin,
                hdr10plus_tool_path=toolchain["hdr10plus_tool"],
            )
            if h10p.success and h10p.json_path:
                hdr10plus_json = h10p.json_path
            else:
                warnings.append(h10p.message)

        if stream_info.color.dolby_vision is not None:
            dv_res = extract_dolby_vision_rpu(
                stream_info=stream_info,
                work_dir=work_dir,
                ffmpeg_path=ffmpeg_bin,
                dovi_tool_path=toolchain["dovi_tool"],
            )
            if dv_res.warning and dv_res.warning not in warnings:
                warnings.append(dv_res.warning)
            if dv_res.success and dv_res.rpu_path:
                dovi_rpu = dv_res.rpu_path
            else:
                warnings.append(dv_res.message)

        full_vf_chain, eff_w, eff_h = build_video_filter_chain(
            options=encode_options,
            source_width=stream_info.width,
            source_height=stream_info.height,
            base_vf_chain=pixel_plan.ffmpeg_vf_chain,
            source_path=in_path,
        )

        roi_map_path: Optional[Path] = None
        analyzer_backend = "disabled"
        avg_analysis_ms = 0.0
        scene_dist: Dict[str, int] = {}
        frames_analyzed = 0
        effective_hwaccel = hwaccel
        if effective_hwaccel == "auto" and encode_options is not None and encode_options.hwaccel in {"cuda", "cpu"}:
            effective_hwaccel = encode_options.hwaccel
        hwaccel_used = "cpu"

        overrides = EncodeOverrides(
            crf=crf,
            preset=preset,
            target_bitrate_kbps=target_bitrate_kbps,
            max_bitrate_kbps=max_bitrate_kbps,
            rate_control=rate_control,
            passes=passes,
            use_psy_tuning=use_psy_tuning,
            use_roi_map=enable_roi and capabilities.supports("--roi-map-file"),
        )
        rc_name, eff_bitrate_kbps, eff_passes = resolve_effective_rate_control(
            profile=profile,
            overrides=overrides,
            encode_options=encode_options,
        )
        # Compute effective output FPS for real-time speed_x telemetry and bpp ROI scaling
        source_fps = float(stream_info.fps or 24.0)
        if encode_options is not None:
            fm = str(encode_options.fps_mode or "same").strip().lower()
            if fm and fm != "same":
                try:
                    parsed_fps = float(fm)
                    if parsed_fps > 0:
                        source_fps = parsed_fps
                except ValueError:
                    pass
            elif str(encode_options.deinterlace or "").endswith("_bob") and source_fps > 0:
                source_fps *= 2.0

        eff_roi_strength_opt = roi_strength
        if (
            (not eff_roi_strength_opt or eff_roi_strength_opt == "auto")
            and encode_options is not None
            and encode_options.roi_strength != "auto"
        ):
            eff_roi_strength_opt = encode_options.roi_strength
        roi_strength_scale = resolve_roi_strength_scale(
            roi_strength=eff_roi_strength_opt,
            effective_bitrate_kbps=eff_bitrate_kbps,
            rate_control=rc_name,
            width=eff_w,
            height=eff_h,
            fps=source_fps,
        )

        y4m_cmd = build_ffmpeg_decode_y4m_command(
            ffmpeg_binary=ffmpeg_bin,
            input_path=in_path,
            pixel_plan=pixel_plan,
            vf_chain=full_vf_chain,
            encode_options=encode_options,
        )
        encoded_ivf = work_dir / "encoded.ivf"
        use_roi_active = bool(enable_roi and capabilities.supports("--roi-map-file"))

        # Stage 1 (GPU): luma-only decode + ONNX analysis -> complete Delta-QP ROI map on disk.
        # SvtAv1EncApp reads --roi-map-file fully at start-up, so the map must exist before encoding.
        analysis_pct_end = 10.0 if use_roi_active else 0.0
        if use_roi_active:
            active_analyzer = _create_perceptual_analyzer(
                profile=profile,
                device=device,
                analyzer_mode=analyzer_mode,
                analyzer=analyzer,
                model_path=model_path,
            )

            def _analysis_progress(payload: Dict[str, Any]) -> None:
                scaled = dict(payload)
                scaled["percent"] = round(float(payload.get("percent", 0.0)) * analysis_pct_end / 100.0, 1)
                scaled["source_fps"] = round(source_fps, 3)
                if payload.get("fps"):
                    scaled["speed_x"] = round(float(payload["fps"]) / max(source_fps, 1e-6), 2)
                _emit_progress(scaled)

            analyses, hwaccel_used = _run_perceptual_analysis_pass(
                ffmpeg_bin=ffmpeg_bin,
                input_path=in_path,
                stream_info=stream_info,
                target_bit_depth=pixel_plan.target_bit_depth,
                vf_chain=full_vf_chain,
                analyzer=active_analyzer,
                effective_width=eff_w,
                effective_height=eff_h,
                hwaccel=effective_hwaccel,
                cancel_event=cancel_event,
                total_frames_hint=est_total_frames,
                t_pipeline_start=t_start,
                progress_callback=_analysis_progress,
                encode_options=encode_options,
                sws_flags=pixel_plan.ffmpeg_sws_flags,
            )
            if hwaccel_used == "cpu":
                effective_hwaccel = "cpu"
            if analyzer is None:
                del active_analyzer
                _release_gpu_memory_quietly()
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Encoding cancelled by user.")
            if analyses:
                est_total_frames = max(est_total_frames, len(analyses))
                roi_map_path = work_dir / "iav1_roi_map.txt"
                frames_analyzed = write_roi_map_file(
                    analyses=analyses,
                    output_path=roi_map_path,
                    width=eff_w,
                    height=eff_h,
                    block_size=profile.analyzer.block_size,
                    strength_scale=roi_strength_scale,
                    rate_control=rc_name,
                    temporal_smoothing=True,
                )
                analyzer_backend = analyses[0].backend
                avg_analysis_ms = round(
                    sum(a.analysis_time_ms for a in analyses) / float(len(analyses)), 3
                )
                scene_dist = dict(Counter(a.scene_type.value for a in analyses))
            del analyses

        overrides = replace(overrides, use_roi_map=roi_map_path is not None)
        svt_cmd: List[str] = []

        def _encode_pass(cmd: List[str], label: str, pct: Tuple[float, float], tag: str) -> Dict[str, Any]:
            return _run_svt_encode_pass(
                svt_cmd=cmd,
                y4m_cmd=y4m_cmd,
                eff_w=eff_w,
                eff_h=eff_h,
                target_bit_depth=pixel_plan.target_bit_depth,
                stream_info=stream_info,
                input_path=in_path,
                effective_hwaccel=effective_hwaccel,
                work_dir=work_dir,
                est_total_frames=est_total_frames,
                t_pipeline_start=t_start,
                stage_label=label,
                source_fps=source_fps,
                percent_range=pct,
                warnings=warnings,
                cancel_event=cancel_event,
                emit_progress=_emit_progress,
                pass_tag=tag,
            )

        def _pass_failure(prefix: str, stats: Dict[str, Any]) -> RuntimeError:
            return RuntimeError(
                f"{prefix} (rc={stats['enc_rc']}, dec_rc={stats['dec_rc']}):\n"
                f"SVT stderr: {stats['enc_stderr']}\nFFmpeg stderr: {stats['dec_stderr']}"
            )

        if eff_passes == 2:
            # 2-Pass VBR: Pass 1 writes rate-control stats, Pass 2 produces the final bitstream.
            # Both passes reuse the same ROI map (GPU inference runs only once).
            stats_file = work_dir / "svtav1_2pass.stat"
            svt_cmd_p1, svt_warn_p1 = build_svt_av1_command(
                svt_binary=svt_bin,
                output_ivf=None,
                stream_info=stream_info,
                pixel_plan=pixel_plan,
                profile=profile,
                capabilities=capabilities,
                overrides=overrides,
                roi_map_path=roi_map_path,
                hdr10plus_json_path=hdr10plus_json,
                dovi_rpu_path=dovi_rpu,
                input_source="stdin",
                encode_options=encode_options,
                pass_number=1,
                stats_file=stats_file,
            )
            warnings.extend(svt_warn_p1)
            mid_pct = analysis_pct_end + (99.0 - analysis_pct_end) / 2.0
            p1_stats = _encode_pass(svt_cmd_p1, "Pasada 1/2", (analysis_pct_end, mid_pct), "pass1")
            hwaccel_used = str(p1_stats["hwaccel_used"])
            if hwaccel_used == "cpu":
                effective_hwaccel = "cpu"
            if p1_stats["enc_rc"] != 0 or not stats_file.exists() or stats_file.stat().st_size == 0:
                raise _pass_failure("SvtAv1EncApp Pass 1 failed", p1_stats)

            svt_cmd, svt_warn_p2 = build_svt_av1_command(
                svt_binary=svt_bin,
                output_ivf=encoded_ivf,
                stream_info=stream_info,
                pixel_plan=pixel_plan,
                profile=profile,
                capabilities=capabilities,
                overrides=overrides,
                roi_map_path=roi_map_path,
                hdr10plus_json_path=hdr10plus_json,
                dovi_rpu_path=dovi_rpu,
                input_source="stdin",
                encode_options=encode_options,
                pass_number=2,
                stats_file=stats_file,
            )
            for w in svt_warn_p2:
                if w not in warnings:
                    warnings.append(w)
            p2_stats = _encode_pass(svt_cmd, "Pasada 2/2", (mid_pct, 99.0), "pass2")
            hwaccel_used = str(p2_stats["hwaccel_used"])
            if p2_stats["enc_rc"] != 0 or not encoded_ivf.exists() or encoded_ivf.stat().st_size == 0:
                raise _pass_failure("SvtAv1EncApp Pass 2 failed", p2_stats)
        else:
            svt_cmd, svt_warnings = build_svt_av1_command(
                svt_binary=svt_bin,
                output_ivf=encoded_ivf,
                stream_info=stream_info,
                pixel_plan=pixel_plan,
                profile=profile,
                capabilities=capabilities,
                overrides=overrides,
                roi_map_path=roi_map_path,
                hdr10plus_json_path=hdr10plus_json,
                dovi_rpu_path=dovi_rpu,
                input_source="stdin",
                encode_options=encode_options,
            )
            warnings.extend(svt_warnings)
            run_stats = _encode_pass(svt_cmd, "Codificando IAV1", (analysis_pct_end, 99.0), "single")
            hwaccel_used = str(run_stats["hwaccel_used"])
            if run_stats["enc_rc"] != 0 or not encoded_ivf.exists() or encoded_ivf.stat().st_size == 0:
                raise _pass_failure("SvtAv1EncApp failed", run_stats)

        # Mux final output (or copy IVF directly if user asked for .ivf)
        _emit_progress(
            build_progress_payload(
                stage="Muxing",
                current_frame=est_total_frames,
                total_frames=est_total_frames,
                elapsed_sec=time.perf_counter() - t_start,
                percent_override=99.0,
                source_fps=source_fps,
            )
        )
        if out_path.suffix.lower() == ".ivf":
            shutil.copy2(encoded_ivf, out_path)
        else:
            chapters_meta_path: Optional[Path] = None
            if (
                encode_options is not None
                and encode_options.create_chapters
                and encode_options.chapters
            ):
                chapters_meta_path = write_ffmetadata_chapters(
                    encode_options.chapters,
                    work_dir / "chapters.ffmeta",
                )
            mux_cmd = build_ffmpeg_mux_command(
                ffmpeg_binary=ffmpeg_bin,
                encoded_ivf=encoded_ivf,
                original_input=in_path,
                output_path=out_path,
                stream_info=stream_info,
                encode_options=encode_options,
                chapters_meta_path=chapters_meta_path,
            )
            mux_proc = subprocess.run(
                mux_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_NO_WINDOW_FLAGS,
            )
            if mux_proc.returncode != 0:
                raise RuntimeError(f"FFmpeg muxing failed: {mux_proc.stderr.strip()}")

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    size_bytes = out_path.stat().st_size
    frames = frames_analyzed or stream_info.nb_frames or est_total_frames
    duration = stream_info.duration_sec or (frames / max(stream_info.fps, 1.0))
    _emit_progress(
        build_progress_payload(
            stage="Muxing",
            current_frame=frames,
            total_frames=frames,
            elapsed_sec=elapsed,
            percent_override=100.0,
            source_fps=source_fps,
        )
    )

    return EncodeResult(
        input_path=str(in_path),
        output_path=str(out_path),
        mode=profile.name,
        encoder_backend="svt-av1-psy" if capabilities.is_psy_build else "svt-av1",
        frames_encoded=frames,
        elapsed_sec=round(elapsed, 3),
        fps=round(frames / elapsed, 2),
        output_size_bytes=size_bytes,
        bitrate_kbps=round((size_bytes * 8.0) / max(duration, 1e-3) / 1000.0, 2),
        analyzer_backend=analyzer_backend,
        avg_analysis_ms=avg_analysis_ms,
        scene_distribution=scene_dist,
        svt_command=svt_cmd,
        warnings=warnings,
        hwaccel_used=hwaccel_used,
    )
