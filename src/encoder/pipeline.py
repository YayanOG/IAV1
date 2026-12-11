"""End-to-end hybrid perceptual AV1 encoding pipeline with NVDEC and overlapped GPU/CPU execution."""

from __future__ import annotations

import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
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
from .roi_writer import write_roi_map_file
from .svt_av1 import (
    EncodeOverrides,
    build_ffmpeg_decode_y4m_command,
    build_ffmpeg_mux_command,
    build_libaom_12bit_command,
    build_svt_av1_command,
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


NVDEC_COMPATIBLE_CODECS = frozenset({"h264", "hevc", "h265", "av1", "vp9"})
NVDEC_INCOMPATIBLE_EXTENSIONS = frozenset({".y4m", ".yuv", ".y4m2"})
OVERLAPPED_QUEUE_MAXSIZE = 4
_PIPELINE_SENTINEL = object()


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

    Returns ``(proc, first_chunk, actual_hwaccel)`` where ``actual_hwaccel`` is
    ``"cuda"`` or ``"cpu"``.
    """
    if use_nvdec:
        gpu_cmd = build_ffmpeg_nvdec_command(base_cmd, use_nvdec=True)
        proc_gpu: Any = None
        try:
            proc_gpu = popen_fn(gpu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc_gpu.stdout is not None:
                first_chunk = first_read_fn(proc_gpu.stdout)
                if first_chunk:
                    return proc_gpu, first_chunk, "cuda"
        except Exception:
            pass
        if proc_gpu is not None:
            _terminate_process_quietly(proc_gpu)

    cpu_cmd = build_ffmpeg_nvdec_command(base_cmd, use_nvdec=False)
    proc_cpu = popen_fn(cpu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    first_chunk = first_read_fn(proc_cpu.stdout) if proc_cpu.stdout is not None else b""
    return proc_cpu, first_chunk, "cpu"


def run_overlapped_pipeline(
    producer_fn: Callable[[Callable[[Any], bool], threading.Event], None],
    consumer_fn: Callable[[Any, threading.Event], None],
    queue_maxsize: int = OVERLAPPED_QUEUE_MAXSIZE,
    cancel_event: Optional[threading.Event] = None,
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

    def _record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        cancel.set()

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

    t_prod = threading.Thread(target=_producer_wrapper, name="iav1-producer", daemon=True)
    t_cons = threading.Thread(target=_consumer_wrapper, name="iav1-consumer", daemon=True)
    t_prod.start()
    t_cons.start()

    try:
        t_prod.join()
        t_cons.join()
    except KeyboardInterrupt:
        cancel.set()
        _drain_queue()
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
    chunks: List[bytes] = []
    remaining = size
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
) -> Tuple[List[FrameAnalysis], str]:
    """Decode luma frames via FFmpeg (NVDEC with CPU fallback) overlapped with GPU/CPU analysis."""
    width = effective_width if effective_width is not None else stream_info.width
    height = effective_height if effective_height is not None else stream_info.height
    if target_bit_depth > 8:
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
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-vf",
        ",".join(full_vf),
        "-pix_fmt",
        out_pix_fmt,
        "-f",
        "rawvideo",
        "pipe:1",
    ]

    # Build ColorInfo matching the decoded internal bit depth for accurate normalization
    effective_color = stream_info.color
    if effective_color.bit_depth != target_bit_depth:
        from dataclasses import replace

        effective_color = replace(effective_color, bit_depth=target_bit_depth)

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

    def _consume_luma(raw: bytes, _cancel: threading.Event) -> None:
        luma = np.frombuffer(raw, dtype=dtype).reshape((height, width))
        analyses.append(analyzer.analyze_frame(luma, effective_color))

    stderr_text = ""
    try:
        run_overlapped_pipeline(
            producer_fn=_produce_luma,
            consumer_fn=_consume_luma,
            queue_maxsize=OVERLAPPED_QUEUE_MAXSIZE,
            cancel_event=cancel_event,
        )
    finally:
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr:
            try:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
            except Exception:
                stderr_text = ""
            try:
                proc.stderr.close()
            except Exception:
                pass
        if proc.poll() is None:
            _terminate_process_quietly(proc)
        rc = proc.wait()

    if rc != 0 and not analyses:
        raise RuntimeError(f"FFmpeg luma extraction failed: {stderr_text.strip()}")
    return analyses, actual_hwaccel


def encode_video(
    input_path: Path | str,
    output_path: Path | str,
    mode: str = "vod",
    crf: Optional[int] = None,
    preset: Optional[int] = None,
    target_bitrate_kbps: Optional[int] = None,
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
        proc = subprocess.run(aom_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"libaom-av1 archival 12-bit encode failed: {proc.stderr.strip()}")
        elapsed = max(time.perf_counter() - t_start, 1e-6)
        size_bytes = out_path.stat().st_size
        frames = stream_info.nb_frames or max(1, int(round(stream_info.duration_sec * stream_info.fps)))
        duration = stream_info.duration_sec or (frames / max(stream_info.fps, 1.0))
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

        if enable_roi and capabilities.supports("--roi-map-file"):
            selected_mode = (analyzer_mode or profile.analyzer.analyzer_mode or "auto").lower()
            has_explicit_model = model_path is not None and Path(model_path).is_file()
            if analyzer is not None:
                active_analyzer = analyzer
            elif selected_mode == "neural":
                active_analyzer = NeuralPerceptualAnalyzer(
                    config=profile.analyzer,
                    device=device,
                    model_path=model_path,
                )
            elif selected_mode == "auto" and (
                has_explicit_model or any(p.is_file() for p in DEFAULT_MODEL_CANDIDATES)
            ):
                active_analyzer = NeuralPerceptualAnalyzer(
                    config=profile.analyzer,
                    device=device,
                    model_path=model_path,
                )
            else:
                active_analyzer = HybridPerceptualAnalyzer(
                    config=profile.analyzer,
                    device=device,
                )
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
            )
            if analyses:
                roi_map_path = work_dir / "iav1_roi_map.txt"
                frames_analyzed = write_roi_map_file(
                    analyses=analyses,
                    output_path=roi_map_path,
                    width=eff_w,
                    height=eff_h,
                    block_size=profile.analyzer.block_size,
                )
                analyzer_backend = analyses[0].backend
                avg_analysis_ms = round(
                    sum(a.analysis_time_ms for a in analyses) / float(len(analyses)), 3
                )
                counts = Counter(a.scene_type.value for a in analyses)
                scene_dist = dict(counts)

        encoded_ivf = work_dir / "encoded.ivf"
        overrides = EncodeOverrides(
            crf=crf,
            preset=preset,
            target_bitrate_kbps=target_bitrate_kbps,
            use_psy_tuning=use_psy_tuning,
            use_roi_map=enable_roi and roi_map_path is not None,
        )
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

        y4m_cmd = build_ffmpeg_decode_y4m_command(
            ffmpeg_binary=ffmpeg_bin,
            input_path=in_path,
            pixel_plan=pixel_plan,
            vf_chain=full_vf_chain,
        )

        # Overlapped Producer (FFmpeg NVDEC -> bounded queue) -> Consumer (CPU SVT-AV1 stdin)
        use_nvdec_encode = should_use_nvdec(effective_hwaccel, stream_info.codec_name, in_path)
        y4m_chunk_size = max(65536, eff_w * eff_h * (3 if pixel_plan.target_bit_depth > 8 else 2))
        dec_proc, first_y4m_chunk, hwaccel_used = open_ffmpeg_decoder_with_fallback(
            base_cmd=y4m_cmd,
            first_read_fn=lambda s: s.read(y4m_chunk_size) if s is not None else b"",
            use_nvdec=use_nvdec_encode,
        )

        svt_stdout_log = work_dir / "svt_stdout.log"
        svt_stderr_log = work_dir / "svt_stderr.log"
        with svt_stdout_log.open("wb") as svt_out_fh, svt_stderr_log.open("wb") as svt_err_fh:
            enc_proc = subprocess.Popen(
                svt_cmd,
                stdin=subprocess.PIPE,
                stdout=svt_out_fh,
                stderr=svt_err_fh,
            )

            def _produce_y4m(emit: Callable[[Any], bool], cancel: threading.Event) -> None:
                if first_y4m_chunk and not emit(first_y4m_chunk):
                    return
                assert dec_proc.stdout is not None
                while not cancel.is_set():
                    chunk = dec_proc.stdout.read(y4m_chunk_size)
                    if not chunk:
                        break
                    if not emit(chunk):
                        break

            def _consume_y4m(chunk: bytes, cancel: threading.Event) -> None:
                if enc_proc.stdin is None:
                    cancel.set()
                    return
                try:
                    enc_proc.stdin.write(chunk)
                except BrokenPipeError:
                    cancel.set()

            try:
                run_overlapped_pipeline(
                    producer_fn=_produce_y4m,
                    consumer_fn=_consume_y4m,
                    queue_maxsize=OVERLAPPED_QUEUE_MAXSIZE,
                    cancel_event=cancel_event,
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

            enc_rc = enc_proc.wait()
            dec_stderr = dec_proc.stderr.read() if dec_proc.stderr else b""
            if dec_proc.stderr:
                dec_proc.stderr.close()
            if dec_proc.poll() is None:
                _terminate_process_quietly(dec_proc)
            dec_rc = dec_proc.wait()

        enc_stderr = svt_stderr_log.read_bytes() if svt_stderr_log.exists() else b""
        if enc_rc != 0 or not encoded_ivf.exists() or encoded_ivf.stat().st_size == 0:
            err_msg = enc_stderr.decode("utf-8", errors="replace").strip()
            dec_msg = dec_stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"SvtAv1EncApp failed (rc={enc_rc}, dec_rc={dec_rc}):\n"
                f"SVT stderr: {err_msg}\nFFmpeg stderr: {dec_msg}"
            )

        # Mux final output (or copy IVF directly if user asked for .ivf)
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
            )
            if mux_proc.returncode != 0:
                raise RuntimeError(f"FFmpeg muxing failed: {mux_proc.stderr.strip()}")

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    size_bytes = out_path.stat().st_size
    frames = frames_analyzed or stream_info.nb_frames or max(
        1, int(round(stream_info.duration_sec * stream_info.fps))
    )
    duration = stream_info.duration_sec or (frames / max(stream_info.fps, 1.0))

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
