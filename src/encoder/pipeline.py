"""End-to-end hybrid perceptual AV1 encoding pipeline."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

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


def _run_perceptual_analysis_pass(
    ffmpeg_bin: Path,
    input_path: Path,
    stream_info: VideoStreamInfo,
    target_bit_depth: int,
    vf_chain: List[str],
    analyzer: BasePerceptualAnalyzer,
    effective_width: Optional[int] = None,
    effective_height: Optional[int] = None,
) -> List[FrameAnalysis]:
    """Decode luma frames via FFmpeg pipe and run the perceptual analyzer per frame."""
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
    cmd = [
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

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            luma = np.frombuffer(raw, dtype=dtype).reshape((height, width))
            analyses.append(analyzer.analyze_frame(luma, effective_color))
    finally:
        proc.stdout.close()
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()

    if rc != 0 and not analyses:
        raise RuntimeError(f"FFmpeg luma extraction failed: {stderr_text.strip()}")
    return analyses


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
            analyses = _run_perceptual_analysis_pass(
                ffmpeg_bin=ffmpeg_bin,
                input_path=in_path,
                stream_info=stream_info,
                target_bit_depth=pixel_plan.target_bit_depth,
                vf_chain=full_vf_chain,
                analyzer=active_analyzer,
                effective_width=eff_w,
                effective_height=eff_h,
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

        # Stream YUV4MPEG2 from FFmpeg directly into SvtAv1EncApp stdin
        dec_proc = subprocess.Popen(y4m_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert dec_proc.stdout is not None
        enc_proc = subprocess.Popen(
            svt_cmd,
            stdin=dec_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        dec_proc.stdout.close()  # Allow dec_proc to receive SIGPIPE if enc_proc exits

        enc_stdout, enc_stderr = enc_proc.communicate()
        dec_stderr = dec_proc.stderr.read() if dec_proc.stderr else b""
        if dec_proc.stderr:
            dec_proc.stderr.close()
        dec_rc = dec_proc.wait()

        if enc_proc.returncode != 0 or not encoded_ivf.exists() or encoded_ivf.stat().st_size == 0:
            err_msg = enc_stderr.decode("utf-8", errors="replace").strip()
            dec_msg = dec_stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"SvtAv1EncApp failed (rc={enc_proc.returncode}, dec_rc={dec_rc}):\n"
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
    )
