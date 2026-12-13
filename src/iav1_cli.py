"""Main command-line interface for IAV1 v0.1.

Subcommands:
- ``encode``: Perceptually guided AV1 encoding (VOD / Live, 10-bit default, HDR10/HLG/HDR10+/DoVi).
- ``inspect``: Detailed colorimetry, bit-depth, HDR10, HLG, HDR10+, and Dolby Vision diagnostics.
- ``dataset``: Synthetic 10-bit lossless torture clips, surgical HTTP byte-range fetch, custom samples.
- ``benchmark``: Compare standard SVT-AV1 vs IAV1 v0.1 with PCHIP BD-Rate and JSON/MD export.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from benchmarks.runner import DEFAULT_RESULTS_DIR, run_benchmark
from src import __version__
from src.color_hdr.inspector import inspect_media
from src.dataset.auto_dataset import (
    DEFAULT_CUSTOM_DIR,
    DEFAULT_SYNTHETIC_DIR,
    OPEN_MASTER_CATALOG,
    fetch_sample_slice,
    generate_synthetic_suite,
    list_custom_samples,
)
from src.encoder.binary_resolver import resolve_executable
from src.encoder.options import EncodeOptions
from src.encoder.pipeline import encode_video


def _cmd_inspect(args: argparse.Namespace) -> int:
    ffprobe_bin = resolve_executable("ffprobe", required=True)
    assert ffprobe_bin is not None
    info = inspect_media(args.input, ffprobe_path=ffprobe_bin)
    data = info.to_dict()

    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    c = info.color
    print(f"IAV1 Media Inspection: {info.path}")
    print("-" * 64)
    print(f"Codec / Resolution : {info.codec_name} | {info.width}x{info.height} @ {info.fps:.3f} fps")
    print(f"Duration / Frames  : {info.duration_sec:.2f}s | {info.nb_frames} frames")
    print(f"Bit Depth / PixFmt : {c.bit_depth}-bit ({c.pix_fmt})")
    print(f"HDR Format         : {c.hdr_format.value.upper()}")
    print(
        f"Colorimetry        : primaries={c.color_primaries}, transfer={c.color_transfer}, "
        f"matrix={c.color_matrix}, range={c.color_range}"
    )
    if c.mastering_display:
        print(f"Mastering Display  : {c.mastering_display.to_svt_string()}")
    if c.content_light:
        print(f"MaxCLL / MaxFALL   : {c.content_light.max_cll} / {c.content_light.max_fall} nits")
    print(f"HDR10+ Dynamic     : {'YES' if c.has_hdr10_plus else 'no'}")
    if c.dolby_vision:
        dv = c.dolby_vision
        print(
            f"Dolby Vision       : Profile {dv.dv_profile} (level={dv.dv_level}, "
            f"RPU={dv.rpu_present}, EL={dv.el_present}, compat={dv.bl_signal_compatibility_id})"
        )
    else:
        print("Dolby Vision       : no")
    print(f"Audio / Subtitles  : audio={info.has_audio}, subtitles={info.has_subtitles}")
    for w in info.warnings:
        print(f"[WARNING] {w}")
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    encode_options = (
        EncodeOptions.from_json_file(args.options_json)
        if getattr(args, "options_json", None)
        else None
    )

    def _emit_cli_progress(info: dict) -> None:
        print(f"[IAV1_PROGRESS] {json.dumps(info, ensure_ascii=False)}", flush=True)

    res = encode_video(
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        crf=args.crf,
        preset=args.preset,
        target_bitrate_kbps=args.bitrate,
        max_bitrate_kbps=args.max_bitrate,
        rate_control=args.rate_control,
        passes=args.passes,
        roi_strength=args.roi_strength,
        bit_depth=args.bit_depth,
        archival_12bit=args.archival_12bit,
        device=args.device,
        enable_roi=not args.no_roi,
        use_psy_tuning=not args.no_psy,
        analyzer_mode=args.analyzer,
        model_path=args.model_path,
        encode_options=encode_options,
        hwaccel=args.hwaccel,
        progress_callback=_emit_cli_progress,
    )
    print(f"IAV1 Encode Complete ({res.mode} | {res.encoder_backend})")
    print("-" * 64)
    print(f"Input            : {res.input_path}")
    print(f"Output           : {res.output_path}")
    print(f"Size / Bitrate   : {res.output_size_bytes / (1024 * 1024):.3f} MiB ({res.bitrate_kbps:.1f} kbps)")
    print(f"Frames / Speed   : {res.frames_encoded} frames in {res.elapsed_sec:.2f}s ({res.fps:.2f} fps)")
    print(f"Analyzer         : {res.analyzer_backend} (avg {res.avg_analysis_ms:.2f} ms/frame)")
    print(f"Decoder HWAccel  : {res.hwaccel_used.upper()}")
    if res.scene_distribution:
        print(f"Scene Classes    : {res.scene_distribution}")
    for w in res.warnings:
        print(f"[WARNING] {w}")
    return 0


def _cmd_dataset(args: argparse.Namespace) -> int:
    if args.generate_synthetic:
        reports = generate_synthetic_suite(
            output_dir=Path(args.output_dir),
            width=args.width,
            height=args.height,
            fps=args.fps,
            duration_sec=args.duration,
        )
        for rep in reports:
            print(
                f"[generated] {rep.hdr_mode.upper():5} | {rep.width}x{rep.height}@{rep.fps} "
                f"({rep.frames} frames) -> {rep.path}"
            )
        return 0

    if args.fetch_sample:
        url = args.url or OPEN_MASTER_CATALOG["xiph_crowd_run_y4m"]["url"]
        out_file = Path(args.output_dir) / (args.sample_name or "fetched_master_slice_10bit.mkv")
        saved = fetch_sample_slice(
            url=url,
            output_path=out_file,
            duration_sec=args.duration,
            max_download_mb=args.max_mb,
            keep_temp=args.keep_temp,
        )
        print(f"[fetched] surgical slice saved to {saved}")
        return 0

    samples = list_custom_samples(Path(args.custom_dir))
    print(f"Custom samples in {args.custom_dir}: {len(samples)}")
    for item in samples:
        print(f" - {item}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    crfs = [int(x.strip()) for x in args.crfs.split(",") if x.strip()]
    out = run_benchmark(
        input_path=args.input,
        crfs=crfs,
        preset=args.preset,
        mode=args.mode,
        output_dir=Path(args.output_dir),
        bit_depth=args.bit_depth,
        device=args.device,
        model_path=args.model_path,
        save_videos_dir=Path(args.save_videos_dir) if args.save_videos_dir else None,
    )
    rep = out["report"]
    assert isinstance(rep, dict)
    print("IAV1 Benchmark Complete")
    print("-" * 64)
    print(f"BD-Rate VMAF NEG    : {rep.get('bd_rate_vmaf_neg_pct')}%")
    print(f"BD-Rate SSIMULACRA2 : {rep.get('bd_rate_ssimulacra2_pct')}%")
    print(f"BD-Rate PSNR        : {rep.get('bd_rate_psnr_pct')}%")
    print(f"BD-Rate SSIM        : {rep.get('bd_rate_ssim_pct')}%")
    print(f"JSON Report         : {out['json_path']}")
    print(f"Markdown Report     : {out['markdown_path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the root CLI argument parser for IAV1."""
    parser = argparse.ArgumentParser(
        prog="iav1",
        description="IAV1 v0.1 — Perceptually Guided Standard AV1 Encoder (Zero-Hallucination).",
    )
    parser.add_argument("--version", action="version", version=f"IAV1 {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # encode
    p_enc = sub.add_parser("encode", help="Encode a video using IAV1 perceptual ROI guidance.")
    p_enc.add_argument("input", help="Path to source video file.")
    p_enc.add_argument("-o", "--output", required=True, help="Output file path (.mkv, .mp4, .ivf).")
    p_enc.add_argument("--mode", choices=["vod", "live"], default="vod", help="Encoding profile mode.")
    p_enc.add_argument(
        "--rate-control",
        choices=["auto", "capped_crf", "crf", "vbr", "cbr"],
        default="auto",
        help="Rate control mode: capped_crf (Capped CRF --mbr), crf (pure CRF), vbr (target avg bitrate), cbr (live streaming).",
    )
    p_enc.add_argument("--crf", type=int, default=None, help="Override CRF value (1-70).")
    p_enc.add_argument("--preset", type=int, default=None, help="Override SVT-AV1 preset (-1 to 13).")
    p_enc.add_argument("--bitrate", type=int, default=None, help="Target bitrate in kbps (for VBR/CBR or Capped CRF fallback).")
    p_enc.add_argument(
        "--max-bitrate",
        "--mbr",
        dest="max_bitrate",
        type=int,
        default=None,
        help="Maximum bitrate cap in kbps for Capped CRF (--rc 0 --mbr).",
    )
    p_enc.add_argument(
        "--passes",
        type=int,
        choices=[1, 2],
        default=1,
        help="Number of encoding passes (2-pass supported for VBR exact target size).",
    )
    p_enc.add_argument(
        "--roi-strength",
        choices=["auto", "100", "75", "50"],
        default="auto",
        help="AI Delta-QP intensity (auto smoothly attenuates below 1500 kbps; 100 preserves exact unattenuated maps).",
    )
    p_enc.add_argument(
        "--bit-depth",
        type=int,
        choices=[8, 10],
        default=10,
        help="Output bit depth (default: 10-bit strict internal pipeline).",
    )
    p_enc.add_argument(
        "--archival-12bit",
        action="store_true",
        help="Route to FFmpeg libaom-av1 12-bit archival output (limited hardware decoder support).",
    )
    p_enc.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Perceptual analyzer compute backend.",
    )
    p_enc.add_argument(
        "--hwaccel",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="FFmpeg hardware decoder acceleration (auto uses NVIDIA NVDEC with silent CPU fallback).",
    )
    p_enc.add_argument(
        "--analyzer",
        choices=["auto", "heuristic", "neural"],
        default="auto",
        help="Perceptual analyzer engine (auto uses neural weights in models/ if present).",
    )
    p_enc.add_argument(
        "--model-path",
        default=None,
        help="Optional path to a specific ONNX perceptual model (default: models/iav1_perceptual_v02.onnx).",
    )
    p_enc.add_argument("--no-roi", action="store_true", help="Disable perceptual Delta-QP ROI map.")
    p_enc.add_argument("--no-psy", action="store_true", help="Disable SVT-AV1-PSY tuning parameters.")
    p_enc.add_argument(
        "--options-json",
        default=None,
        help="Optional JSON file with HandBrake-style filters, audio/subtitle/chapter and SVT-AV1 options.",
    )
    p_enc.set_defaults(func=_cmd_encode)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect colorimetry, bit depth, HDR10/HLG/HDR10+/DoVi.")
    p_ins.add_argument("input", help="Path to media file.")
    p_ins.add_argument("--json", action="store_true", help="Output raw JSON.")
    p_ins.set_defaults(func=_cmd_inspect)

    # dataset
    p_ds = sub.add_parser("dataset", help="Generate synthetic 10-bit clips or fetch open master slices.")
    p_ds.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Generate local 10-bit lossless SDR and HDR10 PQ torture clips (0 MB download).",
    )
    p_ds.add_argument(
        "--fetch-sample",
        action="store_true",
        help="Download an 8-10s slice from an open Y4M/HEVC master via HTTP Byte-Range.",
    )
    p_ds.add_argument("--url", default=None, help="Open master URL (YouTube URLs are rejected).")
    p_ds.add_argument("--sample-name", default=None, help="Output filename for fetched sample.")
    p_ds.add_argument("--output-dir", default=str(DEFAULT_SYNTHETIC_DIR), help="Output directory.")
    p_ds.add_argument("--custom-dir", default=str(DEFAULT_CUSTOM_DIR), help="Custom samples directory.")
    p_ds.add_argument("--width", type=int, default=640, help="Synthetic clip width.")
    p_ds.add_argument("--height", type=int, default=360, help="Synthetic clip height.")
    p_ds.add_argument("--fps", type=int, default=24, help="Synthetic clip frame rate.")
    p_ds.add_argument("--duration", type=float, default=5.0, help="Clip duration in seconds.")
    p_ds.add_argument("--max-mb", type=int, default=40, help="Max MiB to fetch for byte-range slice.")
    p_ds.add_argument("--keep-temp", action="store_true", help="Keep raw downloaded slice file.")
    p_ds.set_defaults(func=_cmd_dataset)

    # benchmark
    p_bm = sub.add_parser("benchmark", help="Benchmark Standard SVT-AV1 vs IAV1 v0.1 with BD-Rate.")
    p_bm.add_argument("input", help="Reference video clip to benchmark.")
    p_bm.add_argument("--crfs", default="24,30,36,42", help="Comma-separated CRF sweep values.")
    p_bm.add_argument("--preset", type=int, default=8, help="SVT-AV1 preset for benchmark runs.")
    p_bm.add_argument("--mode", choices=["vod", "live"], default="vod", help="Profile mode.")
    p_bm.add_argument("--bit-depth", type=int, choices=[8, 10], default=10, help="Bit depth.")
    p_bm.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Analyzer backend.")
    p_bm.add_argument(
        "--model-path",
        default=None,
        help="Optional path to a specific ONNX perceptual model (default: models/iav1_perceptual_v02.onnx).",
    )
    p_bm.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR), help="Report output directory.")
    p_bm.add_argument(
        "--save-videos-dir",
        default=None,
        help="Optional directory to keep encoded comparison videos for visual A/B inspection.",
    )
    p_bm.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
