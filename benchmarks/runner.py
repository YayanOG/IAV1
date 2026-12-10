"""End-to-end benchmark comparing Standard SVT-AV1 vs IAV1 v0.1 with BD-Rate export."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.encoder.pipeline import encode_video

from .bd_rate import compute_bd_rate
from .metrics import evaluate_quality

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "benchmark_results"


@dataclass
class RDPoint:
    """Single rate-distortion-speed data point for one encoder configuration and CRF."""

    variant: str  # "svt_av1_standard" or "iav1_v0_1"
    crf: int
    size_mb: float
    bitrate_kbps: float
    elapsed_sec: float
    fps: float
    vmaf_neg: Optional[float]
    ssimulacra2: Optional[float]
    psnr_avg: Optional[float]
    ssim_all: Optional[float]
    avg_analysis_ms: float = 0.0
    output_path: Optional[str] = None


@dataclass
class BenchmarkReport:
    """Structured comparison between standard SVT-AV1 and IAV1 v0.1."""

    input_path: str
    mode: str
    preset: int
    timestamp_utc: str
    standard_points: List[RDPoint] = field(default_factory=list)
    iav1_points: List[RDPoint] = field(default_factory=list)
    bd_rate_vmaf_neg_pct: Optional[float] = None
    bd_rate_ssimulacra2_pct: Optional[float] = None
    bd_rate_psnr_pct: Optional[float] = None
    bd_rate_ssim_pct: Optional[float] = None
    model_path: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def _safe_bd_rate(
    anchor_pts: List[RDPoint],
    test_pts: List[RDPoint],
    attr: str,
) -> Optional[float]:
    a_rates = [p.bitrate_kbps for p in anchor_pts if getattr(p, attr) is not None]
    a_quals = [float(getattr(p, attr)) for p in anchor_pts if getattr(p, attr) is not None]
    t_rates = [p.bitrate_kbps for p in test_pts if getattr(p, attr) is not None]
    t_quals = [float(getattr(p, attr)) for p in test_pts if getattr(p, attr) is not None]
    if len(a_rates) < 3 or len(t_rates) < 3:
        return None
    try:
        return round(compute_bd_rate(a_rates, a_quals, t_rates, t_quals), 3)
    except ValueError:
        return None


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format a ``BenchmarkReport`` as a concise Markdown comparison table."""
    lines: List[str] = [
        f"# IAV1 v0.1 Benchmark Report — `{Path(report.input_path).name}`",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Mode:** `{report.mode}` | **Preset:** `{report.preset}`",
    ]
    if report.model_path:
        lines.append(f"- **Model:** `{report.model_path}`")
    lines.extend([
        "",
        "## BD-Rate Summary (PCHIP Cubic — Negative = Bitrate Savings by IAV1)",
        "",
        "| Metric | BD-Rate (%) |",
        "| --- | ---: |",
        f"| VMAF NEG | {report.bd_rate_vmaf_neg_pct if report.bd_rate_vmaf_neg_pct is not None else 'N/A'} |",
        f"| SSIMULACRA2 | {report.bd_rate_ssimulacra2_pct if report.bd_rate_ssimulacra2_pct is not None else 'N/A'} |",
        f"| PSNR | {report.bd_rate_psnr_pct if report.bd_rate_psnr_pct is not None else 'N/A'} |",
        f"| SSIM | {report.bd_rate_ssim_pct if report.bd_rate_ssim_pct is not None else 'N/A'} |",
        "",
        "## Rate-Distortion & Speed Points",
        "",
        "| Variant | CRF | Size (MB) | Bitrate (kbps) | FPS | Time (s) | VMAF NEG | SSIMULACRA2 | PSNR | SSIM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pt in [*report.standard_points, *report.iav1_points]:
        lines.append(
            f"| {pt.variant} | {pt.crf} | {pt.size_mb:.3f} | {pt.bitrate_kbps:.1f} | "
            f"{pt.fps:.2f} | {pt.elapsed_sec:.2f} | "
            f"{pt.vmaf_neg if pt.vmaf_neg is not None else 'N/A'} | "
            f"{pt.ssimulacra2 if pt.ssimulacra2 is not None else 'N/A'} | "
            f"{pt.psnr_avg if pt.psnr_avg is not None else 'N/A'} | "
            f"{pt.ssim_all if pt.ssim_all is not None else 'N/A'} |"
        )
    if report.notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {n}" for n in report.notes)
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    input_path: Path | str,
    crfs: Sequence[int] = (24, 30, 36, 42),
    preset: int = 8,
    mode: str = "vod",
    output_dir: Path = DEFAULT_RESULTS_DIR,
    bit_depth: int = 10,
    device: str = "auto",
    model_path: Optional[Path | str] = None,
    bin_dir: Optional[Path] = None,
    save_videos_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Compare Standard SVT-AV1 vs IAV1 v0.1 across multiple CRF points and export JSON + MD."""
    in_path = Path(input_path).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report = BenchmarkReport(
        input_path=str(in_path),
        mode=mode,
        preset=preset,
        timestamp_utc=ts,
        model_path=str(model_path) if model_path is not None else None,
    )

    if save_videos_dir is not None:
        save_videos_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="iav1_bench_") as tmp_str:
        work_dir = save_videos_dir if save_videos_dir is not None else Path(tmp_str)
        for crf in crfs:
            # 1. Standard SVT-AV1 baseline (no ROI map, no PSY tuning)
            std_out = work_dir / f"std_crf{crf}.mkv"
            std_res = encode_video(
                input_path=in_path,
                output_path=std_out,
                mode=mode,
                crf=crf,
                preset=preset,
                bit_depth=bit_depth,
                device=device,
                enable_roi=False,
                use_psy_tuning=False,
                bin_dir=bin_dir,
            )
            std_q = evaluate_quality(std_out, in_path, bin_dir=bin_dir)
            report.standard_points.append(
                RDPoint(
                    variant="svt_av1_standard",
                    crf=crf,
                    size_mb=round(std_res.output_size_bytes / (1024 * 1024), 4),
                    bitrate_kbps=std_res.bitrate_kbps,
                    elapsed_sec=std_res.elapsed_sec,
                    fps=std_res.fps,
                    vmaf_neg=std_q.vmaf_neg,
                    ssimulacra2=std_q.ssimulacra2,
                    psnr_avg=std_q.psnr_avg,
                    ssim_all=std_q.ssim_all,
                    output_path=str(std_out) if save_videos_dir is not None else None,
                )
            )

            # 2. IAV1 v0.1 (perceptual Delta-QP ROI + SVT-AV1-PSY tuning)
            iav1_out = work_dir / f"iav1_crf{crf}.mkv"
            iav1_res = encode_video(
                input_path=in_path,
                output_path=iav1_out,
                mode=mode,
                crf=crf,
                preset=preset,
                bit_depth=bit_depth,
                device=device,
                enable_roi=True,
                use_psy_tuning=True,
                model_path=model_path,
                bin_dir=bin_dir,
            )
            iav1_q = evaluate_quality(iav1_out, in_path, bin_dir=bin_dir)
            report.iav1_points.append(
                RDPoint(
                    variant="iav1_v0_1",
                    crf=crf,
                    size_mb=round(iav1_res.output_size_bytes / (1024 * 1024), 4),
                    bitrate_kbps=iav1_res.bitrate_kbps,
                    elapsed_sec=iav1_res.elapsed_sec,
                    fps=iav1_res.fps,
                    vmaf_neg=iav1_q.vmaf_neg,
                    ssimulacra2=iav1_q.ssimulacra2,
                    psnr_avg=iav1_q.psnr_avg,
                    ssim_all=iav1_q.ssim_all,
                    avg_analysis_ms=iav1_res.avg_analysis_ms,
                    output_path=str(iav1_out) if save_videos_dir is not None else None,
                )
            )

    report.bd_rate_vmaf_neg_pct = _safe_bd_rate(report.standard_points, report.iav1_points, "vmaf_neg")
    report.bd_rate_ssimulacra2_pct = _safe_bd_rate(report.standard_points, report.iav1_points, "ssimulacra2")
    report.bd_rate_psnr_pct = _safe_bd_rate(report.standard_points, report.iav1_points, "psnr_avg")
    report.bd_rate_ssim_pct = _safe_bd_rate(report.standard_points, report.iav1_points, "ssim_all")

    stem = in_path.stem
    json_path = output_dir / f"benchmark_{stem}.json"
    md_path = output_dir / f"benchmark_{stem}.md"

    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    return {
        "report": asdict(report),
        "json_path": str(json_path),
        "markdown_path": str(md_path),
    }
