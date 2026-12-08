"""Objective and perceptual quality metrics: VMAF NEG, PSNR, SSIM, and optional SSIMULACRA2."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.encoder.binary_resolver import resolve_executable


@dataclass(frozen=True)
class QualityMetrics:
    """Measured perceptual and signal-level distortion scores."""

    vmaf_neg: Optional[float] = None
    ssimulacra2: Optional[float] = None
    psnr_avg: Optional[float] = None
    ssim_all: Optional[float] = None
    notes: str = ""


def _parse_psnr_ssim(stderr_text: str) -> tuple[Optional[float], Optional[float]]:
    psnr_val: Optional[float] = None
    ssim_val: Optional[float] = None

    psnr_m = re.search(r"PSNR\b[^\n]*average:([0-9.]+|inf)", stderr_text)
    if psnr_m and psnr_m.group(1) != "inf":
        psnr_val = float(psnr_m.group(1))

    ssim_m = re.search(r"SSIM\b[^\n]*All:([0-9.]+)", stderr_text)
    if ssim_m:
        ssim_val = float(ssim_m.group(1))

    return psnr_val, ssim_val


def measure_psnr_ssim(
    distorted_path: Path,
    reference_path: Path,
    ffmpeg_bin: Path,
) -> tuple[Optional[float], Optional[float]]:
    """Measure PSNR and SSIM via FFmpeg filtergraph."""
    cmd = [
        str(ffmpeg_bin),
        "-v", "info",
        "-i", str(distorted_path),
        "-i", str(reference_path),
        "-lavfi", "[0:v]split[d1][d2];[1:v]split[r1][r2];[d1][r1]psnr;[d2][r2]ssim",
        "-f", "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    return _parse_psnr_ssim(proc.stderr)


def measure_vmaf_neg(
    distorted_path: Path,
    reference_path: Path,
    ffmpeg_bin: Path,
) -> Optional[float]:
    """Measure VMAF NEG (No Enhancement Gain) using FFmpeg ``libvmaf``."""
    with tempfile.TemporaryDirectory(prefix="iav1_vmaf_") as tmp_str:
        log_path = Path(tmp_str) / "vmaf.json"
        # FFmpeg libvmaf expects forward slashes and escaped drive colon on Windows
        escaped_log = str(log_path).replace("\\", "/").replace(":", "\\:")

        # Try built-in vmaf_v0.6.1neg first; fall back to default built-in model if unavailable
        for model_spec in ("version=vmaf_v0.6.1neg", "version=vmaf_v0.6.1"):
            filter_str = (
                f"libvmaf=model='{model_spec}':log_fmt=json:log_path='{escaped_log}':n_threads=0"
            )
            cmd = [
                str(ffmpeg_bin),
                "-v", "error",
                "-i", str(distorted_path),
                "-i", str(reference_path),
                "-lavfi", filter_str,
                "-f", "null",
                "-",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            if proc.returncode == 0 and log_path.exists():
                try:
                    data = json.loads(log_path.read_text(encoding="utf-8"))
                    pooled = data.get("pooled_metrics", {}).get("vmaf", {})
                    if "mean" in pooled:
                        return round(float(pooled["mean"]), 4)
                except Exception:
                    pass
    return None


def measure_ssimulacra2(
    distorted_path: Path,
    reference_path: Path,
    ssimulacra2_bin: Optional[Path],
    ffmpeg_bin: Optional[Path] = None,
    max_sample_frames: int = 16,
) -> Optional[float]:
    """Measure SSIMULACRA2 using ``ssimulacra2.exe`` (supports ``another_ssimulacra2_cli`` folders or ``video`` subcommand)."""
    if ssimulacra2_bin is None or not ssimulacra2_bin.is_file():
        return None
    try:
        help_proc = subprocess.run(
            [str(ssimulacra2_bin), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        help_text = (help_proc.stdout + "\n" + help_proc.stderr).lower()

        if "video" in help_text and "--folders" not in help_text:
            cmd = [str(ssimulacra2_bin), "video", str(reference_path), str(distorted_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            if proc.returncode != 0:
                return None
            combined = proc.stdout + "\n" + proc.stderr
            match = re.search(r"(?:Mean|Average)\s*[:=]\s*([-0-9.]+)", combined, re.IGNORECASE)
            if match:
                return round(float(match.group(1)), 4)
            return None

        # Image-folder mode (another_ssimulacra2_cli)
        if ffmpeg_bin is None or not ffmpeg_bin.is_file():
            ffmpeg_bin = resolve_executable("ffmpeg", required=False)
        if ffmpeg_bin is None:
            return None

        with tempfile.TemporaryDirectory(prefix="iav1_ssim2_") as tmp_str:
            tmp_dir = Path(tmp_str)
            ref_dir = tmp_dir / "ref"
            dist_dir = tmp_dir / "dist"
            ref_dir.mkdir(parents=True, exist_ok=True)
            dist_dir.mkdir(parents=True, exist_ok=True)

            # Extract evenly sampled frames as 16-bit/8-bit PNGs (aligned timestamps via vsync 0)
            for media_path, out_dir in ((reference_path, ref_dir), (distorted_path, dist_dir)):
                ext_cmd = [
                    str(ffmpeg_bin),
                    "-y",
                    "-v", "error",
                    "-i", str(media_path),
                    "-vf", "fps=2",
                    "-frames:v", str(max_sample_frames),
                    str(out_dir / "frame_%04d.png"),
                ]
                ext_proc = subprocess.run(ext_cmd, capture_output=True, text=True, timeout=120)
                if ext_proc.returncode != 0:
                    return None

            if not any(ref_dir.glob("*.png")) or not any(dist_dir.glob("*.png")):
                return None

            csv_path = tmp_dir / "ssim2.csv"
            run_cmd = [
                str(ssimulacra2_bin),
                "--folders",
                str(ref_dir),
                str(dist_dir),
                str(csv_path),
            ]
            proc = subprocess.run(run_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            if proc.returncode != 0:
                return None
            combined = proc.stdout + "\n" + proc.stderr
            match = re.search(r"(?:Mean|Average)\s*[:=]\s*([-0-9.]+)", combined, re.IGNORECASE)
            if match:
                return round(float(match.group(1)), 4)
    except Exception:
        return None
    return None


def evaluate_quality(
    distorted_path: Path,
    reference_path: Path,
    bin_dir: Optional[Path] = None,
) -> QualityMetrics:
    """Compute VMAF NEG, PSNR, SSIM, and optional SSIMULACRA2 for an encoded clip."""
    ffmpeg_bin = resolve_executable("ffmpeg", bin_dir=bin_dir, required=True)
    assert ffmpeg_bin is not None
    ssim2_bin = resolve_executable("ssimulacra2", bin_dir=bin_dir, required=False)

    psnr_avg, ssim_all = measure_psnr_ssim(distorted_path, reference_path, ffmpeg_bin)
    vmaf_neg = measure_vmaf_neg(distorted_path, reference_path, ffmpeg_bin)
    ssim2 = measure_ssimulacra2(distorted_path, reference_path, ssim2_bin, ffmpeg_bin=ffmpeg_bin)

    notes = ""
    if ssim2 is None and ssim2_bin is None:
        notes = "ssimulacra2 binary optional/not installed"

    return QualityMetrics(
        vmaf_neg=vmaf_neg,
        ssimulacra2=ssim2,
        psnr_avg=round(psnr_avg, 4) if psnr_avg is not None else None,
        ssim_all=round(ssim_all, 6) if ssim_all is not None else None,
        notes=notes,
    )
