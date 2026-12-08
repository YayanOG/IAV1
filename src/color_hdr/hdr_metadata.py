"""Dynamic HDR metadata extraction wrappers (HDR10+ and Dolby Vision RPU)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .inspector import VideoStreamInfo


@dataclass(frozen=True)
class HDR10PlusExtractResult:
    """Result of attempting HDR10+ dynamic JSON metadata extraction."""

    success: bool
    json_path: Optional[Path] = None
    message: str = ""


@dataclass(frozen=True)
class DolbyVisionExtractResult:
    """Result of attempting Dolby Vision RPU binary extraction."""

    success: bool
    rpu_path: Optional[Path] = None
    warning: Optional[str] = None
    message: str = ""


def _demux_bitstream(
    input_path: Path,
    codec_name: str,
    ffmpeg_path: Path | str,
    output_bitstream: Path,
) -> bool:
    """Demux raw HEVC/AV1 Annex-B/OBU elementary stream for metadata tools."""
    codec_l = codec_name.lower()
    if codec_l in {"hevc", "h265"}:
        bsf = "hevc_mp4toannexb"
        fmt = "hevc"
    elif codec_l == "av1":
        bsf = None
        fmt = "obu"
    else:
        return False

    cmd = [str(ffmpeg_path), "-y", "-v", "error", "-i", str(input_path), "-map", "0:v:0", "-c:v", "copy"]
    if bsf:
        cmd.extend(["-bsf:v", bsf])
    cmd.extend(["-f", fmt, str(output_bitstream)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc.returncode == 0 and output_bitstream.exists() and output_bitstream.stat().st_size > 0


def extract_hdr10plus_json(
    stream_info: VideoStreamInfo,
    work_dir: Path,
    ffmpeg_path: Path | str,
    hdr10plus_tool_path: Optional[Path | str],
) -> HDR10PlusExtractResult:
    """Extract HDR10+ SMPTE ST 2094-40 dynamic metadata to JSON via ``hdr10plus_tool``."""
    if not stream_info.color.has_hdr10_plus:
        return HDR10PlusExtractResult(success=False, message="Input has no HDR10+ metadata.")
    if not hdr10plus_tool_path:
        return HDR10PlusExtractResult(
            success=False,
            message="hdr10plus_tool binary not found; HDR10 static fallback will be used.",
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_es = work_dir / "source_hdr10plus.hevc"
    json_out = work_dir / "hdr10plus_metadata.json"

    if not _demux_bitstream(Path(stream_info.path), stream_info.codec_name, ffmpeg_path, raw_es):
        return HDR10PlusExtractResult(
            success=False,
            message=f"Could not demux elementary stream for codec {stream_info.codec_name}.",
        )

    cmd = [str(hdr10plus_tool_path), "extract", str(raw_es), "-o", str(json_out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    raw_es.unlink(missing_ok=True)

    if proc.returncode == 0 and json_out.exists() and json_out.stat().st_size > 2:
        return HDR10PlusExtractResult(
            success=True,
            json_path=json_out,
            message="HDR10+ metadata extracted successfully.",
        )
    return HDR10PlusExtractResult(
        success=False,
        message=f"hdr10plus_tool failed: {proc.stderr.strip() or proc.stdout.strip()}",
    )


def extract_dolby_vision_rpu(
    stream_info: VideoStreamInfo,
    work_dir: Path,
    ffmpeg_path: Path | str,
    dovi_tool_path: Optional[Path | str],
) -> DolbyVisionExtractResult:
    """Extract Dolby Vision RPU for AV1 Profile 10.1 using ``dovi_tool``.

    Converts Profile 7/8.1 RPUs cleanly to Mode 2 (Profile 8.1/10.1 compatible
    HDR10 base-layer signaling) and warns explicitly on Profile 7 FEL inputs.
    """
    dv = stream_info.color.dolby_vision
    if dv is None:
        return DolbyVisionExtractResult(success=False, message="Input has no Dolby Vision metadata.")

    warning = dv.warning_message
    if not dovi_tool_path:
        return DolbyVisionExtractResult(
            success=False,
            warning=warning,
            message="dovi_tool binary not found; falling back to HDR10 base layer.",
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_es = work_dir / "source_dovi.hevc"
    rpu_out = work_dir / "dovi_rpu.bin"

    if not _demux_bitstream(Path(stream_info.path), stream_info.codec_name, ffmpeg_path, raw_es):
        return DolbyVisionExtractResult(
            success=False,
            warning=warning,
            message=f"Could not demux elementary stream for codec {stream_info.codec_name}.",
        )

    # Mode 2 converts Profile 7/8 to HDR10-compatible RPU suitable for AV1 Profile 10.1
    cmd = [
        str(dovi_tool_path),
        "-m",
        "2",
        "extract-rpu",
        str(raw_es),
        "-o",
        str(rpu_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    raw_es.unlink(missing_ok=True)

    if proc.returncode == 0 and rpu_out.exists() and rpu_out.stat().st_size > 0:
        return DolbyVisionExtractResult(
            success=True,
            rpu_path=rpu_out,
            warning=warning,
            message="Dolby Vision RPU extracted for AV1 Profile 10.1 (HDR10 base layer preserved).",
        )
    return DolbyVisionExtractResult(
        success=False,
        warning=warning,
        message=f"dovi_tool failed: {proc.stderr.strip() or proc.stdout.strip()}",
    )
