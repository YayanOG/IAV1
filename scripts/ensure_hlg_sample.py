"""Ensure a real 4K 10-bit HLG (ARIB STD-B67) sample exists in ``custom_samples/``.

If no ``arib-std-b67`` video is present in ``custom_samples/``, locates the
first 4K HDR10 PQ (``smpte2084``) clip and transcodes a 60-second segment
starting at ``00:05:00`` to 10-bit HLG using ``bin/ffmpeg.exe`` (``zscale`` +
``libx265``), then validates the output with ``iav1 inspect``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.color_hdr.inspector import HDRFormat, VideoStreamInfo, inspect_media
from src.dataset.auto_dataset import DEFAULT_CUSTOM_DIR, list_custom_samples
from src.encoder.binary_resolver import resolve_executable

DEFAULT_HLG_FILENAME = "auto_sample_hlg_4k_10bit.mkv"


def _inspect_safe(path: Path, ffprobe_bin: Path) -> Optional[VideoStreamInfo]:
    try:
        return inspect_media(path, ffprobe_path=ffprobe_bin, probe_first_frame=True)
    except Exception:
        return None


def find_hlg_sample(custom_dir: Path, ffprobe_bin: Path) -> Optional[Path]:
    """Return the first video in ``custom_dir`` using ARIB STD-B67 (HLG)."""
    for sample in list_custom_samples(custom_dir):
        info = _inspect_safe(sample, ffprobe_bin)
        if info is not None and info.color.is_hlg:
            return sample
    return None


def find_4k_pq_source(
    custom_dir: Path, ffprobe_bin: Path
) -> Optional[tuple[Path, VideoStreamInfo]]:
    """Find the best 4K HDR10 PQ (``smpte2084``) source clip for HLG conversion."""
    candidates: list[tuple[Path, VideoStreamInfo]] = []
    for sample in list_custom_samples(custom_dir):
        if sample.name == DEFAULT_HLG_FILENAME:
            continue
        info = _inspect_safe(sample, ffprobe_bin)
        if info is None:
            continue
        if info.width >= 3840 and info.color.is_pq:
            candidates.append((sample, info))

    if not candidates:
        return None

    # Prefer clips long enough for a clean 60s slice at -ss 00:05:00 (300s)
    for item in candidates:
        if item[1].duration_sec >= 360.0:
            return item
    return candidates[0]


def ensure_hlg_sample(
    custom_dir: Path = DEFAULT_CUSTOM_DIR,
    output_name: str = DEFAULT_HLG_FILENAME,
    start_sec: float = 300.0,
    duration_sec: float = 60.0,
    force: bool = False,
) -> Optional[Path]:
    """Ensure a 4K 10-bit HLG sample exists in ``custom_dir`` and validate it."""
    custom_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_executable("ffmpeg", required=True)
    ffprobe_bin = resolve_executable("ffprobe", required=True)
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    if not force:
        existing = find_hlg_sample(custom_dir, ffprobe_bin)
        if existing is not None:
            print(f"[HLG] Existing HLG clip detected: {existing}")
            return existing

    pq_match = find_4k_pq_source(custom_dir, ffprobe_bin)
    if pq_match is None:
        print("[HLG] No 4K HDR10 PQ (smpte2084) source found in custom_samples/. Skipping.")
        return None

    src_path, src_info = pq_match
    out_path = custom_dir / output_name
    tmp_path = custom_dir / f".{output_name}.tmp.mkv"

    effective_start = start_sec
    if src_info.duration_sec > 0 and src_info.duration_sec < (start_sec + duration_sec):
        effective_start = max(0.0, src_info.duration_sec - duration_sec - 2.0)

    hh = int(effective_start // 3600)
    mm = int((effective_start % 3600) // 60)
    ss = int(effective_start % 60)
    ss_str = f"{hh:02d}:{mm:02d}:{ss:02d}"

    print(f"[HLG] Generating 10-bit 4K HLG clip from: {src_path.name} (-ss {ss_str}, -t {duration_sec:.0f}s)")

    vf_chain = (
        "sidedata=mode=delete,"
        "zscale=tin=smpte2084:pin=bt2020:min=bt2020nc:"
        "t=arib-std-b67:p=bt2020:m=bt2020nc:npl=1000,"
        "format=yuv420p10le"
    )
    cmd = [
        str(ffmpeg_bin),
        "-y",
        "-v",
        "warning",
        "-ss",
        ss_str,
        "-i",
        str(src_path),
        "-t",
        f"{duration_sec:.2f}",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-vf",
        vf_chain,
        "-c:v",
        "libx265",
        "-preset",
        "fast",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p10le",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "arib-std-b67",
        "-colorspace",
        "bt2020nc",
        "-color_range",
        "tv",
        "-x265-params",
        "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:log-level=error",
        str(tmp_path),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0 or not tmp_path.is_file():
            raise RuntimeError(f"FFmpeg HLG transcode failed (rc={proc.returncode}): {proc.stderr.strip()}")

        if out_path.exists():
            out_path.unlink()
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Validate with ColorInspector & iav1 inspect
    out_info = inspect_media(out_path, ffprobe_path=ffprobe_bin, probe_first_frame=True)
    if out_info.color.hdr_format != HDRFormat.HLG or not out_info.color.is_hlg:
        raise RuntimeError(
            f"Generated file {out_path} failed HLG validation: "
            f"hdr_format={out_info.color.hdr_format.value}, transfer={out_info.color.color_transfer}"
        )

    print(
        f"[HLG] Validated: {out_path} | {out_info.width}x{out_info.height} | "
        f"{out_info.color.bit_depth}-bit | {out_info.color.color_primaries}/"
        f"{out_info.color.color_transfer}/{out_info.color.color_matrix}"
    )

    inspect_proc = subprocess.run(
        [sys.executable, "-m", "src.iav1_cli", "inspect", str(out_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if inspect_proc.returncode == 0:
        print(inspect_proc.stdout.strip())
    else:
        raise RuntimeError(f"iav1 inspect failed: {inspect_proc.stderr.strip()}")

    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Ensure 4K 10-bit HLG sample exists in custom_samples/.")
    parser.add_argument("--custom-dir", default=str(DEFAULT_CUSTOM_DIR))
    parser.add_argument("--output-name", default=DEFAULT_HLG_FILENAME)
    parser.add_argument("--start-sec", type=float, default=300.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    ensure_hlg_sample(
        custom_dir=Path(args.custom_dir),
        output_name=args.output_name,
        start_sec=args.start_sec,
        duration_sec=args.duration,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
