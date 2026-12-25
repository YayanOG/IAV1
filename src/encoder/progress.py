"""Zero-dependency unbuffered subprocess progress readers and parsers (Windows \\r/\\n safe).

Author: YayanOG
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, Optional

_SVT_ENCODING_FRAME_RE = re.compile(
    r"Encoding\s+frame\s+(\d+)(?:\s*/\s*(\d+))?(?:.*?([\d.]+)\s*kbps)?(?:.*?([\d.]+)\s*fps)?",
    re.IGNORECASE,
)
_SVT_ENCODING_RE = re.compile(r"Encoding:?\s+(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)
_BACKSPACE_RUN_RE = re.compile(r"\x08+")
_FFMPEG_FRAME_RE = re.compile(r"\bframe=\s*(\d+)")
_FFMPEG_FPS_RE = re.compile(r"\bfps=\s*([\d.]+)")
_FFMPEG_OUT_TIME_US_RE = re.compile(r"\bout_time_(?:us|ms)=\s*(\d+)")


def iter_unbuffered_lines(stream: Any, chunk_size: int = 256) -> Iterator[str]:
    """Yield decoded text segments split on ``\\r``, ``\\n``, and ``\\x08`` backspace runs.

    Works safely on Windows subprocess pipes (binary or text) as well as ``io.BytesIO``/``io.StringIO``,
    including SVT-AV1 ``--progress 1`` backspace updates and ``--progress 2`` ``\\r`` updates.
    """
    if stream is None:
        return
    read_fn = getattr(stream, "read1", None) or getattr(stream, "read", None)
    if read_fn is None:
        return

    buf = ""
    while True:
        chunk = read_fn(chunk_size)
        if not chunk:
            break
        if isinstance(chunk, bytes):
            text = chunk.decode("utf-8", errors="replace")
        else:
            text = str(chunk)
        if "\x08" in text:
            text = _BACKSPACE_RUN_RE.sub("\r", text)
        buf += text
        while True:
            idx_r = buf.find("\r")
            idx_n = buf.find("\n")
            if idx_r == -1 and idx_n == -1:
                break
            if idx_r == -1:
                idx = idx_n
            elif idx_n == -1:
                idx = idx_r
            else:
                idx = min(idx_r, idx_n)
            line = buf[:idx]
            if idx + 1 < len(buf) and buf[idx] == "\r" and buf[idx + 1] == "\n":
                buf = buf[idx + 2 :]
            else:
                buf = buf[idx + 1 :]
            if line:
                yield line
    if buf:
        yield buf


def parse_svt_progress_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse an SVT-AV1 progress line across ``--progress 1``, ``--progress 2``, and legacy formats."""
    m_frame = _SVT_ENCODING_FRAME_RE.search(line)
    if m_frame:
        info: Dict[str, Any] = {
            "current_frame": int(m_frame.group(1)),
            "total_frames": int(m_frame.group(2)) if m_frame.group(2) else None,
        }
        if m_frame.group(3):
            try:
                info["bitrate_kbps"] = float(m_frame.group(3))
            except ValueError:
                pass
        if m_frame.group(4):
            try:
                info["fps"] = float(m_frame.group(4))
            except ValueError:
                pass
        return info

    m = _SVT_ENCODING_RE.search(line)
    if not m:
        return None
    current = int(m.group(1))
    total = int(m.group(2)) if m.group(2) else None
    return {"current_frame": current, "total_frames": total}


def parse_ffmpeg_progress_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse an FFmpeg stderr/progress line containing ``frame=`` and optional ``fps=``."""
    m_frame = _FFMPEG_FRAME_RE.search(line)
    if not m_frame:
        return None
    info: Dict[str, Any] = {"current_frame": int(m_frame.group(1))}
    m_fps = _FFMPEG_FPS_RE.search(line)
    if m_fps:
        try:
            info["fps"] = float(m_fps.group(1))
        except ValueError:
            pass
    m_time = _FFMPEG_OUT_TIME_US_RE.search(line)
    if m_time:
        try:
            info["out_time_sec"] = int(m_time.group(1)) / 1_000_000.0
        except ValueError:
            pass
    return info


def build_progress_payload(
    *,
    stage: str,
    current_frame: int,
    total_frames: int,
    elapsed_sec: float,
    stage_elapsed_sec: Optional[float] = None,
    fps_override: Optional[float] = None,
    percent_override: Optional[float] = None,
    source_fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a normalized live-progress dictionary with percent, frames, fps, speed_x, elapsed, and ETA."""
    total = max(1, int(total_frames))
    curr = max(0, min(int(current_frame), total))
    elapsed = max(0.0, float(elapsed_sec))
    rate_elapsed = max(0.0, float(stage_elapsed_sec if stage_elapsed_sec is not None else elapsed))

    if fps_override is not None and fps_override > 0:
        fps = float(fps_override)
    elif curr > 0 and rate_elapsed > 0.05:
        fps = curr / rate_elapsed
    else:
        fps = 0.0

    if percent_override is not None:
        pct = max(0.0, min(100.0, float(percent_override)))
    else:
        pct = max(0.0, min(100.0, (curr / float(total)) * 100.0))

    eta_sec: Optional[float] = None
    if pct >= 100.0 or curr >= total:
        eta_sec = 0.0
    elif fps > 0.05:
        eta_sec = max(0.0, (total - curr) / fps)

    speed_x: Optional[float] = None
    if source_fps is not None and source_fps > 0.0 and fps > 0.0:
        speed_x = round(fps / float(source_fps), 2)

    payload: Dict[str, Any] = {
        "stage": stage,
        "percent": round(pct, 1),
        "current_frame": curr,
        "total_frames": total,
        "fps": round(fps, 1),
        "elapsed_sec": round(elapsed, 1),
        "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
    }
    if speed_x is not None:
        payload["speed_x"] = speed_x
    if source_fps is not None and source_fps > 0.0:
        payload["source_fps"] = round(float(source_fps), 3)
    return payload
