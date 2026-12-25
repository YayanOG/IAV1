"""SVT-AV1 / SVT-AV1-PSY encoder interface, capability detection, ROI map writing, and muxing.

Uses PEP 562 lazy attribute loading so lightweight submodules (such as
``src.encoder.progress``) can be imported without triggering heavy ``numpy``,
``yaml``, or ``torch`` imports at Studio startup.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

__all__ = [
    "EncodeOverrides",
    "EncodeResult",
    "EncoderCapabilities",
    "build_ffmpeg_decode_y4m_command",
    "build_ffmpeg_mux_command",
    "build_libaom_12bit_command",
    "build_svt_av1_command",
    "detect_encoder_capabilities",
    "encode_video",
    "expected_roi_grid_shape",
    "format_roi_line",
    "parse_svt_help_output",
    "resolve_executable",
    "resolve_toolchain",
    "write_roi_map_file",
]

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "resolve_executable": (".binary_resolver", "resolve_executable"),
    "resolve_toolchain": (".binary_resolver", "resolve_toolchain"),
    "EncoderCapabilities": (".capabilities", "EncoderCapabilities"),
    "detect_encoder_capabilities": (".capabilities", "detect_encoder_capabilities"),
    "parse_svt_help_output": (".capabilities", "parse_svt_help_output"),
    "EncodeResult": (".pipeline", "EncodeResult"),
    "encode_video": (".pipeline", "encode_video"),
    "AV1_MAX_SEGMENTS": (".roi_writer", "AV1_MAX_SEGMENTS"),
    "expected_roi_grid_shape": (".roi_writer", "expected_roi_grid_shape"),
    "format_roi_line": (".roi_writer", "format_roi_line"),
    "quantize_to_av1_segments": (".roi_writer", "quantize_to_av1_segments"),
    "write_roi_map_file": (".roi_writer", "write_roi_map_file"),
    "EncodeOverrides": (".svt_av1", "EncodeOverrides"),
    "build_ffmpeg_decode_y4m_command": (".svt_av1", "build_ffmpeg_decode_y4m_command"),
    "build_ffmpeg_mux_command": (".svt_av1", "build_ffmpeg_mux_command"),
    "build_libaom_12bit_command": (".svt_av1", "build_libaom_12bit_command"),
    "build_svt_av1_command": (".svt_av1", "build_svt_av1_command"),
    "build_progress_payload": (".progress", "build_progress_payload"),
    "iter_unbuffered_lines": (".progress", "iter_unbuffered_lines"),
    "parse_ffmpeg_progress_line": (".progress", "parse_ffmpeg_progress_line"),
    "parse_svt_progress_line": (".progress", "parse_svt_progress_line"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
