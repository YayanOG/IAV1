"""SVT-AV1 / SVT-AV1-PSY encoder interface, capability detection, ROI map writing, and muxing."""

from .binary_resolver import resolve_executable, resolve_toolchain
from .capabilities import EncoderCapabilities, detect_encoder_capabilities, parse_svt_help_output
from .pipeline import EncodeResult, encode_video
from .roi_writer import (
    AV1_MAX_SEGMENTS,
    expected_roi_grid_shape,
    format_roi_line,
    quantize_to_av1_segments,
    write_roi_map_file,
)
from .svt_av1 import (
    EncodeOverrides,
    build_ffmpeg_decode_y4m_command,
    build_ffmpeg_mux_command,
    build_libaom_12bit_command,
    build_svt_av1_command,
)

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
