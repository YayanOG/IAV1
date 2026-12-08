"""Colorimetry, bit-depth management, HDR10/HLG/HDR10+/Dolby Vision inspection and handling."""

from .hdr_metadata import (
    DolbyVisionExtractResult,
    HDR10PlusExtractResult,
    extract_dolby_vision_rpu,
    extract_hdr10plus_json,
)
from .inspector import (
    ColorInfo,
    ContentLightLevel,
    DolbyVisionInfo,
    HDRFormat,
    MasteringDisplayInfo,
    VideoStreamInfo,
    inspect_media,
    parse_ffprobe_payload,
)
from .pixel_format import (
    PixelPipelinePlan,
    plan_pixel_pipeline,
)

__all__ = [
    "ColorInfo",
    "ContentLightLevel",
    "DolbyVisionExtractResult",
    "DolbyVisionInfo",
    "HDR10PlusExtractResult",
    "HDRFormat",
    "MasteringDisplayInfo",
    "PixelPipelinePlan",
    "VideoStreamInfo",
    "extract_dolby_vision_rpu",
    "extract_hdr10plus_json",
    "inspect_media",
    "parse_ffprobe_payload",
    "plan_pixel_pipeline",
]
