"""Bit-depth, dithering, and pixel format pipeline planner for IAV1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .inspector import ColorInfo


@dataclass(frozen=True)
class PixelPipelinePlan:
    """Resolved internal/output pixel format and encoder routing plan."""

    target_bit_depth: int
    target_pix_fmt: str
    encoder_backend: str  # "svt-av1" or "libaom-av1"
    ffmpeg_vf_chain: List[str] = field(default_factory=list)
    ffmpeg_sws_flags: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


def plan_pixel_pipeline(
    color_info: ColorInfo,
    requested_bit_depth: int = 10,
    archival_12bit: bool = False,
) -> PixelPipelinePlan:
    """Plan the internal pixel format, dithering, and encoder backend.

    Rules:
    - Default pipeline is strictly 10-bit (``yuv420p10le``), even for 8-bit
      inputs, to eliminate precision loss and banding in gradients/shadows.
    - Explicit ``requested_bit_depth=8`` outputs ``yuv420p``.
    - 12-bit inputs routed to SVT-AV1 are dithered to 10-bit using high-precision
      error diffusion (``sws_dither=ed`` + ``accurate_rnd+full_chroma_int``).
    - ``archival_12bit=True`` routes to FFmpeg ``libaom-av1`` at ``yuv420p12le``
      and emits a clear hardware compatibility warning.
    """
    warnings: List[str] = []

    if archival_12bit:
        warnings.append(
            "Archival 12-bit mode enabled (libaom-av1, yuv420p12le). "
            "Warning: 12-bit AV1 is NOT supported by most consumer hardware decoders "
            "(GPUs, TVs, mobile SoCs) and requires software decoding (dav1d)."
        )
        return PixelPipelinePlan(
            target_bit_depth=12,
            target_pix_fmt="yuv420p12le",
            encoder_backend="libaom-av1",
            ffmpeg_vf_chain=["format=yuv420p12le"],
            ffmpeg_sws_flags="accurate_rnd+full_chroma_int",
            warnings=warnings,
        )

    if requested_bit_depth not in (8, 10):
        raise ValueError(
            f"Unsupported --bit-depth {requested_bit_depth}. Choose 8 or 10 (or use --archival-12bit)."
        )

    if requested_bit_depth == 8:
        if color_info.is_hdr:
            warnings.append(
                "8-bit output requested for HDR content; banding risk is elevated. "
                "10-bit output is strongly recommended for HDR10/HLG."
            )
        sws = "accurate_rnd+full_chroma_int" if color_info.bit_depth > 8 else None
        vf = ["scale=flags=accurate_rnd+full_chroma_int:sws_dither=ed,format=yuv420p"] if color_info.bit_depth > 8 else ["format=yuv420p"]
        return PixelPipelinePlan(
            target_bit_depth=8,
            target_pix_fmt="yuv420p",
            encoder_backend="svt-av1",
            ffmpeg_vf_chain=vf,
            ffmpeg_sws_flags=sws,
            warnings=warnings,
        )

    # Default 10-bit strict internal pipeline
    if color_info.bit_depth >= 12:
        warnings.append(
            "12-bit source down-converted to 10-bit (yuv420p10le) with error-diffusion "
            "dithering for SVT-AV1 compatibility."
        )
        return PixelPipelinePlan(
            target_bit_depth=10,
            target_pix_fmt="yuv420p10le",
            encoder_backend="svt-av1",
            ffmpeg_vf_chain=["scale=flags=accurate_rnd+full_chroma_int:sws_dither=ed,format=yuv420p10le"],
            ffmpeg_sws_flags="accurate_rnd+full_chroma_int",
            warnings=warnings,
        )

    return PixelPipelinePlan(
        target_bit_depth=10,
        target_pix_fmt="yuv420p10le",
        encoder_backend="svt-av1",
        ffmpeg_vf_chain=["format=yuv420p10le"],
        ffmpeg_sws_flags=None,
        warnings=warnings,
    )
