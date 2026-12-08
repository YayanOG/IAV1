"""Typed profile loader for IAV1 encoding modes (``vod`` and ``live``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROFILES_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class EncoderProfileConfig:
    """Encoder parameters specified by a profile."""

    preset: int
    crf: Optional[int]
    rc_mode: int
    target_bitrate_kbps: Optional[int]
    max_bitrate_kbps: Optional[int]
    lookahead: int
    keyint: int
    enable_qm: int
    qm_min: int
    qm_max: int
    tune: int
    psy_rd: float
    variance_boost_strength: int
    variance_boost_curve: int
    sharpness: int
    tf_strength: int
    noise_norm_strength: int
    luminance_qp_bias: int
    aq_mode: int
    undershoot_pct: Optional[int] = None
    overshoot_pct: Optional[int] = None


@dataclass(frozen=True)
class AnalyzerProfileConfig:
    """Perceptual GPU/CPU analyzer parameters specified by a profile."""

    block_size: int
    min_delta_qp: int
    max_delta_qp: int
    dark_shadow_boost: float
    gradient_protection: float
    fine_edge_protection: float
    text_ui_protection: float
    flat_bg_compression: float
    high_motion_compression: float
    fast_path: bool
    frame_budget_ms: float
    analyzer_mode: str = "auto"


@dataclass(frozen=True)
class EncodingProfile:
    """Complete IAV1 encoding profile combining encoder and analyzer tuning."""

    name: str
    description: str
    encoder: EncoderProfileConfig
    analyzer: AnalyzerProfileConfig


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> List[str]:
    """Return available built-in profile names."""
    return sorted(p.stem for p in profiles_dir.glob("*.yaml"))


def _parse_profile_dict(raw: Dict[str, Any]) -> EncodingProfile:
    enc_raw = raw.get("encoder") or {}
    ana_raw = raw.get("analyzer") or {}

    enc = EncoderProfileConfig(
        preset=int(enc_raw.get("preset", 6)),
        crf=int(enc_raw["crf"]) if enc_raw.get("crf") is not None else None,
        rc_mode=int(enc_raw.get("rc_mode", 0)),
        target_bitrate_kbps=(
            int(enc_raw["target_bitrate_kbps"])
            if enc_raw.get("target_bitrate_kbps") is not None
            else None
        ),
        max_bitrate_kbps=(
            int(enc_raw["max_bitrate_kbps"])
            if enc_raw.get("max_bitrate_kbps") is not None
            else None
        ),
        lookahead=int(enc_raw.get("lookahead", 40)),
        keyint=int(enc_raw.get("keyint", 240)),
        enable_qm=int(enc_raw.get("enable_qm", 1)),
        qm_min=int(enc_raw.get("qm_min", 4)),
        qm_max=int(enc_raw.get("qm_max", 15)),
        tune=int(enc_raw.get("tune", 3)),
        psy_rd=float(enc_raw.get("psy_rd", 1.0)),
        variance_boost_strength=int(enc_raw.get("variance_boost_strength", 2)),
        variance_boost_curve=int(enc_raw.get("variance_boost_curve", 0)),
        sharpness=int(enc_raw.get("sharpness", 1)),
        tf_strength=int(enc_raw.get("tf_strength", 1)),
        noise_norm_strength=int(enc_raw.get("noise_norm_strength", 1)),
        luminance_qp_bias=int(enc_raw.get("luminance_qp_bias", 0)),
        aq_mode=int(enc_raw.get("aq_mode", 2)),
        undershoot_pct=(
            int(enc_raw["undershoot_pct"])
            if enc_raw.get("undershoot_pct") is not None
            else None
        ),
        overshoot_pct=(
            int(enc_raw["overshoot_pct"])
            if enc_raw.get("overshoot_pct") is not None
            else None
        ),
    )

    ana = AnalyzerProfileConfig(
        block_size=int(ana_raw.get("block_size", 64)),
        min_delta_qp=int(ana_raw.get("min_delta_qp", -8)),
        max_delta_qp=int(ana_raw.get("max_delta_qp", 8)),
        dark_shadow_boost=float(ana_raw.get("dark_shadow_boost", 5.0)),
        gradient_protection=float(ana_raw.get("gradient_protection", 4.5)),
        fine_edge_protection=float(ana_raw.get("fine_edge_protection", 4.0)),
        text_ui_protection=float(ana_raw.get("text_ui_protection", 5.5)),
        flat_bg_compression=float(ana_raw.get("flat_bg_compression", 4.5)),
        high_motion_compression=float(ana_raw.get("high_motion_compression", 3.0)),
        fast_path=bool(ana_raw.get("fast_path", False)),
        frame_budget_ms=float(ana_raw.get("frame_budget_ms", 15.0)),
        analyzer_mode=str(ana_raw.get("analyzer_mode", "auto")),
    )

    return EncodingProfile(
        name=str(raw.get("name", "custom")),
        description=str(raw.get("description", "")),
        encoder=enc,
        analyzer=ana,
    )


def load_profile(name_or_path: str | Path, profiles_dir: Path = PROFILES_DIR) -> EncodingProfile:
    """Load an ``EncodingProfile`` by mode name (``vod``/``live``) or YAML path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        profile_path = candidate
    else:
        profile_path = profiles_dir / f"{str(name_or_path).lower()}.yaml"
        if not profile_path.is_file():
            available = ", ".join(list_profiles(profiles_dir))
            raise FileNotFoundError(
                f"Unknown profile '{name_or_path}'. Available built-in profiles: {available}"
            )

    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Profile YAML must be a mapping: {profile_path}")
    return _parse_profile_dict(raw)
