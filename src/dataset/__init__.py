"""Synthetic 10-bit lossless torture dataset generator and surgical sample fetcher."""

from .auto_dataset import (
    DEFAULT_CUSTOM_DIR,
    DEFAULT_SYNTHETIC_DIR,
    OPEN_MASTER_CATALOG,
    SyntheticClipReport,
    fetch_sample_slice,
    generate_synthetic_clip,
    generate_synthetic_suite,
    list_custom_samples,
)

__all__ = [
    "DEFAULT_CUSTOM_DIR",
    "DEFAULT_SYNTHETIC_DIR",
    "OPEN_MASTER_CATALOG",
    "SyntheticClipReport",
    "fetch_sample_slice",
    "generate_synthetic_clip",
    "generate_synthetic_suite",
    "list_custom_samples",
]
