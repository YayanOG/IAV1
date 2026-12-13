"""Dynamic CLI capability detection for ``SvtAv1EncApp`` (SVT-AV1-PSY & mainline)."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Tuple

_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_CAPABILITIES_CACHE: Dict[Tuple[str, int, int], "EncoderCapabilities"] = {}


@dataclass(frozen=True)
class EncoderCapabilities:
    """Detected feature flags supported by the installed ``SvtAv1EncApp`` binary."""

    version_banner: str = ""
    flags: FrozenSet[str] = field(default_factory=frozenset)
    max_tune: int = 2
    is_psy_build: bool = False

    def supports(self, flag: str) -> bool:
        """Return True if ``flag`` (e.g. ``--psy-rd``) is supported by this binary."""
        normalized = flag if flag.startswith("--") else f"--{flag}"
        return normalized in self.flags

    def supports_tune(self, tune_value: int) -> bool:
        """Return True if ``--tune <tune_value>`` is supported."""
        return self.supports("--tune") and 0 <= tune_value <= self.max_tune


def parse_svt_help_output(help_text: str, version_text: str = "") -> EncoderCapabilities:
    """Parse ``SvtAv1EncApp --help`` text into an ``EncoderCapabilities`` object."""
    found_flags = set(re.findall(r"(?<![A-Za-z0-9-])(--[a-z0-9][a-z0-9-]*)", help_text))

    # Determine max supported --tune value (PSY supports 3 = Subjective SSIM, 4 = Still Picture)
    max_tune = 2
    tune_match = re.search(r"--tune\b[^\n]*\[0-(\d+)\]", help_text)
    if tune_match:
        max_tune = int(tune_match.group(1))
    elif "Subjective SSIM" in help_text or "3 = Subjective" in help_text:
        max_tune = 3

    banner_line = next((ln.strip() for ln in version_text.splitlines() if ln.strip()), "")
    is_psy = (
        "PSY" in banner_line.upper()
        or "[PSY]" in help_text
        or "--psy-rd" in found_flags
        or "--variance-boost-strength" in found_flags
    )

    return EncoderCapabilities(
        version_banner=banner_line,
        flags=frozenset(found_flags),
        max_tune=max_tune,
        is_psy_build=is_psy,
    )


def detect_encoder_capabilities(svt_binary: Path | str) -> EncoderCapabilities:
    """Run ``SvtAv1EncApp --version`` and ``--help`` to inspect supported flags dynamically.

    Results are cached in-process by ``(resolved_path, mtime_ns, size)`` to avoid
    spawning two extra probe subprocesses on repeated encodes.
    """
    bin_path = Path(svt_binary)
    cache_key: Tuple[str, int, int] | None = None
    try:
        st = bin_path.stat()
        cache_key = (str(bin_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
        cached = _CAPABILITIES_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except OSError:
        cache_key = None

    ver_proc = subprocess.run(
        [str(svt_binary), "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        creationflags=_NO_WINDOW_FLAGS,
    )
    help_proc = subprocess.run(
        [str(svt_binary), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        creationflags=_NO_WINDOW_FLAGS,
    )
    version_text = (ver_proc.stdout + "\n" + ver_proc.stderr).strip()
    help_text = (help_proc.stdout + "\n" + help_proc.stderr).strip()
    caps = parse_svt_help_output(help_text=help_text, version_text=version_text)
    if cache_key is not None:
        _CAPABILITIES_CACHE[cache_key] = caps
    return caps
