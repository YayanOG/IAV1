"""Executable resolution prioritizing local ``bin/`` before system ``PATH``."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_BIN_DIR = PROJECT_ROOT / "bin"


def resolve_executable(
    name: str,
    bin_dir: Optional[Path] = None,
    required: bool = False,
) -> Optional[Path]:
    """Find executable ``name`` checking local ``bin/`` first, then ``PATH``."""
    search_dir = bin_dir or DEFAULT_BIN_DIR
    candidates = [name]
    if sys.platform == "win32" and not name.lower().endswith(".exe"):
        candidates.insert(0, f"{name}.exe")

    for cand in candidates:
        local = search_dir / cand
        if local.is_file():
            return local.resolve()

    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return Path(found).resolve()

    if required:
        raise FileNotFoundError(
            f"Required binary '{name}' not found in '{search_dir}' or system PATH. "
            f"Run 'python scripts/setup_bins.py' to install portable binaries."
        )
    return None


def resolve_toolchain(bin_dir: Optional[Path] = None) -> Dict[str, Optional[Path]]:
    """Resolve all IAV1 toolchain binaries into a name -> Path mapping."""
    return {
        "svt_av1": resolve_executable("SvtAv1EncApp", bin_dir=bin_dir),
        "ffmpeg": resolve_executable("ffmpeg", bin_dir=bin_dir),
        "ffprobe": resolve_executable("ffprobe", bin_dir=bin_dir),
        "dovi_tool": resolve_executable("dovi_tool", bin_dir=bin_dir),
        "hdr10plus_tool": resolve_executable("hdr10plus_tool", bin_dir=bin_dir),
        "ssimulacra2": resolve_executable("ssimulacra2", bin_dir=bin_dir),
    }
