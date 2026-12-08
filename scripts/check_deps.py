"""Dependency and portable binary verification utility for IAV1.

Checks ``bin/`` first and then ``PATH`` for all required and optional binaries,
verifies ``ffmpeg`` codec/filter capabilities (``libvmaf``, ``libaom``), inspects
``SvtAv1EncApp`` psychovisual flags, and checks Python/GPU availability.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = PROJECT_ROOT / "bin"


def resolve_binary(name: str, bin_dir: Path = BIN_DIR) -> Optional[Path]:
    """Resolve an executable checking ``bin/`` before system ``PATH``."""
    candidates = [name]
    if sys.platform == "win32" and not name.lower().endswith(".exe"):
        candidates.insert(0, f"{name}.exe")

    for cand in candidates:
        local = bin_dir / cand
        if local.is_file():
            return local

    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return Path(found)
    return None


def _run_probe(cmd: List[str], timeout: int = 15) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()
    except Exception as exc:
        return -1, str(exc)


def inspect_dependencies(bin_dir: Path = BIN_DIR) -> Dict[str, object]:
    """Collect full diagnostic status for binaries, codecs, and Python runtime."""
    tools = [
        ("SvtAv1EncApp", False, ["--version"]),
        ("ffmpeg", False, ["-version"]),
        ("ffprobe", False, ["-version"]),
        ("dovi_tool", False, ["--version"]),
        ("hdr10plus_tool", False, ["--version"]),
        ("ssimulacra2", True, ["--help"]),
    ]

    bin_status: Dict[str, Dict[str, object]] = {}
    for tool_name, optional, version_args in tools:
        path = resolve_binary(tool_name, bin_dir=bin_dir)
        info: Dict[str, object] = {
            "found": path is not None,
            "optional": optional,
            "path": str(path) if path else None,
            "in_local_bin": bool(path and path.resolve().parent == bin_dir.resolve()),
            "version": None,
        }
        if path:
            rc, out = _run_probe([str(path), *version_args])
            first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
            info["version"] = first_line[:180]
            info["probe_rc"] = rc

            if tool_name == "ffmpeg":
                _, enc_out = _run_probe([str(path), "-encoders"])
                _, flt_out = _run_probe([str(path), "-filters"])
                info["has_libaom"] = "libaom-av1" in enc_out
                info["has_libvmaf"] = "libvmaf" in flt_out
            elif tool_name == "SvtAv1EncApp":
                _, help_out = _run_probe([str(path), "--help"])
                psy_flags = [
                    flag
                    for flag in (
                        "--roi-map-file",
                        "--dolby-vision-rpu",
                        "--hdr10plus-json",
                        "--variance-boost-strength",
                        "--psy-rd",
                        "--sharpness",
                        "--enable-qm",
                        "--tune",
                    )
                    if flag in help_out
                ]
                info["supported_flags"] = psy_flags
                info["is_psy_build"] = (
                    "PSY" in first_line.upper()
                    or "--psy-rd" in psy_flags
                    or "--variance-boost-strength" in psy_flags
                )
        bin_status[tool_name] = info

    python_pkgs: Dict[str, Optional[str]] = {}
    for pkg in ("numpy", "scipy", "yaml", "pytest", "requests", "torch"):
        try:
            mod = __import__(pkg)
            python_pkgs[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            python_pkgs[pkg] = None

    cuda_info: Dict[str, object] = {"available": False, "device": None}
    if python_pkgs.get("torch"):
        try:
            import torch  # type: ignore[import-not-found]

            cuda_info["available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                cuda_info["device"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            cuda_info["error"] = str(exc)

    return {
        "python": sys.version.split()[0],
        "bin_dir": str(bin_dir),
        "binaries": bin_status,
        "python_packages": python_pkgs,
        "cuda": cuda_info,
    }


def main() -> int:
    """Print human-readable or JSON dependency report."""
    as_json = "--json" in sys.argv[1:]
    report = inspect_dependencies()
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"IAV1 Dependency Check (Python {report['python']})")
        print("-" * 64)
        binaries = report["binaries"]
        assert isinstance(binaries, dict)
        for name, info in binaries.items():
            assert isinstance(info, dict)
            tag = "OK" if info["found"] else ("OPT" if info["optional"] else "MISSING")
            loc = "bin/" if info["in_local_bin"] else ("PATH" if info["found"] else "-")
            print(f"[{tag:7}] {name:<16} ({loc:4}) {info.get('version') or 'not found'}")
            if name == "ffmpeg" and info["found"]:
                print(
                    f"          libaom-av1={info.get('has_libaom')}  libvmaf={info.get('has_libvmaf')}"
                )
            if name == "SvtAv1EncApp" and info["found"]:
                print(
                    f"          psy_build={info.get('is_psy_build')}  flags={info.get('supported_flags')}"
                )
        print("-" * 64)
        print(f"Packages: {report['python_packages']}")
        print(f"CUDA:     {report['cuda']}")

    binaries = report["binaries"]
    assert isinstance(binaries, dict)
    missing_req = [
        name
        for name, info in binaries.items()
        if isinstance(info, dict) and not info["optional"] and not info["found"]
    ]
    return 1 if missing_req else 0


if __name__ == "__main__":
    raise SystemExit(main())
