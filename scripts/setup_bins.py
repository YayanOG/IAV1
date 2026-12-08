"""Portable Windows x64 binary downloader and extractor for IAV1.

Downloads and installs portable executables into ``bin/`` using only the Python
standard library so it can run before virtual environment installation:
- ``SvtAv1EncApp.exe`` (prioritizes SVT-AV1-PSY-EX, falls back to official SVT-AV1)
- ``ffmpeg.exe`` and ``ffprobe.exe`` (full build with ``libvmaf`` and ``libaom``)
- ``dovi_tool.exe`` (Dolby Vision RPU extraction/inspection)
- ``hdr10plus_tool.exe`` (HDR10+ dynamic metadata extraction)
- ``ssimulacra2.exe`` (optional perceptual metric CLI; non-blocking)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = PROJECT_ROOT / "bin"

USER_AGENT = "IAV1-SetupBins/0.1 (Windows x64)"
DEFAULT_TIMEOUT_SECONDS = 45
MAX_RETRIES_PER_URL = 2


@dataclass
class BinarySpec:
    """Download specification for one portable tool bundle."""

    name: str
    expected_exes: Tuple[str, ...]
    candidate_urls: Tuple[str, ...]
    github_api_repos: Tuple[Tuple[str, str], ...] = ()
    optional: bool = False
    rename_map: Dict[str, str] = field(default_factory=dict)


@dataclass
class DownloadResult:
    """Outcome record for a single binary bundle installation."""

    name: str
    installed: bool
    optional: bool
    source_url: Optional[str] = None
    installed_paths: List[str] = field(default_factory=list)
    failed_urls: List[str] = field(default_factory=list)
    notes: str = ""


BINARY_SPECS: Tuple[BinarySpec, ...] = (
    BinarySpec(
        name="SVT-AV1-PSY",
        expected_exes=("SvtAv1EncApp.exe",),
        github_api_repos=(
            ("BlueSwordM/svt-av1-psyex", "windows"),
        ),
        candidate_urls=(
            "https://github.com/BlueSwordM/svt-av1-psyex/releases/download/v3.0.2-B/windows_svt-av1-psyex-v3.0.2B_x86-64-v3.zip",
            "https://github.com/Akatmks/SVT-AV1-Builds/releases/download/pgo-build-2026-10-27-e3d6340/Windows_x86-64_x86-64-v3%2Bznver2.tar.xz",
        ),
        optional=False,
    ),
    BinarySpec(
        name="FFmpeg Full (libvmaf + libaom)",
        expected_exes=("ffmpeg.exe", "ffprobe.exe"),
        github_api_repos=(
            ("GyanD/codexffmpeg", "full_build.zip"),
        ),
        candidate_urls=(
            "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-full_build.zip",
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        ),
        optional=False,
    ),
    BinarySpec(
        name="dovi_tool",
        expected_exes=("dovi_tool.exe",),
        github_api_repos=(
            ("quietvoid/dovi_tool", "x86_64-pc-windows-msvc.zip"),
        ),
        candidate_urls=(
            "https://github.com/quietvoid/dovi_tool/releases/download/2.3.4/dovi_tool-2.3.4-x86_64-pc-windows-msvc.zip",
        ),
        optional=False,
    ),
    BinarySpec(
        name="hdr10plus_tool",
        expected_exes=("hdr10plus_tool.exe",),
        github_api_repos=(
            ("quietvoid/hdr10plus_tool", "x86_64-pc-windows-msvc.zip"),
        ),
        candidate_urls=(
            "https://github.com/quietvoid/hdr10plus_tool/releases/download/1.7.2/hdr10plus_tool-1.7.2-x86_64-pc-windows-msvc.zip",
        ),
        optional=False,
    ),
    BinarySpec(
        name="ssimulacra2 (optional)",
        expected_exes=("ssimulacra2.exe",),
        github_api_repos=(),
        candidate_urls=(
            "https://github.com/BuyMyMojo/another_ssimulacra2_cli/releases/download/0.1.3/windows-x64.7z",
        ),
        optional=True,
        rename_map={"ssimulacra2_rs.exe": "ssimulacra2.exe", "another_ssimulacra2_cli.exe": "ssimulacra2.exe"},
    ),
)


def _github_headers() -> Dict[str, str]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github+json",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def resolve_latest_github_asset(
    repo: str,
    name_substring: str,
    timeout: int = 15,
) -> Optional[str]:
    """Query GitHub Releases API for the latest asset matching ``name_substring``.

    Returns ``None`` on any network or rate-limit failure so static fallback URLs
    can still proceed without blocking.
    """
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(api_url, headers=_github_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for asset in payload.get("assets", []):
            asset_name = str(asset.get("name", ""))
            lower_name = asset_name.lower()
            if name_substring.lower() in lower_name and not lower_name.endswith(".sha256"):
                if "arm64" in lower_name or "aarch64" in lower_name:
                    continue
                if "shared" in lower_name and "full_build" in name_substring.lower():
                    continue
                return str(asset["browser_download_url"])
    except Exception:
        return None
    return None


def download_with_retries(
    url: str,
    destination: Path,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = MAX_RETRIES_PER_URL,
) -> Tuple[bool, str]:
    """Download ``url`` to ``destination`` with strict retry and timeout limits."""
    last_error = ""
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            print(f"  [download attempt {attempt}/{max_retries}] {url}")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                downloaded = 0
                with destination.open("wb") as out_f:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
            if total_bytes > 0 and downloaded < total_bytes:
                raise IOError(f"Incomplete download: {downloaded}/{total_bytes} bytes")
            size_mb = downloaded / (1024 * 1024)
            print(f"  [ok] downloaded {size_mb:.2f} MiB")
            return True, ""
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            last_error = str(exc)
            print(f"  [warn] attempt {attempt} failed: {last_error}")
            if destination.exists():
                destination.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(1.5)
    return False, last_error


def extract_archive(archive_path: Path, extract_dir: Path) -> Tuple[bool, str]:
    """Extract ``.zip``, ``.tar.*``, or ``.7z`` archives into ``extract_dir``."""
    lower = archive_path.name.lower()
    try:
        if lower.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(extract_dir)
            return True, ""
        if lower.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar.bz2", ".tar")):
            with tarfile.open(archive_path, "r:*") as tf:
                tf.extractall(extract_dir)
            return True, ""
        if lower.endswith(".7z"):
            seven_zip = shutil.which("7z") or shutil.which("7za")
            if seven_zip:
                proc = subprocess.run(
                    [seven_zip, "x", "-y", f"-o{extract_dir}", str(archive_path)],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if proc.returncode == 0:
                    return True, ""
            tar_exe = shutil.which("tar")
            if tar_exe:
                proc = subprocess.run(
                    [tar_exe, "-xf", str(archive_path), "-C", str(extract_dir)],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if proc.returncode == 0:
                    return True, ""
            return False, "No .7z extractor (7z or bsdtar) available"
        if lower.endswith(".exe"):
            shutil.copy2(archive_path, extract_dir / archive_path.name)
            return True, ""
        return False, f"Unsupported archive format: {archive_path.name}"
    except Exception as exc:
        return False, str(exc)


def collect_executables(
    extract_dir: Path,
    bin_dir: Path,
    spec: BinarySpec,
) -> List[Path]:
    """Locate expected ``.exe`` binaries (and companion ``.dll`` files) and copy to ``bin_dir``."""
    installed: List[Path] = []
    expected_lower = {exe.lower(): exe for exe in spec.expected_exes}
    rename_lower = {src.lower(): dst for src, dst in spec.rename_map.items()}

    all_files = [p for p in extract_dir.rglob("*") if p.is_file()]
    for file_path in all_files:
        fname_lower = file_path.name.lower()
        target_name: Optional[str] = None
        if fname_lower in expected_lower:
            target_name = expected_lower[fname_lower]
        elif fname_lower in rename_lower:
            target_name = rename_lower[fname_lower]
        elif spec.optional and fname_lower.endswith(".exe") and "ssimulacra" in fname_lower:
            target_name = spec.expected_exes[0]

        if target_name:
            dest = bin_dir / target_name
            shutil.copy2(file_path, dest)
            installed.append(dest)
            # Copy adjacent runtime DLLs if any (e.g., dovi/svt shared libs)
            for dll in file_path.parent.glob("*.dll"):
                shutil.copy2(dll, bin_dir / dll.name)

    # Fallback: if a single-executable spec (e.g. another_ssimulacra2_cli) wasn't
    # matched by exact name or rename_map, pick the extracted .exe recursively.
    if not installed and len(spec.expected_exes) == 1:
        exe_candidates = [p for p in all_files if p.suffix.lower() == ".exe"]
        if exe_candidates:
            chosen = exe_candidates[0]
            dest = bin_dir / spec.expected_exes[0]
            shutil.copy2(chosen, dest)
            installed.append(dest)
            for dll in chosen.parent.glob("*.dll"):
                shutil.copy2(dll, bin_dir / dll.name)

    return installed


def install_binary_spec(
    spec: BinarySpec,
    bin_dir: Path,
    force: bool = False,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> DownloadResult:
    """Install a single ``BinarySpec`` into ``bin_dir``."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    existing = [bin_dir / exe for exe in spec.expected_exes if (bin_dir / exe).exists()]
    if not force and len(existing) == len(spec.expected_exes):
        print(f"[skip] {spec.name}: already present in {bin_dir}")
        return DownloadResult(
            name=spec.name,
            installed=True,
            optional=spec.optional,
            source_url="cached-local",
            installed_paths=[str(p) for p in existing],
            notes="Already installed in bin/",
        )

    print(f"\n=== Installing {spec.name} ===")
    urls: List[str] = []
    for repo, substr in spec.github_api_repos:
        resolved = resolve_latest_github_asset(repo, substr)
        if resolved and resolved not in urls:
            urls.append(resolved)
    for static_url in spec.candidate_urls:
        if static_url not in urls:
            urls.append(static_url)

    failed_urls: List[str] = []
    last_note = ""

    for url in urls:
        with tempfile.TemporaryDirectory(prefix="iav1_dl_") as tmp_str:
            tmp_dir = Path(tmp_str)
            filename = url.split("/")[-1].split("?")[0] or "download.bin"
            archive_path = tmp_dir / filename
            ok, err = download_with_retries(url, archive_path, timeout=timeout)
            if not ok:
                failed_urls.append(url)
                last_note = err
                continue

            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            ext_ok, ext_err = extract_archive(archive_path, extract_dir)
            if not ext_ok:
                failed_urls.append(url)
                last_note = f"Extraction failed: {ext_err}"
                print(f"  [warn] {last_note}")
                continue

            installed = collect_executables(extract_dir, bin_dir, spec)
            if len(installed) >= len(spec.expected_exes):
                print(f"  [installed] {', '.join(p.name for p in installed)}")
                return DownloadResult(
                    name=spec.name,
                    installed=True,
                    optional=spec.optional,
                    source_url=url,
                    installed_paths=[str(p) for p in installed],
                    failed_urls=failed_urls,
                    notes="Installed successfully",
                )

            failed_urls.append(url)
            last_note = f"Expected {spec.expected_exes} not found in archive {filename}"
            print(f"  [warn] {last_note}")

    return DownloadResult(
        name=spec.name,
        installed=False,
        optional=spec.optional,
        source_url=None,
        installed_paths=[],
        failed_urls=failed_urls,
        notes=last_note or "All candidate URLs failed",
    )


def run_setup(
    bin_dir: Path = BIN_DIR,
    force: bool = False,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    only: Optional[Sequence[str]] = None,
) -> List[DownloadResult]:
    """Run portable binary installation for all configured specifications."""
    results: List[DownloadResult] = []
    filter_set = {item.lower() for item in only} if only else None

    for spec in BINARY_SPECS:
        if filter_set and spec.name.lower() not in filter_set and not any(
            exe.lower().replace(".exe", "") in filter_set for exe in spec.expected_exes
        ):
            continue
        results.append(install_binary_spec(spec, bin_dir=bin_dir, force=force, timeout=timeout))

    report_path = bin_dir / "setup_report.json"
    bin_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps([asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )

    print("\n================ IAV1 BINARY SETUP SUMMARY ================")
    for res in results:
        status = "OK" if res.installed else ("OPTIONAL-MISSING" if res.optional else "FAILED")
        print(f" - {res.name:<34} [{status}] {res.source_url or res.notes}")
        if res.failed_urls and not res.installed:
            for failed in res.failed_urls:
                print(f"     failed URL: {failed}")
    print(f"Report written to: {report_path}")
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for ``scripts/setup_bins.py``."""
    parser = argparse.ArgumentParser(
        description="Download portable Windows x64 binaries for IAV1 into bin/."
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing binaries.")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Per-request HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Install only specific tool names (e.g., SvtAv1EncApp dovi_tool).",
    )
    args = parser.parse_args(argv)
    results = run_setup(force=args.force, timeout=args.timeout, only=args.only)
    required_failures = [r for r in results if not r.installed and not r.optional]
    return 1 if required_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
