"""Model versioning, atomic snapshot packaging, and GitHub Releases helper for IAV1.

Author: YayanOG
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "models_manifest.json"
DEFAULT_RELEASES_DIR = PROJECT_ROOT / "models" / "releases"
DEFAULT_ACTIVE_MODEL_PATH = PROJECT_ROOT / "models" / "iav1_perceptual_v02.onnx"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "last_checkpoint.pt"
GITHUB_REPO = "YayanOG/IAV1"

_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+){1,3}(?:-[A-Za-z0-9._-]+)?$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def normalize_version(version: str) -> str:
    """Normalize a semantic-style version string to start with 'v' (e.g. 'v0.2')."""
    raw = str(version or "").strip()
    if not raw:
        raise ValueError("La versión es obligatoria (ej. v0.2, v0.3, v1.0).")
    if not _VERSION_RE.match(raw):
        raise ValueError(
            f"Versión inválida: '{raw}'. Usa formato tipo v0.2, v0.3 o v1.0."
        )
    return raw if raw.startswith("v") else f"v{raw}"


def slugify_codename(codename: str) -> str:
    """Convert a codename like 'Prism' or 'Lumen Pro' to a clean lowercase slug."""
    raw = str(codename or "").strip().lower()
    slug = _SLUG_RE.sub("-", raw).strip("-")
    if not slug:
        raise ValueError("El nombre clave (codename) es obligatorio (ej. Prism, Lumen, Apex).")
    return slug


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest in streaming read-only mode."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_training_metrics_readonly(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
) -> Dict[str, Any]:
    """Safely read training metrics (best_val_loss, epoch, round_idx) in read-only mode.

    Never writes to or locks the checkpoint file; returns an empty dict if unavailable.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        return {}
    try:
        import torch  # type: ignore[import-not-found]

        with ckpt_file.open("rb") as f:
            data = torch.load(f, map_location="cpu", weights_only=False)
        if not isinstance(data, dict):
            return {}
        metrics: Dict[str, Any] = {}
        if data.get("best_val_loss") is not None:
            val = float(data["best_val_loss"])
            if val == val and val != float("inf"):
                metrics["best_val_loss"] = round(val, 6)
        if data.get("epoch") is not None:
            metrics["epoch"] = int(data["epoch"])
        if data.get("round_idx") is not None:
            metrics["round_idx"] = int(data["round_idx"])
        return metrics
    except Exception:
        return {}


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> Dict[str, Any]:
    """Load models_manifest.json, returning a valid default structure if absent."""
    path = Path(manifest_path)
    default_doc: Dict[str, Any] = {
        "schema_version": 1,
        "repository": GITHUB_REPO,
        "models": [],
    }
    if not path.is_file():
        return default_doc
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {
                "schema_version": 1,
                "repository": GITHUB_REPO,
                "models": raw,
            }
        if isinstance(raw, dict):
            models = raw.get("models")
            return {
                "schema_version": int(raw.get("schema_version", 1)),
                "repository": str(raw.get("repository") or GITHUB_REPO),
                "models": list(models) if isinstance(models, list) else [],
            }
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return default_doc


def save_manifest(
    manifest: Dict[str, Any],
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Path:
    """Atomically write models_manifest.json."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return path


def build_github_new_release_url(
    entry: Dict[str, Any],
    repo: str = GITHUB_REPO,
) -> str:
    """Build a direct GitHub 'Draft a new release' URL prefilled with tag and title."""
    tag = str(entry.get("github_release_tag") or "")
    title = str(entry.get("display_name") or tag)
    params = urllib.parse.urlencode({"tag": tag, "title": title})
    return f"https://github.com/{repo}/releases/new?{params}"


def build_gh_release_command(
    entry: Dict[str, Any],
    local_file_path: Optional[Path | str] = None,
    repo: str = GITHUB_REPO,
) -> List[str]:
    """Build the ``gh release create`` CLI argument list for a packaged model."""
    tag = str(entry["github_release_tag"])
    title = str(entry["display_name"])
    asset = str(local_file_path) if local_file_path else f"models/releases/{entry['filename']}"
    return [
        "gh",
        "release",
        "create",
        tag,
        asset,
        "--repo",
        repo,
        "--title",
        title,
    ]


def generate_release_notes(
    entry: Dict[str, Any],
    repo: str = GITHUB_REPO,
) -> str:
    """Generate Markdown Release Notes ready for GitHub Releases."""
    display_name = entry.get("display_name") or f"IAV1 {entry.get('version', '')} {entry.get('codename', '')}".strip()
    version = entry.get("version", "")
    codename = entry.get("codename", "")
    filename = entry.get("filename", "")
    sha256 = entry.get("sha256", "")
    size_bytes = int(entry.get("size_bytes") or 0)
    size_mb = round(size_bytes / (1024 * 1024), 2)
    created_at = entry.get("created_at", "")
    tag = entry.get("github_release_tag", "")
    download_url = entry.get("download_url", "")
    notes = str(entry.get("notes") or "").strip()
    metrics = entry.get("metrics") or {}

    best_loss = metrics.get("best_val_loss")
    epoch = metrics.get("epoch")
    round_idx = metrics.get("round_idx")

    lines: List[str] = [
        f"## {display_name}",
        "",
        f"- **Versión:** `{version}` (`{codename}`)",
        f"- **Tag:** `{tag}`",
        f"- **Archivo ONNX:** `{filename}` ({size_mb:.2f} MB / {size_bytes:,} bytes)",
        f"- **Fecha (UTC):** `{created_at}`",
        f"- **SHA-256:** `{sha256}`",
        f"- **Autor:** `YayanOG`",
        "",
        "### Métricas de Entrenamiento",
        "",
        "| Métrica | Valor |",
        "| --- | ---: |",
        f"| `best_val_loss` | {best_loss if best_loss is not None else 'N/A'} |",
        f"| `epoch` | {epoch if epoch is not None else 'N/A'} |",
        f"| `round_idx` | {round_idx if round_idx is not None else 'N/A'} |",
        "",
    ]

    if notes:
        lines.extend(["### Notas de Cambios", "", notes, ""])

    lines.extend(
        [
            "### Uso con IAV1 CLI",
            "",
            "```bash",
            f"iav1 encode input.mkv -o output_iav1.mkv --model-path models/releases/{filename}",
            f"iav1 benchmark sample.mkv --model-path models/releases/{filename}",
            "```",
            "",
            "### Publicación con GitHub CLI (`gh`)",
            "",
            "```bash",
            f'gh release create {tag} "models/releases/{filename}" --repo {repo} --title "{display_name}" --notes-file RELEASE_NOTES.md',
            "```",
        ]
    )
    if download_url:
        lines.extend(["", f"**Descarga directa:** {download_url}"])

    return "\n".join(lines) + "\n"


def _atomic_copy_readonly(src: Path, dst: Path) -> int:
    """Copy src to dst atomically using streaming read-only I/O (safe during live training)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    total_bytes = 0
    try:
        with src.open("rb") as f_in, tmp_dst.open("wb") as f_out:
            while True:
                buf = f_in.read(1024 * 1024)
                if not buf:
                    break
                f_out.write(buf)
                total_bytes += len(buf)
        os.replace(tmp_dst, dst)
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise
    return total_bytes


def package_current_model(
    version: str,
    codename: str,
    notes: str = "",
    *,
    specialty: str = "general",
    source_model_path: Path = DEFAULT_ACTIVE_MODEL_PATH,
    releases_dir: Path = DEFAULT_RELEASES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    checkpoint_path: Optional[Path] = DEFAULT_CHECKPOINT_PATH,
    metrics_override: Optional[Dict[str, Any]] = None,
    repo: str = GITHUB_REPO,
) -> Dict[str, Any]:
    """Atomically snapshot the active ONNX model into models/releases/ and register it."""
    src = Path(source_model_path)
    if not src.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo activo en {src}. Asegúrate de que existe un archivo .onnx entrenado."
        )

    norm_version = normalize_version(version)
    clean_codename = str(codename).strip()
    slug = slugify_codename(clean_codename)

    model_id = f"{norm_version}-{slug}"
    display_name = f"IAV1 {norm_version} {clean_codename}"
    filename = f"iav1_{norm_version}_{slug.replace('-', '_')}.onnx"
    release_tag = f"model-{norm_version}-{slug}"
    download_url = f"https://github.com/{repo}/releases/download/{release_tag}/{filename}"

    rel_dir = Path(releases_dir)
    dst_path = rel_dir / filename
    size_bytes = _atomic_copy_readonly(src, dst_path)
    sha256 = compute_sha256(dst_path)

    metrics: Dict[str, Any] = {}
    if checkpoint_path is not None:
        metrics.update(read_training_metrics_readonly(checkpoint_path))
    if metrics_override:
        for k in ("best_val_loss", "epoch", "round_idx"):
            if metrics_override.get(k) is not None and str(metrics_override.get(k)) != "":
                if k == "best_val_loss":
                    metrics[k] = round(float(metrics_override[k]), 6)
                else:
                    metrics[k] = int(metrics_override[k])

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_specialty = str(specialty or "general").strip().lower() or "general"
    entry: Dict[str, Any] = {
        "id": model_id,
        "version": norm_version,
        "codename": clean_codename,
        "specialty": clean_specialty,
        "display_name": display_name,
        "filename": filename,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "created_at": created_at,
        "metrics": {
            "best_val_loss": metrics.get("best_val_loss"),
            "epoch": metrics.get("epoch"),
            "round_idx": metrics.get("round_idx"),
        },
        "notes": str(notes or "").strip(),
        "github_release_tag": release_tag,
        "download_url": download_url,
    }

    manifest = load_manifest(manifest_path)
    existing_models = [m for m in manifest.get("models", []) if m.get("id") != model_id]
    existing_models.insert(0, entry)
    manifest["models"] = existing_models
    manifest["repository"] = repo
    save_manifest(manifest, manifest_path)

    release_notes_md = generate_release_notes(entry, repo=repo)
    gh_cmd = build_gh_release_command(entry, local_file_path=dst_path, repo=repo)

    return {
        "model": {
            **entry,
            "local_path": str(dst_path.resolve()),
            "local_exists": True,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "github_new_release_url": build_github_new_release_url(entry, repo=repo),
            "gh_command": " ".join(gh_cmd),
        },
        "release_notes_md": release_notes_md,
        "manifest_path": str(Path(manifest_path).resolve()),
    }


def _resolve_manifest_entry_file(
    raw: Dict[str, Any],
    *,
    releases_dir: Path,
    active_model_path: Path,
) -> Tuple[Optional[Path], bool]:
    """Resolve the local ONNX file for a manifest entry via releases_dir, aliases, or active fallback."""
    fname = str(raw.get("filename") or "").strip()
    candidates: List[Path] = []
    if fname:
        candidates.append(releases_dir / fname)
        if active_model_path.name == fname:
            candidates.append(active_model_path)
    for alias in raw.get("aliases") or []:
        alias_str = str(alias or "").strip()
        if not alias_str:
            continue
        p = Path(alias_str)
        if not p.is_absolute():
            candidates.append(PROJECT_ROOT / p)
            candidates.append(active_model_path.parent / p.name)
        else:
            candidates.append(p)
    for cand in candidates:
        if cand.is_file():
            return cand, True
    return (candidates[0] if candidates else None), False


def resolve_model_path(
    model_ref: Optional[str | Path],
    *,
    active_model_path: Path = DEFAULT_ACTIVE_MODEL_PATH,
    releases_dir: Path = DEFAULT_RELEASES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Path:
    """Resolve a model reference (id, display_name, alias, or path) to a local .onnx file."""
    if not model_ref:
        return Path(active_model_path)
    raw_ref = str(model_ref).strip()
    direct = Path(raw_ref)
    if direct.is_file():
        return direct.resolve()

    manifest = load_manifest(manifest_path)
    norm_ref = raw_ref.lower()
    for entry in manifest.get("models", []):
        if not isinstance(entry, dict):
            continue
        keys = {
            str(entry.get("id") or "").lower(),
            str(entry.get("display_name") or "").lower(),
            str(entry.get("filename") or "").lower(),
        }
        keys.update(str(a or "").lower() for a in (entry.get("aliases") or []))
        if norm_ref in keys:
            found, exists = _resolve_manifest_entry_file(
                entry,
                releases_dir=Path(releases_dir),
                active_model_path=Path(active_model_path),
            )
            if exists and found is not None:
                return found.resolve()

    if Path(active_model_path).is_file():
        return Path(active_model_path).resolve()
    return direct


def list_models_catalog(
    *,
    active_model_path: Path = DEFAULT_ACTIVE_MODEL_PATH,
    releases_dir: Path = DEFAULT_RELEASES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    checkpoint_path: Optional[Path] = DEFAULT_CHECKPOINT_PATH,
    repo: str = GITHUB_REPO,
) -> Dict[str, Any]:
    """Return the active model plus all catalogued/local release models with clean display names."""
    active_path = Path(active_model_path)
    active_exists = active_path.is_file()
    active_stat = active_path.stat() if active_exists else None
    has_dev_checkpoint = bool(checkpoint_path is not None and Path(checkpoint_path).is_file())
    active_label = "IAV1 General (Dev)" if has_dev_checkpoint else "IAV1 General v0.2"

    active_entry: Dict[str, Any] = {
        "id": "latest",
        "is_latest": True,
        "is_dev": has_dev_checkpoint,
        "version": "dev" if has_dev_checkpoint else "v0.2",
        "codename": "General",
        "specialty": "general",
        "display_name": active_label,
        "short_label": active_label,
        "filename": active_path.name,
        "local_path": str(active_path.resolve()),
        "local_exists": active_exists,
        "size_bytes": active_stat.st_size if active_stat else 0,
        "size_mb": round(active_stat.st_size / (1024 * 1024), 2) if active_stat else 0.0,
        "updated_utc": (
            datetime.fromtimestamp(active_stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if active_stat
            else None
        ),
        "updated_display": (
            datetime.fromtimestamp(active_stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            if active_stat
            else None
        ),
    }

    manifest = load_manifest(manifest_path)
    rel_dir = Path(releases_dir)
    releases: List[Dict[str, Any]] = []
    seen_filenames = set()

    for raw in manifest.get("models", []):
        if not isinstance(raw, dict):
            continue
        fname = str(raw.get("filename") or "")
        seen_filenames.add(fname)
        local_file, local_exists = _resolve_manifest_entry_file(
            raw,
            releases_dir=rel_dir,
            active_model_path=active_path,
        )
        size_bytes = int(raw.get("size_bytes") or (local_file.stat().st_size if local_exists and local_file else 0))
        gh_cmd = build_gh_release_command(raw, local_file_path=local_file if local_exists else None, repo=repo)
        releases.append(
            {
                **raw,
                "specialty": str(raw.get("specialty") or "general"),
                "is_latest": False,
                "local_path": str(local_file.resolve()) if local_file else "",
                "local_exists": local_exists,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "release_notes_md": generate_release_notes(raw, repo=repo),
                "github_new_release_url": build_github_new_release_url(raw, repo=repo),
                "gh_command": " ".join(gh_cmd),
            }
        )

    # Also detect any local .onnx files in models/releases/ not yet in models_manifest.json
    if rel_dir.is_dir():
        for onnx_file in sorted(rel_dir.glob("*.onnx"), key=lambda p: p.name.lower()):
            if onnx_file.name in seen_filenames:
                continue
            stat = onnx_file.stat()
            pretty_name = onnx_file.stem.replace("_", " ").replace("-", " ").title()
            releases.append(
                {
                    "id": f"local-{onnx_file.stem}",
                    "is_latest": False,
                    "untracked": True,
                    "version": "local",
                    "codename": onnx_file.stem,
                    "specialty": "general",
                    "display_name": f"IAV1 {pretty_name}",
                    "filename": onnx_file.name,
                    "sha256": None,
                    "size_bytes": stat.st_size,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "created_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "metrics": {},
                    "notes": "Modelo local encontrado en models/releases/ (no registrado en models_manifest.json).",
                    "github_release_tag": "",
                    "download_url": "",
                    "local_path": str(onnx_file.resolve()),
                    "local_exists": True,
                    "release_notes_md": "",
                    "github_new_release_url": f"https://github.com/{repo}/releases/new",
                    "gh_command": "",
                }
            )

    return {
        "repository": repo,
        "releases_dir": str(rel_dir.resolve()),
        "manifest_path": str(Path(manifest_path).resolve()),
        "active_model": active_entry,
        "releases": releases,
    }


def resolve_model_label(
    model_path: Optional[str | Path],
    *,
    active_model_path: Path = DEFAULT_ACTIVE_MODEL_PATH,
    releases_dir: Path = DEFAULT_RELEASES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> str:
    """Resolve a human-readable model label for benchmark history records."""
    target = Path(model_path) if model_path else Path(active_model_path)

    manifest = load_manifest(manifest_path)
    for entry in manifest.get("models", []):
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("filename") or "")
        aliases = [Path(str(a)).name for a in (entry.get("aliases") or []) if a]
        if (fname and target.name == fname) or (target.name in aliases):
            return str(entry.get("display_name") or "IAV1 General v0.2")

    try:
        if target.resolve() == Path(active_model_path).resolve():
            return "IAV1 General v0.2"
    except OSError:
        pass
    return target.stem.replace("_", " ").title()


def check_gh_cli_status() -> Tuple[bool, str]:
    """Check if GitHub CLI (``gh``) is installed and authenticated."""
    gh_bin = shutil.which("gh")
    if not gh_bin:
        return False, "GitHub CLI (gh) no está instalado en este sistema."
    try:
        res = subprocess.run(
            [gh_bin, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        if res.returncode != 0:
            return False, "GitHub CLI (gh) está instalado pero no autenticado. Ejecuta 'gh auth login'."
        return True, gh_bin
    except Exception as exc:
        return False, f"No se pudo verificar GitHub CLI (gh): {exc}"


def publish_model_to_github(
    model_id: str,
    *,
    releases_dir: Path = DEFAULT_RELEASES_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    repo: str = GITHUB_REPO,
) -> Dict[str, Any]:
    """Publish a packaged model to GitHub Releases using ``gh`` CLI if available."""
    manifest = load_manifest(manifest_path)
    entry = next((m for m in manifest.get("models", []) if m.get("id") == model_id), None)
    if entry is None:
        raise FileNotFoundError(f"Modelo '{model_id}' no encontrado en models_manifest.json.")

    local_file = Path(releases_dir) / str(entry["filename"])
    if not local_file.is_file():
        raise FileNotFoundError(
            f"Archivo ONNX local no encontrado: {local_file}. Empaqueta el modelo antes de publicarlo."
        )

    notes_md = generate_release_notes(entry, repo=repo)
    new_release_url = build_github_new_release_url(entry, repo=repo)
    gh_cmd = build_gh_release_command(entry, local_file_path=local_file, repo=repo)

    gh_ok, gh_info = check_gh_cli_status()
    if not gh_ok:
        return {
            "published": False,
            "gh_available": False,
            "message": gh_info,
            "github_new_release_url": new_release_url,
            "release_notes_md": notes_md,
            "gh_command": " ".join(gh_cmd),
        }

    cmd = [
        gh_info,
        "release",
        "create",
        str(entry["github_release_tag"]),
        str(local_file),
        "--repo",
        repo,
        "--title",
        str(entry["display_name"]),
        "--notes",
        notes_md,
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        creationflags=_NO_WINDOW_FLAGS,
    )
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        return {
            "published": False,
            "gh_available": True,
            "message": f"gh release create falló: {err}",
            "github_new_release_url": new_release_url,
            "release_notes_md": notes_md,
            "gh_command": " ".join(gh_cmd),
        }

    release_url = (res.stdout or "").strip().splitlines()[-1] if (res.stdout or "").strip() else new_release_url
    return {
        "published": True,
        "gh_available": True,
        "message": f"Release publicado en GitHub: {entry['github_release_tag']}",
        "release_url": release_url,
        "github_new_release_url": new_release_url,
        "release_notes_md": notes_md,
    }
