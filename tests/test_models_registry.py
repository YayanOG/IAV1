"""Lightweight unit tests for IAV1 model versioning, atomic snapshots, and GitHub Releases helpers.

Author: YayanOG
"""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from scripts import studio_server
from src import models_registry
from src.iav1_cli import build_parser


def _http_json(
    url: str,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_package_current_model_and_manifest_roundtrip(tmp_path: Path) -> None:
    src_onnx = tmp_path / "models" / "iav1_perceptual_v02.onnx"
    src_onnx.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = b"ONNX-MOCK-WEIGHTS-IAV1" * 512
    src_onnx.write_bytes(payload_bytes)
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()

    releases_dir = tmp_path / "models" / "releases"
    manifest_path = tmp_path / "models_manifest.json"

    res = models_registry.package_current_model(
        version="0.2",
        codename="Prism",
        notes="Primera congelación perceptual con mejoras en sombras.",
        source_model_path=src_onnx,
        releases_dir=releases_dir,
        manifest_path=manifest_path,
        checkpoint_path=None,
        metrics_override={"best_val_loss": 0.1425, "epoch": 12, "round_idx": 3},
    )

    model = res["model"]
    assert model["id"] == "v0.2-prism"
    assert model["version"] == "v0.2"
    assert model["codename"] == "Prism"
    assert model["display_name"] == "IAV1 v0.2 Prism"
    assert model["filename"] == "iav1_v0.2_prism.onnx"
    assert model["sha256"] == expected_sha
    assert model["size_bytes"] == len(payload_bytes)
    assert model["github_release_tag"] == "model-v0.2-prism"
    assert (
        model["download_url"]
        == "https://github.com/YayanOG/IAV1/releases/download/model-v0.2-prism/iav1_v0.2_prism.onnx"
    )
    assert model["metrics"] == {"best_val_loss": 0.1425, "epoch": 12, "round_idx": 3}

    packaged_file = releases_dir / "iav1_v0.2_prism.onnx"
    assert packaged_file.is_file()
    assert packaged_file.read_bytes() == payload_bytes

    # Verify manifest persisted on disk
    loaded_manifest = models_registry.load_manifest(manifest_path)
    assert loaded_manifest["repository"] == "YayanOG/IAV1"
    assert len(loaded_manifest["models"]) == 1
    assert loaded_manifest["models"][0]["sha256"] == expected_sha

    # Verify generated Markdown Release Notes
    notes_md = res["release_notes_md"]
    assert "IAV1 v0.2 Prism" in notes_md
    assert expected_sha in notes_md
    assert "gh release create model-v0.2-prism" in notes_md
    assert "0.1425" in notes_md

    # Verify catalog listing & label resolution
    catalog = models_registry.list_models_catalog(
        active_model_path=src_onnx,
        releases_dir=releases_dir,
        manifest_path=manifest_path,
    )
    assert catalog["active_model"]["id"] == "latest"
    assert catalog["active_model"]["local_exists"] is True
    assert len(catalog["releases"]) == 1
    assert catalog["releases"][0]["local_exists"] is True

    label = models_registry.resolve_model_label(
        packaged_file,
        active_model_path=src_onnx,
        releases_dir=releases_dir,
        manifest_path=manifest_path,
    )
    assert label == "IAV1 v0.2 Prism"


def test_cli_and_studio_commands_support_model_path(tmp_path: Path) -> None:
    parser = build_parser()
    iav1_exe = Path("C:/IAV1/.venv/Scripts/iav1.exe")
    custom_onnx = str(tmp_path / "iav1_v0.2_prism.onnx")

    enc_cmd = studio_server.build_encode_command(
        {
            "input_path": "C:/videos/demo.mkv",
            "output_path": "C:/videos/demo_iav1.mkv",
            "engine": "iav1_neural",
            "mode": "vod",
            "preset": 6,
            "crf": 28,
            "bit_depth": 10,
            "device": "auto",
            "model_path": custom_onnx,
        },
        iav1_exe=iav1_exe,
    )
    parsed_enc = parser.parse_args(enc_cmd[1:])
    assert parsed_enc.command == "encode"
    assert parsed_enc.model_path == custom_onnx

    bm_cmd = studio_server.build_benchmark_command(
        {
            "input_path": "C:/videos/demo.mkv",
            "crfs": "30",
            "preset": 8,
            "mode": "vod",
            "bit_depth": 10,
            "device": "auto",
            "model_path": custom_onnx,
        },
        iav1_exe=iav1_exe,
    )
    parsed_bm = parser.parse_args(bm_cmd[1:])
    assert parsed_bm.command == "benchmark"
    assert parsed_bm.model_path == custom_onnx


def test_studio_http_models_and_package_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = tmp_path / "models" / "iav1_perceptual_v02.onnx"
    fake_model.parent.mkdir(parents=True, exist_ok=True)
    fake_model.write_bytes(b"mock-onnx-data" * 256)
    releases_dir = tmp_path / "models" / "releases"
    manifest_path = tmp_path / "models_manifest.json"

    monkeypatch.setattr(
        models_registry,
        "check_gh_cli_status",
        lambda: (False, "GitHub CLI (gh) no está instalado en este sistema."),
    )

    server = studio_server.create_studio_server(
        host="127.0.0.1",
        port=0,
        model_path=fake_model,
        releases_dir=releases_dir,
        manifest_path=manifest_path,
        checkpoint_path=None,
        history_path=tmp_path / "studio_benchmarks.json",
        frames_dir=tmp_path / "studio_frames",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"

        # 1. GET /api/models before packaging
        status, catalog = _http_json(f"{base}/api/models")
        assert status == 200
        assert catalog["active_model"]["local_exists"] is True
        assert catalog["releases"] == []

        # 2. POST /api/models/package
        status, packaged = _http_json(
            f"{base}/api/models/package",
            method="POST",
            payload={
                "version": "v0.3",
                "codename": "Lumen",
                "notes": "Mejor preservación de detalles finos.",
            },
        )
        assert status == 201
        assert packaged["model"]["id"] == "v0.3-lumen"
        assert packaged["model"]["display_name"] == "IAV1 v0.3 Lumen"
        assert "IAV1 v0.3 Lumen" in packaged["release_notes_md"]

        # 3. GET /api/models after packaging
        status, catalog2 = _http_json(f"{base}/api/models")
        assert status == 200
        assert len(catalog2["releases"]) == 1
        assert catalog2["releases"][0]["id"] == "v0.3-lumen"
        assert catalog2["releases"][0]["local_exists"] is True

        # 4. POST /api/models/publish-gh when gh CLI is unavailable
        status, pub = _http_json(
            f"{base}/api/models/publish-gh",
            method="POST",
            payload={"model_id": "v0.3-lumen"},
        )
        assert status == 200
        assert pub["published"] is False
        assert pub["gh_available"] is False
        assert "github.com/YayanOG/IAV1/releases/new" in pub["github_new_release_url"]
        assert "IAV1 v0.3 Lumen" in pub["release_notes_md"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
