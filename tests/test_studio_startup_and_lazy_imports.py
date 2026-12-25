"""Unit tests for Phase 2 fast Studio startup, lazy imports, /api/bootstrap, and Windows fixes.

Author: YayanOG
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

from scripts import studio_server
from src.color_hdr import inspector as color_inspector
from src import models_registry
from src.encoder.options import EncodeOptions, build_video_filter_chain
from src.gpu_analyzer import neural_model

REPO_ROOT = Path(__file__).resolve().parents[1]


def _http_get(url: str) -> Tuple[int, Dict[str, str], bytes]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, headers, resp.read()


def test_studio_server_import_is_fast_and_avoids_heavy_modules() -> None:
    """Importing scripts.studio_server in a fresh interpreter must NOT load torch, numpy, or yaml."""
    probe = (
        "import json, sys, time; "
        "t0 = time.perf_counter(); "
        "import scripts.studio_server; "
        "dt = time.perf_counter() - t0; "
        "print(json.dumps({"
        "'elapsed_sec': round(dt, 4), "
        "'torch': 'torch' in sys.modules, "
        "'numpy': 'numpy' in sys.modules, "
        "'yaml': 'yaml' in sys.modules, "
        "'models_registry': 'src.models_registry' in sys.modules, "
        "'color_inspector': 'src.color_hdr.inspector' in sys.modules"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    info = json.loads(proc.stdout.strip())
    assert info["torch"] is False
    assert info["numpy"] is False
    assert info["yaml"] is False
    assert info["models_registry"] is False
    assert info["color_inspector"] is False
    assert info["elapsed_sec"] < 2.0


def test_neural_model_import_defers_torch_and_locks_ort_cache() -> None:
    """Importing neural_model must not import torch at top level; instantiating IAV1PerceptualNet works."""
    probe = (
        "import json, sys; "
        "from src.gpu_analyzer.neural_model import IAV1PerceptualNet; "
        "before = 'torch' in sys.modules; "
        "net = IAV1PerceptualNet(max_delta_qp=8.0); "
        "is_inst = isinstance(net, IAV1PerceptualNet); "
        "print(json.dumps({'torch_at_import': before, 'isinstance': is_inst}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    info = json.loads(proc.stdout.strip())
    assert info["torch_at_import"] is False
    assert info["isinstance"] is True
    assert hasattr(neural_model, "_ORT_SESSION_CACHE_LOCK")


def test_encoder_package_pep562_lazy_exports() -> None:
    """Importing src.encoder.progress avoids numpy/torch while src.encoder lazy attributes resolve."""
    probe = (
        "import json, sys; "
        "from src.encoder.progress import build_progress_payload; "
        "p = build_progress_payload(stage='Test', current_frame=5, total_frames=10, elapsed_sec=1.0); "
        "no_heavy = ('numpy' not in sys.modules) and ('torch' not in sys.modules) and ('yaml' not in sys.modules); "
        "import src.encoder as enc; "
        "has_all = 'encode_video' in enc.__all__ and callable(enc.build_svt_av1_command); "
        "print(json.dumps({'no_heavy': no_heavy, 'has_all': has_all, 'pct': p['percent']}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    info = json.loads(proc.stdout.strip())
    assert info["no_heavy"] is True
    assert info["has_all"] is True
    assert info["pct"] == 50.0


def test_studio_bootstrap_endpoint_and_static_cache_control(tmp_path: Path) -> None:
    """Verify GET /api/bootstrap payload structure and Cache-Control headers for /static/*."""
    server = studio_server.create_studio_server(
        host="127.0.0.1",
        port=0,
        history_path=tmp_path / "h.json",
        queue_path=tmp_path / "q.json",
        presets_path=tmp_path / "p.json",
        frames_dir=tmp_path / "frames",
        custom_samples_dir=tmp_path / "custom",
        synthetic_samples_dir=tmp_path / "synth",
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st, headers, raw = _http_get(f"{base}/api/bootstrap")
        assert st == 200
        assert headers.get("cache-control") == "no-store"
        data = json.loads(raw.decode("utf-8"))
        for key in ("presets", "queue", "status", "samples", "models"):
            assert key in data
        assert isinstance(data["presets"], list) and len(data["presets"]) >= 4
        assert isinstance(data["queue"], dict) and "items" in data["queue"]
        assert isinstance(data["status"], dict) and "status" in data["status"]
        assert isinstance(data["samples"], list)
        assert isinstance(data["models"], dict) and "active_model" in data["models"]

        st_js, js_headers, _ = _http_get(f"{base}/static/app.js")
        assert st_js == 200
        assert js_headers.get("cache-control") == "max-age=60"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_hflip_plus_rotate_180_simplifies_to_vflip_and_windows_no_window_flags() -> None:
    opts = EncodeOptions(hflip=True, rotate=180)
    vf, w, h = build_video_filter_chain(opts, 1920, 1080)
    assert vf == ["vflip"]
    assert (w, h) == (1920, 1080)

    # Pure rotate=180 without hflip keeps ["hflip", "vflip"]
    vf_rot180, _, _ = build_video_filter_chain(EncodeOptions(hflip=False, rotate=180), 1920, 1080)
    assert vf_rot180 == ["hflip", "vflip"]

    # Windows CREATE_NO_WINDOW flags defined on inspector & models_registry
    expected_flag = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    assert color_inspector._NO_WINDOW_FLAGS == expected_flag
    assert models_registry._NO_WINDOW_FLAGS == expected_flag
