"""Tests for IAV1 Trainer Studio (multi-format detection, graceful stop, and GUI)."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from pathlib import Path
from typing import List

import pytest

from scripts import ensure_hlg_sample, train_perceptual_net, trainer_gui
from src.color_hdr.inspector import ColorInfo, HDRFormat
from src.dataset.auto_dataset import list_custom_samples
from src.dataset.patch_cache import (
    SUPPORTED_CUSTOM_EXTENSIONS,
    classify_color_label,
    discover_custom_media,
)


def test_detect_mov_y4m_and_all_supported_formats(tmp_path: Path) -> None:
    expected_files: List[Path] = []
    for ext in SUPPORTED_CUSTOM_EXTENSIONS:
        p = tmp_path / f"sample_{ext.lstrip('.')}{ext}"
        p.write_bytes(b"stub")
        expected_files.append(p)

    # Non-media and hidden temp files must be ignored
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / ".hidden_part.mkv").write_bytes(b"ignore")

    detected = discover_custom_media(tmp_path)
    assert [p.suffix.lower() for p in detected] == sorted(SUPPORTED_CUSTOM_EXTENSIONS)
    assert any(p.suffix.lower() == ".mov" for p in detected)
    assert any(p.suffix.lower() == ".y4m" for p in detected)

    listed = list_custom_samples(tmp_path)
    assert any(p.name == "sample_mov.mov" for p in listed)
    assert any(p.name == "sample_y4m.y4m" for p in listed)


def test_color_label_classification() -> None:
    sdr = ColorInfo("bt709", "bt709", "bt709", "tv", 10, "yuv420p10le", HDRFormat.SDR)
    pq = ColorInfo("bt2020", "smpte2084", "bt2020nc", "tv", 10, "yuv420p10le", HDRFormat.HDR10)
    hlg = ColorInfo("bt2020", "arib-std-b67", "bt2020nc", "tv", 10, "yuv420p10le", HDRFormat.HLG)

    assert classify_color_label(sdr) == ("SDR BT.709", 0)
    assert classify_color_label(pq) == ("HDR10 PQ", 1)
    assert classify_color_label(hlg) == ("HLG", 2)


def test_trainer_gui_imports_and_telemetry_parser() -> None:
    ns_default = trainer_gui.parse_args([])
    assert ns_default.autostart is False

    ns_auto = trainer_gui.parse_args(["--autostart"])
    assert ns_auto.autostart is True

    cmd = trainer_gui.build_trainer_command(
        python_exe=Path("python.exe"),
        device="cuda",
        epochs=0,
        batch_size=32,
        max_cache_gb=6.0,
        resume=True,
        rebuild_cache=True,
        reset=False,
    )
    assert "--device" in cmd and "cuda" in cmd
    assert "--resume" in cmd
    assert "--rebuild-cache" in cmd
    assert "--epochs" in cmd and "0" in cmd
    assert "--reset" not in cmd

    line = (
        "[EPOCH 7] Train: 0.5123 | Val: 0.4401 | Best: 0.4401 | "
        "Mean dQP: +0.180 | Acc: 84.2% | VRAM: 288 MB"
    )
    parsed = trainer_gui.parse_telemetry_line(line)
    assert parsed is not None
    assert parsed["epoch"] == "7"
    assert parsed["train"] == "0.5123"
    assert parsed["val"] == "0.4401"
    assert parsed["best"] == "0.4401"
    assert parsed["dqp"] == "+0.180"
    assert parsed["acc"] == "84.2"
    assert parsed["vram"] == "288"


def test_trainer_gui_window_instantiation() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No GUI display available: {exc}")

    root.withdraw()
    try:
        app = trainer_gui.TrainerStudioApp(root, autostart=False)
        assert app.status_var.get() == trainer_gui.STATE_READY
        app.request_rescan_cache()
        assert app.rebuild_cache_var.get() is True
    finally:
        root.destroy()


def test_graceful_stop_and_resume_pytorch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    assert torch is not None

    samples = train_perceptual_net._build_training_samples(
        num_samples=8, width=256, height=256, seed=99
    )
    ckpt_path = tmp_path / "checkpoints" / "last_checkpoint.pt"
    pt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    stop_file = tmp_path / "STOP_TRAINING"

    # Trigger graceful stop deterministically once epoch 1 checkpoint is written
    def _trigger_stop() -> None:
        deadline = time.monotonic() + 10.0
        while not ckpt_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        stop_file.write_text("STOP\n", encoding="utf-8")

    t = threading.Thread(target=_trigger_stop, daemon=True)
    t.start()

    losses_1 = train_perceptual_net.train_pytorch(
        samples=samples,
        epochs=0,  # continuous mode
        batch_size=4,
        device="cpu",
        save_pt=pt_path,
        export_onnx=onnx_path,
        checkpoint_path=ckpt_path,
        resume=False,
        stop_file=stop_file,
        augment=False,
    )
    t.join(timeout=5.0)

    assert len(losses_1) >= 1
    assert ckpt_path.is_file()
    assert pt_path.is_file()
    assert onnx_path.is_file()
    assert not stop_file.exists()  # stop flag must be cleaned up on graceful exit

    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_epoch = int(ckpt_data["epoch"])
    assert saved_epoch >= 1

    # Resume for 2 more epochs and verify accumulated epoch increments cleanly
    losses_2 = train_perceptual_net.train_pytorch(
        samples=samples,
        epochs=2,
        batch_size=4,
        device="cpu",
        save_pt=pt_path,
        export_onnx=onnx_path,
        checkpoint_path=ckpt_path,
        resume=True,
        stop_file=stop_file,
        augment=False,
    )
    assert len(losses_2) == 2
    ckpt_after = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt_after["epoch"]) == saved_epoch + 2


def test_ensure_hlg_module_imports() -> None:
    assert hasattr(ensure_hlg_sample, "ensure_hlg_sample")
    assert ensure_hlg_sample.DEFAULT_HLG_FILENAME == "auto_sample_hlg_4k_10bit.mkv"
