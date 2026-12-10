"""Tests for IAV1 v0.2 Trainer Studio (AV1 Oracle, uint16 memmap, parity, EMA, GUI)."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from pathlib import Path
from typing import List

import numpy as np
import pytest

from scripts import ensure_hlg_sample, train_perceptual_net, trainer_gui
from src.color_hdr.inspector import ColorInfo, HDRFormat
from src.dataset.auto_dataset import list_custom_samples
from src.dataset.patch_cache import (
    ORACLE_MAX_DQP,
    ORACLE_MIN_DQP,
    SUPPORTED_CUSTOM_EXTENSIONS,
    build_or_load_fixed_val,
    build_or_load_train_round,
    classify_color_label,
    color_info_from_meta,
    compute_av1_oracle_delta_qp,
    compute_temporal_split_bounds,
    discover_custom_media,
    get_train_round_slot_name,
    pack_yuv420p10_patch,
    sample_round_timestamps,
)
from src.gpu_analyzer.hdr_norm import build_perceptual_input_channels_batch_torch
from src.gpu_analyzer.neural_model import (
    NeuralPerceptualAnalyzer,
    build_perceptual_input_channels,
)


def test_detect_mov_y4m_and_all_supported_formats(tmp_path: Path) -> None:
    expected_files: List[Path] = []
    for ext in SUPPORTED_CUSTOM_EXTENSIONS:
        p = tmp_path / f"sample_{ext.lstrip('.')}{ext}"
        p.write_bytes(b"stub")
        expected_files.append(p)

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


def test_av1_oracle_real_targets_finite_balanced_and_sensitive() -> None:
    """Verify real SVT-AV1 Oracle produces finite, zero-mean, distortion-sensitive Delta-QP maps."""
    color = color_info_from_meta(0, is_full_range=False)

    # Patch 0: completely flat uniform grey (AV1 compresses near-losslessly -> positive Delta-QP)
    y_flat = np.full((256, 256), 500, dtype=np.uint16)
    u_flat = np.full((128, 128), 512, dtype=np.uint16)
    v_flat = np.full((128, 128), 512, dtype=np.uint16)

    # Patch 1: fine dark gradient + crisp high-contrast edges (harder for AV1 -> negative Delta-QP)
    yy, xx = np.mgrid[0:256, 0:256]
    y_hard = np.clip(80 + (xx // 2), 64, 940).astype(np.uint16)
    # Add crisp thin anime/text-like strokes
    y_hard[40:216:12, 32:224] = 880
    y_hard[32:224, 48:208:16] = 90
    u_hard = np.clip(420 + (xx[::2, ::2] // 2), 64, 960).astype(np.uint16)
    v_hard = np.clip(620 - (yy[::2, ::2] // 2), 64, 960).astype(np.uint16)

    y_batch = np.stack([y_flat, y_hard], axis=0)
    u_batch = np.stack([u_flat, u_hard], axis=0)
    v_batch = np.stack([v_flat, v_hard], axis=0)

    dqp, used_oracle = compute_av1_oracle_delta_qp(y_batch, u_batch, v_batch, color)
    assert used_oracle is True
    assert dqp.shape == (2, 4, 4)
    assert np.all(np.isfinite(dqp))
    assert float(dqp.min()) >= ORACLE_MIN_DQP - 1e-4
    assert float(dqp.max()) <= ORACLE_MAX_DQP + 1e-4
    assert abs(float(np.mean(dqp))) < 0.35
    # Hard patch with edges/gradients must receive lower (more negative) Delta-QP than flat patch
    assert float(np.mean(dqp[1])) < float(np.mean(dqp[0]))


def test_temporal_anti_leakage_split_and_uint16_memmap_budget(tmp_path: Path) -> None:
    """Verify strict 85/15 temporal split, Golden-Ratio rotation, and uint16 memmap disk cap."""
    train_b, val_b = compute_temporal_split_bounds(1000.0)
    assert train_b == (0.0, 850.0)
    assert val_b == (850.0, 1000.0)

    r0 = sample_round_timestamps(train_b[0], train_b[1], n_windows=10, round_idx=0, clip_seed=1234)
    r1 = sample_round_timestamps(train_b[0], train_b[1], n_windows=10, round_idx=1, clip_seed=1234)
    assert len(r0) == 10 and len(r1) == 10
    assert all(0.0 <= t <= 850.0 for t in r0 + r1)
    assert set(round(t, 3) for t in r0).isdisjoint(set(round(t, 3) for t in r1))

    # Build synthetic-backed val_fixed + train_round on empty custom_dir with tiny GB cap
    empty_samples = tmp_path / "empty_samples"
    empty_samples.mkdir()
    cache_dir = tmp_path / "patch_cache"

    val_split = build_or_load_fixed_val(
        custom_dir=empty_samples,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_val_patches=12,
        min_synthetic_per_hdr=4,
        seed=7,
    )
    train_split = build_or_load_train_round(
        round_idx=0,
        custom_dir=empty_samples,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_round_patches=12,
        min_synthetic_per_hdr=4,
        seed=7,
    )
    try:
        assert len(val_split) == 12
        assert len(train_split) == 12
        assert val_split.yuv.dtype == np.uint16
        assert train_split.yuv.dtype == np.uint16
        assert isinstance(val_split.yuv, np.memmap)
        assert isinstance(train_split.yuv, np.memmap)
        total_bytes = val_split.cache_bytes + train_split.cache_bytes
        assert total_bytes < int(0.25 * (1024 ** 3))
    finally:
        val_split.close()
        train_split.close()


def test_training_inference_input_parity_and_onnx_pipeline(tmp_path: Path) -> None:
    """Verify 100% parity between training inputs and ONNX inference in NeuralPerceptualAnalyzer."""
    torch = pytest.importorskip("torch")
    assert torch is not None

    rng = np.random.default_rng(123)
    for hdr_kind in (0, 1, 2):
        for is_full in (False, True):
            y = rng.integers(64, 940, size=(256, 256), dtype=np.uint16)
            u = rng.integers(64, 940, size=(128, 128), dtype=np.uint16)
            v = rng.integers(64, 940, size=(128, 128), dtype=np.uint16)
            packed = pack_yuv420p10_patch(y, u, v)

            train_in = train_perceptual_net.build_training_input_from_yuv_patch(
                packed, hdr_kind=hdr_kind, is_full_range=is_full
            )
            color = color_info_from_meta(hdr_kind, is_full_range=is_full)
            infer_in, _, _ = build_perceptual_input_channels(y, color, prev_perceptual=None)

            assert train_in.shape == (4, 256, 256)
            assert train_in.dtype == np.float32
            assert np.max(np.abs(train_in - infer_in[0])) == 0.0

    # Also verify exported EMA ONNX model executes cleanly inside NeuralPerceptualAnalyzer
    onnx_path = tmp_path / "parity_model.onnx"
    net = train_perceptual_net.IAV1PerceptualNet()
    train_perceptual_net._export_onnx_atomic(net, onnx_path)
    analyzer = NeuralPerceptualAnalyzer(device="cpu", model_path=onnx_path)
    assert analyzer.is_neural_active
    assert "onnx" in analyzer.backend_name

    y_test = rng.integers(64, 940, size=(256, 256), dtype=np.uint16)
    res = analyzer.analyze_frame(y_test, color_info_from_meta(1, is_full_range=False))
    assert res.grid_shape == (4, 4)
    assert res.delta_qp_map.dtype == np.int8


def test_trainer_gui_imports_and_telemetry_parser() -> None:
    ns_default = trainer_gui.parse_args([])
    assert ns_default.autostart is False

    ns_auto = trainer_gui.parse_args(["--autostart"])
    assert ns_auto.autostart is True

    cmd = trainer_gui.build_trainer_command(
        python_exe=Path("python.exe"),
        device="cuda",
        epochs=0,
        epochs_per_round=8,
        batch_size=32,
        max_cache_gb=4.0,
        resume=True,
        rebuild_cache=True,
        reset=False,
    )
    assert "--device" in cmd and "cuda" in cmd
    assert "--epochs-per-round" in cmd and "8" in cmd
    assert "--max-cache-gb" in cmd and "4.00" in cmd
    assert "--resume" in cmd
    assert "--rebuild-cache" in cmd
    assert "--epochs" in cmd and "0" in cmd
    assert "--reset" not in cmd

    line_v2 = (
        "[ROUND 2 | PATCHES 4096 | CACHE 1.85 GB] [EPOCH 17] "
        "Train: 0.4123 | Val(EMA): 0.3801 | Best: 0.3750 | "
        "Mean dQP: +0.012 | Acc: 86.5% | LR: 8.50e-04 | VRAM: 312 MB"
    )
    parsed = trainer_gui.parse_telemetry_line(line_v2)
    assert parsed is not None
    assert parsed["round"] == "2"
    assert parsed["patches"] == "4096"
    assert parsed["cache_gb"] == "1.85"
    assert parsed["epoch"] == "17"
    assert parsed["train"] == "0.4123"
    assert parsed["val"] == "0.3801"
    assert parsed["best"] == "0.3750"
    assert parsed["dqp"] == "+0.012"
    assert parsed["acc"] == "86.5"
    assert parsed["lr"] == "8.50e-04"
    assert parsed["vram"] == "312"


def test_trainer_gui_window_instantiation() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No GUI display available: {exc}")

    root.withdraw()
    try:
        app = trainer_gui.TrainerStudioApp(root, autostart=False)
        assert app.status_var.get() == trainer_gui.STATE_READY
        assert app.cache_gb_var.get() == "4.0"
        assert app.epochs_per_round_var.get() == "8"
        app.request_rescan_cache()
        assert app.rebuild_cache_var.get() is True
    finally:
        root.destroy()


def test_graceful_stop_ema_checkpoint_and_resume_pytorch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    assert torch is not None

    samples = train_perceptual_net._build_training_samples(
        num_samples=8, width=256, height=256, seed=99
    )
    ckpt_path = tmp_path / "checkpoints" / "last_checkpoint.pt"
    pt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    stop_file = tmp_path / "STOP_TRAINING"

    def _trigger_stop() -> None:
        deadline = time.monotonic() + 10.0
        while not ckpt_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        stop_file.write_text("STOP\n", encoding="utf-8")

    t = threading.Thread(target=_trigger_stop, daemon=True)
    t.start()

    losses_1 = train_perceptual_net.train_pytorch(
        samples=samples,
        epochs=0,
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
    assert not stop_file.exists()

    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "ema_state_dict" in ckpt_data
    assert "scheduler_state_dict" in ckpt_data
    assert "round_idx" in ckpt_data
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

    # Also verify graceful stop before extraction in streaming mode returns cleanly
    stop_file.write_text("STOP\n", encoding="utf-8")
    losses_stopped = train_perceptual_net.train_pytorch(
        epochs=2,
        batch_size=4,
        device="cpu",
        save_pt=pt_path,
        export_onnx=onnx_path,
        checkpoint_path=ckpt_path,
        resume=True,
        stop_file=stop_file,
        custom_dir=tmp_path / "empty_media",
        cache_dir=tmp_path / "stream_cache",
        max_cache_gb=0.25,
    )
    assert losses_stopped == []
    assert not stop_file.exists()


def test_ensure_hlg_module_imports() -> None:
    assert hasattr(ensure_hlg_sample, "ensure_hlg_sample")
    assert ensure_hlg_sample.DEFAULT_HLG_FILENAME == "auto_sample_hlg_4k_10bit.mkv"


def test_round_zero_to_round_one_memmap_overwrite_on_windows(tmp_path: Path) -> None:
    """Simulate Round 0 -> Round 1 transition: close mmap Dataset/DataLoader and overwrite train_round/yuv.npy."""
    import gc

    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    custom_dir = tmp_path / "empty_samples"
    custom_dir.mkdir()
    cache_dir = tmp_path / "patch_cache"

    # Build Round 0, open via MemmapPerceptualDataset + DataLoader, and read a batch
    split_r0 = build_or_load_train_round(
        round_idx=0,
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_round_patches=6,
        min_synthetic_per_hdr=2,
        seed=11,
    )
    ds_r0 = train_perceptual_net._make_memmap_dataset(split_r0)
    loader_r0 = DataLoader(ds_r0, batch_size=2, shuffle=False, num_workers=0)
    batches_r0 = list(loader_r0)
    assert len(batches_r0) == 3

    # Explicitly close Dataset/split, drop DataLoader & Dataset, and collect before Round 1
    ds_r0.close()
    split_r0.close()
    del loader_r0, ds_r0, split_r0, batches_r0
    gc.collect()

    # Overwrite train_round/yuv.npy by building Round 1 (must not raise OSError [Errno 22])
    split_r1 = build_or_load_train_round(
        round_idx=1,
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_round_patches=6,
        min_synthetic_per_hdr=2,
        seed=11,
    )
    try:
        assert split_r1.round_idx == 1
        assert len(split_r1) == 6
        assert (cache_dir / "train_round" / "yuv.npy").is_file()
    finally:
        split_r1.close()

    # Also verify full train_pytorch streaming loop across Round 0 -> Round 1 (epochs_per_round=1)
    pt_path = tmp_path / "model.pt"
    ckpt_path = tmp_path / "last_checkpoint.pt"
    losses = train_perceptual_net.train_pytorch(
        epochs=2,
        epochs_per_round=1,
        batch_size=2,
        device="cpu",
        save_pt=pt_path,
        checkpoint_path=ckpt_path,
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_val_patches=6,
        target_round_patches=6,
        seed=11,
        augment=False,
    )
    assert len(losses) == 2
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt["round_idx"]) == 2
    assert (cache_dir / "train_round_a" / "yuv.npy").is_file()
    assert (cache_dir / "train_round_b" / "yuv.npy").is_file()


def test_gpu_batch_perceptual_channels_exact_onnx_parity() -> None:
    """Verify vectorized GPU/CPU batch 4-channel builder matches build_perceptual_input_channels (< 1e-6)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(777)

    y_list: List[np.ndarray] = []
    hdr_list: List[int] = []
    full_list: List[int] = []
    ref_list: List[np.ndarray] = []

    for hdr_kind in (0, 1, 2):
        for is_full in (False, True):
            y = rng.integers(0, 1024, size=(256, 256), dtype=np.uint16)
            color = color_info_from_meta(hdr_kind, is_full_range=is_full)
            ref_4d, _, _ = build_perceptual_input_channels(y, color, prev_perceptual=None)
            y_list.append(y.astype(np.int16))
            hdr_list.append(hdr_kind)
            full_list.append(1 if is_full else 0)
            ref_list.append(ref_4d[0])

    ref_batch = np.stack(ref_list, axis=0)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_name in devices:
        dev = torch.device(dev_name)
        y_t = torch.from_numpy(np.stack(y_list, axis=0)).to(dev)
        hk_t = torch.tensor(hdr_list, dtype=torch.int8, device=dev)
        fr_t = torch.tensor(full_list, dtype=torch.uint8, device=dev)
        out = build_perceptual_input_channels_batch_torch(y_t, hk_t, fr_t).cpu().numpy()
        assert out.shape == (6, 4, 256, 256)
        assert out.dtype == np.float32
        max_diff = float(np.max(np.abs(out - ref_batch)))
        assert max_diff < 1e-6, f"Parity diff on {dev_name}: {max_diff}"


def test_double_buffer_slots_and_safe_stop_during_prefetch(tmp_path: Path) -> None:
    """Verify alternating train_round_a/b slots and clean graceful stop during background prefetch."""
    torch = pytest.importorskip("torch")
    assert get_train_round_slot_name(0) == "train_round_a"
    assert get_train_round_slot_name(1) == "train_round_b"
    assert get_train_round_slot_name(2) == "train_round_a"

    custom_dir = tmp_path / "empty_samples"
    custom_dir.mkdir()
    cache_dir = tmp_path / "patch_cache"
    ckpt_path = tmp_path / "checkpoints" / "last_checkpoint.pt"
    pt_path = tmp_path / "model.pt"
    stop_file = tmp_path / "STOP_TRAINING"

    # Trigger stop right after epoch 1 saves checkpoint (while Round 1 prefetch is active or finishing)
    def _trigger_stop_on_ckpt() -> None:
        deadline = time.monotonic() + 25.0
        while not ckpt_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        stop_file.write_text("STOP\n", encoding="utf-8")

    t = threading.Thread(target=_trigger_stop_on_ckpt, daemon=True)
    t.start()
    losses = train_perceptual_net.train_pytorch(
        epochs=0,
        epochs_per_round=1,
        batch_size=4,
        device="cpu",
        save_pt=pt_path,
        export_onnx=None,
        checkpoint_path=ckpt_path,
        resume=False,
        stop_file=stop_file,
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_val_patches=6,
        target_round_patches=6,
        seed=23,
        augment=False,
    )
    t.join(timeout=10.0)

    assert len(losses) >= 1
    assert ckpt_path.is_file()
    assert not stop_file.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt["epoch"]) >= 1
    assert (cache_dir / "train_round_a" / "yuv.npy").is_file()


def test_trainer_gui_prefetch_status_indicator() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No GUI display available: {exc}")

    root.withdraw()
    try:
        app = trainer_gui.TrainerStudioApp(root, autostart=False)
        app._handle_telemetry_line(
            "[PREFETCH] Construyendo Ronda 1 en segundo plano (train_round_b) mientras la GPU entrena..."
        )
        assert app.status_var.get() == "ENTRENANDO EN GPU (+ PREFETCH R1)"
        # Background oracle log for Round 1 must NOT override GPU training state
        app._handle_telemetry_line("[ROUND 1] [ORACLE] clip.mkv (HDR10 PQ) | rango=[0.0s..10.0s] | ventanas=4")
        assert app.status_var.get() == "ENTRENANDO EN GPU (+ PREFETCH R1)"
        app._handle_telemetry_line("[PREFETCH] Ronda 1 lista (train_round_b); cambio inmediato sin espera de GPU.")
        assert app.status_var.get() == trainer_gui.STATE_TRAINING
    finally:
        root.destroy()


def test_early_stop_stagnation_and_overfit_cancel_prefetcher_and_exit_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Early Stop triggers on Val(EMA) stagnation and on overfit gap, cancels prefetcher, preserves best ONNX, and exits 0."""
    torch = pytest.importorskip("torch")

    # 1) Stagnation test in streaming mode via CLI main() -> exit code 0, prefetcher cancelled, best ONNX intact
    custom_dir = tmp_path / "empty_samples"
    custom_dir.mkdir()
    cache_dir = tmp_path / "patch_cache"
    ckpt_path = tmp_path / "checkpoints" / "last_checkpoint.pt"
    pt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    stop_file = tmp_path / "STOP_TRAINING"

    # Cap synthetic patch counts during test so streaming + prefetcher + CLI main() run in a few seconds
    orig_build_val = train_perceptual_net.build_or_load_fixed_val
    orig_build_round = train_perceptual_net.build_or_load_train_round

    def _fast_build_val(*args, **kwargs):
        kwargs["target_val_patches"] = 6
        kwargs["min_synthetic_per_hdr"] = 2
        return orig_build_val(*args, **kwargs)

    def _fast_build_round(*args, **kwargs):
        kwargs["target_round_patches"] = 6
        kwargs["min_synthetic_per_hdr"] = 2
        return orig_build_round(*args, **kwargs)

    monkeypatch.setattr(train_perceptual_net, "build_or_load_fixed_val", _fast_build_val)
    monkeypatch.setattr(train_perceptual_net, "build_or_load_train_round", _fast_build_round)

    # Val(EMA): epoch 1 improves (0.50 -> best), epochs 2 & 3 stagnate (0.5005, 0.5002 -> >= best - 0.002)
    val_seq_stagnation = iter([(0.50, 80.0, 0.0), (0.5005, 80.0, 0.0), (0.5002, 80.0, 0.0), (0.5001, 80.0, 0.0)])
    monkeypatch.setattr(
        train_perceptual_net,
        "_evaluate_loader_ema",
        lambda *_args, **_kwargs: next(val_seq_stagnation),
    )

    cancel_calls: List[int] = []
    orig_cancel = train_perceptual_net._RoundPrefetcher.cancel_pending

    def _spy_cancel(self: train_perceptual_net._RoundPrefetcher) -> None:
        cancel_calls.append(1)
        orig_cancel(self)

    monkeypatch.setattr(train_perceptual_net._RoundPrefetcher, "cancel_pending", _spy_cancel)

    export_calls: List[int] = []
    orig_export = train_perceptual_net._export_onnx_atomic

    def _spy_export(net: train_perceptual_net.IAV1PerceptualNet, path: Path) -> None:
        export_calls.append(1)
        orig_export(net, path)

    monkeypatch.setattr(train_perceptual_net, "_export_onnx_atomic", _spy_export)

    rc = train_perceptual_net.main(
        [
            "--device", "cpu",
            "--epochs", "0",
            "--epochs-per-round", "1",
            "--batch-size", "4",
            "--custom-dir", str(custom_dir),
            "--cache-dir", str(cache_dir),
            "--max-cache-gb", "0.25",
            "--checkpoint", str(ckpt_path),
            "--save-pt", str(pt_path),
            "--export-onnx", str(onnx_path),
            "--stop-file", str(stop_file),
            "--early-stop-patience-rounds", "2",
            "--early-stop-min-delta", "0.002",
            "--overfit-gap", "0.25",
            "--seed", "31",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "[EARLY STOP]" in out
    assert "sin mejora" in out
    assert len(cancel_calls) >= 1
    assert len(export_calls) == 1  # Only exported on epoch 1 (best); preserved intact on early stop
    assert onnx_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt["epoch"]) == 3
    assert int(ckpt["epochs_without_improvement"]) == 2
    assert bool(ckpt["early_stopped"]) is True

    # Manual resume after Early Stop must reset counters so training does not stop immediately on epoch 4
    val_seq_resume = iter([(0.51, 80.0, 0.0)])
    monkeypatch.setattr(
        train_perceptual_net,
        "_evaluate_loader_ema",
        lambda *_args, **_kwargs: next(val_seq_resume),
    )
    resumed_losses = train_perceptual_net.train_pytorch(
        epochs=1,
        epochs_per_round=1,
        batch_size=4,
        device="cpu",
        save_pt=pt_path,
        export_onnx=None,
        checkpoint_path=ckpt_path,
        resume=True,
        stop_file=stop_file,
        custom_dir=custom_dir,
        cache_dir=cache_dir,
        max_cache_gb=0.25,
        target_val_patches=6,
        target_round_patches=6,
        early_stop_patience_rounds=2,
        early_stop_min_delta=0.002,
        overfit_gap=0.25,
        augment=False,
    )
    out_resume = capsys.readouterr().out
    assert len(resumed_losses) == 1
    assert "Resetting Early Stop counters" in out_resume
    assert "[EARLY STOP]" not in out_resume
    ckpt_resumed = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt_resumed["epoch"]) == 4
    assert int(ckpt_resumed["epochs_without_improvement"]) == 1
    assert bool(ckpt_resumed["early_stopped"]) is False

    # 2) Overfit gap test: val_loss - train_loss > overfit_gap sustained for 2 rounds (2 * epochs_per_round)
    samples = train_perceptual_net._build_training_samples(num_samples=8, width=256, height=256, seed=77)
    ckpt_overfit = tmp_path / "checkpoints" / "overfit_ckpt.pt"
    pt_overfit = tmp_path / "overfit.pt"
    # Epoch 1: sets best_val_loss = 1.0; Epochs 2 & 3: huge val_loss = 100.0 -> (val - train) >> 0.25 for 2 rounds (epr=1)
    val_seq_overfit = iter([(1.0, 80.0, 0.0), (100.0, 80.0, 0.0), (101.0, 80.0, 0.0), (102.0, 80.0, 0.0)])
    monkeypatch.setattr(
        train_perceptual_net,
        "_evaluate_loader_ema",
        lambda *_args, **_kwargs: next(val_seq_overfit),
    )
    overfit_losses = train_perceptual_net.train_pytorch(
        samples=samples,
        epochs=0,
        epochs_per_round=1,
        batch_size=4,
        device="cpu",
        save_pt=pt_overfit,
        export_onnx=None,
        checkpoint_path=ckpt_overfit,
        resume=False,
        stop_file=stop_file,
        early_stop_patience_rounds=10,
        early_stop_min_delta=0.002,
        overfit_gap=0.25,
        augment=False,
    )
    out_overfit = capsys.readouterr().out
    assert len(overfit_losses) == 3
    assert "[EARLY STOP]" in out_overfit
    assert "Sobreajuste detectado" in out_overfit
    ckpt_ov = torch.load(ckpt_overfit, map_location="cpu", weights_only=False)
    assert int(ckpt_ov["overfit_streak"]) == 2
    assert bool(ckpt_ov["early_stopped"]) is True


def test_legacy_checkpoint_compatibility_without_early_stop_fields(tmp_path: Path) -> None:
    """Verify loading an older last_checkpoint.pt lacking early-stop fields succeeds cleanly."""
    torch = pytest.importorskip("torch")

    samples = train_perceptual_net._build_training_samples(num_samples=8, width=256, height=256, seed=55)
    legacy_ckpt = tmp_path / "checkpoints" / "last_checkpoint.pt"
    legacy_ckpt.parent.mkdir(parents=True, exist_ok=True)
    net = train_perceptual_net.IAV1PerceptualNet()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

    # Save legacy payload WITHOUT epochs_without_improvement, overfit_streak, early_stopped, custom_samples_count
    torch.save(
        {
            "round_idx": 3,
            "epoch": 24,
            "best_val_loss": 0.42,
            "model_state_dict": net.state_dict(),
            "ema_state_dict": net.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": None,
            "scaler_state_dict": None,
        },
        legacy_ckpt,
    )

    losses = train_perceptual_net.train_pytorch(
        samples=samples,
        epochs=1,
        epochs_per_round=8,
        batch_size=4,
        device="cpu",
        save_pt=tmp_path / "legacy_model.pt",
        export_onnx=None,
        checkpoint_path=legacy_ckpt,
        resume=True,
        stop_file=tmp_path / "STOP_TRAINING",
        early_stop_patience_rounds=6,
        augment=False,
    )
    assert len(losses) == 1
    upgraded = torch.load(legacy_ckpt, map_location="cpu", weights_only=False)
    assert int(upgraded["epoch"]) == 25
    assert "epochs_without_improvement" in upgraded
    assert "overfit_streak" in upgraded
    assert bool(upgraded["early_stopped"]) is False


def test_trainer_gui_early_stop_control_and_status_banner() -> None:
    """Verify Early Stop CLI flag forwarding and COMPLETADO (EARLY STOP) banner parsing in trainer_gui."""
    cmd = trainer_gui.build_trainer_command(
        python_exe=Path("python.exe"),
        device="cuda",
        epochs=0,
        epochs_per_round=8,
        batch_size=64,
        max_cache_gb=4.0,
        early_stop_patience_rounds=6,
    )
    assert "--early-stop-patience-rounds" in cmd
    idx = cmd.index("--early-stop-patience-rounds")
    assert cmd[idx + 1] == "6"

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No GUI display available: {exc}")

    root.withdraw()
    try:
        app = trainer_gui.TrainerStudioApp(root, autostart=False)
        assert app.early_stop_rounds_var.get() == "6"
        app._handle_telemetry_line(
            "[EARLY STOP] Val(EMA) sin mejora >= 0.0020 durante 48 épocas (6 rondas). Checkpoint guardado."
        )
        assert app.early_stopped is True
        assert app.status_var.get() == trainer_gui.STATE_EARLY_STOP
        assert app.status_var.get() == "COMPLETADO (EARLY STOP)"
        assert app.status_badge.cget("bg") == app.BLUE
    finally:
        root.destroy()
