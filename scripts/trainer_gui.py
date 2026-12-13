"""IAV1 Trainer Studio — Native AMOLED Desktop App (pywebview + HTTP API) & Tkinter fallback.

Author: YayanOG

Features:
- Native desktop window via ``pywebview`` (``--desktop`` default, matching IAV1 Studio Pro)
  with ``--browser``, ``--server-only``, and legacy ``--tk`` fallbacks.
- Local HTTP ``/api/*`` controller managing ``scripts/train_perceptual_net.py`` subprocess
  with real-time telemetry streaming, loss history tracking, Early Stopping patience readout,
  GPU/VRAM diagnostics, dataset validation, and ONNX compatibility verification.
- Safe graceful stop via ``temp/STOP_TRAINING`` plus full process-tree termination on force
  stop or window close ``X`` so no orphan GPU/FFmpeg processes remain.
"""

from __future__ import annotations

import argparse
import gc
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import traceback
import urllib.parse
import uuid
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import __version__ as IAV1_VERSION
from src.dataset.auto_dataset import DEFAULT_CUSTOM_DIR
from src.dataset.patch_cache import (
    DEFAULT_PATCH_CACHE_DIR,
    SUPPORTED_CUSTOM_EXTENSIONS,
    discover_custom_media,
)

TRAIN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "train_perceptual_net.py"
TRAINER_UI_DIR = PROJECT_ROOT / "src" / "trainer_ui"
DEFAULT_STOP_FILE = PROJECT_ROOT / "temp" / "STOP_TRAINING"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "last_checkpoint.pt"
DEFAULT_ONNX_PATH = PROJECT_ROOT / "models" / "iav1_perceptual_v02.onnx"
DEFAULT_ERROR_LOG = PROJECT_ROOT / "temp" / "trainer_gui_error.log"

_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

STATE_READY = "PAUSADO / LISTO"
STATE_VAL_FIXED = "CONSTRUYENDO VALIDACIÓN FIJA"
STATE_ORACLE_ROUND_PREFIX = "ORÁCULO AV1 + RONDA"
STATE_TRAINING = "ENTRENANDO EN GPU"
STATE_TRAINING_PREFETCH_PREFIX = "ENTRENANDO EN GPU (+ PREFETCH R"
STATE_STOPPING = "DETENIENDO DE FORMA SEGURA..."
STATE_EARLY_STOP = "COMPLETADO (EARLY STOP)"
STATE_ERROR = "ERROR EN ENTRENAMIENTO"

_TELEMETRY_V2_RE = re.compile(
    r"\[ROUND\s+(?P<round>\d+)\s+\|\s+PATCHES\s+(?P<patches>\d+)\s+\|\s+CACHE\s+(?P<cache_gb>[0-9.]+)\s+GB\]\s+"
    r"\[EPOCH\s+(?P<epoch>\d+)\]\s+"
    r"Train:\s+(?P<train>[0-9.]+)\s+\|\s+"
    r"Val\(EMA\):\s+(?P<val>[0-9.]+)\s+\|\s+"
    r"Best:\s+(?P<best>[0-9.inf]+)\s+\|\s+"
    r"Mean dQP:\s+(?P<dqp>[+-]?[0-9.]+)\s+\|\s+"
    r"Acc:\s+(?P<acc>[0-9.]+)%\s+\|\s+"
    r"LR:\s+(?P<lr>[0-9.eE+-]+)\s+\|\s+"
    r"VRAM:\s+(?P<vram>[0-9.]+)\s*MB"
    r"(?:\s+\|\s+Patience:\s+(?P<patience_cur>\d+)/(?P<patience_max>\d+))?"
)

_EPOCH_LEGACY_RE = re.compile(
    r"\[EPOCH\s+(?P<epoch>\d+)\]\s+"
    r"Train:\s+(?P<train>[0-9.]+)\s+\|\s+"
    r"Val(?:\(EMA\))?:\s+(?P<val>[0-9.]+)\s+\|\s+"
    r"Best:\s+(?P<best>[0-9.inf]+)\s+\|\s+"
    r"Mean dQP:\s+(?P<dqp>[+-]?[0-9.]+)\s+\|\s+"
    r"Acc:\s+(?P<acc>[0-9.]+)%\s+\|\s+"
    r"(?:LR:\s+(?P<lr>[0-9.eE+-]+)\s+\|\s+)?"
    r"VRAM:\s+(?P<vram>[0-9.]+)\s*MB"
)

_RESUME_RE = re.compile(
    r"\[RESUME\]\s+Loaded checkpoint at (?:round\s+(?P<round>\d+),\s+)?epoch\s+(?P<epoch>\d+)\s+"
    r"\(best val_loss:\s+(?P<best>[0-9.inf]+)\)"
)

_ROUND_EXTRACT_RE = re.compile(r"\[ROUND\s+(?P<round>\d+)\]")
_PREFETCH_START_RE = re.compile(r"\[PREFETCH\]\s+Construyendo Ronda\s+(?P<round>\d+)")
_PREFETCH_DONE_RE = re.compile(r"\[PREFETCH\]\s+Ronda\s+(?P<round>\d+)\s+(?:lista|completada)")


def parse_telemetry_line(line: str) -> Optional[Dict[str, str]]:
    """Parse structured telemetry from a trainer stdout line."""
    m2 = _TELEMETRY_V2_RE.search(line)
    if m2:
        return {k: v for k, v in m2.groupdict().items() if v is not None}
    m1 = _EPOCH_LEGACY_RE.search(line)
    if m1:
        return {k: v for k, v in m1.groupdict().items() if v is not None}
    r = _RESUME_RE.search(line)
    if r:
        return {k: v for k, v in r.groupdict().items() if v is not None}
    return None


def validate_trainer_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize Trainer Studio start parameters."""
    device = str(params.get("device") or "auto").strip().lower()
    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Dispositivo inválido (auto/cuda/cpu): {device}")

    try:
        max_cache_gb = float(params.get("max_cache_gb", 4.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Límite de caché (GB) inválido.") from exc
    if not (0.25 <= max_cache_gb <= 64.0):
        raise ValueError(f"Límite de caché fuera de rango (0.25..64.0 GB): {max_cache_gb}")

    try:
        epochs_per_round = int(params.get("epochs_per_round", 8))
    except (TypeError, ValueError) as exc:
        raise ValueError("Épocas por ronda inválido.") from exc
    if not (1 <= epochs_per_round <= 100):
        raise ValueError(f"Épocas por ronda fuera de rango (1..100): {epochs_per_round}")

    try:
        batch_size = int(params.get("batch_size", 64))
    except (TypeError, ValueError) as exc:
        raise ValueError("Batch Size inválido.") from exc
    if not (1 <= batch_size <= 512):
        raise ValueError(f"Batch Size fuera de rango (1..512): {batch_size}")

    try:
        epochs = int(params.get("epochs", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Épocas totales inválido.") from exc
    if not (0 <= epochs <= 100000):
        raise ValueError(f"Épocas fuera de rango (0..100000): {epochs}")

    try:
        early_stop_rounds = int(params.get("early_stop_patience_rounds", 6))
    except (TypeError, ValueError) as exc:
        raise ValueError("Paciencia de Early Stop inválida.") from exc
    if not (0 <= early_stop_rounds <= 100):
        raise ValueError(f"Early Stop (rondas) fuera de rango (0..100): {early_stop_rounds}")

    reset = bool(params.get("reset", False))
    if reset and not bool(params.get("confirm_reset", False)):
        raise ValueError("Se requiere confirmación explícita (confirm_reset=true) para reiniciar la IA desde cero.")

    return {
        "device": device,
        "max_cache_gb": round(max_cache_gb, 2),
        "epochs_per_round": epochs_per_round,
        "batch_size": batch_size,
        "epochs": epochs,
        "early_stop_patience_rounds": early_stop_rounds,
        "rebuild_cache": bool(params.get("rebuild_cache", False)),
        "reset": reset,
        "resume": not reset,
    }


def build_trainer_command(
    python_exe: Path | str,
    device: str = "cuda",
    epochs: int = 0,
    epochs_per_round: int = 8,
    batch_size: int = 64,
    max_cache_gb: float = 4.0,
    early_stop_patience_rounds: int = 6,
    resume: bool = True,
    rebuild_cache: bool = False,
    reset: bool = False,
    stop_file: Path = DEFAULT_STOP_FILE,
    custom_dir: Path = DEFAULT_CUSTOM_DIR,
    cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
    checkpoint_path: Optional[Path] = None,
    export_onnx: Optional[Path] = None,
) -> List[str]:
    """Build the CLI command list for launching ``scripts/train_perceptual_net.py``."""
    cmd = [
        str(python_exe),
        "-u",
        str(TRAIN_SCRIPT_PATH),
        "--device",
        str(device),
        "--epochs",
        str(int(epochs)),
        "--epochs-per-round",
        str(max(1, int(epochs_per_round))),
        "--batch-size",
        str(max(1, int(batch_size))),
        "--max-cache-gb",
        f"{float(max_cache_gb):.2f}",
        "--early-stop-patience-rounds",
        str(max(0, int(early_stop_patience_rounds))),
        "--custom-dir",
        str(custom_dir),
        "--cache-dir",
        str(cache_dir),
        "--stop-file",
        str(stop_file),
    ]
    if checkpoint_path is not None:
        cmd.extend(["--checkpoint", str(checkpoint_path)])
    if export_onnx is not None:
        cmd.extend(["--export-onnx", str(export_onnx)])
    if resume and not reset:
        cmd.append("--resume")
    if rebuild_cache:
        cmd.append("--rebuild-cache")
    if reset:
        cmd.append("--reset")
    return cmd


def _resolve_python_executable() -> Path:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return venv_py
    return Path(sys.executable)


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate subprocess and all child processes (FFmpeg/SVT-AV1 oracle workers)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_NO_WINDOW_FLAGS,
                timeout=5.0,
                check=False,
            )
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            return
        except Exception:
            pass
    try:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    except OSError:
        pass


def inspect_dataset_folder(custom_dir: Path = DEFAULT_CUSTOM_DIR) -> Dict[str, Any]:
    """Validate and inspect ``custom_samples/`` without modifying files."""
    folder = Path(custom_dir)
    exists = folder.is_dir()
    files: List[Dict[str, Any]] = []
    total_bytes = 0
    if exists:
        ext_set = set(SUPPORTED_CUSTOM_EXTENSIONS)
        for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in ext_set:
                try:
                    sz = p.stat().st_size
                except OSError:
                    sz = 0
                total_bytes += sz
                files.append(
                    {
                        "name": p.name,
                        "ext": p.suffix.lower(),
                        "size_mb": round(sz / (1024 * 1024), 2),
                    }
                )
    return {
        "path": str(folder),
        "exists": exists,
        "count": len(files),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files[:50],
        "warning": (
            None
            if len(files) > 0
            else "No hay clips en custom_samples/. El entrenador usará parches sintéticos 10-bit SDR/HDR10/HLG como respaldo."
        ),
    }


def get_gpu_info() -> Dict[str, Any]:
    """Probe CUDA GPU availability and total VRAM without allocating heavy tensors."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_mb = round(props.total_memory / (1024 * 1024), 0)
            return {
                "cuda_available": True,
                "name": str(props.name),
                "vram_total_mb": int(total_mb),
                "label": f"{props.name} ({int(total_mb)} MB VRAM)",
            }
    except Exception:
        pass
    return {
        "cuda_available": False,
        "name": "CPU",
        "vram_total_mb": 0,
        "label": "CPU (CUDA no disponible)",
    }


def get_checkpoint_and_model_summary(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
) -> Dict[str, Any]:
    """Inspect existing checkpoint and active ONNX model metadata safely."""
    ckpt_info: Dict[str, Any] = {
        "exists": checkpoint_path.is_file(),
        "path": str(checkpoint_path),
        "round_idx": None,
        "epoch": None,
        "best_val_loss": None,
        "epochs_without_improvement": None,
        "early_stopped": False,
        "updated_display": None,
        "error": None,
    }
    if checkpoint_path.is_file():
        try:
            st = checkpoint_path.stat()
            ckpt_info["updated_display"] = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            import torch  # type: ignore[import-not-found]

            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                ckpt_info["round_idx"] = int(ckpt.get("round_idx", 0))
                ckpt_info["epoch"] = int(ckpt.get("epoch", 0))
                bvl = ckpt.get("best_val_loss")
                ckpt_info["best_val_loss"] = round(float(bvl), 4) if bvl is not None and float(bvl) < 1e9 else None
                ckpt_info["epochs_without_improvement"] = int(ckpt.get("epochs_without_improvement", 0))
                ckpt_info["early_stopped"] = bool(ckpt.get("early_stopped", False))
        except Exception as exc:
            ckpt_info["error"] = f"Checkpoint ilegible: {exc}"

    onnx_info: Dict[str, Any] = {
        "exists": onnx_path.is_file(),
        "path": str(onnx_path),
        "filename": onnx_path.name,
        "size_mb": 0.0,
        "updated_display": None,
    }
    if onnx_path.is_file():
        try:
            st = onnx_path.stat()
            onnx_info["size_mb"] = round(st.st_size / (1024 * 1024), 2)
            onnx_info["updated_display"] = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            pass

    return {"checkpoint": ckpt_info, "onnx": onnx_info}


# ---------------------------------------------------------------------------
# Subprocess Job Manager & Local HTTP Server (matching IAV1 Studio Pro)
# ---------------------------------------------------------------------------


class TrainerJobManager:
    """Thread-safe controller for continuous GPU training subprocess & live telemetry."""

    def __init__(
        self,
        *,
        custom_dir: Path = DEFAULT_CUSTOM_DIR,
        cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
        stop_file: Path = DEFAULT_STOP_FILE,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        python_exe: Optional[Path] = None,
    ) -> None:
        self.custom_dir = Path(custom_dir)
        self.cache_dir = Path(cache_dir)
        self.stop_file = Path(stop_file)
        self.checkpoint_path = Path(checkpoint_path)
        self.onnx_path = Path(onnx_path)
        self.python_exe = Path(python_exe) if python_exe is not None else _resolve_python_executable()

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._log_seq = 0
        self._prefetch_round: Optional[str] = None
        self._stop_requested = False
        self._early_stopped = False
        self._gpu_info = get_gpu_info()
        self._dataset_info = inspect_dataset_folder(self.custom_dir)
        self._model_summary = get_checkpoint_and_model_summary(self.checkpoint_path, self.onnx_path)

        ckpt = self._model_summary["checkpoint"]
        init_round = str(ckpt["round_idx"]) if ckpt["round_idx"] is not None else "0"
        init_epoch = str(ckpt["epoch"]) if ckpt["epoch"] is not None else "0"
        init_best = f"{ckpt['best_val_loss']:.4f}" if ckpt["best_val_loss"] is not None else "—"

        self._state: Dict[str, Any] = {
            "running": False,
            "status_banner": STATE_READY,
            "status_tone": "idle",
            "started_at": None,
            "elapsed_sec": 0.0,
            "round": init_round,
            "epoch": init_epoch,
            "patches": "—",
            "cache_gb": "—",
            "train_loss": "—",
            "val_loss": "—",
            "best_val_loss": init_best,
            "mean_dqp": "—",
            "acc": "—",
            "lr": "—",
            "vram_mb": "—",
            "patience_cur": int(ckpt["epochs_without_improvement"] or 0),
            "patience_max": 48,
            "early_stop_rounds": 6,
            "epochs_per_round": 8,
            "last_exit_code": None,
            "error": None,
            "loss_history": [],
            "logs": [],
            "log_count": 0,
        }
        if ckpt["exists"]:
            self._append_log(
                f"[INFO] Checkpoint listo para reanudar: Ronda {init_round}, Época {init_epoch}, Mejor Val {init_best}"
            )
        else:
            self._append_log("[INFO] Sin checkpoint previo: se iniciará entrenamiento nuevo (Ronda 0).")

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self._state["logs"].append(clean)
            if len(self._state["logs"]) > 600:
                self._state["logs"] = self._state["logs"][-600:]
            self._log_seq += 1
            self._state["log_count"] = self._log_seq

    def rescan_dataset(self) -> Dict[str, Any]:
        info = inspect_dataset_folder(self.custom_dir)
        with self._lock:
            self._dataset_info = info
        self._append_log(
            f"[DATASET] Reescaneo de {self.custom_dir.name}/: {info['count']} archivo(s) ({info['total_size_mb']} MB)."
        )
        return info

    def get_status(self, since_log: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["log_count"] = self._log_seq
            if since_log is not None and since_log == self._log_seq:
                snap["logs"] = None
            else:
                snap["logs"] = list(self._state["logs"])
            snap["loss_history"] = list(self._state["loss_history"])
            if snap["running"] and snap["started_at"]:
                snap["elapsed_sec"] = round(time.time() - snap["started_at"], 1)
            snap["gpu"] = dict(self._gpu_info)
            snap["dataset"] = dict(self._dataset_info)
            snap["checkpoint"] = dict(self._model_summary["checkpoint"])
            snap["onnx"] = dict(self._model_summary["onnx"])
            return snap

    def _classify_tone(self, banner: str) -> str:
        if banner == STATE_TRAINING or banner.startswith(STATE_TRAINING_PREFETCH_PREFIX):
            return "training"
        if banner == STATE_EARLY_STOP:
            return "early_stop"
        if banner in (STATE_STOPPING, STATE_ERROR):
            return "danger"
        if banner == STATE_VAL_FIXED or banner.startswith(STATE_ORACLE_ROUND_PREFIX):
            return "oracle"
        return "idle"

    def _process_output_line(self, line: str) -> None:
        self._append_log(line)
        with self._lock:
            if "[ERROR]" in line or "[ERROR][VRAM]" in line:
                self._state["error"] = line.strip()
            if "[EARLY STOP]" in line:
                self._prefetch_round = None
                self._early_stopped = True
                self._state["status_banner"] = STATE_EARLY_STOP
                self._state["status_tone"] = "early_stop"
            elif "[STOP]" in line:
                self._prefetch_round = None
                self._state["status_banner"] = STATE_STOPPING
                self._state["status_tone"] = "danger"
            elif not self._stop_requested and not self._early_stopped:
                pm_start = _PREFETCH_START_RE.search(line)
                pm_done = _PREFETCH_DONE_RE.search(line)
                if pm_start:
                    self._prefetch_round = pm_start.group("round")
                    banner = f"{STATE_TRAINING_PREFETCH_PREFIX}{self._prefetch_round})"
                    self._state["status_banner"] = banner
                    self._state["status_tone"] = self._classify_tone(banner)
                elif pm_done:
                    self._prefetch_round = None
                    self._state["status_banner"] = STATE_TRAINING
                    self._state["status_tone"] = "training"
                elif "[VAL_FIXED]" in line:
                    self._state["status_banner"] = STATE_VAL_FIXED
                    self._state["status_tone"] = "oracle"
                elif "[EPOCH " in line:
                    banner = (
                        f"{STATE_TRAINING_PREFETCH_PREFIX}{self._prefetch_round})"
                        if self._prefetch_round is not None
                        else STATE_TRAINING
                    )
                    self._state["status_banner"] = banner
                    self._state["status_tone"] = "training"
                elif "[ROUND " in line and ("[ORACLE]" in line or "Construyendo" in line or "Rotando" in line):
                    rm = _ROUND_EXTRACT_RE.search(line)
                    rnum = rm.group("round") if rm else str(self._state["round"])
                    if not (self._prefetch_round is not None and rnum == self._prefetch_round and "Rotando" not in line):
                        self._state["round"] = rnum
                        banner = f"{STATE_ORACLE_ROUND_PREFIX} {rnum}"
                        self._state["status_banner"] = banner
                        self._state["status_tone"] = "oracle"
                elif "[TRAIN]" in line or "[RESUME]" in line:
                    self._state["status_banner"] = STATE_TRAINING
                    self._state["status_tone"] = "training"

            parsed = parse_telemetry_line(line)
            if parsed:
                if "round" in parsed:
                    self._state["round"] = parsed["round"]
                if "patches" in parsed:
                    self._state["patches"] = parsed["patches"]
                if "cache_gb" in parsed:
                    self._state["cache_gb"] = parsed["cache_gb"]
                if "epoch" in parsed:
                    self._state["epoch"] = parsed["epoch"]
                if "train" in parsed:
                    self._state["train_loss"] = parsed["train"]
                if "val" in parsed:
                    self._state["val_loss"] = parsed["val"]
                if "best" in parsed:
                    self._state["best_val_loss"] = parsed["best"]
                if "dqp" in parsed:
                    self._state["mean_dqp"] = parsed["dqp"]
                if "acc" in parsed:
                    self._state["acc"] = f"{parsed['acc']}%"
                if "lr" in parsed:
                    self._state["lr"] = parsed["lr"]
                if "vram" in parsed:
                    self._state["vram_mb"] = f"{parsed['vram']} MB"
                if "patience_cur" in parsed:
                    self._state["patience_cur"] = int(parsed["patience_cur"])
                if "patience_max" in parsed:
                    self._state["patience_max"] = int(parsed["patience_max"])

                if "epoch" in parsed and "train" in parsed and "val" in parsed:
                    try:
                        pt = {
                            "epoch": int(parsed["epoch"]),
                            "train": float(parsed["train"]),
                            "val": float(parsed["val"]),
                            "best": float(parsed["best"]) if "best" in parsed and parsed["best"] != "inf" else None,
                        }
                        self._state["loss_history"].append(pt)
                        if len(self._state["loss_history"]) > 400:
                            self._state["loss_history"] = self._state["loss_history"][-400:]
                    except ValueError:
                        pass

    def start(self, raw_params: Dict[str, Any]) -> Dict[str, Any]:
        cfg = validate_trainer_params(raw_params)
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Ya hay un entrenamiento en curso. Detén el actual primero.")

        self.stop_file.unlink(missing_ok=True)
        self._dataset_info = inspect_dataset_folder(self.custom_dir)

        cmd = build_trainer_command(
            python_exe=self.python_exe,
            device=cfg["device"],
            epochs=cfg["epochs"],
            epochs_per_round=cfg["epochs_per_round"],
            batch_size=cfg["batch_size"],
            max_cache_gb=cfg["max_cache_gb"],
            early_stop_patience_rounds=cfg["early_stop_patience_rounds"],
            resume=cfg["resume"],
            rebuild_cache=cfg["rebuild_cache"],
            reset=cfg["reset"],
            stop_file=self.stop_file,
            custom_dir=self.custom_dir,
            cache_dir=self.cache_dir,
            checkpoint_path=self.checkpoint_path,
            export_onnx=self.onnx_path,
        )

        val_manifest = self.cache_dir / "val_fixed" / "manifest.json"
        init_banner = (
            STATE_VAL_FIXED
            if (cfg["rebuild_cache"] or not val_manifest.is_file())
            else f"{STATE_ORACLE_ROUND_PREFIX} {self._state['round']}"
        )

        with self._lock:
            self._stop_requested = False
            self._early_stopped = False
            self._prefetch_round = None
            self._log_seq += 1
            self._state.update(
                running=True,
                status_banner=init_banner,
                status_tone=self._classify_tone(init_banner),
                started_at=time.time(),
                elapsed_sec=0.0,
                error=None,
                last_exit_code=None,
                early_stop_rounds=cfg["early_stop_patience_rounds"],
                epochs_per_round=cfg["epochs_per_round"],
                patience_max=cfg["early_stop_patience_rounds"] * cfg["epochs_per_round"],
            )
            if cfg["reset"]:
                self._state["loss_history"] = []
                self._state["round"] = "0"
                self._state["epoch"] = "0"
                self._state["best_val_loss"] = "—"
                self._state["patience_cur"] = 0

        self._append_log(f"[LAUNCH] {subprocess.list2cmdline(cmd)}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=_NO_WINDOW_FLAGS,
        )
        with self._lock:
            self._proc = proc

        threading.Thread(target=self._watch_process, args=(proc,), name="iav1-trainer-watcher", daemon=True).start()
        return self.get_status()

    def _watch_process(self, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._process_output_line(line)
                proc.stdout.close()
        finally:
            rc = proc.wait()
            self.stop_file.unlink(missing_ok=True)
            summary = get_checkpoint_and_model_summary(self.checkpoint_path, self.onnx_path)
            with self._lock:
                self._proc = None
                self._model_summary = summary
                self._prefetch_round = None
                self._state["running"] = False
                self._state["last_exit_code"] = rc
                if self._state["started_at"]:
                    self._state["elapsed_sec"] = round(time.time() - self._state["started_at"], 1)
                if self._early_stopped and rc == 0:
                    self._state["status_banner"] = STATE_EARLY_STOP
                    self._state["status_tone"] = "early_stop"
                elif rc != 0 and not self._stop_requested:
                    self._state["status_banner"] = STATE_ERROR
                    self._state["status_tone"] = "danger"
                    if not self._state["error"]:
                        self._state["error"] = f"El entrenador finalizó con código {rc}."
                else:
                    self._state["status_banner"] = STATE_READY
                    self._state["status_tone"] = "idle"
                self._stop_requested = False
            self._append_log(f"[EXIT] Subproceso finalizado con código {rc}.")
            gc.collect()

    def stop(self, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return self.get_status()
            self._stop_requested = True
            self._state["status_banner"] = STATE_STOPPING
            self._state["status_tone"] = "danger"

        if force:
            self._append_log("[GUI] Detención forzada solicitada: terminando árbol de procesos...")
            _terminate_process_tree(proc)
            self.stop_file.unlink(missing_ok=True)
        else:
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.write_text("STOP\n", encoding="utf-8")
            self._append_log("[GUI] Señal de parada segura enviada (temp/STOP_TRAINING). Guardando checkpoint...")
        return self.get_status()

    def shutdown_clean(self, grace_sec: float = 12.0) -> None:
        """Gracefully pause training and fall back to process-tree kill on window close."""
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        self.stop(force=False)
        deadline = time.monotonic() + max(1.0, float(grace_sec))
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.15)
        if proc.poll() is None:
            _terminate_process_tree(proc)
        self.stop_file.unlink(missing_ok=True)


class TrainerServer(ThreadingHTTPServer):
    """Local HTTP server backing the AMOLED Trainer Studio desktop UI."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        *,
        ui_dir: Path = TRAINER_UI_DIR,
        custom_dir: Path = DEFAULT_CUSTOM_DIR,
        cache_dir: Path = DEFAULT_PATCH_CACHE_DIR,
        stop_file: Path = DEFAULT_STOP_FILE,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        python_exe: Optional[Path] = None,
    ) -> None:
        self.ui_dir = Path(ui_dir)
        self.custom_dir = Path(custom_dir)
        self.job_manager = TrainerJobManager(
            custom_dir=custom_dir,
            cache_dir=cache_dir,
            stop_file=stop_file,
            checkpoint_path=checkpoint_path,
            onnx_path=onnx_path,
            python_exe=python_exe,
        )
        super().__init__(server_address, TrainerRequestHandler)


class TrainerRequestHandler(BaseHTTPRequestHandler):
    """HTTP API & static asset handler for IAV1 Trainer Studio."""

    server: TrainerServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, file_path: Path, content_type: Optional[str] = None) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Archivo no encontrado"}, status=HTTPStatus.NOT_FOUND)
            return
        ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        raw = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Content-Length inválido.") from exc
        if length < 0 or length > 1024 * 1024:
            raise ValueError("Cuerpo JSON fuera de límite.")
        if length == 0:
            return {}
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("El cuerpo JSON debe ser un objeto.")
        return data

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            self._send_file(self.server.ui_dir / "index.html", "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            if not _SAFE_FILENAME_RE.match(rel):
                self._send_json({"error": "Nombre de recurso inválido"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_file(self.server.ui_dir / rel)
            return

        if path.startswith("/assets/"):
            rel = path[len("/assets/") :]
            if not _SAFE_FILENAME_RE.match(rel):
                self._send_json({"error": "Nombre de recurso inválido"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_file(PROJECT_ROOT / "assets" / rel)
            return

        if path == "/api/health":
            self._send_json({"ok": True, "app": "IAV1 Trainer Studio", "version": IAV1_VERSION, "author": "YayanOG"})
            return

        if path == "/api/status":
            qs = urllib.parse.parse_qs(parsed.query)
            since_raw = qs.get("since_log", [None])[0]
            since_log: Optional[int] = None
            if since_raw is not None:
                try:
                    since_log = int(since_raw)
                except ValueError:
                    since_log = None
            self._send_json(self.server.job_manager.get_status(since_log=since_log))
            return

        if path == "/api/samples":
            self._send_json(inspect_dataset_folder(self.server.custom_dir))
            return

        self._send_json({"error": f"Ruta no encontrada: {path}"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except (json.JSONDecodeError, ValueError) as exc:
            self._send_json({"error": f"JSON inválido: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/api/samples/rescan":
                self._send_json(self.server.job_manager.rescan_dataset())
                return

            if path == "/api/train/start":
                st = self.server.job_manager.start(body)
                self._send_json(st, status=HTTPStatus.ACCEPTED)
                return

            if path == "/api/train/stop":
                st = self.server.job_manager.stop(force=bool(body.get("force", False)))
                self._send_json(st)
                return

            if path == "/api/open-folder":
                kind = str(body.get("kind") or "samples").strip().lower()
                target = self.server.custom_dir if kind == "samples" else (PROJECT_ROOT / "models")
                target.mkdir(parents=True, exist_ok=True)
                if sys.platform == "win32":
                    os.startfile(str(target.resolve()))  # type: ignore[attr-defined]
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", str(target.resolve())])
                else:
                    subprocess.Popen(["xdg-open", str(target.resolve())])
                self._send_json({"opened": str(target.resolve())})
                return

            self._send_json({"error": f"Ruta no encontrada: {path}"}, status=HTTPStatus.NOT_FOUND)
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
        except (ValueError, RuntimeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_trainer_server(host: str = "127.0.0.1", port: int = 0, **kwargs: Any) -> TrainerServer:
    """Create a configured TrainerServer bound to a free local port."""
    return TrainerServer((host, port), **kwargs)


def _find_app_browser() -> Optional[Path]:
    candidates: List[Path] = []
    for env_var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        base = os.environ.get(env_var)
        if not base:
            continue
        b = Path(base)
        candidates.extend(
            [
                b / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                b / "Google" / "Chrome" / "Application" / "chrome.exe",
            ]
        )
    for c in candidates:
        if c.is_file():
            return c
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def launch_trainer_window(
    url: str,
    server: TrainerServer,
    *,
    use_browser: bool = False,
    webview_module: Any = None,
    server_thread: Optional[threading.Thread] = None,
) -> str:
    """Launch IAV1 Trainer Studio in native pywebview desktop mode (or --browser fallback)."""
    if not use_browser:
        wv = webview_module
        if wv is None:
            try:
                import webview as _wv  # type: ignore[import-not-found]

                wv = _wv
            except ImportError:
                wv = None

        if wv is not None:
            window = wv.create_window(
                "IAV1 Trainer Studio",
                url,
                width=1260,
                height=840,
                min_size=(960, 660),
                background_color="#000000",
            )

            def _on_closed() -> None:
                server.job_manager.shutdown_clean(grace_sec=10.0)

            events = getattr(window, "events", None)
            closed_event = getattr(events, "closed", None) if events is not None else None
            if closed_event is not None:
                try:
                    closed_event += _on_closed
                except Exception:
                    pass

            if sys.platform == "win32":
                try:
                    wv.start(gui="edgechromium")
                except TypeError:
                    wv.start()
            else:
                wv.start()
            return "desktop"

    browser = _find_app_browser()
    if browser is not None:
        with tempfile.TemporaryDirectory(prefix="iav1_trainer_profile_") as profile_dir:
            proc = subprocess.Popen(
                [
                    str(browser),
                    f"--app={url}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1260,840",
                    "--no-first-run",
                    "--no-default-browser-check",
                ]
            )
            proc.wait()
    else:
        webbrowser.open(url)
        print(f"IAV1 Trainer Studio disponible en {url} (Ctrl+C para salir)")
        while server_thread is None or server_thread.is_alive():
            time.sleep(0.5)
    return "browser"


# ---------------------------------------------------------------------------
# Legacy Tkinter Controller (100% backward-compatible fallback & tests)
# ---------------------------------------------------------------------------


class TrainerStudioApp:
    """AMOLED-theme Tkinter fallback controller for continuous IAV1-PerceptualNet GPU training."""

    BG = "#000000"
    SURFACE = "#0a0a0e"
    SURFACE_ALT = "#101016"
    BORDER = "#1d1d26"
    FG = "#f4f4f7"
    MUTED = "#9494a3"
    GREEN = "#10b981"
    GREEN_HOVER = "#059669"
    RED = "#ef4444"
    AMBER = "#f59e0b"
    BLUE = "#0ea5e9"

    def __init__(self, root: tk.Tk, autostart: bool = False) -> None:
        self.root = root
        self.root.title("IAV1 Trainer Studio — v0.2 Oráculo AV1 + RTX CUDA")
        self.root.geometry("1040x740")
        self.root.minsize(920, 620)
        self.root.configure(bg=self.BG)

        self.proc: Optional[subprocess.Popen[str]] = None
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.is_closing = False
        self.stop_requested = False
        self.early_stopped = False
        self._close_deadline_ms = 0
        self._prefetch_round: Optional[str] = None

        # Controls
        self.status_var = tk.StringVar(value=STATE_READY)
        self.sample_count_var = tk.StringVar(value="Detectando...")
        self.rebuild_cache_var = tk.BooleanVar(value=False)
        self.reset_ai_var = tk.BooleanVar(value=False)
        self.cache_gb_var = tk.StringVar(value="4.0")
        self.epochs_per_round_var = tk.StringVar(value="8")
        self.batch_size_var = tk.StringVar(value="64")
        self.epochs_var = tk.StringVar(value="0")
        self.early_stop_rounds_var = tk.StringVar(value="6")

        # Telemetry cards
        self.round_var = tk.StringVar(value="0")
        self.patches_cache_var = tk.StringVar(value="—")
        self.epoch_var = tk.StringVar(value="0")
        self.train_loss_var = tk.StringVar(value="—")
        self.val_loss_var = tk.StringVar(value="—")
        self.best_loss_var = tk.StringVar(value="—")
        self.mean_dqp_var = tk.StringVar(value="—")
        self.vram_var = tk.StringVar(value="—")

        self._build_ui()
        self.refresh_custom_samples()
        self._sync_checkpoint_preview()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close_window)
        self.root.after(100, self._poll_queue_and_process)

        if autostart:
            self.root.after(250, self.start_training)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        header = tk.Frame(self.root, bg=self.SURFACE, bd=0, highlightthickness=1, highlightbackground=self.BORDER)
        header.pack(fill=tk.X, padx=16, pady=(14, 10))

        title_col = tk.Frame(header, bg=self.SURFACE)
        title_col.pack(side=tk.LEFT, padx=16, pady=12)
        tk.Label(
            title_col,
            text="IAV1 Trainer Studio v0.2",
            font=("Segoe UI", 16, "bold"),
            fg=self.FG,
            bg=self.SURFACE,
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Oráculo Real AV1 10-bit + Streaming Memmap + PyTorch CUDA AMP & EMA",
            font=("Segoe UI", 9),
            fg=self.MUTED,
            bg=self.SURFACE,
        ).pack(anchor="w", pady=(2, 0))

        self.status_badge = tk.Label(
            header,
            textvariable=self.status_var,
            font=("Segoe UI", 11, "bold"),
            fg="#ffffff",
            bg=self.SURFACE_ALT,
            padx=16,
            pady=10,
        )
        self.status_badge.pack(side=tk.RIGHT, padx=16, pady=12)

        actions = tk.Frame(self.root, bg=self.BG)
        actions.pack(fill=tk.X, padx=16, pady=(0, 10))

        self.btn_start = tk.Button(
            actions,
            text="Iniciar / Reanudar Entrenamiento",
            command=self.start_training,
            font=("Segoe UI", 11, "bold"),
            bg=self.GREEN,
            fg="#ffffff",
            activebackground=self.GREEN_HOVER,
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=18,
            pady=10,
            cursor="hand2",
        )
        self.btn_start.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_stop = tk.Button(
            actions,
            text="Pausar y Guardar Seguro",
            command=self.stop_training_safely,
            font=("Segoe UI", 11, "bold"),
            bg=self.RED,
            fg="#ffffff",
            activebackground="#b91c1c",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=18,
            pady=10,
            state=tk.DISABLED,
            cursor="hand2",
        )
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_rescan = tk.Button(
            actions,
            text="Reescanear custom_samples/",
            command=self.request_rescan_cache,
            font=("Segoe UI", 10, "bold"),
            bg=self.SURFACE_ALT,
            fg=self.FG,
            activebackground="#1d1d26",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=14,
            pady=10,
            cursor="hand2",
        )
        self.btn_rescan.pack(side=tk.RIGHT)

        cfg_frame = tk.Frame(self.root, bg=self.SURFACE, highlightthickness=1, highlightbackground=self.BORDER)
        cfg_frame.pack(fill=tk.X, padx=16, pady=(0, 10))

        row1 = tk.Frame(cfg_frame, bg=self.SURFACE)
        row1.pack(fill=tk.X, padx=14, pady=(10, 6))

        tk.Label(
            row1, textvariable=self.sample_count_var, font=("Segoe UI", 9, "bold"), fg="#00d4ff", bg=self.SURFACE
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            row1,
            text="Reconstruir caché (--rebuild-cache)",
            variable=self.rebuild_cache_var,
            font=("Segoe UI", 9),
            fg=self.FG,
            bg=self.SURFACE,
            selectcolor=self.SURFACE_ALT,
            activebackground=self.SURFACE,
            activeforeground=self.FG,
        ).pack(side=tk.RIGHT)

        row2 = tk.Frame(cfg_frame, bg=self.SURFACE)
        row2.pack(fill=tk.X, padx=14, pady=(0, 10))

        self._add_spin_field(row2, "Límite Caché (GB):", self.cache_gb_var, width=5)
        self._add_spin_field(row2, "Épocas / Ronda:", self.epochs_per_round_var, width=4)
        self._add_spin_field(row2, "Batch Size:", self.batch_size_var, width=4)
        self._add_spin_field(row2, "Épocas (0=∞):", self.epochs_var, width=4)
        self._add_spin_field(row2, "Early Stop (Rondas, 0=off):", self.early_stop_rounds_var, width=4)

        tk.Checkbutton(
            row2,
            text="Reiniciar IA desde cero",
            variable=self.reset_ai_var,
            font=("Segoe UI", 9),
            fg="#fca5a5",
            bg=self.SURFACE,
            selectcolor=self.SURFACE_ALT,
            activebackground=self.SURFACE,
            activeforeground="#fca5a5",
        ).pack(side=tk.RIGHT)

        metrics_frame = tk.Frame(self.root, bg=self.BG)
        metrics_frame.pack(fill=tk.X, padx=16, pady=(0, 10))

        cards = [
            ("RONDA", self.round_var),
            ("PARCHES / CACHÉ (GB)", self.patches_cache_var),
            ("ÉPOCA", self.epoch_var),
            ("VRAM", self.vram_var),
            ("TRAIN LOSS", self.train_loss_var),
            ("VAL LOSS (EMA)", self.val_loss_var),
            ("MEJOR VAL", self.best_loss_var),
            ("MEAN DELTA-QP", self.mean_dqp_var),
        ]
        for idx, (label, var) in enumerate(cards):
            r = idx // 4
            c = idx % 4
            card = tk.Frame(
                metrics_frame,
                bg=self.SURFACE,
                highlightthickness=1,
                highlightbackground=self.BORDER,
            )
            card.grid(
                row=r,
                column=c,
                sticky="nsew",
                padx=(0 if c == 0 else 6, 0),
                pady=(0 if r == 0 else 6, 0),
            )
            metrics_frame.columnconfigure(c, weight=1)
            tk.Label(card, text=label, font=("Segoe UI", 8, "bold"), fg=self.MUTED, bg=self.SURFACE).pack(
                pady=(7, 2)
            )
            tk.Label(card, textvariable=var, font=("Consolas", 12, "bold"), fg=self.FG, bg=self.SURFACE).pack(
                pady=(0, 7)
            )

        log_frame = tk.Frame(self.root, bg=self.SURFACE, highlightthickness=1, highlightbackground=self.BORDER)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 14))

        tk.Label(
            log_frame,
            text="Registro en vivo (stdout / stderr)",
            font=("Segoe UI", 9, "bold"),
            fg=self.MUTED,
            bg=self.SURFACE,
        ).pack(anchor="w", padx=10, pady=(6, 2))

        text_wrap = tk.Frame(log_frame, bg=self.SURFACE)
        text_wrap.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.log_text = tk.Text(
            text_wrap,
            bg="#050508",
            fg="#d4d4dc",
            insertbackground=self.FG,
            font=("Consolas", 9),
            relief=tk.FLAT,
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        scrollbar = tk.Scrollbar(text_wrap, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _add_spin_field(self, parent: tk.Frame, label: str, var: tk.StringVar, width: int = 5) -> None:
        tk.Label(parent, text=label, font=("Segoe UI", 9), fg=self.MUTED, bg=self.SURFACE).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        entry = tk.Entry(
            parent,
            textvariable=var,
            width=width,
            font=("Consolas", 10),
            bg="#050508",
            fg=self.FG,
            insertbackground=self.FG,
            relief=tk.FLAT,
            justify=tk.CENTER,
        )
        entry.pack(side=tk.LEFT, padx=(0, 8), ipady=3)

    def _set_state(self, state: str) -> None:
        self.status_var.set(state)
        if state == STATE_TRAINING or state.startswith(STATE_TRAINING_PREFETCH_PREFIX):
            bg = self.GREEN
        elif state == STATE_EARLY_STOP:
            bg = self.BLUE
        elif state == STATE_STOPPING:
            bg = self.RED
        elif state == STATE_VAL_FIXED or state.startswith(STATE_ORACLE_ROUND_PREFIX):
            bg = self.AMBER
        else:
            bg = self.SURFACE_ALT
        self.status_badge.configure(bg=bg)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text.rstrip("\r\n") + "\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > 2000:
            self.log_text.delete("1.0", f"{lines - 1500}.0")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def refresh_custom_samples(self) -> int:
        files = discover_custom_media(DEFAULT_CUSTOM_DIR)
        self.sample_count_var.set(f"Archivos detectados en custom_samples/: {len(files)}")
        return len(files)

    def _sync_checkpoint_preview(self) -> None:
        if DEFAULT_CHECKPOINT_PATH.is_file():
            self._append_log(f"[INFO] Checkpoint detectado listo para reanudar: {DEFAULT_CHECKPOINT_PATH}")
        else:
            self._append_log("[INFO] Sin checkpoint previo: se iniciará entrenamiento nuevo (Ronda 0).")

    def request_rescan_cache(self) -> None:
        count = self.refresh_custom_samples()
        self.rebuild_cache_var.set(True)
        self._append_log(
            f"[GUI] Reescaneo de custom_samples/: {count} archivo(s). "
            "Se reconstruirá el caché (--rebuild-cache) en el próximo inicio."
        )

    def start_training(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return

        reset_requested = bool(self.reset_ai_var.get())
        if reset_requested:
            confirmed = messagebox.askyesno(
                "Confirmar reinicio",
                "¿Seguro que deseas reiniciar la IA desde cero y borrar el progreso guardado en last_checkpoint.pt y el estado de rondas?",
            )
            if not confirmed:
                self.reset_ai_var.set(False)
                return

        try:
            cache_gb = max(0.25, min(64.0, float(self.cache_gb_var.get())))
        except ValueError:
            cache_gb = 4.0
            self.cache_gb_var.set("4.0")

        try:
            epochs_per_round = max(1, min(100, int(self.epochs_per_round_var.get())))
        except ValueError:
            epochs_per_round = 8
            self.epochs_per_round_var.set("8")

        try:
            batch_size = max(1, min(512, int(self.batch_size_var.get())))
        except ValueError:
            batch_size = 64
            self.batch_size_var.set("64")

        try:
            epochs = max(0, min(100000, int(self.epochs_var.get())))
        except ValueError:
            epochs = 0
            self.epochs_var.set("0")

        try:
            early_stop_rounds = max(0, min(100, int(self.early_stop_rounds_var.get())))
        except ValueError:
            early_stop_rounds = 6
            self.early_stop_rounds_var.set("6")

        DEFAULT_STOP_FILE.unlink(missing_ok=True)
        self.stop_requested = False
        self.early_stopped = False

        rebuild_cache = bool(self.rebuild_cache_var.get())
        cmd = build_trainer_command(
            python_exe=_resolve_python_executable(),
            device="auto",
            epochs=epochs,
            epochs_per_round=epochs_per_round,
            batch_size=batch_size,
            max_cache_gb=cache_gb,
            early_stop_patience_rounds=early_stop_rounds,
            resume=not reset_requested,
            rebuild_cache=rebuild_cache,
            reset=reset_requested,
            stop_file=DEFAULT_STOP_FILE,
        )

        self.rebuild_cache_var.set(False)
        self.reset_ai_var.set(False)

        self.refresh_custom_samples()
        val_manifest = DEFAULT_PATCH_CACHE_DIR / "val_fixed" / "manifest.json"
        if rebuild_cache or not val_manifest.is_file():
            self._set_state(STATE_VAL_FIXED)
        else:
            self._set_state(f"{STATE_ORACLE_ROUND_PREFIX} {self.round_var.get()}")

        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self._append_log(f"[LAUNCH] {subprocess.list2cmdline(cmd)}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=_NO_WINDOW_FLAGS,
        )

        reader = threading.Thread(target=self._stream_reader, args=(self.proc,), daemon=True)
        reader.start()

    def _stream_reader(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is not None:
            for line in proc.stdout:
                self.log_queue.put(line)
            proc.stdout.close()

    def stop_training_safely(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if not self.stop_requested:
            self.stop_requested = True
            DEFAULT_STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
            DEFAULT_STOP_FILE.write_text("STOP\n", encoding="utf-8")
            self._set_state(STATE_STOPPING)
            self.btn_stop.configure(state=tk.DISABLED)
            self._append_log("[GUI] Señal de parada segura enviada (temp/STOP_TRAINING). Guardando checkpoint...")

    def _poll_queue_and_process(self) -> None:
        while True:
            try:
                line = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(line)
            self._handle_telemetry_line(line)

        if self.proc is not None:
            rc = self.proc.poll()
            if rc is not None:
                DEFAULT_STOP_FILE.unlink(missing_ok=True)
                self._append_log(f"[EXIT] Subproceso finalizado con código {rc}.")
                self.proc = None
                self.stop_requested = False
                self._prefetch_round = None
                if self.early_stopped and rc == 0:
                    self._set_state(STATE_EARLY_STOP)
                else:
                    self._set_state(STATE_READY)
                self.btn_start.configure(state=tk.NORMAL)
                self.btn_stop.configure(state=tk.DISABLED)
                if self.is_closing:
                    self.root.destroy()
                    return

        if self.is_closing and self.proc is not None:
            self._close_deadline_ms += 100
            if self._close_deadline_ms >= 25000:
                _terminate_process_tree(self.proc)
                DEFAULT_STOP_FILE.unlink(missing_ok=True)
                self.root.destroy()
                return

        self.root.after(100, self._poll_queue_and_process)

    def _handle_telemetry_line(self, line: str) -> None:
        if "[EARLY STOP]" in line:
            self._prefetch_round = None
            self.early_stopped = True
            self._set_state(STATE_EARLY_STOP)
        elif "[STOP]" in line:
            self._prefetch_round = None
            self._set_state(STATE_STOPPING)
        elif not self.stop_requested and not self.early_stopped:
            pm_start = _PREFETCH_START_RE.search(line)
            pm_done = _PREFETCH_DONE_RE.search(line)
            if pm_start:
                self._prefetch_round = pm_start.group("round")
                self._set_state(f"{STATE_TRAINING_PREFETCH_PREFIX}{self._prefetch_round})")
            elif pm_done:
                self._prefetch_round = None
                self._set_state(STATE_TRAINING)
            elif "[VAL_FIXED]" in line:
                self._set_state(STATE_VAL_FIXED)
            elif "[EPOCH " in line:
                if self._prefetch_round is not None:
                    self._set_state(f"{STATE_TRAINING_PREFETCH_PREFIX}{self._prefetch_round})")
                else:
                    self._set_state(STATE_TRAINING)
            elif "[ROUND " in line and ("[ORACLE]" in line or "Construyendo" in line or "Rotando" in line):
                rm = _ROUND_EXTRACT_RE.search(line)
                rnum = rm.group("round") if rm else self.round_var.get()
                if self._prefetch_round is not None and rnum == self._prefetch_round and "Rotando" not in line:
                    pass
                else:
                    self.round_var.set(rnum)
                    self._set_state(f"{STATE_ORACLE_ROUND_PREFIX} {rnum}")
            elif "[TRAIN]" in line or "[RESUME]" in line:
                self._set_state(STATE_TRAINING)

        parsed = parse_telemetry_line(line)
        if parsed:
            if "round" in parsed:
                self.round_var.set(parsed["round"])
            if "patches" in parsed and "cache_gb" in parsed:
                self.patches_cache_var.set(f"{parsed['patches']} | {parsed['cache_gb']} GB")
            if "epoch" in parsed:
                self.epoch_var.set(parsed["epoch"])
            if "train" in parsed:
                self.train_loss_var.set(parsed["train"])
            if "val" in parsed:
                self.val_loss_var.set(parsed["val"])
            if "best" in parsed:
                self.best_loss_var.set(parsed["best"])
            if "dqp" in parsed:
                self.mean_dqp_var.set(parsed["dqp"])
            if "vram" in parsed:
                self.vram_var.set(f"{parsed['vram']} MB")

    def _on_close_window(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.is_closing = True
            self._close_deadline_ms = 0
            self.stop_training_safely()
        else:
            self.root.destroy()


def _bring_window_to_front(root: tk.Tk) -> None:
    """Force the Tkinter window visible and to the foreground on Windows."""
    root.update_idletasks()
    root.deiconify()
    if sys.platform == "win32":
        try:
            root.state("normal")
        except tk.TclError:
            pass
    root.lift()
    try:
        root.attributes("-topmost", True)
        root.after(200, lambda: root.attributes("-topmost", False))
    except tk.TclError:
        pass
    try:
        root.focus_force()
    except tk.TclError:
        pass


def _report_fatal_error(exc: BaseException) -> None:
    """Log fatal startup/runtime error to ``temp/trainer_gui_error.log`` and alert user."""
    tb = traceback.format_exc()
    try:
        DEFAULT_ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with DEFAULT_ERROR_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] {type(exc).__name__}: {exc}\n{tb}\n")
    except Exception:
        pass

    msg = (
        f"IAV1 Trainer Studio encontró un error:\n\n{type(exc).__name__}: {exc}\n\n"
        f"Detalle guardado en:\n{DEFAULT_ERROR_LOG}"
    )
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, msg, "IAV1 Trainer Studio — Error", 0x10)
            return
        except Exception:
            pass
    try:
        messagebox.showerror("IAV1 Trainer Studio — Error", msg)
    except Exception:
        sys.stderr.write(msg + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch IAV1 Trainer Studio (AMOLED Desktop App).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 selects an automatic free port.")
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Automatically start/resume GPU training on launch.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--desktop",
        action="store_true",
        help="Abrir ventana nativa de escritorio con pywebview (modo por defecto).",
    )
    mode_group.add_argument(
        "--browser",
        action="store_true",
        help="Fallback manual: abrir en navegador externo.",
    )
    mode_group.add_argument(
        "--server-only",
        action="store_true",
        help="Ejecutar solo el servidor HTTP local sin abrir ventana.",
    )
    mode_group.add_argument(
        "--tk",
        action="store_true",
        help="Usar interfaz Tkinter de respaldo.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        if args.tk or not (TRAINER_UI_DIR / "index.html").is_file():
            root = tk.Tk()
            TrainerStudioApp(root, autostart=bool(args.autostart))
            _bring_window_to_front(root)
            root.mainloop()
            return 0

        server = create_trainer_server(host=args.host, port=args.port)
        actual_port = server.server_address[1]
        url = f"http://{args.host}:{actual_port}"
        if args.autostart:
            url += "?autostart=1"

        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            if args.server_only:
                print(f"IAV1 Trainer Studio server listening at {url}")
                while server_thread.is_alive():
                    time.sleep(0.5)
            else:
                launch_trainer_window(
                    url,
                    server,
                    use_browser=bool(args.browser),
                    server_thread=server_thread,
                )
        except KeyboardInterrupt:
            pass
        finally:
            server.job_manager.shutdown_clean(grace_sec=10.0)
            server.shutdown()
            server.server_close()
        return 0
    except Exception as exc:
        _report_fatal_error(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
