"""IAV1 Trainer Studio — Standalone dark-theme Tkinter GUI for continuous GPU training.

Features:
- Non-blocking subprocess execution of ``scripts/train_perceptual_net.py``
  with real-time stdout/stderr streaming.
- Large live state banner (``CONSTRUYENDO VALIDACIÓN FIJA``, ``ORÁCULO AV1 + RONDA N``,
  ``ENTRENANDO EN GPU``, ``PAUSADO / LISTO``, ``DETENIENDO DE FORMA SEGURA...``).
- Live telemetry cards for Round, Patches/Cache (GB), Epoch, Train Loss,
  Val Loss (EMA), Best Val, Mean Delta-QP, and VRAM.
- Graceful stop via ``temp/STOP_TRAINING`` (Pause & Save Safely, plus safe
  shutdown on window close ``X`` so no orphan GPU process remains).
- Controls for ``custom_samples/`` rescan (``--rebuild-cache``), cache limit
  (default ``4.0`` GB), ``Épocas / Ronda`` (default ``8``), ``Batch Size``,
  epochs (``0`` = continuous), and guarded reset.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.auto_dataset import DEFAULT_CUSTOM_DIR
from src.dataset.patch_cache import (
    DEFAULT_PATCH_CACHE_DIR,
    discover_custom_media,
)

TRAIN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "train_perceptual_net.py"
DEFAULT_STOP_FILE = PROJECT_ROOT / "temp" / "STOP_TRAINING"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "last_checkpoint.pt"
DEFAULT_ERROR_LOG = PROJECT_ROOT / "temp" / "trainer_gui_error.log"

STATE_READY = "PAUSADO / LISTO"
STATE_VAL_FIXED = "CONSTRUYENDO VALIDACIÓN FIJA"
STATE_ORACLE_ROUND_PREFIX = "ORÁCULO AV1 + RONDA"
STATE_TRAINING = "ENTRENANDO EN GPU"
STATE_TRAINING_PREFETCH_PREFIX = "ENTRENANDO EN GPU (+ PREFETCH R"
STATE_STOPPING = "DETENIENDO DE FORMA SEGURA..."
STATE_EARLY_STOP = "COMPLETADO (EARLY STOP)"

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
        return m2.groupdict()
    m1 = _EPOCH_LEGACY_RE.search(line)
    if m1:
        return {k: v for k, v in m1.groupdict().items() if v is not None}
    r = _RESUME_RE.search(line)
    if r:
        return {k: v for k, v in r.groupdict().items() if v is not None}
    return None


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


class TrainerStudioApp:
    """Dark-theme Tkinter controller for continuous IAV1-PerceptualNet GPU training."""

    BG = "#0f141c"
    SURFACE = "#171e29"
    SURFACE_ALT = "#1f2937"
    BORDER = "#2d3748"
    FG = "#e6edf3"
    MUTED = "#94a3b8"
    GREEN = "#16a34a"
    GREEN_HOVER = "#15803d"
    RED = "#dc2626"
    AMBER = "#d97706"
    BLUE = "#2563eb"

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

        # Header & Large Status Indicator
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

        # Primary Action Buttons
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
            activebackground="#334155",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=14,
            pady=10,
            cursor="hand2",
        )
        self.btn_rescan.pack(side=tk.RIGHT)

        # Config & Dataset Controls
        cfg_frame = tk.Frame(self.root, bg=self.SURFACE, highlightthickness=1, highlightbackground=self.BORDER)
        cfg_frame.pack(fill=tk.X, padx=16, pady=(0, 10))

        row1 = tk.Frame(cfg_frame, bg=self.SURFACE)
        row1.pack(fill=tk.X, padx=14, pady=(10, 6))

        tk.Label(
            row1, textvariable=self.sample_count_var, font=("Segoe UI", 9, "bold"), fg="#7dd3fc", bg=self.SURFACE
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

        # Live Telemetry Cards (2 rows x 4 columns)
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

        # Scrollable Log Console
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
            bg="#0b0f15",
            fg="#d1d5db",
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
            bg=self.SURFACE_ALT,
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
            cache_gb = max(0.25, float(self.cache_gb_var.get()))
        except ValueError:
            cache_gb = 4.0
            self.cache_gb_var.set("4.0")

        try:
            epochs_per_round = max(1, int(self.epochs_per_round_var.get()))
        except ValueError:
            epochs_per_round = 8
            self.epochs_per_round_var.set("8")

        try:
            batch_size = max(1, int(self.batch_size_var.get()))
        except ValueError:
            batch_size = 64
            self.batch_size_var.set("64")

        try:
            epochs = max(0, int(self.epochs_var.get()))
        except ValueError:
            epochs = 0
            self.epochs_var.set("0")

        try:
            early_stop_rounds = max(0, int(self.early_stop_rounds_var.get()))
        except ValueError:
            early_stop_rounds = 6
            self.early_stop_rounds_var.set("6")

        DEFAULT_STOP_FILE.unlink(missing_ok=True)
        self.stop_requested = False
        self.early_stopped = False

        rebuild_cache = bool(self.rebuild_cache_var.get())
        cmd = build_trainer_command(
            python_exe=_resolve_python_executable(),
            device="cuda",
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
        self._append_log(f"[LAUNCH] {' '.join(cmd)}")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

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
            creationflags=creationflags,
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
                try:
                    self.proc.terminate()
                except Exception:
                    pass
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
                # Do not override GPU training state when log comes from background prefetch round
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
    parser = argparse.ArgumentParser(description="Launch IAV1 Trainer Studio GUI.")
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Automatically start/resume GPU training on launch.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        root = tk.Tk()
        TrainerStudioApp(root, autostart=bool(args.autostart))
        _bring_window_to_front(root)
        root.mainloop()
        return 0
    except Exception as exc:
        _report_fatal_error(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
