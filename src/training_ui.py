"""
training_ui.py — Helpers para lanzar entrenamiento desde la app Streamlit.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from .utils import LOGS_DIR, MODELS_DIR, ensure_dir


def is_training_running() -> bool:
    """Detecta si hay un entrenamiento corriendo (busca el archivo de estado)."""
    state_file = LOGS_DIR / "training_state.txt"
    if not state_file.exists():
        return False
    try:
        state = state_file.read_text().strip().split("\n")
        if state and state[0] == "RUNNING":
            return True
    except Exception:
        pass
    return False


def start_training(
    epochs: int,
    batch_size: int,
    latent_dim: int,
    img_size: int,
    save_name: str,
    project_root: Path,
) -> Optional[subprocess.Popen]:
    """Lanza `python -m src.train` en background y devuelve el proceso."""
    ensure_dir(LOGS_DIR)
    log_file = LOGS_DIR / f"train_ui_{int(time.time())}.log"
    state_file = LOGS_DIR / "training_state.txt"
    # Marcar estado
    state_file.write_text("RUNNING\n" + str(int(time.time())) + "\n" + log_file.name)

    cmd = [
        sys.executable, "-u",  # unbuffered: evita que stdout se quede en el buffer
        "-m", "src.train",
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--latent-dim", str(latent_dim),
        "--img-size", str(img_size),
        "--save-name", save_name,
    ]
    # CREATE_NEW_PROCESS_GROUP para que no se cierre si la UI se cierra
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        cmd,
        cwd=str(project_root),
        stdout=open(log_file, "w", encoding="utf-8", buffering=1),  # line-buffered
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    return proc


def read_training_log(log_filename: Optional[str] = None, max_lines: int = 30) -> list:
    """Lee las últimas líneas del log de entrenamiento."""
    if log_filename is None:
        state = (LOGS_DIR / "training_state.txt")
        if state.exists():
            lines = state.read_text().strip().split("\n")
            if len(lines) >= 3:
                log_filename = lines[2]
    if not log_filename:
        return []
    log_path = LOGS_DIR / log_filename
    if not log_path.exists():
        return []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            return f.readlines()[-max_lines:]
    except Exception:
        return []


def parse_last_epoch(log_lines: list) -> Optional[dict]:
    """Extrae la última línea de 'Epoca X/Y | ...' del log.

    Acepta tanto 'Epoca' (ASCII) como 'Época' (con acento) y caracteres
    ilegibles ('?poca') por si hubo problemas de encoding cp1252.
    """
    pattern = re.compile(
        r"[EÉ?]poca\s+(\d+)/(\d+)\s*\|\s*"
        r"train:\s*loss=([\d.]+)\s+recon=([\d.]+)\s+kl=([\d.]+)\s*\|\s*"
        r"val:\s*loss=([\d.]+)\s+recon=([\d.]+)\s+kl=([\d.]+)\s*\|"
    )
    for line in reversed(log_lines):
        m = pattern.search(line)
        if m:
            return {
                "epoch": int(m.group(1)),
                "total": int(m.group(2)),
                "train_loss": float(m.group(3)),
                "train_recon": float(m.group(4)),
                "train_kl": float(m.group(5)),
                "val_loss": float(m.group(6)),
                "val_recon": float(m.group(7)),
                "val_kl": float(m.group(8)),
            }
    return None


def parse_history_json() -> Optional[dict]:
    """Lee el progreso desde outputs/logs/history.json (alternativa cuando el log
    de stdout está vacío por buffering).
    """
    history_file = LOGS_DIR / "history.json"
    if not history_file.exists():
        return None
    try:
        import json
        h = json.loads(history_file.read_text(encoding="utf-8"))
        n = len(h.get("train_loss", []))
        if n == 0:
            return None
        return {
            "epoch": n,
            "total": None,  # no sabemos el total desde history.json
            "train_loss": h["train_loss"][-1],
            "train_recon": h["train_recon"][-1],
            "train_kl": h["train_kl"][-1],
            "val_loss": h["val_loss"][-1],
            "val_recon": h["val_recon"][-1],
            "val_kl": h["val_kl"][-1],
        }
    except Exception:
        return None


def clear_training_state() -> None:
    """Limpia el estado de entrenamiento."""
    state_file = LOGS_DIR / "training_state.txt"
    if state_file.exists():
        state_file.unlink()
