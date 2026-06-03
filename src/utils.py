"""Utilidades comunes: configuración, seeds, paths, device."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


# ============================================================================
# PATHS DEL PROYECTO
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GENERATIONS_DIR = OUTPUTS_DIR / "generations"
PLOTS_DIR = OUTPUTS_DIR / "plots"
LOGS_DIR = OUTPUTS_DIR / "logs"


# ============================================================================
# CONFIGURACIÓN DEL MODELO
# ============================================================================

IMG_SIZE = 64                # resolución de entrada (H = W)
IMG_CHANNELS = 3             # RGB
LATENT_DIM = 128             # dimensión del espacio latente
BATCH_SIZE = 64
NUM_EPOCHS = 30
LEARNING_RATE = 1e-3
NUM_WORKERS = 0              # Windows no soporta multiprocessing bien
SEED = 42


# ============================================================================
# DEVICE
# ============================================================================

def get_device() -> torch.device:
    """Devuelve GPU si está disponible, si no CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================================
# SEEDS
# ============================================================================

def set_seed(seed: int = SEED) -> None:
    """Fija todas las semillas para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Para que las convoluciones sean deterministas
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# HELPERS
# ============================================================================

def ensure_dir(path: Path) -> Path:
    """Crea el directorio si no existe y lo devuelve."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_checkpoints() -> list:
    """Devuelve los checkpoints disponibles en models/ (best_*.pt o last_*.pt)."""
    ensure_dir(MODELS_DIR)
    ckpts = sorted(MODELS_DIR.glob("*.pt"))
    # Ordenar: best primero, luego last, luego otros
    def sort_key(p: Path):
        name = p.stem
        if name.startswith("best_"):
            return (0, name)
        if name.startswith("last_"):
            return (1, name)
        return (2, name)
    return sorted(ckpts, key=sort_key)


def count_parameters(model: torch.nn.Module) -> int:
    """Cuenta parámetros entrenables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_time(seconds: float) -> str:
    """Formatea segundos a 'MM:SS' o 'HH:MM:SS'."""
    s = int(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"
