"""
Carga y preprocesamiento del dataset Fruits 360.

Funciones principales:
  - download_dataset()  : descarga vía kagglehub y organiza en data/raw/
  - FruitDataset        : PyTorch Dataset
  - get_dataloaders()   : devuelve (train_loader, val_loader, class_names)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

from .utils import (
    DATA_DIR, RAW_DIR, PROCESSED_DIR, IMG_SIZE, BATCH_SIZE,
    NUM_WORKERS, SEED, set_seed, ensure_dir,
)


# ============================================================================
# DESCARGA DEL DATASET
# ============================================================================

# Top N clases más abundantes (las frutas más comunes) para entrenamiento rápido.
# Nombres tomados del dataset Fruits 360 (versión original-size).
DEFAULT_CLASSES = [
    "Apple 17", "Banana 4", "Strawberry 3", "Grape pink 2", "Orange 4",
    "Peach 3", "Cherry 3", "Pear 9", "Avocado Black 2", "Papaya 2",
    "Plum 4", "Tomato 8",
]


def _find_dataset_in_cache(dataset_slug: str = "moltean/fruits") -> Optional[Path]:
    """Busca el dataset Fruits 360 ya descargado en el cache de kagglehub."""
    cache_base = Path.home() / ".cache" / "kagglehub" / "datasets"
    slug_path = cache_base / dataset_slug.replace("/", os.sep)
    if not slug_path.exists():
        return None
    # Buscar la version mas reciente
    versions = sorted([p for p in slug_path.iterdir() if p.is_dir()],
                      key=lambda p: p.stat().st_mtime, reverse=True)
    for ver in versions:
        # Buscar Training en cualquier subnivel
        candidates = list(ver.rglob("Training"))
        if candidates:
            return candidates[0].parent  # la carpeta que CONTIENE 'Training/'
    return None


def download_dataset(
    target_dir: Optional[Path] = None,
    dataset_slug: str = "moltean/fruits",
) -> Path:
    """
    Descarga Fruits 360 desde Kaggle usando kagglehub (o usa el cache si ya existe).

    Estrategia:
      1. Si data/raw/fruits-360/Training ya existe y tiene contenido, lo usa.
      2. Si no, busca en el cache de kagglehub (descarga previa).
      3. Si no está, descarga al cache de kagglehub.

    Returns:
        Path al directorio raíz del dataset (la carpeta que contiene 'Training/').
    """
    target_dir = target_dir or RAW_DIR
    ensure_dir(target_dir)

    # 1. Si ya tenemos la carpeta completa, devolver
    target_root = target_dir / "fruits-360"
    training_dir = target_root / "Training"
    if training_dir.exists() and any(training_dir.iterdir()):
        print(f"[data_loader] Dataset ya presente en {training_dir}")
        return target_root

    # 2. Buscar en cache
    cached = _find_dataset_in_cache(dataset_slug)
    if cached:
        print(f"[data_loader] Dataset encontrado en cache: {cached}")
        # Intentar crear junction (instantáneo)
        try:
            if target_root.exists() or target_root.is_symlink():
                try:
                    target_root.unlink()
                except OSError:
                    pass
            os.symlink(cached, target_root, target_is_directory=True)
            print(f"[data_loader] Junction creado: {target_root} -> {cached}")
        except (OSError, NotImplementedError) as e:
            # Si no se puede crear junction, devolver la ruta del cache directamente
            print(f"[data_loader] Junction no soportado ({e}), usando cache directo")
            return cached
        return target_root

    # 3. Descargar
    print(f"[data_loader] Descargando '{dataset_slug}' desde Kaggle...")
    import kagglehub
    cache_path = Path(kagglehub.dataset_download(dataset_slug))
    print(f"[data_loader] Descargado en cache: {cache_path}")

    src_root = cache_path
    if not (src_root / "Training").exists():
        candidates = list(src_root.rglob("Training"))
        if not candidates:
            raise FileNotFoundError(
                f"No se encontró carpeta 'Training' dentro de {cache_path}"
            )
        src_root = candidates[0].parent

    # Intentar junction
    try:
        if target_root.exists() or target_root.is_symlink():
            try:
                target_root.unlink()
            except OSError:
                pass
        os.symlink(src_root, target_root, target_is_directory=True)
        print(f"[data_loader] Junction creado: {target_root} -> {src_root}")
    except (OSError, NotImplementedError) as e:
        print(f"[data_loader] Junction no soportado ({e}), usando cache directo")
        return src_root

    print(f"[data_loader] Listo. Dataset accesible via: {target_root}")
    return target_root


# ============================================================================
# DISCOVERY DE CLASES
# ============================================================================

def discover_classes(
    dataset_root: Path,
    allowed: Optional[List[str]] = None,
) -> List[str]:
    """
    Devuelve la lista de clases disponibles en fruits-360/Training/.

    Si 'allowed' se pasa, filtra a esa lista (preservando solo las que existan).
    """
    train_dir = dataset_root / "Training"
    if not train_dir.exists():
        raise FileNotFoundError(f"No existe: {train_dir}")

    all_classes = sorted(
        d.name for d in train_dir.iterdir() if d.is_dir()
    )

    if allowed is None:
        return all_classes

    found = [c for c in allowed if c in all_classes]
    missing = [c for c in allowed if c not in all_classes]
    if missing:
        print(f"[data_loader] Aviso: {len(missing)} clases no encontradas, "
              f"se omiten. Ej: {missing[:3]}")
    return found


# ============================================================================
# TRANSFORMACIONES
# ============================================================================

def get_train_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),  # → [0, 1]
    ])


def get_val_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


# ============================================================================
# DATASET
# ============================================================================

class FruitDataset(Dataset):
    """Lee imágenes de fruits-360/Training/<clase>/*.jpg."""

    def __init__(
        self,
        root: Path,
        class_names: List[str],
        transform: Optional[transforms.Compose] = None,
    ):
        self.root = Path(root)
        self.class_names = class_names
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.transform = transform or get_val_transform()

        # Indexar todas las imágenes
        self.samples: List[Tuple[Path, int]] = []
        train_dir = self.root / "Training"
        for cls in class_names:
            cls_dir = train_dir / cls
            if not cls_dir.is_dir():
                continue
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.samples.append((img_path, self.class_to_idx[cls]))

        if not self.samples:
            raise RuntimeError(f"No se encontraron imágenes en {train_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            # si una imagen está corrupta, saltar a la siguiente
            print(f"[data_loader] WARN imagen corrupta: {path} ({e})")
            return self.__getitem__((idx + 1) % len(self))
        x = self.transform(img)
        return x, label, path.name


# ============================================================================
# DATALOADERS
# ============================================================================

def get_dataloaders(
    dataset_root: Path,
    class_names: Optional[List[str]] = None,
    batch_size: int = BATCH_SIZE,
    val_split: float = 0.1,
    seed: int = SEED,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Devuelve (train_loader, val_loader, class_names).

    El split train/val se hace de forma reproducible dentro de cada clase.
    """
    if class_names is None:
        class_names = discover_classes(dataset_root, DEFAULT_CLASSES)

    full_train = FruitDataset(
        dataset_root, class_names, transform=get_train_transform()
    )
    full_val = FruitDataset(
        dataset_root, class_names, transform=get_val_transform()
    )

    # Split por clase (mantiene proporciones)
    train_indices, val_indices = [], []
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for idx, (_, label) in enumerate(full_train.samples):
        by_class.setdefault(label, []).append(idx)
    for label, indices in by_class.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * val_split))
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())

    train_subset = Subset(full_train, train_indices)
    val_subset = Subset(full_val, val_indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, drop_last=True, pin_memory=False,
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, drop_last=False, pin_memory=False,
    )

    print(f"[data_loader] Train: {len(train_subset)} imágenes, "
          f"Val: {len(val_subset)}, Clases: {len(class_names)}")
    return train_loader, val_loader, class_names


# ============================================================================
# SINGLE ENTRY POINT
# ============================================================================

def prepare_data(
    classes: Optional[List[str]] = None,
) -> Tuple[DataLoader, DataLoader, List[str], Path]:
    """
    Descarga el dataset (si hace falta) y devuelve los dataloaders listos.
    """
    set_seed()
    root = download_dataset()
    if classes is not None:
        root_classes = discover_classes(root, classes)
    else:
        root_classes = discover_classes(root, DEFAULT_CLASSES)
    train_loader, val_loader, _ = get_dataloaders(root, root_classes)
    return train_loader, val_loader, root_classes, root
