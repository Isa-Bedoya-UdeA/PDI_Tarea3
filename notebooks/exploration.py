"""
Exploración interactiva del dataset y del VAE entrenado.

Uso:
    cd PDI_Tarea3
    python -m notebooks.exploration
    # o desde la raiz:
    python notebooks/exploration.py

Qué hace:
    1. Lista las 12 clases disponibles y el # de imagenes por clase.
    2. Muestra una galeria de muestra de imagenes reales.
    3. Carga el modelo entrenado (best_vae_demo.pt).
    4. Genera muestras desde el prior.
    5. Genera muestras alrededor del prototipo de cada clase.
    6. Muestra estadisticas del espacio latente.
    7. Exporta las figuras a outputs/plots/exploration_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

# Permitir ejecutar desde la raiz del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

from src.data_loader import download_dataset, discover_classes, DEFAULT_CLASSES


def get_real_tensor(class_name: str, n: int, seed: int = 0):
    """Carga n imagenes reales de una clase como tensor (helper local)."""
    from PIL import Image as PILImage
    path = download_dataset()
    train_dir = path / "Training" / class_name
    all_imgs = sorted(train_dir.glob("*.jpg"))
    selected = all_imgs[seed % len(all_imgs): seed % len(all_imgs) + n]
    if len(selected) < n:
        selected = (selected + all_imgs)[:n]
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    tensors = [tfm(PILImage.open(p).convert("RGB")) for p in selected]
    return torch.stack(tensors)
from src.generate import (
    load_model, sample_random, sample_around_class, class_mean_latent,
    tensor_to_pil,
)
from src.utils import IMG_SIZE, MODELS_DIR, PLOTS_DIR, ensure_dir, get_device


def banner(msg: str) -> None:
    print()
    print("=" * 60)
    print(msg)
    print("=" * 60)


def explore_dataset():
    banner("[1/5] EXPLORANDO EL DATASET")
    path = download_dataset()
    classes = discover_classes(path, DEFAULT_CLASSES)
    print(f"\nPath del dataset: {path}")
    print(f"Total de clases usadas: {len(classes)}")
    print(f"\n{'Clase':<25} {'Imagenes':>10}")
    print("-" * 38)
    counts = []
    for c in classes:
        n = sum(1 for _ in (path / "Training" / c).glob("*.jpg"))
        counts.append((c, n))
        print(f"{c:<25} {n:>10,}")
    total = sum(n for _, n in counts)
    print("-" * 38)
    print(f"{'TOTAL':<25} {total:>10,}")
    return path, classes


def show_sample_images(path, classes, n_per_class: int = 4):
    banner(f"[2/5] MUESTRA DE IMAGENES REALES ({n_per_class} por clase)")
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(n_per_class * 2, len(classes) * 2))
    if len(classes) == 1:
        axes = np.array([axes])
    for i, cls in enumerate(classes):
        train_dir = path / "Training" / cls
        imgs = sorted(train_dir.glob("*.jpg"))[:n_per_class]
        for j in range(n_per_class):
            ax = axes[i, j]
            if j < len(imgs):
                img = Image.open(imgs[j]).convert("RGB")
                ax.imshow(img)
            ax.axis("off")
            if j == 0:
                ax.set_title(cls, fontsize=8, loc="left")
    ensure_dir(PLOTS_DIR)
    out = PLOTS_DIR / "exploration_real_samples.png"
    fig.tight_layout()
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {out}")


def explore_model(classes):
    banner("[3/5] EXPLORANDO EL MODELO")
    ckpt = MODELS_DIR / "best_vae_demo.pt"
    if not ckpt.exists():
        print(f"[WARN] No se encontro {ckpt}. Entrena primero con `python -m src.train`.")
        return None
    model = load_model(ckpt)
    print(f"Modelo: {ckpt.name}")
    print(f"  Latent dim: {model.latent_dim}")
    print(f"  Imagen: {model.img_size}x{model.img_size}")
    print(f"  Parametros: {sum(p.numel() for p in model.parameters()):,}")
    return model


def generate_from_prior(model, n: int = 16):
    banner(f"[4/5] GENERANDO {n} MUESTRAS DEL PRIOR")
    samples = sample_random(model, n=n, temperature=1.0)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for i in range(n):
        arr = tensor_to_pil(samples[i])
        axes[i].imshow(arr)
        axes[i].axis("off")
    for i in range(n, len(axes)):
        axes[i].axis("off")
    ensure_dir(PLOTS_DIR)
    out = PLOTS_DIR / "exploration_prior_samples.png"
    fig.suptitle(f"{n} muestras del prior (T=1.0)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {out}")


def generate_per_class(model, classes, n_per_class: int = 4):
    banner(f"[5/5] GENERANDO {n_per_class} MUESTRAS POR CLASE (alrededor del prototipo)")
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(n_per_class * 2, len(classes) * 2))
    if len(classes) == 1:
        axes = np.array([axes])
    for i, cls in enumerate(classes):
        # Cargar N imagenes reales y calcular prototipo latente
        real = get_real_tensor(cls, n=20, seed=0)
        if real is None:
            for j in range(n_per_class):
                axes[i, j].axis("off")
            continue
        proto = class_mean_latent(model, real)
        samples = sample_around_class(model, proto, n=n_per_class, std=0.3)
        for j in range(n_per_class):
            arr = tensor_to_pil(samples[j])
            axes[i, j].imshow(arr)
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_title(cls, fontsize=8, loc="left")
    ensure_dir(PLOTS_DIR)
    out = PLOTS_DIR / "exploration_per_class.png"
    fig.tight_layout()
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {out}")


def main():
    print("EXPLORACION DEL VAE - Laboratorio de Frutas Sinteticas")
    print("Esto puede tardar 1-2 minutos (carga dataset + modelo)...")

    # 1. Explorar dataset
    path, classes = explore_dataset()

    # 2. Galeria de imagenes reales
    show_sample_images(path, classes, n_per_class=4)

    # 3. Cargar modelo
    model = explore_model(classes)
    if model is None:
        return

    # 4. Generar desde prior
    generate_from_prior(model, n=16)

    # 5. Generar por clase
    generate_per_class(model, classes, n_per_class=4)

    print()
    print("=" * 60)
    print("EXPLORACION COMPLETADA")
    print("Figuras guardadas en: outputs/plots/exploration_*.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
