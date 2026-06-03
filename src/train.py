"""Loop de entrenamiento del VAE."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from .data_loader import prepare_data
from .utils import (
    MODELS_DIR, PLOTS_DIR, LOGS_DIR, NUM_EPOCHS, LEARNING_RATE,
    LATENT_DIM, IMG_SIZE, count_parameters, ensure_dir, format_time, get_device, set_seed,
)
from .vae_model import VAE, vae_loss


# ============================================================================
# CHECKPOINTING
# ============================================================================

def save_checkpoint(
    model: VAE,
    optimizer: optim.Optimizer,
    epoch: int,
    metrics: dict,
    path: Path,
) -> None:
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
        "latent_dim": model.latent_dim,
        "img_size": model.img_size,
    }, path)


def load_checkpoint(model: VAE, path: Path, optimizer: Optional[optim.Optimizer] = None) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


# ============================================================================
# EPOCH
# ============================================================================

def train_one_epoch(
    model: VAE,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    beta: float = 1.0,
) -> dict:
    model.train()
    total_loss = total_recon = total_kl = 0.0
    n_batches = 0
    for batch in loader:
        x = batch[0].to(device)
        optimizer.zero_grad()
        x_hat, mu, logvar = model(x)
        loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta=beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
        n_batches += 1
    n = max(n_batches, 1)
    return {"loss": total_loss / n, "recon": total_recon / n, "kl": total_kl / n}


@torch.no_grad()
def validate(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    beta: float = 1.0,
) -> dict:
    model.eval()
    total_loss = total_recon = total_kl = 0.0
    n_batches = 0
    for batch in loader:
        x = batch[0].to(device)
        x_hat, mu, logvar = model(x)
        loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta=beta)
        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
        n_batches += 1
    n = max(n_batches, 1)
    return {"loss": total_loss / n, "recon": total_recon / n, "kl": total_kl / n}


# ============================================================================
# PLOT DE CURVAS
# ============================================================================

def plot_history(history: dict, save_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss total")
    axes[0].set_xlabel("Época"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_recon"], label="train")
    axes[1].plot(epochs, history["val_recon"], label="val")
    axes[1].set_title("Reconstruction (MSE)")
    axes[1].set_xlabel("Época"); axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["train_kl"], label="train")
    axes[2].plot(epochs, history["val_kl"], label="val")
    axes[2].set_title("KL divergence")
    axes[2].set_xlabel("Época"); axes[2].legend(); axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================

def main(
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    latent_dim: int = LATENT_DIM,
    img_size: int = IMG_SIZE,
    batch_size: int = 64,
    save_name: str = "vae.pt",
    beta: float = 1.0,
    max_train_seconds: Optional[float] = None,
) -> Path:
    set_seed()
    device = get_device()
    print(f"[train] Device: {device}")

    # Data
    train_loader, val_loader, class_names, _ = prepare_data()
    print(f"[train] Clases ({len(class_names)}): {class_names[:5]}...")

    # Modelo
    model = VAE(latent_dim=latent_dim, img_size=img_size).to(device)
    print(f"[train] Parámetros: {count_parameters(model):,}")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # Historial
    history = {
        "train_loss": [], "val_loss": [],
        "train_recon": [], "val_recon": [],
        "train_kl": [], "val_kl": [],
        "epoch_time": [],
    }

    best_val = float("inf")
    ensure_dir(MODELS_DIR)
    ensure_dir(PLOTS_DIR)
    best_path = MODELS_DIR / f"best_{save_name}"
    last_path = MODELS_DIR / f"last_{save_name}"

    t_start = time.time()
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, device, beta=beta)
        va = validate(model, val_loader, device, beta=beta)
        scheduler.step(va["loss"])
        dt = time.time() - t0
        elapsed = time.time() - t_start

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["train_recon"].append(tr["recon"])
        history["val_recon"].append(va["recon"])
        history["train_kl"].append(tr["kl"])
        history["val_kl"].append(va["kl"])
        history["epoch_time"].append(dt)

        print(
            f"Epoca {epoch:3d}/{num_epochs} | "
            f"train: loss={tr['loss']:.4f} recon={tr['recon']:.4f} kl={tr['kl']:.4f} | "
            f"val: loss={va['loss']:.4f} recon={va['recon']:.4f} kl={va['kl']:.4f} | "
            f"{dt:.1f}s (total {format_time(elapsed)})"
        )

        if va["loss"] < best_val:
            best_val = va["loss"]
            save_checkpoint(model, optimizer, epoch, va, best_path)
            print(f"  -> nuevo mejor val_loss, guardado en {best_path.name}")

        save_checkpoint(model, optimizer, epoch, va, last_path)
        plot_history(history, PLOTS_DIR / "training_curves.png")

        # Guardar historial en JSON por si se cierra el script
        with open(LOGS_DIR / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        if max_train_seconds and elapsed > max_train_seconds:
            print(f"[train] Límite de tiempo {max_train_seconds}s alcanzado, parando.")
            break

    print(f"\n[train] Entrenamiento finalizado. Mejor val_loss: {best_val:.4f}")
    print(f"[train] Mejor modelo: {best_path}")
    print(f"[train] Último modelo: {last_path}")
    return best_path


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar VAE en Fruits 360")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--save-name", type=str, default="vae.pt")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Límite de tiempo total (útil para demo)")
    args = parser.parse_args()

    main(
        num_epochs=args.epochs,
        learning_rate=args.lr,
        latent_dim=args.latent_dim,
        img_size=args.img_size,
        batch_size=args.batch_size,
        beta=args.beta,
        save_name=args.save_name,
        max_train_seconds=args.max_seconds,
    )
