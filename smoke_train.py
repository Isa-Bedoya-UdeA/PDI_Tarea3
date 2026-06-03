"""Smoke test: 1 epoch para medir tiempo de entrenamiento."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch
from torch import optim

from src.data_loader import download_dataset, get_dataloaders
from src.train import train_one_epoch, validate
from src.utils import get_device
from src.vae_model import VAE


def main():
    device = get_device()
    print(f"Device: {device}")

    path = download_dataset()
    train_loader, val_loader, classes = get_dataloaders(path, None, batch_size=64)
    model = VAE().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print("Entrenando 1 epoca para medir tiempo...")
    t0 = time.time()
    tr = train_one_epoch(model, train_loader, optimizer, device)
    va = validate(model, val_loader, device)
    dt = time.time() - t0
    print(f"1 epoca: {dt:.1f}s")
    print(f"  train loss: {tr['loss']:.4f}  recon: {tr['recon']:.4f}  kl: {tr['kl']:.4f}")
    print(f"  val   loss: {va['loss']:.4f}  recon: {va['recon']:.4f}  kl: {va['kl']:.4f}")
    print(f"Tiempo estimado para 30 epocas: {dt * 30 / 60:.1f} min")
    print(f"Tiempo estimado para 60 epocas: {dt * 60 / 60:.1f} min")


if __name__ == "__main__":
    main()
