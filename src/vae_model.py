"""
Variational Autoencoder (VAE) para imágenes de frutas.

Arquitectura convolucional simétrica:
  Encoder  : (3, 64, 64) → ... → (LATENT_DIM,)
  Sampling : z = mu + sigma * eps,   eps ~ N(0, I)
  Decoder  : (LATENT_DIM,) → ... → (3, 64, 64)
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import IMG_CHANNELS, IMG_SIZE, LATENT_DIM


# ============================================================================
# ENCODER
# ============================================================================

class Encoder(nn.Module):
    """Mapa (B, 3, 64, 64) → (mu, logvar) en R^LATENT_DIM."""

    def __init__(self, latent_dim: int = LATENT_DIM, img_size: int = IMG_SIZE):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size

        # 4 bloques conv con stride 2 → reduce 64 → 32 → 16 → 8 → 4
        self.conv = nn.Sequential(
            nn.Conv2d(IMG_CHANNELS, 32, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),             # 16x16
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),            # 8x8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),           # 4x4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Tamaño aplanado: 256 * 4 * 4 = 4096
        self.flatten_size = 256 * (img_size // 16) ** 2

        self.fc = nn.Sequential(
            nn.Linear(self.flatten_size, 512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Cabezas separadas para mu y logvar (mejor que una sola)
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        h = self.fc(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


# ============================================================================
# DECODER
# ============================================================================

class Decoder(nn.Module):
    """Mapa (B, LATENT_DIM) → (B, 3, 64, 64) en [0, 1]."""

    def __init__(self, latent_dim: int = LATENT_DIM, img_size: int = IMG_SIZE):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size

        self.start_size = img_size // 16
        self.flatten_size = 256 * self.start_size ** 2

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, self.flatten_size),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 4 bloques ConvTranspose con stride 2 → 4 → 8 → 16 → 32 → 64
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 16
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 32
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(32, IMG_CHANNELS, kernel_size=4, stride=2, padding=1),  # 64
            nn.Sigmoid(),  # salida en [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(h.size(0), 256, self.start_size, self.start_size)
        x_hat = self.deconv(h)
        return x_hat


# ============================================================================
# VAE COMPLETO
# ============================================================================

class VAE(nn.Module):
    """Variational Autoencoder: Encoder + Reparametrización + Decoder."""

    def __init__(self, latent_dim: int = LATENT_DIM, img_size: int = IMG_SIZE):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.encoder = Encoder(latent_dim, img_size)
        self.decoder = Decoder(latent_dim, img_size)

    # ------------------------------------------------------------------
    # Reparametrización: z = mu + sigma * eps,  eps ~ N(0, I)
    # ------------------------------------------------------------------
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        # en eval devolvemos mu (sin ruido)
        return mu

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar

    # ------------------------------------------------------------------
    # Helpers para inferencia
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Muestrea N imágenes desde el prior N(0, I)."""
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decode(z)


# ============================================================================
# LOSS
# ============================================================================

def vae_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Loss total = reconstruction + beta * KL divergence.

    Returns:
        total, recon, kl
    """
    # Reconstruction: MSE (sum sobre píxeles, promedio sobre batch)
    recon = F.mse_loss(x_hat, x, reduction="sum") / x.size(0)

    # KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

    total = recon + beta * kl
    return total, recon, kl
