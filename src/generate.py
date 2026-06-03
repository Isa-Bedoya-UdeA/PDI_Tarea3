"""
Funciones de generación con el VAE entrenado:
  - sample_random:        muestreo del prior
  - reconstruct:          encoder + decoder
  - interpolate:          interpolación entre dos imágenes en el espacio latente
  - mutate:               mutaciones controladas alrededor de un punto latente
  - class_conditional_sample:  para cada clase, encontrar mu medio y muestrear
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from .utils import IMG_SIZE, LATENT_DIM, get_device
from .vae_model import VAE


# ============================================================================
# CARGA DEL MODELO
# ============================================================================

def load_model(checkpoint_path: Path, device: Optional[torch.device] = None) -> VAE:
    """Carga un VAE desde un checkpoint."""
    device = device or get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = VAE(
        latent_dim=ckpt.get("latent_dim", LATENT_DIM),
        img_size=ckpt.get("img_size", IMG_SIZE),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ============================================================================
# UTILIDADES DE TENSORES
# ============================================================================

def tensor_to_pil(x: torch.Tensor) -> np.ndarray:
    """Convierte (C, H, W) en [0, 1] a numpy (H, W, 3) uint8."""
    x = x.detach().cpu().clamp(0, 1)
    arr = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return arr


# ============================================================================
# SAMPLING
# ============================================================================

@torch.no_grad()
def sample_random(
    model: VAE,
    n: int = 1,
    temperature: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Muestrea N imágenes del prior.
    temperature: escala la desviación estándar del ruido (>1 = más diverso).
    """
    device = device or get_device()
    z = torch.randn(n, model.latent_dim, device=device) * temperature
    out = model.decode(z)
    return out  # (N, 3, H, W) en [0, 1]


# ============================================================================
# RECONSTRUCCIÓN
# ============================================================================

@torch.no_grad()
def reconstruct(
    model: VAE,
    images: torch.Tensor,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Codifica y reconstruye un batch de imágenes.
    images: (B, 3, H, W) en [0, 1]
    Returns: (reconstrucciones, vectores latentes mu)
    """
    device = device or get_device()
    images = images.to(device)
    mu, logvar = model.encode(images)
    z = mu  # en eval usamos mu directamente
    recon = model.decode(z)
    return recon, mu


# ============================================================================
# INTERPOLACIÓN
# ============================================================================

@torch.no_grad()
def interpolate(
    model: VAE,
    z1: torch.Tensor,
    z2: torch.Tensor,
    n_steps: int = 8,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Interpola entre dos vectores latentes.
    z1, z2: (LATENT_DIM,)
    Returns: (n_steps, 3, H, W)
    """
    device = device or get_device()
    z1 = z1.to(device)
    z2 = z2.to(device)
    alphas = torch.linspace(0, 1, n_steps, device=device)
    # (n_steps, latent_dim)
    z_interp = z1.unsqueeze(0) * (1 - alphas).unsqueeze(1) + z2.unsqueeze(0) * alphas.unsqueeze(1)
    return model.decode(z_interp)


# ============================================================================
# MUTACIONES
# ============================================================================

@torch.no_grad()
def mutate(
    model: VAE,
    z_base: torch.Tensor,
    n_mutations: int = 8,
    std: float = 0.5,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Genera n_mutaciones alrededor de z_base con ruido gaussiano.
    std: desviación estándar del ruido (más alto = más lejos del original).
    """
    device = device or get_device()
    z_base = z_base.to(device)
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(n_mutations, model.latent_dim, device=device, generator=g) * std
    else:
        noise = torch.randn(n_mutations, model.latent_dim, device=device) * std
    z_mut = z_base.unsqueeze(0) + noise
    return model.decode(z_mut)


# ============================================================================
# CLASE-CONDICIONAL
# ============================================================================

@torch.no_grad()
def class_mean_latent(
    model: VAE,
    images: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Calcula el mu medio de un batch de imágenes (prototipo de la clase)."""
    device = device or get_device()
    images = images.to(device)
    mu, _ = model.encode(images)
    return mu.mean(dim=0)


@torch.no_grad()
def sample_around_class(
    model: VAE,
    z_class: torch.Tensor,
    n: int = 5,
    std: float = 0.3,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Genera N muestras alrededor de un centro de clase (z_class).
    Útil para 'genera 5 frutas nuevas' de la misma clase.
    """
    device = device or get_device()
    z_class = z_class.to(device)
    noise = torch.randn(n, model.latent_dim, device=device) * std
    z = z_class.unsqueeze(0) + noise
    return model.decode(z)
