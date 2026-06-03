"""Métricas de evaluación para el VAE."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader

from .vae_model import VAE
from .generate import reconstruct


# ============================================================================
# ERRORES DE RECONSTRUCCIÓN
# ============================================================================

@torch.no_grad()
def reconstruction_errors(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """
    Calcula MSE, MAE, PSNR, SSIM promedio sobre un loader.
    Devuelve también la lista de errores por muestra (para histogramas/anomalías).
    """
    model.eval()
    mse_list, mae_list, psnr_list, ssim_list = [], [], [], []

    for batch in loader:
        x = batch[0].to(device)
        x_hat, _ = reconstruct(model, x, device)
        diff = (x - x_hat) ** 2
        mse = diff.mean(dim=(1, 2, 3)).cpu().numpy()
        mae = (x - x_hat).abs().mean(dim=(1, 2, 3)).cpu().numpy()
        psnr = 10 * torch.log10(1.0 / (diff.mean(dim=(1, 2, 3)) + 1e-12)).cpu().numpy()
        mse_list.extend(mse.tolist())
        mae_list.extend(mae.tolist())
        psnr_list.extend(psnr.tolist())
        # SSIM por imagen
        x_np = x.cpu().permute(0, 2, 3, 1).numpy()
        x_hat_np = x_hat.cpu().permute(0, 2, 3, 1).numpy()
        for i in range(x.size(0)):
            try:
                s = ssim(x_np[i], x_hat_np[i], channel_axis=2, data_range=1.0)
                ssim_list.append(float(s))
            except Exception:
                pass

    return {
        "mse_mean": float(np.mean(mse_list)),
        "mse_std":  float(np.std(mse_list)),
        "mae_mean": float(np.mean(mae_list)),
        "psnr_mean": float(np.mean(psnr_list)),
        "ssim_mean": float(np.mean(ssim_list)) if ssim_list else 0.0,
        "mse_per_sample": np.array(mse_list),
    }


# ============================================================================
# LATENT SPACE — estadísticas
# ============================================================================

@torch.no_grad()
def latent_statistics(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 50,
) -> dict:
    """Devuelve la media de mu y logvar promedio (debería ser ~0 y ~0 si el VAE está bien entrenado)."""
    model.eval()
    mus, logvars = [], []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        x = batch[0].to(device)
        mu, logvar = model.encode(x)
        mus.append(mu.cpu().numpy())
        logvars.append(logvar.cpu().numpy())
    mus = np.concatenate(mus, axis=0)
    logvars = np.concatenate(logvars, axis=0)
    return {
        "mu_mean": float(mus.mean()),
        "mu_std":  float(mus.std()),
        "logvar_mean": float(logvars.mean()),
        "logvar_std":  float(logvars.std()),
        "n_samples": int(mus.shape[0]),
    }


# ============================================================================
# VISUALIZACIÓN DEL ESPACIO LATENTE
# ============================================================================

@torch.no_grad()
def latent_embeddings(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 2000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Devuelve (embeddings, labels) para graficar con t-SNE / UMAP.
    embeddings: (N, latent_dim)
    labels:     (N,)
    """
    model.eval()
    embs, labs = [], []
    n = 0
    for batch in loader:
        x, y, _ = batch
        x = x.to(device)
        mu, _ = model.encode(x)
        embs.append(mu.cpu().numpy())
        labs.append(y.numpy())
        n += x.size(0)
        if n >= max_samples:
            break
    embs = np.concatenate(embs, axis=0)[:max_samples]
    labs = np.concatenate(labs, axis=0)[:max_samples]
    return embs, labs


# ============================================================================
# FID — Fréchet Distance (versión simplificada en el espacio latente del VAE)
# ============================================================================

@torch.no_grad()
def extract_vae_features(
    model: VAE,
    images: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    Extrae features latentes (mu, 128-dim) de un batch de imágenes.
    Se usa como 'features' para calcular FID en el espacio latente.
    """
    model.eval()
    images = images.to(device)
    mu, _ = model.encode(images)
    return mu.cpu().numpy()


def frechet_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """
    Fréchet Distance entre dos distribuciones gaussianas N(mu, Sigma) ajustadas
    a los features dados.

    FID = ||mu_a - mu_b||^2 + Tr(Sigma_a + Sigma_b - 2*sqrt(Sigma_a @ Sigma_b))

    Métrica estándar de calidad de modelos generativos. Aquí la calculamos
    en el espacio latente del VAE (128 dims) en vez del espacio de features
    de InceptionV3 (2048 dims), lo cual es válido conceptualmente y
    computacionalmente más barato.
    """
    from scipy import linalg
    mu_a = feat_a.mean(axis=0)
    mu_b = feat_b.mean(axis=0)
    sigma_a = np.cov(feat_a, rowvar=False)
    sigma_b = np.cov(feat_b, rowvar=False)

    diff = mu_a - mu_b
    # sqrt del producto de covarianzas
    covmean, _ = linalg.sqrtm(sigma_a @ sigma_b, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_a.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma_a + offset) @ (sigma_b + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma_a + sigma_b - 2 * covmean))
    return fid


@torch.no_grad()
def compute_fid(
    model: VAE,
    real_loader: DataLoader,
    generated: torch.Tensor,
    device: torch.device,
    max_real: int = 500,
) -> dict:
    """
    Calcula FID entre imágenes reales (de un loader) y un batch de imágenes
    generadas. Devuelve el valor y los features usados.
    """
    real_feats = []
    n = 0
    for batch in real_loader:
        x = batch[0].to(device)
        feats = extract_vae_features(model, x, device)
        real_feats.append(feats)
        n += x.size(0)
        if n >= max_real:
            break
    real_feats = np.concatenate(real_feats, axis=0)[:max_real]

    gen_feats = extract_vae_features(model, generated, device)

    fid = frechet_distance(real_feats, gen_feats)
    return {
        "fid": fid,
        "n_real": int(real_feats.shape[0]),
        "n_gen":  int(gen_feats.shape[0]),
        "real_feats": real_feats,
        "gen_feats":  gen_feats,
    }


# ============================================================================
# LOG-LIKELIHOOD ESTIMADO
# ============================================================================

@torch.no_grad()
def class_prototype(
    model: VAE,
    images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Calcula el prototipo latente de una clase (media de mu)."""
    images = images.to(device)
    mu, _ = model.encode(images)
    return mu.mean(dim=0)


@torch.no_grad()
def estimate_log_likelihood(
    model: VAE,
    generated: torch.Tensor,
    z_used: torch.Tensor,
    real_images: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    Estima un 'log-likelihood' por imagen generada.

    Combina dos señales:
      - log p(z) = -0.5 * ||z||^2    (prior N(0, I))
      - similitud al prototipo de clase = -||z - mu_clase||^2

    Score alto = 'típica' (latente cerca del prior y del prototipo de la clase)

    Returns: array (N,) de scores (mayor = más probable).
    """
    generated = generated.to(device)
    z_used = z_used.to(device)
    real_images = real_images.to(device)

    mu_class = class_prototype(model, real_images, device)

    # log p(z) bajo el prior
    log_prior = -0.5 * (z_used ** 2).sum(dim=1)  # (N,)

    # -||z - mu_clase||^2
    log_class = -((z_used - mu_class.unsqueeze(0)) ** 2).sum(dim=1)  # (N,)

    scores = log_prior + log_class
    return scores.cpu().numpy()
