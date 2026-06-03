"""Test: valida la pipeline completa con el modelo entrenado."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch
from PIL import Image
from torchvision import transforms

from src.generate import load_model, sample_random, reconstruct, mutate, interpolate
from src.data_loader import download_dataset
from src.utils import IMG_SIZE


def get_real_tensor(class_name, n, seed=0):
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
    tensors = [tfm(Image.open(p).convert("RGB")) for p in selected]
    return torch.stack(tensors)


def grid(t: torch.Tensor, cols: int, path: Path):
    t = (t.clamp(0, 1) * 255).byte().cpu()
    n = t.size(0)
    rows = (n + cols - 1) // cols
    h, w = t.shape[2], t.shape[3]
    g = Image.new("RGB", (w * cols, h * rows), "white")
    for i, img in enumerate(t):
        p = Image.fromarray(img.permute(1, 2, 0).numpy())
        r, c = divmod(i, cols)
        g.paste(p, (c * w, r * h))
    g.save(path)
    return path


def main():
    out_dir = Path("outputs/generations")
    out_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("VALIDACIÓN END-TO-END DEL VAE")
    print("=" * 60)

    # 1. Cargar modelo
    print("\n[1/5] Cargando modelo 'best_vae_demo.pt'...")
    m = load_model("models/best_vae_demo.pt")
    print(f"      OK: latent_dim={m.latent_dim}, img_size={m.img_size}")

    # 2. Sampling desde prior
    print("\n[2/5] Generando 8 muestras del prior...")
    t0 = time.time()
    samples = sample_random(m, n=8, temperature=1.0)
    print(f"      Tiempo: {time.time()-t0:.2f}s, shape: {tuple(samples.shape)}")
    p = grid(samples, 4, out_dir / "real_samples.png")
    print(f"      Guardado: {p}")

    # 3. Reconstruccion
    print("\n[3/5] Reconstruyendo 4 manzanas reales...")
    real = get_real_tensor("Apple 17", 4, seed=10)
    print(f"      Real shape: {tuple(real.shape)}")
    t0 = time.time()
    recon, mu = reconstruct(m, real)
    mse = ((recon - real) ** 2).mean().item()
    print(f"      Tiempo: {time.time()-t0:.2f}s, MSE: {mse:.4f}, PSNR: {10*np.log10(1.0/max(mse,1e-12)):.2f} dB")
    p = grid(torch.cat([real, recon]), 4, out_dir / "real_vs_recon.png")
    print(f"      Guardado: {p}")

    # 4. Mutaciones
    print("\n[4/5] Generando 8 mutaciones a partir de mu[0]...")
    t0 = time.time()
    muts = mutate(m, mu[0], n_mutations=8, std=0.3)
    print(f"      Tiempo: {time.time()-t0:.2f}s, shape: {tuple(muts.shape)}")
    p = grid(muts, 4, out_dir / "real_mutations.png")
    print(f"      Guardado: {p}")

    # 5. Interpolacion
    print("\n[5/5] Interpolando entre mu[0] y mu[1] (10 frames)...")
    t0 = time.time()
    interp = interpolate(m, mu[0], mu[1], n_steps=10)
    print(f"      Tiempo: {time.time()-t0:.2f}s, shape: {tuple(interp.shape)}")
    p = grid(interp, 10, out_dir / "real_interpolation.png")
    print(f"      Guardado: {p}")

    print("\n" + "=" * 60)
    print("RESULTADO: Pipeline funciona end-to-end con modelo real.")
    print("=" * 60)


if __name__ == "__main__":
    import numpy as np
    main()
