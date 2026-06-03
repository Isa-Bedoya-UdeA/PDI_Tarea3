"""Test de las nuevas features: FID, log-likelihood, gallery zip."""
import io
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import (
    compute_fid, estimate_log_likelihood, frechet_distance,
    class_prototype, extract_vae_features,
)
from src.generate import load_model, sample_random, sample_around_class
from src.data_loader import download_dataset
from src.utils import get_device


def get_real_tensor(class_name, n, seed=0):
    """Carga n imagenes reales de una clase como tensor."""
    from torchvision import transforms
    from PIL import Image as PILImage
    path = download_dataset()
    train_dir = path / "Training" / class_name
    all_imgs = sorted(train_dir.glob("*.jpg"))
    selected = all_imgs[seed % len(all_imgs): seed % len(all_imgs) + n]
    if len(selected) < n:
        selected = (selected + all_imgs)[:n]
    tfm = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    tensors = [tfm(PILImage.open(p).convert("RGB")) for p in selected]
    return torch.stack(tensors)


def main():
    print("=" * 60)
    print("TEST NUEVAS FEATURES (FID + Log-Likelihood + ZIP)")
    print("=" * 60)

    device = get_device()
    print(f"\nDevice: {device}")

    # 1. Cargar modelo
    print("\n[1/6] Cargando modelo...")
    m = load_model("models/best_vae_demo.pt")
    print(f"      OK: latent_dim={m.latent_dim}, img_size={m.img_size}")

    # 2. Cargar imagenes reales
    print("\n[2/6] Cargando 20 imagenes reales de Apple 17...")
    real = get_real_tensor("Apple 17", 20, seed=0)
    print(f"      Shape: {real.shape}")

    # 3. Generar muestras
    print("\n[3/6] Generando 16 muestras desde el prior...")
    sampled = sample_random(m, n=16, temperature=1.0)
    print(f"      Shape: {sampled.shape}")

    # 4. Test FID
    print("\n[4/6] Calculando FID (con loader de 200 reales)...")
    def make_loader(class_name, n=200):
        from torchvision import transforms
        from PIL import Image as PILImage
        path = download_dataset()
        train_dir = path / "Training" / class_name
        all_imgs = sorted(train_dir.glob("*.jpg"))[:n]
        tfm = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])
        tensors = [tfm(PILImage.open(p).convert("RGB")) for p in all_imgs]
        return DataLoader(TensorDataset(torch.stack(tensors)), batch_size=32, shuffle=False)

    loader = make_loader("Apple 17", n=200)
    t0 = time.time()
    fid_result = compute_fid(m, loader, sampled, device, max_real=200)
    print(f"      FID = {fid_result['fid']:.4f} (calculado en {time.time()-t0:.2f}s)")
    print(f"      Features reales: {fid_result['n_real']}, generadas: {fid_result['n_gen']}")

    # 5. Test log-likelihood
    print("\n[5/6] Calculando log-likelihood estimado...")
    # Generar alrededor del prototipo con z_used conocido
    proto = class_prototype(m, real, device)
    z_used = proto.unsqueeze(0) + torch.randn(16, m.latent_dim) * 0.3
    with torch.no_grad():
        images = m.decode(z_used.to(device))
    scores = estimate_log_likelihood(m, images, z_used, real, device)
    print(f"      Scores (16 muestras): min={scores.min():.1f}, max={scores.max():.1f}, mean={scores.mean():.1f}")
    print(f"      Top 3: {sorted(scores, reverse=True)[:3]}")
    print(f"      Bottom 3: {sorted(scores)[:3]}")

    # 6. Test gallery ZIP
    print("\n[6/6] Generando ZIP con 8 imagenes...")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, t in enumerate(sampled[:8]):
            from PIL import Image as PILImage
            arr = (t.clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).astype("uint8")
            img = PILImage.fromarray(arr)
            img_buf = io.BytesIO()
            img.save(img_buf, format="PNG")
            zf.writestr(f"fruta_{i+1:02d}.png", img_buf.getvalue())
    zip_size = len(buf.getvalue())
    print(f"      ZIP generado: {zip_size / 1024:.1f} KB con 8 imagenes")

    print("\n" + "=" * 60)
    print("TODAS LAS FEATURES FUNCIONAN")
    print("=" * 60)


if __name__ == "__main__":
    main()
