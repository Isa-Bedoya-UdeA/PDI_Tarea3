"""
app.py — Laboratorio de Frutas Sintéticas (VAE)
=================================================

Aplicación principal en Streamlit para la Tarea 3 de PDI.
VAE entrenado sobre Fruits 360 (12 clases) — Alternativa A.

Para ejecutar:
    streamlit run app.py
"""

import io
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.generate import (
    load_model, sample_random, reconstruct, interpolate, mutate,
    sample_around_class, class_mean_latent, tensor_to_pil,
)
from src.evaluate import (
    compute_fid, estimate_log_likelihood, class_prototype, frechet_distance,
)
from src.training_ui import (
    is_training_running, start_training, read_training_log,
    parse_last_epoch, parse_history_json, clear_training_state,
)
from src.utils import (
    MODELS_DIR, IMG_SIZE, LATENT_DIM, get_device, list_checkpoints,
)


# ============================================================================
# CONFIGURACIÓN DE PÁGINA
# ============================================================================

st.set_page_config(
    page_title="Laboratorio de Frutas Sintéticas",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# MAPPING DE CLASES (Fruits 360 dataset)
# ============================================================================

FRUITS = {
    "🍎 Manzana":      {"class_id": 0,  "name": "Apple 17"},
    "🍌 Plátano":      {"class_id": 1,  "name": "Banana 4"},
    "🍓 Fresa":        {"class_id": 2,  "name": "Strawberry 3"},
    "🍇 Uva":          {"class_id": 3,  "name": "Grape pink 2"},
    "🍊 Naranja":      {"class_id": 4,  "name": "Orange 4"},
    "🍑 Durazno":      {"class_id": 5,  "name": "Peach 3"},
    "🍒 Cereza":       {"class_id": 6,  "name": "Cherry 3"},
    "🍐 Pera":         {"class_id": 7,  "name": "Pear 9"},
    "🥑 Aguacate":     {"class_id": 8,  "name": "Avocado Black 2"},
    "🟠 Papaya":       {"class_id": 9,  "name": "Papaya 2"},
    "🟣 Ciruela":      {"class_id": 10, "name": "Plum 4"},
    "🍅 Tomate":       {"class_id": 11, "name": "Tomato 8"},
}


# ============================================================================
# CARGA DEL MODELO Y DATOS
# ============================================================================

@st.cache_resource(show_spinner="Cargando modelo VAE...")
def get_model(checkpoint_path: str):
    """Carga el modelo VAE desde el checkpoint (cacheado)."""
    path = Path(checkpoint_path) if not Path(checkpoint_path).is_absolute() else Path(checkpoint_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    if not path.exists():
        return None, f"No se encontro {path}. Entrena un modelo o revisa la ruta."
    try:
        model = load_model(path)
        return model, None
    except Exception as e:
        return None, f"Error al cargar modelo: {e}"


@st.cache_resource(show_spinner="Cargando datos...")
def get_real_images(class_name: str, n: int = 8, _seed: int = 0):
    """Carga N imagenes reales del dataset para una clase."""
    from src.data_loader import download_dataset
    try:
        path = download_dataset()
        train_dir = path / "Training" / class_name
        if not train_dir.exists():
            return None
        all_imgs = sorted(train_dir.glob("*.jpg"))[:100]
        if not all_imgs:
            return None
        from torchvision import transforms
        tfm = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
        ])
        selected = all_imgs[_seed % len(all_imgs): _seed % len(all_imgs) + n]
        if len(selected) < n:
            selected = (selected + all_imgs)[:n]
        tensors = []
        for p in selected:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(tfm(img))
            except Exception:
                pass
        return torch.stack(tensors) if tensors else None
    except Exception as e:
        st.warning(f"No se pudieron cargar imagenes reales: {e}")
        return None


@st.cache_resource(show_spinner="Cargando dataloader para FID...")
def get_class_loader(class_name: str, max_samples: int = 500):
    """Devuelve un DataLoader de PyTorch con imagenes de una clase (para FID)."""
    from torch.utils.data import DataLoader, TensorDataset
    imgs = get_real_images(class_name, n=max_samples, _seed=0)
    if imgs is None:
        return None
    ds = TensorDataset(imgs)
    return DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)


# ============================================================================
# HELPERS DE CONVERSIÓN
# ============================================================================

def to_pil(x: torch.Tensor) -> Image.Image:
    """Tensor (3, H, W) en [0,1] -> PIL Image."""
    arr = tensor_to_pil(x)
    return Image.fromarray(arr)


def tensor_to_png_bytes(x: torch.Tensor) -> bytes:
    """Tensor (3, H, W) en [0,1] -> bytes PNG."""
    return to_pil(x).tobytes()


def grid_pil(tensors: torch.Tensor, cols: int = 4) -> Image.Image:
    """Convierte un batch (N, 3, H, W) en una imagen-grid PIL."""
    tensors = (tensors.clamp(0, 1).cpu() * 255).byte()
    n = tensors.size(0)
    rows = (n + cols - 1) // cols
    h, w = tensors.shape[2], tensors.shape[3]
    grid = Image.new("RGB", (w * cols, h * rows), color="white")
    for i, t in enumerate(tensors):
        img = Image.fromarray(t.permute(1, 2, 0).numpy())
        r, c = divmod(i, cols)
        grid.paste(img, (c * w, r * h))
    return grid


def gallery_zip_bytes(tensors: torch.Tensor, prefix: str = "fruta") -> bytes:
    """Convierte un batch en un ZIP con PNGs individuales. Retorna bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, t in enumerate(tensors):
            img_bytes = tensor_to_png_bytes(t)
            zf.writestr(f"{prefix}_{i+1:02d}.png", img_bytes)
    return buf.getvalue()


# ============================================================================
# SIDEBAR
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent


def render_sidebar() -> dict:
    with st.sidebar:
        st.title("⚙️ Configuración")
        st.markdown("---")

        # SECCIÓN: MODELO
        st.subheader("🧠 Modelo")
        checkpoints = list_checkpoints()

        if checkpoints:
            ckpt_names = [p.name for p in checkpoints]
            default_idx = 0
            for i, n in enumerate(ckpt_names):
                if n.startswith("best_"):
                    default_idx = i
                    break
            selected_ckpt = st.selectbox(
                "Checkpoint disponible",
                options=ckpt_names,
                index=default_idx,
                help="Modelos entrenados guardados en models/",
            )
            ckpt_path = f"models/{selected_ckpt}"
            model, error = get_model(ckpt_path)
            if error:
                st.error(error)
                model = None
            else:
                st.success(f"✅ {sum(p.numel() for p in model.parameters()):,} parámetros")
        else:
            st.warning("No hay modelos entrenados en `models/`.")
            model = None
            selected_ckpt = None

        # SECCIÓN: ENTRENAR NUEVO MODELO
        st.markdown("---")
        with st.expander("🚂 Entrenar nuevo modelo", expanded=not bool(checkpoints)):
            st.caption("Lanza el entrenamiento en background.")
            new_epochs = st.number_input("Épocas", min_value=1, max_value=200, value=15, step=1)
            new_batch = st.number_input("Batch size", min_value=8, max_value=256, value=64, step=8)
            new_latent = st.selectbox("Dimensión latente", options=[64, 128, 256], index=1)
            new_imgsize = st.selectbox("Tamaño de imagen", options=[32, 64, 96, 128], index=1)
            new_name = st.text_input("Nombre del modelo (sin extensión)", value="vae_demo")

            training = is_training_running()
            if not training:
                if st.button("🚀 Iniciar entrenamiento", type="primary", use_container_width=True):
                    try:
                        start_training(
                            epochs=int(new_epochs),
                            batch_size=int(new_batch),
                            latent_dim=int(new_latent),
                            img_size=int(new_imgsize),
                            save_name=new_name + ".pt",
                            project_root=PROJECT_ROOT,
                        )
                        st.success("✅ Entrenamiento lanzado en background.")
                        time.sleep(1.5)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error al lanzar entrenamiento: {e}")
            else:
                st.warning("⏳ Hay un entrenamiento en curso.")
                if st.button("🛑 Limpiar estado (si se colgó)", use_container_width=True):
                    clear_training_state()
                    st.rerun()

        # PROGRESO DE ENTRENAMIENTO
        if is_training_running():
            st.markdown("---")
            st.subheader("📈 Progreso del entrenamiento")
            log_lines = read_training_log()
            stats = parse_last_epoch(log_lines) or parse_history_json()
            if stats:
                if stats.get("total"):
                    progress = stats["epoch"] / stats["total"]
                    st.progress(progress, text=f"Época {stats['epoch']}/{stats['total']}")
                else:
                    st.progress(0.5, text=f"Época {stats['epoch']} completada")
                c1, c2 = st.columns(2)
                c1.metric("Train loss", f"{stats['train_loss']:.2f}")
                c2.metric("Val loss",   f"{stats['val_loss']:.2f}")
            else:
                st.info("Entrenamiento iniciándose...")
            time.sleep(5)
            st.rerun()

        # FRUTA OBJETIVO
        st.markdown("---")
        st.subheader("🎯 Fruta objetivo")
        fruit_display = st.selectbox(
            "Clase de fruta",
            options=list(FRUITS.keys()),
            index=0,
        )
        fruit_class = FRUITS[fruit_display]["name"]
        fruit_id = FRUITS[fruit_display]["class_id"]

        st.markdown("---")
        st.subheader("🔧 Parámetros de generación")
        n_samples = st.slider("¿Cuántas generar?", 1, 20, 8, step=1)
        temperature = st.slider(
            "Temperatura (diversidad)",
            min_value=0.1, max_value=3.0, value=1.0, step=0.1,
        )
        mutation_std = st.slider(
            "Std de mutación",
            min_value=0.0, max_value=2.0, value=0.4, step=0.05,
        )

        st.markdown("---")
        st.info(
            f"**Espacio latente:** {LATENT_DIM} dimensiones\n\n"
            f"**Tamaño de imagen:** {IMG_SIZE}×{IMG_SIZE} px\n\n"
            f"**Device:** {get_device()}",
        )
        st.markdown("---")
        st.caption("Equipo 4 · VAEs · UdeA 2026")

    return {
        "model": model,
        "fruit_display": fruit_display,
        "fruit_class": fruit_class,
        "fruit_id": fruit_id,
        "n_samples": n_samples,
        "temperature": temperature,
        "mutation_std": mutation_std,
    }


# ============================================================================
# HEADER
# ============================================================================

def render_header():
    st.markdown(
        """
        <h1 style='text-align: center; color: #e74c3c;'>
            🍓 Laboratorio de Frutas Sintéticas
        </h1>
        <p style='text-align: center; color: #7f8c8d; font-size: 1.1em;'>
            VAE entrenado sobre Fruits 360 · Genera, muta y explora el espacio latente
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")


# ============================================================================
# TAB 1 — GENERAR
# ============================================================================

def tab_generate(cfg: dict):
    st.header("✨ Generar frutas nuevas")
    st.write("Muestrea del prior del VAE o alrededor del prototipo de la clase.")

    col_btn1, col_btn2, col_info = st.columns([1, 1, 4])
    with col_btn1:
        btn_prior = st.button("🎲 Desde prior", type="primary", use_container_width=True)
    with col_btn2:
        btn_class = st.button(f"📌 De la clase", use_container_width=True)

    if btn_prior or btn_class:
        with st.spinner("Generando..."):
            model = cfg["model"]
            n = cfg["n_samples"]
            temp = cfg["temperature"]
            t0 = time.time()

            if btn_class:
                proto_z = class_mean_latent(model, get_real_images(cfg["fruit_class"], n=20, _seed=0))
                if proto_z is not None:
                    z_used = proto_z.unsqueeze(0) + torch.randn(n, model.latent_dim) * cfg["mutation_std"]
                    images = model.decode(z_used)
                    mode = "prototipo de clase"
                else:
                    z_used = torch.randn(n, model.latent_dim) * temp
                    images = model.decode(z_used)
                    mode = "prior (fallback)"
            else:
                z_used = torch.randn(n, model.latent_dim) * temp
                images = model.decode(z_used)
                mode = "prior"

            dt = time.time() - t0

        st.session_state["generated"] = {
            "images": images,
            "z_used": z_used,
            "fruit": cfg["fruit_class"],
            "n": n,
            "elapsed": dt,
            "mode": mode,
            "temp": temp,
        }

    data = st.session_state.get("generated")
    if data:
        st.success(
            f"✅ {data['n']} {data['fruit']} generadas en {data['elapsed']:.2f}s "
            f"(modo: {data['mode']}, T={data['temp']:.1f})"
        )
        # Galería con descarga individual
        cols = st.columns(min(5, data["n"]))
        for i in range(data["n"]):
            with cols[i % len(cols)]:
                st.image(to_pil(data["images"][i]), use_container_width=True)
                st.caption(f"#{i+1}")
                st.download_button(
                    label="💾 PNG",
                    data=tensor_to_png_bytes(data["images"][i]),
                    file_name=f"{data['fruit'].replace(' ', '_')}_{i+1:02d}.png",
                    mime="image/png",
                    key=f"dl_gen_{i}",
                )

        # Descarga ZIP
        st.markdown("---")
        zip_bytes = gallery_zip_bytes(data["images"], prefix=f"{data['fruit'].replace(' ', '_')}")
        st.download_button(
            label="📥 Descargar todas como ZIP",
            data=zip_bytes,
            file_name=f"generadas_{data['fruit'].replace(' ', '_')}.zip",
            mime="application/zip",
        )
    else:
        st.info("👆 Pulsa un botón para generar frutas.")


# ============================================================================
# TAB 2 — MUTACIONES (con sliders por dimensión)
# ============================================================================

def tab_mutations(cfg: dict):
    st.header("🧬 Mutaciones en el espacio latente")
    st.write(
        "Tomamos una imagen real, la codificamos a `z`, y mutamos ese vector "
        "para generar variantes. Mueve los **sliders por dimensión** para controlar "
        "cada coordenada del vector latente de forma individual."
    )

    col_pick, col_btn = st.columns([1, 1])
    with col_pick:
        n_real = st.slider("Imagen real de partida", 0, 19, 0, 1)
    with col_btn:
        go = st.button("🧬 Generar mutaciones", type="primary", use_container_width=True)

    if go or "mut_base" not in st.session_state:
        with st.spinner("Codificando imagen real..."):
            model = cfg["model"]
            real_imgs = get_real_images(cfg["fruit_class"], n=1, _seed=n_real)
            if real_imgs is None:
                st.error("No se pudo cargar la imagen real de partida.")
                return
            t0 = time.time()
            recon, mu = reconstruct(model, real_imgs)
            # Generar mutaciones automaticas
            mutations = mutate(model, mu[0], n_mutations=cfg["n_samples"], std=cfg["mutation_std"])
            dt = time.time() - t0
            st.session_state["mut_base"] = {
                "real": real_imgs[0],
                "recon": recon[0],
                "mu": mu[0].cpu().numpy(),
                "mutations": mutations,
                "elapsed": dt,
            }

    data = st.session_state.get("mut_base")
    if data is None:
        return
    st.success(f"✅ Imagen codificada en {data['elapsed']:.2f}s. "
               f"Vector latente (norma={np.linalg.norm(data['mu']):.2f})")

    # Mostrar original y reconstruida
    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        st.markdown("**Real**")
        st.image(to_pil(data["real"]), use_container_width=True)
    with c2:
        st.markdown("**Reconstruida**")
        st.image(to_pil(data["recon"]), use_container_width=True)
    with c3:
        st.markdown("**Mutaciones automáticas**")
        st.image(grid_pil(data["mutations"], cols=4), use_container_width=True)

    st.markdown("---")
    st.subheader("🎚️ Control manual por dimensión del espacio latente")
    st.caption(
        "Mueve los sliders para alterar coordenadas específicas de `z`. "
        "La imagen se actualiza en vivo."
    )

    n_sliders = 8
    cols = st.columns(4)
    slider_values = []
    for i in range(n_sliders):
        with cols[i % 4]:
            v = st.slider(
                f"z[{i}]",
                min_value=-3.0, max_value=3.0,
                value=float(data["mu"][i]), step=0.1,
                key=f"latent_slider_{i}",
            )
            slider_values.append(v)

    # Construir z modificado
    model = cfg["model"]
    z_modified = torch.tensor(data["mu"], dtype=torch.float32).clone()
    for i, v in enumerate(slider_values):
        z_modified[i] = v
    with torch.no_grad():
        z_modified_dev = z_modified.to(get_device()).unsqueeze(0)
        manual_mut = model.decode(z_modified_dev)
    st.markdown("**Imagen con z modificado:**")
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.image(to_pil(data["recon"]), use_container_width=True)
        st.caption("Reconstruida original")
    with c2:
        st.image(to_pil(manual_mut[0]), use_container_width=True)
        st.caption("Mutada (z modificado)")
    with c3:
        st.download_button(
            label="💾 Descargar mutación",
            data=tensor_to_png_bytes(manual_mut[0]),
            file_name=f"mutacion_{cfg['fruit_class'].replace(' ', '_')}.png",
            mime="image/png",
            use_container_width=True,
        )


# ============================================================================
# TAB 3 — REAL vs GENERADA (con FID)
# ============================================================================

def tab_compare(cfg: dict):
    st.header("⚖️ Real vs. Generada")
    st.write(
        f"Comparación de la clase **{cfg['fruit_display']}** "
        f"contra muestras generadas por el VAE. "
        f"**FID** mide la distancia entre las distribuciones latentes."
    )

    n = 8
    with st.spinner("Generando comparación..."):
        model = cfg["model"]
        real_imgs = get_real_images(cfg["fruit_class"], n=n, _seed=42)
        if real_imgs is None:
            st.error("No se pudieron cargar imagenes reales.")
            return
        t0 = time.time()
        recon, _ = reconstruct(model, real_imgs)
        sampled = sample_random(model, n=n, temperature=1.0)

        # Calcular metricas
        mse_recon = ((recon - real_imgs) ** 2).mean().item()
        psnr = 10 * np.log10(1.0 / max(mse_recon, 1e-12))
        try:
            from skimage.metrics import structural_similarity as ssim
            a = real_imgs[0].permute(1, 2, 0).numpy()
            b = recon[0].permute(1, 2, 0).numpy()
            ssim_val = ssim(a, b, channel_axis=2, data_range=1.0)
        except Exception:
            ssim_val = 0.0

        # FID score (en el espacio latente del VAE)
        try:
            loader = get_class_loader(cfg["fruit_class"], max_samples=200)
            fid_result = compute_fid(model, loader, sampled, get_device(), max_real=200)
            fid_value = fid_result["fid"]
        except Exception as e:
            st.warning(f"No se pudo calcular FID: {e}")
            fid_value = None

        dt = time.time() - t0

    col_real, col_recon, col_sampled = st.columns(3)
    with col_real:
        st.subheader("📷 Reales")
        st.image(grid_pil(real_imgs, cols=4), use_container_width=True)
    with col_recon:
        st.subheader("🔄 Reconstruidas")
        st.image(grid_pil(recon, cols=4), use_container_width=True)
    with col_sampled:
        st.subheader("🎲 Muestreadas del prior")
        st.image(grid_pil(sampled, cols=4), use_container_width=True)

    st.markdown("---")
    st.subheader(f"📏 Métricas (calculadas en {dt:.2f}s)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MSE", f"{mse_recon:.4f}")
    c2.metric("PSNR (dB)", f"{psnr:.2f}")
    c3.metric("SSIM (promedio)", f"{ssim_val:.3f}")
    if fid_value is not None:
        # FID < 20 = excelente, 20-50 = bueno, > 50 = mejorable
        delta_color = "inverse" if fid_value < 50 else "off"
        c4.metric("FID (latente)", f"{fid_value:.2f}", help="< 20 = excelente, < 50 = bueno")
    else:
        c4.metric("FID (latente)", "N/A")

    with st.expander("ℹ️ ¿Qué significa cada métrica?"):
        st.markdown(
            """
            - **MSE:** error cuadrático medio por pixel. **Menor es mejor**.
            - **PSNR:** relación señal-ruido en dB. **Mayor es mejor** (> 20 dB = OK).
            - **SSIM:** similitud estructural 0-1. **Mayor es mejor** (> 0.8 = buena reconstrucción).
            - **FID (Fréchet Inception Distance):** distancia entre distribuciones
              de imágenes reales y generadas. Calculado aquí en el espacio
              latente del VAE (128 dims). **Menor es mejor** (< 20 = excelente).
            """
        )


# ============================================================================
# TAB 4 — RANKING DE CALIDAD (log-likelihood)
# ============================================================================

def tab_ranking(cfg: dict):
    st.header("🏆 Ranking de calidad")
    st.write(
        "Generamos N muestras y las ordenamos por **log-likelihood estimado** "
        "(qué tan 'típicas' se ven respecto a la clase). Las mejores son las "
        "más cercanas al prototipo latente y al prior."
    )

    n_total = st.slider("¿Cuántas generar para rankear?", 10, 40, 20, step=2)

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        go = st.button("🎰 Generar y rankear", type="primary", use_container_width=True)

    if go or "ranking" not in st.session_state:
        with st.spinner(f"Generando {n_total} muestras y calculando scores..."):
            model = cfg["model"]
            real_imgs = get_real_images(cfg["fruit_class"], n=20, _seed=0)
            if real_imgs is None:
                st.error("No se pudieron cargar imagenes reales de la clase.")
                return
            t0 = time.time()
            # Generar alrededor del prototipo de clase (para que sean "típicas")
            proto = class_mean_latent(model, real_imgs)
            z_used = proto.unsqueeze(0) + torch.randn(n_total, model.latent_dim) * cfg["mutation_std"]
            images = model.decode(z_used)
            # Calcular scores
            scores = estimate_log_likelihood(model, images, z_used, real_imgs, get_device())
            dt = time.time() - t0

        st.session_state["ranking"] = {
            "images": images,
            "z_used": z_used,
            "scores": scores,
            "fruit": cfg["fruit_class"],
            "n": n_total,
            "elapsed": dt,
        }

    data = st.session_state.get("ranking")
    if data is None:
        return

    st.success(
        f"✅ {data['n']} muestras rankeadas en {data['elapsed']:.2f}s. "
        f"Score max={data['scores'].max():.1f}, min={data['scores'].min():.1f}"
    )

    # Construir tabla
    order = np.argsort(-data["scores"])  # mayor a menor
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({
            "Rank": rank,
            "Muestra": f"#{int(idx)+1}",
            "log-likelihood": float(data["scores"][idx]),
            "Estrellas": "⭐" * min(5, max(1, int(1 + 4 * (data["scores"][idx] - data["scores"].min()) / (data["scores"].max() - data["scores"].min() + 1e-9)))),
        })
    df = pd.DataFrame(rows)
    st.dataframe(
        df.style.background_gradient(subset=["log-likelihood"], cmap="Greens"),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")
    st.subheader("🏅 Top 6 (las más típicas)")
    top6_idx = order[:6]
    cols = st.columns(6)
    for col, idx in zip(cols, top6_idx):
        with col:
            st.image(to_pil(data["images"][idx]), use_container_width=True)
            st.caption(f"Rank #{int(idx)+1} · score {data['scores'][idx]:.1f}")
            st.download_button(
                label="💾",
                data=tensor_to_png_bytes(data["images"][idx]),
                file_name=f"top_{cfg['fruit_class'].replace(' ', '_')}_{int(idx)+1}.png",
                mime="image/png",
                key=f"dl_top_{idx}",
            )


# ============================================================================
# TAB 5 — ESPACIO LATENTE (t-SNE + interpolación)
# ============================================================================

def tab_latent_space(cfg: dict):
    st.header("🌌 Exploración del espacio latente")
    st.write("Visualiza las 12 clases en 2D con t-SNE y genera interpolaciones.")

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        go = st.button("📊 Calcular t-SNE", type="primary", use_container_width=True)
    if go:
        with st.spinner("Codificando muestras..."):
            model = cfg["model"]
            from src.evaluate import latent_embeddings
            from src.data_loader import download_dataset
            try:
                path = download_dataset()
                from src.data_loader import get_dataloaders, DEFAULT_CLASSES
                _, val_loader, classes = get_dataloaders(path, DEFAULT_CLASSES, batch_size=32)
                embs, labels = latent_embeddings(model, val_loader, get_device(), max_samples=600)
            except Exception as e:
                st.error(f"Error cargando datos: {e}")
                return

        with st.spinner("Calculando t-SNE (puede tardar)..."):
            from sklearn.manifold import TSNE
            t0 = time.time()
            tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
            emb2d = tsne.fit_transform(embs)
            dt = time.time() - t0
            st.session_state["tsne"] = {
                "emb2d": emb2d, "labels": labels, "classes": classes, "elapsed": dt,
            }

    data = st.session_state.get("tsne")
    if data is not None:
        st.success(f"✅ t-SNE calculado en {data['elapsed']:.1f}s")
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.tab20(np.linspace(0, 1, len(data["classes"])))
        for i, cls in enumerate(data["classes"]):
            mask = data["labels"] == i
            if mask.sum() > 0:
                ax.scatter(
                    data["emb2d"][mask, 0], data["emb2d"][mask, 1],
                    c=[colors[i]], label=cls, alpha=0.6, s=20,
                )
        ax.set_title("Espacio latente (t-SNE, 12 clases)")
        ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    # Interpolacion
    st.markdown("---")
    st.subheader("🎞️ Interpolación entre dos imágenes")
    col_a, col_b, col_btn2 = st.columns([1, 1, 1])
    with col_a:
        seed_a = st.number_input("Imagen A (semilla)", 0, 100, 0, key="int_a")
    with col_b:
        seed_b = st.number_input("Imagen B (semilla)", 0, 100, 30, key="int_b")
    with col_btn2:
        go_int = st.button("🎬 Interpolar", use_container_width=True)

    if go_int:
        with st.spinner("Interpolando..."):
            model = cfg["model"]
            imgs_a = get_real_images(cfg["fruit_class"], n=1, _seed=seed_a)
            imgs_b = get_real_images(cfg["fruit_class"], n=1, _seed=seed_b)
            if imgs_a is None or imgs_b is None:
                st.error("No se pudieron cargar las imagenes.")
                return
            t0 = time.time()
            _, mu_a = reconstruct(model, imgs_a)
            _, mu_b = reconstruct(model, imgs_b)
            frames = interpolate(model, mu_a[0], mu_b[0], n_steps=10)
            dt = time.time() - t0
            st.session_state["interp"] = {"frames": frames, "elapsed": dt}

    data_int = st.session_state.get("interp")
    if data_int is not None:
        st.success(f"✅ Interpolación en {data_int['elapsed']:.2f}s")
        st.image(grid_pil(data_int["frames"], cols=10), use_container_width=True)
        st.download_button(
            label="📥 Descargar interpolación (PNG)",
            data=grid_pil(data_int["frames"], cols=10).tobytes(),
            file_name=f"interpolacion_{cfg['fruit_class'].replace(' ', '_')}.png",
            mime="image/png",
        )


# ============================================================================
# MAIN
# ============================================================================

def main():
    cfg = render_sidebar()
    if cfg.get("model") is None:
        st.warning("👈 Entrena un modelo desde el panel de la izquierda para empezar.")
        st.info(
            "**Pasos:**\n"
            "1. Abre el panel '🚂 Entrenar nuevo modelo' en la izquierda\n"
            "2. Configura épocas, batch size, etc.\n"
            "3. Pulsa '🚀 Iniciar entrenamiento'\n"
            "4. Espera a que termine (verás el progreso en vivo)\n"
            "5. Vuelve a esta pestaña y selecciona el modelo entrenado"
        )
        render_header()
        return

    render_header()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "✨ Generar",
        "🧬 Mutaciones",
        "⚖️ Real vs Generada",
        "🏆 Ranking",
        "🌌 Espacio latente",
    ])

    with tab1:
        tab_generate(cfg)
    with tab2:
        tab_mutations(cfg)
    with tab3:
        tab_compare(cfg)
    with tab4:
        tab_ranking(cfg)
    with tab5:
        tab_latent_space(cfg)

    st.markdown("---")
    st.caption(
        "🍓 **Laboratorio de Frutas Sintéticas** · VAE sobre Fruits 360 "
        "· Tarea 3 PDI · UdeA 2026"
    )


if __name__ == "__main__":
    main()
