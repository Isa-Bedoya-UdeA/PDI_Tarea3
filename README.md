# 🍓 PDI Tarea 3 — Laboratorio de Frutas Sintéticas (VAE)

Aplicación web interactiva construida con **Streamlit** que entrena y explora un
**Variational Autoencoder (VAE)** sobre el dataset **Fruits 360**.

## 📋 Descripción del proyecto

Esta tarea implementa un **VAE (Variational Autoencoder)** aplicado a imágenes
de frutas. La aplicación web permite:

- Generar frutas nuevas muestreando del prior del espacio latente.
- "Mutaciones controladas" variando dimensiones específicas del vector latente.
- Comparar frutas reales vs. generadas (métricas FID, log-likelihood).
- Exportar las mejores generaciones como PNG.

## 🗂️ Estructura del proyecto

```plain text
PDI_Tarea3/
├── README.md
├── requirements.txt
├── app.py                 # Aplicación principal Streamlit (entry point estándar)
├── GUI.py                 # Alias idéntico (mismo contenido)
├── test_streamlit.py      # Test headless del servidor
├── data/
│   ├── raw/               # Fruits 360 dataset
│   └── processed/         # Datos preprocesados / splits
├── models/                # Checkpoints del VAE (.pt)
├── src/                   # Módulos del proyecto
│   ├── __init__.py
│   ├── data_loader.py
│   ├── vae_model.py
│   ├── train.py
│   ├── generate.py
│   ├── evaluate.py
│   └── utils.py
├── assets/                # Imágenes y logos
├── outputs/               # Resultados generados
│   ├── generations/
│   ├── plots/
│   └── logs/
├── notebooks/             # Jupyter notebooks de exploración
└── tests/                 # Pruebas unitarias
```

## 🚀 Instalación

### 1. Clonar / descargar el proyecto

`git clone https://github.com/Isa-Bedoya-UdeA/PDI_Tarea3.git`

### 2. Crear y activar un entorno virtual (recomendado)

```bash
# Crear entorno virtual
python -m venv venv

# Activar (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activar (Windows CMD)
.\venv\Scripts\activate.bat
```

### 3. Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⏱️ La instalación de `torch` puede tardar unos minutos.

## ▶️ Ejecución

Para lanzar la aplicación:

```bash
streamlit run app.py
```

> ℹ️ **¿Por qué `app.py` y no `GUI.py`?** Streamlit ≥1.40 a veces no detecta
> correctamente la extensión cuando el archivo está en mayúsculas (`GUI.py`).
> Por eso creamos `app.py` (idéntico) como punto de entrada estándar. Puedes
> usar cualquiera de los dos renombrando, pero `app.py` es el recomendado.

Se abrirá automáticamente en el navegador en `http://localhost:8501`.

### 🧪 Test rápido del servidor

Para validar que Streamlit arranca correctamente sin abrir el navegador:

```bash
python test_streamlit.py
```

El script arranca el servidor en el puerto 8766, valida el endpoint de salud
y lo apaga. Útil para CI o para verificar que nada se rompió tras un cambio.

## 📊 Dataset

**Fruits 360** (Kaggle): https://www.kaggle.com/datasets/moltean/fruits

- 144 clases de frutas y verduras (usamos 12)
- ~51 000 imágenes (usamos ~5 800)
- Fondo blanco limpio (ideal para VAE)
- Resolución original (redimensionamos a 64×64 para entrenar más rápido)

### Descarga automática

El dataset se descarga automáticamente la primera vez que ejecutas
`train.py` o la app, usando `kagglehub`. No necesitás credenciales
manuales — kagglehub usa tu sesión de Kaggle configurada en el sistema.

Si ya lo descargaste, la app lo detecta en `~/.cache/kagglehub/` y lo
reutiliza sin volver a bajarlo.

## 🚂 Entrenar el modelo

Para entrenar el VAE con la configuración por defecto (15 épocas, latent_dim=128):

```bash
python -m src.train --epochs 15 --save-name vae_demo.pt
```

Argumentos útiles:

- `--epochs N`        : número de épocas (default 30)
- `--batch-size N`    : tamaño de batch (default 64)
- `--latent-dim N`    : dimensión del espacio latente (default 128)
- `--img-size N`      : resolución de las imágenes (default 64)
- `--beta F`          : peso del KL (default 1.0; valores < 1 dan reconstrucciones más nítidas)
- `--max-seconds N`   : tiempo máximo de entrenamiento (útil para pruebas)

Los modelos se guardan en `models/`:
- `best_vae_demo.pt`  : mejor checkpoint según val_loss
- `last_vae_demo.pt`  : último checkpoint (para reanudar)

## 🧠 Modelo: VAE

| Componente       | Descripción                                          |
|------------------|------------------------------------------------------|
| Encoder          | CNN → distribución latente (μ, σ)                    |
| Espacio latente  | Vector de 128 dimensiones (configurable)             |
| Decoder          | Transpuesta CNN → reconstrucción                     |
| Loss             | BCE/MSE + KL Divergence                              |
| Reparametrización| `z = μ + σ · ε`,  ε ~ N(0, 1)                        |

## 👥 Equipo

**Equipo 4 — VAEs**
Universidad de Antioquia — Procesamiento Digital de Imágenes

## 📅 Fechas de entrega

- **3 de junio** — Punto 1 (explicación teórica de capas)
- **10 de junio** — Punto 2 (implementación + presentación)
