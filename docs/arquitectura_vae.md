# 🍓 Arquitectura del VAE — Explicación capa por capa

**Punto 1 (40%) de la Tarea 3 — Equipo 4 — VAEs**
Universidad de Antioquia — Procesamiento Digital de Imágenes

---

## 1. ¿Qué es un Variational Autoencoder?

Un **VAE** (Kingma & Welling, 2013) es un tipo de autoencoder que aprende,
en lugar de un único punto en el espacio latente, una **distribución
probabilística** (generalmente gaussiana) sobre ese espacio.

### Diferencia con un autoencoder clásico

| Autoencoder clásico | Variational Autoencoder |
|---|---|
| Codifica `x` → vector fijo `z` | Codifica `x` → distribución `q(z|x) = N(μ, σ²)` |
| Espacio latente "agujereado" | Espacio latente continuo y suave |
| No puede generar (z's aleatorios no tienen sentido) | Puede generar haciendo sample del prior `N(0, I)` |
| Sirve para compresión | Sirve para compresión **y** generación |

### Idea clave: el truco de la reparametrización

Para poder **entrenar** con backpropagation, no se puede samplear
directamente de `N(μ, σ²)` (no es diferenciable). Se usa:

```
z = μ + σ ⊙ ε,   donde ε ~ N(0, I)
```

Así, la aleatoriedad viene de una variable externa fija (`ε`) y la
transformación es diferenciable respecto a `μ` y `σ`.

---

## 2. Arquitectura completa del modelo

**Hiperparámetros globales:**
- Imagen de entrada: `3 × 64 × 64` (RGB, 64×64 píxeles)
- Espacio latente: `128` dimensiones
- Parámetros totales: **5 777 731**

```
                         INPUT
              (B, 3, 64, 64)        ← B = batch size
                │
        ┌───────▼────────┐
        │   ENCODER      │      f_φ(x) → (μ, log σ²)
        └───────┬────────┘
                │
        ┌───────▼────────┐
        │  REPARAMETRIZ  │      z = μ + σ ⊙ ε,   ε ~ N(0, I)
        └───────┬────────┘      (en eval: z = μ)
                │
              (B, 128)           ← espacio latente
                │
        ┌───────▼────────┐
        │   DECODER      │      g_θ(z) → x̂
        └───────┬────────┘
                │
              OUTPUT
        (B, 3, 64, 64)        ← reconstrucción en [0, 1]
```

---

## 3. Capa por capa

### 3.1 ENCODER (4 bloques convolucionales + 2 cabezas lineales)

```
Entrada: (B, 3, 64, 64)        ← imagen RGB
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 1: Conv2d(3→32, k=4, s=2, p=1) + BatchNorm + LeakyReLU │
│   Entrada:  (B, 3,  64, 64)                                 │
│   Salida:   (B, 32, 32, 32)                                 │
│   Operación: 32 filtros de 4×4, stride 2 (reduce a la mitad)│
│   Params:   3 × 32 × 4 × 4 + 32 = 1 568                    │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 2: Conv2d(32→64, k=4, s=2, p=1) + BatchNorm + LeakyReLU│
│   Salida:   (B, 64, 16, 16)                                 │
│   Params:   32 × 64 × 4 × 4 + 64 = 32 832                  │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 3: Conv2d(64→128, k=4, s=2, p=1) + BatchNorm + LeakyReLU│
│   Salida:   (B, 128, 8, 8)                                  │
│   Params:   64 × 128 × 4 × 4 + 128 = 131 200                │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 4: Conv2d(128→256, k=4, s=2, p=1) + BatchNorm + LeakyReLU│
│   Salida:   (B, 256, 4, 4)                                  │
│   Params:   128 × 256 × 4 × 4 + 256 = 524 544              │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Flatten                                                       │
│   (B, 256, 4, 4) → (B, 4096)                                │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Linear(4096 → 512) + LeakyReLU                              │
│   Params:   4096 × 512 + 512 = 2 097 664                    │
│   Función: resumir features de alta dimensión                │
└─────────────────────────────────────────────────────────────┘
   │
   ├──────────────────────┐
   ▼                      ▼
┌──────────────┐  ┌──────────────┐
│ fc_mu        │  │ fc_logvar    │
│ Linear(512   │  │ Linear(512   │
│  → 128)      │  │  → 128)      │
│ Params: 65k  │  │ Params: 65k  │
└──────┬───────┘  └──────┬───────┘
       │                 │
       ▼                 ▼
       μ              log σ²
   (B, 128)        (B, 128)
       │                 │
       └────────┬────────┘
                ▼
        Reparametrización
          z = μ + σ⊙ε
```

**¿Por qué dos cabezas separadas?** Empíricamente produce un espacio
latente más limpio que una cabeza única que predice un vector 2×128
y se parte a la mitad. Además, permite congelar una y entrenar la otra
en experimentos avanzados.

**¿Por qué LeakyReLU en lugar de ReLU?** Evita el "dying ReLU" en
el decoder (gradientes siempre presentes). En este proyecto, todas
las activaciones son LeakyReLU(0.2).

### 3.2 REPARAMETRIZACIÓN (no es una capa, es un truco)

```
Si training:
    ε ~ N(0, I)            # sample externo (no entrenable)
    σ = exp(0.5 · log σ²)   # desv std a partir de log-var (más estable)
    z = μ + σ ⊙ ε           # combinación diferenciable

Si eval (inferencia):
    z = μ                   # usar la media (sin ruido)
```

**¿Por qué `log σ²` y no `σ`?** Porque `σ > 0` siempre, pero la red
puede predecir cualquier real. Predecir `log σ² ∈ ℝ` es libre y
numéricamente más estable. Luego se recupera `σ = exp(0.5 · log σ²)`.

### 3.3 DECODER (espejo del encoder, con ConvTranspose)

```
Entrada: z ∈ (B, 128)        ← vector latente
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Linear(128 → 512) + LeakyReLU                               │
│ Params: 128 × 512 + 512 = 66 048                            │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Linear(512 → 4096) + LeakyReLU                              │
│ Params: 512 × 4096 + 4096 = 2 105 088                      │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Reshape                                                       │
│   (B, 4096) → (B, 256, 4, 4)                                │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 1: ConvTranspose2d(256→128, k=4, s=2, p=1) + BN + LeakyReLU│
│   Salida: (B, 128, 8, 8)                                    │
│   Params: 256 × 128 × 4 × 4 + 128 = 524 544                 │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 2: ConvTranspose2d(128→64, k=4, s=2, p=1) + BN + LeakyReLU │
│   Salida: (B, 64, 16, 16)                                   │
│   Params: 128 × 64 × 4 × 4 + 64 = 131 072                   │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 3: ConvTranspose2d(64→32, k=4, s=2, p=1) + BN + LeakyReLU  │
│   Salida: (B, 32, 32, 32)                                   │
│   Params: 64 × 32 × 4 × 4 + 32 = 32 800                     │
└─────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────┐
│ Bloque 4: ConvTranspose2d(32→3, k=4, s=2, p=1) + Sigmoid    │
│   Salida: (B, 3, 64, 64) en [0, 1]                           │
│   Params: 32 × 3 × 4 × 4 + 3 = 1 539                        │
│   La SIGMOIDE fuerza la salida a [0, 1] (rango de píxeles)   │
└─────────────────────────────────────────────────────────────┘
```

**¿Por qué Sigmoid solo al final?** Porque queremos reconstruir
píxeles en [0, 1]. Si lo aplicáramos en cada capa, perderíamos
expresividad. Solo al final para garantizar el rango.

**¿Por qué ConvTranspose y no UpSampling + Conv?** ConvTranspose es
más eficiente y aprende el "upsampling" óptimo. La alternativa
(UpSample bilinear + Conv) tiende a dar imágenes más borrosas.

---

## 4. Función de pérdida

```
L = L_recon + β · L_KL

L_recon = MSE(x̂, x)  (suma, promediada por batch)
       ≈ ||x̂ - x||²  / N

L_KL = -½ · Σ (1 + log σ² - μ² - exp(log σ²))
```

### 4.1 L_recon (reconstruction loss)

Mide "qué tan bien el decoder reconstruye la entrada". Usamos MSE
(error cuadrático medio) en lugar de BCE (binary cross-entropy) porque:

- Es más estable numéricamente con valores en [0, 1]
- Produce imágenes más suaves (menos "ruido de alta frecuencia")
- BCE tiende a saturar y dar imágenes "saturadas" en los extremos

### 4.2 L_KL (KL divergence)

Mide "qué tanto la distribución `q(z|x) = N(μ, σ²)` se aleja del prior
`p(z) = N(0, I)`". La fórmula cerrada es:

```
KL[N(μ, σ²) || N(0, 1)] = -½ · Σ (1 + log σ² - μ² - σ²)
```

En la práctica actúa como **regularizador**: si no estuviera, el
encoder haría `σ → 0` (distribución degenerada, un solo punto) y
perderíamos la propiedad de "espacio latente suave y continuo".

### 4.3 β (coeficiente del KL)

β controla el balance entre calidad de reconstrucción (β bajo) y
regularización del espacio latente (β alto). Casos extremos:

- β = 0: equivale a un autoencoder clásico (espacio latente "agujereado")
- β = 1: VAE estándar (Kingma & Welling)
- β > 1: β-VAE (Higgins et al., 2017), más disentangled pero peor reconstrucción
- β < 1: reconstructions más nítidas a costa de un prior menos gaussiano

En este proyecto: **β = 1.0** (default).

---

## 5. Entrenamiento

**Hiperparámetros:**
- Optimizer: Adam (lr=1e-3, betas=(0.9, 0.999), weight_decay=0)
- Scheduler: ReduceLROnPlateau (factor=0.5, patience=3)
- Batch size: 64
- Épocas: 15 (demo) — recomendado 30-100 para producción
- Augmentations: RandomHorizontalFlip + ColorJitter leve

**Algoritmo por época:**
```
Para cada batch (x, y) en train_loader:
    optimizer.zero_grad()
    x_hat, μ, log σ² = model(x)
    loss, recon, kl = vae_loss(x_hat, x, μ, log σ²)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
```

El **gradient clipping** (max_norm=1.0) previene explosiones de gradiente
comunes cuando se entrenan VAEs con KL annealing.

---

## 6. Métricas de evaluación

| Métrica | Qué mide | Rango | Mejor valor |
|---|---|---|---|
| **MSE** | Error de píxel cuadrático medio | [0, 1] | 0 |
| **PSNR** | Peak signal-to-noise ratio | dB, típico 10-40 | > 20 dB |
| **SSIM** | Similitud estructural | [-1, 1] | > 0.8 |
| **FID** | Distancia entre distribuciones real y generada | [0, ∞) | < 20 (excelente) |

**FID (Fréchet Inception Distance):**

```
1. Pasar imágenes reales y generadas por InceptionV3 pre-entrenado
2. Obtener features de la capa penúltima (pool3, 2048 dims)
3. Asumir distribuciones gaussianas: N(μ_r, Σ_r) y N(μ_g, Σ_g)
4. FID = ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2·sqrt(Σ_r · Σ_g))
```

Es la métrica estándar en generación de imágenes (StyleGAN, Diffusion
Models, etc.). La implementamos usando `torchvision.models.inception_v3`.

---

## 7. Usos típicos del VAE

1. **Compresión**: el vector `z` de 128 floats representa la imagen de
   64×64×3 = 12 288 valores → **tasa de compresión 96×**.
2. **Generación**: samplear `z ~ N(0, I)` y decodificar.
3. **Detección de anomalías**: imágenes fuera de distribución tienen
   alto `L_recon`. Útil en medicina, control de calidad.
4. **Interpolación suave**: entre dos imágenes, la interpolación lineal
   en `z` da transiciones semánticamente coherentes.
5. **Edición controlada**: encontrar direcciones en `z` que corresponden
   a atributos (color, tamaño, orientación) y mover solo esa dimensión.

---

## 8. Limitaciones y trabajo futuro

- **Baja resolución**: 64×64. Para HD hace falta conditional VAE, VQ-VAE
  o Diffusion Models.
- **Imágenes borrosas**: VAE tiende a generar imágenes "soft". GAN y
  Diffusion son más nítidos pero menos estables.
- **Métricas**: FID con InceptionV3 pre-entrenado en ImageNet puede no
  capturar bien distribuciones de frutas (sesgo de dominio).
- **Arquitectura**: explorar ResNet-VAE, attention, o conditional VAE
  con la etiqueta de clase como entrada al decoder.

---

## 9. Referencias

1. Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*. arXiv:1312.6114.
2. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). *Stochastic Backpropagation and Approximate Inference in Deep Generative Models*. ICML.
3. Higgins, I., et al. (2017). *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework*. ICLR.
4. Heusel, M., et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS. (paper original de FID)
