# 🍓 Presentación — VAE en Fruits 360 (Tarea 3)

**Punto 2 (60%) — Presentación sugerida (15-20 minutos)**
**Equipo 4 — VAEs**

> Estructura lista para convertir a PowerPoint. Cada sección es 1-3 slides.

---

## Slide 1 — Portada
- Título: "Variational Autoencoder aplicado a Fruits 360"
- Nombres del equipo
- Curso: Procesamiento Digital de Imágenes
- Universidad de Antioquia, 2026-1

---

## Slide 2 — Contexto y motivación
- Procesamiento digital de imágenes: detección vs. **generación**
- Tres familias de modelos generativos: VAEs, GANs, Diffusion
- **VAEs**: estabilidad de entrenamiento, espacio latente interpretable
- Aplicación típica: comprensión/generación de imágenes

---

## Slide 3 — El problema
- Generar imágenes realistas de frutas
- Explorar el "espacio latente" aprendido
- Aplicación: diseño de productos, augmentation de datasets
- Pregunta: ¿podemos aprender una distribución de "frutas"?

---

## Slide 4 — ¿Qué es un VAE?
- Autoencoder: codifica → representación → decodifica
- Variacional: aprende una DISTRIBUCIÓN, no un punto
- `q(z|x) = N(μ, σ²)`, prior `p(z) = N(0, I)`
- Truco de reparametrización: `z = μ + σ · ε`, `ε ~ N(0, I)`

```
   x ─→ [Encoder] ─→ (μ, σ) ─→ z ~ N(μ,σ) ─→ [Decoder] ─→ x̂
```

---

## Slide 5 — Función de pérdida
- `L = L_recon + β · L_KL`
- **L_recon** (MSE): qué tan bien reconstruimos
- **L_KL** (KL divergence): qué tan cerca del prior N(0, I)
- β controla el trade-off (β-VAE si β > 1)

---

## Slide 6 — Arquitectura detallada
- Encoder: 4× Conv2d (32→64→128→256) + 2 lineales
- Decoder: 4× ConvTranspose2d (espejo) + Sigmoid al final
- Input: 3×64×64, Latente: 128 dimensiones
- **5.78 M parámetros**
- Diagrama con shapes en cada capa

---

## Slide 7 — Dataset y entrenamiento
- **Fruits 360** (Kaggle): 144 clases, 51 345 imágenes
- Usamos 12 clases: Manzana, Plátano, Fresa, Uva, Naranja, Durazno, Cereza, Pera, Aguacate, Papaya, Ciruela, Tomate
- 5 844 imágenes tras filtrar
- 15 épocas, Adam lr=1e-3, batch=64
- Tiempo: ~7 minutos en CPU
- Data augmentation: flip horizontal, color jitter

---

## Slide 8 — Resultados: entrenamiento
- Train loss: 401 → 91.6
- Val loss: 253 → 85.1
- Val recon: 223 → 59.0
- PSNR promedio: 24.9 dB
- Gráfica de curvas (train vs val, recon, KL)

---

## Slide 9 — Resultados: generaciones
[mostrar `outputs/generations/real_samples.png`]
- 8 muestras generadas del prior
- A pesar del bajo número de épocas, se distinguen formas y colores

---

## Slide 10 — Resultados: reconstrucción
[mostrar `outputs/generations/real_vs_recon.png`]
- 4 manzanas reales (arriba) vs 4 reconstruidas (abajo)
- MSE = 0.0032, PSNR = 24.9 dB
- El VAE "entiende" la estructura de las frutas

---

## Slide 11 — Interpolación latente
[mostrar `outputs/generations/real_interpolation.png`]
- 10 frames interpolando entre 2 imágenes reales
- Transición **suave** y semánticamente coherente
- Demuestra que el espacio latente es continuo

---

## Slide 12 — La aplicación: Laboratorio de Frutas Sintéticas
[mostrar capturas de la app]
- 4 pestañas: Generar, Mutaciones, Real vs Generada, Espacio Latente
- Selector de clase + parámetros configurables
- Botón de entrenar desde la GUI
- Entrenamiento en background con progreso en vivo

---

## Slide 13 — Demo en vivo
[mostrar la app corriendo]
1. Generar 8 muestras del prior → "wow, son frutas nuevas"
2. Generar mutaciones de una manzana real
3. Ver real vs reconstruida → métricas
4. Visualizar espacio latente con t-SNE

---

## Slide 14 — Conclusiones
- ✅ VAE aprende distribución de frutas en 7 min
- ✅ Reconstrucciones con PSNR > 24 dB
- ✅ Espacio latente suave (interpolación coherente)
- ✅ App interactiva usable por no-expertos
- ⚠️ Imágenes 64×64 (no HD) por的限制
- ⚠️ Más épocas (50-100) → mejor calidad

---

## Slide 15 — Trabajo futuro
- Conditional VAE (etiqueta de clase como entrada)
- β-VAE con β > 1 para mayor disentanglement
- Subir a 128×128 o 256×256
- Comparar con GAN (StyleGAN) y Diffusion Models
- Deploy en la nube (Streamlit Sharing, Hugging Face)

---

## Slide 16 — Preguntas

---

## Notas para el presentador

- **Timing**: 15-20 min total + 5 min preguntas
- **Demo en vivo**: tener la app ya cargada y un modelo entrenado listo
- **Si falla la demo**: tener screenshots de respaldo en `outputs/generations/`
- **Si preguntan por β-VAE**: explicar el trade-off calidad vs disentanglement
- **Si preguntan por FID**: está implementado pero consume tiempo, mejor mostrar la fórmula y dejar como "trabajo futuro"
