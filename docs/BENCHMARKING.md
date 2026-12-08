# Metodología de Benchmarking (`docs/BENCHMARKING.md`)

---

## 1. Por qué está prohibido usar YouTube como fuente de pruebas

Evaluar un codificador sobre descargas de YouTube invalida cualquier conclusión científica por **pérdida generacional**:
- El video ya fue recomprimido con pérdida (VP9/AV1/H.264), eliminando grano fino y degradando sombras antes de llegar a IAV1.
- La cuantificación previa altera el comportamiento de los detectores de gradientes y bordes.
- Por política estricta, `src/dataset/auto_dataset.py` (`_validate_non_youtube_url`) rechaza cualquier URL de `youtube.com`, `youtu.be`, `googlevideo.com` o `youtube-nocookie.com`.

---

## 2. Dataset Sintético 10-Bit Lossless y HTTP Byte-Range

1. **Generador sintético local (`iav1 dataset --generate-synthetic`):**
   Produce clips **10 bits lossless (`FFV1` en contenedor `.mkv`)** con 0 MB de descarga de red. Cada fotograma de prueba combina 4 cuadrantes de estrés perceptual:
   - *Superior-Izquierdo:* Gradientes oscuros en movimiento (anti-banding SDR y PQ).
   - *Superior-Derecho:* Regiones cel planas con contornos negros de 1–2 px en movimiento (anti-ringing anime).
   - *Inferior-Izquierdo:* Texto/UI nítido desplazándose rápidamente.
   - *Inferior-Derecho:* Grano fílmico fino sobre rampa tonal media-baja.
2. **Descarga quirúrgica HTTP Byte-Range (`iav1 dataset --fetch-sample`):**
   Descarga únicamente los primeros `--max-mb` (ej. 40 MiB) de secuencias abiertas sin pérdida (como los maestros Y4M de Xiph Derf) y recorta un segmento de 8–10 segundos en FFV1 10-bit.

---

## 3. Métricas de Calidad

- **SSIMULACRA2 (`bin/ssimulacra2.exe`):** Métrica perceptual moderna diseñada específicamente para detectar artefactos de compresión (banding, ringing, blurring) en escala hasta `100.0`. `benchmarks/metrics.py` extrae fotogramas PNG alineados y ejecuta `another_ssimulacra2_cli --folders`.
- **VMAF NEG (`libvmaf`):** Variante *No Enhancement Gain* (`vmaf_v0.6.1neg`) de Netflix que evita recompensar artificialmente el sobre-enfoque.
- **PSNR y SSIM:** Métricas clásicas de distorsión de señal medidas en paralelo mediante `ffmpeg -lavfi psnr;ssim`.

---

## 4. Cálculo Matemático de BD-Rate (PCHIP)

El **Bjontegaard Delta Rate (BD-Rate)** en `benchmarks/bd_rate.py` mide el ahorro porcentual de bitrate a igual calidad perceptual:
- Se ordenan las curvas `(calidad, log(bitrate))` del codificador ancla (`svt_av1_standard`) y del codificador de prueba (`iav1`).
- Se interpola cada curva con **PCHIP** (*Piecewise Cubic Hermite Interpolating Polynomial* vía `scipy.interpolate.PchipInterpolator`), que garantiza monotonicidad sin oscilaciones espurias de splines cúbicos clásicos.
- Se integra sobre el intervalo común de calidad $[Q_{\min}, Q_{\max}]$:
  $$\Delta R = \left(\exp\left(\frac{\int_{Q_{\min}}^{Q_{\max}} \ln R_{\text{test}}(q)\,dq - \int_{Q_{\min}}^{Q_{\max}} \ln R_{\text{anchor}}(q)\,dq}{Q_{\max} - Q_{\min}}\right) - 1\right) \times 100\%$$
  Un valor **negativo** indica ahorro de bitrate por parte de IAV1 a igual calidad. Se requieren al menos **3 puntos con calidades distintas** dentro del rango superpuesto.
