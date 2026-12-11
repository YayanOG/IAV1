<p align="right">
  🌐 <a href="README.md">English</a> | <strong>Español</strong>
</p>

<p align="center">
  <img src="assets/iav1_logo.svg" alt="IAV1 — Neural Perceptual AV1" width="460">
</p>

<p align="center">
  <strong>Codificador AV1 100 % Estándar Guiado por IA Perceptual (Cero Alucinaciones Generativas)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/versión-v0.2-06B6D4?style=flat-square" alt="Versión v0.2">
  <img src="https://img.shields.io/badge/AV1-100%25%20Estándar%2010--bit-3B82F6?style=flat-square" alt="AV1 Estándar 10-bit">
  <img src="https://img.shields.io/badge/ONNX-CUDA%20%7C%20CPU-8B5CF6?style=flat-square" alt="ONNX CUDA CPU">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Autor-YayanOG-0F172A?style=flat-square" alt="Autor YayanOG">
  <img src="https://img.shields.io/badge/Licencia-PolyForm%20Noncommercial%201.0.0-EF4444?style=flat-square" alt="Licencia PolyForm Noncommercial 1.0.0">
</p>

---

## ¿Qué es IAV1?

**IAV1** es un sistema de codificación de video **100 % compatible con el estándar AV1** desarrollado por **`YayanOG`**. A diferencia de los códecs neuronales generativos que sintetizan píxeles desde un espacio latente, **IAV1 nunca inventa ni reemplaza píxeles**:

- **La IA como director perceptual (`IAV1 General v0.2`):** El modelo perceptual base (`IAV1 General v0.2`, ONNX en GPU/CPU) analiza cada fotograma a 10 bits y calcula un mapa `Delta-QP` por superbloques de `64×64` (`--roi-map-file`) para proteger rostros, texto, grano fino y degradados oscuros, reduciendo bits desperdiciados en zonas planas o de alto movimiento. Su arquitectura de manifiesto (`specialty`) está preparada para añadir futuros modelos especializados (como anime, gameplay o cine) a medida que se entrenen.
- **Compatibilidad universal AV1:** Impulsado por **SVT-AV1-PSYEX** (`SvtAv1EncApp`), la salida se reproduce en cualquier decodificador AV1 estándar (`dav1d`, navegadores modernos y hardware Intel/AMD/NVIDIA/Apple).
- **Pipeline estricto de 10 bits y HDR:** Procesamiento interno `yuv420p10le` incluso para fuentes SDR de 8 bits, con soporte nativo para **HDR10 (PQ)**, **HLG**, **HDR10+** y **Dolby Vision Perfil 10.1** (RPU).

---

## Características Principales

- **IAV1 Studio Pro (App Nativa de Escritorio + Tema AMOLED Real):** Ventana nativa independiente en Windows impulsada por `pywebview` (`IAV1_Studio.bat`, sin navegador externo), interfaz oscura AMOLED pura (`#000000`), progreso real en vivo (`%`, frames, FPS y ETA), preajustes universales limpios (resolución/FPS/HDR originales y passthru), cola de trabajos, filtros y pistas de audio/subtítulos/capítulos.
- **IAV1 Trainer Studio:** Entorno integrado de entrenamiento neuronal con **Oráculo AV1**, pérdida perceptual multi-término (anti-banding, anti-ringing, control de bitrate), **Early Stopping** y empaquetado de modelos ONNX.
- **Comparador A/B Visual y de Métricas:** Inspección fotograma a fotograma y benchmarks automáticos **SVT-AV1 vs IAV1** con **VMAF NEG**, **SSIMULACRA2**, **PSNR**, **SSIM** y **BD-Rate** PCHIP.
- **Pipeline Solapado NVDEC + GPU/CPU:** Decodificación FFmpeg por hardware (`-hwaccel cuda` con fallback silencioso a CPU para `.y4m`/ProRes) conectada a una cola productor-consumidor acotada (`maxsize=4`) para ejecutar GPU y CPU en paralelo sin pausas.

---

## Diagrama de Flujo

```text
+-------------------+      +----------------------------+      +---------------------------+
|   FFmpeg NVDEC    | ---> |  IAV1 Neural ONNX (GPU)    | ---> |   SVT-AV1 10-bit (CPU)    |
|  (-hwaccel cuda)  |  Q4  |  Mapas Delta-QP Perceptual |  Q4  |  (--roi-map-file + PSY)   |
|  [fallback CPU]   |      |  (Superbloques ROI 64x64)  |      |  Bitstream AV1 Estándar   |
+-------------------+      +----------------------------+      +---------------------------+
```

---

## Guía Rápida de Inicio

### 1. Instalar y Descargar Binarios Portátiles (Windows)

```powershell
git clone https://github.com/YayanOG/IAV1.git
cd IAV1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Descargar binarios portátiles: SvtAv1EncApp, FFmpeg, FFprobe, dovi_tool, hdr10plus_tool, ssimulacra2
python scripts/setup_bins.py
python scripts/check_deps.py
```

*(Opcional — aceleración GPU NVIDIA CUDA para ONNX / PyTorch)*:
```powershell
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu124
pip install onnx onnxruntime-gpu
```

### 2. Codificar desde CLI

```powershell
# Codificación VOD 10-bit con NVDEC automático + modelo neuronal ONNX
iav1 encode sample_4k_hdr10.mkv -o salida_iav1.mkv --mode vod --hwaccel auto --analyzer auto

# Modo Live / CBR
iav1 encode sample_1080p.mkv -o salida_live.mkv --mode live --bitrate 6000 --hwaccel auto

# Benchmark SVT-AV1 estándar vs IAV1 (BD-Rate)
iav1 benchmark sample_1080p.mkv --crfs 24,30,36,42 --preset 8
```

### 3. Abrir IAV1 Studio Pro (App Nativa)

```powershell
# Doble clic en IAV1_Studio.bat o ejecutar:
python scripts/studio_server.py --desktop
```

---

## Documentación Técnica

- [ARCHITECTURE.md](ARCHITECTURE.md) — Arquitectura maestra y contratos de datos
- [docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md) — Matemática perceptual y módulos
- [docs/COLOR_AND_HDR.md](docs/COLOR_AND_HDR.md) — Pipeline 10-bit, curvas PQ/HLG, HDR10+ y Dolby Vision
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) — Metodología de métricas y BD-Rate PCHIP
- [ROADMAP.md](ROADMAP.md) — Hoja de ruta

---

## Donaciones (Cripto)

Si **IAV1** te resulta útil y deseas apoyar el desarrollo continuo, el entrenamiento de nuevos modelos perceptuales y las optimizaciones de AV1, puedes contribuir mediante criptomonedas:

| Criptomoneda | Red | Dirección |
| :--- | :--- | :--- |
| **Bitcoin (BTC)** | Bitcoin | `bc1qvczqecmg2mp004nhu7ama06l8sjfgh5rxckqwf` |
| **Ethereum (ETH)** | ERC-20 | `0x516D53F67b52e2496BBE3fAAE27cc35CE67987E0` |
| **Tether (USDT)** | ERC-20 | `0x516D53F67b52e2496BBE3fAAE27cc35CE67987E0` |
| **USD Coin (USDC)** | ERC-20 | `0x516D53F67b52e2496BBE3fAAE27cc35CE67987E0` |

---

## Licencia

**IAV1** (incluyendo tanto su código fuente como los pesos de los modelos de IA distribuidos) está bajo la licencia **[PolyForm Noncommercial License 1.0.0](LICENSE)** (Copyright © 2026 YayanOG).

- **Gratuito** para uso personal, educativo y no comercial.
- **Cualquier uso comercial, integración empresarial o acuerdo personalizado** requiere contactar directamente a **YayanOG**.
