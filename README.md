# IAV1 — Codificador AV1 Estándar Guiado Perceptualmente

**IAV1** es un sistema de codificación de video **100 % compatible con el estándar AV1** desarrollado bajo la identidad **`YayanOG`**. Combina análisis perceptual en GPU/CPU (heurístico en `v0.1` y neuronal con `IAV1-PerceptualNet` en `v0.2-alpha`) con el motor **SVT-AV1-PSYEX** (`SvtAv1EncApp`).

---

## Filosofía: Cero Alucinaciones Generativas

A diferencia de los códecs neuronales end-to-end que sintetizan texturas o reconstruyen píxeles desde un espacio latente (con riesgo de inventar rostros, deformar texto o alterar trazos), **IAV1 nunca genera ni reemplaza píxeles**:

- **La IA actúa únicamente como director perceptual:** analiza cada fotograma y genera un mapa de desplazamientos `Delta-QP` por superbloque de `64x64` (`--roi-map-file`) más una clasificación de escena (`cinema`, `anime`, `youtube_text_ui`, `high_motion`).
- **Bitstream 100 % estándar AV1:** la salida puede reproducirse en cualquier decodificador compatible con AV1 (`dav1d`, navegadores modernos, hardware Intel/AMD/NVIDIA/Apple).
- **Pipeline interno estricto de 10 bits (`yuv420p10le`):** incluso cuando la entrada es de 8 bits, el procesamiento interno opera a 10 bits para eliminar banding en gradientes y sombras.

---

## Matriz de Compatibilidad Verificada

| Formato / Profundidad | Estado en IAV1 | Notas Técnicas Reales |
| :--- | :--- | :--- |
| **8 bits SDR (BT.709)** | Soportado (elevado a 10-bit) | Se decodifica y codifica en `yuv420p10le` por defecto; `--bit-depth 8` disponible si se requiere 8 bits explícito. |
| **10 bits SDR / HDR10 (PQ)** | Soportado (nativo) | Curva SMPTE ST 2084 (PQ) consciente de nits físicos + metadatos estáticos `--mastering-display` y `--content-light`. |
| **10 bits HLG (ARIB STD-B67)** | Soportado (nativo) | Conversión perceptual OETF inversa + OOTF (gamma 1.2 a 1000 nits) y señalización `hlg` hacia SVT-AV1. |
| **HDR10+ (ST 2094-40)** | Soportado (condicional) | Extrae JSON dinámico vía `hdr10plus_tool.exe`. Si `SvtAv1EncApp` no expone `--hdr10plus-json`, conserva fallback seguro a HDR10 estático. |
| **Dolby Vision Perfil 10.1** | Soportado (condicional) | Extrae RPU en Modo 2 vía `dovi_tool.exe`. Si `SvtAv1EncApp` no incluye `libdovi` (`--dolby-vision-rpu`), conserva la capa base HDR10. |
| **Dolby Vision Perfil 7 (FEL)** | Limitación conocida | AV1 Perfil 10.1 es monocapa y no retiene la capa FEL sin pérdida; IAV1 emite advertencia explícita y conserva RPU + capa base HDR10. |
| **12 bits (entrada / archivo)** | Soportado con advertencia | Por defecto se reduce a 10 bits con dithering por difusión de error (`sws_dither=ed`). Con `--archival-12bit` usa `libaom-av1` (`yuv420p12le`), sin soporte en la mayoría de decodificadores hardware. |

---

## Instalación en Windows

### 1. Clonar repositorio y crear entorno virtual

```powershell
git clone https://github.com/YayanOG/IAV1.git
cd IAV1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Descargar binarios portátiles en `bin/`

```powershell
python scripts/setup_bins.py
python scripts/check_deps.py
```

Esto instala y verifica en `bin/`:
- `SvtAv1EncApp.exe` (SVT-AV1-PSYEX v3.0.2-B)
- `ffmpeg.exe` y `ffprobe.exe` (compilación completa con `libvmaf` y `libaom-av1`)
- `dovi_tool.exe` y `hdr10plus_tool.exe`
- `ssimulacra2.exe` (`another_ssimulacra2_cli`)

### 3. Aceleración GPU NVIDIA CUDA (Opcional para PyTorch / RTX 4050+)

Para ejecutar el analizador neuronal en Tensor Cores FP16 y entrenar modelos `.onnx` / `.pt`:

```powershell
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu124
pip install onnx onnxruntime-gpu
```

---

## Entrenamiento de `IAV1-PerceptualNet` (`v0.2-alpha`)

El script `scripts/train_perceptual_net.py` genera pares 10-bit lossless (SDR + HDR10 PQ) al vuelo (y detecta clips opcionales en `custom_samples/`) usando pérdida perceptual multi-término (anti-banding en sombras, anti-ringing en contornos y penalización de bitrate):

```powershell
# Entrenamiento en GPU NVIDIA con exportación a ONNX y PyTorch
python scripts/train_perceptual_net.py --epochs 20 --batch-size 8 --device cuda --export-onnx models/iav1_perceptual_v02.onnx

# Modo sin PyTorch (fallback automático a NumPy .npz para verificación rápida en CPU)
python scripts/train_perceptual_net.py --epochs 5 --samples 16
```

Los pesos pesados (`models/*.pt`, `models/*.onnx`, `models/*.npz`) están excluidos en `.gitignore`.

---

## Guía de Comandos CLI (`iav1`)

### `iav1 inspect` — Inspección de colorimetría y HDR

```powershell
iav1 inspect video.mkv
iav1 inspect video_dv.mkv --json
```

### `iav1 encode` — Codificación perceptual AV1

```powershell
# Perfil VOD (CRF 26, preset 6, lookahead 40, analizador automático)
iav1 encode entrada.mkv -o salida_vod.mkv --mode vod

# Perfil Live (CBR 6000 kbps, preset 9, lookahead 0, presupuesto < 2 ms/frame)
iav1 encode entrada.mkv -o salida_live.mkv --mode live --bitrate 6000

# Selección explícita de analizador: auto | heuristic | neural
iav1 encode entrada.mkv -o salida_neural.mkv --analyzer neural --device cuda

# Archivo 12-bit mediante libaom-av1
iav1 encode master_12bit.mkv -o archivo_12bit.mkv --archival-12bit
```

### `iav1 dataset` — Clips sintéticos 10-bit y muestras abiertas

```powershell
# Generar suite sintética local 10-bit lossless (SDR + HDR10 PQ, 0 MB de descarga)
iav1 dataset --generate-synthetic --duration 5.0

# Descarga quirúrgica por HTTP Byte-Range (8-10s desde maestros abiertos Y4M/HEVC; YouTube prohibido)
iav1 dataset --fetch-sample --max-mb 40
```

### `iav1 benchmark` — Comparativa SVT-AV1 estándar vs IAV1 (BD-Rate PCHIP)

```powershell
iav1 benchmark synthetic_samples/iav1_torture_sdr_10bit.mkv --crfs 24,30,36,42 --preset 8 --mode vod
```

Exporta reportes en `benchmark_results/` (`.json` y `.md`) con tamaño, bitrate, FPS, **VMAF NEG**, **SSIMULACRA2**, **PSNR**, **SSIM** y **BD-Rate**. Consulta los resultados iniciales en [docs/INITIAL_BENCHMARK.md](docs/INITIAL_BENCHMARK.md).

---

## Documentación Técnica

- [ARCHITECTURE.md](ARCHITECTURE.md) — Mapa maestro de arquitectura y contratos de datos.
- [docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md) — Auditoría archivo por archivo y matemática perceptual.
- [docs/COLOR_AND_HDR.md](docs/COLOR_AND_HDR.md) — Pipeline 10-bit, curvas PQ/HLG, HDR10+ y Dolby Vision.
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) — Metodología de métricas, dataset sintético y BD-Rate PCHIP.
- [docs/INITIAL_BENCHMARK.md](docs/INITIAL_BENCHMARK.md) — Primer benchmark real (`SVT-AV1` vs `IAV1 v0.1`).
- [ROADMAP.md](ROADMAP.md) — Hoja de ruta (`v0.1`, `v0.2`, `v0.3`).
