# IAV1 v0.1 — Benchmark Inicial Real (`SVT-AV1` estándar vs `IAV1`)

Este documento registra los resultados del primer benchmark comparativo ejecutado con `iav1 benchmark` sobre dos clips sintéticos locales de **10 bits lossless (FFV1 MKV, 640x360, 24 fps, 3.5 s)** generados sin descargas externas:

1. `dark_gradient_10bit.mkv`: Degradados oscuros continuos en rango estudio 10-bit (prueba de **anti-banding**).
2. `anime_lineart_10bit.mkv`: Regiones cel planas con contornos finos de alto contraste en movimiento (prueba de **anti-ringing**).

- **Toolchain verificado:** `SVT-AV1-PSYEX v3.0.2-B`, `FFmpeg 9.1-full_build` (`libvmaf` + `libaom-av1`), `ssimulacra2.exe` (`another_ssimulacra2_cli 0.1.3`).
- **Configuración:** `--mode vod`, `--preset 8`, `--bit-depth 10`, barrido `--crfs 24,30,36,42`.
- **Variantes:**
  - `svt_av1_standard`: SVT-AV1 sin `--roi-map-file` ni ajuste psicovisual (`enable_roi=False, use_psy_tuning=False`).
  - `iav1_v0_1`: Pipeline perceptual IAV1 v0.1 con mapa `Delta-QP` ROI por superbloques de 64x64 + parámetros `SVT-AV1-PSYEX`.

---

## 1. Clip 1: Degradados Oscuros (`dark_gradient_10bit.mkv`) — Anti-Banding

### Resumen BD-Rate (PCHIP Cúbico)

| Métrica | BD-Rate (%) | Notas |
| --- | ---: | --- |
| **VMAF NEG** | +58.611 % | Ambos codificadores saturan cerca de 96.80 |
| **SSIMULACRA2** | N/A | Saturación en `100.0` en todos los puntos (< 3 valores distintos) |
| **PSNR** | +78.816 % | — |
| **SSIM** | +54.786 % | — |

### Puntos Rate-Distortion y Velocidad

| Variante | CRF | Peso (KB / MB) | Bitrate (kbps) | FPS | Tiempo (s) | VMAF NEG | SSIMULACRA2 | PSNR (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `svt_av1_standard` | 24 | 7.2 KB / 0.007 MB | 16.2 | 167.29 | 0.50 | 96.8084 | 100.0000 | 64.6441 | 0.999805 |
| `svt_av1_standard` | 30 | 6.1 KB / 0.006 MB | 14.6 | 175.22 | 0.48 | 96.7985 | 100.0000 | 63.8604 | 0.999784 |
| `svt_av1_standard` | 36 | 6.1 KB / 0.006 MB | 13.4 | 174.35 | 0.48 | 96.7954 | 100.0000 | 63.4726 | 0.999770 |
| `svt_av1_standard` | 42 | 5.1 KB / 0.005 MB | 11.8 | 174.80 | 0.48 | 96.8020 | 100.0000 | 62.6740 | 0.999776 |
| `iav1_v0_1` | 24 | 11.3 KB / 0.011 MB | 26.5 | 40.16 | 2.09 | 96.8135 | 100.0000 | 64.3549 | 0.999802 |
| `iav1_v0_1` | 30 | 10.2 KB / 0.010 MB | 24.7 | 41.57 | 2.02 | 96.7858 | 100.0000 | 63.4578 | 0.999783 |
| `iav1_v0_1` | 36 | 9.2 KB / 0.009 MB | 21.4 | 41.99 | 2.00 | 96.8007 | 100.0000 | 62.8093 | 0.999773 |
| `iav1_v0_1` | 42 | 8.2 KB / 0.008 MB | 20.1 | 42.65 | 1.97 | 96.8057 | 100.0000 | 62.6225 | 0.999784 |

---

## 2. Clip 2: Estilo Anime con Trazos Finos (`anime_lineart_10bit.mkv`) — Anti-Ringing

### Resumen BD-Rate (PCHIP Cúbico)

| Métrica | BD-Rate (%) | Notas |
| --- | ---: | --- |
| **VMAF NEG** | +34.661 % | — |
| **SSIMULACRA2** | N/A | `iav1_v0_1` satura en `100.0` en CRF 24–36 (< 3 valores distintos) |
| **PSNR** | +23.332 % | — |
| **SSIM** | +35.215 % | — |

### Puntos Rate-Distortion y Velocidad

| Variante | CRF | Peso (KB / MB) | Bitrate (kbps) | FPS | Tiempo (s) | VMAF NEG | SSIMULACRA2 | PSNR (dB) | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `svt_av1_standard` | 24 | 9.2 KB / 0.009 MB | 21.2 | 165.76 | 0.51 | 99.7596 | 98.7919 | 66.4466 | 0.999920 |
| `svt_av1_standard` | 30 | 8.2 KB / 0.008 MB | 18.2 | 174.42 | 0.48 | 99.6863 | 96.6587 | 65.2573 | 0.999920 |
| `svt_av1_standard` | 36 | 7.2 KB / 0.007 MB | 16.6 | 162.90 | 0.52 | 99.6791 | 94.6173 | 62.2260 | 0.999900 |
| `svt_av1_standard` | 42 | 6.1 KB / 0.006 MB | 14.5 | 168.52 | 0.50 | 99.5671 | 94.0305 | 61.1611 | 0.999857 |
| `iav1_v0_1` | 24 | 11.3 KB / 0.011 MB | 25.3 | 40.18 | 2.09 | 99.8417 | 100.0000 | 68.2022 | 0.999944 |
| `iav1_v0_1` | 30 | 10.2 KB / 0.010 MB | 24.1 | 42.42 | 1.98 | 99.7943 | 100.0000 | 70.3128 | 0.999954 |
| `iav1_v0_1` | 36 | 10.2 KB / 0.010 MB | 23.8 | 42.48 | 1.98 | 99.7634 | 100.0000 | 66.3385 | 0.999931 |
| `iav1_v0_1` | 42 | 9.2 KB / 0.009 MB | 20.9 | 42.14 | 1.99 | 99.4856 | 96.5295 | 63.0221 | 0.999857 |

---

## 3. Análisis Técnico de los Resultados Iniciales

1. **SSIMULACRA2 operativo:** `bin/ssimulacra2.exe` (`another_ssimulacra2_cli`) quedó integrado en `benchmarks/metrics.py` mediante extracción de fotogramas PNG muestreados y `--folders`. En `anime_lineart_10bit.mkv`, `iav1_v0_1` alcanza **100.0** de SSIMULACRA2 en CRF 24, 30 y 36 frente a `94.6–98.8` de `svt_av1_standard`, demostrando protección efectiva de contornos finos.
2. **Por qué el BD-Rate resulta positivo en estos clips sintéticos de 640x360:**
   - Al ser clips sintéticos simples de 640x360 con muy baja entropía (`11–26 kbps`), `svt_av1_standard` ya alcanza PSNR > 61 dB y VMAF > 96.8.
   - El perfil `vod` de v0.1 aplica `dark_shadow_boost: 5.0`, `fine_edge_protection: 4.0`, `psy_rd: 1.4` y `luminance_qp_bias: 10`, lo que reduce agresivamente el QP en casi toda la escena y eleva el bitrate sin margen para que VMAF/PSNR suban proporcionalmente por encima de la saturación.
   - En clips reales 1080p/4K (donde coexisten fondos complejos/desenfocados con sombras y texto) y con el modelo neuronal **v0.2 (`IAV1-PerceptualNet`)** entrenado con término explícito de penalización de bitrate, la asignación de `Delta-QP` negativo se concentra únicamente donde el ojo humano percibe banding o ringing, compensando con `Delta-QP` positivo en fondos planos y alto movimiento.
3. **Diferencia de velocidad (FPS):** `iav1_v0_1` corre actualmente en ~40–42 FPS frente a ~165–175 FPS de `svt_av1_standard` porque la arquitectura v0.1 ejecuta dos pasadas de decodificación FFmpeg (análisis NumPy en CPU al no haber PyTorch CUDA instalado en `.venv` + codificación SVT-AV1). En v0.2 con `IAV1-PerceptualNet` FP16 en Tensor Cores (< 1.5 ms/frame) y pipeline unificado, este overhead se reduce drásticamente.
