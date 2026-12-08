# ROADMAP.md — Hoja de Ruta de IAV1

## v0.1 — Núcleo Perceptual Estándar (Completado)

- [x] Inspección completa de colorimetría y HDR (`ColorInspector`: 8/10/12 bits, SDR, HDR10, HLG, HDR10+, Dolby Vision Perfil 10.1 y advertencia de Perfil 7 FEL).
- [x] Pipeline estricto de 10 bits (`yuv420p10le`) con dithering `sws_dither=ed` y ruta de archivo 12-bit (`libaom-av1`).
- [x] Analizador perceptual híbrido (`HybridPerceptualAnalyzer`) consciente de curvas BT.709, PQ (ST 2084) y HLG (ARIB STD-B67).
- [x] Clasificador de escenas (`cinema`, `anime`, `youtube_text_ui`, `high_motion`) y generador de mapas `Delta-QP` 64x64.
- [x] Cuantizador ROI compatible con el límite de **8 segmentos AV1** (`quantize_to_av1_segments`).
- [x] Integración dinámica con `SVT-AV1-PSYEX` (`SvtAv1EncApp.exe`), perfiles `vod.yaml` y `live.yaml`.
- [x] Generador de dataset sintético 10-bit lossless (`FFV1`), fetcher HTTP Byte-Range y suite de benchmarks con **VMAF NEG**, **SSIMULACRA2**, **PSNR/SSIM** y **BD-Rate PCHIP**.

---

## v0.2 — Cerebro Neuronal `IAV1-PerceptualNet` y TensorRT/ONNX (En Progreso: `v0.2-alpha`)

- [x] Arquitectura `IAV1PerceptualNet` (CNN residual ultraligera 4x->16x->64x) con doble cabeza (`Delta-QP` 64x64 + logits de escena).
- [x] `NeuralPerceptualAnalyzer` con soporte `.onnx` (`onnxruntime`), `.pt` (`torch`) y `.npz` (`NumpyPerceptualNet`), más fallback automático al analizador heurístico.
- [x] Pipeline de entrenamiento `scripts/train_perceptual_net.py` con pérdida perceptual multi-término (anti-banding + anti-ringing + penalización de bitrate).
- [x] Integración en CLI (`iav1 encode --analyzer [auto|heuristic|neural]`) y perfiles YAML.
- [ ] Entrenamiento a gran escala en **RTX 4050 (FP16 Tensor Cores)** sobre datasets Y4M/HEVC 1080p/4K de cine, anime y UI.
- [ ] Exportación y validación de latencia `< 1.5 ms/frame` con **ONNX Runtime CUDA/TensorRT ExecutionProvider**.
- [ ] Pipeline unificado de un solo paso (decodificación compartida en memoria sin doble invocación FFmpeg) para acelerar FPS en modo `vod` y `live`.

---

## v0.3 — Integración Profunda en C dentro de `SVT-AV1-PSY` (Futuro)

- [ ] **Poda temprana de particiones (Early Partition Pruning):** Inyectar sugerencias de profundidad/partición de superbloques directamente en `third_party/SVT-AV1-PSY` en C para reducir tiempo de búsqueda RD sin sacrificar calidad perceptual.
- [ ] Comunicación de memoria compartida (Zero-Copy) entre GPU CUDA y el codificador SVT-AV1 en modo streaming en vivo (`live`).
- [ ] Ajuste fino de matrices de cuantización adaptativas por escena guiadas por `IAV1-PerceptualNet`.
