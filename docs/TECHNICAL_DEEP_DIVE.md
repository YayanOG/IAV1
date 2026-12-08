# Auditoría Técnica Profunda (`docs/TECHNICAL_DEEP_DIVE.md`)

Este documento audita cada módulo, clase y función clave de **IAV1** en `src/`, `benchmarks/` y `scripts/`, verificando la correspondencia exacta con el código implementado.

---

## 1. Paquete `src/color_hdr/`

- **`inspector.py`**:
  - `HDRFormat`: Enum (`sdr`, `hdr10`, `hlg`, `hdr10+`, `dolby_vision`).
  - `MasteringDisplayInfo`: Modela SMPTE ST 2086 y serializa a `G(x,y)B(x,y)R(x,y)WP(x,y)L(max,min)` vía `to_svt_string()`.
  - `ContentLightLevel`: Modela MaxCLL/MaxFALL (`to_svt_string()` -> `"max_cll,max_fall"`).
  - `DolbyVisionInfo`: Detecta perfil, nivel, presencia de RPU/EL y emite `warning_message` cuando `dv_profile == 7` (FEL).
  - `ColorInfo` / `VideoStreamInfo`: Estructuras inmutables (`frozen=True`) devueltas por `parse_ffprobe_payload(...)` e `inspect_media(...)`.
- **`pixel_format.py`**:
  - `plan_pixel_pipeline(color_info, requested_bit_depth=10, archival_12bit=False) -> PixelPipelinePlan`:
    - Por defecto fuerza `yuv420p10le` (`svt-av1`).
    - Entradas `>= 12` bits hacia SVT-AV1 aplican `scale=flags=accurate_rnd+full_chroma_int:sws_dither=ed,format=yuv420p10le`.
    - `--archival-12bit` enruta a `libaom-av1` (`yuv420p12le`) con advertencia de decodificación software.
- **`hdr_metadata.py`**:
  - `_demux_bitstream(...)`: Extrae flujo elemental (`hevc_mp4toannexb` o `obu`) sin recodificar.
  - `extract_hdr10plus_json(...)`: Invoca `hdr10plus_tool extract` generando `hdr10plus_metadata.json`.
  - `extract_dolby_vision_rpu(...)`: Invoca `dovi_tool -m 2 extract-rpu` generando `dovi_rpu.bin` compatible con Perfil 10.1.

---

## 2. Paquete `src/gpu_analyzer/`

- **`base.py`**:
  - `SceneType`: `cinema`, `anime`, `youtube_text_ui`, `high_motion`.
  - `FrameAnalysis`: Contiene `frame_index`, `scene_type`, `delta_qp_map` (`np.ndarray` `int8` de tamaño `(sb_rows, sb_cols)`), `block_size=64`, `analysis_time_ms`, `backend`, `metrics`.
  - `BasePerceptualAnalyzer`: Interfaz abstracta con `analyze_frame(frame_tensor, color_info) -> FrameAnalysis` y `reset()`.
- **`hdr_norm.py`**:
  - `normalize_code_values(...)`: Normaliza rangos estudio (`64..940` en 10-bit, `16..235` en 8-bit, `256..3760` en 12-bit) o rango completo a `[0.0, 1.0]`.
  - `pq_eotf_to_nits(...)` / `nits_to_pq_oetf(...)`: Implementación exacta de SMPTE ST 2084 (`M1`, `M2`, `C1`, `C2`, `C3`, `10000` nits).
  - `hlg_inverse_oetf_to_nits(...)`: Implementa ARIB STD-B67 + OOTF gamma `1.2` a `1000.0` nits.
  - `normalize_luma_hdr_aware(...)` y `normalize_luma_torch(...)`: Producen `(perceptual_luma, nits)`.
- **`scene_classifier.py`**:
  - `extract_scene_features_numpy(...)` calcula 6 estadísticas: `flat_ratio` (`grad < 0.008`), `sharp_edge_ratio` (`grad > 0.12`), `text_ui_density` (`lap > 0.18 & grad > 0.10`), `histogram_sparsity` (64 bins), `motion_mad`, `mean_gradient`.
  - `classify_scene_from_features(...)` aplica prioridad: `high_motion` (`motion_mad >= 0.085`) -> `youtube_text_ui` -> `anime` -> `cinema`.
- **`roi_generator.py` (Matemática del mapa `Delta-QP`)**:
  - Divide los planos en bloques `B x B` (`B = 64`, o `32` tras decimación 2x en modo `live`).
  - Calcula por bloque: `dark_weight` (en HDR protege `0.015..25.0` nits; en SDR `0.03..0.30` luma perceptual), `gradient_weight` (rampas suaves con `std_luma` en `[0.004, 0.075]` y `p95_grad < 0.10`), `fine_edge_weight` (`p95_grad > 0.09`), `text_ui_weight`, `flat_bg_weight` y `motion_weight`.
  - Combina linealmente con escalas según `SceneType`:
    ```
    DeltaQP = - dark_shadow_boost * shadow_scale * dark_weight
              - gradient_protection * grad_scale * gradient_weight
              - fine_edge_protection * edge_scale * fine_edge_weight
              - text_ui_protection * text_scale * text_ui_weight
              + flat_bg_compression * flat_scale * flat_bg_weight
              + high_motion_compression * motion_scale * motion_weight
    ```
    Finalmente redondea y recorta a `[min_delta_qp, max_delta_qp]` (`[-8, 8]` en `vod`, `[-6, 6]` en `live`).
- **`analyzer.py`**:
  - `HybridPerceptualAnalyzer`: Ejecuta en PyTorch CUDA (`_analyze_cuda` con convoluciones 3x3) si está disponible y hace fallback transparente a `_analyze_numpy`.
  - **Control de latencia `live`:** Cuando `config.fast_path == True` (`live.yaml`, `frame_budget_ms: 2.0`), aplica decimación espacial `2x` (`luma[::2, ::2]`) y reduce `eff_block_size` a `32`, reduciendo 4x los píxeles procesados manteniendo la misma cuadrícula de superbloques `ceil(H/64) x ceil(W/64)`.
- **`neural_model.py` (`v0.2-alpha`)**:
  - `build_perceptual_input_channels(...)`: Construye tensor 4D `(1, 4, H, W)` con canales `[perceptual_luma, grad_mag, lap_abs, log1p(nits)/log1p(10000)]`.
  - `IAV1PerceptualNet` (`torch.nn.Module`): Stem `/4` + bloque residual -> Downsample `/16` + bloque residual -> Downsample `/64` + bloque residual -> doble cabeza: `delta_qp_head` (`Tanh() * max_delta_qp`) y `scene_head` (Global AvgPool + MLP 4 clases).
  - `NumpyPerceptualNet`: Red residual MLP sobre características por superbloque `(R, C, 12)` para inferencia y entrenamiento sin PyTorch.
  - `NeuralPerceptualAnalyzer`: Prioriza `.onnx` (`onnxruntime`), luego `.pt` (`torch` FP16 en CUDA), luego `.npz` (`NumpyPerceptualNet`), con fallback automático a `HybridPerceptualAnalyzer`.

---

## 3. Paquete `src/encoder/` y `src/profiles/`

- **`binary_resolver.py`**: `resolve_executable` busca primero en `bin/` y luego en `PATH`.
- **`capabilities.py`**: `detect_encoder_capabilities` ejecuta `SvtAv1EncApp --version` y `--help` para detectar dinámicamente `--roi-map-file`, `--tune 3`, `--psy-rd`, `--variance-boost-strength`, `--hdr10plus-json` y `--dolby-vision-rpu`.
- **`roi_writer.py`**: `quantize_to_av1_segments` garantiza como máximo **8 valores enteros únicos** por fotograma (`AV1_MAX_SEGMENTS = 8`) mediante partición por cuantiles iguales (`np.array_split`) y asignación al centroide más cercano, cumpliendo la especificación del bitstream AV1.
- **`svt_av1.py` y `pipeline.py`**: Construyen los comandos de decodificación Y4M, codificación `SvtAv1EncApp` (o `libaom-av1` en 12-bit) y muxing final copiando audio, subtítulos y etiquetas de color.
- **`profiles/loader.py`**: Carga `vod.yaml` (`rc_mode: 0`, `crf: 26`, `preset: 6`, `lookahead: 40`, `tune: 3`) y `live.yaml` (`rc_mode: 2` CBR con `--pred-struct 1`, `preset: 9`, `lookahead: 0`, `fast_path: true`).

---

## 4. `src/dataset/`, `benchmarks/` y `scripts/`

- **`src/dataset/auto_dataset.py`**: `_validate_non_youtube_url` bloquea dominios de YouTube. `_synthesize_torture_frame_10bit` genera 4 cuadrantes simultáneos (gradiente oscuro, trazos anime, texto/UI en movimiento y grano fílmico) en `yuv420p10le` FFV1 MKV. `fetch_sample_slice` usa peticiones HTTP `Range` acotadas por `--max-mb`.
- **`benchmarks/metrics.py` y `bd_rate.py`**: Evalúa VMAF NEG (`vmaf_v0.6.1neg`), PSNR, SSIM y SSIMULACRA2 (`ssimulacra2.exe --folders` sobre fotogramas PNG muestreados), y calcula BD-Rate mediante interpolación cúbica monótona **PCHIP** (`scipy.interpolate.PchipInterpolator`) en espacio `log(bitrate)`.
- **`scripts/setup_bins.py`, `check_deps.py`, `train_perceptual_net.py`**: Instalación portátil en `bin/` (incluyendo búsqueda recursiva de `.exe` para `another_ssimulacra2_cli`), diagnóstico completo del entorno y entrenamiento `v0.2-alpha`.
