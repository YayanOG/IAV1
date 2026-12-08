# ARCHITECTURE.md — Mapa Maestro de IAV1

> **Nota para futuras sesiones de IA:** Este documento resume la arquitectura completa, los flujos de datos y los contratos exactos entre módulos de **IAV1** (`src/`, `benchmarks/`, `scripts/`) para comprender el sistema sin necesidad de leer cada archivo fuente ni tocar `third_party/`.

---

## 1. Diagrama del Flujo Completo

```
  Input Media (.mkv/.mp4/.y4m)
        │
        ▼
  [1] ColorInspector (src/color_hdr/inspector.py)
        │  ffprobe JSON -> VideoStreamInfo + ColorInfo (bit_depth, SDR/PQ/HLG, HDR10+, DoVi)
        ▼
  [2] PixelPipelinePlanner (src/color_hdr/pixel_format.py)
        │  ├─ --archival-12bit ──► Path A: FFmpeg libaom-av1 (yuv420p12le)
        │  └─ Default 10-bit   ──► Path B: SVT-AV1-PSYEX (yuv420p10le)
        ▼
  [3] 10-bit Luma Extractor (src/encoder/pipeline.py:_run_perceptual_analysis_pass)
        │  FFmpeg pipe rawvideo (gray10le / gray / gray12le) -> np.ndarray (H, W)
        ▼
  [4] Perceptual Analyzer (BasePerceptualAnalyzer)
        │  ├─ heuristic: HybridPerceptualAnalyzer (CUDA PyTorch / CPU NumPy)
        │  ├─ neural:    NeuralPerceptualAnalyzer (ONNX / PyTorch .pt / NumPy .npz -> fallback)
        │  └─ auto:      Neural si existe modelo en models/, sino HybridPerceptualAnalyzer
        │        │
        │        └─► FrameAnalysis(frame_index, scene_type, delta_qp_map[sb_rows, sb_cols], ...)
        ▼
  [5] ROI Quantizer (src/encoder/roi_writer.py)
        │  Cuantización por cuantiles a <= 8 segmentos AV1 (AV1_MAX_SEGMENTS = 8)
        │  Escribe roi_map.txt: "<frame_idx> <dq0> <dq1> ... <dqN-1>"
        ▼
  [6] Dynamic HDR Extractors (src/color_hdr/hdr_metadata.py)
        │  ├─ hdr10plus_tool.exe -> hdr10plus_metadata.json (si --hdr10plus-json soportado)
        │  └─ dovi_tool.exe -m 2 -> dovi_rpu.bin (si --dolby-vision-rpu soportado)
        ▼
  [7] SVT-AV1-PSYEX Encoder + FFmpeg Muxer (src/encoder/svt_av1.py)
        │  FFmpeg yuv4mpegpipe -> SvtAv1EncApp.exe (--roi-map-file, flags PSYEX) -> encoded.ivf
        │  FFmpeg Muxer (-c:v copy -c:a copy -c:s copy + color tags) -> Output (.mkv/.mp4/.ivf)
```

---

## 2. Estructura de Módulos

| Directorio / Archivo | Responsabilidad Principal |
| :--- | :--- |
| `src/iav1_cli.py` | CLI principal (`encode`, `inspect`, `dataset`, `benchmark`). |
| `src/color_hdr/inspector.py` | Inspección `ffprobe`, detección SDR/HDR10/HLG/HDR10+/Dolby Vision y advertencias Perfil 7 FEL. |
| `src/color_hdr/pixel_format.py` | Planificación de profundidad de bits (10-bit estricto por defecto, dithering `sws_dither=ed`, ruta 12-bit). |
| `src/color_hdr/hdr_metadata.py` | Demux de bitstream HEVC/AV1 y extracción con `hdr10plus_tool` y `dovi_tool -m 2`. |
| `src/gpu_analyzer/base.py` | Contrato `BasePerceptualAnalyzer`, `FrameAnalysis`, `SceneType`. |
| `src/gpu_analyzer/hdr_norm.py` | Curvas EOTF/OETF: BT.1886 (SDR), SMPTE ST 2084 (PQ), ARIB STD-B67 (HLG). |
| `src/gpu_analyzer/scene_classifier.py` | Clasificador de escenas (`cinema`, `anime`, `youtube_text_ui`, `high_motion`). |
| `src/gpu_analyzer/roi_generator.py` | Cálculo vectorizado de `Delta-QP` 64x64 (anti-banding, anti-ringing, compresión de fondo). |
| `src/gpu_analyzer/analyzer.py` | `HybridPerceptualAnalyzer` (PyTorch CUDA + fallback NumPy CPU, `fast_path` 2x stride en `live`). |
| `src/gpu_analyzer/neural_model.py` | `IAV1PerceptualNet` (PyTorch/ONNX), `NumpyPerceptualNet`, `NeuralPerceptualAnalyzer`. |
| `src/encoder/binary_resolver.py` | Resolución de binarios priorizando `bin/` sobre `PATH`. |
| `src/encoder/capabilities.py` | Detección dinámica de flags `--help` de `SvtAv1EncApp` (PSYEX vs mainline). |
| `src/encoder/roi_writer.py` | Cuantizador `<= 8` segmentos AV1 y escritor de `--roi-map-file`. |
| `src/encoder/svt_av1.py` | Constructores de comandos `SvtAv1EncApp`, `ffmpeg` Y4M, muxer y `libaom-av1`. |
| `src/encoder/pipeline.py` | Orquestador `encode_video(...)` de extremo a extremo. |
| `src/profiles/{vod,live}.yaml`, `loader.py` | Perfiles tipados (`EncodingProfile`, `EncoderProfileConfig`, `AnalyzerProfileConfig`). |
| `src/dataset/auto_dataset.py` | Generador sintético 10-bit lossless (`FFV1`) y fetcher HTTP Byte-Range (prohíbe YouTube). |
| `benchmarks/{metrics,bd_rate,runner}.py` | VMAF NEG, PSNR/SSIM, SSIMULACRA2 (`--folders`), BD-Rate PCHIP y reporte MD/JSON. |
| `scripts/{setup_bins,check_deps,train_perceptual_net}.py` | Instalador de binarios portátiles, verificador de toolchain y pipeline de entrenamiento v0.2. |

---

## 3. Contratos Exactos de Datos

- **`ColorInfo`**: `color_primaries`, `color_transfer`, `color_matrix`, `color_range`, `bit_depth`, `pix_fmt`, `hdr_format (HDRFormat)`, `mastering_display`, `content_light`, `has_hdr10_plus`, `dolby_vision (DolbyVisionInfo)`.
- **`BasePerceptualAnalyzer.analyze_frame(frame_tensor, color_info) -> FrameAnalysis`**:
  - `frame_tensor`: 2D `(H, W)` o 3D `(C, H, W)` / `(H, W, C)` (`np.ndarray` o `torch.Tensor`).
  - `FrameAnalysis.delta_qp_map`: `np.ndarray` (`int8`) de forma `(ceil(H / 64), ceil(W / 64))`.
  - `FrameAnalysis.scene_type`: `SceneType` (`cinema`, `anime`, `youtube_text_ui`, `high_motion`).
- **`quantize_to_av1_segments(delta_qp_map, max_segments=8)`**: Garantiza `len(np.unique(out)) <= 8` requerido por la especificación AV1 (`MAX_SEGMENTS = 8`) y SVT-AV1 `--roi-map-file`.
- **`SVT-AV1-PSYEX` flags clave detectados dinámicamente**: `--roi-map-file`, `--variance-boost-strength`, `--psy-rd`, `--sharpness`, `--enable-qm`, `--tune` (soporta `tune=3` Subjective SSIM).
