# IAV1 v0.1

**IAV1** is a perceptually guided, **100% standard AV1** encoding architecture built around **SVT-AV1-PSY** (with automatic fallback to mainline SVT-AV1) and a hybrid GPU/CPU perceptual director.

## Core Principles

1. **Zero Generative Hallucination:** IAV1 never invents, reconstructs, or modifies pixels in the decoder. All pixel fidelity comes strictly from the source frame.
2. **AI as Encoder Director Only:** The perceptual analyzer evaluates each frame (with HDR-aware luminance normalization) to generate 64x64 superblock `Delta-QP / ROI` decision maps and scene classifications (`cinema`, `anime`, `youtube_text_ui`, `high_motion`) that instruct the AV1 encoder where to protect fine detail (dark shadows, smooth gradients, anime lineart, small UI text) and where to compress aggressively (uniform backgrounds, motion blur).
3. **100% Standard AV1 Bitstreams:** Outputs play natively in VLC, mpv, Plex, browsers, and hardware AV1 decoders.

## Architecture

```text
IAV1/
├── bin/                      # Portable Windows x64 binaries (gitignored)
├── third_party/SVT-AV1-PSY/  # Shallow Git submodule (BlueSwordM/svt-av1-psyex)
├── scripts/
│   ├── setup_bins.py         # Automated portable Windows x64 binary installer
│   └── check_deps.py         # Toolchain, codec flag, Python & CUDA diagnostics
├── src/
│   ├── iav1_cli.py           # Main CLI (encode, inspect, dataset, benchmark)
│   ├── color_hdr/            # ffprobe inspector, 10/8/12-bit planner, HDR10/HLG/HDR10+/DoVi
│   ├── gpu_analyzer/         # PyTorch CUDA + NumPy CPU analyzer, PQ/HLG norm, 64x64 Delta-QP
│   ├── encoder/              # Dynamic SVT-AV1-PSY capability detection, ROI writer, muxer
│   ├── profiles/             # vod.yaml (high fidelity) & live.yaml (low latency <2ms/frame)
│   └── dataset/              # Local 10-bit lossless torture clips & HTTP byte-range slicer
├── benchmarks/               # SVT-AV1 vs IAV1 v0.1 runner, VMAF NEG, PSNR/SSIM, PCHIP BD-Rate
└── tests/                    # Automated pytest suite
```

## Quick Start (Windows x64)

```powershell
# 1. Install portable Windows x64 binaries into bin/
python scripts/setup_bins.py
python scripts/check_deps.py

# 2. Create virtual environment and install base dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps

# Optional: NVIDIA CUDA acceleration for the perceptual analyzer
# pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu124
```

## CLI Usage

```powershell
# Inspect colorimetry, bit depth, HDR10, HLG, HDR10+, and Dolby Vision metadata
iav1 inspect input.mkv

# Generate local 10-bit lossless SDR & HDR10 PQ torture clips (0 MB download)
iav1 dataset --generate-synthetic

# Encode in VOD mode (10-bit strict internal pipeline by default)
iav1 encode input.mkv -o output.mkv --mode vod --crf 26 --preset 6

# Encode in Live low-latency CBR mode
iav1 encode input.mkv -o live_out.mkv --mode live --bitrate 6000

# Archival 12-bit mode via FFmpeg libaom-av1 (software decode warning applies)
iav1 encode master_12bit.mkv -o archival.mkv --archival-12bit

# Benchmark Standard SVT-AV1 vs IAV1 v0.1 (PCHIP BD-Rate, JSON + Markdown)
iav1 benchmark synthetic_samples/synthetic_sdr_10bit_torture.mkv
```

## v0.2 Neural Analyzer Contract

`src/gpu_analyzer/base.py` exposes `BasePerceptualAnalyzer` with the fixed interface:

```python
analyze_frame(frame_tensor, color_info) -> FrameAnalysis
```

Future v0.2 ONNX/TensorRT perceptual models implement this contract directly without modifying the encoder or muxing pipeline.

## License

Licensed under the **BSD-3-Clause Clear License**. Copyright (c) 2026, **YayanOG**.
