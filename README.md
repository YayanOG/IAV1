<p align="right">
  🌐 <strong>English</strong> | <a href="README.es.md">Español</a>
</p>

<p align="center">
  <img src="assets/iav1_logo.svg" alt="IAV1 — Neural Perceptual AV1" width="460">
</p>

<p align="center">
  <strong>100% Standard AV1 Video Encoder Guided by Perceptual AI (Zero Generative Hallucinations)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.2-06B6D4?style=flat-square" alt="Version v0.2">
  <img src="https://img.shields.io/badge/AV1-100%25%20Standard%2010--bit-3B82F6?style=flat-square" alt="AV1 Standard 10-bit">
  <img src="https://img.shields.io/badge/ONNX-CUDA%20%7C%20CPU-8B5CF6?style=flat-square" alt="ONNX CUDA CPU">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Author-YayanOG-0F172A?style=flat-square" alt="Author YayanOG">
  <img src="https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-EF4444?style=flat-square" alt="License PolyForm Noncommercial 1.0.0">
</p>

---

## What is IAV1?

**IAV1** is a **100% AV1-compliant** perceptual encoding system built by **`YayanOG`**. Unlike generative neural codecs that synthesize or hallucinate pixels from latent space, **IAV1 never invents or alters pixels**:

- **AI as a Perceptual Director (`IAV1 General v0.2`):** The base perceptual model (`IAV1 General v0.2`, ONNX GPU/CPU) inspects each 10-bit frame and predicts a `64×64` superblock `Delta-QP` ROI map (`--roi-map-file`) to protect faces, text, fine grain, and dark gradients while trimming wasted bits in flat or high-motion regions. Its manifest architecture (`specialty`) is designed to support future specialized models (such as anime, gameplay, or film) as they are trained.
- **Universal AV1 Compatibility:** Powered by **SVT-AV1-PSYEX** (`SvtAv1EncApp`), output bitstreams play natively on any standard AV1 decoder (`dav1d`, browsers, Intel/AMD/NVIDIA/Apple hardware).
- **Strict 10-bit Pipeline & HDR:** Internal `yuv420p10le` processing even for 8-bit SDR sources, with native **HDR10 (PQ)**, **HLG**, **HDR10+**, and **Dolby Vision Profile 10.1** RPU metadata preservation.

---

## Key Features

- **IAV1 Studio Pro (Native Desktop App + True AMOLED Theme):** Standalone Windows desktop window powered by `pywebview` (`IAV1_Studio.bat`, no external browser required), pure `#000000` AMOLED dark interface, live progress bar (`%`, frames, FPS, elapsed, ETA), clean universal presets (original resolution/FPS/HDR/passthru), batch queue, filters, and audio/subtitle/chapter controls.
- **IAV1 Trainer Studio:** Built-in neural training suite with an **AV1 Oracle** supervisor, multi-term perceptual loss (anti-banding, anti-ringing, bitrate control), **Early Stopping**, and one-click ONNX release packaging.
- **Visual & Metrics A/B Comparator:** Side-by-side frame inspection and automated **SVT-AV1 vs IAV1** benchmarking with **VMAF NEG**, **SSIMULACRA2**, **PSNR**, **SSIM**, and PCHIP **BD-Rate**.
- **Overlapped NVDEC + GPU/CPU Pipeline:** Hardware-accelerated FFmpeg decoding (`-hwaccel cuda` with silent CPU fallback for `.y4m`/ProRes) feeding a bounded producer-consumer queue (`maxsize=4`) so GPU inference and CPU SVT-AV1 compression run in parallel without stalls.

---

## Architecture Flow

```text
+-------------------+      +----------------------------+      +---------------------------+
|   FFmpeg NVDEC    | ---> |  IAV1 Neural ONNX (GPU)    | ---> |   SVT-AV1 10-bit (CPU)    |
|  (-hwaccel cuda)  |  Q4  |  Perceptual Delta-QP Maps  |  Q4  |  (--roi-map-file + PSY)   |
|  [auto CPU fallback]     |  (64x64 Superblock ROI)    |      |  Standard AV1 Bitstream   |
+-------------------+      +----------------------------+      +---------------------------+
```

---

## Quick Start

### 1. Install & Fetch Portable Binaries (Windows)

```powershell
git clone https://github.com/YayanOG/IAV1.git
cd IAV1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Download portable SvtAv1EncApp, FFmpeg, FFprobe, dovi_tool, hdr10plus_tool, ssimulacra2
python scripts/setup_bins.py
python scripts/check_deps.py
```

*(Optional GPU acceleration for ONNX / PyTorch CUDA)*:
```powershell
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu124
pip install onnx onnxruntime-gpu
```

### 2. Encode via CLI

```powershell
# VOD 10-bit encode with NVDEC auto + neural ONNX guidance
iav1 encode sample_4k_hdr10.mkv -o output_iav1.mkv --mode vod --hwaccel auto --analyzer auto

# Live / CBR mode
iav1 encode sample_1080p.mkv -o output_live.mkv --mode live --bitrate 6000 --hwaccel auto

# Benchmark standard SVT-AV1 vs IAV1 (BD-Rate)
iav1 benchmark sample_1080p.mkv --crfs 24,30,36,42 --preset 8
```

### 3. Launch IAV1 Studio Pro (Native Desktop App)

```powershell
# Double-click IAV1_Studio.bat or run:
python scripts/studio_server.py --desktop
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture & data contracts
- [docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md) — Perceptual math & module breakdown
- [docs/COLOR_AND_HDR.md](docs/COLOR_AND_HDR.md) — 10-bit pipeline, PQ/HLG, HDR10+, Dolby Vision
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md) — Metrics methodology & BD-Rate PCHIP
- [ROADMAP.md](ROADMAP.md) — Project milestones

---

## Donations / Support the Project

If **IAV1** is useful to you and you want to support ongoing development, neural model training, and AV1 optimization, you can contribute via cryptocurrency:

| Cryptocurrency | Network | Address |
| :--- | :--- | :--- |
| **Bitcoin (BTC)** | Bitcoin | `bc1qvczqecmg2mp004nhu7ama06l8sjfgh5rxckqwf` |
| **Ethereum (ETH)** | ERC-20 | `0x516D53F67b52e2496BBE3fAAE27cc35CE67987E0` |
| **Tether (USDT)** | ERC-20 | `0x516D53F67b52e2496BBE3fAAE27cc35CE67987E0` |
| **USD Coin (USDC)** | ERC-20 | `0x516D53F67b52e2496BBE3fAAE27cc35CE67987E0` |

---

## License

**IAV1** (including both its source code and distributed AI model weights) is licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (Copyright © 2026 YayanOG).

- **Free** for personal, educational, and noncommercial use.
- **Commercial use, enterprise integration, or custom licensing agreements** require contacting **YayanOG** directly.
