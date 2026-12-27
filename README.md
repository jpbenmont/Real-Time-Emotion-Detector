# Real Time Emotion Detector (AffectPulse)

[![CI](https://github.com/jpbenmont/Real-Time-Emotion-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/jpbenmont/Real-Time-Emotion-Detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA%20AMP-EE4C2C?logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-478%20Landmarks-0097A7)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)
![Languages](https://img.shields.io/badge/Speech-99%2B%20Languages-1f2937)
![License](https://img.shields.io/badge/Code%20License-MIT-blue)

A real-time **multimodal facial, voice-tone, and speech emotion studio** built with **MediaPipe 478-point Face Landmarker** (+ YuNet fallback), **ConvNeXt-V2-Large / ViT-Base**, **faster-whisper (99+ languages)**, **RoBERTa GoEmotions (28 emotions)**, **Wav2Vec2 SER**, **PyTorch CUDA AMP**, **ONNX Runtime**, and **FastAPI WebSockets**.

Fuses **what your face shows**, **how your voice sounds**, and **what you say in any language** into **14 unified emotions**, tracks engagement over time, and flags cross-modal mismatches (e.g., smiling while speaking angrily).

---

## Architecture

```mermaid
flowchart LR
    A["Browser Camera + Mic\n(or Video Upload)"] -->|"JPEG over /ws/stream"| B["Vision Pipeline\nMediaPipe 478-pt Mesh + Iris Align\nConvNeXt-V2L / ViT-Base"]
    A -->|"16kHz PCM WAV over /ws/audio"| C["Audio Pipeline\nfaster-whisper (99+ langs)\nTranslate -> GoEmotions (28)\nWav2Vec2 SER (Tone)"]
    B -->|"7 Core Emotions + Compound Cues"| D["Multimodal Fusion Engine\nFace 45% · Voice 25% · Speech 30%\nEMA Smoothing + Mismatch Check"]
    C -->|"14 Unified + 28 GoEmotions"| D
    D --> E["Studio Dashboard\nTimeline · CSV/JSON Export"]
```

---

## Features
- **3-Modality Fusion (14 Unified / 28 Speech Emotions):** Combines facial expressions (`angry, disgust, fear, happy, neutral, sad, surprise` + compound cues `excited, confused, frustrated, anxious, calm`), acoustic voice tone (`Wav2Vec2 SER`), and spoken semantics (`RoBERTa GoEmotions` 28 classes).
- **99+ Language Speech Support:** `faster-whisper` auto-detects spoken language (Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Spanish, French, German, Arabic, Japanese, Korean, Chinese, English, and more), displays the native transcript, and translates non-English utterances internally to English for accurate GoEmotions scoring — no extra model swap needed.
- **Cross-Modal Mismatch / Sarcasm Indicator:** Surfaces subtle alerts when facial expression contradicts spoken sentiment (e.g., smiling face vs. angry/frustrated words).
- **Modern Vision & 478-Point Mesh Tracking:** **MediaPipe Face Landmarker** tracks **478 3D facial landmarks + true iris centers + ARKit blendshapes** with **adaptive EMA smoothing** and HiDPI `object-fit: cover` projection (falls back to **OpenCV YuNet ONNX** automatically). Crops use a **15% context margin** and sub-pixel iris alignment.
- **Hot-Swappable Backends:** Switch live between **`ConvNeXt-V2-Large`** and **`ViT-Base Multi-Dataset`**, and between **PyTorch CUDA (`BF16`/`FP16`/`FP32`)** and **ONNX Runtime**.
- **Clean Studio UI:** Restrained obsidian interface with precision corner-bracket overlays, live mic dB meter, dynamic emotion distribution (top 7 + expandable 14), Chart.js timeline, video upload analysis, and one-click CSV/JSON exports.
- **Engineering Polish:** `uv` + `pyproject.toml`, Pydantic v2, `.env.example`, Ruff lint, `pytest` unit tests, Docker + Compose, GitHub Actions CI, ONNX export script, and local hardware benchmarking.

---

## Quick Start

### 1. Environment Setup (`uv`)
```powershell
uv venv --python 3.12 .venv
# Install PyTorch CUDA (use cu128/cu126 for NVIDIA GPUs, or omit --index-url for CPU)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings opencv-python-headless "numpy>=1.26.4,<2.3" pillow transformers timm safetensors huggingface-hub onnx onnxruntime faster-whisper pytest httpx ruff websockets
```

### 2. Download Models (Resumable Multi-Threaded IPv4 Downloader)
```powershell
.venv\Scripts\python.exe scripts\download_assets.py
.venv\Scripts\python.exe scripts\download_audio_models.py
```

### 3. Run the Studio
```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000**, click **Start Session**, and allow camera + microphone permissions. OpenAPI docs are at **http://127.0.0.1:8000/docs**.

### 4. Export ONNX, Benchmark, Lint & Test
```powershell
.venv\Scripts\python.exe scripts\export_onnx.py --model all
.venv\Scripts\python.exe scripts\benchmark.py
.venv\Scripts\ruff.exe check app scripts tests
.venv\Scripts\pytest.exe -v
```

### 5. Docker
```bash
docker compose up --build
```

---

## Hardware Benchmarks (Vision Models)

Measured locally on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**, batch size `1`, `224×224` input, `PyTorch 2.11.0+cu128`, `ONNX Runtime 1.32.0` (`scripts/benchmark.py`):

| Model | Runtime | Precision | Avg Latency | P95 Latency | Throughput | Peak VRAM |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **ConvNeXt-V2 Large** (198M) | PyTorch (CUDA) | FP32 | 20.64 ms | 21.25 ms | 48.4 FPS | 800.2 MB |
| **ConvNeXt-V2 Large** (198M) | PyTorch (CUDA) | **FP16** | **15.29 ms** | **15.93 ms** | **65.4 FPS** | **786.6 MB** |
| **ConvNeXt-V2 Large** (198M) | PyTorch (CUDA) | BF16 | 16.95 ms | 17.36 ms | 59.0 FPS | 786.6 MB |
| **ConvNeXt-V2 Large** (198M) | ONNX Runtime (CPU) | FP32 | 144.16 ms | 147.47 ms | 6.9 FPS | CPU |
| **ViT-Base Multi-Dataset** (86M) | PyTorch (CUDA) | FP32 | 11.94 ms | 12.10 ms | 83.7 FPS | 344.6 MB |
| **ViT-Base Multi-Dataset** (86M) | PyTorch (CUDA) | **FP16** | **7.06 ms** | **10.75 ms** | **141.6 FPS** | **346.7 MB** |
| **ViT-Base Multi-Dataset** (86M) | PyTorch (CUDA) | BF16 | 7.83 ms | 12.43 ms | 127.8 FPS | 346.7 MB |
| **ViT-Base Multi-Dataset** (86M) | ONNX Runtime (CPU) | FP32 | 66.65 ms | 67.54 ms | 15.0 FPS | CPU |

**ONNX Export Parity:** `convnextv2_fer.onnx` (749.6 MB, `max |PT - ONNX| = 1.19e-06`) · `vit_fer.onnx` (327.5 MB, `max |PT - ONNX| = 5.13e-06`).

---

## API Endpoints
| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/ws/stream` | `WS` | Live webcam JPEG frames → JSON face + fused multimodal telemetry |
| `/ws/audio` | `WS` | Live 16 kHz PCM WAV chunks → ASR, language ID, voice tone, GoEmotions |
| `/api/health` | `GET` | Device, CUDA, precision, YuNet, and audio readiness |
| `/api/models` | `GET` | Registered vision models & ONNX status |
| `/api/models/switch` | `POST` | Hot-swap model (`convnextv2`/`vit`) and runtime (`pytorch`/`onnx`) |
| `/api/languages` | `GET` | List speech language options (`auto` + common languages) |
| `/api/settings` | `POST` | Update live EMA `alpha`, alignment toggle, confidence threshold, speech language |
| `/api/analyze/image` | `POST` | Single-image emotion analysis |
| `/api/analyze/audio` | `POST` | Single WAV clip speech + tone emotion analysis |
| `/api/analyze/video` | `POST` | Sampled video clip analysis with timeline JSON |
| `/api/session/summary` | `GET` | Session summary statistics |
| `/api/session/export/csv` | `GET` | Download session timeline as CSV |
| `/api/session/export/json` | `GET` | Download session timeline & summary as JSON |
| `/api/benchmarks` | `GET` | Local hardware benchmark data |
| `/api/metrics` | `GET` | Uptime, active runtime, VRAM usage, sample count |

---

## Honest Limitations
- **Engagement Score is a heuristic proxy** (`app/config.py`), not a clinical, psychological, or grading measurement.
- **Multilingual accuracy** depends on the Whisper model size (`base` by default for speed; set `AFFECTPULSE_WHISPER_MODEL_SIZE=small` or `medium` in `.env` for stronger non-English accuracy on accents/regional languages).
- **Acoustic SER** (`Wav2Vec2`) works across languages using prosody, though it was primarily trained on English datasets.
- **Non-commercial weights:** `DrGM/ConvNeXt-V2-Large` is `CC-BY-NC-4.0`. For commercial deployments, switch the default model to `vit` (`Apache-2.0`) or train custom weights.

---

## Credits & Third-Party Licenses
Application source code is released under the **MIT License** ([LICENSE](LICENSE)). Pretrained weights are governed by their original licenses:

| Asset | Author / Repo | License |
| :--- | :--- | :--- |
| **MediaPipe Face Landmarker** | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) (`face_landmarker.task`) | **Apache-2.0** |
| **YuNet Face Detector (fallback)** | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) | MIT |
| **ConvNeXt-V2 Large FER** | [DrGM/DrGM-ConvNeXt-V2L-Facial-Emotion-Recognition](https://huggingface.co/DrGM/DrGM-ConvNeXt-V2L-Facial-Emotion-Recognition) | **CC-BY-NC-4.0** |
| **ViT-Base Multi-Dataset FER** | [jihedjabnoun/vit-face-emotion-recognition](https://huggingface.co/jihedjabnoun/vit-face-emotion-recognition) | **Apache-2.0** |
| **Speech Recognition (99+ langs)** | [Systran/faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base) | **MIT** |
| **28-Emotion Text Classifier** | [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions) | **MIT** |
| **Voice Tone SER Classifier** | [Dpngtm/wav2vec2-emotion-recognition](https://huggingface.co/Dpngtm/wav2vec2-emotion-recognition) | **MIT** |

See [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) for architecture notes and likely interview questions.
