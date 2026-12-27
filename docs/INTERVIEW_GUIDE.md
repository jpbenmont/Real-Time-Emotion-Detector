# AffectPulse — Interview & Architecture Guide

A concise, plain-English walkthrough of every design decision in this repo so you can explain it confidently on a whiteboard or in a technical interview.

---

## 1. The 30-Second Pitch
> "I built **AffectPulse**, a real-time facial emotion and engagement monitoring web app. It detects and tracks multiple faces using OpenCV's YuNet ONNX detector, straightens tilted faces using 5-point eye landmarks, classifies emotions with a fine-tuned ConvNeXt-V2-Large (or ViT-Base) model accelerated in BF16 on CUDA, smooths flickering predictions using per-face Exponential Moving Average (EMA), and streams live analytics over WebSockets to a dashboard with CSV/JSON export."

---

## 2. The 4-Stage Pipeline
1. **Detect (`app/detector.py`)** — YuNet (`face_detection_yunet_2023mar.onnx`) finds face bounding boxes + 5 facial landmarks (eyes, nose, mouth corners). We expand each box by **15%** so eyebrow/forehead/jaw cues aren't cut off, and deskew tilted faces using eye-angle rotation.
2. **Track (`app/tracker.py`)** — Greedy IoU + centroid fallback assigns persistent integer IDs (`#1`, `#2`, ...) across frames. Without tracking, you can't smooth emotions per person in a multi-face frame.
3. **Classify (`app/classifier.py`)** — All face crops in a frame are packed into **one batched GPU forward pass** under `torch.inference_mode()` and `torch.amp.autocast(dtype=torch.bfloat16)`. Models sit behind an abstract `EmotionBackend` interface so PyTorch and ONNX Runtime are hot-swappable.
4. **Smooth & Score (`app/analytics.py`)** — Each face track has an EMA probability filter:
   $$p_t = \alpha \cdot \hat{p}_t + (1 - \alpha) \cdot p_{t-1}$$
   Lower `α` gives steadier labels; higher `α` reacts faster. Low-confidence predictions fall below the threshold and display as `uncertain` instead of flickering wild guesses. Finally, probabilities map into an **interpretable Engagement Score (0–100)**.

---

## 3. Likely Interview Questions & Strong Answers

### Q1: Why YuNet instead of OpenCV Haar Cascades?
Haar Cascades are 2001-era hand-crafted features that break badly on side angles, glasses, and dim lighting, and they don't output landmarks. YuNet is a modern ~230 KB ONNX CNN detector that runs in milliseconds on CPU, handles pose/lighting far better, and gives 5 landmarks for face alignment.

### Q2: Why ConvNeXt-V2-Large *and* ViT-Base?
ConvNeXt-V2-Large (modern ConvNet pretrained with FCMAE) delivers strong accuracy and throughput on GPU, while ViT-Base (Vision Transformer trained across EmoSet, FER2013, RAF-DB, and RAVDESS) gives an architecture-level comparison (CNN vs. Transformer) and tests cross-dataset generalization.

### Q3: Why BF16 mixed precision instead of FP32?
On NVIDIA Ada Lovelace GPUs (like the RTX 4060), Tensor Cores execute BF16 much faster than FP32 while keeping FP32's exponent range — so inference stays numerically stable without FP16 overflow tuning, cutting both latency and VRAM.

### Q4: Why export to ONNX Runtime?
PyTorch is great for development, but production deployment often targets CPUs, edge devices, or services without full PyTorch installed. ONNX Runtime gives a portable graph representation that runs with graph-level optimizations across platforms.

### Q5: Why browser `getUserMedia` + WebSocket instead of `cv2.VideoCapture(0)`?
`cv2.VideoCapture(0)` only works if the camera is physically plugged into the backend machine — it breaks when deployed in Docker or the cloud. Capturing frames in the browser and streaming JPEG blobs over WebSockets keeps the backend stateless with respect to hardware and works cleanly across machines.

### Q6: How did you stop emotion labels from flickering every frame?
Two mechanisms: **per-track EMA smoothing** over probability vectors (not majority-vote on raw argmax, which loses confidence info), plus a **confidence gate** that marks ambiguous frames as `uncertain`.

### Q7: Is the Engagement Score scientifically validated?
**Be honest here — recruiters respect honesty:** No. It is a transparent, documented **weighted heuristic proxy** derived from smoothed emotion probabilities (higher weights for `happy`/`surprise`, moderate for `neutral`, lower for negative emotions). It's useful for UX/session trend visualization, not as a clinical or psychological diagnosis.

### Q8: How do you handle multiple spoken languages accurately without loading 10 separate models?
`faster-whisper` runs with `language=None` to auto-detect among 99+ languages and outputs the native-language transcript. If the detected language is non-English (e.g., Hindi, Tamil, Spanish, Japanese), we run a fast Whisper `task="translate"` pass to get the English semantic meaning and feed that into `SamLowe/roberta-base-go_emotions` (28 emotion classes), while displaying both the original transcript and the English meaning in the UI. Meanwhile, `Wav2Vec2 SER` analyzes acoustic prosody directly from the waveform.

### Q9: What are the real limitations?
- Single-frame models miss subtle context (sarcasm, tone of voice, body language).
- Extreme occlusion, harsh backlighting, and steep head profiles lower accuracy.
- `DrGM/ConvNeXt-V2-Large` carries a non-commercial (`CC-BY-NC-4.0`) license, so production commercial deployment would require training or licensing a commercial-use model.
- Future upgrades: **multimodal fusion** (combining facial expressions with speech tone via Whisper/wav2vec2), **temporal models** (3D-CNN/video transformers), and **TensorRT / INT8 quantization**.
