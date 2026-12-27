"""Application configuration, model registry, and emotion analytics mappings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
BENCHMARKS_DIR = BASE_DIR / "benchmarks"

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

CANONICAL_EMOTIONS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

# Extended 14-class taxonomy used by Multimodal Fusion (Face + Voice Tone + Speech Text).
EXTENDED_EMOTIONS: tuple[str, ...] = (
    "happy",
    "excited",
    "proud",
    "curious",
    "calm",
    "neutral",
    "surprise",
    "confused",
    "anxious",
    "fear",
    "frustrated",
    "angry",
    "sad",
    "disgust",
)

# Map all 28 Google GoEmotions labels into our 14 unified emotions.
GOEMOTIONS_TO_EXTENDED: dict[str, str] = {
    "admiration": "proud",
    "amusement": "happy",
    "anger": "angry",
    "annoyance": "frustrated",
    "approval": "calm",
    "caring": "calm",
    "confusion": "confused",
    "curiosity": "curious",
    "desire": "excited",
    "disappointment": "frustrated",
    "disapproval": "angry",
    "disgust": "disgust",
    "embarrassment": "anxious",
    "excitement": "excited",
    "fear": "fear",
    "gratitude": "happy",
    "grief": "sad",
    "joy": "happy",
    "love": "happy",
    "nervousness": "anxious",
    "optimism": "excited",
    "pride": "proud",
    "realization": "curious",
    "relief": "calm",
    "remorse": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}

VOICE_SER_TO_EXTENDED: dict[str, str] = {
    "angry": "angry",
    "calm": "calm",
    "disgust": "disgust",
    "fearful": "fear",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprised": "surprise",
    "surprise": "surprise",
}

# Normalize heterogeneous Hugging Face label names into the 7 canonical classes.
LABEL_ALIASES: dict[str, str] = {
    "anger": "angry",
    "angry": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "scared": "fear",
    "happy": "happy",
    "happiness": "happy",
    "joy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
}

# Transparent, interpretable heuristic weights for Engagement Score (0-100).
# Documented explicitly as a behavioral proxy — NOT a clinical/psychological measurement.
ENGAGEMENT_WEIGHTS: dict[str, float] = {
    "happy": 95.0,
    "excited": 98.0,
    "proud": 92.0,
    "curious": 90.0,
    "surprise": 82.0,
    "calm": 74.0,
    "neutral": 62.0,
    "confused": 58.0,
    "anxious": 44.0,
    "fear": 42.0,
    "frustrated": 38.0,
    "angry": 35.0,
    "sad": 28.0,
    "disgust": 22.0,
}

EMOTION_COLORS: dict[str, str] = {
    "happy": "#22c55e",
    "excited": "#10b981",
    "proud": "#facc15",
    "curious": "#2dd4bf",
    "calm": "#60a5fa",
    "neutral": "#94a3b8",
    "surprise": "#38bdf8",
    "confused": "#c084fc",
    "anxious": "#fb923c",
    "fear": "#f59e0b",
    "frustrated": "#f43f5e",
    "angry": "#ef4444",
    "sad": "#6366f1",
    "disgust": "#a855f7",
    "uncertain": "#64748b",
}

# Valence groups used solely for cross-modal mismatch / potential sarcasm detection.
POSITIVE_EMOTIONS: frozenset[str] = frozenset({"happy", "excited", "proud", "calm"})
NEGATIVE_EMOTIONS: frozenset[str] = frozenset(
    {"angry", "frustrated", "sad", "disgust", "fear", "anxious"}
)

GOEMOTIONS_REPO = "SamLowe/roberta-base-go_emotions"
VOICE_SER_REPO = "Dpngtm/wav2vec2-emotion-recognition"
WHISPER_MODEL_SIZE = "base"

# Common language names for clean UI display (Whisper auto-detects 99+ languages).
SUPPORTED_LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect (99+ languages)",
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "id": "Indonesian",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
}

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
    "ml": "Malayalam", "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi",
    "ur": "Urdu", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian",
    "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "ja": "Japanese", "ko": "Korean",
    "zh": "Chinese", "id": "Indonesian", "tr": "Turkish", "vi": "Vietnamese", "th": "Thai",
    "nl": "Dutch", "pl": "Polish", "sv": "Swedish", "uk": "Ukrainian", "fa": "Persian",
    "he": "Hebrew", "ms": "Malay", "fil": "Filipino", "sw": "Swahili", "el": "Greek",
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a supported Hugging Face facial emotion model."""

    key: str
    display_name: str
    hf_repo: str
    architecture: str
    params_m: float
    license: str
    notes: str
    onnx_filename: str

    def resolve_source(self) -> str:
        """Return local model directory if downloaded, otherwise the Hugging Face repo ID."""
        local_dir = MODELS_DIR / self.key
        if (local_dir / "config.json").exists() and (local_dir / "model.safetensors").exists():
            return str(local_dir)
        return self.hf_repo


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "convnextv2": ModelSpec(
        key="convnextv2",
        display_name="ConvNeXt-V2 Large (DrGM)",
        hf_repo="DrGM/DrGM-ConvNeXt-V2L-Facial-Emotion-Recognition",
        architecture="ConvNeXt-V2 Large",
        params_m=198.0,
        license="CC-BY-NC-4.0",
        notes="Highest benchmark accuracy; FCMAE-pretrained modern ConvNet.",
        onnx_filename="convnextv2_fer.onnx",
    ),
    "vit": ModelSpec(
        key="vit",
        display_name="ViT-Base Multi-Dataset",
        hf_repo="jihedjabnoun/vit-face-emotion-recognition",
        architecture="Vision Transformer (ViT-Base)",
        params_m=86.0,
        license="Apache-2.0",
        notes="Trained across EmoSet, FER2013, RAF-DB, and RAVDESS for generalization.",
        onnx_filename="vit_fer.onnx",
    ),
}


def normalize_label(raw_label: str) -> str:
    """Map raw HF label strings (e.g. 'Happiness', 'LABEL_0') to canonical names."""
    cleaned = raw_label.strip().lower()
    if cleaned in LABEL_ALIASES:
        return LABEL_ALIASES[cleaned]
    for alias, canonical in LABEL_ALIASES.items():
        if alias in cleaned:
            return canonical
    return cleaned


class Settings(BaseSettings):
    """Runtime settings configurable via environment variables (prefix: AFFECTPULSE_)."""

    model_config = SettingsConfigDict(env_prefix="AFFECTPULSE_", env_file=".env", extra="ignore")

    default_model: str = "convnextv2"
    default_runtime: Literal["pytorch", "onnx"] = "pytorch"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    device: str = "auto"  # auto | cuda | cpu
    face_score_threshold: float = 0.65
    face_nms_threshold: float = 0.30
    face_crop_margin: float = 0.15
    enable_alignment: bool = True
    ema_alpha: float = 0.35
    confidence_threshold: float = 0.35
    max_faces: int = 8
    max_upload_mb: int = 100
    video_sample_fps: float = 2.0
    video_max_seconds: int = 120
    preload_model: bool = True
    whisper_model_size: str = "base"
    speech_language: str = "auto"  # "auto" (99+ languages) or ISO code like "en", "hi", "ta"
    host: str = "127.0.0.1"
    port: int = 8000


settings = Settings()
