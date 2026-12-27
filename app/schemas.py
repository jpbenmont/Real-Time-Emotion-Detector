"""Pydantic v2 request and response schemas for REST and WebSocket endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LandmarkPoint(BaseModel):
    x: float
    y: float


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class FacePrediction(BaseModel):
    track_id: int
    bbox: BoundingBox
    det_score: float
    landmarks: list[LandmarkPoint] = Field(default_factory=list)
    mesh_points: list[list[float]] = Field(default_factory=list)
    blendshapes: dict[str, float] = Field(default_factory=dict)
    emotion: str
    raw_emotion: str
    confidence: float
    uncertain: bool
    engagement_score: float
    engagement_band: Literal["High", "Moderate", "Low"]
    probabilities: dict[str, float]


class MultimodalState(BaseModel):
    emotion: str
    confidence: float
    engagement_score: float
    engagement_band: Literal["High", "Moderate", "Low"]
    active_modalities: list[str]
    weights: dict[str, float]
    mismatch_alert: str | None = None
    probabilities: dict[str, float]
    transcript: str | None = None
    transcript_en: str | None = None
    detected_language: str | None = None
    detected_language_name: str | None = None
    language_confidence: float = 0.0
    text_top_emotions: list[dict[str, float | str]] = Field(default_factory=list)
    voice_emotion: str | None = None
    voice_confidence: float = 0.0
    speech_active: bool = False
    energy_db: float = -60.0


class AudioTelemetry(BaseModel):
    speech_detected: bool
    transcript: str
    transcript_en: str = ""
    detected_language: str | None = None
    detected_language_name: str | None = None
    language_confidence: float = 0.0
    duration_s: float
    energy_db: float
    voice_emotion: str | None = None
    voice_confidence: float = 0.0
    voice_probs: dict[str, float] = Field(default_factory=dict)
    text_top_emotions: list[dict[str, float | str]] = Field(default_factory=list)
    text_probs: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    multimodal: MultimodalState | None = None


class FrameTelemetry(BaseModel):
    model_key: str
    model_name: str
    runtime: str
    device: str
    precision: str
    frame_width: int
    frame_height: int
    faces: list[FacePrediction]
    face_count: int
    avg_engagement: float | None
    dominant_emotion: str | None
    det_ms: float
    cls_ms: float
    total_ms: float
    fps: float
    vram_mb: float | None
    multimodal: MultimodalState | None = None


class ModelInfo(BaseModel):
    key: str
    display_name: str
    hf_repo: str
    architecture: str
    params_m: float
    license: str
    notes: str
    onnx_ready: bool
    active: bool


class SwitchModelRequest(BaseModel):
    model_key: str
    runtime: Literal["pytorch", "onnx"] = "pytorch"


class HealthResponse(BaseModel):
    status: str
    active_model: str
    runtime: str
    device: str
    precision: str
    cuda_available: bool
    gpu_name: str | None
    yunet_ready: bool
    audio_ready: bool = False


class SessionSummary(BaseModel):
    samples: int
    duration_seconds: float
    dominant_emotion: str | None
    avg_engagement: float | None
    min_engagement: float | None
    max_engagement: float | None
    emotion_distribution: dict[str, float]
    peak_moment: dict[str, float | str] | None


class VideoAnalysisResponse(BaseModel):
    filename: str
    model_key: str
    runtime: str
    duration_seconds: float
    sampled_frames: int
    avg_latency_ms: float
    summary: SessionSummary
    timeline: list[dict[str, float | int | str | None]]
