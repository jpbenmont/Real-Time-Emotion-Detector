"""FastAPI application exposing live WebSocket inference, REST controls, and dashboard UI."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.audio import AudioEmotionAnalyzer
from app.classifier import ModelManager, get_vram_mb, onnx_exists
from app.config import BENCHMARKS_DIR, MODEL_REGISTRY, STATIC_DIR, SUPPORTED_LANGUAGES, settings
from app.detector import ensure_yunet_model
from app.pipeline import EmotionPipeline
from app.schemas import (
    HealthResponse,
    ModelInfo,
    SessionSummary,
    SwitchModelRequest,
    VideoAnalysisResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("affectpulse")


class AppState:
    model_manager: ModelManager
    audio_analyzer: AudioEmotionAnalyzer
    pipeline: EmotionPipeline
    started_at: float


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.started_at = time.time()
    ensure_yunet_model()
    state.model_manager = ModelManager(
        default_model=settings.default_model,
        default_runtime=settings.default_runtime,
        device=settings.device,
        precision=settings.precision,
    )
    state.audio_analyzer = AudioEmotionAnalyzer(
        device=settings.device,
        language=settings.speech_language,
        whisper_model_size=settings.whisper_model_size,
    )
    state.pipeline = EmotionPipeline(state.model_manager, audio_analyzer=state.audio_analyzer)
    if settings.preload_model:
        try:
            state.model_manager.ensure_loaded()
        except Exception as exc:
            logger.warning("Preload deferred due to startup error: %s", exc)
    logger.info("AffectPulse ready at http://%s:%d", settings.host, settings.port)
    yield
    state.audio_analyzer.close()
    state.model_manager.close()


app = FastAPI(
    title="AffectPulse API",
    description=(
        "Real-Time Multimodal Emotion & Engagement Studio powered by MediaPipe 478-pt "
        "Face Landmarker (YuNet fallback), ConvNeXt-V2-Large / ViT-Base, faster-whisper, "
        "GoEmotions, Wav2Vec2 SER, PyTorch CUDA AMP, and ONNX Runtime."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(str(index_path))


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    loaded = state.model_manager.is_loaded
    backend = state.model_manager.backend if loaded else None
    yunet_ok = ensure_yunet_model().exists()
    return HealthResponse(
        status="ok",
        active_model=state.model_manager.active_key,
        runtime=state.model_manager.active_runtime,
        device=backend.device if backend else ("cuda" if torch.cuda.is_available() else "cpu"),
        precision=backend.precision if backend else settings.precision,
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        yunet_ready=yunet_ok,
        audio_ready=state.audio_analyzer.is_ready,
    )


@app.get("/api/models", response_model=list[ModelInfo])
async def list_models() -> list[ModelInfo]:
    items: list[ModelInfo] = []
    for key, spec in MODEL_REGISTRY.items():
        items.append(
            ModelInfo(
                key=key,
                display_name=spec.display_name,
                hf_repo=spec.hf_repo,
                architecture=spec.architecture,
                params_m=spec.params_m,
                license=spec.license,
                notes=spec.notes,
                onnx_ready=onnx_exists(key),
                active=(key == state.model_manager.active_key),
            )
        )
    return items


@app.post("/api/models/switch")
async def switch_model(req: SwitchModelRequest) -> dict[str, str]:
    try:
        backend = state.model_manager.switch(req.model_key, req.runtime)
        state.pipeline.reset_session()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "model_key": backend.spec.key,
        "model_name": backend.spec.display_name,
        "runtime": backend.runtime_name,
        "device": backend.device,
        "precision": backend.precision,
    }


@app.get("/api/metrics")
async def metrics() -> dict[str, object]:
    summary = state.pipeline.session_logger.summarize()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "uptime_seconds": round(time.time() - state.started_at, 1),
        "active_model": state.model_manager.active_key,
        "runtime": state.model_manager.active_runtime,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_allocated_mb": get_vram_mb(device),
        "session_samples": summary.samples,
    }


@app.get("/api/benchmarks")
async def get_benchmarks() -> JSONResponse:
    path = BENCHMARKS_DIR / "results.json"
    if not path.exists():
        return JSONResponse({"available": False, "results": []})
    import json

    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/languages")
async def list_languages() -> dict[str, object]:
    return {
        "active": state.audio_analyzer.language,
        "languages": [{"code": k, "name": v} for k, v in SUPPORTED_LANGUAGES.items()],
    }


@app.post("/api/settings")
async def update_runtime_settings(
    payload: dict[str, float | bool | str],
) -> dict[str, float | bool | str]:
    if "ema_alpha" in payload:
        state.pipeline.set_smoothing(float(payload["ema_alpha"]))
    if "enable_alignment" in payload:
        state.pipeline.set_alignment(bool(payload["enable_alignment"]))
    if "confidence_threshold" in payload:
        state.pipeline.set_confidence_threshold(float(payload["confidence_threshold"]))
    if "speech_language" in payload:
        state.audio_analyzer.set_language(str(payload["speech_language"]))
    return {
        "ema_alpha": round(state.pipeline.smoother.alpha, 2),
        "enable_alignment": state.pipeline.enable_alignment,
        "confidence_threshold": round(state.pipeline.confidence_threshold, 2),
        "speech_language": state.audio_analyzer.language,
    }


@app.get("/api/session/summary", response_model=SessionSummary)
async def session_summary() -> SessionSummary:
    return state.pipeline.session_logger.summarize()


@app.post("/api/session/reset")
async def session_reset() -> dict[str, str]:
    state.pipeline.reset_session()
    return {"status": "reset"}


@app.get("/api/session/export/csv", response_class=PlainTextResponse)
async def export_csv() -> PlainTextResponse:
    csv_data = state.pipeline.session_logger.to_csv()
    return PlainTextResponse(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="affectpulse_session.csv"'},
    )


@app.get("/api/session/export/json")
async def export_json() -> JSONResponse:
    return JSONResponse(
        content={
            "model_key": state.model_manager.active_key,
            "runtime": state.model_manager.active_runtime,
            "summary": state.pipeline.session_logger.summarize().model_dump(),
            "timeline": state.pipeline.session_logger.to_records(),
        },
        headers={"Content-Disposition": 'attachment; filename="affectpulse_session.json"'},
    )


@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...)) -> dict[str, object]:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    telemetry = state.pipeline.process_frame(frame, record=False)
    return telemetry.model_dump()


@app.post("/api/analyze/video", response_model=VideoAnalysisResponse)
async def analyze_video(file: UploadFile = File(...)) -> VideoAnalysisResponse:
    suffix = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {suffix}")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read()
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB limit."
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        return state.pipeline.analyze_video_file(tmp_path, filename=file.filename or "video.mp4")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/analyze/audio")
async def analyze_audio_upload(file: UploadFile = File(...)) -> dict[str, object]:
    data = await file.read()
    try:
        telemetry = await asyncio.to_thread(state.pipeline.process_audio_wav, data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return telemetry.model_dump()


@app.websocket("/ws/audio")
async def websocket_audio(ws: WebSocket) -> None:
    """Receive 16kHz PCM WAV chunks from browser mic and return ASR + voice/text emotions."""
    await ws.accept()
    logger.info("Audio WebSocket client connected.")
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            wav_bytes = message.get("bytes")
            if not wav_bytes:
                continue
            telemetry = await asyncio.to_thread(state.pipeline.process_audio_wav, wav_bytes)
            await ws.send_json(telemetry.model_dump())
    except WebSocketDisconnect:
        logger.info("Audio WebSocket client disconnected.")
    except Exception as exc:
        logger.exception("Audio WebSocket error: %s", exc)
        try:
            await ws.close(code=1011)
        except Exception:
            pass


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    """Receive binary JPEG frames from browser webcam and emit JSON emotion telemetry."""
    await ws.accept()
    logger.info("WebSocket client connected.")
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            frame_bytes = message.get("bytes")
            if not frame_bytes:
                continue

            arr = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            telemetry = state.pipeline.process_frame(frame, record=True)
            await ws.send_json(telemetry.model_dump())
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:
        logger.exception("WebSocket stream error: %s", exc)
        try:
            await ws.close(code=1011)
        except Exception:
            pass
