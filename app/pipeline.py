"""End-to-end 4-stage real-time pipeline: Detect -> Track -> Classify -> Smooth & Score."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from app.analytics import EmotionEMASmoother, SessionLogger, compute_engagement_score
from app.audio import AudioAnalysisResult, AudioEmotionAnalyzer
from app.classifier import ModelManager, get_vram_mb
from app.config import CANONICAL_EMOTIONS, settings
from app.detector import YuNetFaceDetector, align_face_crop
from app.fusion import MultimodalFusionEngine
from app.mesh import AdaptiveLandmarkSmoother, MediaPipeFaceMeshDetector
from app.schemas import (
    AudioTelemetry,
    BoundingBox,
    FacePrediction,
    FrameTelemetry,
    LandmarkPoint,
    MultimodalState,
    VideoAnalysisResponse,
)
from app.tracker import SimpleFaceTracker

logger = logging.getLogger(__name__)


class EmotionPipeline:
    """Thread-safe orchestrator for live webcam frames and uploaded video analysis."""

    def __init__(
        self,
        model_manager: ModelManager,
        audio_analyzer: AudioEmotionAnalyzer | None = None,
    ) -> None:
        self.model_manager = model_manager
        self.audio_analyzer = audio_analyzer
        self.fusion = MultimodalFusionEngine()
        self.detector = YuNetFaceDetector(
            score_threshold=settings.face_score_threshold,
            nms_threshold=settings.face_nms_threshold,
            max_faces=settings.max_faces,
        )
        self.mesh_detector: MediaPipeFaceMeshDetector | None = None
        try:
            self.mesh_detector = MediaPipeFaceMeshDetector(max_faces=min(4, settings.max_faces))
        except Exception as exc:
            logger.warning("MediaPipe FaceLandmarker unavailable, using YuNet 5-pt: %s", exc)
        self.landmark_smoother = AdaptiveLandmarkSmoother()
        self.tracker = SimpleFaceTracker()
        self.smoother = EmotionEMASmoother(alpha=settings.ema_alpha)
        self.session_logger = SessionLogger()
        self.enable_alignment = settings.enable_alignment
        self.confidence_threshold = settings.confidence_threshold
        self.crop_margin = settings.face_crop_margin
        self._lock = threading.Lock()
        self._frame_times: deque[float] = deque(maxlen=30)

    def reset_session(self) -> None:
        with self._lock:
            self.tracker.reset()
            self.smoother.reset()
            self.landmark_smoother.reset()
            self.session_logger.reset()
            self.fusion.reset()
            self._frame_times.clear()

    def process_audio_wav(self, wav_bytes: bytes) -> AudioTelemetry:
        """Analyze a WAV speech chunk and update the shared multimodal fusion state."""
        if self.audio_analyzer is None:
            raise RuntimeError("Audio analyzer is not configured.")
        result: AudioAnalysisResult = self.audio_analyzer.analyze_wav(wav_bytes)
        mm_state: MultimodalState = self.fusion.update_audio(result)
        return AudioTelemetry(
            speech_detected=result.speech_detected,
            transcript=result.transcript,
            transcript_en=result.transcript_en,
            detected_language=result.detected_language,
            detected_language_name=result.detected_language_name,
            language_confidence=result.language_confidence,
            duration_s=result.duration_s,
            energy_db=result.energy_db,
            voice_emotion=result.voice_emotion,
            voice_confidence=result.voice_confidence,
            voice_probs=result.voice_probs,
            text_top_emotions=result.text_top_emotions,
            text_probs=result.text_probs,
            latency_ms=result.latency_ms,
            multimodal=mm_state,
        )

    def set_smoothing(self, alpha: float) -> None:
        self.smoother.set_alpha(alpha)

    def set_alignment(self, enabled: bool) -> None:
        self.enable_alignment = bool(enabled)

    def set_confidence_threshold(self, threshold: float) -> None:
        self.confidence_threshold = max(0.0, min(0.95, float(threshold)))

    def process_frame(self, frame_bgr: np.ndarray, record: bool = True) -> FrameTelemetry:
        """Process a single BGR frame and return structured telemetry."""
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        with self._lock:
            # Stage 1: MediaPipe 478-point Face Landmarker (falls back to YuNet 5-pt)
            t_det0 = time.perf_counter()
            dense_by_idx: list[tuple[list[list[float]], dict[str, float]]] = []
            detections = []
            if self.mesh_detector is not None:
                try:
                    dense_results = self.mesh_detector.detect(frame_bgr)
                    for dr in dense_results:
                        detections.append(dr.face)
                        dense_by_idx.append((dr.mesh_points, dr.blendshapes))
                except Exception as exc:
                    logger.warning("MediaPipe frame error, falling back to YuNet: %s", exc)
            if not detections and self.mesh_detector is None:
                detections = self.detector.detect(frame_bgr)
            det_ms = (time.perf_counter() - t_det0) * 1000.0

            # Stage 2: Persistent multi-face tracking
            tracked = self.tracker.update(detections)

            # Match dense mesh & blendshapes back to each tracked detection
            mesh_lookup: dict[int, tuple[list[list[float]], dict[str, float]]] = {}
            if dense_by_idx:
                for (tid, face), (m_pts, bs) in zip(tracked, dense_by_idx, strict=True):
                    face_w = max(1.0, face.bbox[2] - face.bbox[0])
                    smoothed_pts = self.landmark_smoother.smooth(tid, m_pts, face_w)
                    mesh_lookup[tid] = (smoothed_pts, bs)

            # Stage 3: Align + batched emotion classification
            t_cls0 = time.perf_counter()
            backend = self.model_manager.ensure_loaded()
            crops: list[np.ndarray] = []
            for _, face in tracked:
                if self.enable_alignment:
                    crop = align_face_crop(frame_bgr, face, margin=self.crop_margin)
                else:
                    x1, y1, x2, y2 = face.bbox
                    pad_x = (x2 - x1) * self.crop_margin
                    pad_y = (y2 - y1) * self.crop_margin
                    ix1 = max(0, int(round(x1 - pad_x)))
                    iy1 = max(0, int(round(y1 - pad_y)))
                    ix2 = min(w, int(round(x2 + pad_x)))
                    iy2 = min(h, int(round(y2 + pad_y)))
                    crop = frame_bgr[iy1:iy2, ix1:ix2]
                if crop.size == 0:
                    crop = np.zeros((224, 224, 3), dtype=np.uint8)
                crops.append(crop)

            batch_probs = backend.predict_batch(crops) if crops else []
            cls_ms = (time.perf_counter() - t_cls0) * 1000.0

            # Stage 4: Per-face EMA smoothing + engagement scoring
            face_preds: list[FacePrediction] = []
            for (tid, face), raw_probs in zip(tracked, batch_probs, strict=True):
                smoothed = self.smoother.update(tid, raw_probs)
                raw_emotion = max(smoothed, key=smoothed.get)
                confidence = float(smoothed[raw_emotion])
                uncertain = confidence < self.confidence_threshold
                display_emotion = "uncertain" if uncertain else raw_emotion
                eng_score, eng_band = compute_engagement_score(smoothed)

                m_pts, bs = mesh_lookup.get(tid, ([], {}))
                face_preds.append(
                    FacePrediction(
                        track_id=tid,
                        bbox=BoundingBox(
                            x1=round(face.bbox[0], 1),
                            y1=round(face.bbox[1], 1),
                            x2=round(face.bbox[2], 1),
                            y2=round(face.bbox[3], 1),
                        ),
                        det_score=round(face.score, 3),
                        landmarks=[
                            LandmarkPoint(x=round(px, 1), y=round(py, 1))
                            for px, py in face.landmarks
                        ],
                        mesh_points=m_pts,
                        blendshapes=bs,
                        emotion=display_emotion,
                        raw_emotion=raw_emotion,
                        confidence=round(confidence, 4),
                        uncertain=uncertain,
                        engagement_score=eng_score,
                        engagement_band=eng_band,  # type: ignore[arg-type]
                        probabilities={k: round(float(v), 4) for k, v in smoothed.items()},
                    )
                )

            total_ms = (time.perf_counter() - t_start) * 1000.0
            self._frame_times.append(time.perf_counter())
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0
            else:
                fps = 1000.0 / total_ms if total_ms > 0 else 0.0

            avg_eng = (
                round(sum(f.engagement_score for f in face_preds) / len(face_preds), 1)
                if face_preds
                else None
            )
            primary_face = face_preds[0] if face_preds else None
            dominant = primary_face.raw_emotion if primary_face else None

            mm_state: MultimodalState | None = None
            if primary_face is not None:
                mm_state = self.fusion.update_face(primary_face.probabilities)
                if mm_state.active_modalities and len(mm_state.active_modalities) > 1:
                    avg_eng = mm_state.engagement_score
                    dominant = mm_state.emotion

            if record:
                avg_probs = (
                    {
                        e: sum(f.probabilities.get(e, 0.0) for f in face_preds) / len(face_preds)
                        for e in CANONICAL_EMOTIONS
                    }
                    if face_preds
                    else {e: 0.0 for e in CANONICAL_EMOTIONS}
                )
                conf = (
                    mm_state.confidence
                    if mm_state
                    else (primary_face.confidence if primary_face else 0.0)
                )
                self.session_logger.record(
                    face_count=len(face_preds),
                    dominant_emotion=dominant,
                    confidence=conf,
                    engagement_score=avg_eng,
                    fps=fps,
                    latency_ms=total_ms,
                    probabilities=avg_probs,
                )

            return FrameTelemetry(
                model_key=backend.spec.key,
                model_name=backend.spec.display_name,
                runtime=backend.runtime_name,
                device=backend.device,
                precision=backend.precision,
                frame_width=w,
                frame_height=h,
                faces=face_preds,
                face_count=len(face_preds),
                avg_engagement=avg_eng,
                dominant_emotion=dominant,
                det_ms=round(det_ms, 2),
                cls_ms=round(cls_ms, 2),
                total_ms=round(total_ms, 2),
                fps=round(fps, 1),
                vram_mb=get_vram_mb(backend.device),
                multimodal=mm_state,
            )

    def analyze_video_file(
        self,
        video_path: Path,
        filename: str,
        sample_fps: float = settings.video_sample_fps,
        max_seconds: int = settings.video_max_seconds,
    ) -> VideoAnalysisResponse:
        """Analyze an uploaded video using isolated tracker/smoother/logger state."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video file.")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = min(total_frames / video_fps if video_fps > 0 else 0.0, float(max_seconds))
        step = max(1, int(round(video_fps / max(0.5, sample_fps))))

        local_tracker = SimpleFaceTracker()
        local_smoother = EmotionEMASmoother(alpha=self.smoother.alpha)
        local_logger = SessionLogger()
        backend = self.model_manager.ensure_loaded()

        frame_idx = 0
        sampled = 0
        latencies: list[float] = []
        base_ts = 0.0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                cur_sec = frame_idx / video_fps if video_fps > 0 else 0.0
                if cur_sec > max_seconds:
                    break
                if frame_idx % step == 0:
                    t0 = time.perf_counter()
                    faces = self.detector.detect(frame)
                    tracked = local_tracker.update(faces)
                    crops = [align_face_crop(frame, f, margin=self.crop_margin) for _, f in tracked]
                    preds = backend.predict_batch(crops) if crops else []

                    face_engs: list[float] = []
                    face_probs: list[dict[str, float]] = []
                    primary_emo: str | None = None
                    primary_conf = 0.0
                    for i, ((tid, _), p) in enumerate(zip(tracked, preds, strict=True)):
                        sm = local_smoother.update(tid, p, now=cur_sec)
                        emo = max(sm, key=sm.get)
                        eng, _ = compute_engagement_score(sm)
                        face_engs.append(eng)
                        face_probs.append(sm)
                        if i == 0:
                            primary_emo = emo
                            primary_conf = sm[emo]

                    ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(ms)
                    avg_eng = round(sum(face_engs) / len(face_engs), 1) if face_engs else None
                    avg_probs = (
                        {
                            e: sum(fp.get(e, 0.0) for fp in face_probs) / len(face_probs)
                            for e in CANONICAL_EMOTIONS
                        }
                        if face_probs
                        else {e: 0.0 for e in CANONICAL_EMOTIONS}
                    )
                    local_logger.record(
                        face_count=len(tracked),
                        dominant_emotion=primary_emo,
                        confidence=primary_conf,
                        engagement_score=avg_eng,
                        fps=1000.0 / ms if ms > 0 else 0.0,
                        latency_ms=ms,
                        probabilities=avg_probs,
                        timestamp=base_ts + cur_sec,
                    )
                    sampled += 1
                frame_idx += 1
        finally:
            cap.release()

        return VideoAnalysisResponse(
            filename=filename,
            model_key=backend.spec.key,
            runtime=backend.runtime_name,
            duration_seconds=round(duration, 2),
            sampled_frames=sampled,
            avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            summary=local_logger.summarize(),
            timeline=local_logger.to_records(),
        )
