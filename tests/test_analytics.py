"""Unit tests for smoothing, tracking, engagement scoring, label mapping, and geometry."""

from __future__ import annotations

import numpy as np

from app.analytics import EmotionEMASmoother, SessionLogger, compute_engagement_score
from app.config import CANONICAL_EMOTIONS, normalize_label
from app.detector import DetectedFace, align_face_crop, clamp_box, expand_box
from app.tracker import SimpleFaceTracker, compute_iou


def test_normalize_label_variants() -> None:
    assert normalize_label("Happiness") == "happy"
    assert normalize_label("anger") == "angry"
    assert normalize_label("FEARFUL") == "fear"
    assert normalize_label("Sadness") == "sad"
    assert normalize_label("surprised") == "surprise"
    assert normalize_label("Neutral") == "neutral"
    assert normalize_label("Disgust") == "disgust"


def test_ema_smoother_reduces_jitter_and_normalizes() -> None:
    smoother = EmotionEMASmoother(alpha=0.5)
    p1 = {e: (1.0 if e == "happy" else 0.0) for e in CANONICAL_EMOTIONS}
    p2 = {e: (1.0 if e == "angry" else 0.0) for e in CANONICAL_EMOTIONS}

    out1 = smoother.update(1, p1, now=1.0)
    assert abs(out1["happy"] - 1.0) < 1e-6

    out2 = smoother.update(1, p2, now=1.1)
    assert abs(out2["happy"] - 0.5) < 1e-6
    assert abs(out2["angry"] - 0.5) < 1e-6
    assert abs(sum(out2.values()) - 1.0) < 1e-6


def test_engagement_score_bounds_and_bands() -> None:
    happy = {e: (1.0 if e == "happy" else 0.0) for e in CANONICAL_EMOTIONS}
    neutral = {e: (1.0 if e == "neutral" else 0.0) for e in CANONICAL_EMOTIONS}
    sad = {e: (1.0 if e == "sad" else 0.0) for e in CANONICAL_EMOTIONS}

    s_happy, b_happy = compute_engagement_score(happy)
    s_neutral, b_neutral = compute_engagement_score(neutral)
    s_sad, b_sad = compute_engagement_score(sad)

    assert s_happy > s_neutral > s_sad
    assert b_happy == "High"
    assert b_neutral == "Moderate"
    assert b_sad == "Low"


def test_session_logger_summary_and_csv() -> None:
    logger = SessionLogger()
    probs = {e: (1.0 if e == "happy" else 0.0) for e in CANONICAL_EMOTIONS}
    logger.record(1, "happy", 0.9, 95.0, 30.0, 33.3, probs, timestamp=100.0)
    logger.record(1, "neutral", 0.7, 62.0, 28.0, 35.7, probs, timestamp=102.0)

    summary = logger.summarize()
    assert summary.samples == 2
    assert summary.duration_seconds == 2.0
    assert summary.avg_engagement == 78.5
    assert summary.max_engagement == 95.0
    assert summary.min_engagement == 62.0

    csv_text = logger.to_csv()
    assert "dominant_emotion" in csv_text
    assert "engagement_score" in csv_text
    assert "prob_happy" in csv_text


def test_iou_and_tracker_persistence() -> None:
    box_a = (100.0, 100.0, 200.0, 200.0)
    box_b = (110.0, 105.0, 210.0, 205.0)
    box_c = (400.0, 300.0, 500.0, 400.0)
    assert compute_iou(box_a, box_b) > 0.6
    assert compute_iou(box_a, box_c) == 0.0

    tracker = SimpleFaceTracker()
    f1 = DetectedFace(bbox=box_a, score=0.9, landmarks=[])
    f2 = DetectedFace(bbox=box_b, score=0.91, landmarks=[])
    f3 = DetectedFace(bbox=box_c, score=0.88, landmarks=[])

    t1 = tracker.update([f1])
    t2 = tracker.update([f2, f3])
    assert t1[0][0] == t2[0][0]  # Same face keeps track ID
    assert t2[1][0] != t2[0][0]  # Second face gets distinct ID


def test_clamp_expand_and_align_crop() -> None:
    assert clamp_box(-10, -5, 700, 500, 640, 480) == (0, 0, 640, 480)
    expanded = expand_box((100, 100, 200, 200), 0.15, 640, 480)
    assert expanded == (85, 85, 215, 215)

    img = np.full((300, 300, 3), 128, dtype=np.uint8)
    face = DetectedFace(
        bbox=(80.0, 80.0, 200.0, 200.0),
        score=0.95,
        landmarks=[(110.0, 120.0), (170.0, 132.0), (140.0, 150.0), (115.0, 175.0), (165.0, 175.0)],
    )
    crop = align_face_crop(img, face, margin=0.15)
    assert crop.ndim == 3 and crop.shape[0] > 0 and crop.shape[1] > 0


def test_multimodal_fusion_and_mismatch_detection() -> None:
    import io
    import wave

    from app.audio import AudioAnalysisResult, decode_wav_bytes
    from app.config import EXTENDED_EMOTIONS
    from app.fusion import MultimodalFusionEngine, expand_face_probs_to_extended

    # 1. Compound cue lifting keeps sum=1 and surfaces 'excited' on happy+surprise.
    ext = expand_face_probs_to_extended({"happy": 0.5, "surprise": 0.5})
    assert abs(sum(ext.values()) - 1.0) < 1e-6
    assert ext["excited"] > 0.0

    # 2. Cross-modal mismatch alert fires when smiling face contradicts angry words.
    engine = MultimodalFusionEngine()
    engine.update_face({"happy": 0.9, "neutral": 0.1})
    text_probs = {e: (0.85 if e == "angry" else 0.01) for e in EXTENDED_EMOTIONS}
    audio_res = AudioAnalysisResult(
        speech_detected=True,
        transcript="I am furious right now.",
        transcript_en="",
        detected_language="en",
        detected_language_name="English",
        language_confidence=0.99,
        duration_s=2.0,
        energy_db=-18.0,
        voice_emotion="angry",
        voice_confidence=0.8,
        voice_probs=text_probs,
        text_top_emotions=[{"label": "anger", "score": 0.91}],
        text_probs=text_probs,
        latency_ms=42.0,
    )
    mm = engine.update_audio(audio_res)
    assert "face" in mm.active_modalities
    assert "voice" in mm.active_modalities
    assert "speech" in mm.active_modalities
    assert mm.detected_language == "en"
    assert mm.mismatch_alert is not None and "Mismatch" in mm.mismatch_alert

    # Verify non-English translation metadata flows cleanly into fusion state.
    hi_res = AudioAnalysisResult(
        speech_detected=True,
        transcript="मैं बहुत खुश हूँ",
        transcript_en="I am very happy",
        detected_language="hi",
        detected_language_name="Hindi",
        language_confidence=0.97,
        duration_s=2.0,
        energy_db=-20.0,
        voice_emotion="happy",
        voice_confidence=0.75,
        voice_probs={e: (0.8 if e == "happy" else 0.01) for e in EXTENDED_EMOTIONS},
        text_top_emotions=[{"label": "joy", "score": 0.88}],
        text_probs={e: (0.85 if e == "happy" else 0.01) for e in EXTENDED_EMOTIONS},
        latency_ms=110.0,
    )
    mm_hi = engine.update_audio(hi_res)
    assert mm_hi.detected_language == "hi"
    assert mm_hi.transcript_en == "I am very happy"

    # 3. Pure-stdlib WAV decoder handles 16kHz mono PCM without ffmpeg.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.zeros(1600, dtype=np.int16)).tobytes())
    samples, sr = decode_wav_bytes(buf.getvalue())
    assert sr == 16000 and len(samples) == 1600
