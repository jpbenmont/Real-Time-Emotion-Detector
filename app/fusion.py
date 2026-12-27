"""Confidence-aware Multimodal Fusion Engine (Face + Voice Tone + Speech Transcript)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from app.analytics import compute_engagement_score
from app.audio import AudioAnalysisResult
from app.config import EXTENDED_EMOTIONS, NEGATIVE_EMOTIONS, POSITIVE_EMOTIONS
from app.schemas import MultimodalState


def expand_face_probs_to_extended(face_probs: dict[str, float]) -> dict[str, float]:
    """Lift 7 core facial emotion probabilities into 14 classes via compound-affect cues.

    Only gentle compound priors are added from co-occurring facial signals so we never
    fabricate high-confidence labels without supporting voice/speech evidence.
    """
    ext: dict[str, float] = {e: 0.0 for e in EXTENDED_EMOTIONS}
    happy = float(face_probs.get("happy", 0.0))
    surprise = float(face_probs.get("surprise", 0.0))
    neutral = float(face_probs.get("neutral", 0.0))
    angry = float(face_probs.get("angry", 0.0))
    sad = float(face_probs.get("sad", 0.0))
    fear = float(face_probs.get("fear", 0.0))
    disgust = float(face_probs.get("disgust", 0.0))

    # Compound cues (weighted softly by geometric co-activation)
    excited_cue = (happy * surprise) ** 0.5 * 0.65
    confused_cue = (surprise * (fear + neutral * 0.5)) ** 0.5 * 0.45
    frustrated_cue = (angry * (sad + disgust * 0.6)) ** 0.5 * 0.55
    anxious_cue = (fear * (sad + neutral * 0.4)) ** 0.5 * 0.50
    calm_cue = neutral * 0.25 if neutral > 0.55 else 0.0

    ext["happy"] = max(0.0, happy - excited_cue * 0.4)
    ext["surprise"] = max(0.0, surprise - excited_cue * 0.4 - confused_cue * 0.3)
    ext["neutral"] = max(0.0, neutral - calm_cue)
    ext["angry"] = max(0.0, angry - frustrated_cue * 0.3)
    ext["sad"] = max(0.0, sad - frustrated_cue * 0.2 - anxious_cue * 0.2)
    ext["fear"] = max(0.0, fear - anxious_cue * 0.3)
    ext["disgust"] = disgust

    ext["excited"] = excited_cue
    ext["confused"] = confused_cue
    ext["frustrated"] = frustrated_cue
    ext["anxious"] = anxious_cue
    ext["calm"] = calm_cue

    total = sum(ext.values())
    if total > 0.0:
        ext = {k: v / total for k, v in ext.items()}
    return ext


def _top_valence(probs: dict[str, float]) -> tuple[str | None, float]:
    if not probs:
        return None, 0.0
    label = max(probs, key=probs.get)
    return label, float(probs[label])


@dataclass
class _TimedState:
    probs: dict[str, float]
    ts: float


class MultimodalFusionEngine:
    """Fuses latest face, voice-tone, and speech-text emotion signals with freshness decay."""

    def __init__(self, audio_ttl_seconds: float = 8.0) -> None:
        self.audio_ttl_seconds = audio_ttl_seconds
        self._lock = threading.Lock()
        self._last_face: _TimedState | None = None
        self._last_voice: _TimedState | None = None
        self._last_text: _TimedState | None = None
        self._transcript: str = ""
        self._transcript_en: str = ""
        self._detected_lang: str | None = None
        self._detected_lang_name: str | None = None
        self._lang_conf: float = 0.0
        self._text_top5: list[dict[str, float | str]] = []
        self._voice_emotion: str | None = None
        self._voice_conf: float = 0.0
        self._energy_db: float = -60.0
        self._speech_active: bool = False
        self._last_audio_ts: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self._last_face = None
            self._last_voice = None
            self._last_text = None
            self._transcript = ""
            self._transcript_en = ""
            self._detected_lang = None
            self._detected_lang_name = None
            self._lang_conf = 0.0
            self._text_top5 = []
            self._voice_emotion = None
            self._voice_conf = 0.0
            self._energy_db = -60.0
            self._speech_active = False
            self._last_audio_ts = 0.0

    def update_face(self, face_probs_7: dict[str, float]) -> MultimodalState:
        now = time.monotonic()
        with self._lock:
            self._last_face = _TimedState(
                probs=expand_face_probs_to_extended(face_probs_7),
                ts=now,
            )
            return self._compute_locked(now)

    def update_audio(self, result: AudioAnalysisResult) -> MultimodalState:
        now = time.monotonic()
        with self._lock:
            self._energy_db = result.energy_db
            self._speech_active = result.speech_detected
            if result.speech_detected:
                self._last_audio_ts = now
                if result.voice_probs and sum(result.voice_probs.values()) > 0:
                    self._last_voice = _TimedState(probs=result.voice_probs, ts=now)
                    self._voice_emotion = result.voice_emotion
                    self._voice_conf = result.voice_confidence
                if result.transcript:
                    self._transcript = result.transcript
                    self._transcript_en = result.transcript_en
                    self._detected_lang = result.detected_language
                    self._detected_lang_name = result.detected_language_name
                    self._lang_conf = result.language_confidence
                if result.text_probs and sum(result.text_probs.values()) > 0:
                    self._last_text = _TimedState(probs=result.text_probs, ts=now)
                    self._text_top5 = result.text_top_emotions
            return self._compute_locked(now)

    def _compute_locked(self, now: float) -> MultimodalState:
        active_mods: list[str] = []
        raw_weights: dict[str, float] = {}
        sources: dict[str, dict[str, float]] = {}

        if self._last_face is not None and (now - self._last_face.ts) <= 3.0:
            active_mods.append("face")
            sources["face"] = self._last_face.probs
            raw_weights["face"] = 0.45

        if self._last_voice is not None and (now - self._last_voice.ts) <= self.audio_ttl_seconds:
            decay = max(0.25, 1.0 - (now - self._last_voice.ts) / self.audio_ttl_seconds)
            active_mods.append("voice")
            sources["voice"] = self._last_voice.probs
            raw_weights["voice"] = 0.25 * decay

        if self._last_text is not None and (now - self._last_text.ts) <= self.audio_ttl_seconds:
            decay = max(0.25, 1.0 - (now - self._last_text.ts) / self.audio_ttl_seconds)
            active_mods.append("speech")
            sources["speech"] = self._last_text.probs
            raw_weights["speech"] = 0.30 * decay

        if not sources:
            empty = {e: 0.0 for e in EXTENDED_EMOTIONS}
            return MultimodalState(
                emotion="neutral",
                confidence=0.0,
                engagement_score=0.0,
                engagement_band="Low",
                active_modalities=[],
                weights={},
                mismatch_alert=None,
                probabilities=empty,
            )

        # Normalize active modality weights to sum to 1.0
        w_total = sum(raw_weights.values())
        norm_weights = {k: round(v / w_total, 3) for k, v in raw_weights.items()}

        fused: dict[str, float] = {e: 0.0 for e in EXTENDED_EMOTIONS}
        for mod, probs in sources.items():
            w = raw_weights[mod] / w_total
            for e in EXTENDED_EMOTIONS:
                fused[e] += w * float(probs.get(e, 0.0))

        f_total = sum(fused.values())
        if f_total > 0.0:
            fused = {k: round(v / f_total, 4) for k, v in fused.items()}

        top_emo = max(fused, key=fused.get)
        top_conf = float(fused[top_emo])
        eng_score, eng_band = compute_engagement_score(fused)

        # Cross-modal mismatch / sarcasm indicator
        mismatch: str | None = None
        if "face" in sources and "speech" in sources:
            f_emo, f_c = _top_valence(sources["face"])
            t_emo, t_c = _top_valence(sources["speech"])
            if f_c >= 0.45 and t_c >= 0.35:
                if f_emo in POSITIVE_EMOTIONS and t_emo in NEGATIVE_EMOTIONS:
                    mismatch = (
                        f"Mismatch: {f_emo} face vs. {t_emo} words (possible sarcasm/masking)"
                    )
                elif f_emo in NEGATIVE_EMOTIONS and t_emo in POSITIVE_EMOTIONS:
                    mismatch = f"Mismatch: {f_emo} face vs. {t_emo} words"

        audio_fresh = (now - self._last_audio_ts) <= self.audio_ttl_seconds
        return MultimodalState(
            emotion=top_emo,
            confidence=round(top_conf, 4),
            engagement_score=eng_score,
            engagement_band=eng_band,  # type: ignore[arg-type]
            active_modalities=active_mods,
            weights=norm_weights,
            mismatch_alert=mismatch,
            probabilities=fused,
            transcript=self._transcript if audio_fresh else None,
            transcript_en=self._transcript_en if (audio_fresh and self._transcript_en) else None,
            detected_language=self._detected_lang if audio_fresh else None,
            detected_language_name=self._detected_lang_name if audio_fresh else None,
            language_confidence=self._lang_conf if audio_fresh else 0.0,
            text_top_emotions=self._text_top5 if audio_fresh else [],
            voice_emotion=self._voice_emotion if audio_fresh else None,
            voice_confidence=self._voice_conf if audio_fresh else 0.0,
            speech_active=self._speech_active and audio_fresh,
            energy_db=self._energy_db,
        )
