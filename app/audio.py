"""Real-time speech transcription (faster-whisper), GoEmotions text emotion, and Wav2Vec2 SER."""

from __future__ import annotations

import io
import logging
import threading
import time
import wave
from dataclasses import dataclass

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from app.config import (
    EXTENDED_EMOTIONS,
    GOEMOTIONS_REPO,
    GOEMOTIONS_TO_EXTENDED,
    LANGUAGE_NAMES,
    MODELS_DIR,
    VOICE_SER_REPO,
    VOICE_SER_TO_EXTENDED,
    settings,
)

logger = logging.getLogger(__name__)


def _resolve_local_or_hub(local_key: str, repo_id: str) -> str:
    local_dir = MODELS_DIR / local_key
    if (local_dir / "config.json").exists() and (
        (local_dir / "model.safetensors").exists() or (local_dir / "pytorch_model.bin").exists()
    ):
        return str(local_dir)
    return repo_id


def decode_wav_bytes(wav_bytes: bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode PCM 16-bit WAV bytes into float32 mono waveform in [-1, 1] without ffmpeg."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sr != target_sr and len(audio) > 0:
        new_len = max(1, int(round(len(audio) * target_sr / sr)))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = target_sr

    return audio, sr


def compute_energy_db(audio: np.ndarray) -> float:
    """Compute RMS loudness in dBFS."""
    if len(audio) == 0:
        return -60.0
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    return max(-60.0, round(20.0 * float(np.log10(max(rms, 1e-6))), 1))


@dataclass
class AudioAnalysisResult:
    speech_detected: bool
    transcript: str
    transcript_en: str
    detected_language: str | None
    detected_language_name: str | None
    language_confidence: float
    duration_s: float
    energy_db: float
    voice_emotion: str | None
    voice_confidence: float
    voice_probs: dict[str, float]
    text_top_emotions: list[dict[str, float | str]]
    text_probs: dict[str, float]
    latency_ms: float


class AudioEmotionAnalyzer:
    """Multilingual ASR (99+ langs) + English-bridged GoEmotions (28 classes) + Wav2Vec2 SER."""

    def __init__(
        self,
        device: str = "auto",
        vad_energy_db: float = -42.0,
        language: str = "auto",
        whisper_model_size: str | None = None,
    ) -> None:
        self.device = (
            "cuda" if (device == "auto" and torch.cuda.is_available()) else device
        )
        if self.device == "auto":
            self.device = "cpu"
        self.vad_energy_db = vad_energy_db
        self.language = language.strip().lower() or "auto"
        self.whisper_model_size = whisper_model_size or settings.whisper_model_size
        self._lock = threading.Lock()
        self._loaded = False

        self._whisper = None
        self._text_tok = None
        self._text_model = None
        self._text_labels: list[str] = []
        self._ser_fe = None
        self._ser_model = None
        self._ser_labels: list[str] = []

    def set_language(self, language: str) -> str:
        """Set 'auto' for 99+ language auto-detection, or an ISO code (e.g. 'en', 'hi', 'ta')."""
        cleaned = language.strip().lower() or "auto"
        self.language = cleaned
        return self.language

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Lazily load Whisper, GoEmotions RoBERTa, and Wav2Vec2 SER models."""
        with self._lock:
            if self._loaded:
                return
            t0 = time.perf_counter()

            # 1. ASR: faster-whisper (supports 99+ languages with auto-detect + translation)
            try:
                from faster_whisper import WhisperModel

                self._whisper = WhisperModel(
                    self.whisper_model_size,
                    device="cpu",
                    compute_type="int8",
                    local_files_only=True,
                )
                logger.info(
                    "Loaded faster-whisper '%s' (int8, local cache).", self.whisper_model_size
                )
            except Exception:
                from faster_whisper import WhisperModel

                self._whisper = WhisperModel(
                    self.whisper_model_size, device="cpu", compute_type="int8"
                )
                logger.info("Loaded faster-whisper '%s' (int8).", self.whisper_model_size)

            # 2. Speech Text Emotion: SamLowe/roberta-base-go_emotions (28 classes)
            go_src = _resolve_local_or_hub("goemotions", GOEMOTIONS_REPO)
            self._text_tok = AutoTokenizer.from_pretrained(go_src)
            self._text_model = AutoModelForSequenceClassification.from_pretrained(go_src).to(
                self.device
            )
            self._text_model.eval()
            go_cfg = AutoConfig.from_pretrained(go_src)
            self._text_labels = [
                str(go_cfg.id2label[i]).lower() for i in range(len(go_cfg.id2label))
            ]
            logger.info("Loaded GoEmotions (%d labels) on %s.", len(self._text_labels), self.device)

            # 3. Voice Acoustic Emotion: Dpngtm/wav2vec2-emotion-recognition (7 tone classes)
            ser_src = _resolve_local_or_hub("voice_ser", VOICE_SER_REPO)
            self._ser_fe = AutoFeatureExtractor.from_pretrained(ser_src)
            self._ser_model = AutoModelForAudioClassification.from_pretrained(ser_src).to(
                self.device
            )
            self._ser_model.eval()
            ser_cfg = AutoConfig.from_pretrained(ser_src)
            self._ser_labels = [
                str(ser_cfg.id2label[i]).lower() for i in range(len(ser_cfg.id2label))
            ]
            logger.info(
                "Loaded Wav2Vec2 SER (%s) on %s.", self._ser_labels, self.device
            )

            self._loaded = True
            logger.info("AudioEmotionAnalyzer ready in %.2fs.", time.perf_counter() - t0)

    def _classify_text(self, text: str) -> tuple[dict[str, float], list[dict[str, float | str]]]:
        empty = {e: 0.0 for e in EXTENDED_EMOTIONS}
        if not text.strip():
            return empty, []

        inputs = self._text_tok(
            text, return_tensors="pt", truncation=True, max_length=256
        ).to(self.device)
        with torch.inference_mode():
            logits = self._text_model(**inputs).logits[0]
            # GoEmotions is multi-label; sigmoid yields independent calibrated probabilities.
            probs = torch.sigmoid(logits.float()).cpu().numpy()

        raw_pairs = sorted(
            zip(self._text_labels, probs.tolist(), strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        top5 = [
            {"label": label, "score": round(float(score), 4)}
            for label, score in raw_pairs[:5]
        ]

        extended: dict[str, float] = {e: 0.0 for e in EXTENDED_EMOTIONS}
        for label, score in raw_pairs:
            target = GOEMOTIONS_TO_EXTENDED.get(label, "neutral")
            extended[target] = max(extended[target], float(score))
            # Slight additive boost for multiple cues mapping to the same extended emotion
            # stays bounded by normalizing below.

        total = sum(extended.values())
        if total > 0.0:
            extended = {k: round(v / total, 4) for k, v in extended.items()}
        return extended, top5

    def _classify_voice_tone(
        self, audio: np.ndarray, sr: int = 16000
    ) -> tuple[str | None, float, dict[str, float]]:
        empty = {e: 0.0 for e in EXTENDED_EMOTIONS}
        if len(audio) < sr * 0.4:
            return None, 0.0, empty

        inputs = self._ser_fe(
            audio, sampling_rate=sr, return_tensors="pt", padding=True
        )
        input_values = inputs["input_values"].to(self.device)
        with torch.inference_mode():
            logits = self._ser_model(input_values=input_values).logits[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        extended: dict[str, float] = {e: 0.0 for e in EXTENDED_EMOTIONS}
        for label, score in zip(self._ser_labels, probs.tolist(), strict=True):
            target = VOICE_SER_TO_EXTENDED.get(label, "neutral")
            extended[target] += float(score)

        total = sum(extended.values())
        if total > 0.0:
            extended = {k: round(v / total, 4) for k, v in extended.items()}

        top_emotion = max(extended, key=extended.get)
        return top_emotion, float(extended[top_emotion]), extended

    def analyze_wav(self, wav_bytes: bytes) -> AudioAnalysisResult:
        """Transcribe and analyze emotion from raw PCM WAV bytes."""
        t0 = time.perf_counter()
        audio, sr = decode_wav_bytes(wav_bytes, target_sr=16000)
        duration = round(len(audio) / sr if sr > 0 else 0.0, 2)
        energy_db = compute_energy_db(audio)

        if len(audio) < sr * 0.4 or energy_db < self.vad_energy_db:
            return AudioAnalysisResult(
                speech_detected=False,
                transcript="",
                transcript_en="",
                detected_language=None,
                detected_language_name=None,
                language_confidence=0.0,
                duration_s=duration,
                energy_db=energy_db,
                voice_emotion=None,
                voice_confidence=0.0,
                voice_probs={},
                text_top_emotions=[],
                text_probs={},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        if not self._loaded:
            self.load()

        lang_arg = None if self.language == "auto" else self.language
        with self._lock:
            # 1. Transcribe spoken words in original language (auto-detects 99+ languages)
            segments, info = self._whisper.transcribe(
                audio,
                language=lang_arg,
                task="transcribe",
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
            )
            transcript = " ".join(seg.text.strip() for seg in segments).strip()
            det_lang = (getattr(info, "language", None) or lang_arg or "en").lower()
            lang_prob = float(getattr(info, "language_probability", 1.0) or 0.0)
            lang_name = LANGUAGE_NAMES.get(det_lang, det_lang.upper())

            # 2. If non-English, bridge via Whisper translation so GoEmotions (28 classes)
            #    analyzes accurate English semantics while keeping the native transcript visible.
            transcript_en = transcript
            if transcript and det_lang != "en":
                try:
                    t_segs, _ = self._whisper.transcribe(
                        audio,
                        language=det_lang,
                        task="translate",
                        beam_size=1,
                        vad_filter=True,
                        vad_parameters={"min_silence_duration_ms": 300},
                    )
                    translated = " ".join(seg.text.strip() for seg in t_segs).strip()
                    if translated:
                        transcript_en = translated
                except Exception as exc:
                    logger.warning("Translation bridge skipped for %s: %s", det_lang, exc)

            # 3. Acoustic voice tone emotion (language-agnostic prosody features)
            voice_emo, voice_conf, voice_probs = self._classify_voice_tone(audio, sr=sr)

            # 4. Semantic text emotion (28 GoEmotions)
            text_probs, top5 = self._classify_text(transcript_en)

        speech_active = bool(transcript) or energy_db >= (self.vad_energy_db + 6.0)
        return AudioAnalysisResult(
            speech_detected=speech_active,
            transcript=transcript,
            transcript_en=transcript_en if det_lang != "en" else "",
            detected_language=det_lang if transcript else None,
            detected_language_name=lang_name if transcript else None,
            language_confidence=round(lang_prob, 3) if transcript else 0.0,
            duration_s=duration,
            energy_db=energy_db,
            voice_emotion=voice_emo,
            voice_confidence=round(voice_conf, 4),
            voice_probs=voice_probs,
            text_top_emotions=top5,
            text_probs=text_probs,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def close(self) -> None:
        with self._lock:
            self._whisper = None
            self._text_model = None
            self._ser_model = None
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
