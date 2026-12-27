"""Temporal EMA smoothing, engagement heuristic scoring, and session analytics."""

from __future__ import annotations

import csv
import io
import time
from collections import deque
from dataclasses import dataclass

from app.config import CANONICAL_EMOTIONS, ENGAGEMENT_WEIGHTS
from app.schemas import SessionSummary


class EmotionEMASmoother:
    """Per-track Exponential Moving Average smoother for probability distributions."""

    def __init__(self, alpha: float = 0.35, stale_seconds: float = 5.0) -> None:
        self.alpha = max(0.05, min(1.0, float(alpha)))
        self.stale_seconds = stale_seconds
        self._state: dict[int, dict[str, float]] = {}
        self._last_seen: dict[int, float] = {}

    def set_alpha(self, alpha: float) -> None:
        self.alpha = max(0.05, min(1.0, float(alpha)))

    def reset(self) -> None:
        self._state.clear()
        self._last_seen.clear()

    def update(
        self, track_id: int, probs: dict[str, float], now: float | None = None
    ) -> dict[str, float]:
        """Update and return smoothed probabilities normalized to sum to 1.0."""
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        self._last_seen[track_id] = ts

        if track_id not in self._state:
            smoothed = {label: float(probs.get(label, 0.0)) for label in CANONICAL_EMOTIONS}
        else:
            prev = self._state[track_id]
            a = self.alpha
            smoothed = {
                label: a * float(probs.get(label, 0.0)) + (1.0 - a) * prev.get(label, 0.0)
                for label in CANONICAL_EMOTIONS
            }

        total = sum(smoothed.values())
        if total > 0.0:
            smoothed = {k: v / total for k, v in smoothed.items()}
        self._state[track_id] = smoothed
        return smoothed

    def _prune(self, now: float) -> None:
        expired = [tid for tid, ts in self._last_seen.items() if now - ts > self.stale_seconds]
        for tid in expired:
            self._state.pop(tid, None)
            self._last_seen.pop(tid, None)


def compute_engagement_score(probs: dict[str, float]) -> tuple[float, str]:
    """Compute an interpretable 0-100 engagement proxy score and qualitative band."""
    total = sum(probs.values())
    if total <= 0.0:
        return 0.0, "Low"

    score = sum(
        (probs.get(label, 0.0) / total) * weight for label, weight in ENGAGEMENT_WEIGHTS.items()
    )
    score = max(0.0, min(100.0, round(score, 1)))
    if score >= 70.0:
        band = "High"
    elif score >= 48.0:
        band = "Moderate"
    else:
        band = "Low"
    return score, band


@dataclass
class SessionSample:
    timestamp: float
    elapsed_s: float
    face_count: int
    dominant_emotion: str | None
    confidence: float
    engagement_score: float | None
    fps: float
    latency_ms: float
    probabilities: dict[str, float]


class SessionLogger:
    """Thread-friendly rolling session analytics recorder with CSV/JSON export."""

    def __init__(self, max_samples: int = 3600) -> None:
        self._samples: deque[SessionSample] = deque(maxlen=max_samples)
        self._start_time: float | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._start_time = None

    def record(
        self,
        face_count: int,
        dominant_emotion: str | None,
        confidence: float,
        engagement_score: float | None,
        fps: float,
        latency_ms: float,
        probabilities: dict[str, float],
        timestamp: float | None = None,
    ) -> None:
        now = time.time() if timestamp is None else timestamp
        if self._start_time is None:
            self._start_time = now
        self._samples.append(
            SessionSample(
                timestamp=now,
                elapsed_s=round(now - self._start_time, 2),
                face_count=face_count,
                dominant_emotion=dominant_emotion,
                confidence=round(confidence, 4),
                engagement_score=engagement_score,
                fps=round(fps, 1),
                latency_ms=round(latency_ms, 2),
                probabilities={k: round(v, 4) for k, v in probabilities.items()},
            )
        )

    def summarize(self) -> SessionSummary:
        if not self._samples:
            return SessionSummary(
                samples=0,
                duration_seconds=0.0,
                dominant_emotion=None,
                avg_engagement=None,
                min_engagement=None,
                max_engagement=None,
                emotion_distribution={e: 0.0 for e in CANONICAL_EMOTIONS},
                peak_moment=None,
            )

        eng_values = [s.engagement_score for s in self._samples if s.engagement_score is not None]
        emo_counts: dict[str, int] = {e: 0 for e in CANONICAL_EMOTIONS}
        labeled = 0
        for s in self._samples:
            if s.dominant_emotion in emo_counts:
                emo_counts[s.dominant_emotion] += 1
                labeled += 1

        dist = (
            {e: round((c / labeled) * 100.0, 1) for e, c in emo_counts.items()}
            if labeled > 0
            else {e: 0.0 for e in CANONICAL_EMOTIONS}
        )
        dominant = max(emo_counts, key=emo_counts.get) if labeled > 0 else None

        peak_sample = max(
            (s for s in self._samples if s.engagement_score is not None),
            key=lambda s: s.engagement_score or 0.0,
            default=None,
        )
        peak_moment = (
            {
                "elapsed_s": peak_sample.elapsed_s,
                "engagement_score": peak_sample.engagement_score or 0.0,
                "emotion": peak_sample.dominant_emotion or "unknown",
            }
            if peak_sample is not None
            else None
        )

        duration = round(self._samples[-1].elapsed_s, 2)
        return SessionSummary(
            samples=len(self._samples),
            duration_seconds=duration,
            dominant_emotion=dominant,
            avg_engagement=round(sum(eng_values) / len(eng_values), 1) if eng_values else None,
            min_engagement=round(min(eng_values), 1) if eng_values else None,
            max_engagement=round(max(eng_values), 1) if eng_values else None,
            emotion_distribution=dist,
            peak_moment=peak_moment,
        )

    def to_records(self) -> list[dict[str, float | int | str | None]]:
        records: list[dict[str, float | int | str | None]] = []
        for s in self._samples:
            row: dict[str, float | int | str | None] = {
                "timestamp": round(s.timestamp, 3),
                "elapsed_s": s.elapsed_s,
                "face_count": s.face_count,
                "dominant_emotion": s.dominant_emotion,
                "confidence": s.confidence,
                "engagement_score": s.engagement_score,
                "fps": s.fps,
                "latency_ms": s.latency_ms,
            }
            for e in CANONICAL_EMOTIONS:
                row[f"prob_{e}"] = s.probabilities.get(e, 0.0)
            records.append(row)
        return records

    def to_csv(self) -> str:
        records = self.to_records()
        buf = io.StringIO()
        headers = [
            "timestamp",
            "elapsed_s",
            "face_count",
            "dominant_emotion",
            "confidence",
            "engagement_score",
            "fps",
            "latency_ms",
            *[f"prob_{e}" for e in CANONICAL_EMOTIONS],
        ]
        writer = csv.DictWriter(buf, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)
        return buf.getvalue()
