"""MediaPipe 478-point 3D Face Landmarker with adaptive EMA smoothing and blendshapes."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.config import MODELS_DIR
from app.detector import DetectedFace

logger = logging.getLogger(__name__)

FACE_LANDMARKER_FILENAME = "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# MediaPipe 478-point indices for exact 5-point anchors (with true iris centers 468/473)
IDX_LEFT_IRIS = 468
IDX_RIGHT_IRIS = 473
IDX_LEFT_EYE_OUTER = 33
IDX_RIGHT_EYE_OUTER = 263
IDX_NOSE_TIP = 1
IDX_MOUTH_LEFT = 61
IDX_MOUTH_RIGHT = 291

# Subset of ARKit blendshapes useful for expression diagnostics
TRACKED_BLENDSHAPES: tuple[str, ...] = (
    "mouthSmileLeft",
    "mouthSmileRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "eyeWideLeft",
    "eyeWideRight",
    "jawOpen",
    "mouthFrownLeft",
    "mouthFrownRight",
    "cheekSquintLeft",
    "cheekSquintRight",
)


def ensure_face_landmarker_model(target_dir: Path = MODELS_DIR) -> Path:
    """Download MediaPipe face_landmarker.task (~3.7 MB) if missing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / FACE_LANDMARKER_FILENAME
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    logger.info("Downloading MediaPipe Face Landmarker model to %s ...", path)
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, path)
    logger.info("MediaPipe model download complete (%d bytes).", path.stat().st_size)
    return path


@dataclass
class DenseFaceResult:
    """Rich face detection result combining bbox, 5 key anchors, 478 mesh dots, and blendshapes."""

    face: DetectedFace
    mesh_points: list[list[float]] = field(default_factory=list)
    blendshapes: dict[str, float] = field(default_factory=dict)


class AdaptiveLandmarkSmoother:
    """Adaptive EMA filter: rock-steady when still, zero lag on fast head movement."""

    def __init__(self, min_alpha: float = 0.28, max_alpha: float = 0.88) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self._state: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._state.clear()

    def smooth(
        self, track_id: int, points: list[list[float]], face_size: float
    ) -> list[list[float]]:
        if not points:
            return points
        arr = np.asarray(points, dtype=np.float32)
        prev = self._state.get(track_id)
        if prev is None or prev.shape != arr.shape:
            self._state[track_id] = arr
            return [[round(float(x), 1), round(float(y), 1)] for x, y in arr]

        # Scale adaptive responsiveness by normalized movement relative to face width.
        mean_disp = float(np.mean(np.linalg.norm(arr - prev, axis=1)))
        norm_disp = mean_disp / max(1.0, face_size)
        # Small jitter (<1% of face width) uses low alpha; fast turns snap quickly.
        t = min(1.0, max(0.0, (norm_disp - 0.004) / 0.045))
        alpha = self.min_alpha + t * (self.max_alpha - self.min_alpha)
        smoothed = alpha * arr + (1.0 - alpha) * prev
        self._state[track_id] = smoothed
        return [[round(float(x), 1), round(float(y), 1)] for x, y in smoothed]


class MediaPipeFaceMeshDetector:
    """High-precision 478-point facial landmark + iris + ARKit blendshape detector."""

    def __init__(self, model_path: Path | None = None, max_faces: int = 4) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.model_path = model_path or ensure_face_landmarker_model()
        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        logger.info("MediaPipe 478-point FaceLandmarker initialized.")

    def detect(self, image_bgr: np.ndarray) -> list[DenseFaceResult]:
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)
        if not result.face_landmarks:
            return []

        outputs: list[DenseFaceResult] = []
        for idx, lms in enumerate(result.face_landmarks):
            xs = [lm.x * w for lm in lms]
            ys = [lm.y * h for lm in lms]
            x1 = max(0.0, min(xs))
            y1 = max(0.0, min(ys))
            x2 = min(float(w), max(xs))
            y2 = min(float(h), max(ys))
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue

            mesh_pts = [[round(x, 1), round(y, 1)] for x, y in zip(xs, ys, strict=True)]

            # Use true iris centers when present (478-point model) for sub-pixel alignment.
            if len(lms) > IDX_RIGHT_IRIS:
                left_eye = (xs[IDX_LEFT_IRIS], ys[IDX_LEFT_IRIS])
                right_eye = (xs[IDX_RIGHT_IRIS], ys[IDX_RIGHT_IRIS])
            else:
                left_eye = (xs[IDX_LEFT_EYE_OUTER], ys[IDX_LEFT_EYE_OUTER])
                right_eye = (xs[IDX_RIGHT_EYE_OUTER], ys[IDX_RIGHT_EYE_OUTER])

            anchors = [
                left_eye,
                right_eye,
                (xs[IDX_NOSE_TIP], ys[IDX_NOSE_TIP]),
                (xs[IDX_MOUTH_LEFT], ys[IDX_MOUTH_LEFT]),
                (xs[IDX_MOUTH_RIGHT], ys[IDX_MOUTH_RIGHT]),
            ]

            blendshapes: dict[str, float] = {}
            if result.face_blendshapes and idx < len(result.face_blendshapes):
                raw_bs = {c.category_name: float(c.score) for c in result.face_blendshapes[idx]}
                smile = (
                    raw_bs.get("mouthSmileLeft", 0.0) + raw_bs.get("mouthSmileRight", 0.0)
                ) * 0.5
                brow_down = (
                    raw_bs.get("browDownLeft", 0.0) + raw_bs.get("browDownRight", 0.0)
                ) * 0.5
                frown = (
                    raw_bs.get("mouthFrownLeft", 0.0) + raw_bs.get("mouthFrownRight", 0.0)
                ) * 0.5
                eye_wide = (
                    raw_bs.get("eyeWideLeft", 0.0) + raw_bs.get("eyeWideRight", 0.0)
                ) * 0.5
                blendshapes = {
                    "smile": round(smile, 3),
                    "brow_down": round(brow_down, 3),
                    "brow_up": round(raw_bs.get("browInnerUp", 0.0), 3),
                    "jaw_open": round(raw_bs.get("jawOpen", 0.0), 3),
                    "eye_wide": round(eye_wide, 3),
                    "frown": round(frown, 3),
                }

            outputs.append(
                DenseFaceResult(
                    face=DetectedFace(bbox=(x1, y1, x2, y2), score=0.99, landmarks=anchors),
                    mesh_points=mesh_pts,
                    blendshapes=blendshapes,
                )
            )

        outputs.sort(
            key=lambda r: (r.face.bbox[2] - r.face.bbox[0]) * (r.face.bbox[3] - r.face.bbox[1]),
            reverse=True,
        )
        return outputs

    def close(self) -> None:
        self._landmarker.close()
