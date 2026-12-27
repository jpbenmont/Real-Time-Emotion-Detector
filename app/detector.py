"""OpenCV YuNet face detector with 5-point landmark eye alignment and margin cropping."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import MODELS_DIR, YUNET_FILENAME, YUNET_URL

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """Single detected face in pixel coordinates with optional 5-point landmarks."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float
    landmarks: list[tuple[float, float]]  # right_eye, left_eye, nose, mouth_r, mouth_l


def ensure_yunet_model(target_dir: Path = MODELS_DIR) -> Path:
    """Download the OpenCV Zoo YuNet ONNX detector if not already present."""
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / YUNET_FILENAME
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    logger.info("Downloading YuNet ONNX model to %s ...", model_path)
    urllib.request.urlretrieve(YUNET_URL, model_path)
    logger.info("YuNet download complete (%d bytes).", model_path.stat().st_size)
    return model_path


def clamp_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """Clamp bounding box coordinates strictly within image dimensions."""
    cx1 = max(0, min(int(round(x1)), width - 1))
    cy1 = max(0, min(int(round(y1)), height - 1))
    cx2 = max(cx1 + 1, min(int(round(x2)), width))
    cy2 = max(cy1 + 1, min(int(round(y2)), height))
    return cx1, cy1, cx2, cy2


def expand_box(
    bbox: tuple[float, float, float, float],
    margin: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Expand a face bounding box symmetrically by a fractional context margin."""
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    mx = bw * margin
    my = bh * margin
    return clamp_box(x1 - mx, y1 - my, x2 + mx, y2 + my, width, height)


def align_face_crop(
    image_bgr: np.ndarray,
    face: DetectedFace,
    margin: float = 0.15,
    max_tilt_deg: float = 35.0,
) -> np.ndarray:
    """Crop a face region with context margin, optionally deskewed using eye landmarks."""
    h, w = image_bgr.shape[:2]
    if len(face.landmarks) >= 2:
        p1, p2 = face.landmarks[0], face.landmarks[1]
        # Ensure left-to-right eye ordering so angle stays in (-90, 90).
        left_eye, right_eye = (p1, p2) if p1[0] <= p2[0] else (p2, p1)
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        if dx > 1.0:
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if 2.0 < abs(angle) <= max_tilt_deg:
                cx = (face.bbox[0] + face.bbox[2]) / 2.0
                cy = (face.bbox[1] + face.bbox[3]) / 2.0
                rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
                rotated = cv2.warpAffine(
                    image_bgr,
                    rot,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                x1, y1, x2, y2 = expand_box(face.bbox, margin, w, h)
                crop = rotated[y1:y2, x1:x2]
                if crop.size > 0:
                    return crop

    x1, y1, x2, y2 = expand_box(face.bbox, margin, w, h)
    return image_bgr[y1:y2, x1:x2]


class YuNetFaceDetector:
    """Wrapper around OpenCV's FaceDetectorYN (YuNet ONNX)."""

    def __init__(
        self,
        model_path: Path | None = None,
        score_threshold: float = 0.65,
        nms_threshold: float = 0.30,
        top_k: int = 20,
        max_faces: int = 8,
    ) -> None:
        self.model_path = model_path or ensure_yunet_model()
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.max_faces = max_faces
        self._input_size = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            self._input_size,
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )

    def detect(self, image_bgr: np.ndarray, max_dim: int = 640) -> list[DetectedFace]:
        """Detect faces in a BGR image, scaling down large frames for high FPS."""
        orig_h, orig_w = image_bgr.shape[:2]
        scale = min(1.0, max_dim / max(orig_h, orig_w))
        if scale < 1.0:
            det_w = max(1, int(round(orig_w * scale)))
            det_h = max(1, int(round(orig_h * scale)))
            resized = cv2.resize(image_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = orig_w, orig_h
            resized = image_bgr

        if self._input_size != (det_w, det_h):
            self._input_size = (det_w, det_h)
            self._detector.setInputSize(self._input_size)

        _, raw = self._detector.detect(resized)
        if raw is None or len(raw) == 0:
            return []

        inv = 1.0 / scale
        faces: list[DetectedFace] = []
        for row in raw:
            x, y, bw, bh = row[0:4]
            score = float(row[14])
            x1 = max(0.0, float(x) * inv)
            y1 = max(0.0, float(y) * inv)
            x2 = min(float(orig_w), float(x + bw) * inv)
            y2 = min(float(orig_h), float(y + bh) * inv)
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue

            pts = [
                (float(row[4 + i * 2]) * inv, float(row[5 + i * 2]) * inv)
                for i in range(5)
            ]
            faces.append(DetectedFace(bbox=(x1, y1, x2, y2), score=score, landmarks=pts))

        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return faces[: self.max_faces]
