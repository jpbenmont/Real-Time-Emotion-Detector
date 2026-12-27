"""Lightweight IoU + centroid multi-face tracker for persistent smoothing IDs."""

from __future__ import annotations

from dataclasses import dataclass

from app.detector import DetectedFace


def compute_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection over Union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _centroid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


@dataclass
class _TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    missed: int = 0


class SimpleFaceTracker:
    """Assigns stable integer track IDs across consecutive frames using greedy IoU matching."""

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 12) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, faces: list[DetectedFace]) -> list[tuple[int, DetectedFace]]:
        """Match detected faces to existing tracks and return (track_id, face) pairs."""
        if not faces:
            self._age_unmatched(set())
            return []

        candidates: list[tuple[float, int, int]] = []
        for idx, face in enumerate(faces):
            fx, fy = _centroid(face.bbox)
            f_diag = max(
                1.0,
                ((face.bbox[2] - face.bbox[0]) ** 2 + (face.bbox[3] - face.bbox[1]) ** 2) ** 0.5,
            )
            for tid, track in self._tracks.items():
                iou = compute_iou(face.bbox, track.bbox)
                if iou >= self.iou_threshold:
                    candidates.append((iou, idx, tid))
                else:
                    tx, ty = _centroid(track.bbox)
                    dist_ratio = ((fx - tx) ** 2 + (fy - ty) ** 2) ** 0.5 / f_diag
                    if dist_ratio < 0.65:
                        # Lower priority than any IoU hit, but preserves ID on fast head turns.
                        candidates.append((0.1 * (1.0 - dist_ratio), idx, tid))

        candidates.sort(key=lambda item: item[0], reverse=True)
        assigned_faces: dict[int, int] = {}
        matched_tracks: set[int] = set()

        for _, f_idx, tid in candidates:
            if f_idx in assigned_faces or tid in matched_tracks:
                continue
            assigned_faces[f_idx] = tid
            matched_tracks.add(tid)
            self._tracks[tid].bbox = faces[f_idx].bbox
            self._tracks[tid].missed = 0

        results: list[tuple[int, DetectedFace]] = []
        for f_idx, face in enumerate(faces):
            if f_idx in assigned_faces:
                tid = assigned_faces[f_idx]
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _TrackState(track_id=tid, bbox=face.bbox, missed=0)
                matched_tracks.add(tid)
            results.append((tid, face))

        self._age_unmatched(matched_tracks)
        return results

    def _age_unmatched(self, matched_tracks: set[int]) -> None:
        stale: list[int] = []
        for tid, track in self._tracks.items():
            if tid not in matched_tracks:
                track.missed += 1
                if track.missed > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]
