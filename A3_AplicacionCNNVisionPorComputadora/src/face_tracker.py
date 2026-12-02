"""Fast face-box tracking using OpenCV's bundled cascade and KCF tracker.

The Haar cascade periodically reacquires frontal faces. OpenCV's native KCF
trackers update each existing face rectangle on every camera frame between
detector passes. This keeps box motion separate from the slower FaceNet
identity model and avoids running neural recognition for every preview frame.

The cascade is for face *detection*, not identity. Its boxes are handed to the
KCF trackers, while FaceNet embeddings are computed elsewhere for recognition.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np

from src.config import (
    FACE_DETECTION_INTERVAL_SECONDS,
    FACE_DETECTION_MIN_NEIGHBORS,
    FACE_DETECTION_MIN_SIZE,
    FACE_DETECTION_SCALE_FACTOR,
    TRACK_LOST_GRACE_SECONDS,
)


@dataclass(frozen=True)
class TrackedFace:
    """One tracked face rectangle in camera-frame pixel coordinates.

    Args:
        track_id: App-local identifier retained while the face is tracked.
        box: Integer ``(x, y, width, height)`` rectangle in the current frame.
    """

    track_id: int
    box: tuple[int, int, int, int]


@dataclass
class _Track:
    """Mutable OpenCV tracker state stored internally by ``OpenCVFaceTracker``."""

    tracker: Any
    box: tuple[int, int, int, int]
    last_seen_time: float
    last_detector_match_time: float


class OpenCVFaceTracker:
    """Re-detect faces periodically and follow each box on every frame."""

    def __init__(
        self,
        scale_factor: float = FACE_DETECTION_SCALE_FACTOR,
        min_neighbors: int = FACE_DETECTION_MIN_NEIGHBORS,
        min_face_size: int = FACE_DETECTION_MIN_SIZE,
    ) -> None:
        """Load OpenCV's bundled frontal-face cascade and initialize track IDs."""
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        if self._detector.empty():
            raise RuntimeError(f"Could not load OpenCV face cascade: {cascade_path}")
        self._tracks: dict[int, _Track] = {}
        self.scale_factor = max(1.01, float(scale_factor))
        self.min_neighbors = max(1, int(min_neighbors))
        self.min_face_size = max(20, int(min_face_size))
        self._next_track_id = 1
        self._last_detection_time = 0.0

    def update(self, frame: np.ndarray) -> tuple[TrackedFace, ...]:
        """Update trackers on one BGR frame and occasionally reacquire faces.

        Args:
            frame: Current OpenCV BGR camera frame. The same 640x480 frame used
                by the UI must be passed each time so the returned box
                coordinates remain aligned with the preview.

        Returns:
            Current track boxes, each with a stable ID suitable for carrying
            an identity label between the slower FaceNet embedding updates.
        """
        now = time.monotonic()
        self._advance_trackers(frame, now)

        if now - self._last_detection_time >= FACE_DETECTION_INTERVAL_SECONDS:
            self._reacquire_faces(frame, now)
            self._last_detection_time = now

        self._remove_expired_tracks(now)
        return tuple(
            TrackedFace(track_id=track_id, box=track.box)
            for track_id, track in sorted(self._tracks.items())
        )

    def _advance_trackers(self, frame: np.ndarray, now: float) -> None:
        """Run each KCF tracker's native update against the current frame."""
        height, width = frame.shape[:2]
        expired: list[int] = []
        for track_id, track in self._tracks.items():
            success, raw_box = track.tracker.update(frame)
            if not success:
                if now - track.last_seen_time > TRACK_LOST_GRACE_SECONDS:
                    expired.append(track_id)
                continue
            x, y, box_width, box_height = (int(round(value)) for value in raw_box)
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            box_width = max(1, min(box_width, width - x))
            box_height = max(1, min(box_height, height - y))
            track.box = (x, y, box_width, box_height)
            track.last_seen_time = now
        for track_id in expired:
            self._tracks.pop(track_id, None)

    def _reacquire_faces(self, frame: np.ndarray, now: float) -> None:
        """Run the bundled Haar detector and refresh/create corresponding KCF tracks."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self._detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_size, self.min_face_size),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        existing = list(self._tracks.items())
        candidates = [
            (_intersection_over_union(tuple(map(int, box)), track.box), index, track_id)
            for index, box in enumerate(detections)
            for track_id, track in existing
        ]

        detection_to_track: dict[int, int] = {}
        used_tracks: set[int] = set()
        for overlap, detection_index, track_id in sorted(candidates, reverse=True):
            if overlap >= 0.12 and detection_index not in detection_to_track and track_id not in used_tracks:
                detection_to_track[detection_index] = track_id
                used_tracks.add(track_id)

        matched_track_ids: set[int] = set()
        for detection_index, raw_box in enumerate(detections):
            box = tuple(int(value) for value in raw_box)
            track_id = detection_to_track.get(detection_index)
            if track_id is None:
                track_id = self._next_track_id
                self._next_track_id += 1
            matched_track_ids.add(track_id)
            self._tracks[track_id] = _Track(
                tracker=self._new_kcf_tracker(frame, box),
                box=box,
                last_seen_time=now,
                last_detector_match_time=now,
            )
        # If the detector repeatedly fails to reacquire a KCF region, the box
        # may have drifted onto clothing or another background texture. Give a
        # moved/turned face a few detector intervals to return before removing.
        for track_id, track in list(self._tracks.items()):
            if track_id not in matched_track_ids and now - track.last_detector_match_time > 1.1:
                self._tracks.pop(track_id, None)

    @staticmethod
    def _new_kcf_tracker(frame: np.ndarray, box: tuple[int, int, int, int]) -> Any:
        """Create a KCF tracker initialized to a detected face rectangle."""
        tracker = cv2.TrackerKCF_create()
        # OpenCV 5.1's Python binding expects an integer (x, y, width, height)
        # tuple for Tracker.init; float tuples fail overload resolution.
        tracker.init(frame, tuple(int(value) for value in box))
        return tracker

    def _remove_expired_tracks(self, now: float) -> None:
        """Forget boxes that have not been confirmed by the detector for too long."""
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if now - track.last_seen_time > TRACK_LOST_GRACE_SECONDS
        ]
        for track_id in expired:
            self._tracks.pop(track_id, None)


def _intersection_over_union(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    """Measure overlap between a new detector box and an existing KCF box."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0
