"""Capture, face-box tracking, and identity work on independent threads.

Three loops have distinct jobs:

1. ``_capture_loop`` continuously refreshes one small frame buffer.
2. ``_tracking_loop`` updates OpenCV KCF trackers on the newest frame and
   periodically refreshes them with the bundled Haar face detector. It skips
   stale frames rather than queuing them.
3. ``_identity_loop`` runs the slower FaceNet embedding CNN periodically on
   tracked face crops, then attaches the resulting identity label to a
   stable app track ID.

The UI reads one atomic ``CameraState`` snapshot and paints it at display rate.
Heavy model calls never happen in the UI thread or block camera acquisition.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import (
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    ENROLLMENT_SAMPLE_INTERVAL_SECONDS,
    ENROLLMENT_POSES,
    ENROLLMENT_SAMPLE_TARGET,
    ENROLLMENT_SAMPLES_PER_POSE,
    IDENTITY_INTERVAL_SECONDS,
)
from src.enrollment_store import EnrollmentStore
from src.face_engine import FaceEngine
from src.face_tracker import OpenCVFaceTracker, TrackedFace
from src.recognizer import EmbeddingRecognizer


@dataclass(frozen=True)
class CameraState:
    """One consistent snapshot for the UI's preview draw.

    ``frame`` is the newest BGR camera image. ``faces`` are the most recent
    OpenCV-tracked boxes. Each item has a stable ``track_id``; the
    ``labels`` mapping associates those IDs with recognized names or Unknown.
    """

    frame: np.ndarray | None
    faces: tuple[TrackedFace, ...]
    labels: dict[int, str]
    status: str
    preview_fps: float
    tracking_fps: float
    identity_fps: float


class CameraWorker:
    """Manage one webcam stream, a fast tracker, and a slower identity model."""

    def __init__(self, store: EnrollmentStore) -> None:
        self.store = store
        self.stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._tracking_thread: threading.Thread | None = None
        self._identity_thread: threading.Thread | None = None
        self._lock = threading.RLock()

        self._latest_frame: np.ndarray | None = None
        self._tracked_frame: np.ndarray | None = None
        self._frame_version = 0
        self._tracked_frame_version = -1
        self._identity_frame_version = -1
        self._faces: tuple[TrackedFace, ...] = ()
        self._labels: dict[int, str] = {}
        self._recognizer: EmbeddingRecognizer | None = None
        self._status = "Starting camera and loading face models…"
        self._preview_fps = 0.0
        self._tracking_fps = 0.0
        self._identity_fps = 0.0
        self._last_tracking_completed = 0.0
        self._last_identity_completed = 0.0
        self._pending_tracker_config: tuple[float, int, int] | None = None

        self._enrollment_name: str | None = None
        self._enrollment_pose_index = 0
        self._enrollment_pose_samples = 0
        self._enrollment_samples = 0
        self._last_enrollment_sample_time = 0.0

        # Refit the small identity model from persisted embeddings on launch.
        # This is quick and lets the live preview recognize previously enrolled
        # people as soon as the FaceNet embedder finishes loading.
        saved_embeddings, saved_names = store.snapshot()
        if len(saved_names):
            recognizer = EmbeddingRecognizer()
            recognizer.fit(saved_embeddings, saved_names)
            if recognizer.ready:
                self._recognizer = recognizer
                self._status = "Loading camera. " + recognizer.status

    @property
    def running(self) -> bool:
        """Whether webcam capture is currently active."""
        return bool(self._capture_thread and self._capture_thread.is_alive())

    def start(self) -> None:
        """Start the three workers once; model objects load on their own threads."""
        if self.running:
            return
        self.stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="camera-capture", daemon=True
        )
        self._tracking_thread = threading.Thread(
            target=self._tracking_loop, name="face-box-tracker", daemon=True
        )
        self._identity_thread = threading.Thread(
            target=self._identity_loop, name="face-identity", daemon=True
        )
        self._capture_thread.start()
        self._tracking_thread.start()
        self._identity_thread.start()

    def update_detector_settings(
        self, scale_factor: float, min_neighbors: int, min_face_size: int
    ) -> None:
        """Request detector changes from the tracking thread safely.

        OpenCV tracker objects are owned by ``_tracking_loop``, so the GUI
        submits plain configuration values and lets that loop rebuild its
        tracker between frame updates.
        """
        with self._lock:
            self._pending_tracker_config = (scale_factor, min_neighbors, min_face_size)

    def refresh_recognizer(self) -> str:
        """Refit identity recognition from the current persistent sample store."""
        return self._train_from_store()

    def stop(self) -> None:
        """Signal all loops to stop, then wait briefly for native resources to close."""
        self.stop_event.set()
        for thread in (
            self._capture_thread,
            self._tracking_thread,
            self._identity_thread,
        ):
            if thread and thread.is_alive():
                thread.join(timeout=2.0)
        with self._lock:
            self._status = "Camera stopped."

    def snapshot(self) -> CameraState:
        """Return a copied image plus matching cached faces, labels, and rates."""
        with self._lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            return CameraState(
                frame=frame,
                faces=self._faces,
                labels=self._labels.copy(),
                status=self._status,
                preview_fps=self._preview_fps,
                tracking_fps=self._tracking_fps,
                identity_fps=self._identity_fps,
            )

    def enroll(self, name: str) -> None:
        """Start the guided front/left/right/up/down enrollment sequence."""
        clean_name = name.strip()
        with self._lock:
            self._enrollment_name = clean_name
            self._enrollment_pose_index = 0
            self._enrollment_pose_samples = 0
            self._enrollment_samples = 0
            self._last_enrollment_sample_time = 0.0
            pose = ENROLLMENT_POSES[0]
            self._status = f"Enrolling {clean_name}: {pose}. Keep one face in view."
            self._labels = {
                face.track_id: "Learning 0/" + str(ENROLLMENT_SAMPLE_TARGET)
                for face in self._faces
            }

    def cancel_enrollment(self) -> None:
        """Stop the guided sequence; already saved enrollment vectors remain."""
        with self._lock:
            self._enrollment_name = None
        status = self._train_from_store()
        with self._lock:
            self._status = "Enrollment stopped. Previously captured samples were saved. " + status

    @staticmethod
    def _open_camera(camera_index: int) -> cv2.VideoCapture:
        """Open the webcam using the preferred backend for the current OS."""
        if sys.platform == "darwin":
            return cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if sys.platform.startswith("win"):
            camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if camera.isOpened():
                return camera
            camera.release()
        return cv2.VideoCapture(camera_index)

    def _capture_loop(self) -> None:
        """Read, mirror, resize, and publish frames without doing ML inference."""
        camera = self._open_camera(CAMERA_INDEX)
        if not camera.isOpened():
            camera.release()
            with self._lock:
                self._status = "Could not open webcam. Check camera connection and OS permissions."
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        started = time.monotonic()
        frame_count = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                frame = cv2.flip(frame, 1)
                frame = self._resize_width(frame, CAMERA_WIDTH)
                frame_count += 1
                elapsed = time.monotonic() - started
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    started = time.monotonic()
                else:
                    fps = self._preview_fps
                with self._lock:
                    self._latest_frame = frame
                    self._frame_version += 1
                    self._preview_fps = fps
        finally:
            camera.release()

    def _tracking_loop(self) -> None:
        """Update KCF face boxes on newest frames with periodic cascade refresh."""
        tracker: OpenCVFaceTracker | None = None
        try:
            tracker = OpenCVFaceTracker()
            with self._lock:
                self._status = "OpenCV face detector and KCF box trackers ready. Loading identity model…"

            while not self.stop_event.is_set():
                started = time.monotonic()
                with self._lock:
                    pending_config = self._pending_tracker_config
                    self._pending_tracker_config = None
                    frame = self._latest_frame.copy() if self._latest_frame is not None else None
                    version = self._frame_version
                if pending_config is not None:
                    tracker = OpenCVFaceTracker(*pending_config)
                if frame is None:
                    self.stop_event.wait(0.005)
                    continue

                faces = tracker.update(frame)
                completed = time.monotonic()
                with self._lock:
                    if version <= self._tracked_frame_version:
                        continue
                    self._faces = faces
                    self._tracked_frame = frame
                    self._tracked_frame_version = version
                    if self._last_tracking_completed:
                        self._tracking_fps = 1.0 / max(
                            completed - self._last_tracking_completed, 1e-6
                        )
                    else:
                        self._tracking_fps = 1.0 / max(completed - started, 1e-6)
                    self._last_tracking_completed = completed
                    live_ids = {face.track_id for face in faces}
                    self._labels = {
                        track_id: label
                        for track_id, label in self._labels.items()
                        if track_id in live_ids
                    }
                    # A newly created track must never inherit a previous
                    # label. It remains red/Unknown until its own embedding is
                    # classified by the identity worker.
                    for face in faces:
                        self._labels.setdefault(face.track_id, "Unknown")
        except Exception as exc:
            with self._lock:
                self._status = f"Face tracker error: {exc}"
        finally:
            # OpenCV's CascadeClassifier and Tracker objects are released by
            # Python when the worker exits; they do not expose a close method.
            tracker = None

    def _identity_loop(self) -> None:
        """Embed cropped faces at a slower cadence and update labels/samples."""
        try:
            embedder = FaceEngine()
            with self._lock:
                self._status = (
                    self._recognizer.status
                    if self._recognizer is not None
                    else "Ready. Enter a name and click Enroll face."
                )
        except Exception as exc:
            with self._lock:
                self._status = f"Could not load FaceNet identity model: {exc}"
            return

        while not self.stop_event.is_set():
            started = time.monotonic()
            with self._lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None
                tracked_frame = self._tracked_frame.copy() if self._tracked_frame is not None else None
                faces = self._faces
                version = self._tracked_frame_version
                enrollment_name = self._enrollment_name
            if (
                frame is None
                or version < 0
                or version == self._identity_frame_version
            ):
                self.stop_event.wait(0.01)
                continue

            if enrollment_name and len(faces) != 1:
                with self._lock:
                    self._status = "Enrollment: keep exactly one face in view."
                    self._labels = {face.track_id: "Unknown" for face in faces}
                    self._identity_frame_version = version
                self.stop_event.wait(0.1)
                continue

            # Avoid collecting nearly identical embeddings back-to-back. The
            # same cadence is used for recognition; enrollment spaces samples
            # farther apart so each held pose contributes distinct captures.
            now = time.monotonic()
            with self._lock:
                last_sample_time = self._last_enrollment_sample_time
            if (
                enrollment_name
                and now - last_sample_time < ENROLLMENT_SAMPLE_INTERVAL_SECONDS
            ):
                self.stop_event.wait(0.05)
                continue

            # The tracked frame is saved with the same version as these boxes,
            # so the crop is not shifted by camera motion while FaceNet runs.
            if tracked_frame is None:
                continue
            frame = tracked_frame
            crops = [FaceEngine.crop_bgr_frame(frame, face.box) for face in faces]
            valid = [
                (face, crop)
                for face, crop in zip(faces, crops)
                if crop.size and crop.shape[0] >= 32 and crop.shape[1] >= 32
            ]
            if not valid:
                with self._lock:
                    self._labels = {face.track_id: "Unknown" for face in faces}
                    self._identity_frame_version = version
                self.stop_event.wait(0.1)
                continue

            embeddings = embedder.embed_crops([crop for _face, crop in valid])
            identity_status = self._apply_embeddings(
                [(face, embedding) for (face, _crop), embedding in zip(valid, embeddings)],
                enrollment_name,
            )
            completed = time.monotonic()
            with self._lock:
                self._identity_frame_version = version
                if self._last_identity_completed:
                    self._identity_fps = 1.0 / max(
                        completed - self._last_identity_completed, 1e-6
                    )
                else:
                    self._identity_fps = 1.0 / max(completed - started, 1e-6)
                self._last_identity_completed = completed
                if identity_status:
                    self._status = identity_status

            # Model embedding calls may already exceed this interval on CPU.
            # The event wait is skipped in that case rather than queuing frames.
            spent = time.monotonic() - started
            self.stop_event.wait(max(0.0, IDENTITY_INTERVAL_SECONDS - spent))

    def _apply_embeddings(
        self,
        face_embeddings: list[tuple[TrackedFace, np.ndarray]],
        enrollment_name: str | None,
    ) -> str | None:
        """Recognize faces or save one embedding for the current guided pose.

        This is the only method that changes the enrollment file. It receives
        one list of face-track/embedding pairs generated from the latest matched
        frame and reuses them for either identity prediction or enrollment.
        """
        if enrollment_name:
            if len(face_embeddings) != 1:
                return "Enrollment: keep exactly one face in view."
            face, embedding = face_embeddings[0]
            self.store.add(embedding, enrollment_name)
            with self._lock:
                self._last_enrollment_sample_time = time.monotonic()
                self._enrollment_pose_samples += 1
                self._enrollment_samples += 1
                pose_sample = self._enrollment_pose_samples
                pose_index = self._enrollment_pose_index
                total = self._enrollment_samples

                if pose_sample >= ENROLLMENT_SAMPLES_PER_POSE:
                    self._enrollment_pose_samples = 0
                    self._enrollment_pose_index += 1
                    if self._enrollment_pose_index >= len(ENROLLMENT_POSES):
                        self._enrollment_name = None
                        complete = True
                    else:
                        complete = False
                else:
                    complete = False
                pose_index = min(self._enrollment_pose_index, len(ENROLLMENT_POSES) - 1)
                next_pose = ENROLLMENT_POSES[pose_index]
                self._labels = {
                    face.track_id: f"Learning {total}/{ENROLLMENT_SAMPLE_TARGET}"
                }

            if complete:
                recognizer_status = self._train_from_store()
                return f"Enrollment complete. {recognizer_status}"
            return (
                f"{next_pose} — sample {self._enrollment_pose_samples}/"
                f"{ENROLLMENT_SAMPLES_PER_POSE} for this pose."
            )

        with self._lock:
            recognizer = self._recognizer
        labels: dict[int, str] = {}
        for face, embedding in face_embeddings:
            if recognizer is not None and recognizer.ready:
                labels[face.track_id] = recognizer.predict(embedding)[0]
            else:
                labels[face.track_id] = "Unknown"
        with self._lock:
            self._labels = labels
        return None

    def _train_from_store(self) -> str:
        """Refit the small recognition model after all guided poses are captured."""
        embeddings, names = self.store.snapshot()
        recognizer = EmbeddingRecognizer()
        status = recognizer.fit(embeddings, names)
        with self._lock:
            self._recognizer = recognizer
            self._labels.clear()
        return status

    @staticmethod
    def _resize_width(frame: np.ndarray, max_width: int) -> np.ndarray:
        """Resize a camera frame to a fixed maximum width, preserving aspect ratio."""
        height, width = frame.shape[:2]
        if width <= max_width:
            return frame
        scale = max_width / width
        return cv2.resize(
            frame,
            (max_width, int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
