"""Identity embedding extraction using the project's pretrained FaceNet CNN.

Live face boxes come from ``OpenCVFaceTracker``. This adapter uses FaceNet's
embedding network on already-cropped face regions at a slower cadence. Avoiding
FaceNet's bundled MTCNN detector here prevents a second face-detection pass.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
from keras_facenet import FaceNet


class FaceEngine:
    """Load the pretrained FaceNet model once and embed RGB face crops."""

    def __init__(self) -> None:
        """Initialize model weights in the background identity worker."""
        self._model = FaceNet()
        self._lock = threading.Lock()

    def embed_crops(self, rgb_crops: list[np.ndarray]) -> np.ndarray:
        """Convert face crops into the numeric vectors used for recognition.

        Args:
            rgb_crops: Face-region images in RGB channel order. The caller uses
                the tracked OpenCV rectangle to crop each face.

        Returns:
            A float32 array shaped ``(number_of_faces, embedding_dimensions)``.
            Rows follow the same order as the input crops.
        """
        if not rgb_crops:
            return np.empty((0, 0), dtype=np.float32)
        with self._lock:
            # This is the API provided by keras-facenet; it resizes crops to the
            # model's required input size, normalizes pixels, and calls predict.
            embeddings = self._model.embeddings(rgb_crops)
        return np.asarray(embeddings, dtype=np.float32)

    @staticmethod
    def crop_bgr_frame(
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        margin_ratio: float = 0.18,
    ) -> np.ndarray:
        """Crop a face with padding and return RGB pixels for FaceNet.

        Args:
            frame: Full OpenCV camera image in BGR order.
            box: Face rectangle as ``(x, y, width, height)`` pixels.
            margin_ratio: Padding added on each side as a fraction of the face
                width/height. A little context helps match FaceNet's training
                crops and keeps the jaw/forehead from being cut off.

        Returns:
            A non-empty RGB crop, or an empty array when the box is outside the
            image. It is not resized here; ``keras-facenet.embeddings`` handles
            the model's fixed input dimensions.
        """
        image_height, image_width = frame.shape[:2]
        x, y, width, height = box
        pad_x = int(width * margin_ratio)
        pad_y = int(height * margin_ratio)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image_width, x + width + pad_x)
        y2 = min(image_height, y + height + pad_y)
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 0, 3), dtype=np.uint8)
        bgr_crop = frame[y1:y2, x1:x2]
        return cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
