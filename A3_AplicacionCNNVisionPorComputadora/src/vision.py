"""Drawing helpers for live face boxes, identity labels, and guided enrollment."""

from __future__ import annotations

import cv2
import numpy as np

from src.face_tracker import TrackedFace


def draw_faces(
    image: np.ndarray,
    faces: list[TrackedFace],
    labels: list[str] | None = None,
    enroll_index: int | None = None,
) -> np.ndarray:
    """Draw a rectangle for every detected face, regardless of recognition.

    OpenCV KCF tracks each rectangle between periodic Haar-cascade detections.
    Green means a recognized enrolled identity, red means Unknown, and amber
    means the current enrollment pose is being captured.
    """
    result = image.copy()
    height, width = result.shape[:2]
    for index, face in enumerate(faces):
        x, y, box_width, box_height = face.box
        x1, y1 = max(0, x), max(0, y)
        x2 = min(width - 1, x + box_width)
        y2 = min(height - 1, y + box_height)
        if x2 <= x1 or y2 <= y1:
            continue

        if enroll_index == index:
            label, color = "Enrollment face", (255, 180, 0)
        elif labels is not None and index < len(labels):
            label = labels[index]
            if label == "Unknown":
                color = (40, 60, 235)
            elif label.startswith("Learning"):
                color = (255, 180, 0)
            else:
                color = (50, 210, 50)
        else:
            label, color = f"Face {index + 1}", (50, 210, 50)

        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            result,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return result
