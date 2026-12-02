"""Shared paths and small, centrally documented application settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Versioned so embeddings produced by the earlier BGR/RGB-bugged prototype are
# left intact and never silently mixed with correctly generated embeddings.
EMBEDDINGS_FILE = DATA_DIR / "embeddings_rgb_v2.npz"

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
IDENTITY_INTERVAL_SECONDS = 0.75
ENROLLMENT_SAMPLE_INTERVAL_SECONDS = 1.25
FACE_DETECTION_INTERVAL_SECONDS = 0.45
FACE_DETECTION_SCALE_FACTOR = 1.10
FACE_DETECTION_MIN_NEIGHBORS = 5
FACE_DETECTION_MIN_SIZE = 36
TRACK_LOST_GRACE_SECONDS = 1.5
ENROLLMENT_SAMPLES_PER_POSE = 3
ENROLLMENT_POSES = (
    "Face forward",
    "Turn your head slightly to your left",
    "Turn your head slightly to your right",
    "Tilt your chin slightly up",
    "Tilt your chin slightly down",
)
ENROLLMENT_SAMPLE_TARGET = len(ENROLLMENT_POSES) * ENROLLMENT_SAMPLES_PER_POSE
MIN_SAMPLES_FOR_RECOGNITION = 3

# FaceNet embeddings from this package are 512-dimensional. We infer the size
# from the model at runtime; this constant is used only for documentation/UI.
EMBEDDING_SIZE = 512
