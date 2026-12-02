"""Train and apply a lightweight classifier to frozen FaceNet embeddings.

For one enrolled identity, Unknown rejection compares to a centroid. With
multiple identities, logistic regression proposes a name and the same centroid
distance check rejects embeddings that do not fit that person's samples well.
Thresholds calibrated only from enrolled people are a classroom baseline, not
a security guarantee; genuine unknown faces are needed for evaluation.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MIN_SAMPLES_FOR_RECOGNITION


class EmbeddingRecognizer:
    """Classifier for multiple identities with explicit unknown rejection."""

    def __init__(self) -> None:
        self._embeddings = np.empty((0, 0), dtype=np.float32)
        self._names = np.empty((0,), dtype=str)
        self._classifier = None
        self._class_centroids: dict[str, np.ndarray] = {}
        self._class_thresholds: dict[str, float] = {}
        self.ready = False
        self.status = "No enrollment data."

    def fit(self, embeddings: np.ndarray, names: np.ndarray) -> str:
        """Fit only when every identity has enough samples and classes exist.

        A one-person dataset cannot train a multiclass classifier. We report
        that clearly rather than mapping every detected face to that person.
        """
        self._embeddings = np.asarray(embeddings, dtype=np.float32)
        self._names = np.asarray(names, dtype=str)
        self._classifier = None
        self._class_centroids.clear()
        self._class_thresholds.clear()
        self.ready = False

        unique_names, counts = np.unique(self._names, return_counts=True)
        if len(unique_names) == 0:
            self.status = "No enrollment samples yet. Capture samples for at least one person."
            return self.status
        if np.any(counts < MIN_SAMPLES_FOR_RECOGNITION):
            low = [
                f"{name} ({count}/{MIN_SAMPLES_FOR_RECOGNITION})"
                for name, count in zip(unique_names, counts)
                if count < MIN_SAMPLES_FOR_RECOGNITION
            ]
            self.status = "Need more varied samples for: " + ", ".join(low)
            return self.status

        # A multiclass head is appropriate when we have multiple identities.
        # For one enrolled person, logistic regression cannot be trained, so
        # use that person's centroid plus a rejection radius. Crucially, this
        # never forces every detected face to receive the enrolled name.
        if len(unique_names) >= 2:
            self._classifier = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            )
            self._classifier.fit(self._embeddings, self._names)
        self._calibrate_per_identity(unique_names)
        self.ready = True
        model_type = "Classifier ready" if len(unique_names) >= 2 else "Single-person matcher ready"
        self.status = model_type + ". " + ", ".join(
            f"{name}: {count} samples" for name, count in zip(unique_names, counts)
        )
        return self.status

    def _calibrate_per_identity(self, unique_names: np.ndarray) -> None:
        """Set conservative class radii from leave-one-out cosine distances."""
        for name in unique_names:
            rows = self._embeddings[self._names == name]
            normalized = self._normalize(rows)
            centroid = self._normalize(normalized.mean(axis=0, keepdims=True))[0]
            self._class_centroids[str(name)] = centroid

            # For each enrolled sample, compare it with the mean of the other
            # same-person samples. The 95th percentile plus a small margin
            # forms a per-class rejection radius in cosine-distance units.
            loo_distances = []
            for index in range(len(normalized)):
                peers = np.delete(normalized, index, axis=0)
                peer_center = self._normalize(peers.mean(axis=0, keepdims=True))[0]
                loo_distances.append(1.0 - float(np.dot(normalized[index], peer_center)))
            self._class_thresholds[str(name)] = float(
                np.clip(np.quantile(loo_distances, 0.95) + 0.04, 0.08, 0.45)
            )

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize one or more embeddings safely for cosine comparisons."""
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def predict(self, embedding: np.ndarray) -> tuple[str, float, float]:
        """Return (identity or Unknown, confidence, cosine distance).

        The classifier proposes a label. A separate distance-to-that-class
        check can reject the proposal; thus a classifier prediction is never
        displayed as a known identity without passing the rejection rule.
        """
        if not self.ready:
            return "Unknown", 0.0, float("inf")
        vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        normalized = self._normalize(vector)[0]
        if self._classifier is None:
            proposed = next(iter(self._class_centroids))
            confidence = 1.0
        else:
            probabilities = self._classifier.predict_proba(vector)[0]
            class_names = self._classifier.named_steps["logisticregression"].classes_
            index = int(np.argmax(probabilities))
            proposed = str(class_names[index])
            confidence = float(probabilities[index])
        distance = 1.0 - float(np.dot(normalized, self._class_centroids[proposed]))
        if distance > self._class_thresholds[proposed]:
            return "Unknown", confidence, distance
        return proposed, confidence, distance
