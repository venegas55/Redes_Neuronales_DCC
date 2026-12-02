"""Persistent storage for labeled FaceNet embeddings (not webcam images)."""

from __future__ import annotations

from pathlib import Path
import threading

import numpy as np

from src.config import EMBEDDINGS_FILE


class EnrollmentStore:
    """Read and write aligned embedding/identity rows in a compressed NPZ file."""

    def __init__(self, path: Path = EMBEDDINGS_FILE) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._embeddings, self._names = self._load()

    def _load(self) -> tuple[np.ndarray, np.ndarray]:
        """Load stored arrays and reject malformed or mismatched data clearly."""
        if not self.path.exists():
            return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=str)
        try:
            with np.load(self.path, allow_pickle=False) as saved:
                embeddings = np.asarray(saved["embeddings"], dtype=np.float32)
                names = np.asarray(saved["names"], dtype=str)
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"Cannot read enrollment file {self.path}: {exc}") from exc
        if embeddings.ndim != 2 or names.ndim != 1 or len(embeddings) != len(names):
            raise ValueError("Enrollment file must contain aligned 2D embeddings and 1D names.")
        if len(embeddings) and not np.isfinite(embeddings).all():
            raise ValueError("Enrollment file contains non-finite feature values.")
        return embeddings, names

    @property
    def count(self) -> int:
        """Number of enrolled face samples."""
        with self._lock:
            return len(self._names)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return copies so callers cannot mutate the store accidentally."""
        with self._lock:
            return self._embeddings.copy(), self._names.copy()

    def counts_by_name(self) -> dict[str, int]:
        """Return a compact per-person sample count for status messages."""
        _, names = self.snapshot()
        return {str(name): int(np.sum(names == name)) for name in np.unique(names)}

    def samples_by_name(self, name: str) -> np.ndarray:
        """Return copies of one person's saved embedding vectors.

        These are numeric feature vectors rather than source photographs. The
        People tab can use them to show a small visual fingerprint without
        storing or reconstructing webcam images.
        """
        embeddings, names = self.snapshot()
        return embeddings[names == name]

    def delete_person(self, name: str) -> int:
        """Remove all saved samples for ``name`` and persist the remaining data.

        Returns the number of deleted embedding rows. An unknown name is a
        no-op. Saving uses the same temporary-file replacement as ``add`` so
        the enrollment file is not left half-written if the program stops.
        """
        with self._lock:
            keep = self._names != name
            removed = int(np.count_nonzero(~keep))
            if removed == 0:
                return 0
            self._embeddings = self._embeddings[keep]
            self._names = self._names[keep]
            self._persist_locked()
            return removed

    def reset(self) -> int:
        """Delete all saved identities and return the number of removed rows."""
        with self._lock:
            removed = len(self._names)
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            self._names = np.empty((0,), dtype=str)
            self._persist_locked()
            return removed

    def _persist_locked(self) -> None:
        """Atomically write current arrays; caller must hold ``self._lock``."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, embeddings=self._embeddings, names=self._names)
        temporary.replace(self.path)

    def add(self, embedding: np.ndarray, name: str) -> int:
        """Append one embedding and matching name, persist, and return that count."""
        clean_name = name.strip()
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if not clean_name:
            raise ValueError("A non-empty identity name is required.")
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("Embedding must be a non-empty finite vector.")

        with self._lock:
            if self._embeddings.shape[1:] not in {(0,), (vector.size,)}:
                raise ValueError("Embedding size does not match the existing enrollment data.")
            if len(self._names) == 0:
                self._embeddings = vector.reshape(1, -1)
            else:
                self._embeddings = np.vstack([self._embeddings, vector])
            self._names = np.append(self._names, clean_name)
            # Save to a temporary sibling then replace to avoid a half-written file.
            self._persist_locked()
            return int(np.sum(self._names == clean_name))
