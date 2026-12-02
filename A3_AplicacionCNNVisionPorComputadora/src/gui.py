"""Minimal Tkinter interface for live preview, guided enrollment, and recognition."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
import colorsys

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.camera_worker import CameraWorker
from src.config import (
    ENROLLMENT_POSES,
    ENROLLMENT_SAMPLE_TARGET,
    FACE_DETECTION_MIN_NEIGHBORS,
    FACE_DETECTION_MIN_SIZE,
    FACE_DETECTION_SCALE_FACTOR,
)
from src.enrollment_store import EnrollmentStore
from src.vision import draw_faces


class FaceRecognitionWindow:
    """Display live camera frames while the worker handles inference separately."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Live Face Recognition Demo")
        self.root.minsize(800, 620)
        self.root.configure(background="#171a21")

        self.store = EnrollmentStore()
        self.worker = CameraWorker(self.store)
        self.name_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Opening webcam and loading FaceNet…")
        self.performance_var = tk.StringVar(value="Preview — fps | Recognition — fps")
        self._last_status = ""
        self.scale_factor_var = tk.DoubleVar(value=FACE_DETECTION_SCALE_FACTOR)
        self.min_neighbors_var = tk.IntVar(value=FACE_DETECTION_MIN_NEIGHBORS)
        self.min_face_size_var = tk.IntVar(value=FACE_DETECTION_MIN_SIZE)
        self._people_photo: ImageTk.PhotoImage | None = None

        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.worker.start()  # Camera capture and model loading start with the app.
        self.root.after(25, self._refresh_preview)

    def _build(self) -> None:
        """Build a preview-first window with only live camera actions."""
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        content = ttk.Frame(notebook, padding=12)
        people_tab = ttk.Frame(notebook, padding=12)
        settings_tab = ttk.Frame(notebook, padding=12)
        notebook.add(content, text="Camera")
        notebook.add(people_tab, text="People")
        notebook.add(settings_tab, text="Settings")

        title = ttk.Label(content, text="Live face preview", font=("Arial", 17, "bold"))
        title.pack(anchor=tk.W, pady=(0, 8))

        self.preview = tk.Label(
            content,
            text="Waiting for webcam…",
            anchor=tk.CENTER,
            background="#20242b",
            foreground="white",
            font=("Arial", 14),
            bd=0,
        )
        self.preview.pack(fill=tk.BOTH, expand=True)

        controls = ttk.LabelFrame(content, text="Enroll a face", padding=10)
        controls.pack(fill=tk.X, pady=(10, 6))
        ttk.Label(controls, text="Name").pack(side=tk.LEFT)
        name_entry = ttk.Entry(controls, textvariable=self.name_var, width=24)
        name_entry.pack(side=tk.LEFT, padx=(8, 10))
        name_entry.bind("<Return>", lambda _event: self.start_enrollment())
        ttk.Button(controls, text="Enroll face", command=self.start_enrollment).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(controls, text="Cancel enrollment", command=self.cancel_enrollment).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(controls, text="Close camera", command=self.close).pack(
            side=tk.RIGHT, padx=4
        )

        self.status_label = ttk.Label(
            content, textvariable=self.status_var, wraplength=800, font=("Arial", 11)
        )
        self.status_label.pack(anchor=tk.W, pady=(5, 2))
        ttk.Label(content, textvariable=self.performance_var).pack(anchor=tk.W)
        ttk.Label(
            content,
            text=(
                f"Guided enrollment captures {ENROLLMENT_SAMPLE_TARGET} samples across: "
                + "; ".join(ENROLLMENT_POSES)
                + ". Keep only one face in view and follow each prompt. Green means a "
                "match; red means unknown/not enrolled. This demo has no liveness check."
            ),
            wraplength=800,
        ).pack(anchor=tk.W, pady=(8, 0))
        self._build_people_tab(people_tab)
        self._build_settings_tab(settings_tab)

    def _build_people_tab(self, parent: ttk.Frame) -> None:
        """Build a list of saved identities and an embedding-sample preview."""
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        ttk.Label(parent, text="Enrolled people", font=("Arial", 16, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        body = ttk.Frame(parent)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        self.people_tree = ttk.Treeview(
            body, columns=("samples",), show="headings", selectmode="browse", height=12
        )
        self.people_tree.heading("samples", text="Samples")
        self.people_tree.column("samples", width=100, anchor=tk.CENTER)
        self.people_tree.grid(row=0, column=0, sticky="nsew")
        self.people_tree.bind("<<TreeviewSelect>>", self._show_person_samples)
        scroll = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.people_tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.people_tree.configure(yscrollcommand=scroll.set)

        preview_frame = ttk.LabelFrame(body, text="Saved sample fingerprint", padding=10)
        preview_frame.grid(row=0, column=2, sticky="nsew", padx=(12, 0))
        self.people_preview = ttk.Label(
            preview_frame,
            text="Select a person to preview their saved samples.",
            anchor=tk.CENTER,
            justify=tk.CENTER,
        )
        self.people_preview.pack(fill=tk.BOTH, expand=True)
        ttk.Label(
            parent,
            text="Sample previews visualize saved face embeddings; original webcam photos are not stored.",
            wraplength=750,
        ).grid(row=2, column=0, sticky="w", pady=(8, 0))
        actions = ttk.Frame(parent)
        actions.grid(row=3, column=0, sticky="w", pady=(10, 0))
        ttk.Button(actions, text="Delete selected person", command=self.delete_person).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(actions, text="Reset all enrollments", command=self.reset_people).pack(
            side=tk.LEFT
        )
        self._refresh_people()

    def _build_settings_tab(self, parent: ttk.Frame) -> None:
        """Build adjustable Haar cascade sensitivity controls and explanations."""
        ttk.Label(parent, text="Face detector", font=("Arial", 16, "bold")).pack(
            anchor=tk.W, pady=(0, 10)
        )
        ttk.Label(
            parent,
            text=(
                "These controls affect the periodic face detector. Lower detection "
                "sensitivity or increase the minimum face size if it mistakes "
                "clothing folds or background patterns for faces. Changes apply live."
            ),
            wraplength=700,
        ).pack(anchor=tk.W, pady=(0, 12))
        controls = ttk.Frame(parent)
        controls.pack(anchor=tk.W, fill=tk.X)
        self._add_scale_setting(
            controls, 0, "Scale factor", self.scale_factor_var, 1.03, 1.30, 0.01,
            "Lower values scan more image scales and can find smaller faces, but may increase false detections and CPU use.",
        )
        self._add_scale_setting(
            controls, 1, "Minimum neighbors", self.min_neighbors_var, 2, 12, 1,
            "Higher values require more overlapping detector results before accepting a face. Increase this to reject clothing folds.",
        )
        self._add_scale_setting(
            controls, 2, "Minimum face size (pixels)", self.min_face_size_var, 24, 120, 4,
            "Faces smaller than this width/height are ignored. Increase it if distant texture is being detected as a face.",
        )
        ttk.Button(parent, text="Apply settings", command=self.apply_detector_settings).pack(
            anchor=tk.W, pady=(16, 0)
        )
        ttk.Label(
            parent,
            text="Tip: try Minimum neighbors = 7 or 8 first. Use the lowest scale factor only when smaller faces are being missed.",
            wraplength=700,
        ).pack(anchor=tk.W, pady=(12, 0))

    @staticmethod
    def _add_scale_setting(
        parent: ttk.Frame,
        row: int,
        title: str,
        variable: tk.Variable,
        start: float,
        stop: float,
        resolution: float,
        explanation: str,
    ) -> None:
        """Add one labeled slider and its plain-language parameter note."""
        group = ttk.LabelFrame(parent, text=title, padding=8)
        group.pack(fill=tk.X, pady=5)
        ttk.Scale(group, from_=start, to=stop, variable=variable).pack(fill=tk.X)
        ttk.Label(group, text=explanation, wraplength=690).pack(anchor=tk.W, pady=(4, 0))

    def apply_detector_settings(self) -> None:
        """Send validated sensitivity values to the camera tracking worker."""
        scale_factor = float(self.scale_factor_var.get())
        min_neighbors = int(round(float(self.min_neighbors_var.get())))
        min_face_size = int(round(float(self.min_face_size_var.get())))
        self.worker.update_detector_settings(
            scale_factor, min_neighbors, min_face_size
        )
        self.status_var.set(
            f"Detector settings applied: scale {scale_factor:.2f}, "
            f"neighbors {min_neighbors}, minimum size {min_face_size}px."
        )

    def _refresh_people(self, select_name: str | None = None) -> None:
        """Refresh the enrolled identity rows after any store mutation."""
        current = select_name
        if current is None:
            selection = self.people_tree.selection()
            current = selection[0] if selection else None
        self.people_tree.delete(*self.people_tree.get_children())
        for name, count in sorted(self.store.counts_by_name().items()):
            self.people_tree.insert("", tk.END, iid=name, values=(count,))
        if current and self.people_tree.exists(current):
            self.people_tree.selection_set(current)
            self.people_tree.focus(current)
            self._show_person_samples()
        else:
            self.people_preview.configure(
                image="", text="Select a person to preview their saved samples."
            )
            self.people_preview.image = None
            self._people_photo = None

    def _show_person_samples(self, _event: object | None = None) -> None:
        """Render a colored fingerprint from the selected person's embeddings.

        An embedding is a 512-value feature vector, not a photograph. For an
        interpretable UI preview, each vector is normalized into a small heat
        strip whose colors show relative feature values. This avoids suggesting
        that private source photos were saved when only numeric features exist.
        """
        selection = self.people_tree.selection()
        if not selection:
            return
        name = selection[0]
        samples = self.store.samples_by_name(name)
        if not len(samples):
            return
        tile_width, tile_height = 256, 24
        canvas = np.full((min(len(samples), 10) * (tile_height + 5), tile_width, 3), 245, dtype=np.uint8)
        for row_index, embedding in enumerate(samples[:10]):
            values = np.asarray(embedding, dtype=np.float32)
            low, high = float(values.min()), float(values.max())
            normalized = (values - low) / max(high - low, 1e-8)
            bins = np.array_split(normalized, tile_width)
            column_values = np.array([float(chunk.mean()) for chunk in bins])
            y1 = row_index * (tile_height + 5)
            for x, value in enumerate(column_values):
                red, green, blue = colorsys.hsv_to_rgb((1.0 - float(value)) * 0.68, 0.8, 0.92)
                canvas[y1:y1 + tile_height, x] = (int(red * 255), int(green * 255), int(blue * 255))
        self._people_photo = ImageTk.PhotoImage(Image.fromarray(canvas))
        self.people_preview.configure(
            image=self._people_photo,
            text=f"{name}: {len(samples)} saved embeddings\nColor strips show feature-vector patterns, not face photos.",
            compound=tk.TOP,
        )
        self.people_preview.image = self._people_photo

    def delete_person(self) -> None:
        """Confirm and delete all embeddings belonging to one selected person."""
        selection = self.people_tree.selection()
        if not selection:
            messagebox.showinfo("Select a person", "Choose an enrolled person first.")
            return
        name = selection[0]
        if not messagebox.askyesno(
            "Delete enrollment", f"Delete all saved samples for {name}?"
        ):
            return
        self.store.delete_person(name)
        status = self.worker.refresh_recognizer()
        self._refresh_people()
        self.status_var.set(status)

    def reset_people(self) -> None:
        """Confirm and remove every saved identity and embedding sample."""
        if not self.store.count:
            messagebox.showinfo("No enrollments", "There are no saved samples to reset.")
            return
        if not messagebox.askyesno(
            "Reset all enrollments",
            "Delete every enrolled person's saved embeddings? This cannot be undone.",
        ):
            return
        self.store.reset()
        status = self.worker.refresh_recognizer()
        self._refresh_people()
        self.status_var.set(status)

    def start_enrollment(self) -> None:
        """Run a finite enrollment session while keeping the live preview visible."""
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Name required", "Enter a name before enrolling.")
            return
        if not self.worker.running:
            messagebox.showinfo("Camera unavailable", "The webcam is not running.")
            return
        self.worker.enroll(name)
        self.status_var.set(f"Enrolling {name}: {ENROLLMENT_POSES[0]}.")

    def cancel_enrollment(self) -> None:
        """Stop capture while retaining samples already saved."""
        self.worker.cancel_enrollment()

    def _refresh_preview(self) -> None:
        """Paint the newest camera frame at display rate with cached face boxes."""
        state = self.worker.snapshot()
        if state.frame is not None:
            labels = [state.labels.get(face.track_id, "Unknown") for face in state.faces]
            preview = draw_faces(state.frame, list(state.faces), labels)
            rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            rgb = self._fit_to_window(rgb, 1100, 650)
            # Pillow's ImageTk adapter is the standard Tk bridge for RGB arrays.
            # Conversion happens only for display and is cheap compared with ML.
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.preview.configure(image=photo, text="")
            self.preview.image = photo  # Keep a reference for Tcl/Tk's photo object.

        if state.status and state.status != self._last_status:
            self.status_var.set(state.status)
            self._last_status = state.status
        self.performance_var.set(
            f"Preview: {state.preview_fps:.0f} fps  |  Face tracking: {state.tracking_fps:.1f} fps  |  Identity: {state.identity_fps:.1f} updates/s"
        )
        self.root.after(33, self._refresh_preview)

    @staticmethod
    def _fit_to_window(rgb: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
        """Downscale without changing the source aspect ratio."""
        height, width = rgb.shape[:2]
        scale = min(max_width / width, max_height / height, 1.0)
        if scale < 1.0:
            return cv2.resize(
                rgb,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return rgb

    def close(self) -> None:
        """Stop both background loops, release the webcam, and close the UI."""
        self.worker.stop()
        self.root.destroy()


def run() -> None:
    """Start the preview-first application."""
    root = tk.Tk()
    FaceRecognitionWindow(root)
    root.mainloop()
