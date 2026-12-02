# Local Face Recognition Demo

A small, local-first course project that opens directly to a live webcam preview,
enrolls a person through a short guided session, then marks recognized faces
green and unknown faces red.

## Project goal

Given a webcam frame, detect a face, convert the face crop into a compact
feature vector (embedding) using a pretrained CNN, and classify it as one of
the enrolled people or **Unknown**. Enrollment images and model data stay on
this computer.

## Model choice

MobileNet and FaceNet are not direct alternatives. MobileNet is a lightweight
CNN architecture; FaceNet describes a face-recognition model/training approach
that maps faces to embeddings. For this project, a pretrained face embedding
model plus a small classifier is the most suitable route:

1. A face detector finds and crops the face.
2. A pretrained CNN turns each crop into an embedding.
3. A small classifier is trained on embeddings from enrolled people.
4. A confidence/distance threshold rejects unfamiliar faces as **Unknown**.

This demonstrates pretrained-model loading, feature extraction, and training a
classification head without the cost and data needs of fine-tuning the full CNN.
The embedding model itself is not being fine-tuned; explain that distinction in
the report.

## Environment

Use Python 3.12 on Apple Silicon for compatibility with the installed
TensorFlow/model dependencies. Keep the project's virtual environment activated
while running the app.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the webcam app

```bash
source .venv/bin/activate
python app.py
```

1. The camera preview and pretrained models start automatically. OpenCV's
   bundled frontal-face detector locates boxes; KCF trackers follow them.
2. Enter a name and click **Enroll face**. Keep exactly one face visible and
   follow the on-screen prompts: face forward, turn left, turn right, tilt up,
   tilt down. The app captures three samples per pose, at least 1.25 seconds
   apart (15 total), so each prompt gets time to produce distinct examples.
3. The app updates its recognizer automatically and returns to the live preview.
   A match is outlined in green; an unknown or unrecognized face is red.
4. Click **Cancel enrollment** to stop early, or **Close camera** to exit.

The app stores feature vectors and labels in
`data/embeddings_rgb_v2.npz`; it does not save webcam images. The earlier
prototype file `data/embeddings.npz` is left untouched because those embeddings
were generated with the wrong BGR/RGB color order and are not safe to reuse.

Unknown rejection uses cosine distance to each enrolled identity's centroid.
The per-identity radius comes from leave-one-out variation among that identity's
own enrollment samples. This is a starting evaluation method, not a reliable
false-acceptance guarantee; test people who were not enrolled and report that
limitation.

## Architecture and performance

The camera capture loop keeps reading 640x480 frames. OpenCV's bundled Haar
cascade redetects faces periodically, and its native KCF trackers update those
boxes on every frame in between. A separate FaceNet model embeds the current
face crops only for identity updates and enrollment. That avoids running
FaceNet's MTCNN detector and embedding network for every display frame. The
window reports preview FPS, box-tracker FPS, and identity-update rate
separately, so you can see which part is limiting performance.

Pillow's `ImageTk.PhotoImage` is the standard bridge from RGB arrays into a
Tkinter preview. Switching from the earlier raw PPM buffer to Pillow makes the
display conversion more maintainable; it is not the main speed improvement.
The main speed gain comes from running the OpenCV box tracker on each preview
frame and separating it from slower FaceNet identity inference.

See [the architecture diagram](docs/architecture.md) for component and data-flow
views.

The **Settings** tab adjusts Haar cascade scale factor, minimum neighbors, and
minimum face size. Raising minimum neighbors or minimum face size usually
reduces false detections at the cost of missing small or distant faces. The
**People** tab lists saved identities and sample counts, and previews the saved
embedding patterns. The app stores no webcam photos, so these previews are
colored visualizations of numeric features rather than reconstructed pictures.
You can delete one identity or reset all enrollments from that tab.

## Code layout

- `app.py`: small launcher only.
- `src/gui.py`: Tkinter widgets and user actions; widgets are updated on Tk's
  main thread only.
- `src/camera_worker.py`: independent camera, box-tracking, and identity
  threads. It passes one camera frame to tracking and periodically crops faces
  for embeddings.
- `src/face_tracker.py`: periodic Haar-cascade face detection, KCF tracking on
  intervening frames, and stable track IDs.
- `src/face_engine.py`: the `keras-facenet` adapter for cropped-face embeddings;
  it does not run another detector.
- `src/enrollment_store.py`: validated, thread-safe embedding persistence.
- `src/recognizer.py`: classifier head, one-person matcher, and unknown
  rejection.
- `src/vision.py`: drawing tracked face rectangles and green/red labels.
- `src/config.py`: shared paths and settings.

## Suggested course evaluation

For a fair report, collect held-out captures for each enrolled identity and
test with people who were not enrolled. Report known-person accuracy and how
often unknown people are rejected. The live app's threshold is calibrated from
enrollment examples only, so it is a baseline that should be evaluated rather
than treated as a guaranteed false-accept rate.

## Privacy and demo limitations

Use consenting participants. Keep the camera preview visible and provide a
clear stop control. This is a classroom demonstration, not a secure access
control system: a basic webcam recognizer can be fooled by photos or video and
can make mistakes under changes in lighting, pose, or camera quality.

The environment was installed with OpenCV 5.1.0, scikit-learn 1.9.1,
TensorFlow 2.21.0, and `keras-facenet`. The first GUI launch may download model
weights. Recognition cadence depends on CPU/GPU support, face size, lighting,
and camera resolution. Model weights load once per application run.
