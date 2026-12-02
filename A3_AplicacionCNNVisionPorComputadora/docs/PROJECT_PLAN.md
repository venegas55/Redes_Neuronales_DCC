# Project plan: local face recognition

## What we are building

A small desktop/webcam demo that enrolls a handful of consenting people from
multiple images, then labels a live detected face with a name or **Unknown**.
Embeddings and identity labels are stored locally; webcam images are not saved.

## Learning objectives

- Load a pretrained CNN for face representation.
- Detect and preprocess faces consistently.
- Extract fixed-length feature vectors from face images.
- Train and evaluate a lightweight classifier on those features.
- Run the same inference path on live webcam frames.

## Important terminology

- **Detection:** locating a face in an image.
- **Recognition:** deciding whose face it is.
- **Embedding:** numeric feature vector produced by a pretrained network.
- **Classifier head:** a small model trained on embeddings and identity labels.
- **Fine-tuning:** updating pretrained CNN weights. We are not doing this in
  the first version because the small enrollment set is better suited to a
  classifier on frozen features. Do not claim the CNN was fine-tuned.

## Initial model direction

Use OpenCV's bundled frontal-face detector plus KCF box trackers for the live
preview, and FaceNet as the pretrained identity-embedding network. FaceNet is
an embedding approach/model family, while MobileNet is a compact CNN
architecture; MobileNet alone does not recognize identities. Face boxes are
updated on camera frames; FaceNet embeddings run less often for identity and
enrollment.

## Application structure

- `app.py` only starts the UI.
- `src/gui.py` owns Tk widgets and user actions.
- `src/camera_worker.py` reads the webcam and processes frames off the UI thread.
- `src/face_engine.py` adapts FaceNet's embedding API and handles OpenCV BGR to
  model RGB conversion for already-cropped faces.
- `src/enrollment_store.py` validates and persists labeled embeddings.
- `src/recognizer.py` fits a classifier head for multiple identities, or uses a
  one-identity matcher when the question is “me or Unknown.”
- `src/vision.py` draws a box around every detection whether recognition is on
  or off.
- `src/config.py` keeps shared paths and thresholds in one place.

## Recognition behavior

OpenCV's Haar cascade locates faces periodically. KCF trackers follow those
boxes on intervening frames. The resulting boxes feed visualization and
periodic FaceNet embedding extraction. At least three samples per identity are
needed before recognition can start. With one enrolled identity, the app
compares a face embedding with that identity's centroid and can return
**Unknown**. With multiple identities, a scikit-learn logistic-regression head
proposes the identity and a cosine-distance check can reject it as **Unknown**.
The CNN weights stay frozen in either mode.

The rejection radius is estimated from leave-one-out distances within enrolled
samples. This provides a transparent starting point but does not estimate false
acceptance against real unknown people; evaluate with non-enrolled participants
and clearly report this limitation.

## Evaluation

Reserve some captures from each enrolled person for validation. Report
recognition accuracy on known people and false acceptance/rejection behavior on
people not enrolled. Set the **Unknown** threshold from validation examples,
not by guessing from one webcam frame. Keep the limitations clear: this is not
liveness detection or secure authentication.
