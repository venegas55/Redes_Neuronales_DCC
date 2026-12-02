# Live webcam architecture and code guide

The camera preview, face-box tracking, and identity recognition use different amounts of work. OpenCV capture publishes small frames continuously. KCF trackers follow detected face boxes on each new frame. FaceNet runs less often to compute identity embeddings. The Tk UI paints the latest camera image and box state without waiting for FaceNet.

## Component diagram

```mermaid
flowchart LR
    Cam[Mac webcam<br/>640 x 480] --> Capture[Capture thread<br/>OpenCV]
    Capture --> Frame[(Latest frame buffer)]
    Frame --> Tracker[Tracking thread<br/>Haar detector + KCF]
    Tracker --> FaceTracks[Face boxes<br/>stable track IDs]
    Frame --> Identity[Identity thread<br/>FaceNet crops every ~0.75 s]
    FaceTracks --> Crop[Crop each current face]
    Frame --> Crop
    Crop --> Identity
    Identity --> Embeddings[512-value face embeddings]
    Embeddings --> Enrollment{Enrollment active?}
    Enrollment -->|yes| Store[(Local labeled embeddings)]
    Store --> Fit[Fit matcher or classifier head]
    Embeddings --> Recognizer[Recognize or Unknown]
    Fit --> Recognizer
    FaceTracks --> State[(Latest boxes + labels)]
    Recognizer --> State
    Frame --> UI[Tkinter Notebook + Pillow<br/>Camera / People / Settings]
    State --> UI
    UI --> Display[Green known<br/>Red unknown<br/>Amber enrollment]
```

## Frame and identity flow

```mermaid
sequenceDiagram
    participant Camera as Capture thread
    participant Buffer as Latest-frame buffer
    participant Track as OpenCV box tracker
    participant Identity as FaceNet identity worker
    participant Data as EnrollmentStore / recognizer
    participant UI as Tkinter UI

    loop Camera rate
        Camera->>Buffer: Replace image with newest frame
        Track->>Buffer: Read newest frame (skip stale frames)
        Track->>Track: Update each KCF face box
        opt Detector refresh interval
            Track->>Track: Haar cascade reacquires faces
        end
        Track->>UI: Publish current boxes and stable IDs
        UI->>Buffer: Read newest image
        UI->>UI: Draw cached boxes and identity labels
    end

    loop Identity interval, target about 0.75 s
        Identity->>Buffer: Read newest frame and matching face tracks
        Identity->>Identity: Crop faces; run FaceNet embeddings only
        alt During guided enrollment
        Identity->>Identity: Wait at least 1.25 s between saved samples
            Identity->>Data: Save labeled embedding for current pose
            Data->>Data: After 3 samples for each of 5 poses, fit model
        else Normal preview
            Identity->>Data: Predict enrolled name or reject as Unknown
        end
        Identity->>UI: Update label for each stable face ID
    end
```

## Why the earlier boxes lagged

The earlier design used the FaceNet convenience call `FaceNet.extract()` for face detection and identity embeddings together. It ran that work periodically and drew the resulting boxes on a later camera image. When the user moved during inference, the box belonged to an older position. Increasing the UI's 20–30 ms redraw rate would not fix that stale position; it would only repaint the same old box more often.

The current design assigns these jobs separately:

1. **Capture** reads and mirrors frames, resizes to at most 640 pixels wide, and replaces one shared frame buffer. There is no frame queue to accumulate lag.
2. **Track** updates OpenCV KCF trackers on each newest frame. A bundled Haar cascade periodically reacquires frontal faces and corrects tracker drift.
3. **Identify** gets the latest tracked face crops and runs only the FaceNet embedding network about every 0.75 seconds. It does not run MTCNN a second time.
4. **Display** asks for the newest camera image about 30 times per second, overlays the latest tracked boxes/labels, converts the RGB array through Pillow's `ImageTk.PhotoImage`, and updates the Tk label.

The app reports actual preview FPS, tracker FPS, and identity-update rate. These are measurements on your Mac, not guaranteed target values. Boxes can still drift if KCF loses the face or the Haar detector cannot reacquire a turned face; the tracker gives unmatched boxes a short reacquisition grace period before dropping them.

## Why hand-tracking demos look faster

Hand demos commonly use highly optimized landmark models and track a small set of points. Face identity adds a separate CNN that maps a crop into an embedding. This app uses a lightweight OpenCV tracker for the moving rectangle and reserves FaceNet for identity. This separates visual follow behavior from the more expensive identity decision.

Pillow's `ImageTk.PhotoImage` is the standard Tk bridge for RGB arrays. It is clearer than constructing raw PPM buffers and can reduce display-conversion overhead, but it does not accelerate neural inference. The tracker/identity split is the main performance change.

## Guided enrollment sequence

The UI prompts the user through five poses:

1. Face forward.
2. Turn slightly to the user's left.
3. Turn slightly to the user's right.
4. Tilt the chin slightly up.
5. Tilt the chin slightly down.

The identity worker saves three embeddings while each prompt is active, with at least 1.25 seconds between saved samples: 15 samples per completed enrollment. Only embeddings and the typed name are saved; webcam images are discarded. Prompts are time-based rather than pose-validated, so move slowly and hold the requested position until the prompt advances. The app does not calculate head pose or confirm that a prompted pose was actually reached.

## Module map and contracts

- `app.py` calls `src.gui.run()` and contains no model or camera logic.
- `src/gui.py` owns the Camera, People, and Settings tabs. The Settings controls tune detector sensitivity; the People view shows names, sample counts, and a numeric-feature visualization (the webcam photos are not stored), with delete-one and reset-all actions. It asks `CameraWorker.snapshot()` for a copied frame plus matching boxes/labels, then draws and displays that state. The People tab reads grouped embeddings and invokes delete/reset on `EnrollmentStore`; the Settings tab sends detector values to the worker. It never runs FaceNet on Tk's UI thread.
- `src/camera_worker.py` coordinates capture, box tracking, identity, enrollment, and classifier refresh. The capture, tracking, and identity loops exchange state under one lock; they never call Tk. Enrollment samples are spaced apart to reduce near-duplicate embeddings, while recognition uses the shorter identity cadence.
- `src/face_tracker.py` periodically uses OpenCV's bundled `haarcascade_frontalface_default.xml` to reacquire faces. It creates one KCF tracker per detection and calls `tracker.update(frame)` for each new camera image. Intersection-over-union associates refreshed detections with stable IDs; missed detector matches expire after a grace window. Scale factor, minimum neighbors, and minimum face size are adjustable in Settings. The Settings tab controls cascade scale factor, minimum neighbors, and minimum face size.
- `src/face_engine.py` wraps `keras_facenet.FaceNet.embeddings(images)`. The argument is a list of RGB face crops; the result is a float array shaped `(number_of_faces, embedding_dimensions)`. `crop_bgr_frame()` pads an OpenCV BGR box and converts it to RGB.
- `src/enrollment_store.py` writes aligned embeddings and names atomically to `data/embeddings_rgb_v2.npz`, and supports per-person deletion and full reset. It groups samples by identity and supports deleting one person or clearing the full store.
- `src/recognizer.py` trains logistic regression on embeddings when there are multiple identities. With one identity, it uses a cosine-distance matcher, since a multiclass classifier cannot learn one class. Both can reject a prediction as Unknown.
- `src/vision.py` draws boxes. Green labels are accepted identities; red labels are Unknown; amber labels show enrollment.
- `src/config.py` contains camera size, detector timing, pose prompts, and sample counts.

## Model roles and limits

The Haar cascade finds frontal face boxes; KCF follows those boxes between detector passes. Neither recognizes a person. FaceNet turns each cropped face into an embedding. The sklearn classifier or one-person matcher maps that vector to an enrolled identity. The FaceNet CNN is frozen: the trainable part is the small classifier head when multiple identities are enrolled.

The distance-based Unknown threshold is a starting point estimated from within-person samples. It is not a liveness detector and is not secure access control. Evaluate false acceptance using participants who were not enrolled.
