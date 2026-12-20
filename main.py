"""
Real-time Face Recognition using OpenCV LBPH.

Run:
    python main.py

Controls:
    Press q to exit.

Instructions:
    Add reference images to known_faces/<person_name>/.
    Example:
      known_faces/Alice/photo1.jpg
      known_faces/Alice/photo2.jpg
      known_faces/Bob/photo1.png

    The script trains an LBPH recognizer from those folders.
"""

from pathlib import Path
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

KNOWN_FACES_DIR = Path("known_faces")
MODEL_DIR = Path("models")
DNN_MODEL_NAME = "face_detection_yunet_2026may.onnx"
DNN_MODEL_PATH = MODEL_DIR / DNN_MODEL_NAME
DNN_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
    "face_detection_yunet_2026may.onnx"
)
CASCADE_NAME = "haarcascade_frontalface_default.xml"
CASCADE_PATH = MODEL_DIR / CASCADE_NAME
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)
FACE_WIDTH = 200
FACE_HEIGHT = 200
CONFIDENCE_THRESHOLD = 85.0
DNN_CONFIDENCE_THRESHOLD = 0.5


def ensure_directories() -> None:
    KNOWN_FACES_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)


def download_dnn_face_detector_if_missing() -> None:
    if DNN_MODEL_PATH.exists() and CASCADE_PATH.exists():
        return

    print(f"Downloading DNN face detector model to {MODEL_DIR}...")
    if not DNN_MODEL_PATH.exists():
        urllib.request.urlretrieve(DNN_MODEL_URL, str(DNN_MODEL_PATH))
    if not CASCADE_PATH.exists():
        urllib.request.urlretrieve(CASCADE_URL, str(CASCADE_PATH))
    print("Downloaded DNN face detector model and cascade.")


def load_dnn_face_detector() -> cv2.FaceDetectorYN:
    detector = cv2.FaceDetectorYN_create(
        str(DNN_MODEL_PATH),
        "",
        (320, 320),
        DNN_CONFIDENCE_THRESHOLD,
    )
    return detector


def detect_face_dnn(frame: np.ndarray, gray_image: np.ndarray, detector: cv2.FaceDetectorYN) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    detector.setInputSize((frame.shape[1], frame.shape[0]))
    _, faces = detector.detect(frame)
    if faces is None or faces.shape[0] == 0:
        return None

    best_index = int(np.argmax(faces[:, 14]))
    x, y, w_box, h_box = [int(v) for v in faces[best_index, 0:4]]
    x = max(0, min(x, frame.shape[1] - 1))
    y = max(0, min(y, frame.shape[0] - 1))
    w_box = max(1, min(w_box, frame.shape[1] - x))
    h_box = max(1, min(h_box, frame.shape[0] - y))

    face_region = gray_image[y : y + h_box, x : x + w_box]
    if face_region.size == 0:
        return None

    return face_region, (x, y, w_box, h_box)


def detect_face(frame: np.ndarray, gray_image: np.ndarray, detector: cv2.FaceDetectorYN) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    result = detect_face_dnn(frame, gray_image, detector)
    if result is not None:
        return result

    # If the DNN detector fails, fall back to Haar cascade from the local models folder.
    cascade_abs_path = str((MODEL_DIR / "haarcascade_frontalface_default.xml").resolve())
    face_cascade = cv2.CascadeClassifier(cascade_abs_path)
    if face_cascade.empty():
        print(f"Warning: Failed to load cascade at {cascade_abs_path}. Falling back to direct DNN only.")
        return None
    faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None

    faces = sorted(faces, key=lambda rect: rect[2] * rect[3], reverse=True)
    x, y, w, h = faces[0]
    return gray_image[y : y + h, x : x + w], (x, y, w, h)


def adjust_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    # Works for grayscale or color images; returns same dtype uint8
    if gamma <= 0:
        return image
    inv_gamma = 1.0 / gamma
    table = (np.arange(256) / 255.0) ** inv_gamma * 255.0
    table = np.clip(table, 0, 255).astype("uint8")
    return cv2.LUT(image, table)


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    """Apply light normalization to a grayscale face crop.

    Uses CLAHE (adaptive histogram equalization) to reduce lighting differences.
    """
    if face_gray is None or face_gray.size == 0:
        return face_gray
    if face_gray.dtype != np.uint8:
        face_gray = cv2.normalize(face_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        face_eq = clahe.apply(face_gray)
    except Exception:
        # Fallback to global equalization if CLAHE is unavailable
        face_eq = cv2.equalizeHist(face_gray)
    return face_eq


def load_training_data(detector: cv2.FaceDetectorYN) -> Tuple[Optional[cv2.face.LBPHFaceRecognizer], Dict[int, str]]:
    ensure_directories()
    faces: List[np.ndarray] = []
    labels: List[int] = []
    label_names: Dict[int, str] = {}
    label_id = 0

    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        label_names[label_id] = person_dir.name
        for image_path in sorted(person_dir.glob("*.*")):
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Warning: Could not read {image_path.name}; skipping.")
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            result = detect_face(image, gray, detector)
            if result is None:
                print(f"Warning: No face found in {image_path.name}; skipping.")
                continue

            face_image, _ = result
            face_image = cv2.resize(face_image, (FACE_WIDTH, FACE_HEIGHT))
            face_image = preprocess_face(face_image)
            # add original normalized face
            faces.append(face_image)
            labels.append(label_id)
            # simple brightness augmentation to improve robustness
            for g in (0.8, 1.2):
                try:
                    aug = adjust_gamma(face_image, g)
                    faces.append(aug)
                    labels.append(label_id)
                except Exception:
                    pass

        label_id += 1

    if not faces:
        return None, {}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels, dtype=np.int32))
    return recognizer, label_names


def draw_label(frame: np.ndarray, name: str, box: Tuple[int, int, int, int]) -> None:
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.rectangle(frame, (x, y + h - 25), (x + w, y + h), (0, 255, 0), cv2.FILLED)
    cv2.putText(
        frame,
        name,
        (x + 6, y + h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
    )


def main() -> None:
    ensure_directories()
    download_dnn_face_detector_if_missing()
    net = load_dnn_face_detector()

    recognizer, label_names = load_training_data(net)
    if recognizer is None or not label_names:
        print("No training data found. Add images under known_faces/<name>/ and rerun.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam. Try a different camera index.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    previous_time = 0.0

    while True:
        success, frame = cap.read()
        if not success:
            print("Warning: Could not read frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = detect_face(frame, gray_frame, net)

        name = "Unknown"
        box = (0, 0, 0, 0)

        if face is not None and recognizer is not None:
            face_image, face_box = face
            face_image = cv2.resize(face_image, (FACE_WIDTH, FACE_HEIGHT))
            face_image = preprocess_face(face_image)
            label, confidence = recognizer.predict(face_image)
            if confidence <= CONFIDENCE_THRESHOLD and label in label_names:
                name = label_names[label]
            box = face_box

        if box[2] > 0 and box[3] > 0:
            draw_label(frame, name, box)

        current_time = time.time()
        fps = 1 / (current_time - previous_time) if previous_time else 0
        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Face Recognition - Press q to Exit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
