from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from PIL import Image

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@dataclass
class DetectedFace:
    image: Image.Image
    bbox: tuple
    confidence: float


def detect_faces(frame: np.ndarray, padding: float = 0.2) -> List[DetectedFace]:
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detections = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    faces = []
    for (x, y, fw, fh) in detections:
        pad_x = int(fw * padding)
        pad_y = int(fh * padding)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + fw + pad_x)
        y2 = min(h, y + fh + pad_y)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crop = rgb[y1:y2, x1:x2]
        pil_crop = Image.fromarray(crop).convert("RGB")
        faces.append(DetectedFace(image=pil_crop, bbox=(x1, y1, x2, y2), confidence=1.0))

    return faces


def draw_results(frame: np.ndarray, faces: List[DetectedFace], ages: List[float]) -> np.ndarray:
    out = frame.copy()
    for face, age in zip(faces, ages):
        x1, y1, x2, y2 = face.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 100), 2)
        label = f"Age: {age:.0f}"
        cv2.putText(out, label, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 100), 2)
    return out
