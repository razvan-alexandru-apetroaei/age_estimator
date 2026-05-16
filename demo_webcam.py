"""
Real-time age estimation from webcam.
Usage: python demo_webcam.py --weights weights/best_model.pth
"""
import argparse
import sys
from collections import deque

import cv2

sys.path.insert(0, "src")
from detector import detect_faces, draw_results
from predictor import AgePredictor

SMOOTH_WINDOW = 10  # average over last N frames


def main(args):
    predictor = AgePredictor(args.weights)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open camera.")
        return

    age_buffer = deque(maxlen=SMOOTH_WINDOW)
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_faces(frame)
        if faces:
            predictions = predictor.predict_faces(faces)
            raw_ages = [p[0] for p in predictions]
            age_buffer.append(raw_ages[0])
            smoothed_age = sum(age_buffer) / len(age_buffer)
            frame = draw_results(frame, faces[:1], [smoothed_age])

        cv2.imshow("Age Estimator — press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/best_model.pth")
    parser.add_argument("--camera", type=int, default=0)
    main(parser.parse_args())
