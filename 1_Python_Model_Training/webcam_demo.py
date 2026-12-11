"""I used this for testing before going to unity, irrelevant to final result. 
Live Windows webcam test for the isolated MediaPipe landmark classifier. This is not used for final result """

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from landmark_core import make_landmarker, extract_features_from_rgb, load_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "model.pickle")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (try 0, 1, or 2)")
    args = parser.parse_args()
    model, classes = load_classifier(args.model)
    # DirectShow is selected for Windows camera access; the camera index can be overridden.
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}; try --camera 1 or --camera 2")

    print("Press Q or Escape to quit.")
    try:
        with make_landmarker() as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera frame read failed.")
                    break
                # OpenCV captures BGR; the shared feature extractor expects RGB.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                feature, points = extract_features_from_rgb(rgb, landmarker)
                if feature is None:
                    cv2.putText(frame, "No hand detected", (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 180, 255), 2, cv2.LINE_AA)
                else:
                    # Keep inference inputs identical to training: one row of 42 features.
                    scores = model.predict_proba(feature.reshape(1, -1))[0]
                    best = int(np.argmax(scores))
                    label = str(model.classes_[best])
                    cv2.putText(frame, f"{label}  {scores[best]:.0%}", (20, 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 240, 100), 3, cv2.LINE_AA)
                    for x, y in points:
                        cv2.circle(frame, (x, y), 3, (255, 70, 180), -1)
                cv2.putText(frame, "MediaPipe landmarks | Q to quit", (20, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("ASL landmark webcam test", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        # Release native camera/window resources even if inference or display raises.
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

