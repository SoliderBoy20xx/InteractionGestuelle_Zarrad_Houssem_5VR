"""Evaluate a trained landmark classifier on labeled phone photos i took"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from landmark_core import make_landmarker, extract_features_from_rgb, load_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=Path(__file__).parent.parent / "data" / "real_camera_test")
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "model.pickle")
    args = parser.parse_args()
    # The class names are stored as metadata; the estimator itself supplies prediction labels.
    model, classes = load_classifier(args.model)
    paths = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise FileNotFoundError(f"No labeled photos in {args.photos}")

    correct = 0
    with make_landmarker() as landmarker:
        for path in paths:
            # The filename stem is the expected label (for example, C.jpg -> C).
            expected = path.stem.upper()
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            feature, _ = extract_features_from_rgb(np.asarray(image), landmarker)
            if feature is None:
                # No prediction is possible without a detected hand; this image remains
                # included in the final denominator, so treat the printed ratio as a smoke test.
                print(f"{expected}: NO HAND DETECTED")
                continue
            # predict_proba scores every trained class; show the three highest scores.
            probabilities = model.predict_proba(feature.reshape(1, -1))[0]
            order = np.argsort(probabilities)[::-1][:3]
            guesses = ", ".join(f"{model.classes_[i]} {probabilities[i]:.1%}" for i in order)
            prediction = str(model.classes_[order[0]])
            correct += int(prediction.upper() == expected)
            print(f"{expected}: {guesses}")
    print(f"Photo smoke test: {correct}/{len(paths)} correct (one photo per label; not a reliable accuracy estimate).")


if __name__ == "__main__":
    main()

