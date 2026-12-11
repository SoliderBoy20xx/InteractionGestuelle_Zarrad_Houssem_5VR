"""Extract static ASL hand landmarks from Kaggle folders and train a Random Forest."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from landmark_core import make_landmarker, extract_features_from_rgb, train_random_forest, save_classifier

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing one subfolder per label")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "model.pickle")
    parser.add_argument("--per-class", type=int, default=250, help="Random image cap per class (default: 250)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-controls", action="store_true", help="Include del/nothing/space folders if present")
    args = parser.parse_args()

    # Require the expected folder-per-label layout before doing expensive image processing.
    root = args.data.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    # By default, omit motion letters and non-letter control classes.
    skip = set() if args.include_controls else {"j", "z", "del", "nothing", "space"}
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower() not in skip)
    if not class_dirs:
        raise RuntimeError(f"No class subfolders found in {root}")

    rng = np.random.default_rng(args.seed)
    # Accumulate only images where MediaPipe finds a hand; labels come from folder names.
    data: list[np.ndarray] = []
    labels: list[str] = []
    with make_landmarker() as landmarker:
        for class_dir in class_dirs:
            paths = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            # Optional reproducible cap keeps class sampling comparable and bounds runtime.
            if args.per_class > 0 and len(paths) > args.per_class:
                indices = np.sort(rng.choice(len(paths), args.per_class, replace=False))
                paths = [paths[int(i)] for i in indices]
            detected = 0
            for path in paths:
                try:
                    # Respect EXIF rotation and normalize input color order before detection.
                    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                    rgb = np.asarray(image)
                    feature, _ = extract_features_from_rgb(rgb, landmarker)
                    if feature is None:
                        continue
                    data.append(feature)
                    labels.append(class_dir.name)
                    detected += 1
                except Exception as exc:
                    print(f"Skipped {path.name}: {exc}")
            print(f"{class_dir.name}: detected {detected}/{len(paths)} hands")

    X = np.asarray(data, dtype=np.float32)
    y = np.asarray(labels, dtype=str)
    if len(X) < 10:
        raise RuntimeError(f"Only {len(X)} hands were detected; cannot train a useful classifier.")
    # Stratified splitting needs multiple examples per label; remove underrepresented labels.
    classes, counts = np.unique(y, return_counts=True)
    keep = {c for c, n in zip(classes, counts) if n >= 2}
    mask = np.asarray([label in keep for label in y])
    X, y = X[mask], y[mask]
    if len(keep) < 2:
        raise RuntimeError("Need at least two classes with two or more detected hands each.")

    # Keep a held-out portion of each remaining class for a basic evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=args.seed, stratify=y
    )
    model = train_random_forest(X_train, y_train)
    prediction = model.predict(X_test)
    print(f"Held-out dataset split accuracy: {accuracy_score(y_test, prediction):.1%}")
    print(classification_report(y_test, prediction, zero_division=0))
    # This output is a Python pickle. Run export_unity_forest.py separately for Unity.
    save_classifier(args.output, model, sorted(keep))
    print("Saved classifier:", args.output.resolve())
    print("IMPORTANT: this split may share signers/backgrounds; test the four phone images separately.")


if __name__ == "__main__":
    main()

