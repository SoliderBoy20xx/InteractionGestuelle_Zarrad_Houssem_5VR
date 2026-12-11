"""Shared MediaPipe landmark extraction and classifier helpers for the isolated demo."""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import RandomForestClassifier

MODEL_ASSET = Path(__file__).parent / "assets" / "hand_landmarker.task"
SHARED_MODEL_ASSET = Path(__file__).parent.parent / "data" / "pretrained" / "hand_landmarker.task"


def ensure_landmarker_model() -> Path:
    """Download Google's public task bundle once if it is not already present."""
    MODEL_ASSET.parent.mkdir(parents=True, exist_ok=True)
    # Reuse the shared copy when available, so this project can run offline afterward.
    if not MODEL_ASSET.exists() and SHARED_MODEL_ASSET.exists():
        import shutil

        shutil.copy2(SHARED_MODEL_ASSET, MODEL_ASSET)
    if not MODEL_ASSET.exists():
        # Fetch the required MediaPipe task bundle only when neither local copy exists.
        url = (
            "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/"
            "resolve/main/hand_landmarker.task"
        )
        import urllib.request

        print("Downloading MediaPipe Hand Landmarker model…")
        urllib.request.urlretrieve(url, MODEL_ASSET)
    return MODEL_ASSET


def make_landmarker(model_path: Path | None = None):
    model_path = model_path or ensure_landmarker_model()
    # IMAGE mode is for independent photos/frames; this demo asks MediaPipe for one hand.
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_features_from_rgb(rgb: np.ndarray, landmarker) -> tuple[np.ndarray | None, list[tuple[int, int]]]:
    """Return a fixed 42-value hand feature and pixel points, or None if no hand is found.

    This follows the referenced project's 21 normalized x/y landmarks and
    min-coordinate normalization, while enforcing a single-hand fixed shape.
    """
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return None, []

    # Use x/y from MediaPipe's 21 ordered points. Subtract the minimum coordinates,
    # then divide both axes by the larger hand span to make translation/size less important.
    points = result.hand_landmarks[0]
    xs = np.asarray([p.x for p in points], dtype=np.float32)
    ys = np.asarray([p.y for p in points], dtype=np.float32)
    x0, y0 = float(xs.min()), float(ys.min())
    scale = max(float(xs.max() - x0), float(ys.max() - y0), 1e-6)
    # Flatten the 21 (x, y) pairs in landmark order: the model always receives 42 values.
    features = np.stack(((xs - x0) / scale, (ys - y0) / scale), axis=1).reshape(-1)
    # Pixel coordinates are only for drawing overlays; they are not model inputs.
    height, width = rgb.shape[:2]
    pixels = [(int(p.x * width), int(p.y * height)) for p in points]
    return features.astype(np.float32), pixels


def train_random_forest(features: np.ndarray, labels: np.ndarray) -> RandomForestClassifier:
    # A forest averages many trees; class balancing and a two-example leaf reduce
    # dominance by frequent labels and overly specific leaves, respectively.
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features, labels)
    return model


def save_classifier(path: Path, model, class_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        # Pickle preserves the scikit-learn object, but only Python can load it directly.
        # Load pickle files only when trusted; use export_unity_forest.py for Unity instead.
        pickle.dump({"model": model, "classes": class_names, "feature_count": 42}, f)


def load_classifier(path: Path):
    # Pickle is Python-specific and must come from a trusted source.
    with path.open("rb") as f:
        payload = pickle.load(f)
    # Guard against feeding this runtime a model trained with a different feature shape.
    if payload.get("feature_count") != 42:
        raise ValueError("This demo expects a classifier trained on 42 hand landmark values.")
    return payload["model"], list(payload["classes"])

