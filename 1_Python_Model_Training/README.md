# ASL guide inspired landmark attempt

This isolated Python project trains an ASL alphabet landmark classifier from the existing Kaggle image dataset. No webcam is needed for training. It uses MediaPipe Hand Landmarker to detect one hand and the guide-inspired 21-point x/y representation, normalized to a fixed hand-relative scale, then trains a Random Forest.

## Start here

1. Open `asl_landmark_training.ipynb` in Jupyter.
2. Select the Python environment that already has MediaPipe, NumPy, Pillow, scikit-learn, and OpenCV installed (or install `requirements.txt`).
3. Run the notebook from top to bottom. The dataset path is set to the cached Kaggle folder; edit `DATA_DIR` if yours is elsewhere.
4. Review the per-class detection counts and held-out Kaggle image report.

Only Kaggle images are used in this experiment. J and Z are excluded because they depend on movement. `model.pickle` is a Python artifact and cannot be dropped into Unity directly; `export_unity_forest.py` creates the C#-compatible model file used by the Android prototype.

The original GitHub guide captures webcam samples and its `data` folder is empty; this attempt replaces capture with the labeled Kaggle images while preserving its landmark-classification approach. The dataset is referenced in place and is not duplicated here.
