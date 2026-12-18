
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import joblib

from skimage.feature import hog, local_binary_pattern

from dip.preprocessing import (
    load_image,
    remove_noise,
    apply_clahe
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "svm.joblib"

FEATURE_COLUMNS_PATH = (
    ROOT / "data" / "processed" /
    "classification" / "feature_columns.json"
)

METADATA_COLUMNS = {
    "image",
    "defect_probability",
    "module_type",
    "actual_label"
}


def extract_features(image_path):
    """
    Extract exactly the same 8116 features
    used during original SVM training.
    """

    # Load and preprocess
    image = load_image(image_path)

    denoised = remove_noise(image)
    enhanced = apply_clahe(denoised)

    resized = cv2.resize(
        enhanced,
        (128, 128)
    )

    # HOG features
    hog_features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    # LBP features
    radius = 1
    points = 8 * radius

    lbp = local_binary_pattern(
        resized,
        points,
        radius,
        method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, points + 3),
        range=(0, points + 2),
        density=True
    )

    # Intensity entropy
    histogram, _ = np.histogram(
        resized,
        bins=256,
        range=(0, 256)
    )

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    # Intensity statistics
    intensity_features = {
        "mean_intensity": np.mean(resized),
        "std_intensity": np.std(resized),
        "median_intensity": np.median(resized),
        "min_intensity": np.min(resized),
        "max_intensity": np.max(resized),
        "intensity_entropy": entropy
    }

    # Combine features using the same names
    features = {}

    for i, value in enumerate(hog_features):
        features[f"hog_{i}"] = value

    for i, value in enumerate(lbp_hist):
        features[f"lbp_{i}"] = value

    features.update(intensity_features)

    return features

def load_classifier():
    """
    Load the original trained SVM model
    and its feature column names.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(
            f"Feature columns not found: "
            f"{FEATURE_COLUMNS_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(FEATURE_COLUMNS_PATH, "r") as file:
        feature_columns = json.load(file)

    if len(feature_columns) != 8116:
        raise ValueError(
            f"Expected 8116 feature columns, "
            f"got {len(feature_columns)}"
        )

    return model, feature_columns

def classify_image(image_path):
    """
    Classify one solar-cell image.

    Returns:
        prediction
        label
        decision_score
        feature_count
    """

    image_path = Path(image_path)

    # Extract features
    features = extract_features(image_path)

    # Load trained model and feature order
    model, feature_columns = load_classifier()

    # Arrange features in exactly the training order
    feature_vector = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    if feature_vector.shape[1] != 8116:
        raise ValueError(
            f"Expected 8116 features, "
            f"got {feature_vector.shape[1]}"
        )

    if feature_vector.isnull().any().any():
        raise ValueError(
            "Extracted features contain missing values."
        )

    # Predict
    prediction = int(model.predict(feature_vector)[0])

    # SVM decision score, not a probability
    decision_score = float(
        model.decision_function(feature_vector)[0]
    )

    label = (
        "Defective" if prediction == 1
        else "Healthy"
    )

    return {
        "image": str(image_path),
        "prediction": prediction,
        "label": label,
        "decision_score": decision_score,
        "feature_count": feature_vector.shape[1]
    }
