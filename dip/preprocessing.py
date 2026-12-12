
import cv2
import numpy as np


def load_image(image_path):
    """
    Load a solar cell image in grayscale.
    """
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    return image


def convert_grayscale(image):
    """
    Convert a color image to grayscale if necessary.
    ELPV images are already grayscale.
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    return image.copy()


def remove_noise(image):
    """
    Apply Gaussian blur to reduce image noise.
    """
    return cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )


def histogram_equalization(image):
    """
    Apply global histogram equalization.
    """
    return cv2.equalizeHist(image)


def apply_clahe(image):
    """
    Apply Contrast Limited Adaptive Histogram
    Equalization.
    """
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image)


def preprocess_image(image):
    """
    Apply the preprocessing pipeline.

    Returns all intermediate results.
    """

    grayscale = convert_grayscale(image)

    denoised = remove_noise(grayscale)

    equalized = histogram_equalization(
        denoised
    )

    enhanced = apply_clahe(
        denoised
    )

    return {
        "grayscale": grayscale,
        "denoised": denoised,
        "equalized": equalized,
        "clahe": enhanced
    }
