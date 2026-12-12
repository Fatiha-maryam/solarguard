
import cv2
import numpy as np

from dip.preprocessing import remove_noise, apply_clahe


def otsu_segmentation(image):
    """
    Identify dark regions using Otsu thresholding.
    """
    threshold_value, mask = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return mask, threshold_value


def adaptive_segmentation(image):
    """
    Identify locally dark regions using adaptive thresholding.
    """
    mask = cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5
    )

    return mask


def blackhat_segmentation(image):
    """
    Highlight dark structures against their local surroundings.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (15, 15)
    )

    blackhat = cv2.morphologyEx(
        image,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    _, mask = cv2.threshold(
        blackhat,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return blackhat, mask


def clean_mask(mask):
    """
    Remove some small isolated noise using morphological opening.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )


def detect_horizontal_structures(mask):
    """
    Detect long horizontal structures such as solar-cell busbars.
    """

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (35, 1)
    )

    horizontal_lines = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    # Expand detected lines vertically
    removal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 13)
    )

    horizontal_lines = cv2.dilate(
        horizontal_lines,
        removal_kernel,
        iterations=1
    )

    return horizontal_lines


def suppress_unwanted_regions(mask, border=8):
    """
    Remove horizontal structures and outer image boundaries.
    """

    horizontal_lines = detect_horizontal_structures(mask)

    # Remove detected horizontal structures
    result = cv2.bitwise_and(
        mask,
        cv2.bitwise_not(horizontal_lines)
    )

    # Exclude outer image borders
    height, width = result.shape

    roi = np.zeros_like(result)

    roi[
        border:height-border,
        border:width-border
    ] = 255

    result = cv2.bitwise_and(
        result,
        roi
    )

    # Remove small isolated noise
    result = clean_mask(result)

    return result, horizontal_lines

def find_candidate_regions(mask, min_area=5, max_area=2000):
    """
    Find connected candidate regions and measure their pixel areas.

    These are image-processing candidates, not confirmed defects.
    """
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if min_area <= area <= max_area:

            x, y, w, h = cv2.boundingRect(contour)

            candidates.append({
                "area_px": float(area),
                "x": x,
                "y": y,
                "width": w,
                "height": h
            })

    return candidates


def segment_image(image):

    denoised = remove_noise(image)

    enhanced = apply_clahe(denoised)

    # Black-hat transformation
    blackhat, blackhat_mask = blackhat_segmentation(
        enhanced
    )

    # Remove unwanted horizontal structures and borders
    cleaned_mask, horizontal_lines = suppress_unwanted_regions(
        blackhat_mask
    )

    candidates = find_candidate_regions(
        cleaned_mask,
        min_area=5,
        max_area=2000
    )

    return {
        "enhanced": enhanced,
        "blackhat": blackhat,
        "blackhat_mask": blackhat_mask,
        "horizontal_lines": horizontal_lines,
        "cleaned_mask": cleaned_mask,
        "candidates": candidates
    }
