
from pathlib import Path

from dip.classifier import classify_image
from database.dip_repository import save_analysis


def analyze_and_save(image_path, inspection_id):
    """
    Classify a solar panel image using the trained SVM
    and save the actual classification result against
    its database inspection record.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Step 1: Run DIP classification
    result = classify_image(image_path)

    # Step 2: Save the actual classifier output
    saved_record = save_analysis(
        inspection_id=inspection_id,
        result=result,
        model_name="SVM"
    )

    return {
        "image": str(image_path),
        "classification": result,
        "database_record": saved_record
    }
