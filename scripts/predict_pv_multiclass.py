
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "pv_multiclass_mobilenetv2.keras"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "pv_multiclass_class_names.json"

IMAGE_SIZE = (160, 160)


def predict_image(image_path: Path) -> dict:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    model = tf.keras.models.load_model(MODEL_PATH)

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))

    return {
        "success": True,
        "image_name": image_path.name,
        "predicted_class": class_names[predicted_index],
        "confidence": round(float(probabilities[predicted_index]) * 100, 2),
        "probabilities": {
            name: round(float(probability) * 100, 2)
            for name, probability in zip(class_names, probabilities)
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="SolarGuard six-class PV panel image prediction"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    try:
        result = predict_image(Path(args.image))
        print(json.dumps(result))

    except Exception as error:
        print(
            json.dumps({
                "success": False,
                "error": str(error)
            })
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
