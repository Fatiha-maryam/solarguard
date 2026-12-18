
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "pv_multiclass_mobilenetv2.keras"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "pv_multiclass_class_names.json"
TEST_DIR = PROJECT_ROOT / "data" / "processed" / "pv_panel_classification" / "test"

IMAGE_SIZE = (160, 160)

# Load class names and trained model
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

model = tf.keras.models.load_model(MODEL_PATH)

# Automatically select one test image
image_paths = sorted(
    path for path in TEST_DIR.rglob("*")
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not image_paths:
    raise FileNotFoundError("No test images found.")

image_path = image_paths[0]

# Load and preprocess image
image = tf.keras.utils.load_img(
    image_path,
    target_size=IMAGE_SIZE
)

image_array = tf.keras.utils.img_to_array(image)
image_array = np.expand_dims(image_array, axis=0)

# Predict
probabilities = model.predict(image_array, verbose=0)[0]

predicted_index = int(np.argmax(probabilities))
predicted_class = class_names[predicted_index]
confidence = float(probabilities[predicted_index]) * 100

print("\nSOLARGUARD - SINGLE IMAGE PREDICTION")
print("=" * 55)
print("Image:", image_path.name)
print("Actual class:", image_path.parent.name)
print("Predicted class:", predicted_class)
print(f"Confidence: {confidence:.2f}%")

print("\nAll class probabilities:")
for name, probability in zip(class_names, probabilities):
    print(f"{name:22s}: {probability * 100:.2f}%")

print("\nSINGLE IMAGE PREDICTION COMPLETED!")
