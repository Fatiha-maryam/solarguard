
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = PROJECT_ROOT / "data" / "processed" / "pv_panel_classification" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "pv_multiclass_mobilenetv2.keras"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "pv_multiclass_class_names.json"

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

print("\nSOLARGUARD - MULTICLASS MODEL EVALUATION")
print("=" * 60)

# Load class names
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if test_dataset.class_names != class_names:
    raise ValueError("Test dataset class mapping does not match saved labels.")

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Actual labels
y_true = np.concatenate([
    labels.numpy() for _, labels in test_dataset
])

# Predicted labels
predictions = model.predict(test_dataset, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("\nOVERALL METRICS")
print("=" * 60)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(report)

print("\nCONFUSION MATRIX")
print("=" * 60)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

print(matrix)

# Save evaluation results
results = {
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "classification_report": classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix": matrix.tolist(),
    "class_names": class_names
}

output_path = PROJECT_ROOT / "models" / "pv_multiclass_evaluation.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nEvaluation saved to:", output_path)
print("\nEVALUATION COMPLETED!")
