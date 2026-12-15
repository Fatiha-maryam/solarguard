
import os
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "processed" / "pv_panel_classification"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8
EPOCHS = 20

MODEL_PATH = MODEL_DIR / "pv_multiclass_mobilenetv2.keras"
BEST_MODEL_PATH = MODEL_DIR / "pv_multiclass_mobilenetv2_best.keras"
CLASS_NAMES_PATH = MODEL_DIR / "pv_multiclass_class_names.json"
RESULTS_PATH = MODEL_DIR / "pv_multiclass_results.json"


# ============================================================
# 2. REPRODUCIBILITY AND CPU CONFIGURATION
# ============================================================

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

print("\nSOLARGUARD - SIX-CLASS PV PANEL CLASSIFICATION")
print("=" * 60)

print("TensorFlow:", tf.__version__)
print("Training device: CPU")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)


# ============================================================
# 3. VERIFY DATASET
# ============================================================

for directory in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory missing: {directory}")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_dataset.class_names
num_classes = len(class_names)

if num_classes != 6:
    raise ValueError(f"Expected 6 classes, found {num_classes}")

if val_dataset.class_names != class_names:
    raise ValueError("Training and validation class mappings differ.")

if test_dataset.class_names != class_names:
    raise ValueError("Training and test class mappings differ.")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\nClasses:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")

# Keep dataset loading memory-efficient.
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(1)
val_dataset = val_dataset.prefetch(1)
test_dataset = test_dataset.prefetch(1)


# ============================================================
# 4. BUILD MOBILENETV2 TRANSFER LEARNING MODEL
# ============================================================

print("\nLoading pretrained MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained feature extractor initially.
base_model.trainable = False

inputs = layers.Input(shape=(160, 160, 3))

# MobileNetV2 preprocessing.
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(inputs)
# Extract visual features.
x = base_model(x, training=False)

# Classification head.
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.30)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 5. TRAINING CALLBACKS
# ============================================================

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]


# ============================================================
# 6. TRAIN CLASSIFICATION HEAD
# ============================================================

print("\nStarting model training...")
print("=" * 60)

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)


# ============================================================
# 7. LOAD BEST MODEL AND EVALUATE TEST SET
# ============================================================

print("\nLoading best checkpoint...")

best_model = tf.keras.models.load_model(BEST_MODEL_PATH)

print("\nEvaluating on independent test dataset...")

test_loss, test_accuracy = best_model.evaluate(
    test_dataset,
    verbose=1
)

print("\nTEST RESULTS")
print("=" * 60)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy (%): {test_accuracy * 100:.2f}%")


# ============================================================
# 8. SAVE MODEL AND CLASS LABELS
# ============================================================

best_model.save(MODEL_PATH)

with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=4)

results = {
    "model": "MobileNetV2",
    "tensorflow_version": tf.__version__,
    "image_size": list(IMAGE_SIZE),
    "batch_size": BATCH_SIZE,
    "epochs_requested": EPOCHS,
    "epochs_completed": len(history.history["loss"]),
    "classes": class_names,
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "test_accuracy_percentage": float(test_accuracy * 100)
}

with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nSAVED FILES")
print("=" * 60)
print("Best checkpoint:", BEST_MODEL_PATH)
print("Final model:", MODEL_PATH)
print("Class labels:", CLASS_NAMES_PATH)
print("Results:", RESULTS_PATH)

print("\nPV MULTICLASS TRAINING COMPLETED!")
