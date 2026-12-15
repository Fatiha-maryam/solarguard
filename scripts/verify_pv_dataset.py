from pathlib import Path
from PIL import Image

root = Path("data/processed/pv_panel_classification")

print("\nSOLARGUARD DATASET VERIFICATION")
print("=" * 45)

total = 0

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()}")

    for class_dir in sorted((root / split).iterdir()):
        if class_dir.is_dir():
            images = list(class_dir.glob("*.jpg"))
            total += len(images)
            print(f"{class_dir.name:22} {len(images):4} images")

sample = next((root / "train").glob("*/*.jpg"))

with Image.open(sample) as image:
    print("\nSample image dimensions:", image.size)

print("Total processed images:", total)
