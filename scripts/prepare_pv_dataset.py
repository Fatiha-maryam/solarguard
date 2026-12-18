
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps
import json

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pv-panel-defect-dataset"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "pv_panel_classification"

IMAGE_SIZE = (224, 224)

SPLITS = ["train", "val", "test"]

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mpo"
}

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(source_path, destination_path):
    """
    Convert image to RGB, preserve aspect ratio,
    and pad it to 224 x 224.
    """

    with Image.open(source_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")

        img.thumbnail(IMAGE_SIZE, Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", IMAGE_SIZE, (0, 0, 0))

        x = (IMAGE_SIZE[0] - img.width) // 2
        y = (IMAGE_SIZE[1] - img.height) // 2

        canvas.paste(img, (x, y))

        destination_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        canvas.save(destination_path, format="JPEG", quality=95)


# --------------------------------------------------
# DATASET PROCESSING
# --------------------------------------------------

def main():

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DIR}"
        )

    summary = {
        "image_size": list(IMAGE_SIZE),
        "splits": {},
        "total_processed": 0,
        "total_failed": 0
    }

    print("\nSOLARGUARD MULTI-CLASS DATASET PREPARATION")
    print("=" * 55)

    for split in SPLITS:

        split_dir = RAW_DIR / split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Missing split: {split_dir}"
            )

        split_summary = {}
        split_output = OUTPUT_DIR / split

        print(f"\nProcessing {split.upper()}...")

        for class_dir in sorted(split_dir.iterdir()):

            if not class_dir.is_dir():
                continue

            class_name = class_dir.name

            image_files = [
                p for p in class_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_FORMATS
            ]

            processed = 0
            failed = []

            for index, source_path in enumerate(
                image_files, start=1
            ):

                destination_path = (
                    split_output
                    / class_name
                    / f"{source_path.stem}_{index:04d}.jpg"
                )

                try:
                    preprocess_image(
                        source_path,
                        destination_path
                    )
                    processed += 1

                except Exception as error:
                    failed.append({
                        "file": str(source_path.relative_to(RAW_DIR)),
                        "error": str(error)
                    })

            split_summary[class_name] = {
                "original": len(image_files),
                "processed": processed,
                "failed": len(failed),
                "errors": failed
            }

            summary["total_processed"] += processed
            summary["total_failed"] += len(failed)

            print(
                f"{class_name:22} "
                f"Original: {len(image_files):4} | "
                f"Processed: {processed:4} | "
                f"Failed: {len(failed):3}"
            )

        summary["splits"][split] = split_summary

    # --------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUTPUT_DIR / "dataset_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 55)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 55)
    print("Total processed:", summary["total_processed"])
    print("Total failed:", summary["total_failed"])
    print("Summary saved:", summary_path)


if __name__ == "__main__":
    main()
