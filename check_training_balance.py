from pathlib import Path
from collections import Counter
import sys

import numpy as np
from PIL import Image

# CONFIGURATION
ROOT = Path(__file__).resolve().parent
MASK_DIR = ROOT / "dataset" / "landslide" / "mask"

EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp",
    ".tif", ".tiff", ".webp"
}


def classify_mask(mask_path):
    """Classify a mask using its pixel values."""
    with Image.open(mask_path) as img:
        mask = np.asarray(img)

    # For RGB masks, a pixel is foreground if any channel > 0.
    if mask.ndim == 3:
        foreground = np.any(mask > 0, axis=-1)
    else:
        foreground = mask > 0

    return (
        "Landslide"
        if np.any(foreground)
        else "Non-landslide"
    ), int(np.count_nonzero(foreground)), int(foreground.size)


def main():
    print("=" * 55)
    print("LANDSLIDE DATASET BALANCE CHECK")
    print("=" * 55)
    print(f"Project: {ROOT}")
    print(f"Masks  : {MASK_DIR}\n")

    if not MASK_DIR.is_dir():
        print("ERROR: Mask folder does not exist.")
        print("\nCheck available folders using PowerShell:")
        print(
            f'Get-ChildItem "{ROOT / "dataset"}" -Directory -Recurse'
        )
        sys.exit(1)

    files = sorted(
        p for p in MASK_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not files:
        print("No mask image files found.")
        sys.exit(1)

    counts = Counter()
    foreground_pixels = 0
    total_pixels = 0
    errors = []

    for i, path in enumerate(files, start=1):
        try:
            label, fg_pixels, pixels = classify_mask(path)
            counts[label] += 1
            foreground_pixels += fg_pixels
            total_pixels += pixels
        except Exception as exc:
            errors.append((path, str(exc)))

        if i % 500 == 0:
            print(f"Processed {i}/{len(files)} masks")

    total = counts["Landslide"] + counts["Non-landslide"]

    print("\n--------------- RESULTS ----------------")
    print(f"Files discovered : {len(files)}")
    print(f"Successfully read: {total}")
    print(f"Landslide masks  : {counts['Landslide']}")
    print(f"Non-landslide    : {counts['Non-landslide']}")

    if total:
        for name in ("Landslide", "Non-landslide"):
            pct = counts[name] / total * 100
            print(f"{name} percentage: {pct:.2f}%")

        if counts["Landslide"] == counts["Non-landslide"]:
            print("\nFolder-level sample counts are BALANCED.")
        else:
            print("\nFolder-level sample counts are NOT BALANCED.")

    if total_pixels:
        print(f"\nForeground pixels: {foreground_pixels:,}")
        print(f"Total pixels     : {total_pixels:,}")
        print(
            "Foreground pixel percentage: "
            f"{foreground_pixels / total_pixels * 100:.4f}%"
        )

    if errors:
        print(f"\nUnreadable files: {len(errors)}")
        for path, error in errors[:10]:
            print(f"{path}: {error}")

    print("\nNOTE:")
    print("1. This counts masks, not necessarily training samples.")
    print("2. It assumes 0 = background and values > 0 = landslide.")
    print("3. Pixel balance and image-level balance are different.")


if __name__ == "__main__":
    main()