from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent

folders = {
    "Landslide Image": ROOT / "dataset" / "landslide" / "image",
    "Landslide DEM": ROOT / "dataset" / "landslide" / "dem",
    "Landslide Mask": ROOT / "dataset" / "landslide" / "mask",
    "Non-Landslide Image": ROOT / "dataset" / "non-landslide" / "image",
    "Non-Landslide DEM": ROOT / "dataset" / "non-landslide" / "dem",
}


for name, folder in folders.items():

    print("=" * 70)
    print(name)
    print("=" * 70)

    if not folder.exists():
        print("Folder NOT FOUND:")
        print(folder)
        print()
        continue

    files = list(folder.glob("*.png"))

    print("Folder :", folder)
    print("Files  :", len(files))

    if len(files) == 0:
        print()
        continue

    sample = files[0]

    try:
        with Image.open(sample) as img:

            print("Sample :", sample.name)
            print("Format :", img.format)
            print("Mode   :", img.mode)
            print("Size   :", img.size)
            print("Bands  :", img.getbands())
            print("Channels:", len(img.getbands()))

    except Exception as e:

        print("ERROR:", e)

    print()