"""Export a complete, manually approved selection as metadata-free JPEG copies."""
import argparse
from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from src.common import KEYS, read_csv, write_csv

FIELDS = ("image_id", "relative_path", "true_label", "object_id")


def save_photo_copy(source_path, destination):
    """Orient and resize a separate JPEG, retaining no source metadata."""
    with Image.open(source_path) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
        rgb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        rgb.info.clear()
        rgb.save(destination, format="JPEG", quality=95)
    with Image.open(destination) as copy:
        if copy.getexif() or any(tag in copy.info for tag in ("xmp", "icc_profile", "comment")):
            raise ValueError(f"Unexpected metadata in {destination}")
        copy.load()


def export(source, reviewed, output):
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a new staging folder outside the originals.")
    rows = read_csv(reviewed)
    if Counter(row["true_label"] for row in rows) != dict.fromkeys(KEYS, 75):
        raise ValueError("Select and label exactly 75 images per class, including Metal, before exporting.")
    for column in ("image_id", "source_path"):
        if len(rows) != len({row[column] for row in rows}):
            raise ValueError(f"Duplicate {column} in the reviewed selection.")
    output.parent.mkdir(parents=True, exist_ok=True)
    register_heif_opener()
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "selection"
        labels = []
        for row in rows:
            source_path = (source / row["source_path"]).resolve()
            image_id = row["image_id"]
            if (not source_path.is_relative_to(source.resolve()) or not source_path.is_file()
                    or not re.fullmatch(r"[a-z0-9_-]+", image_id) or not row["object_id"].strip()):
                raise ValueError(f"Invalid reviewed source path, image ID or object ID: {image_id}")
            dest = Path("test") / row["true_label"] / f"{image_id}.jpg"
            (staging / dest).parent.mkdir(parents=True, exist_ok=True)
            save_photo_copy(source_path, staging / dest)
            labels.append({**{key: row[key] for key in ("image_id", "true_label", "object_id")},
                           "relative_path": (Path("data") / dest).as_posix()})
        write_csv(staging / "test_labels.csv", FIELDS, labels)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.reviewed, args.output)
