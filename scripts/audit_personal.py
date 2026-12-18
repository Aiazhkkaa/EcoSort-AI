"""Audit personal photos in place. Write diagnostics outside the input folder."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

from scripts.prepare_realwaste import difference_hash
from src.common import KEYS, ROOT, hash_file, read_csv, write_csv, write_json

FOLDERS = {"glass": "glass", "plastic": "plastic", "paper": "paper_cardboard",
           "paper_cardboard": "paper_cardboard", "metal": "metal"}
EXTENSIONS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}


def inspect(image):
    pixels = image.width.to_bytes(4) + image.height.to_bytes(4) + image.tobytes()
    pixel_hash = hashlib.sha256(pixels).hexdigest()
    phash = perceptual_hash(image)
    dhash = difference_hash(image)
    grayscale = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32)
    center = grayscale[1:-1, 1:-1]
    laplacian = (grayscale[:-2, 1:-1] + grayscale[2:, 1:-1] +
                 grayscale[1:-1, :-2] + grayscale[1:-1, 2:] - 4 * center)
    return pixel_hash, phash, dhash, float(grayscale.mean()), float(laplacian.var())


def perceptual_hash(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    coefficients = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
    bits = np.packbits(coefficients > np.median(coefficients))
    return int.from_bytes(bits)


def candidate(left, right):
    p_distance = (left[0] ^ right[0]).bit_count()
    d_distance = (left[1] ^ right[1]).bit_count()
    if (p_distance <= 9 and d_distance <= 22) or d_distance <= 12:
        return p_distance, d_distance
    return None


def contact_sheet(images, output):
    columns = 5
    tile_w, tile_h = 176, 152
    height = (len(images) + columns - 1) // columns * tile_h
    canvas = Image.new("RGB", (columns * tile_w, height), "#f6f6f6")
    draw = ImageDraw.Draw(canvas)
    for i, (name, thumb) in enumerate(images):
        x, y = i % columns * tile_w, i // columns * tile_h
        canvas.paste(thumb, (x + (tile_w - thumb.width) // 2, y))
        draw.text((x + 5, y + 129), name, fill="#222222")
    canvas.save(output, quality=85)


def run(source, output, make_sheets=False):
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("The output must be outside the photo originals.")
    if any(p.suffix.lower() in {".heic", ".heif"} for p in source.glob("*/*")):
        from pillow_heif import register_heif_opener
        register_heif_opener()
    counts = Counter(dict.fromkeys(KEYS, 0))
    rows, decoded, thumbs = [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*/*")):
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        if path.is_symlink() or path.parent.is_symlink() or path.parent.name.lower() not in FOLDERS:
            raise ValueError(f"Review unexpected photo path: {path.name}")
        label = FOLDERS[path.parent.name.lower()]
        counts[label] += 1
        relative = path.relative_to(source).as_posix()
        row = {"file": relative, "label_from_folder": label, "sha256": hash_file(path),
               "bytes": path.stat().st_size, "status": "ok"}
        rows.append(row)
        try:
            with Image.open(path) as raw:
                metadata = raw.getexif()
                row.update(has_exif=bool(metadata), has_gps=34853 in metadata)
                image = ImageOps.exif_transpose(raw).convert("RGB")
            pixel_hash, phash, dhash, light, sharpness = inspect(image)
            flags = []
            if min(image.size) < 448:
                flags.append("low_resolution")
            if light < 48 or light > 225:
                flags.append("extreme_average_brightness")
            if sharpness < 35:
                flags.append("low_global_sharpness")
            row.update(width=image.width, height=image.height, brightness=round(light, 1),
                       sharpness=round(sharpness, 1), quality_flags="|".join(flags))
            decoded.append((relative, row, pixel_hash, (phash, dhash)))
            if make_sheets:
                image.thumbnail((168, 126))
                thumbs[relative] = image
        except (OSError, ValueError, Image.DecompressionBombError):
            row["status"] = "decode_error"

    pairs = []
    for (left, left_row, left_pixel, left_hash), (right, right_row, right_pixel, right_hash) in combinations(decoded, 2):
        distances = candidate(left_hash, right_hash)
        if left_row["sha256"] == right_row["sha256"]:
            kind = "exact_file"
        elif left_pixel == right_pixel:
            kind = "exact_pixels"
        elif distances is not None:
            kind = "similar_for_review"
        else:
            continue
        p_distance, d_distance = distances or (0, 0)
        pairs.append(dict(left=left, right=right, kind=kind, p_distance=p_distance,
                          d_distance=d_distance, review=""))
    dev_matches = []
    for entry in read_csv(ROOT / "data/split_manifest.csv"):
        path = ROOT / entry["relative_path"]
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        signatures = (perceptual_hash(image), difference_hash(image))
        for name, sample, pixel_hash, hashes in decoded:
            distances = candidate(hashes, signatures)
            if sample["sha256"] == entry["sha256"] or pixel_hash == entry["pixel_sha256"]:
                kind = "exact"
            elif distances is not None:
                kind = "similar_for_review"
            else:
                continue
            p_distance, d_distance = distances or (0, 0)
            dev_matches.append(dict(left=name, right=entry["relative_path"], kind=kind,
                                    p_distance=p_distance, d_distance=d_distance, review=""))
    fields = ["file", "label_from_folder", "sha256", "bytes", "status", "has_exif", "has_gps",
              "width", "height", "brightness", "sharpness", "quality_flags"]
    write_csv(output / "inventory.csv", fields, rows)
    pair_fields = ["left", "right", "kind", "p_distance", "d_distance", "review"]
    write_csv(output / "personal_pairs.csv", pair_fields, pairs)
    write_csv(output / "development_overlap.csv", pair_fields, dev_matches)
    if make_sheets:
        for label in KEYS:
            selected = [(Path(name).name, thumbs[name]) for name, row, _, _ in decoded
                        if row["label_from_folder"] == label]
            for first in range(0, len(selected), 25):
                contact_sheet(selected[first:first + 25], output / f"{label}_{first // 25 + 1}.jpg")
    summary = {
        "counts": counts, "decoded": len(decoded),
        "decode_errors": len(rows) - len(decoded),
        "exif_files": sum(bool(row.get("has_exif")) for row in rows),
        "gps_files": sum(bool(row.get("has_gps")) for row in rows),
        "technical_quality_flags": sum(bool(row.get("quality_flags")) for row in rows),
        "personal_pairs": Counter(pair["kind"] for pair in pairs),
        "development_overlap": Counter(pair["kind"] for pair in dev_matches),
    }
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-sheets", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, args.private_sheets)
