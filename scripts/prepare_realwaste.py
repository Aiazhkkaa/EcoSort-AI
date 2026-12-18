"""Audit the official RealWaste ZIP and create deterministic development splits."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import random
import tempfile
import urllib.request
from zipfile import ZipFile

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
CHECKSUM = ROOT / "configs/realwaste.sha256"
LABELS = {"Plastic": "plastic", "Paper": "paper_cardboard",
          "Cardboard": "paper_cardboard", "Glass": "glass", "Metal": "metal"}
SOURCE_LABELS = set(LABELS) | {
    "Food Organics", "Miscellaneous Trash", "Textile Trash", "Vegetation"
}
NEAR_DISTANCE = 10
VAL_FRACTION = 0.20
SEED = 42
MANIFEST_FIELDS = (
    "image_id", "relative_path", "split", "class_id", "class_key",
    "source_label", "archive_member", "sha256", "pixel_sha256", "visual_group"
)


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(archive):
    """Download through a temporary file and verify before keeping it."""
    archive.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        part = Path(tmp) / "realwaste.zip"
        urllib.request.urlretrieve(URL, part)
        check_archive(part)
        part.replace(archive)


def check_archive(archive):
    actual = sha256_file(archive)
    if actual != CHECKSUM.read_text().split()[0]:
        raise ValueError(f"Archive SHA-256 mismatch: {actual}. Use the documented UCI version.")
    return actual


def difference_hash(image):
    """Encode horizontal and vertical intensity differences as 128 bits."""
    gray = image.convert("L")
    horizontal = gray.resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data()
    vertical = gray.resize((8, 9), Image.Resampling.LANCZOS).get_flattened_data()
    signature = 0
    for row in range(8):
        for column in range(8):
            h = row * 9 + column
            v = row * 8 + column
            signature = (signature << 1) | (horizontal[h] > horizontal[h + 1])
            signature = (signature << 1) | (vertical[v] > vertical[v + 8])
    return signature


def inspect(archive):
    records = []
    issues = []
    source_counts = Counter()
    seen_names = set()
    for member in sorted(archive.namelist()):
        path = PurePosixPath(member)
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif",
                                      ".bmp", ".tif", ".tiff", ".heic", ".heif"}:
            continue
        if path.name.startswith("._") or "__MACOSX" in path.parts:
            continue
        label = path.parent.name
        source_counts[label] += 1
        normalized_name = path.name.casefold()
        if normalized_name in seen_names:
            issues.append({"archive_member": member, "issue": "duplicate_filename"})
        seen_names.add(normalized_name)
        if label not in SOURCE_LABELS:
            issues.append({"archive_member": member, "issue": "unknown_source_class"})
            continue
        if not path.stem.startswith(label + "_") or not path.stem[len(label) + 1:].isdigit():
            issues.append({"archive_member": member, "issue": "unexpected_filename_label"})
            continue
        raw = archive.read(member)
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "JPEG" or image.size != (524, 524) or image.mode != "RGB":
                    raise ValueError(f"Unexpected encoding: {image.format} {image.size} {image.mode}")
                image.verify()
            with Image.open(io.BytesIO(raw)) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                pixels = image.width.to_bytes(4) + image.height.to_bytes(4) + image.tobytes()
                records.append({
                    "archive_member": member, "source_label": label,
                    "class_key": LABELS.get(label),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                    "dhash": difference_hash(image),
                })
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            issues.append({"archive_member": member, "issue": f"invalid_image: {exc}"})
    return records, source_counts, issues


def deduplicate(records):
    by_pixels = defaultdict(list)
    for record in records:
        by_pixels[record["pixel_sha256"]].append(record)
    unique, decisions = [], []
    for group in by_pixels.values():
        classes = {r["class_key"] for r in group}
        conflict = len(classes) > 1 or (classes == {None} and len({r["source_label"] for r in group}) > 1)
        if not conflict:
            unique.append(group[0])
        if len(group) > 1:
            for record in group:
                decisions.append({
                    "archive_member": record["archive_member"],
                    "source_label": record["source_label"],
                    "sha256": record["sha256"],
                    "pixel_sha256": record["pixel_sha256"],
                    "decision": ("exclude_conflict" if conflict else
                                 "keep" if record is group[0] else "exclude_duplicate"),
                })
    return unique, decisions


def visual_groups(records):
    """Keep candidate pairs from crossing the split, even when evidence is uncertain."""
    parent = list(range(len(records)))

    def root(index):
        while parent[index] != index:
            index = parent[index]
        return index

    pairs = []
    for first, second in combinations(range(len(records)), 2):
        left, right = records[first], records[second]
        if not (left["class_key"] and right["class_key"]):
            continue
        distance = (left["dhash"] ^ right["dhash"]).bit_count()
        if distance <= NEAR_DISTANCE:
            parent[root(second)] = root(first)
            pairs.append({
                "left": left["archive_member"], "right": right["archive_member"],
                "distance": distance, "same_class": left["class_key"] == right["class_key"],
            })
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        if record["class_key"]:
            grouped[root(index)].append(record)
    for group in grouped.values():
        identifier = hashlib.sha256(group[0]["archive_member"].encode()).hexdigest()[:16]
        for record in group:
            record["visual_group"] = identifier
    return list(grouped.values()), pairs


def choose_splits(groups):
    """Stratify by upstream label to preserve both paper and cardboard in validation."""
    rng = random.Random(SEED)
    targets = {
        label: round(count * VAL_FRACTION)
        for label, count in Counter(r["source_label"] for g in groups for r in g).items()
    }
    assigned = Counter()
    singletons = defaultdict(list)
    for group in groups:
        if len(group) == 1:
            singletons[group[0]["source_label"]].append(group[0])
            continue
        split = "val" if rng.random() < VAL_FRACTION else "train"
        for record in group:
            record["split"] = split
            if split == "val":
                assigned[record["source_label"]] += 1
    for label, rows in sorted(singletons.items()):
        rng.shuffle(rows)
        needed = targets[label] - assigned[label]
        if not 0 <= needed <= len(rows):
            raise ValueError(f"Cannot satisfy validation quota for {label} with current groups.")
        for index, record in enumerate(rows):
            record["split"] = "val" if index < needed else "train"
    if Counter(r["source_label"] for g in groups for r in g if r["split"] == "val") != targets:
        raise ValueError("Grouped split deviates from class targets.")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(archive_path):
    data = ROOT / "data"
    artifacts = ("train", "val", "split_manifest.csv", "realwaste_audit.json",
                 "realwaste_issues.csv", "realwaste_duplicates.csv", "realwaste_near_pairs.csv")
    if any((data / split).exists() for split in ("train", "val")):
        raise ValueError("Train or validation exists. Use --verify, or move both generated folders first.")
    checksum = check_archive(archive_path)
    class_ids = {value["key"]: int(key) for key, value in
                 json.loads((ROOT / "configs/classes.json").read_text()).items()}
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=data) as temporary:
        staging = Path(temporary)
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Archive CRC failed at {bad_member}")
        records, counts, issues = inspect(archive)
        unique, duplicates = deduplicate(records)
        groups, pairs = visual_groups(unique)
        with (ROOT / "configs/realwaste_exclusions.csv").open(newline="", encoding="utf-8") as review:
            exclusions = {row["archive_member"] for row in csv.DictReader(review)}
        if not exclusions <= {row["archive_member"] for group in groups for row in group}:
            raise ValueError("An exclusion refers to an unavailable image.")
        groups = [[row for row in group if row["archive_member"] not in exclusions] for group in groups]
        groups = [group for group in groups if group]
        choose_splits(groups)
        manifest = []
        distribution = {"train": Counter(), "val": Counter()}
        for group in groups:
            for record in group:
                member = record["archive_member"]
                key, split = record["class_key"], record["split"]
                filename = PurePosixPath(member).name
                relative = Path(split) / key / filename
                output = staging / relative
                if output.exists():
                    raise ValueError(f"Duplicate output filename: {relative}")
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(member))
                manifest.append({
                    **{field: record[field] for field in
                       ("split", "class_key", "source_label", "archive_member",
                        "sha256", "pixel_sha256", "visual_group")},
                    "class_id": class_ids[key],
                    "image_id": "realwaste-" + PurePosixPath(filename).stem.lower(),
                    "relative_path": (Path("data") / relative).as_posix(),
                })
                distribution[split][key] += 1
        manifest.sort(key=lambda row: item_order(row))
        write_csv(staging / "split_manifest.csv", MANIFEST_FIELDS, manifest)
        write_csv(staging / "realwaste_issues.csv", ("archive_member", "issue"), issues)
        write_csv(staging / "realwaste_duplicates.csv",
                  ("archive_member", "source_label", "sha256", "pixel_sha256", "decision"), duplicates)
        write_csv(staging / "realwaste_near_pairs.csv",
                  ("left", "right", "distance", "same_class"), pairs)
        summary = {
            "source": URL, "archive_sha256": checksum, "archive_bytes": archive_path.stat().st_size,
            "archive_image_counts": dict(sorted(counts.items())), "decoded_images": len(records),
            "issues": len(issues), "invalid_images": sum(
                i["issue"].startswith("invalid_image") for i in issues
            ),
            "byte_duplicate_rows": len(records) - len({r["sha256"] for r in records}),
            "pixel_duplicate_rows": len(records) - len({r["pixel_sha256"] for r in records}),
            "exact_duplicate_rows_excluded": sum(d["decision"] != "keep" for d in duplicates),
            "candidate_pairs": len(pairs), "cross_class_candidate_pairs": sum(not p["same_class"] for p in pairs),
            "candidate_groups": sum(len(group) > 1 for group in groups),
            "manual_exclusions": sorted(exclusions),
            "retained_images": sum(len(group) for group in groups),
            "near_duplicate_threshold": NEAR_DISTANCE, "split_seed": SEED,
            "validation_fraction": VAL_FRACTION, "split_counts": distribution,
        }
        (staging / "realwaste_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
        for artifact in artifacts:
            (staging / artifact).replace(data / artifact)
    print(json.dumps(summary, indent=2))


def item_order(row):
    return row["split"], row["class_id"], row["archive_member"]


def verify():
    classes = json.loads((ROOT / "configs/classes.json").read_text())
    with (ROOT / "data/split_manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    expected = {}
    image_ids = set()
    pixels = set()
    groups = {}
    for row in manifest:
        path = Path(row["relative_path"])
        valid_class = classes[row["class_id"]]["key"]
        member = PurePosixPath(row["archive_member"])
        if (row["split"] not in {"train", "val"} or valid_class != row["class_key"]
                or member.parent != PurePosixPath("realwaste-main", "RealWaste", row["source_label"])
                or not member.stem.startswith(row["source_label"] + "_")
                or LABELS.get(row["source_label"]) != valid_class
                or path.parts != ("data", row["split"], valid_class,
                                  PurePosixPath(row["archive_member"]).name)):
            raise ValueError(f"Invalid split row: {row}")
        if (path in expected or row["image_id"] in image_ids or row["pixel_sha256"] in pixels
                or groups.setdefault(row["visual_group"], row["split"]) != row["split"]):
            raise ValueError(f"Duplicate identity or split overlap: {path}")
        expected[path] = row["sha256"]
        image_ids.add(row["image_id"])
        pixels.add(row["pixel_sha256"])
    actual = {p.relative_to(ROOT) for split in ("train", "val")
              for p in (ROOT / "data" / split).rglob("*") if p.is_file()}
    if actual != expected.keys() or not actual:
        raise ValueError(f"Image list differs from manifest: {len(actual ^ expected.keys())} differing paths.")
    for path, checksum in expected.items():
        if sha256_file(ROOT / path) != checksum:
            raise ValueError(f"Image contents differ from manifest: {path}")
    counts = Counter(row["split"] for row in manifest)
    print(f"Verified {len(expected)} images: {counts['train']} train, {counts['val']} validation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/source/realwaste.zip")
    parser.add_argument("--verify", action="store_true", help="Verify prepared files against manifest.")
    parser.add_argument("--review-pairs", action="store_true",
                        help="Verify files and list cross-split perceptual-hash candidates for review.")
    args = parser.parse_args()
    if args.verify or args.review_pairs:
        verify()
        if args.review_pairs:
            from scripts.audit_personal import candidate, perceptual_hash
            signatures = {"train": [], "val": []}
            with (ROOT / "data/split_manifest.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    name = row["relative_path"]
                    with Image.open(ROOT / name) as image:
                        rgb = ImageOps.exif_transpose(image).convert("RGB")
                        signatures[row["split"]].append((name, (perceptual_hash(rgb), difference_hash(rgb))))
            matches = [(left, right, distance) for left, a in signatures["val"]
                       for right, b in signatures["train"] if (distance := candidate(a, b)) is not None]
            print(json.dumps(matches, indent=2))
        return
    if not args.archive.exists():
        download(args.archive)
    prepare(args.archive)
    verify()


if __name__ == "__main__":
    main()
