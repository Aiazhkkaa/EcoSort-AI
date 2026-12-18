"""Require the same full test snapshot locally and in a public GitHub commit."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen

from PIL import Image

from scripts.audit_personal import candidate, perceptual_hash
from scripts.prepare_realwaste import difference_hash
from src.common import KEYS, ROOT, hash_file, read_csv, write_csv
from src.dataset import rgb_image

MANIFEST = ROOT / "data/test_manifest.csv"
FIELDS = ["image_id", "relative_path", "true_label", "object_id", "file_hash", "source_type"]
FORMATS = {".jpg", ".jpeg", ".png", ".webp"}


def test_files():
    paths = set()
    for path in (ROOT / "data/test").rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlinks are not allowed in test folders.")
        if path.is_file():
            if path.name == ".gitkeep":
                continue
            if path.suffix.lower() not in FORMATS:
                raise ValueError(f"Unsupported test file: {path.name}")
            paths.add(path.relative_to(ROOT).as_posix())
    return paths


def validate_rows(rows, check_image_similarity=False):
    paths = set()
    counts = Counter()
    ids = set()
    objects = {}  # Blank IDs denote unverified physical identity.
    hashes = set()
    visual = []
    development = read_csv(ROOT / "data/split_manifest.csv")
    dev_hashes = {row["sha256"] for row in development}
    for row in rows:
        relative = Path(row["relative_path"])
        label = row["true_label"]
        if (label not in KEYS or len(relative.parts) != 4 or relative.parts[:3] != ("data", "test", label)
                or ".." in relative.parts or row["source_type"] != "own_phone"):
            raise ValueError(f"Invalid test path, label or source: {relative}")
        if (not row["image_id"].strip()
                or row["image_id"] in ids or relative.as_posix() in paths
                or (row["object_id"].strip() and objects.setdefault(row["object_id"], label) != label)):
            raise ValueError(f"Repeated image ID or conflicting physical object labels: {relative}")
        full_path = ROOT / relative
        digest = hash_file(full_path)
        if digest != row["file_hash"] or digest in hashes or digest in dev_hashes:
            raise ValueError(f"Test hash changed or duplicates another image: {relative}")
        if check_image_similarity:
            with Image.open(full_path) as image:
                if image.getexif() or any(tag in image.info for tag in ("xmp", "XML:com.adobe.xmp", "comment")):
                    raise ValueError(f"Remove camera metadata from the public copy: {relative}")
                rgb = rgb_image(image)
                visual.append((relative.as_posix(), (perceptual_hash(rgb), difference_hash(rgb))))
        hashes.add(digest)
        ids.add(row["image_id"])
        paths.add(relative.as_posix())
        counts[label] += 1
    if counts != dict.fromkeys(KEYS, 75) or paths != test_files():
        raise ValueError(f"Expected 75 test photos per class and a complete manifest. Found: {dict(counts)}")
    if check_image_similarity:
        pairs = [(a, b) for (a, left), (b, right) in combinations(visual, 2)
                 if candidate(left, right) is not None]
        for row in development:
            with Image.open(ROOT / row["relative_path"]) as image:
                rgb = rgb_image(image)
                signature = (perceptual_hash(rgb), difference_hash(rgb))
            pairs.extend((path, row["relative_path"]) for path, digest in visual
                         if candidate(digest, signature) is not None)
        approved_path = ROOT / "data/test_similarity_review.csv"
        approved = {frozenset((r["left"], r["right"])) for r in read_csv(approved_path)
                    if r["decision"] == "different_physical_objects" and r["notes"].strip()
                    } if approved_path.exists() else set()
        unresolved = [(left, right) for left, right in pairs if frozenset((left, right)) not in approved]
        if unresolved:
            raise ValueError(f"Review {len(unresolved)} similarity candidates before freezing: {unresolved[:12]}")
    return paths


def create_manifest(labels_path):
    if MANIFEST.exists():
        raise ValueError("A test manifest already exists. Preserve the frozen snapshot.")
    rows = []
    for entry in read_csv(labels_path):
        row = {key: entry[key] for key in ("image_id", "relative_path", "true_label", "object_id")}
        relative = Path(row["relative_path"])
        if len(relative.parts) != 4 or relative.parts[:2] != ("data", "test") or ".." in relative.parts:
            raise ValueError(f"Invalid relative path: {relative}")
        row.update(file_hash=hash_file(ROOT / relative), source_type="own_phone")
        rows.append(row)
    rows.sort(key=lambda row: row["image_id"])
    validate_rows(rows, check_image_similarity=True)
    write_csv(MANIFEST, FIELDS, rows)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, timeout=45, stderr=subprocess.PIPE)


def require_frozen_test(commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Supply the full Git commit SHA containing the frozen test set.")
    if not MANIFEST.exists():
        raise ValueError("No test manifest. Collect, label and push your personal photos before training.")
    paths = validate_rows(read_csv(MANIFEST))
    try:
        origin = git("remote", "get-url", "origin").decode().strip()
        match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?", origin)
        if not match:
            raise ValueError("origin must be a public github.com repository URL without embedded credentials.")
        with urlopen(Request(f"https://api.github.com/repos/{match[1]}",
                             headers={"User-Agent": "EcoSort-AI"}), timeout=15) as response:
            repo = json.load(response)
        if repo["private"]:
            raise ValueError("The source repository must be public.")
        ref = "refs/heads/" + repo["default_branch"]
        remote_head = git("ls-remote", "origin", ref).decode().split()[0]
        git("merge-base", "--is-ancestor", commit, remote_head)
        tracked = set(git("ls-tree", "-r", "--name-only", commit, "--", "data/test").decode().splitlines())
        tracked = {name for name in tracked if not name.endswith("/.gitkeep")}
        if paths != tracked:
            raise ValueError("The remote commit does not contain exactly the frozen test files.")
        for name in [*sorted(paths), "data/test_manifest.csv"]:
            if git("show", f"{commit}:{name}") != (ROOT / name).read_bytes():
                raise ValueError(f"The file differs from the remote frozen commit: {name}")
        # Detect any intermediate modification after the freeze on the public branch.
        since = git("log", "--format=%H", f"{commit}..{remote_head}", "--",
                    "data/test", "data/test_manifest.csv")
        if since.strip():
            raise ValueError("The public test snapshot was modified after its freeze commit.")
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot verify the remote freeze. Fetch origin and verify the commit is on its default branch.") from exc
