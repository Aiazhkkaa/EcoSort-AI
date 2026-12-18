"""Display stored prediction errors for manual review."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from src.common import KEYS, NAMES, ROOT, read_csv

NAME = dict(zip(KEYS, NAMES))


def plot_errors(source, output, limit):
    examples = {}
    for row in sorted(read_csv(source), key=lambda entry: -float(entry["confidence"])):
        if row["true_label"] != row["predicted_label"]:
            examples.setdefault(row["image_id"], row)
    rows = list(examples.values())[:limit]
    if not rows:
        raise ValueError("The saved predictions have no unique mistakes to display.")
    columns = min(4, len(rows))
    fig, axes = plt.subplots((len(rows) + columns - 1) // columns, columns,
                             figsize=(columns * 3.6, ((len(rows) + columns - 1) // columns) * 3.0),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        photo = (ROOT / row["image_path"]).resolve()
        if not photo.is_relative_to(ROOT / "data/test"):
            raise ValueError("An error entry points outside the frozen test set.")
        with Image.open(photo) as image:
            ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        ax.set_title(f"{row['image_id']} · {row['experiment']}\n"
                     f"{NAME[row['true_label']]} → {NAME[row['predicted_label']]}\n"
                     f"{float(row['confidence']):.1%} confidence", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Displayed {len(rows)} of {len(examples)} unique errors found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/final/error_review.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/plots/error_examples.png")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    plot_errors(args.source, args.output, args.limit)
