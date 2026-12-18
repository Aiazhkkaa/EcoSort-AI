from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common import KEYS, NAMES, ROOT, read_csv


def main():
    rows = read_csv(ROOT / "data/split_manifest.csv")
    counts = Counter((row["split"], row["class_key"]) for row in rows)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for split, shift, color in [("train", -0.2, "#17694e"), ("val", 0.2, "#73bda1")]:
        heights = [counts[split, key] for key in KEYS]
        bars = ax.bar([i + shift for i in range(4)], heights, 0.37, label=split, color=color)
        ax.bar_label(bars, padding=3)
    ax.set(xticks=range(4), xticklabels=NAMES, ylabel="Images", title="RealWaste development data")
    ax.margins(y=0.15)
    ax.legend()
    target = ROOT / "results/plots/data_distribution.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)


if __name__ == "__main__":
    main()
