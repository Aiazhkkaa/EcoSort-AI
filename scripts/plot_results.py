"""Build figures from recorded histories and final metrics."""
import json
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.common import KEYS, NAMES, ROOT, read_csv
from src.evaluate import FINAL, PLAN

DEST = ROOT / "results/plots"


def save(fig, name):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / name, dpi=160)
    plt.close(fig)


def main():
    plan = json.loads(PLAN.read_text())
    for identifier, run in plan["models"].items():
        history = read_csv((ROOT / run["path"]).parent / "history.csv")
        fig, ax = plt.subplots(layout="constrained")
        for field, name in [("train_loss", "Training"), ("val_loss", "Validation")]:
            ax.plot([int(row["epoch"]) for row in history], [float(row[field]) for row in history], label=name)
        ax.set(title=f"{identifier} · loss", xlabel="Epoch", ylabel="Cross-entropy")
        ax.legend()
        save(fig, f"{identifier}_loss.png")
    metrics = json.loads((FINAL / "metrics.json").read_text())
    for identifier, score in metrics.items():
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        matrix = score["confusion_matrix"]
        heat = ax.imshow(matrix, cmap="Greens")
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                color = "white" if count > heat.norm.vmax * 0.6 else "black"
                ax.text(j, i, count, ha="center", va="center", color=color)
        labels = [name.replace(" and ", "\n& ") for name in NAMES]
        ax.set(xticks=range(4), xticklabels=labels, yticks=range(4), yticklabels=labels,
               title=f"{identifier} · test confusion matrix", xlabel="Predicted", ylabel="Actual")
        save(fig, f"{identifier}_confusion.png")
    comparison = json.loads((FINAL / "comparison.json").read_text())
    groups = [comparison[key] for key in ("cnn", "finetune")]
    fig, ax = plt.subplots(layout="constrained")
    ax.bar(["CNN from scratch", "Fine-tuned ResNet18"], [x["mean"] for x in groups],
           yerr=[x["sample_std"] for x in groups], capsize=6, color=["#73bda1", "#17694e"])
    ax.set(ylabel="Macro-F1", ylim=(0, 1.05), title="Frozen test set · mean ± sample SD (3 seeds)")
    save(fig, "macro_f1_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for ids, label, shift, color in [("E01 E02 E03", "CNN from scratch", -0.2, "#73bda1"),
                                     ("E04 E05 E06", "Fine-tuned ResNet18", 0.2, "#17694e")]:
        heights = [statistics.mean(metrics[run]["classes"][key]["f1"] for run in ids.split())
                   for key in KEYS]
        ax.bar([i + shift for i in range(4)], heights, 0.36, label=label, color=color)
    ax.set(xticks=range(4), xticklabels=NAMES, ylim=(0, 1.05), ylabel="Mean class F1 (3 seeds)")
    ax.legend()
    save(fig, "per_class_f1.png")


if __name__ == "__main__":
    main()
