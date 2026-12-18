"""Lock validation choices and evaluate the frozen test set once."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import tempfile

import torch
from torch.utils.data import DataLoader

from src.common import KEYS, PROBS, ROOT, hash_file, read_csv, write_csv, write_json
from src.dataset import WasteDataset
from src.freeze import require_frozen_test
from src.inference import load_checkpoint
from src.metrics import from_predictions
from src.train import CONFIG, LOG, select_device

PLAN = ROOT / "results/final_plan.json"
FINAL = ROOT / "results/final"
PRED_FIELDS = ["image_id", "image_path", "true_label", "predicted_label", "confidence",
               "model_name", "seed", *PROBS]


def lock_plan(commit):
    require_frozen_test(commit)
    config = json.loads(CONFIG.read_text())
    attempts = defaultdict(list)
    if LOG.exists():
        for row in read_csv(LOG):
            if row["run_status"] != "success":
                continue
            checkpoint = ROOT / row["checkpoint_path"]
            meta_file = checkpoint.parent / "run.json"
            if checkpoint.is_file() and meta_file.is_file():
                meta = json.loads(meta_file.read_text())
                if (meta["freeze_commit"] == commit and meta["config_sha256"] == hash_file(CONFIG)
                        and meta["split_sha256"] == hash_file(ROOT / "data/split_manifest.csv")):
                    attempts[row["experiment_id"]].append(row)
    if any(not attempts[identifier] for identifier in config["runs"]):
        raise ValueError("Eight successful experiments with the same frozen data and configuration are required.")
    chosen = [max(attempts[identifier], key=lambda row: float(row["best_validation_macro_f1"]))
              for identifier in config["runs"]]
    models = {row["experiment_id"]: {"path": row["checkpoint_path"], "attempt": row["attempt"],
                                     "sha256": hash_file(ROOT / row["checkpoint_path"])} for row in chosen}
    plan = {"freeze_commit": commit, "models": models, "config_sha256": hash_file(CONFIG)}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print("Final plan locked. Demo selection and test evaluation can now run.")


@torch.inference_mode()
def predict_split(model, dataset, device, metadata):
    cursor = 0
    for images, labels in DataLoader(dataset, batch_size=32):
        output = model(images.to(device)).softmax(dim=1).cpu()
        for label, probs in zip(labels.tolist(), output.tolist()):
            sample = dataset.rows[cursor]
            cursor += 1
            predicted = max(range(4), key=probs.__getitem__)
            yield {
                "image_id": sample["image_id"], "image_path": sample["relative_path"],
                "true_label": KEYS[label], "predicted_label": KEYS[predicted],
                "model_name": metadata["model"], "seed": metadata["seed"],
                "confidence": probs[predicted], **dict(zip(PROBS, probs)),
            }


def compare(metrics):
    def aggregate(ids):
        values = [metrics[identifier]["macro_f1"] for identifier in ids]
        return {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
    baselines = aggregate(["E01", "E02", "E03"])
    transfer = aggregate(["E04", "E05", "E06"])
    return {"cnn": baselines, "finetune": transfer,
            "finetune_minus_cnn_percentage_points": 100 * (transfer["mean"] - baselines["mean"]),
            "augmentation_minus_control_percentage_points": 100 * (metrics["E08"]["macro_f1"] - metrics["E04"]["macro_f1"])}


def evaluate(device):
    if FINAL.exists():
        raise ValueError("Test results are already saved. Recompute metrics from the prediction CSVs.")
    plan = json.loads(PLAN.read_text())
    if plan["config_sha256"] != hash_file(CONFIG):
        raise ValueError("Experiment configuration changed after finalization.")
    require_frozen_test(plan["freeze_commit"])
    for row in plan["models"].values():
        if hash_file(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("A selected checkpoint changed after finalization.")
    dataset = WasteDataset("test")
    metrics = {}
    errors = []
    report = []
    with tempfile.TemporaryDirectory(dir=FINAL.parent) as tmp:
        stage = Path(tmp) / "final"
        for identifier, row in plan["models"].items():
            model, metadata = load_checkpoint(ROOT / row["path"], device)
            predictions = list(predict_split(model, dataset, device, metadata))
            prediction_csv = stage / "predictions" / f"{identifier}_seed{metadata['seed']}.csv"
            write_csv(prediction_csv, PRED_FIELDS, predictions)
            metrics[identifier] = from_predictions(prediction_csv)
            errors.extend({"experiment": identifier,
                           "suspected_cause": "", "explanation": "", **p}
                          for p in predictions if p["true_label"] != p["predicted_label"])
            report.append({
                "attempt": row["attempt"], "test_accuracy": metrics[identifier]["accuracy"],
                "test_macro_f1": metrics[identifier]["macro_f1"],
                "prediction_file": (FINAL / prediction_csv.relative_to(stage)).relative_to(ROOT).as_posix(),
            })
        write_json(stage / "metrics.json", metrics)
        write_json(stage / "comparison.json", compare(metrics))
        write_csv(stage / "error_review.csv",
                  ["experiment", *PRED_FIELDS, "suspected_cause", "explanation"], errors)
        write_csv(stage / "test_summary.csv", list(report[0]), report)
        stage.rename(FINAL)
    merge_log()


def merge_log():
    rows = read_csv(LOG)
    report = {row["attempt"]: row for row in read_csv(FINAL / "test_summary.csv")}
    for row in rows:
        if row["attempt"] in report:
            row.update(report[row["attempt"]])
    temporary = LOG.with_suffix(".tmp")
    write_csv(temporary, list(rows[0]), rows)
    temporary.replace(LOG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", metavar="FREEZE_COMMIT")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--sync-log", action="store_true", help="Recover log after an interrupted final save.")
    args = parser.parse_args()
    if args.lock:
        lock_plan(args.lock)
    elif args.sync_log:
        merge_log()
    else:
        evaluate(select_device(args.device))
