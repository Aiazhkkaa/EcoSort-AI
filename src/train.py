"""Run one declared experiment after verifying the public test freeze."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
import platform
import random
import shlex
import sys
from time import perf_counter
import uuid

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.prepare_realwaste import verify
from src.common import KEYS, ROOT, hash_file, write_csv, write_json
from src.dataset import WasteDataset
from src.freeze import require_frozen_test
from src.metrics import scores
from src.models import build_model

CONFIG = ROOT / "configs/experiments.json"
RUNS = ROOT / "results/runs"
LOG = ROOT / "results/experiment_log.csv"
LOG_FIELDS = """attempt experiment_id model_name seed learning_rate batch_size planned_epochs
completed_epochs optimizer loss_function augmentation pretrained frozen_backbone train_samples
validation_samples best_validation_accuracy best_validation_macro_f1 best_epoch checkpoint_path
training_time hardware run_status notes test_accuracy test_macro_f1 prediction_file""".split()


def select_device(request):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select CPU or use a Colab GPU runtime.")
    if request == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable on this host. Select CPU.")
    return torch.device(request)


def seed_run(seed, device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    # MPS can lack deterministic kernels for some operations. Log the backend per run.
    torch.use_deterministic_algorithms(True, warn_only=device.type == "mps")


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def balanced_weights(train_labels):
    counts = torch.bincount(torch.as_tensor(train_labels, dtype=torch.long), minlength=len(KEYS))
    if len(counts) != len(KEYS) or (counts == 0).any():
        raise ValueError("Class weights require training examples for every configured class.")
    return counts.sum() / (len(KEYS) * counts.float())


def loader(dataset, batch, seed, workers, shuffle):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))


def train_epoch(model, batches, optimizer, loss_fn, device):
    model.train()
    loss_sum = normalizer = correct = count = 0
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        mass = len(labels) if loss_fn.weight is None else loss_fn.weight[labels].sum().item()
        loss_sum += loss.item() * mass
        normalizer += mass
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += len(labels)
    return loss_sum / normalizer, correct / count


@torch.inference_mode()
def validate_epoch(model, batches, loss_fn, device):
    model.eval()
    truth, predictions, confidence = [], [], []
    loss_sum = 0
    for images, labels in batches:
        labels = labels.to(device)
        logits = model(images.to(device))
        loss_sum += loss_fn(logits, labels).item() * len(labels)
        probabilities, predicted = logits.softmax(dim=1).max(dim=1)
        truth.extend(labels.tolist())
        predictions.extend(predicted.tolist())
        confidence.extend(probabilities.tolist())
    return loss_sum / len(truth), scores(truth, predictions), confidence, truth, predictions


def val_threshold(confidence, truth, predicted):
    """Pick the lowest fixed candidate with >=85% accepted accuracy and >=25% coverage."""
    confidence, correct = np.array(confidence), np.equal(truth, predicted)
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        accepted = confidence >= threshold
        if accepted.mean() >= 0.25 and correct[accepted].mean() >= 0.85:
            return threshold
    return 0.9


def train(args):
    config = json.loads(CONFIG.read_text())
    run = (config["runs"] | config.get("optional_runs", {}))[args.experiment]
    use_weights = run.get("weighted_loss", config.get("weighted_loss", False))
    attempt = args.experiment + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    path = RUNS / attempt
    path.mkdir(parents=True)
    row = dict(attempt=attempt, experiment_id=args.experiment, model_name=run["model"],
               seed=run["seed"], learning_rate=run["lr"], batch_size=config["batch_size"],
               planned_epochs=config["epochs"], completed_epochs=0, optimizer="Adam",
               loss_function="WeightedCrossEntropyLoss" if use_weights else "CrossEntropyLoss",
               augmentation=run.get("augment", False),
               pretrained=run["model"] != "cnn", frozen_backbone=run["model"] == "frozen",
               run_status="failed")
    start = perf_counter()
    try:
        if (ROOT / "results/final_plan.json").exists():
            raise ValueError("Experiment decisions are locked for final evaluation.")
        require_frozen_test(args.freeze_commit)
        verify()
        device = select_device(args.device)
        seed_run(run["seed"], device)
        row["hardware"] = torch.cuda.get_device_name(device) if device.type == "cuda" else f"{platform.machine()} {device.type.upper()}"
        train_data, val_data = WasteDataset("train", augment=run.get("augment", False)), WasteDataset("val")
        weights = balanced_weights(train_data.labels) if use_weights else None
        write_json(path / "run.json", {
            **row, "command": shlex.join([sys.executable, "-m", "src.train", *sys.argv[1:]]),
            "freeze_commit": args.freeze_commit, "python": sys.version, "platform": platform.platform(),
            "device": str(device), "determinism_warn_only": device.type == "mps",
            "loss_weights_by_class": dict(zip(KEYS, weights.tolist())) if use_weights else None,
            "versions": {name: version(name) for name in ("torch", "torchvision", "numpy", "Pillow", "scikit-learn")},
            "split_sha256": hash_file(ROOT / "data/split_manifest.csv"),
            "config_sha256": hash_file(CONFIG),
        })
        row.update(train_samples=len(train_data), validation_samples=len(val_data))
        train_batches = loader(train_data, config["batch_size"], run["seed"], args.workers, True)
        val_batches = loader(val_data, config["batch_size"], run["seed"], args.workers, False)
        model = build_model(run["model"]).to(device)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=run["lr"])
        loss_fn = nn.CrossEntropyLoss(weight=weights.to(device) if use_weights else None)
        validation_loss_fn = nn.CrossEntropyLoss()
        best = -1.0
        for epoch in range(1, config["epochs"] + 1):
            train_loss, train_acc = train_epoch(model, train_batches, optimizer, loss_fn, device)
            val_loss, metrics, confidence, truth, predicted = validate_epoch(model, val_batches, validation_loss_fn, device)
            history = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, train_accuracy=train_acc,
                           val_accuracy=metrics["accuracy"], val_macro_f1=metrics["macro_f1"])
            write_csv(path / "history.csv", list(history), [history], mode="a")
            row["completed_epochs"] = epoch
            print(history, flush=True)
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                checkpoint = path / "best.pt"
                torch.save({"model": run["model"], "classes": KEYS, "state": model.state_dict(),
                            "threshold": val_threshold(confidence, truth, predicted),
                            "experiment": args.experiment, "seed": run["seed"],
                            "freeze_commit": args.freeze_commit}, checkpoint)
                row.update(best_epoch=epoch, best_validation_macro_f1=best,
                           best_validation_accuracy=metrics["accuracy"],
                           checkpoint_path=checkpoint.relative_to(ROOT).as_posix())
        row["run_status"] = "success"
    except BaseException as exc:
        row["notes"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        row["training_time"] = round(perf_counter() - start, 3)
        write_csv(LOG, LOG_FIELDS, [row], mode="a")
        metadata_file = path / "run.json"
        if metadata_file.is_file():
            write_json(metadata_file, json.loads(metadata_file.read_text()) | row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configuration = json.loads(CONFIG.read_text())
    parser.add_argument("experiment", choices=configuration["runs"] | configuration.get("optional_runs", {}))
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    train(parser.parse_args())
