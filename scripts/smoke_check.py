"""Verify model code using development data only, without updating weights."""
from pathlib import Path
import io
import tempfile

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.prepare_realwaste import verify
from src.common import KEYS, ROOT
from src.dataset import PREPROCESS, WasteDataset, rgb_image
from src.inference import load_checkpoint, predict
from src.models import build_model
from src.train import balanced_weights


def main():
    verify()
    torch.set_num_threads(2)
    dataset = WasteDataset("train")
    images, labels = next(iter(DataLoader(dataset, batch_size=2)))
    assert images.shape == (2, 3, 224, 224)
    assert labels.shape == (2,) and labels.dtype == torch.long
    validation = WasteDataset("val")
    assert torch.equal(validation[0][0], validation[0][0])
    for split in ("val", "test"):
        try:
            WasteDataset(split, augment=True)
        except ValueError as exc:
            assert "only allowed for training" in str(exc)
        else:
            raise AssertionError("Evaluation accepted random augmentation")
    augmented = WasteDataset("train", augment=True)
    torch.manual_seed(42)
    first = augmented[0][0]
    torch.manual_seed(42)
    assert torch.equal(first, augmented[0][0]) and first.shape == images[0].shape
    with Image.open(ROOT / dataset.rows[0]["relative_path"]) as original:
        for fmt in ("JPEG", "PNG", "HEIF"):
            buffer = io.BytesIO()
            original.convert("RGB").save(buffer, format=fmt)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                tensor = PREPROCESS(rgb_image(decoded))
                assert tensor.shape == (3, 224, 224) and tensor.isfinite().all()
    weights = balanced_weights(dataset.labels)
    counts = torch.bincount(torch.tensor(dataset.labels))
    assert torch.allclose(weights * counts, torch.full((4,), len(dataset) / 4))
    for kind in ("cnn", "finetune", "frozen", "dropout"):
        model = build_model(kind).eval()
        with torch.inference_mode():
            logits = model(images)
            assert logits.shape == (2, 4)
            assert nn.CrossEntropyLoss()(logits, labels).isfinite()
            assert nn.CrossEntropyLoss(weight=weights)(logits, labels).isfinite()
        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{kind}: {tuple(logits.shape)}, {params:,} total / {trainable:,} trainable")
        if kind == "frozen":
            model.train()
            batch_norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
            before = [layer.running_mean.clone() for layer in batch_norms]
            assert trainable == 2052 and all(not layer.training for layer in batch_norms)
            with torch.no_grad():
                model(images)
            assert all(torch.equal(a, b.running_mean) for a, b in zip(before, batch_norms))
        if kind == "dropout":
            dropout = model.fc[0]
            sample = torch.ones(8, 512)
            assert torch.equal(dropout(sample), sample)
            dropout.train()
            assert (dropout(sample) == 0).any()
            dropout.eval()
        if kind == "cnn":
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "smoke.pt"
                torch.save({"model": kind, "classes": KEYS, "state": model.state_dict()}, path)
                reloaded, _ = load_checkpoint(path)
                with Image.open(Path(dataset.rows[0]["relative_path"])) as image:
                    probability = predict(reloaded, image)
                assert torch.allclose(torch.tensor(probability), logits[0].softmax(0), atol=1e-6)
    print("Checks passed. No optimizer steps, test images or saved experimental results.")


if __name__ == "__main__":
    main()
