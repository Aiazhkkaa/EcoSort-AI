import torch

from src.common import KEYS
from src.dataset import PREPROCESS, rgb_image
from src.models import build_model


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != KEYS:
        raise ValueError("Checkpoint uses a different class mapping.")
    model = build_model(checkpoint["model"], pretrained=False)
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
def predict(model, image, device="cpu"):
    batch = PREPROCESS(rgb_image(image)).unsqueeze(0).to(device)
    return model(batch).softmax(dim=1)[0].tolist()
