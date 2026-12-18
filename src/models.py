from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SimpleCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4),
        )


class FrozenResNet(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        for parameter in network.fc.parameters():
            parameter.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.network.eval()
        self.network.fc.train(mode)
        return self

    def forward(self, images):
        return self.network(images)


def build_model(kind, pretrained=True):
    if kind == "cnn":
        return SimpleCNN()
    if kind not in {"finetune", "frozen", "dropout"}:
        raise ValueError(f"Unknown model: {kind}")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    # Identity preserves the classifier parameter names for the comparison.
    drop = nn.Dropout(0.3) if kind == "dropout" else nn.Identity()
    model.fc = nn.Sequential(drop, nn.Linear(model.fc.in_features, 4))
    return FrozenResNet(model) if kind == "frozen" else model
