import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, ResNet18_Weights, densenet121, resnet18

from .common import CLASSES


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        previous = 3
        for channels in [16, 32, 64]:
            blocks.extend([nn.Conv2d(previous, channels, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
            previous = channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 3)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))


def build_model(name, pretrained=True):
    if name == "cnn":
        return SmallCNN()
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 3)
        return model
    if name == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)
        model.classifier = nn.Linear(model.classifier.in_features, 3)
        return model
    raise ValueError(f"Unknown model: {name}")


def target_layer(model, name):
    return {"cnn": lambda: model.features[6], "resnet18": lambda: model.layer4[-1].conv2,
            "densenet121": lambda: model.features.denseblock4.denselayer16.conv2}[name]()


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["classes"] != CLASSES:
        raise ValueError("Checkpoint class mapping is incompatible")
    model = build_model(checkpoint["model"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint
