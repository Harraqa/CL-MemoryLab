from torch import nn
from torchvision.models import resnet18
from .cnn import CompactCNN, SmallCNN


class CifarResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        base = resnet18(weights=None)
        base.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.features = nn.Sequential(*list(base.children())[:-1], nn.Flatten())
        self.head = nn.Linear(512, classes)

    def forward(self, x):
        return self.head(self.features(x))


MODEL_TYPES = ("cnn", "cnn32", "compact8", "compact32", "resnet18")


def model_input_size(name):
    return 8 if name in ("cnn", "compact8") else 32


def make_model(name, classes):
    if name in ("cnn", "cnn32"):
        return SmallCNN(classes, model_input_size(name))
    if name in ("compact8", "compact32"):
        return CompactCNN(classes, model_input_size(name))
    if name == "resnet18":
        return CifarResNet(classes)
    raise ValueError(f"Unknown model: {name}")
