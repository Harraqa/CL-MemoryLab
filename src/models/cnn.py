from torch import nn


class SmallCNN(nn.Module):
    """Two convolutional layers with the same head at either input resolution."""

    def __init__(self, classes, input_size=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(12, 20, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(320, 48),
            nn.ReLU(),
        )
        if input_size == 32:
            self.features.insert(5, nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Linear(48, classes)

    def forward(self, x):
        return self.head(self.features(x))


class CompactCNN(nn.Module):
    """Native-resolution CNN with three convolutional blocks and max pooling."""

    def __init__(self, classes, input_size):
        super().__init__()
        stride = 2 if input_size == 32 else 1
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        return self.head(self.features(x))
