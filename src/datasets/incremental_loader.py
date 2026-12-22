"""Official train/test splits and a class-order mapping shared by all methods."""

from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.datasets.utils import download_url, extract_archive, check_integrity
from src.models.resnet import model_input_size


def prepare(root, dataset):
    cls = {"cifar10": CIFAR10, "cifar100": CIFAR100}[dataset]
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    if not (root / cls.base_folder).is_dir():
        archive = root / cls.filename
        if not check_integrity(str(archive), cls.tgz_md5):
            url = f"https://cave.cs.toronto.edu/kriz/{cls.filename}"
            download_url(url, str(root), cls.filename, cls.tgz_md5)
        extract_archive(str(archive), str(root))
    return cls(root, train=True), cls(root, train=False)


def resized(images, size):
    """NCHW uint8 -> NCHW uint8. Common resampling for storage and inputs."""
    if images.shape[-1] == size:
        return images.contiguous()
    return (
        F.interpolate(
            images.float(),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .round()
        .clamp(0, 255)
        .byte()
    )


class Benchmark:
    def __init__(self, cfg, root="data"):
        train, test = prepare(root, cfg["dataset"])
        self.order = cfg["class_order"]
        if sorted(self.order) != list(range(len(train.classes))):
            raise ValueError("class_order must be a permutation of all CIFAR labels")
        self.names = [train.classes[c] for c in self.order]
        lookup = np.argsort(self.order)
        self.train_y = torch.from_numpy(lookup[train.targets])
        self.test_y = torch.from_numpy(lookup[test.targets])
        self.images = torch.from_numpy(train.data).permute(0, 3, 1, 2).contiguous()
        self.size = model_input_size(cfg["model"])
        evaluation_images = torch.from_numpy(test.data).permute(0, 3, 1, 2)
        validation_count = cfg.get("validation_per_class", 0)
        if not isinstance(validation_count, int) or not 0 <= validation_count < int(
            torch.bincount(self.train_y).min()
        ):
            raise ValueError(
                "Validation count must leave training examples for every class"
            )
        if validation_count:
            rng = np.random.default_rng(2026)
            validation = np.concatenate(
                [
                    rng.permutation(np.flatnonzero(self.train_y.numpy() == label))[
                        :validation_count
                    ]
                    for label in range(len(self.names))
                ]
            )
            keep = torch.ones(len(self.train_y), dtype=torch.bool)
            keep[validation] = False
            evaluation_images = self.images[validation]
            self.test_y = self.train_y[validation]
            self.images = self.images[keep]
            self.train_y = self.train_y[keep]
        self.train_x = self.views(self.images)
        self.test_x = self.views(evaluation_images)

    def views(self, images):
        return torch.cat([resized(chunk, self.size) for chunk in images.split(512)])


def normal(images, device):
    return images.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
