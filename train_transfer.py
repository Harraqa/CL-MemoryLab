"""Run three matched, replay-free, class-incremental DINOv2 classifiers."""

import argparse
from pathlib import Path

import torch
import yaml

from src.datasets.transfer_features import SIDE, features_for
from src.evaluation.catalog import aggregate, frame, read_runs
from src.models.dino import FrozenEncoder, get_weights
from src.models.incremental_head import METHODS
from src.training.transfer import config, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ("cifar10", "cifar100")
    parser.add_argument("--datasets", nargs="+", choices=choices, default=choices)
    parser.add_argument("--data", default="data")
    parser.add_argument("--weights", type=Path, default=Path("transfer/weights"))
    parser.add_argument("--cache", type=Path, default=Path("repeat/feature-cache"))
    parser.add_argument("--output", type=Path, default=Path("repeat/transfer"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    encoder = FrozenEncoder(get_weights(args.weights), SIDE)
    size = sum(t.numel() * t.element_size() for t in encoder.parameters())
    for name in args.datasets:
        cfg = config(yaml.safe_load(Path(f"configs/{name}.yaml").read_text()))
        for sample in features_for(cfg, encoder, args.data, args.cache):
            for method in METHODS:
                train(cfg, method, *sample, size, args.output)
    results = args.output / "results"
    runs = frame(read_runs(results))
    runs.to_csv(results / "runs.csv", index=False)
    aggregate(runs).to_csv(results / "summary.csv", index=False)


if __name__ == "__main__":
    main()
