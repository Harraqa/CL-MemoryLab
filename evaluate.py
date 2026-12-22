"""Recompute the final confusion matrix from a saved classifier and the official test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.datasets.incremental_loader import Benchmark, prepare
from src.datasets.transfer_features import SIDE, extract
from src.evaluation.metrics import assess
from src.models.dino import WEIGHTS_HASH, FrozenEncoder, get_weights
from src.models.resnet import make_model
from src.training.transfer import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--data", default="data")
    parser.add_argument(
        "--results",
        type=Path,
        help="Defaults to results next to the checkpoints folder",
    )
    parser.add_argument("--weights", type=Path, default=Path("transfer/weights"))
    parser.add_argument("--cache", type=Path, default=Path("repeat/feature-cache"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare every confusion cell with the saved run.",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    encoder = None
    previous = None
    for path in sorted(args.checkpoints):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        cfg = checkpoint["config"]
        key = (
            cfg["dataset"],
            cfg["model"],
            tuple(cfg["class_order"]),
            cfg.get("validation_per_class", 0),
        )
        if cfg["model"] == "dinov2_s14":
            if cfg["side"] != SIDE or cfg["encoder_sha256"] != WEIGHTS_HASH:
                raise ValueError(f"{path}: encoder mismatch")
            if encoder is None:
                encoder = FrozenEncoder(get_weights(args.weights), SIDE)
            if key != previous:
                _, test = prepare(args.data, cfg["dataset"])
                test_features, _ = extract(
                    encoder,
                    test.data,
                    np.arange(len(test)),
                    args.cache,
                    cfg["dataset"] + "-test",
                )
                mapped_y = np.argsort(cfg["class_order"])[test.targets]
                names = [test.classes[i] for i in cfg["class_order"]]
                previous = key
            if checkpoint["names"] != names:
                raise ValueError(f"{path}: label-order mismatch")
            row, cm = measure(
                checkpoint["state"], test_features, mapped_y, cfg["classes_per_task"]
            )
        else:
            if key != previous:
                bench = Benchmark(cfg, args.data)
                previous = key
            if checkpoint["names"] != bench.names:
                raise ValueError(f"{path}: label-order mismatch")
            net = make_model(cfg["model"], len(bench.names))
            net.load_state_dict(checkpoint["state"])
            row, cm = assess(
                net, bench, len(bench.names), cfg["classes_per_task"], "cpu"
            )
        if args.verify:
            results = args.results or path.parent.parent / "results"
            run = json.loads((results / f"{path.stem}.json").read_text())
            with np.load(results / f"{path.stem}.npz") as recorded:
                np.testing.assert_array_equal(cm, recorded[f"task{len(row)}"])
            np.testing.assert_allclose(row, run["accuracy_matrix"][-1], atol=0, rtol=0)
        split = "validation" if cfg.get("validation_per_class") else "test"
        print(
            f"{path.stem} | final accuracy {np.mean(row):.2%} | {cm.sum()} {split} images",
            flush=True,
        )


if __name__ == "__main__":
    main()
