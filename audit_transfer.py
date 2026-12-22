"""Audit final checkpoints against matched, offline FP64 fits and compare INT8 to FP32.

The batch fits see all sampled training classes at once, solely for verification.
They are not additional continual learners. Bytes count persistent head tensors.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from src.datasets.transfer_features import SIDE, features_for
from src.models.dino import FrozenEncoder, get_weights
from src.models.incremental_head import METHODS, logits, state_bytes
from src.training.transfer import config


def normalize(x):
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def batch_logits(method, train, test):
    """Independent NumPy reference with equal class sizes and equal priors."""
    x, z = normalize(train), normalize(test)
    classes, shots, dim = x.shape
    means = x.mean(axis=1)
    if method == "dino_centroid":
        return z @ normalize(means).T
    lda = method == "dino_lda"
    rows = (x - means[:, None] if lda else x).reshape(-1, dim)
    gram = rows.T @ rows
    gram += max(np.trace(gram) / dim, 1e-8) * np.eye(dim)
    if lda:
        cov = gram / (classes * (shots - 1))
        w = np.linalg.solve(cov, means.T)
        return z @ w - 0.5 * (means * w.T).sum(axis=1)
    if method == "dino_ridge":
        targets = np.repeat(np.eye(classes), shots, axis=0)
        return z @ np.linalg.solve(gram, rows.T @ targets)
    raise ValueError(method)


def audit(root, cfg, seed, names, train, test, truth, _timing):
    scores, sizes = {}, {}
    for method in METHODS:
        tag = f"{cfg['dataset']}-{cfg['model']}-{method}-s{seed}-b0.5"
        ckpt = torch.load(
            root / "checkpoints" / f"{tag}.pt", map_location="cpu", weights_only=True
        )
        state = ckpt["state"]
        if (ckpt["config"], ckpt["seed"], ckpt["names"], state["method"]) != (
            cfg,
            seed,
            names,
            method,
        ):
            raise ValueError(f"Mismatched checkpoint metadata for {tag}")
        scores[method] = logits(state, torch.from_numpy(test)).numpy()
        sizes[method] = state_bytes(state)

    for method, actual in scores.items():
        quantized = method == "dino_lda8"
        ref = scores["dino_lda"] if quantized else batch_logits(method, train, test)
        if not (np.isfinite(actual).all() and np.isfinite(ref).all()):
            raise ValueError(f"Nonfinite scores for {method}, seed {seed}")
        pred, expected = actual.argmax(1), ref.argmax(1)
        yield {
            "dataset": cfg["dataset"],
            "seed": seed,
            "method": method,
            "reference": "dino_lda_fp32" if quantized else "offline_batch_fp64",
            "test_images": len(truth),
            "disagreements": int((pred != expected).sum()),
            "agreement_pct": round(100 * (pred == expected).mean(), 6),
            "accuracy_pct": round(100 * (pred == truth).mean(), 6),
            "reference_accuracy_pct": round(100 * (expected == truth).mean(), 6),
            "max_abs_logit_diff": float(np.abs(actual - ref).max()),
            "state_bytes": sizes[method],
            "reference_state_bytes": sizes["dino_lda"] if quantized else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ("cifar10", "cifar100")
    parser.add_argument("--datasets", nargs="+", choices=choices, default=choices)
    parser.add_argument("--data", default="data")
    parser.add_argument("--root", type=Path, default=Path("transfer"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("repeat/feature-cache"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    encoder = FrozenEncoder(get_weights(args.weights or args.root / "weights"), SIDE)
    rows = []
    for name in args.datasets:
        cfg = config(yaml.safe_load(Path(f"configs/{name}.yaml").read_text()))
        for sample in features_for(cfg, encoder, args.data, args.cache):
            for row in audit(args.root, cfg, *sample):
                rows.append(row)
                print(
                    f"{name} s{row['seed']} {row['method']} vs {row['reference']} | "
                    f"agreement {row['agreement_pct']:.2f}% | max logit gap {row['max_abs_logit_diff']:.5g} | "
                    f"accuracy {row['accuracy_pct']:.2f}% vs {row['reference_accuracy_pct']:.2f}% | "
                    f"{row['state_bytes']} bytes",
                    flush=True,
                )
    output = args.output or args.root / "audit.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
