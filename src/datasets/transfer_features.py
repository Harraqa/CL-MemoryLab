"""Reproducible, class-balanced subset and optional frozen-feature cache."""

import time
from pathlib import Path

import numpy as np
import torch

from src.datasets.incremental_loader import prepare
from src.models.dino import DIM, WEIGHTS_HASH

SEEDS = (11, 22, 33)
SHOTS = 50
SIDE = 112


def sample_indices(labels, order, seed):
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            rng.choice(np.flatnonzero(labels == label), SHOTS, replace=False)
            for label in order
        ]
    )


def extract(encoder, data, indices, cache, stem, batch_size=48):
    """The cache belongs to the benchmark. A learner only receives its current task."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f"{stem}-{SIDE}-{WEIGHTS_HASH[:12]}.npz"
    if file.exists():
        with np.load(file) as saved:
            if np.array_equal(indices, saved["ids"]) and saved["features"].shape == (
                len(indices),
                DIM,
            ):
                return saved["features"], float(saved["seconds"])
    features = np.empty((len(indices), DIM), dtype=np.float32)
    started = time.perf_counter()
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        images = torch.from_numpy(data[batch]).permute(0, 3, 1, 2)
        features[start : start + len(batch)] = encoder(images).cpu().numpy()
        if start % (batch_size * 40) == 0:
            print(f"{stem}: {start + len(batch)}/{len(indices)}", flush=True)
    elapsed = time.perf_counter() - started
    temp = file.with_suffix(".partial.npz")
    np.savez(temp, features=features, ids=indices, seconds=elapsed)
    temp.replace(file)
    print(f"{stem} completed in {elapsed:.1f} seconds", flush=True)
    return features, elapsed


def features_for(cfg, encoder, data_root, cache):
    name = cfg["dataset"]
    order = cfg["class_order"]
    train, test = prepare(data_root, name)
    names = [train.classes[c] for c in order]
    train_labels = np.asarray(train.targets)
    samples = {s: sample_indices(train_labels, order, s) for s in SEEDS}
    union = np.unique(np.concatenate(list(samples.values())))
    train_features, train_time = extract(
        encoder, train.data, union, cache, name + "-train"
    )
    test_features, test_time = extract(
        encoder, test.data, np.arange(len(test)), cache, name + "-test"
    )
    lookup = np.argsort(order)
    for seed, indices in samples.items():
        current = train_features[np.searchsorted(union, indices)]
        yield (
            seed,
            names,
            current,
            test_features,
            lookup[test.targets],
            {
                "union_train_images": len(union),
                "union_train_seconds": train_time,
                "test_images": len(test),
                "test_seconds": test_time,
            },
        )
