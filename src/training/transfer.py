"""Class-incremental evaluation of fixed encoders with separately learned heads."""

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from src.datasets.transfer_features import SHOTS, SIDE
from src.evaluation.metrics import summarize
from src.models.dino import WEIGHTS_HASH
from src.models.incremental_head import LIMIT, logits, state_bytes, update


def config(cfg):
    """Reuse the actual benchmark ordering, but no SGD hyperparameters."""
    return {
        "dataset": cfg["dataset"],
        "model": "dinov2_s14",
        "epochs": 1,
        "class_order": cfg["class_order"],
        "classes_per_task": cfg["classes_per_task"],
        "shots": SHOTS,
        "side": SIDE,
        "encoder_sha256": WEIGHTS_HASH,
        "frozen": True,
        "regularization": "mean_diagonal_for_lda_and_ridge",
    }


def measure(state, test_x, test_y, step):
    """Single-head predictions over all seen classes, without test-time task IDs."""
    n = len(state["means"])
    ids = test_y < n
    truth = test_y[ids]
    pred = logits(state, torch.from_numpy(test_x[ids])).argmax(1).numpy()
    counts = np.bincount(n * truth + pred, minlength=n * n).reshape(n, n)
    hits = np.diag(counts).reshape(-1, step).sum(1)
    totals = counts.sum(1).reshape(-1, step).sum(1)
    return (hits / totals).tolist(), counts


def train(
    cfg, method, seed, names, train_x, test_x, test_y, extraction, encoder_bytes, output
):
    tag = f"{cfg['dataset']}-{cfg['model']}-{method}-s{seed}-b0.5"
    output = Path(output)
    for folder in ("results", "checkpoints"):
        (output / folder).mkdir(exist_ok=True, parents=True)
    step = cfg["classes_per_task"]
    if len(names) % step or len(names) != len(train_x):
        raise ValueError("Check class order and task size.")
    state = None
    rows, stages, counts = [], [], {}
    for start in range(0, len(names), step):
        # The learner has no access to the benchmark cache or to earlier inputs.
        block = torch.from_numpy(train_x[start : start + step])
        t0 = time.perf_counter()
        state = update(state, block, method, cfg["shots"])
        elapsed = time.perf_counter() - t0
        row, cm = measure(state, test_x, test_y, step)
        rows.append(row)
        counts[f"task{len(rows)}"] = cm
        stages.append(
            dict(
                task=len(rows),
                learned_classes=start + step,
                train_images=step * cfg["shots"],
                seconds=elapsed,
                auxiliary_bytes=state_bytes(state),
                replay_records=0,
                **summarize(rows),
            )
        )
    record = {
        "id": tag,
        "config": cfg,
        "method": method,
        "seed": seed,
        "budget_mb": LIMIT / 1e6,
        "names": names,
        "accuracy_matrix": rows,
        "stages": stages,
        "device": "cpu",
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "encoder_bytes": encoder_bytes,
        "model_bytes": encoder_bytes,
        "extraction": extraction,
        "timing_scope": "Stage seconds cover updating persistent statistics only. Extraction is shared. Inference includes solving the head.",
    }
    torch.save(
        {"state": state, "config": cfg, "names": names, "seed": seed},
        output / "checkpoints" / f"{tag}.pt",
    )
    np.savez_compressed(output / "results" / f"{tag}.npz", **counts)
    dest = output / "results" / f"{tag}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(dest)
    print(
        f"{tag} | {stages[-1]['average_accuracy']:.2%} | {state_bytes(state)} bytes",
        flush=True,
    )
    return record
