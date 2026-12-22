import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from src.datasets.incremental_loader import normal


@torch.inference_mode()
def assess(model, bench, learned, task_size, device):
    model.eval()
    subset = bench.test_y < learned
    predictions = [
        model(normal(x, device))[:, :learned].argmax(1).cpu()
        for x in bench.test_x[subset].split(512)
    ]
    cm = confusion_matrix(
        bench.test_y[subset].numpy(),
        torch.cat(predictions).numpy(),
        labels=np.arange(learned),
    )
    hits = cm.diagonal().reshape(-1, task_size).sum(1)
    totals = cm.sum(1).reshape(-1, task_size).sum(1)
    return (hits / totals).tolist(), cm


def summarize(rows):
    final = np.array(rows[-1], dtype=float)
    k = len(final) - 1
    stats = dict(
        average_accuracy=final.mean(),
        plasticity=final[-1],
        stability=None,
        forgetting=None,
        backward_transfer=None,
    )
    if k:
        peaks = [max(rows[t][j] for t in range(j, k)) for j in range(k)]
        diagonal = [rows[j][j] for j in range(k)]
        stats.update(
            stability=final[:-1].mean(),
            forgetting=np.mean(peaks - final[:-1]),
            backward_transfer=np.mean(final[:-1] - diagonal),
        )
    return stats
