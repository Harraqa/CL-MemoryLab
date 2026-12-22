"""One class block at a time, equal examples per class, no replay or optimizer."""

import torch
from torch.nn import functional as F

METHODS = ("dino_centroid", "dino_lda", "dino_ridge", "dino_lda8")
LIMIT = 500_000


def state_bytes(state):
    return sum(
        v.numel() * v.element_size() for v in state.values() if torch.is_tensor(v)
    )


def _scatter(state):
    """Expand a packed symmetric matrix only for an update or a prediction."""
    dim = state["means"].shape[1]
    matrix = torch.empty(dim, dim, dtype=torch.float32)
    if state["method"] == "dino_lda8":
        i, j = torch.triu_indices(dim, dim, offset=1)
        matrix.diagonal().copy_(state["diag"])
        scale = state["diag"].sqrt()
        values = (state["corr"].float() / 127) * scale[i] * scale[j]
    else:
        i, j = torch.triu_indices(dim, dim)
        values = state["packed"]
    matrix[i, j] = matrix[j, i] = values
    return matrix


def _quantize(x):
    return (x.clamp(-1, 1) * 127).round().to(torch.int8)


def _low_memory_update(previous, x, means, shots):
    """Quantize after EVERY stage. Only scales and diagonal values remain FP32."""
    scales = means.abs().amax(1, keepdim=True).clamp_min(1e-12)
    codes = _quantize(means / scales)
    centered = (x - means[:, None]).flatten(0, 1)
    scatter = centered.T @ centered
    if previous is not None:
        codes = torch.cat([previous["means"], codes])
        scales = torch.cat([previous["scale"], scales])
        scatter += _scatter(previous)
    diag = scatter.diagonal().clone()
    sigma = diag.sqrt()
    dim = len(sigma)
    i, j = torch.triu_indices(dim, dim, offset=1)
    corr = _quantize(scatter[i, j] / (sigma[i] * sigma[j]).clamp_min(1e-12))
    return {
        "method": "dino_lda8",
        "shots": shots,
        "means": codes,
        "scale": scales,
        "diag": diag,
        "corr": corr,
    }


@torch.no_grad()
def update(previous, new_classes, method, shots):
    """Receive only new [classes, shots, dimension] rows, in incremental label order."""
    if method not in METHODS:
        raise ValueError(f"Unknown head {method}")
    if previous is not None and (method, shots) != (
        previous["method"],
        previous["shots"],
    ):
        raise ValueError("Method and class size must stay fixed within a run.")
    if new_classes.ndim != 3 or new_classes.shape[1] != shots or shots < 2:
        raise ValueError("Supply equal-sized blocks with at least two shots per class.")
    x = F.normalize(new_classes.float(), dim=-1)
    means = x.mean(1)
    if method == "dino_lda8":
        state = _low_memory_update(previous, x, means, shots)
    else:
        state = {
            "method": method,
            "shots": shots,
            "means": means
            if previous is None
            else torch.cat([previous["means"], means]),
        }
        if method != "dino_centroid":
            # Equal priors. For LDA, center each class before adding its scatter.
            rows = (x - means[:, None] if method == "dino_lda" else x).flatten(0, 1)
            dim = rows.shape[1]
            i, j = torch.triu_indices(dim, dim)
            packed = (rows.T @ rows)[i, j]
            if previous is not None:
                packed += previous["packed"]
            state["packed"] = packed
    if state_bytes(state) > LIMIT:
        raise ValueError("Persistent learner state exceeds the 0.5 MB cap.")
    return state


@torch.no_grad()
def linear_parameters(state):
    """Temporary inference parameters, rebuilt from the stored sufficient statistics."""
    means = state["means"]
    if state["method"] == "dino_centroid":
        return F.normalize(means, dim=1), means.new_zeros(len(means))
    if state["method"] == "dino_lda8":
        means = (means.float() / 127) * state["scale"]
    matrix = _scatter(state)
    # Fixed scale-aware regularizer. Equivalent to 50% spherical shrinkage
    # for the LDA decision rule, up to a common positive multiplier.
    matrix.diagonal().add_(matrix.diagonal().mean().clamp_min(1e-8))
    w = torch.linalg.solve(matrix, means.T).T
    if state["method"] in ("dino_lda", "dino_lda8"):
        factor = len(means) * (state["shots"] - 1)
        w = w * factor
        return w, -0.5 * (w * means).sum(1)
    return w * state["shots"], means.new_zeros(len(means))


@torch.no_grad()
def logits(state, features):
    w, b = linear_parameters(state)
    return F.linear(F.normalize(features.float(), dim=1), w, b)
