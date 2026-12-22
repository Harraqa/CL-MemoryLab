import numpy as np


def diverse_order(features):
    """Sort along the coordinate with highest within-class embedding variance."""
    axis = features.var(axis=0).argmax()
    return np.argsort(features[:, axis], kind="stable")


def spaced(count, keep):
    """Select the middle rank of each of 'keep' equal-sized strata."""
    if not keep:
        return np.empty(0, dtype=np.int64)
    return ((np.arange(keep) + 0.5) * count / keep).astype(np.int64)
