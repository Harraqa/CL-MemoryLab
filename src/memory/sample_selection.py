import numpy as np


def diverse_order(features):
    axis = features.var(axis=0).argmax()
    return np.argsort(features[:, axis], kind="stable")


def spaced(count, keep):
    if not keep:
        return np.empty(0, dtype=np.int64)
    return ((np.arange(keep) + 0.5) * count / keep).astype(np.int64)
