import numpy as np
from src.datasets.incremental_loader import resized

LOW_SIDE = 6
FULL_SIDE = 32


def record_type(side, classes):
    fields = [("image", "u1", (3, side, side))]
    if classes:
        fields.extend([("teacher", "<f2", (classes,)), ("learned", "u1")])
    return np.dtype(fields)


def encode(images, side, classes, teacher=None, learned=None):
    rows = np.zeros(len(images), dtype=record_type(side, classes))
    rows["image"] = resized(images, side).numpy()
    if classes:
        rows["teacher"] = teacher
        rows["learned"] = learned
    return rows
