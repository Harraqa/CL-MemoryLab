"""One packed byte string is the entire persistent replay state."""

import struct
import numpy as np
import torch
from .compression import FULL_SIDE, LOW_SIDE, encode, record_type
from .sample_selection import diverse_order, spaced
from src.datasets.incremental_loader import resized

# Class ID, spatial side, record count; an empty group occupies zero bytes.
HEADER = struct.Struct("<BBI")
LABEL_REPLAY_SIDES = {
    "input_replay": 8,
    "balanced_replay": 8,
    "replay16": 16,
    "replay": FULL_SIDE,
}


class Buffer:
    def __init__(self, budget, classes, method):
        self.budget = budget
        self.method = method
        self.columns = 0 if method in LABEL_REPLAY_SIDES else classes
        self.blob = b""

    @property
    def primary_side(self):
        return LABEL_REPLAY_SIDES.get(self.method, FULL_SIDE)

    def groups(self):
        pos = 0
        while pos < len(self.blob):
            label, side, count = HEADER.unpack_from(self.blob, pos)
            pos += HEADER.size
            rows = np.frombuffer(self.blob, record_type(side, self.columns), count, pos)
            yield label, side, rows
            pos += rows.nbytes

    def quotas(self, allowance, available):
        high_cost = record_type(self.primary_side, self.columns).itemsize
        if self.method != "proposed":
            return min(available, max(0, allowance - HEADER.size) // high_cost), 0
        low_cost = record_type(LOW_SIDE, self.columns).itemsize
        usable = max(0, allowance - 2 * HEADER.size)
        # Reserve one fifth of the per-class bytes for uncertain full-size images.
        high = min(available, (usable // 5) // high_cost)
        low = min(available - high, (usable - high * high_cost) // low_cost)
        high += min(
            available - high - low,
            (usable - high * high_cost - low * low_cost) // high_cost,
        )
        return high, low

    def update(self, raw, labels, learned, rng, features=None, teacher=None):
        allowance = self.budget // learned
        chunks = []

        def write(label, side, rows):
            if len(rows):
                chunks.extend(
                    (HEADER.pack(int(label), side, len(rows)), rows.tobytes())
                )

        # Once the previous task closes, only these packed records are available.
        for label, side, rows in self.groups():
            high, low = self.quotas(allowance, 2**31)
            keep = min(len(rows), high if side == self.primary_side else low)
            chosen = (
                spaced(len(rows), keep)
                if self.method == "proposed"
                else rng.choice(len(rows), keep, replace=False)
            )
            write(label, side, rows[chosen])

        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            high, low = self.quotas(allowance, len(members))
            if self.method == "proposed":
                logits = teacher[members, :learned].astype(np.float32)
                top = np.partition(logits, -2, axis=1)[:, -2:]
                ranked = members[np.argsort(top[:, 1] - top[:, 0], kind="stable")]
                full = ranked[:high]
                pool = ranked[high:]
                if low:
                    ordered = pool[diverse_order(features[pool])]
                    small = ordered[spaced(len(pool), low)]
                else:
                    small = pool[:0]
            else:
                full = rng.choice(members, high, replace=False)
                small = members[:0]
            for side, ids in ((self.primary_side, full), (LOW_SIDE, small)):
                if len(ids):
                    targets = None if teacher is None else teacher[ids]
                    write(
                        label,
                        side,
                        encode(raw[ids], side, self.columns, targets, learned),
                    )
        self.blob = b"".join(chunks)
        assert len(self.blob) <= self.budget

    def sample(self, count, rng, size):
        groups = list(self.groups())
        lengths = np.array([len(rows) for _, _, rows in groups])
        if not len(lengths):
            return None
        ends = lengths.cumsum()
        ids = np.sort(rng.choice(ends[-1], size=min(count, ends[-1]), replace=False))
        images, labels, teachers, widths = [], [], [], []
        for end, (label, side, rows) in zip(ends, groups):
            start = end - len(rows)
            a, b = np.searchsorted(ids, (start, end))
            if b <= a:
                continue
            batch = rows[ids[a:b] - start]
            images.append(resized(torch.from_numpy(batch["image"].copy()), size))
            labels.extend([label] * len(batch))
            if self.columns:
                teachers.append(torch.from_numpy(batch["teacher"].astype("float32")))
                widths.extend(batch["learned"].tolist())
        return (
            torch.cat(images),
            torch.tensor(labels),
            torch.cat(teachers) if teachers else None,
            torch.tensor(widths),
        )
