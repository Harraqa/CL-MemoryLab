import json
from pathlib import Path

import pandas as pd

LABELS = {
    "finetuning": "Fine-tuning",
    "ewc": "Online EWC",
    "replay": "Experience replay",
    "der": "Dark experience replay",
    "proposed": "Mixed-resolution replay",
    "joint": "Joint reference",
    "input_replay": "8-pixel replay control",
    "replay16": "16-pixel replay",
    "balanced_replay": "Class-balanced 8-pixel replay",
    "dino_centroid": "Cosine prototypes",
    "dino_lda": "Regularized LDA",
    "dino_lda8": "LDA · 8-bit storage",
    "dino_ridge": "Ridge regression",
}


def read_runs(root):
    return [json.loads(p.read_text()) for p in sorted(Path(root).glob("*.json"))]


def frame(runs):
    rows = []
    for r in runs:
        last = r["stages"][-1]
        rows.append(
            dict(
                run=r["id"],
                dataset=r["config"]["dataset"],
                model=r["config"]["model"],
                epochs=r["config"]["epochs"],
                method=r["method"],
                seed=r["seed"],
                budget_mb=r["budget_mb"],
                **{
                    k: last[k]
                    for k in (
                        "average_accuracy",
                        "forgetting",
                        "backward_transfer",
                        "stability",
                        "plasticity",
                        "auxiliary_bytes",
                        "replay_records",
                    )
                },
                training_seconds=sum(s["seconds"] for s in r["stages"]),
                peak_auxiliary_bytes=max(s["auxiliary_bytes"] for s in r["stages"]),
            )
        )
    return pd.DataFrame(rows)


def eligible(df, budget):
    independent = df.method.isin(["finetuning", "ewc"]) & (
        df.peak_auxiliary_bytes <= budget * 1e6
    )
    return df[(df.method == "joint") | independent | (df.budget_mb == budget)]


def aggregate(df):
    metrics = [
        "average_accuracy",
        "forgetting",
        "backward_transfer",
        "stability",
        "plasticity",
        "training_seconds",
        "auxiliary_bytes",
        "replay_records",
        "peak_auxiliary_bytes",
    ]
    keys = ["dataset", "model", "epochs", "method", "budget_mb"]
    g = df.groupby(keys)
    stats = g[metrics].agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    return stats.join(g["seed"].nunique().rename("seeds")).reset_index()
