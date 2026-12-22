import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from src.datasets.incremental_loader import normal
from src.models.resnet import make_model
from src.methods.ewc import OnlineEWC
from src.methods.der import dark_loss
from src.methods.proposed_method import hybrid_loss
from src.methods.replay import replay_loss
from src.methods.finetuning import supervised
from src.memory.buffer import Buffer, LABEL_REPLAY_SIDES
from src.evaluation.metrics import assess, summarize

METHODS = (
    "finetuning",
    "ewc",
    "replay",
    "der",
    "proposed",
    "joint",
    "input_replay",
    "replay16",
    "balanced_replay",
)


def train_stage(cfg, bench, model, method, seed, start, step, device, memory, ewc, rng):
    learned = start + step
    classes = len(bench.names)
    indices = torch.where(
        (bench.train_y >= (0 if method == "joint" else start))
        & (bench.train_y < learned)
    )[0]
    generator = torch.Generator().manual_seed(seed * 1000 + start)
    loader = DataLoader(
        range(len(indices)),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=generator,
    )
    teacher = np.zeros((len(indices), classes), np.float16) if method == "der" else None
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    tic = time.perf_counter()
    # Optimizer state is task-local for all methods.
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    model.train()
    for epoch in range(cfg["epochs"]):
        for ix in loader:
            ids = indices[ix]
            x = normal(bench.train_x[ids], device)
            y = bench.train_y[ids].to(device)
            old = (
                memory.sample(len(ids), rng, bench.size) if memory is not None else None
            )
            if old is not None:
                rx, ry, targets, widths = old
                inputs = torch.cat((x, normal(rx, device)))
            else:
                inputs = x
            logits = model(inputs)
            loss = supervised(logits[: len(x)], y, learned)
            if method == "der" and epoch == cfg["epochs"] - 1:
                teacher[ix.numpy()] = logits[: len(x)].detach().cpu().numpy()
            if ewc is not None:
                loss = loss + 0.5 * cfg["ewc_lambda"] * ewc.penalty(model)
            if old is not None:
                old_logits = logits[len(x) :]
                if method in LABEL_REPLAY_SIDES:
                    old_loss = replay_loss(old_logits, ry.to(device), learned)
                    if method == "balanced_replay":
                        # Interpolate between equal group weights and equal per-class weights.
                        strength = cfg.get("replay_balance", 1.0)
                        old_weight = step * (start / step) ** strength
                        loss = (step * loss + old_weight * old_loss) / (
                            step + old_weight
                        )
                    else:
                        loss = loss + old_loss
                elif method == "der":
                    loss += cfg["alpha"] * dark_loss(
                        old_logits, targets.to(device), widths.to(device)
                    )
                else:
                    loss += hybrid_loss(
                        old_logits,
                        ry.to(device),
                        learned,
                        targets.to(device),
                        widths.to(device),
                        cfg["alpha"],
                    )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    if ewc is not None:
        chosen = rng.choice(
            indices.numpy(), min(len(indices), cfg["fisher_samples"]), replace=False
        )
        ewc.update(
            model,
            normal(bench.train_x[chosen], device),
            bench.train_y[chosen].to(device),
            learned,
            cfg["fisher_decay"],
        )
    features = None
    if method == "proposed":
        embeddings, targets = [], []
        with torch.inference_mode():
            for ids in indices.split(512):
                h = model.features(normal(bench.train_x[ids], device))
                embeddings.append(h.cpu().numpy())
                targets.append(model.head(h).cpu().numpy().astype(np.float16))
        features, teacher = np.concatenate(embeddings), np.concatenate(targets)
    if memory is not None:
        memory.update(
            bench.images[indices],
            bench.train_y[indices].numpy(),
            learned,
            rng,
            features,
            teacher,
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    return elapsed, len(indices)


def run(cfg, bench, method, seed, budget_mb, output=".", device="cpu"):
    root = Path(output)
    budget = int(budget_mb * 1_000_000)
    if method not in METHODS or budget < 0:
        raise ValueError("Invalid method or budget")
    if not 0 <= cfg.get("replay_balance", 1.0) <= 1:
        raise ValueError("Replay balance must be between 0 and 1")
    tag = f"{cfg['dataset']}-{cfg['model']}-{method}-s{seed}-b{budget_mb:g}"
    paths = {key: root / key for key in ("results", "checkpoints", "experiments")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    classes, step = len(bench.names), cfg["classes_per_task"]
    if classes % step or cfg["epochs"] < 1:
        raise ValueError("Use equal task sizes and at least one epoch")
    model = make_model(cfg["model"], classes).to(device)
    ewc = OnlineEWC(model, budget) if method == "ewc" else None
    memory = (
        Buffer(budget, classes, method)
        if method in LABEL_REPLAY_SIDES or method in ("der", "proposed")
        else None
    )
    rows, history, matrices = [], [], []
    writer = SummaryWriter(str(paths["experiments"] / tag))
    try:
        for start in range(0, classes, step):
            learned = start + step
            if method == "joint":
                torch.manual_seed(seed)
                model = make_model(cfg["model"], classes).to(device)
            elapsed, count = train_stage(
                cfg, bench, model, method, seed, start, step, device, memory, ewc, rng
            )
            row, cm = assess(model, bench, learned, step, device)
            rows.append(row)
            matrices.append(cm)
            aux = (
                len(memory.blob)
                if memory is not None
                else ewc.required
                if ewc is not None
                else 0
            )
            stats = dict(
                task=len(rows),
                learned_classes=learned,
                train_images=count,
                seconds=elapsed,
                auxiliary_bytes=aux,
                replay_records=sum(len(g[2]) for g in memory.groups())
                if memory is not None
                else 0,
                **summarize(rows),
            )
            history.append(stats)
            for key, value in stats.items():
                if value is not None:
                    writer.add_scalar(key, value, len(rows))
            writer.flush()
        result = dict(
            id=tag,
            config=cfg,
            method=method,
            seed=seed,
            budget_mb=budget_mb,
            names=bench.names,
            accuracy_matrix=rows,
            stages=history,
            device=device,
            python=platform.python_version(),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            model_bytes=sum(
                v.numel() * v.element_size() for v in model.state_dict().values()
            ),
        )
        torch.save(
            dict(state=model.cpu().state_dict(), config=cfg, names=bench.names),
            paths["checkpoints"] / f"{tag}.pt",
        )
        np.savez_compressed(
            paths["results"] / f"{tag}.npz",
            **{f"task{i + 1}": v for i, v in enumerate(matrices)},
        )
        dest = paths["results"] / f"{tag}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        os.replace(tmp, dest)
        print(
            f"{tag}: accuracy {history[-1]['average_accuracy']:.4f}, training {sum(s['seconds'] for s in history):.1f}s",
            flush=True,
        )
        return result
    finally:
        writer.close()
