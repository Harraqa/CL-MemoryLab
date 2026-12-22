import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import yaml
from src.datasets.incremental_loader import Benchmark
from src.training.engine import METHODS, run
from src.models.resnet import MODEL_TYPES


def main():
    p = argparse.ArgumentParser(
        description="Run single-head class-incremental CIFAR experiments."
    )
    p.add_argument("--config", nargs="+", default=["configs/cifar10.yaml"])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["proposed"])
    p.add_argument("--seeds", nargs="+", type=int, default=[11])
    p.add_argument("--budgets", nargs="+", type=float, default=[0.5])
    p.add_argument("--data", default="data")
    p.add_argument("--output", default=".")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--epochs", type=int)
    p.add_argument("--model", choices=MODEL_TYPES)
    p.add_argument("--validation-per-class", type=int, metavar="N")
    p.add_argument("--replay-balance", type=float, metavar="STRENGTH")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for config in args.config:
        cfg = yaml.safe_load(Path(config).read_text())
        for key in ("epochs", "model", "validation_per_class", "replay_balance"):
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        bench = Benchmark(cfg, args.data)
        for seed in args.seeds:
            for method in args.methods:
                budgets = sorted(set(args.budgets))
                # One physical run for settings with identical learner state.
                if method in ("finetuning", "joint"):
                    budgets = [0]
                elif method == "ewc":
                    budgets = budgets[:1]
                for budget in budgets:
                    run(cfg, bench, method, seed, budget, args.output, args.device)


if __name__ == "__main__":
    main()
