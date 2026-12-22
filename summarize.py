import argparse
from pathlib import Path
from src.evaluation.catalog import read_runs, frame, aggregate


def main():
    p = argparse.ArgumentParser(
        description="Rebuild the run-level and across-seed tables."
    )
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    runs = frame(read_runs(args.results))
    if runs.empty:
        p.error("No completed run JSON files were found.")
    runs.to_csv(args.results / "runs.csv", index=False)
    aggregate(runs).to_csv(args.results / "summary.csv", index=False)
    print(f"Summarized {len(runs)} physical runs.")


if __name__ == "__main__":
    main()
