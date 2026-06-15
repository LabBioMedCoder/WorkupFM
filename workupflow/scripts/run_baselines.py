from __future__ import annotations

import argparse
from pathlib import Path

from workupflow.baselines import run_baselines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run traditional imputation baselines.")
    parser.add_argument("--dataset", required=True, help="Dataset config stem under configs/.")
    parser.add_argument("--models", nargs="+", default=["simple", "knn", "iterative_bayes", "mice", "mice_pmm", "extra_trees"])
    parser.add_argument("--output-dir", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--suite-name", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir / (args.suite_name or f"{args.dataset}_baselines")
    summary = run_baselines(args.dataset, args.models, out, seed=args.seed, max_rows=args.max_rows)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
