from __future__ import annotations

import argparse
from pathlib import Path

from workupflow.baselines import run_baselines
from workupflow.training import TrainConfig, train_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WorkupFlow training/evaluation plus traditional baselines.")
    parser.add_argument("--dataset", required=True, help="Dataset config stem under configs/.")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-nfe", type=int, default=30)
    parser.add_argument("--eval-max-rows", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--baseline-models", nargs="+", default=["simple", "knn"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"{args.dataset}_workupflow"
    cfg = TrainConfig(
        dataset=args.dataset,
        run_name=run_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        eval_nfe=args.eval_nfe,
        eval_max_rows=args.eval_max_rows,
        max_batches=args.max_batches,
        max_valid_batches=args.max_valid_batches,
    )
    result = train_run(cfg, evaluate_after=True)
    baseline_dir = Path(args.output_dir) / f"{args.dataset}_traditional_baselines"
    run_baselines(args.dataset, args.baseline_models, baseline_dir, max_rows=args.eval_max_rows)
    print(result["run_dir"])


if __name__ == "__main__":
    main()
