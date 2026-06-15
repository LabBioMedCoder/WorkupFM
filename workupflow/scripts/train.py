from __future__ import annotations

import argparse

from workupflow.training import TrainConfig, train_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WorkupFlow for EHR imputation.")
    parser.add_argument("--dataset", required=True, help="Dataset config stem under configs/, e.g. my_dataset for configs/my_dataset.yaml.")
    parser.add_argument("--run-name", default="workupflow_run")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-prototypes", type=int, default=6)
    parser.add_argument("--modulation", choices=["film", "adapter", "mixture"], default="film")
    parser.add_argument("--gumbel-temperature", type=float, default=0.7)
    parser.add_argument("--gumbel-temperature-start", type=float, default=1.0)
    parser.add_argument("--point-blend-alpha", type=float, default=0.65)
    parser.add_argument("--no-self-anchor", action="store_false", dest="use_self_anchor")
    parser.add_argument("--anchor-noise-scale", type=float, default=0.12)
    parser.add_argument("--no-balance-prototypes", action="store_false", dest="balance_prototypes")
    parser.add_argument("--sinkhorn-iters", type=int, default=3)
    parser.add_argument("--no-workup-prototypes", action="store_false", dest="use_workup_prototypes")
    parser.add_argument("--no-pme-metadata", action="store_false", dest="use_pme_metadata")
    parser.add_argument("--no-prototype-modulation", action="store_false", dest="use_prototype_modulation")
    parser.add_argument("--holdout-rate", type=float, default=0.2)
    parser.add_argument("--lambda-clinical", type=float, default=0.05)
    parser.add_argument("--lambda-point", type=float, default=0.7)
    parser.add_argument("--point-huber-mix", type=float, default=0.5)
    parser.add_argument("--point-huber-delta", type=float, default=1.0)
    parser.add_argument("--clinical-bound-weight", type=float, default=1.0)
    parser.add_argument("--lambda-distribution", type=float, default=0.005)
    parser.add_argument("--lambda-correlation", type=float, default=0.005)
    parser.add_argument("--lambda-cat-ce", type=float, default=1.0)
    parser.add_argument("--lambda-cat-cls", type=float, default=1.5)
    parser.add_argument("--cat-class-weight-mode", choices=["none", "balanced", "effective"], default="effective")
    parser.add_argument("--cat-focal-gamma", type=float, default=1.0)
    parser.add_argument("--lambda-workup-usage", type=float, default=0.1)
    parser.add_argument("--lambda-workup-entropy", type=float, default=2.0)
    parser.add_argument("--checkpoint-score-mode", choices=["loss", "balanced_metric"], default="balanced_metric")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--eval-nfe", type=int, default=30)
    parser.add_argument("--eval-max-rows", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=20, help="Print batch progress every N batches; 0 disables batch logs.")
    parser.add_argument("--quiet", action="store_true", help="Disable progress output.")
    parser.add_argument("--no-evaluate-after", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(**{k: v for k, v in vars(args).items() if k != "no_evaluate_after"})
    result = train_run(cfg, evaluate_after=not args.no_evaluate_after)
    print(result["run_dir"])


if __name__ == "__main__":
    main()
