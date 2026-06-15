from __future__ import annotations

import argparse
from pathlib import Path

from workupflow.constraints import ClinicalConstraintEngine
from workupflow.data import prepare_data
from workupflow.evaluation import evaluate_model
from workupflow.training import load_trained_model, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample imputations from a trained WorkupFlow run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--n-imputations", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--nfe", type=int, default=30)
    parser.add_argument("--scenarios", nargs="+", default=["mixed"], help="Holdout scenarios: mixed cell panel mar.")
    parser.add_argument("--holdout-rates", nargs="+", type=float, default=[0.2])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, cfg, pre, run_cfg = load_trained_model(args.run_dir, checkpoint=args.checkpoint)
    root = Path(run_cfg.get("project_root", args.run_dir.parents[1]))
    _, _, splits = prepare_data(cfg.name, root=root, seed=int(run_cfg["train_config"].get("seed", 7)))
    engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    device = resolve_device(args.device)
    report = evaluate_model(
        model,
        splits[args.split],
        splits["train"],
        cfg,
        pre,
        engine,
        args.run_dir,
        split_name=args.split,
        batch_size=args.batch_size,
        device=device,
        nfe=args.nfe,
        max_rows=args.max_rows,
        n_imputations=args.n_imputations,
        scenarios=args.scenarios,
        holdout_rates=args.holdout_rates,
    )
    print({"output_dir": str(args.run_dir), **report["summary"]})


if __name__ == "__main__":
    main()
