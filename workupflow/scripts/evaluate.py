from __future__ import annotations

import argparse
from pathlib import Path

from workupflow.constraints import ClinicalConstraintEngine
from workupflow.data import prepare_data
from workupflow.evaluation import evaluate_model
from workupflow.training import load_trained_model, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained WorkupFlow run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--nfe", type=int, default=30)
    parser.add_argument("--n-imputations", type=int, default=1)
    parser.add_argument("--scenarios", nargs="+", default=["mixed"], help="Holdout scenarios: mixed cell panel mar.")
    parser.add_argument("--holdout-rates", nargs="+", type=float, default=[0.2])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Write evaluation outputs here instead of overwriting --run-dir.")
    parser.add_argument(
        "--cat-only-composer",
        action="store_true",
        help="Use feature-wise categorical composer; continuous composer stays off unless --cont-composer is set.",
    )
    parser.add_argument(
        "--cont-composer",
        choices=["auto", "off", "greedy", "guarded", "clinical_safe", "split_clinical_safe"],
        default="auto",
        help=(
            "Continuous composer mode. auto preserves legacy behavior; guarded enables "
            "feature-wise risk-gated continuous calibration; clinical_safe also gates "
            "post-projection clinical and distribution metrics; split_clinical_safe "
            "keeps categorical calibration on train while calibrating continuous choices on valid."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, cfg, pre, run_cfg = load_trained_model(args.run_dir, checkpoint=args.checkpoint)
    from pathlib import Path

    root = Path(run_cfg.get("project_root", args.run_dir.parents[1]))
    if not (root / "configs").exists():
        cwd = Path.cwd()
        root = cwd if (cwd / "configs").exists() else args.run_dir.parents[1]
    _, _, splits = prepare_data(cfg.name, root=root, seed=int(run_cfg["train_config"].get("seed", 7)))
    calibration_split = splits["valid"] if args.split == "test" else splits["train"]
    engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    device = resolve_device(args.device)
    output_dir = args.output_dir or args.run_dir
    report = evaluate_model(
        model,
        splits[args.split],
        splits["train"],
        cfg,
        pre,
        engine,
        output_dir,
        split_name=args.split,
        batch_size=args.batch_size,
        device=device,
        nfe=args.nfe,
        max_rows=args.max_rows,
        n_imputations=args.n_imputations,
        scenarios=args.scenarios,
        holdout_rates=args.holdout_rates,
        cat_only_composer=args.cat_only_composer,
        cont_composer=args.cont_composer,
        calibration_split=calibration_split,
    )
    print(report["summary"])


if __name__ == "__main__":
    main()
