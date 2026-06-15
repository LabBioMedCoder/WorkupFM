from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from workupflow.scripts.evaluate_imputed import evaluate_imputed_csvs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-evaluate external baseline imputed CSVs.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset config stems under configs/.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/external_baselines"))
    parser.add_argument("--pattern", default="imputed_test.csv")
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mask-seed", type=int, default=2026)
    parser.add_argument("--scenario", default="mixed")
    parser.add_argument("--holdout-rate", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--restore-observed", dest="restore_observed", action="store_true", default=True)
    parser.add_argument("--no-restore-observed", dest="restore_observed", action="store_false")
    parser.add_argument("--summary-name", default="baseline_summary_all.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = evaluate_all_baselines(
        datasets=args.datasets,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        pattern=args.pattern,
        split_name=args.split,
        seed=args.seed,
        mask_seed=args.mask_seed,
        scenario=args.scenario,
        holdout_rate=args.holdout_rate,
        max_rows=args.max_rows,
        restore_observed=args.restore_observed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / args.summary_name, index=False)
    print(summary.to_string(index=False))


def evaluate_all_baselines(
    datasets: list[str],
    input_dir: Path,
    output_dir: Path,
    pattern: str = "imputed_test.csv",
    split_name: str = "test",
    seed: int = 7,
    mask_seed: int = 2026,
    scenario: str = "mixed",
    holdout_rate: float = 0.2,
    max_rows: int | None = None,
    restore_observed: bool = True,
) -> list[dict[str, Any]]:
    groups = discover_imputed_groups(input_dir, pattern=pattern, split_name=split_name)
    rows = []
    for dataset in datasets:
        for name, files in groups:
            eval_dir = output_dir / dataset / _safe_name(name) / f"{scenario}_{_rate_tag(holdout_rate)}_seed{seed}"
            try:
                report = evaluate_imputed_csvs(
                    dataset=dataset,
                    imputed_csvs=files,
                    output_dir=eval_dir,
                    baseline_name=name,
                    split_name=split_name,
                    seed=seed,
                    mask_seed=mask_seed,
                    scenario=scenario,
                    holdout_rate=holdout_rate,
                    max_rows=max_rows,
                    restore_observed=restore_observed,
                )
                row = {
                    "status": "ok",
                    "dataset": dataset,
                    "model": name,
                    "scenario": scenario,
                    "holdout_rate": holdout_rate,
                    "seed": seed,
                    "n_imputed_csv": len(files),
                    "source": json.dumps([str(path) for path in files], ensure_ascii=False),
                    "output_dir": str(eval_dir),
                    **report["summary"],
                }
            except Exception as exc:
                row = {
                    "status": "error",
                    "dataset": dataset,
                    "model": name,
                    "scenario": scenario,
                    "holdout_rate": holdout_rate,
                    "seed": seed,
                    "n_imputed_csv": len(files),
                    "source": json.dumps([str(path) for path in files], ensure_ascii=False),
                    "output_dir": str(eval_dir),
                    "error": str(exc),
                }
            rows.append(row)
    return rows


def discover_imputed_groups(input_dir: Path, pattern: str = "imputed_test.csv", split_name: str = "test") -> list[tuple[str, list[Path]]]:
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)
    groups = []
    seen = set()
    multi_pattern = f"imputed_{split_name}_*.csv"
    for path in sorted(input_dir.rglob(pattern)):
        if "multiple_imputations" in path.parts:
            continue
        base_dir = path.parent
        key = str(base_dir.resolve())
        if key in seen:
            continue
        seen.add(key)
        multi_dir = base_dir / "multiple_imputations"
        multi_files = sorted(multi_dir.glob(multi_pattern)) if multi_dir.exists() else []
        files = multi_files if multi_files else [path]
        name = str(base_dir.relative_to(input_dir)).replace("\\", "/")
        groups.append((name, files))
    if not groups:
        raise FileNotFoundError(f"No files matching {pattern!r} found under {input_dir}")
    return groups


def _safe_name(value: str) -> str:
    return value.replace("\\", "__").replace("/", "__").replace(" ", "_")


def _rate_tag(value: float) -> str:
    return str(float(value)).replace(".", "p")


if __name__ == "__main__":
    main()
