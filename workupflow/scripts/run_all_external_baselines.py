from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from workupflow.scripts.run_external_baseline import run_external_baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and evaluate a grid of external baselines.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset config stems under configs/.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--scenarios", nargs="+", default=["mixed"])
    parser.add_argument("--holdout-rates", nargs="+", type=float, default=[0.2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--commands-json", type=Path, default=None, help="JSON mapping model names to command templates.")
    parser.add_argument("--input-root", type=Path, default=None, help="Optional root containing precomputed imputed CSVs.")
    parser.add_argument("--workspace-dir", type=Path, default=Path("baseline_workspace"))
    parser.add_argument("--eval-output-dir", type=Path, default=Path("runs/external_baselines"))
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--mask-seed", type=int, default=2026)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse existing summary_metrics.csv files instead of rerunning finished jobs.")
    parser.add_argument("--job-index", type=int, default=None, help="Run only one shard index, useful for manual job arrays.")
    parser.add_argument("--num-jobs", type=int, default=None, help="Total number of shards used with --job-index.")
    parser.add_argument("--summary-name", default="external_baseline_jobs.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_all_external_baselines(
        datasets=args.datasets,
        models=args.models,
        scenarios=args.scenarios,
        holdout_rates=args.holdout_rates,
        seeds=args.seeds,
        commands_json=args.commands_json,
        input_root=args.input_root,
        workspace_dir=args.workspace_dir,
        eval_output_dir=args.eval_output_dir,
        split_name=args.split,
        mask_seed=args.mask_seed,
        max_rows=args.max_rows,
        dry_run=args.dry_run,
        skip_eval=args.skip_eval,
        stop_on_error=args.stop_on_error,
        resume=args.resume,
        job_index=args.job_index,
        num_jobs=args.num_jobs,
    )
    args.eval_output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.eval_output_dir / args.summary_name, index=False)
    print(summary.to_string(index=False))


def run_all_external_baselines(
    datasets: list[str],
    models: list[str],
    scenarios: list[str],
    holdout_rates: list[float],
    seeds: list[int],
    commands_json: Path | None = None,
    input_root: Path | None = None,
    workspace_dir: Path = Path("baseline_workspace"),
    eval_output_dir: Path = Path("runs/external_baselines"),
    split_name: str = "test",
    mask_seed: int = 2026,
    max_rows: int | None = None,
    dry_run: bool = False,
    skip_eval: bool = False,
    stop_on_error: bool = False,
    resume: bool = False,
    job_index: int | None = None,
    num_jobs: int | None = None,
) -> list[dict[str, Any]]:
    commands = _load_commands(commands_json)
    rows = []
    jobs = _build_jobs(datasets, models, scenarios, holdout_rates, seeds)
    jobs = _select_shard(jobs, job_index=job_index, num_jobs=num_jobs)
    for job in jobs:
        dataset = job["dataset"]
        model = job["model"]
        scenario = job["scenario"]
        holdout_rate = job["holdout_rate"]
        seed = job["seed"]
        eval_dir = eval_output_dir / dataset / model / f"{scenario}_{_rate_tag(holdout_rate)}_seed{seed}"
        if resume and not dry_run and not skip_eval:
            cached = _read_cached_summary(eval_dir)
            if cached is not None:
                rows.append(
                    {
                        "status": "cached",
                        "dataset": dataset,
                        "model": model,
                        "scenario": scenario,
                        "holdout_rate": holdout_rate,
                        "seed": seed,
                        "eval_dir": str(eval_dir),
                        **cached,
                    }
                )
                continue
        command = commands.get(model)
        imputed_csv = _candidate_imputed_csv(input_root, dataset, model, scenario, holdout_rate, seed, split_name)
        if command is None and imputed_csv is None:
            rows.append(
                {
                    "status": "skipped",
                    "dataset": dataset,
                    "model": model,
                    "scenario": scenario,
                    "holdout_rate": holdout_rate,
                    "seed": seed,
                    "reason": "no command template and no precomputed imputed CSV",
                }
            )
            continue
        try:
            result = run_external_baseline(
                dataset=dataset,
                model=model,
                command=command,
                imputed_csv=imputed_csv,
                workspace_dir=workspace_dir,
                eval_output_dir=eval_output_dir,
                split_name=split_name,
                seed=seed,
                mask_seed=mask_seed,
                scenario=scenario,
                holdout_rate=holdout_rate,
                max_rows=max_rows,
                dry_run=dry_run,
                skip_eval=skip_eval,
            )
            row = {
                "status": result.get("status", "ok"),
                "dataset": dataset,
                "model": model,
                "scenario": scenario,
                "holdout_rate": holdout_rate,
                "seed": seed,
                "imputed_csv": result.get("imputed_csv") or result.get("context", {}).get("imputed_csv"),
                "job_dir": result.get("job_dir") or result.get("context", {}).get("output_dir"),
                "eval_dir": result.get("eval_dir"),
                "command": result.get("command"),
            }
            if "summary" in result:
                row.update(result["summary"])
            rows.append(row)
        except Exception as exc:
            rows.append(
                {
                    "status": "error",
                    "dataset": dataset,
                    "model": model,
                    "scenario": scenario,
                    "holdout_rate": holdout_rate,
                    "seed": seed,
                    "error": str(exc),
                }
            )
            if stop_on_error:
                raise
    return rows


def _build_jobs(
    datasets: list[str],
    models: list[str],
    scenarios: list[str],
    holdout_rates: list[float],
    seeds: list[int],
) -> list[dict[str, Any]]:
    return [
        {
            "dataset": dataset,
            "model": model,
            "scenario": scenario,
            "holdout_rate": float(holdout_rate),
            "seed": int(seed),
        }
        for dataset in datasets
        for model in models
        for scenario in scenarios
        for holdout_rate in holdout_rates
        for seed in seeds
    ]


def _select_shard(
    jobs: list[dict[str, Any]],
    job_index: int | None,
    num_jobs: int | None,
) -> list[dict[str, Any]]:
    if job_index is None and num_jobs is None:
        return jobs
    if job_index is None or num_jobs is None:
        raise ValueError("--job-index and --num-jobs must be provided together.")
    if num_jobs <= 0:
        raise ValueError("--num-jobs must be positive.")
    if job_index < 0 or job_index >= num_jobs:
        raise ValueError("--job-index must satisfy 0 <= job_index < num_jobs.")
    return [job for idx, job in enumerate(jobs) if idx % num_jobs == job_index]


def _read_cached_summary(eval_dir: Path) -> dict[str, Any] | None:
    path = eval_dir / "summary_metrics.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    return frame.iloc[0].to_dict()


def _load_commands(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("--commands-json must contain a JSON object mapping model names to command strings.")
    return {str(k): str(v) for k, v in payload.items()}


def _rate_tag(value: float) -> str:
    return str(float(value)).replace(".", "p")


def _candidate_imputed_csv(
    input_root: Path | None,
    dataset: str,
    model: str,
    scenario: str,
    holdout_rate: float,
    seed: int,
    split_name: str,
) -> Path | None:
    if input_root is None:
        return None
    rate = _rate_tag(holdout_rate)
    candidates = [
        input_root / dataset / model / f"{scenario}_{rate}_seed{seed}" / f"imputed_{split_name}.csv",
        input_root / dataset / model / f"{scenario}_{rate}_seed{seed}" / "imputed_test.csv",
        input_root / model / dataset / f"{scenario}_{rate}_seed{seed}" / f"imputed_{split_name}.csv",
        input_root / model / dataset / f"{scenario}_{rate}_seed{seed}" / "imputed_test.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


if __name__ == "__main__":
    main()
