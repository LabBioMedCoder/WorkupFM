from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

from workupflow.scripts.evaluate_imputed import evaluate_imputed_csvs
from workupflow.scripts.export_baseline_data import export_baseline_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export data, run one external baseline command, and evaluate its imputed CSV.")
    parser.add_argument("--dataset", required=True, help="Dataset config stem under configs/.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--command", default=None, help="Command template for training/imputation. Use placeholders like {train_csv}.")
    parser.add_argument("--imputed-csv", type=Path, default=None, help="Existing imputed CSV. If provided, command execution is skipped unless --command is also set.")
    parser.add_argument("--workspace-dir", type=Path, default=Path("baseline_workspace"))
    parser.add_argument("--eval-output-dir", type=Path, default=Path("runs/external_baselines"))
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mask-seed", type=int, default=2026)
    parser.add_argument("--scenario", default="mixed")
    parser.add_argument("--holdout-rate", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_external_baseline(
        dataset=args.dataset,
        model=args.model,
        command=args.command,
        imputed_csv=args.imputed_csv,
        workspace_dir=args.workspace_dir,
        eval_output_dir=args.eval_output_dir,
        split_name=args.split,
        seed=args.seed,
        mask_seed=args.mask_seed,
        scenario=args.scenario,
        holdout_rate=args.holdout_rate,
        max_rows=args.max_rows,
        dry_run=args.dry_run,
        skip_eval=args.skip_eval,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def run_external_baseline(
    dataset: str,
    model: str,
    command: str | None = None,
    imputed_csv: Path | None = None,
    workspace_dir: Path = Path("baseline_workspace"),
    eval_output_dir: Path = Path("runs/external_baselines"),
    split_name: str = "test",
    seed: int = 7,
    mask_seed: int = 2026,
    scenario: str = "mixed",
    holdout_rate: float = 0.2,
    max_rows: int | None = None,
    dry_run: bool = False,
    skip_eval: bool = False,
) -> dict[str, Any]:
    scenario = str(scenario).lower()
    rate_tag = _rate_tag(holdout_rate)
    job_dir = workspace_dir / "outputs" / dataset / model / f"{scenario}_{rate_tag}_seed{seed}"
    job_dir.mkdir(parents=True, exist_ok=True)
    export_baseline_data(
        dataset=dataset,
        output_dir=workspace_dir / "baseline_data",
        seed=seed,
        mask_seed=mask_seed,
        scenarios=[scenario],
        holdout_rates=[holdout_rate],
        split_names=[split_name],
        max_rows=max_rows,
    )
    data_dir = workspace_dir / "baseline_data" / dataset
    expected_imputed = imputed_csv or job_dir / f"imputed_{split_name}.csv"
    context = {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "mask_seed": mask_seed,
        "scenario": scenario,
        "holdout_rate": holdout_rate,
        "split": split_name,
        "workspace_dir": str(workspace_dir),
        "data_dir": str(data_dir),
        "train_csv": str(data_dir / "train.csv"),
        "valid_full_csv": str(data_dir / "valid_full.csv"),
        "test_full_csv": str(data_dir / "test_full.csv"),
        "full_csv": str(data_dir / f"{split_name}_full.csv"),
        "masked_csv": str(data_dir / f"{split_name}_{scenario}_{rate_tag}_masked.csv"),
        "masks_npz": str(data_dir / f"{split_name}_{scenario}_{rate_tag}_masks.npz"),
        "metadata_json": str(data_dir / "metadata.json"),
        "output_dir": str(job_dir),
        "imputed_csv": str(expected_imputed),
    }
    (job_dir / "job_context.json").write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")

    rendered_command = None
    if command:
        rendered_command = command.format_map(context)
        (job_dir / "command.txt").write_text(rendered_command, encoding="utf-8")
        if not dry_run:
            subprocess.run(rendered_command, shell=True, check=True, cwd=Path.cwd())

    if dry_run:
        return {"status": "dry_run", "command": rendered_command, "context": context}

    if not expected_imputed.exists():
        raise FileNotFoundError(
            f"Expected imputed CSV was not created: {expected_imputed}. "
            "Make sure the command writes to the {imputed_csv} placeholder, or pass --imputed-csv."
        )

    result: dict[str, Any] = {
        "status": "ok",
        "dataset": dataset,
        "model": model,
        "imputed_csv": str(expected_imputed),
        "job_dir": str(job_dir),
        "command": rendered_command,
    }
    if not skip_eval:
        eval_dir = eval_output_dir / dataset / model / f"{scenario}_{rate_tag}_seed{seed}"
        report = evaluate_imputed_csvs(
            dataset=dataset,
            imputed_csvs=[expected_imputed],
            output_dir=eval_dir,
            baseline_name=model,
            split_name=split_name,
            seed=seed,
            mask_seed=mask_seed,
            scenario=scenario,
            holdout_rate=holdout_rate,
            max_rows=max_rows,
        )
        result["eval_dir"] = str(eval_dir)
        result["summary"] = report["summary"]
    return result


def quote_path(path: Path | str) -> str:
    return shlex.quote(str(path))


def _rate_tag(value: float) -> str:
    return str(float(value)).replace(".", "p")


if __name__ == "__main__":
    main()
