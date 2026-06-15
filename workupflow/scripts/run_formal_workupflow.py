from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from workupflow.constraints import ClinicalConstraintEngine
from workupflow.data import prepare_data
from workupflow.evaluation import evaluate_model
from workupflow.training import TrainConfig, load_trained_model, resolve_device, train_run


DEFAULT_SCENARIOS = ["mixed", "cell", "panel", "mar"]
DEFAULT_HOLDOUT_RATES = [0.1, 0.3, 0.5]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run formal WorkupFlow experiments: optional Optuna, final training, and full evaluation.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset config stems under configs/.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/formal_workupflow"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-optuna", action="store_true")
    parser.add_argument("--optuna-trials", type=int, default=50)
    parser.add_argument("--optuna-epochs", type=int, default=20)
    parser.add_argument("--optuna-eval-max-rows", type=int, default=512)
    parser.add_argument("--optuna-eval-nfe", type=int, default=12)
    parser.add_argument("--best-trial-json", type=Path, default=None, help="Use an existing best_trial.json for a single dataset run.")
    parser.add_argument("--final-epochs", type=int, default=50)
    parser.add_argument("--final-run-prefix", default="final")
    parser.add_argument("--batch-size", type=int, default=None, help="Override best-trial batch size.")
    parser.add_argument("--eval-nfe", type=int, default=30)
    parser.add_argument("--n-imputations", type=int, default=5)
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument("--holdout-rates", nargs="+", type=float, default=DEFAULT_HOLDOUT_RATES)
    parser.add_argument("--eval-max-rows", type=int, default=None)
    parser.add_argument("--cat-only-composer", action="store_true", help="Use categorical composer without legacy continuous greedy composer.")
    parser.add_argument(
        "--cont-composer",
        choices=["auto", "off", "greedy", "guarded", "clinical_safe", "split_clinical_safe"],
        default="auto",
        help="Continuous composer mode used during formal evaluation.",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip-final-train", action="store_true", help="Only evaluate existing final runs.")
    parser.add_argument("--resume", action="store_true", help="Reuse final checkpoint/evaluation outputs if present.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        result = run_dataset_formal(
            dataset=dataset,
            output_dir=args.output_dir,
            device=args.device,
            seed=args.seed,
            run_optuna=args.run_optuna,
            optuna_trials=args.optuna_trials,
            optuna_epochs=args.optuna_epochs,
            optuna_eval_max_rows=args.optuna_eval_max_rows,
            optuna_eval_nfe=args.optuna_eval_nfe,
            best_trial_json=args.best_trial_json,
            final_epochs=args.final_epochs,
            final_run_prefix=args.final_run_prefix,
            batch_size_override=args.batch_size,
            eval_nfe=args.eval_nfe,
            n_imputations=args.n_imputations,
            scenarios=args.scenarios,
            holdout_rates=args.holdout_rates,
            eval_max_rows=args.eval_max_rows,
            cat_only_composer=args.cat_only_composer,
            cont_composer=args.cont_composer,
            log_every=args.log_every,
            quiet=args.quiet,
            skip_final_train=args.skip_final_train,
            resume=args.resume,
        )
        rows.extend(result)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "formal_workupflow_summary.csv", index=False)
    print(summary.to_string(index=False))


def run_dataset_formal(
    dataset: str,
    output_dir: Path,
    device: str = "auto",
    seed: int = 7,
    run_optuna: bool = False,
    optuna_trials: int = 50,
    optuna_epochs: int = 20,
    optuna_eval_max_rows: int | None = 512,
    optuna_eval_nfe: int = 12,
    best_trial_json: Path | None = None,
    final_epochs: int = 50,
    final_run_prefix: str = "final",
    batch_size_override: int | None = None,
    eval_nfe: int = 30,
    n_imputations: int = 5,
    scenarios: list[str] | None = None,
    holdout_rates: list[float] | None = None,
    eval_max_rows: int | None = None,
    cat_only_composer: bool = False,
    cont_composer: str = "auto",
    log_every: int = 20,
    quiet: bool = False,
    skip_final_train: bool = False,
    resume: bool = False,
) -> list[dict[str, Any]]:
    dataset_dir = output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    optuna_dir = dataset_dir / "optuna"
    if run_optuna:
        _run_optuna_subprocess(
            dataset=dataset,
            suite_dir=optuna_dir,
            n_trials=optuna_trials,
            epochs=optuna_epochs,
            seed=seed,
            device=device,
            eval_max_rows=optuna_eval_max_rows,
            eval_nfe=optuna_eval_nfe,
            quiet=quiet,
        )
    best_path = _resolve_best_trial_json(dataset, optuna_dir, best_trial_json)
    best_payload = json.loads(best_path.read_text(encoding="utf-8"))
    params = best_payload.get("params", {})
    final_run_name = f"{final_run_prefix}_{dataset}_seed{seed}"
    final_run_dir = (dataset_dir / "runs" / final_run_name).resolve()

    if skip_final_train:
        if not final_run_dir.exists():
            raise FileNotFoundError(f"Final run does not exist: {final_run_dir}")
        train_result = {"run_dir": str(final_run_dir), "best_valid_loss": None, "best_epoch": None}
    elif resume and (final_run_dir / "checkpoints" / "best.pt").exists():
        train_result = {"run_dir": str(final_run_dir), "best_valid_loss": None, "best_epoch": None}
        print(f"[Formal] reuse final checkpoint {final_run_dir}", flush=True)
    else:
        cfg = _config_from_best_trial(
            dataset=dataset,
            run_name=final_run_name,
            output_dir=str(dataset_dir / "runs"),
            seed=seed,
            final_epochs=final_epochs,
            params=params,
            batch_size_override=batch_size_override,
            device=device,
            eval_nfe=eval_nfe,
            eval_max_rows=eval_max_rows,
            log_every=log_every,
            quiet=quiet,
        )
        print(f"[Formal] training final model dataset={dataset} run={final_run_name}", flush=True)
        train_result = train_run(cfg, root=Path.cwd(), evaluate_after=False)

    rows = []
    rows.extend(
        evaluate_formal_run(
            run_dir=Path(train_result["run_dir"]),
            dataset=dataset,
            seed=seed,
            device=device,
            eval_nfe=eval_nfe,
            n_imputations=n_imputations,
            scenarios=scenarios or DEFAULT_SCENARIOS,
            holdout_rates=holdout_rates or DEFAULT_HOLDOUT_RATES,
            eval_max_rows=eval_max_rows,
            cat_only_composer=cat_only_composer,
            cont_composer=cont_composer,
            batch_size=int(batch_size_override or params.get("batch_size", 256)),
            best_trial=best_payload,
        )
    )
    (dataset_dir / "formal_dataset_summary.csv").write_text(pd.DataFrame(rows).to_csv(index=False), encoding="utf-8")
    return rows


def evaluate_formal_run(
    run_dir: Path,
    dataset: str,
    seed: int,
    device: str,
    eval_nfe: int,
    n_imputations: int,
    scenarios: list[str],
    holdout_rates: list[float],
    eval_max_rows: int | None,
    cat_only_composer: bool,
    cont_composer: str,
    batch_size: int,
    best_trial: dict[str, Any],
) -> list[dict[str, Any]]:
    model, cfg, pre, run_cfg = load_trained_model(run_dir, checkpoint="best")
    root = Path(run_cfg.get("project_root", run_dir.parents[1]))
    if not (root / "configs").exists():
        cwd = Path.cwd()
        root = cwd if (cwd / "configs").exists() else run_dir.parents[1]
    _, _, splits = prepare_data(cfg.name, root=root, seed=int(run_cfg["train_config"].get("seed", seed)))
    engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    torch_device = resolve_device(device)
    rows = []
    for scenario in scenarios:
        for rate in holdout_rates:
            eval_dir = run_dir / "formal_eval" / f"{scenario}_{_rate_tag(rate)}"
            print(f"[Formal] evaluating dataset={dataset} scenario={scenario} rate={rate} n_imp={n_imputations}", flush=True)
            report = evaluate_model(
                model,
                splits["test"],
                splits["train"],
                cfg,
                pre,
                engine,
                eval_dir,
                split_name="test",
                batch_size=batch_size,
                device=torch_device,
                nfe=eval_nfe,
                max_rows=eval_max_rows,
                n_imputations=n_imputations,
                scenarios=[scenario],
                holdout_rates=[float(rate)],
                cat_only_composer=cat_only_composer,
                cont_composer=cont_composer,
                calibration_split=splits["valid"],
            )
            row = {
                "dataset": dataset,
                "run_dir": str(run_dir),
                "eval_dir": str(eval_dir),
                "scenario": scenario,
                "holdout_rate": float(rate),
                "seed": seed,
                "best_trial_number": best_trial.get("number"),
                "best_trial_value": best_trial.get("value"),
                **report["summary"],
            }
            rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / "formal_eval_summary.csv", index=False)
    return rows


def _run_optuna_subprocess(
    dataset: str,
    suite_dir: Path,
    n_trials: int,
    epochs: int,
    seed: int,
    device: str,
    eval_max_rows: int | None,
    eval_nfe: int,
    quiet: bool,
) -> None:
    import subprocess

    cmd = [
        "python",
        "-m",
        "workupflow.scripts.run_optuna",
        "--dataset",
        dataset,
        "--n-trials",
        str(n_trials),
        "--epochs",
        str(epochs),
        "--seed",
        str(seed),
        "--output-dir",
        str(suite_dir.parent),
        "--suite-name",
        suite_dir.name,
        "--device",
        device,
        "--eval-nfe",
        str(eval_nfe),
    ]
    if eval_max_rows is not None:
        cmd.extend(["--eval-max-rows", str(eval_max_rows)])
    if quiet:
        cmd.append("--quiet-trials")
    print("[Formal] running Optuna: " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _resolve_best_trial_json(dataset: str, optuna_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(explicit)
        return explicit
    path = optuna_dir / "best_trial.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No best_trial.json found for {dataset}: {path}. "
            "Run with --run-optuna first, or pass --best-trial-json."
        )
    return path


def _config_from_best_trial(
    dataset: str,
    run_name: str,
    output_dir: str,
    seed: int,
    final_epochs: int,
    params: dict[str, Any],
    batch_size_override: int | None,
    device: str,
    eval_nfe: int,
    eval_max_rows: int | None,
    log_every: int,
    quiet: bool,
) -> TrainConfig:
    return TrainConfig(
        dataset=dataset,
        run_name=run_name,
        output_dir=output_dir,
        seed=seed,
        epochs=final_epochs,
        batch_size=int(batch_size_override or params.get("batch_size", 256)),
        lr=float(params.get("lr", 1e-3)),
        weight_decay=float(params.get("weight_decay", 1e-4)),
        d_model=int(params.get("d_model", 128)),
        n_layers=int(params.get("n_layers", 3)),
        n_heads=int(params.get("n_heads", 4)),
        dropout=float(params.get("dropout", 0.1)),
        n_prototypes=int(params.get("n_prototypes", 6)),
        modulation=str(params.get("modulation", "film")),
        gumbel_temperature=float(params.get("gumbel_temperature", 0.7)),
        gumbel_temperature_start=float(params.get("gumbel_temperature_start", 1.0)),
        point_blend_alpha=float(params.get("point_blend_alpha", 0.65)),
        use_self_anchor=bool(params.get("use_self_anchor", True)),
        anchor_noise_scale=float(params.get("anchor_noise_scale", 0.12)),
        balance_prototypes=bool(params.get("balance_prototypes", True)),
        sinkhorn_iters=int(params.get("sinkhorn_iters", 3)),
        use_workup_prototypes=bool(params.get("use_workup_prototypes", True)),
        use_pme_metadata=bool(params.get("use_pme_metadata", True)),
        use_prototype_modulation=bool(params.get("use_prototype_modulation", True)),
        lambda_clinical=float(params.get("lambda_clinical", 0.05)),
        lambda_point=float(params.get("lambda_point", 0.7)),
        point_huber_mix=float(params.get("point_huber_mix", 0.5)),
        point_huber_delta=float(params.get("point_huber_delta", 1.0)),
        clinical_bound_weight=float(params.get("clinical_bound_weight", 1.0)),
        lambda_distribution=float(params.get("lambda_distribution", 0.005)),
        lambda_correlation=float(params.get("lambda_correlation", 0.005)),
        lambda_cat_ce=float(params.get("lambda_cat_ce", 1.0)),
        lambda_cat_cls=float(params.get("lambda_cat_cls", 1.5)),
        cat_class_weight_mode=str(params.get("cat_class_weight_mode", "effective")),
        cat_focal_gamma=float(params.get("cat_focal_gamma", 1.0)),
        lambda_workup_usage=float(params.get("lambda_workup_usage", 0.1)),
        lambda_workup_entropy=float(params.get("lambda_workup_entropy", 2.0)),
        checkpoint_score_mode=str(params.get("checkpoint_score_mode", "balanced_metric")),
        device=device,
        eval_nfe=eval_nfe,
        eval_max_rows=eval_max_rows,
        log_every=log_every,
        quiet=quiet,
    )


def _rate_tag(rate: float) -> str:
    return str(float(rate)).replace(".", "p")


if __name__ == "__main__":
    main()
