from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from workupflow.training import TrainConfig, train_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune WorkupFlow hyperparameters with Optuna.")
    parser.add_argument("--dataset", required=True, help="Dataset config stem under configs/.")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--suite-name", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--eval-max-rows", type=int, default=512)
    parser.add_argument("--eval-nfe", type=int, default=12)
    parser.add_argument("--log-every", type=int, default=0, help="Print batch progress inside each trial; 0 disables batch logs.")
    parser.add_argument("--quiet-trials", action="store_true", help="Suppress per-trial WorkupFlow progress output.")
    return parser.parse_args()


def main() -> None:
    import optuna

    args = parse_args()
    suite = args.output_dir / (args.suite_name or f"{args.dataset}_optuna")
    suite.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(suite / 'optuna_study.db').resolve()}"
    study = optuna.create_study(
        study_name=f"{args.dataset}_workupflow",
        storage=storage,
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    def objective(trial: optuna.Trial) -> float:
        d_model = trial.suggest_categorical("d_model", [64, 128, 192])
        n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
        if d_model % n_heads != 0:
            raise optuna.TrialPruned()
        cfg = TrainConfig(
            dataset=args.dataset,
            run_name=f"trial_{trial.number:04d}",
            output_dir=str(suite / "runs"),
            seed=args.seed,
            epochs=args.epochs,
            batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
            lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            d_model=d_model,
            n_layers=trial.suggest_categorical("n_layers", [2, 3, 4]),
            n_heads=n_heads,
            dropout=trial.suggest_float("dropout", 0.0, 0.25),
            n_prototypes=trial.suggest_categorical("n_prototypes", [4, 6, 8, 10]),
            modulation=trial.suggest_categorical("modulation", ["film", "adapter", "mixture"]),
            gumbel_temperature=trial.suggest_categorical("gumbel_temperature", [0.3, 0.5, 0.7]),
            gumbel_temperature_start=trial.suggest_categorical("gumbel_temperature_start", [0.8, 1.0, 1.2]),
            point_blend_alpha=trial.suggest_categorical("point_blend_alpha", [0.4, 0.55, 0.65, 0.8]),
            use_self_anchor=trial.suggest_categorical("use_self_anchor", [True]),
            anchor_noise_scale=trial.suggest_categorical("anchor_noise_scale", [0.05, 0.12, 0.2]),
            sinkhorn_iters=trial.suggest_categorical("sinkhorn_iters", [2, 3, 5]),
            lambda_clinical=trial.suggest_categorical("lambda_clinical", [0.02, 0.05, 0.1]),
            lambda_point=trial.suggest_categorical("lambda_point", [0.7, 1.0, 1.5]),
            point_huber_mix=trial.suggest_categorical("point_huber_mix", [0.25, 0.5, 0.75]),
            point_huber_delta=trial.suggest_categorical("point_huber_delta", [0.5, 1.0, 1.5]),
            clinical_bound_weight=trial.suggest_categorical("clinical_bound_weight", [0.5, 0.8, 1.0, 1.5]),
            lambda_distribution=trial.suggest_categorical("lambda_distribution", [0.0, 0.005, 0.01]),
            lambda_correlation=trial.suggest_categorical("lambda_correlation", [0.0, 0.005, 0.01]),
            lambda_cat_ce=trial.suggest_categorical("lambda_cat_ce", [0.8, 1.0, 1.5]),
            lambda_cat_cls=trial.suggest_categorical("lambda_cat_cls", [1.5, 2.0, 3.0]),
            cat_class_weight_mode=trial.suggest_categorical("cat_class_weight_mode", ["none", "balanced", "effective"]),
            cat_focal_gamma=trial.suggest_categorical("cat_focal_gamma", [0.0, 1.0, 2.0]),
            lambda_workup_usage=trial.suggest_categorical("lambda_workup_usage", [0.05, 0.1, 0.2]),
            lambda_workup_entropy=trial.suggest_categorical("lambda_workup_entropy", [1.0, 2.0, 3.0]),
            checkpoint_score_mode=trial.suggest_categorical("checkpoint_score_mode", ["balanced_metric"]),
            device=args.device,
            max_batches=args.max_batches,
            max_valid_batches=args.max_valid_batches,
            eval_nfe=args.eval_nfe,
            eval_max_rows=args.eval_max_rows,
            log_every=args.log_every,
            quiet=args.quiet_trials,
        )
        print(f"[Optuna] trial {trial.number} started run={cfg.run_name}", flush=True)
        result = train_run(cfg, root=Path.cwd(), evaluate_after=True)
        summary = pd.read_csv(Path(result["run_dir"]) / "summary_metrics.csv")
        score = _optuna_score(summary.loc[0].to_dict(), args.dataset)
        trial.set_user_attr("run_dir", result["run_dir"])
        print(f"[Optuna] trial {trial.number} score={score:.6f} run={result['run_dir']}", flush=True)
        return score

    study.optimize(objective, n_trials=args.n_trials)
    trials = study.trials_dataframe()
    trials.to_csv(suite / "optuna_trials.csv", index=False)
    best = {
        "number": study.best_trial.number,
        "value": study.best_trial.value,
        "params": study.best_trial.params,
        "run_dir": study.best_trial.user_attrs.get("run_dir"),
    }
    (suite / "best_trial.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(best)


def _get_metric(row: dict[str, object], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if pd.notna(value) else default


def _optuna_score(row: dict[str, object], dataset: str) -> float:
    cont = _get_metric(row, "valid_cont_nrmse")
    cat = _get_metric(row, "valid_cat_error")
    structural = _get_metric(row, "structural_residual_z")
    bounds = _get_metric(row, "bound_violation_rate")
    logic = _get_metric(row, "logic_violation_rate")
    wasserstein = _get_metric(row, "distribution_wasserstein")
    crps = _get_metric(row, "normalised_crps")
    corr = _get_metric(row, "pearson_corr_mae") + _get_metric(row, "spearman_corr_mae")
    utility = _get_metric(row, "utility_mean_abs_gap")
    if dataset == "ams":
        return (
            1.4 * cont
            + 0.4 * cat
            + 0.25 * structural
            + 2.0 * bounds
            + 0.10 * wasserstein
            + 0.20 * crps
            + 0.10 * corr
            + 0.05 * utility
        )
    return (
        1.4 * cont
        + 2.2 * cat
        + 0.25 * structural
        + 1.5 * bounds
        + 0.10 * logic
        + 0.05 * wasserstein
        + 0.10 * crps
        + 0.05 * corr
        + 0.05 * utility
    )


if __name__ == "__main__":
    main()
