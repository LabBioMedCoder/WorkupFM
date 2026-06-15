from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from workupflow.constraints import ClinicalConstraintEngine
from workupflow.data import prepare_data
from workupflow.evaluation import evaluate_model
from workupflow.training import TrainConfig, load_trained_model, resolve_device, train_run


DEFAULT_MAIN_VARIANTS = [
    "full",
    "wo_cwpl",
    "wo_pme_metadata",
    "wo_proto_mod",
    "wo_anchor_point",
    "wo_cmcf",
]
DEFAULT_EXTRA_VARIANTS = [
    "wo_proto_balance",
    "wo_dist_corr",
    "wo_clinical_loss",
]
DEFAULT_SCENARIOS = ["mixed"]
DEFAULT_HOLDOUT_RATES = [0.3]


@dataclass(frozen=True)
class AblationSpec:
    label: str
    description: str
    updates: dict[str, Any]
    apply_clinical_constraints: bool = True
    cont_composer: str | None = None


ABLATIONS: dict[str, AblationSpec] = {
    "full": AblationSpec(
        label="Full",
        description="Full WorkupFlow model.",
        updates={},
    ),
    "wo_cwpl": AblationSpec(
        label="w/o CWPL",
        description="Disable action-conditioned clinical workup prototype learning.",
        updates={
            "use_workup_prototypes": False,
            "lambda_workup_usage": 0.0,
            "lambda_workup_entropy": 0.0,
        },
    ),
    "wo_pme_metadata": AblationSpec(
        label="w/o PME metadata",
        description="Use a plain value/feature/time transformer without panel, type, role, status, derived, or relation encodings.",
        updates={"use_pme_metadata": False},
    ),
    "wo_proto_mod": AblationSpec(
        label="w/o prototype modulation",
        description="Learn/report prototypes but do not use them to modulate the velocity field.",
        updates={"use_prototype_modulation": False},
    ),
    "wo_anchor_point": AblationSpec(
        label="w/o anchor/point auxiliary",
        description="Disable self-anchored flow starts, point endpoint loss, and final point blending.",
        updates={
            "use_self_anchor": False,
            "anchor_noise_scale": 0.0,
            "lambda_point": 0.0,
            "point_blend_alpha": 1.0,
        },
    ),
    "wo_cmcf": AblationSpec(
        label="w/o CMCF",
        description="Disable clinical endpoint loss and disable clinical projection/postprocessing during evaluation.",
        updates={
            "lambda_clinical": 0.0,
            "clinical_bound_weight": 0.0,
        },
        apply_clinical_constraints=False,
        cont_composer="off",
    ),
    "wo_proto_balance": AblationSpec(
        label="w/o prototype balancing",
        description="Disable Sinkhorn prototype assignment balancing.",
        updates={
            "balance_prototypes": False,
            "sinkhorn_iters": 0,
        },
    ),
    "wo_dist_corr": AblationSpec(
        label="w/o distribution/correlation losses",
        description="Disable feature moment distribution loss and correlation loss.",
        updates={
            "lambda_distribution": 0.0,
            "lambda_correlation": 0.0,
        },
    ),
    "wo_clinical_loss": AblationSpec(
        label="w/o clinical loss",
        description="Disable clinical endpoint loss but keep evaluation-time projection/postprocessing.",
        updates={
            "lambda_clinical": 0.0,
            "clinical_bound_weight": 0.0,
        },
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WorkupFlow module ablation experiments.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset config stems under configs/.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ablations"))
    parser.add_argument("--variants", nargs="+", default=["main"], help="Variant names, or 'main'/'all'.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--best-trial-json", type=Path, default=None, help="Single best_trial.json; only valid with one dataset.")
    parser.add_argument("--best-trial-root", type=Path, default=None, help="Root containing per-dataset best_trial.json files.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-nfe", type=int, default=30)
    parser.add_argument("--n-imputations", type=int, default=5)
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument("--holdout-rates", nargs="+", type=float, default=DEFAULT_HOLDOUT_RATES)
    parser.add_argument("--eval-max-rows", type=int, default=None)
    parser.add_argument("--cont-composer", choices=["auto", "off", "greedy", "guarded", "clinical_safe", "split_clinical_safe"], default="auto")
    parser.add_argument("--cat-only-composer", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse existing best checkpoints and evaluation folders when possible.")
    parser.add_argument("--skip-train", action="store_true", help="Only evaluate existing checkpoints.")
    parser.add_argument("--no-evaluate", action="store_true", help="Train variants but skip evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="Write and print the ablation plan without training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = _resolve_variants(args.variants)
    plan_rows = _plan_rows(args, variants)
    plan_path = args.output_dir / "ablation_plan.json"
    plan_path.write_text(json.dumps(plan_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(plan_rows)[["dataset", "seed", "variant", "label", "description"]].to_string(index=False))
    if args.dry_run:
        print(f"[Ablation] dry run plan written to {plan_path}")
        return

    all_rows: list[dict[str, Any]] = []
    summary_path = args.output_dir / "ablation_summary.csv"
    for dataset in args.datasets:
        params = _load_best_params(args, dataset)
        for seed in args.seeds:
            for variant in variants:
                spec = ABLATIONS[variant]
                train_cfg = _make_train_config(args, dataset, seed, variant, params, spec)
                run_dir = (Path.cwd() / train_cfg.output_dir / train_cfg.run_name).resolve()
                if args.skip_train:
                    if not (run_dir / "checkpoints" / "best.pt").exists():
                        raise FileNotFoundError(f"Missing checkpoint for --skip-train: {run_dir}")
                    print(f"[Ablation] skip train dataset={dataset} variant={variant} seed={seed}", flush=True)
                elif args.resume and (run_dir / "checkpoints" / "best.pt").exists():
                    print(f"[Ablation] reuse checkpoint dataset={dataset} variant={variant} seed={seed}", flush=True)
                else:
                    print(f"[Ablation] train dataset={dataset} variant={variant} seed={seed}", flush=True)
                    train_run(train_cfg, root=Path.cwd(), evaluate_after=False)
                if args.no_evaluate:
                    continue
                rows = _evaluate_variant(args, dataset, seed, variant, spec, run_dir)
                all_rows.extend(rows)
                pd.DataFrame(all_rows).to_csv(summary_path, index=False)

    if all_rows:
        summary = pd.DataFrame(all_rows)
        summary.to_csv(summary_path, index=False)
        print(summary.to_string(index=False))
        print(f"[Ablation] summary written to {summary_path}")


def _resolve_variants(raw: list[str]) -> list[str]:
    expanded: list[str] = []
    for item in raw:
        if item == "main":
            expanded.extend(DEFAULT_MAIN_VARIANTS)
        elif item == "extra":
            expanded.extend(DEFAULT_EXTRA_VARIANTS)
        elif item == "all":
            expanded.extend(DEFAULT_MAIN_VARIANTS + DEFAULT_EXTRA_VARIANTS)
        else:
            expanded.append(item)
    unknown = [name for name in expanded if name not in ABLATIONS]
    if unknown:
        valid = ", ".join(sorted(ABLATIONS))
        raise ValueError(f"Unknown ablation variant(s): {unknown}. Valid variants: {valid}")
    return list(dict.fromkeys(expanded))


def _plan_rows(args: argparse.Namespace, variants: list[str]) -> list[dict[str, Any]]:
    rows = []
    for dataset in args.datasets:
        for seed in args.seeds:
            for variant in variants:
                spec = ABLATIONS[variant]
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "variant": variant,
                        "label": spec.label,
                        "description": spec.description,
                        "updates": spec.updates,
                        "apply_clinical_constraints": spec.apply_clinical_constraints,
                    }
                )
    return rows


def _load_best_params(args: argparse.Namespace, dataset: str) -> dict[str, Any]:
    path = _resolve_best_trial_json(args, dataset)
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload.get("params", {}))


def _resolve_best_trial_json(args: argparse.Namespace, dataset: str) -> Path | None:
    if args.best_trial_json is not None:
        if len(args.datasets) != 1:
            raise ValueError("--best-trial-json can only be used with a single dataset.")
        return args.best_trial_json
    if args.best_trial_root is None:
        return None
    candidates = [
        args.best_trial_root / dataset / "optuna" / "best_trial.json",
        args.best_trial_root / dataset / "best_trial.json",
        args.best_trial_root / f"{dataset}_best_trial.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No best_trial.json found for {dataset} under {args.best_trial_root}")


def _make_train_config(
    args: argparse.Namespace,
    dataset: str,
    seed: int,
    variant: str,
    params: dict[str, Any],
    spec: AblationSpec,
) -> TrainConfig:
    d_model = int(params.get("d_model", 128))
    n_heads = int(params.get("n_heads", 4))
    if d_model % n_heads != 0:
        n_heads = 4 if d_model % 4 == 0 else 2
    cfg = TrainConfig(
        dataset=dataset,
        run_name=f"{variant}_{dataset}_seed{seed}",
        output_dir=str(args.output_dir / dataset / "runs"),
        seed=seed,
        epochs=args.epochs,
        batch_size=int(args.batch_size or params.get("batch_size", 256)),
        lr=float(params.get("lr", 1e-3)),
        weight_decay=float(params.get("weight_decay", 1e-4)),
        d_model=d_model,
        n_layers=int(params.get("n_layers", 3)),
        n_heads=n_heads,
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
        device=args.device,
        max_batches=args.max_batches,
        max_valid_batches=args.max_valid_batches,
        eval_nfe=args.eval_nfe,
        eval_max_rows=args.eval_max_rows,
        log_every=args.log_every,
        quiet=args.quiet,
    )
    for key, value in spec.updates.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"TrainConfig has no field {key!r} for ablation {variant!r}.")
        setattr(cfg, key, value)
    return cfg


def _evaluate_variant(
    args: argparse.Namespace,
    dataset: str,
    seed: int,
    variant: str,
    spec: AblationSpec,
    run_dir: Path,
) -> list[dict[str, Any]]:
    model, cfg, pre, run_cfg = load_trained_model(run_dir, checkpoint="best")
    root = Path(run_cfg.get("project_root", Path.cwd()))
    if not (root / "configs").exists():
        root = Path.cwd()
    _, _, splits = prepare_data(cfg.name, root=root, seed=int(run_cfg["train_config"].get("seed", seed)))
    engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    torch_device = resolve_device(args.device)
    rows = []
    for scenario in args.scenarios:
        for rate in args.holdout_rates:
            eval_dir = run_dir / "ablation_eval" / f"{scenario}_{_rate_tag(rate)}"
            if args.resume and (eval_dir / "summary_metrics.csv").exists():
                summary = pd.read_csv(eval_dir / "summary_metrics.csv").loc[0].to_dict()
                print(f"[Ablation] reuse eval dataset={dataset} variant={variant} scenario={scenario} rate={rate}", flush=True)
            else:
                print(f"[Ablation] evaluate dataset={dataset} variant={variant} scenario={scenario} rate={rate}", flush=True)
                report = evaluate_model(
                    model,
                    splits["test"],
                    splits["train"],
                    cfg,
                    pre,
                    engine,
                    eval_dir,
                    split_name="test",
                    batch_size=int(run_cfg["train_config"].get("batch_size", 256)),
                    device=torch_device,
                    nfe=args.eval_nfe,
                    max_rows=args.eval_max_rows,
                    n_imputations=args.n_imputations,
                    scenarios=[scenario],
                    holdout_rates=[float(rate)],
                    cat_only_composer=args.cat_only_composer,
                    cont_composer=spec.cont_composer or args.cont_composer,
                    calibration_split=splits["valid"],
                    apply_clinical_constraints=spec.apply_clinical_constraints,
                )
                summary = report["summary"]
            rows.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "label": spec.label,
                    "seed": seed,
                    "scenario": scenario,
                    "holdout_rate": float(rate),
                    "apply_clinical_constraints": bool(spec.apply_clinical_constraints),
                    "run_dir": str(run_dir),
                    "eval_dir": str(eval_dir),
                    **summary,
                }
            )
    return rows


def _rate_tag(rate: float) -> str:
    return str(float(rate)).replace(".", "p")


if __name__ == "__main__":
    main()
