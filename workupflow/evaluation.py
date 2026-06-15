from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

try:  # scipy is a transitive dependency of scikit-learn, but keep this defensive.
    from scipy.stats import ks_2samp, wasserstein_distance
except Exception:  # pragma: no cover
    ks_2samp = None
    wasserstein_distance = None

from .config import DatasetConfig
from .constraints import ClinicalConstraintEngine
from .data import EHRImputationDataset, EHRPreprocessor, TensorSplit
from .flow import batch_to_device, sample_imputations
from .masks import make_fixed_holdout_masks
from .model import WorkupFlowModel


SCENARIO_ALIASES = {
    "mixed": "mixed",
    "cell": "cell",
    "cell-mcar": "cell",
    "cell_mcar": "cell",
    "panel": "panel",
    "panel-block": "panel",
    "panel_block": "panel",
    "mar": "mar",
    "mar-like": "mar",
    "mar_like": "mar",
}

CONT_COMPOSER_ALIASES = {
    "auto": "auto",
    "off": "off",
    "none": "off",
    "false": "off",
    "flow": "off",
    "flow-only": "off",
    "flow_only": "off",
    "greedy": "greedy",
    "legacy": "greedy",
    "guarded": "guarded",
    "risk_guarded": "guarded",
    "risk-guarded": "guarded",
    "clinical_safe": "clinical_safe",
    "clinical-safe": "clinical_safe",
    "safe": "clinical_safe",
    "split_clinical_safe": "split_clinical_safe",
    "split-clinical-safe": "split_clinical_safe",
    "split_safe": "split_clinical_safe",
    "split-safe": "split_clinical_safe",
}


def evaluate_model(
    model: WorkupFlowModel,
    split: TensorSplit,
    train_split: TensorSplit,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    constraint_engine: ClinicalConstraintEngine,
    output_dir: Path,
    split_name: str = "test",
    batch_size: int = 256,
    device: str | torch.device = "cpu",
    nfe: int = 30,
    max_rows: int | None = None,
    n_imputations: int = 1,
    scenarios: list[str] | tuple[str, ...] | None = None,
    holdout_rates: list[float] | tuple[float, ...] | None = None,
    cat_only_composer: bool = False,
    cont_composer: str = "auto",
    calibration_split: TensorSplit | None = None,
    apply_clinical_constraints: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    eval_split = _limit_split(split, max_rows)
    scenario_list = _normalise_scenarios(scenarios)
    rate_list = [float(v) for v in (holdout_rates or [0.2])]
    main_scenario = scenario_list[0]
    main_rate = rate_list[0]
    n_samples = max(int(n_imputations), 1)
    cont_composer_mode = _resolve_cont_composer_mode(cont_composer, cat_only_composer)
    sample_constraint_engine = constraint_engine if apply_clinical_constraints else None
    if sample_constraint_engine is None and cont_composer_mode in {"clinical_safe", "split_clinical_safe"}:
        cont_composer_mode = "guarded"
    calibration_source = calibration_split or train_split

    cont_holdout, cat_holdout = _make_holdout(
        eval_split,
        config,
        preprocessor,
        scenario=main_scenario,
        holdout_rate=main_rate,
        seed=2026,
    )
    calibration = _calibrate_sample_selection(
        model,
        train_split,
        calibration_source,
        config,
        preprocessor,
        sample_constraint_engine,
        batch_size,
        device,
        nfe,
        n_samples,
        main_scenario,
        main_rate,
        calibrate_cont=cont_composer_mode != "off",
        calibrate_cat=True,
        cont_composer_mode=cont_composer_mode,
    )
    sample_outputs = [
        _sample_split(model, eval_split, cont_holdout, cat_holdout, sample_constraint_engine, batch_size, device, nfe)
        for _ in range(n_samples)
    ]
    samples = _combine_sample_outputs(sample_outputs, eval_split, calibration)
    samples = _project_combined_samples(samples, eval_split, sample_constraint_engine, calibration)
    imputed = completed_frame(
        eval_split,
        preprocessor,
        samples["x_cont"],
        samples["cat_labels"],
        samples["cont_impute_mask"],
        samples["cat_impute_mask"],
    )
    if apply_clinical_constraints:
        imputed = constraint_engine.postprocess_frame(imputed, samples["cont_impute_mask"], samples["cat_impute_mask"])
    imputed_path = output_dir / f"imputed_{split_name}.csv"
    imputed.to_csv(imputed_path, index=False)
    if n_samples > 1:
        _write_multiple_imputations(
            output_dir / "multiple_imputations",
            split_name,
            eval_split,
            preprocessor,
            sample_outputs,
            constraint_engine,
        )

    imputation = imputation_metrics(eval_split, imputed, config, cont_holdout, cat_holdout)
    clinical = constraint_engine.frame_report(imputed).__dict__
    distribution = distribution_metrics(eval_split, imputed, config, cont_holdout, cat_holdout)
    probabilistic = probabilistic_metrics(eval_split, sample_outputs, preprocessor, config, cont_holdout, cat_holdout)
    inference = statistical_inference_report(train_split.frame, eval_split.frame, imputed, config)
    stratified = stratified_error_reports(
        eval_split,
        imputed,
        config,
        preprocessor,
        cont_holdout,
        cat_holdout,
        output_dir / "stratified_reports",
    )
    prototype = prototype_reports(
        model,
        eval_split,
        config,
        preprocessor,
        output_dir / "prototype_reports",
        device,
        imputed=imputed,
        cont_holdout=cont_holdout,
        cat_holdout=cat_holdout,
    )
    utility = utility_report(train_split.frame, eval_split.frame, imputed, config)

    report = {
        "split": split_name,
        "n_rows": int(len(eval_split.frame)),
        "holdout": {
            "scenario": main_scenario,
            "holdout_rate": main_rate,
            "n_imputations": n_samples,
            "cont_composer": cont_composer_mode,
            "cat_only_composer": bool(cat_only_composer),
        },
        "imputation": imputation,
        "distribution": distribution,
        "probabilistic": probabilistic,
        "inference": inference,
        "clinical": clinical,
        "prototype": prototype,
        "stratified": stratified,
        "utility": utility,
        "calibration": calibration,
    }
    report["summary"] = summary_from_report(report)
    report["missingness_sensitivity"] = missingness_sensitivity(
        model,
        eval_split,
        config,
        preprocessor,
        sample_constraint_engine,
        batch_size,
        device,
        nfe,
        scenario_list,
        rate_list,
        n_samples=n_samples,
        cat_only_composer=cat_only_composer,
        cont_composer=cont_composer_mode,
        train_split=train_split,
        calibration_split=calibration_source,
        report_constraint_engine=constraint_engine,
        apply_clinical_constraints=apply_clinical_constraints,
        main_cache={
            "scenario": main_scenario,
            "holdout_rate": main_rate,
            "imputation": imputation,
            "clinical": clinical,
            "distribution": distribution,
            "summary": report["summary"],
        },
    )

    (output_dir / "imputation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_csv(output_dir / "summary_metrics.csv", report["summary"])
    write_clinical_reports(output_dir / "clinical_reports", report["clinical"])
    write_distribution_reports(output_dir / "distribution_reports", report["distribution"])
    write_probabilistic_reports(output_dir / "probabilistic_reports", report["probabilistic"])
    write_inference_reports(output_dir / "inference_reports", report["inference"])
    write_missingness_report(output_dir / "missingness_reports", report["missingness_sensitivity"])
    return report


def completed_frame(
    split: TensorSplit,
    preprocessor: EHRPreprocessor,
    x_cont_norm: torch.Tensor,
    cat_labels: torch.Tensor,
    cont_impute_mask: torch.Tensor,
    cat_impute_mask: torch.Tensor,
) -> pd.DataFrame:
    frame = split.frame.copy()
    x_orig = preprocessor.target_cont_to_frame(x_cont_norm.detach().cpu().numpy())
    cont_mask = cont_impute_mask.detach().cpu().numpy()
    for idx, col in enumerate(preprocessor.config.spec.target_num):
        values = frame[col].copy()
        rows = np.where(cont_mask[:, idx])[0]
        values.iloc[rows] = x_orig[col].iloc[rows]
        frame[col] = values
    if preprocessor.config.spec.target_cat:
        labels = cat_labels.detach().cpu().numpy()
        cat_mask = cat_impute_mask.detach().cpu().numpy()
        inverse_maps = {
            col: {v: k for k, v in preprocessor.cat_maps.get(col, {}).items()}
            for col in preprocessor.config.spec.target_cat
        }
        for idx, col in enumerate(preprocessor.config.spec.target_cat):
            values = frame[col].copy()
            rows = np.where(cat_mask[:, idx])[0]
            if len(rows):
                values.iloc[rows] = [inverse_maps[col].get(int(v), int(v)) for v in labels[rows, idx]]
            frame[col] = values
    return frame


def imputation_metrics(
    split: TensorSplit,
    imputed: pd.DataFrame,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> dict[str, Any]:
    cont = {}
    maes = []
    rmses = []
    nrmses = []
    cont_mask = cont_holdout.detach().cpu().numpy()
    for idx, col in enumerate(config.spec.target_num):
        rows = cont_mask[:, idx]
        if not rows.any():
            continue
        true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").to_numpy(dtype=float)
        pred = pd.to_numeric(imputed.loc[rows, col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(true) & np.isfinite(pred)
        if not ok.any():
            continue
        err = pred[ok] - true[ok]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        scale = float(np.nanstd(true[ok])) or 1.0
        nrmse = rmse / max(scale, 1e-6)
        cont[col] = {"mae": mae, "rmse": rmse, "nrmse": nrmse, "n": int(ok.sum())}
        maes.append(mae)
        rmses.append(rmse)
        nrmses.append(nrmse)
    cat = {}
    cat_errors = []
    cat_mask = cat_holdout.detach().cpu().numpy() if cat_holdout.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    for idx, col in enumerate(config.spec.target_cat):
        rows = cat_mask[:, idx]
        if not rows.any():
            continue
        true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").fillna(0).astype(int).to_numpy()
        pred = pd.to_numeric(imputed.loc[rows, col], errors="coerce").fillna(0).astype(int).to_numpy()
        acc = float(accuracy_score(true, pred))
        f1 = float(f1_score(true, pred, average="macro", zero_division=0))
        cat[col] = {"accuracy": acc, "macro_f1": f1, "pfc": 1.0 - acc, "n": int(len(true))}
        cat_errors.append(1.0 - acc)
    return {
        "continuous": {
            "mean_mae": _mean(maes),
            "mean_rmse": _mean(rmses),
            "mean_nrmse": _mean(nrmses),
            "by_feature": cont,
        },
        "categorical": {
            "mean_error": _mean(cat_errors, default=0.0),
            "mean_pfc": _mean(cat_errors, default=0.0),
            "by_feature": cat,
        },
    }


def distribution_metrics(
    split: TensorSplit,
    imputed: pd.DataFrame,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> dict[str, Any]:
    cont_by_feature = {}
    w_values = []
    ks_values = []
    js_values = []
    cont_mask = cont_holdout.detach().cpu().numpy()
    for idx, col in enumerate(config.spec.target_num):
        rows = cont_mask[:, idx]
        if not rows.any():
            continue
        true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").to_numpy(dtype=float)
        pred = pd.to_numeric(imputed.loc[rows, col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(true) & np.isfinite(pred)
        if ok.sum() < 2:
            continue
        true = true[ok]
        pred = pred[ok]
        wasserstein = _wasserstein(true, pred)
        ks_stat = _ks(true, pred)
        js_dist = _js_continuous(true, pred)
        cont_by_feature[col] = {
            "wasserstein": wasserstein,
            "ks_statistic": ks_stat,
            "js_distance": js_dist,
            "mean_bias": float(np.mean(pred - true)),
            "n": int(ok.sum()),
        }
        if wasserstein is not None:
            w_values.append(wasserstein)
        if ks_stat is not None:
            ks_values.append(ks_stat)
        if js_dist is not None:
            js_values.append(js_dist)

    cat_by_feature = {}
    tv_values = []
    cat_js_values = []
    cat_mask = cat_holdout.detach().cpu().numpy() if cat_holdout.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    for idx, col in enumerate(config.spec.target_cat):
        rows = cat_mask[:, idx]
        if not rows.any():
            continue
        true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").fillna(0).astype(int).to_numpy()
        pred = pd.to_numeric(imputed.loc[rows, col], errors="coerce").fillna(0).astype(int).to_numpy()
        card = max(int(config.spec.cat_cardinalities.get(col, 2)), int(true.max(initial=0)) + 1, int(pred.max(initial=0)) + 1)
        true_hist = np.bincount(true.clip(0, card - 1), minlength=card).astype(float)
        pred_hist = np.bincount(pred.clip(0, card - 1), minlength=card).astype(float)
        true_p = true_hist / max(true_hist.sum(), 1.0)
        pred_p = pred_hist / max(pred_hist.sum(), 1.0)
        tv = float(0.5 * np.abs(true_p - pred_p).sum())
        js_dist = _js_from_probs(true_p, pred_p)
        cat_by_feature[col] = {"total_variation": tv, "js_distance": js_dist, "n": int(len(true))}
        tv_values.append(tv)
        cat_js_values.append(js_dist)

    return {
        "continuous": {
            "mean_wasserstein": _mean(w_values),
            "mean_ks_statistic": _mean(ks_values),
            "mean_js_distance": _mean(js_values),
            "by_feature": cont_by_feature,
        },
        "categorical": {
            "mean_total_variation": _mean(tv_values, default=0.0),
            "mean_js_distance": _mean(cat_js_values, default=0.0),
            "by_feature": cat_by_feature,
        },
        "correlation": {
            "pearson": _correlation_error(split.frame, imputed, config, method="pearson"),
            "spearman": _correlation_error(split.frame, imputed, config, method="spearman"),
        },
    }


def probabilistic_metrics(
    split: TensorSplit,
    sample_outputs: list[dict[str, torch.Tensor]],
    preprocessor: EHRPreprocessor,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> dict[str, Any]:
    n_samples = len(sample_outputs)
    cont_result: dict[str, Any] = {"n_imputations": n_samples, "by_feature": {}}
    crps_values = []
    ncrps_values = []
    coverage90 = []
    coverage95 = []
    width90 = []
    width95 = []
    if config.spec.target_num:
        cont_samples = np.stack(
            [
                preprocessor.target_cont_to_frame(sample["x_cont"].detach().cpu().numpy())[config.spec.target_num].to_numpy(dtype=float)
                for sample in sample_outputs
            ],
            axis=0,
        )
        mask = cont_holdout.detach().cpu().numpy()
        for idx, col in enumerate(config.spec.target_num):
            rows = mask[:, idx]
            if not rows.any():
                continue
            true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").to_numpy(dtype=float)
            forecasts = cont_samples[:, rows, idx]
            ok = np.isfinite(true) & np.isfinite(forecasts).all(axis=0)
            if not ok.any():
                continue
            true = true[ok]
            forecasts = forecasts[:, ok]
            crps_arr = _ensemble_crps(forecasts, true)
            crps = float(np.mean(crps_arr))
            denom = _robust_scale(true)
            ncrps = crps / denom
            row = {"crps": crps, "normalised_crps": ncrps, "n": int(ok.sum())}
            crps_values.append(crps)
            ncrps_values.append(ncrps)
            if n_samples >= 2:
                q05, q95 = np.quantile(forecasts, [0.05, 0.95], axis=0)
                q025, q975 = np.quantile(forecasts, [0.025, 0.975], axis=0)
                cov90 = float(((true >= q05) & (true <= q95)).mean())
                cov95 = float(((true >= q025) & (true <= q975)).mean())
                wid90 = float(np.mean(q95 - q05))
                wid95 = float(np.mean(q975 - q025))
                row.update(
                    {
                        "coverage_90": cov90,
                        "coverage_95": cov95,
                        "interval_width_90": wid90,
                        "interval_width_95": wid95,
                    }
                )
                coverage90.append(cov90)
                coverage95.append(cov95)
                width90.append(wid90)
                width95.append(wid95)
            cont_result["by_feature"][col] = row
    cont_result.update(
        {
            "mean_crps": _mean(crps_values),
            "mean_normalised_crps": _mean(ncrps_values),
            "mean_coverage_90": _mean(coverage90),
            "mean_coverage_95": _mean(coverage95),
            "mean_interval_width_90": _mean(width90),
            "mean_interval_width_95": _mean(width95),
        }
    )

    cat_result: dict[str, Any] = {"by_feature": {}}
    briers = []
    eces = []
    if config.spec.target_cat:
        probs = np.stack([sample["y_cat"].detach().cpu().numpy() for sample in sample_outputs], axis=0).mean(axis=0)
        mask = cat_holdout.detach().cpu().numpy()
        for idx, col in enumerate(config.spec.target_cat):
            rows = mask[:, idx]
            if not rows.any():
                continue
            true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").fillna(0).astype(int).to_numpy()
            pred_probs = probs[rows, idx, :]
            if pred_probs.size == 0:
                continue
            true = true.clip(0, pred_probs.shape[1] - 1)
            one_hot = np.eye(pred_probs.shape[1])[true]
            brier = float(np.mean(np.sum((pred_probs - one_hot) ** 2, axis=1)))
            ece = _expected_calibration_error(pred_probs, true)
            cat_result["by_feature"][col] = {"brier": brier, "ece": ece, "n": int(len(true))}
            briers.append(brier)
            eces.append(ece)
    cat_result.update({"mean_brier": _mean(briers, default=0.0), "mean_ece": _mean(eces, default=0.0)})
    return {"continuous": cont_result, "categorical": cat_result}


def prototype_reports(
    model: WorkupFlowModel,
    split: TensorSplit,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    output_dir: Path,
    device: str | torch.device,
    imputed: pd.DataFrame | None = None,
    cont_holdout: torch.Tensor | None = None,
    cat_holdout: torch.Tensor | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        probs, _, ids, _ = model.infer_prototypes(split.action_features.to(device))
    probs_np = probs.detach().cpu().numpy()
    ids_np = ids.detach().cpu().numpy()
    usage = pd.DataFrame(
        {
            "prototype": np.arange(probs_np.shape[1]),
            "mean_probability": probs_np.mean(axis=0),
            "hard_count": [(ids_np == k).sum() for k in range(probs_np.shape[1])],
            "hard_fraction": [(ids_np == k).mean() for k in range(probs_np.shape[1])],
        }
    )
    usage.to_csv(output_dir / "prototype_usage.csv", index=False)

    panel_rows = []
    target_mask = np.concatenate([split.cont_mask.numpy(), split.cat_mask.numpy()], axis=1) if split.cat_mask.shape[1] else split.cont_mask.numpy()
    panel_ids = np.asarray(preprocessor.target_panel_indices)
    for k in range(probs_np.shape[1]):
        rows = ids_np == k
        for panel_idx, panel in enumerate(preprocessor.panel_names):
            cols = np.where(panel_ids == panel_idx)[0]
            value = float(target_mask[rows][:, cols].mean()) if rows.any() and cols.size else 0.0
            panel_rows.append({"prototype": k, "panel": panel, "completeness": value})
    pd.DataFrame(panel_rows).to_csv(output_dir / "prototype_panel_heatmap.csv", index=False)

    proto_errors = {}
    if imputed is not None and cont_holdout is not None and cat_holdout is not None:
        rows = []
        for k in range(probs_np.shape[1]):
            row_mask = ids_np == k
            metrics = _subset_error_summary(split, imputed, config, cont_holdout, cat_holdout, row_mask=row_mask)
            rows.append({"prototype": k, **metrics})
            proto_errors[str(k)] = metrics
        pd.DataFrame(rows).to_csv(output_dir / "prototype_imputation_error.csv", index=False)

    return {
        "n_prototypes": int(probs_np.shape[1]),
        "usage_entropy": float(-(probs_np.mean(axis=0) * np.log(probs_np.mean(axis=0) + 1e-8)).sum()),
        "min_usage": float(usage["hard_fraction"].min()),
        "prototype_error": proto_errors,
    }


def stratified_error_reports(
    split: TensorSplit,
    imputed: pd.DataFrame,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_rows = []
    panel_ids = np.asarray(preprocessor.target_panel_indices)
    n_cont = len(config.spec.target_num)
    cont_panel_ids = panel_ids[:n_cont]
    cat_panel_ids = panel_ids[n_cont:]
    panel_summary = {}
    for panel_idx, panel in enumerate(preprocessor.panel_names):
        metrics = _subset_error_summary(
            split,
            imputed,
            config,
            cont_holdout,
            cat_holdout,
            cont_col_mask=cont_panel_ids == panel_idx,
            cat_col_mask=cat_panel_ids == panel_idx,
        )
        panel_rows.append({"panel": panel, **metrics})
        panel_summary[panel] = metrics
    pd.DataFrame(panel_rows).to_csv(output_dir / "panel_imputation_error.csv", index=False)

    observation_rows = []
    target_mask = np.concatenate([split.cont_mask.numpy(), split.cat_mask.numpy()], axis=1) if split.cat_mask.shape[1] else split.cont_mask.numpy()
    intensity = target_mask.mean(axis=1) if target_mask.shape[1] else np.zeros(len(split.frame))
    bins = [
        ("low_observation", intensity <= 0.33),
        ("medium_observation", (intensity > 0.33) & (intensity <= 0.66)),
        ("high_observation", intensity > 0.66),
    ]
    observation_summary = {}
    for name, row_mask in bins:
        metrics = _subset_error_summary(split, imputed, config, cont_holdout, cat_holdout, row_mask=row_mask)
        observation_rows.append({"stratum": name, **metrics})
        observation_summary[name] = metrics
    pd.DataFrame(observation_rows).to_csv(output_dir / "observation_intensity_error.csv", index=False)
    return {"panel": panel_summary, "observation_intensity": observation_summary}


def missingness_sensitivity(
    model: WorkupFlowModel,
    split: TensorSplit,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    constraint_engine: ClinicalConstraintEngine | None,
    batch_size: int,
    device: str | torch.device,
    nfe: int,
    scenarios: list[str],
    holdout_rates: list[float],
    n_samples: int = 1,
    cat_only_composer: bool = False,
    cont_composer: str = "auto",
    train_split: TensorSplit | None = None,
    calibration_split: TensorSplit | None = None,
    report_constraint_engine: ClinicalConstraintEngine | None = None,
    apply_clinical_constraints: bool = True,
    main_cache: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    report_engine = report_constraint_engine or constraint_engine
    cont_composer_mode = _resolve_cont_composer_mode(cont_composer, cat_only_composer)
    if constraint_engine is None and cont_composer_mode in {"clinical_safe", "split_clinical_safe"}:
        cont_composer_mode = "guarded"
    calibration_source = calibration_split or train_split or split
    for scenario in scenarios:
        for rate in holdout_rates:
            if (
                main_cache is not None
                and scenario == main_cache.get("scenario")
                and abs(float(rate) - float(main_cache.get("holdout_rate", -1.0))) < 1e-12
            ):
                summary = main_cache["summary"]
                rows.append(
                    {
                        "scenario": scenario,
                        "holdout_rate": float(rate),
                        "cont_nrmse": summary.get("valid_cont_nrmse"),
                        "cat_error": summary.get("valid_cat_error"),
                        "structural_residual_z": summary.get("structural_residual_z"),
                        "bound_violation_rate": summary.get("bound_violation_rate"),
                        "logic_violation_rate": summary.get("logic_violation_rate"),
                        "wasserstein": summary.get("distribution_wasserstein"),
                        "correlation_mae": summary.get("pearson_corr_mae"),
                        "overall_score": summary.get("valid_overall_score"),
                    }
                )
                continue
            cont_holdout, cat_holdout = _make_holdout(
                split,
                config,
                preprocessor,
                scenario=scenario,
                holdout_rate=float(rate),
                seed=2026 + int(float(rate) * 1000),
            )
            if cat_only_composer or cont_composer_mode != "off":
                calibration = _calibrate_sample_selection(
                    model,
                    train_split or split,
                    calibration_source,
                    config,
                    preprocessor,
                    constraint_engine,
                    batch_size,
                    device,
                    nfe,
                    n_samples,
                    scenario,
                    float(rate),
                    calibrate_cont=cont_composer_mode != "off",
                    calibrate_cat=True,
                    cont_composer_mode=cont_composer_mode,
                )
                sample_outputs = [
                    _sample_split(model, split, cont_holdout, cat_holdout, constraint_engine, batch_size, device, nfe)
                    for _ in range(max(int(n_samples), 1))
                ]
                sample = _combine_sample_outputs(sample_outputs, split, calibration)
                sample = _project_combined_samples(sample, split, constraint_engine, calibration)
            else:
                sample = _sample_split(model, split, cont_holdout, cat_holdout, constraint_engine, batch_size, device, nfe)
            imputed = completed_frame(
                split,
                preprocessor,
                sample["x_cont"],
                sample["cat_labels"],
                sample["cont_impute_mask"],
                sample["cat_impute_mask"],
            )
            if apply_clinical_constraints and constraint_engine is not None:
                imputed = constraint_engine.postprocess_frame(imputed, sample["cont_impute_mask"], sample["cat_impute_mask"])
            mini_report = {
                "n_rows": int(len(split.frame)),
                "imputation": imputation_metrics(split, imputed, config, cont_holdout, cat_holdout),
                "clinical": report_engine.frame_report(imputed).__dict__ if report_engine is not None else {},
                "distribution": distribution_metrics(split, imputed, config, cont_holdout, cat_holdout),
                "probabilistic": {"continuous": {}, "categorical": {}},
                "utility": {},
            }
            summary = summary_from_report(mini_report)
            rows.append(
                {
                    "scenario": scenario,
                    "holdout_rate": float(rate),
                    "cont_nrmse": summary.get("valid_cont_nrmse"),
                    "cat_error": summary.get("valid_cat_error"),
                    "structural_residual_z": summary.get("structural_residual_z"),
                    "bound_violation_rate": summary.get("bound_violation_rate"),
                    "logic_violation_rate": summary.get("logic_violation_rate"),
                    "wasserstein": summary.get("distribution_wasserstein"),
                    "correlation_mae": summary.get("pearson_corr_mae"),
                    "overall_score": summary.get("valid_overall_score"),
                }
            )
    return rows


def utility_report(train_frame: pd.DataFrame, real_test: pd.DataFrame, imputed_test: pd.DataFrame, config: DatasetConfig) -> dict[str, Any]:
    label = _label_column(config)
    if label not in train_frame:
        return {"enabled": False}
    feature_cols = [c for c in config.spec.target_num + config.spec.target_cat if c != label]
    x_train = _numeric_matrix(train_frame, feature_cols)
    y_train = pd.to_numeric(train_frame[label], errors="coerce").fillna(0).astype(int).to_numpy()
    x_real = _numeric_matrix(real_test, feature_cols)
    x_imp = _numeric_matrix(imputed_test, feature_cols)
    y_test = pd.to_numeric(real_test[label], errors="coerce").fillna(0).astype(int).to_numpy()
    result = {"enabled": True, "label": label}
    try:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        clf.fit(x_train, y_train)
        result["logistic_real"] = _classifier_scores(clf, x_real, y_test)
        result["logistic_imputed"] = _classifier_scores(clf, x_imp, y_test)
        result["logistic_gap"] = _score_gap(result["logistic_real"], result["logistic_imputed"])
    except Exception as exc:  # pragma: no cover - defensive metric path
        result["logistic_error"] = str(exc)
    try:
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=7,
        )
        xgb.fit(x_train, y_train)
        result["xgboost_real"] = _classifier_scores(xgb, x_real, y_test)
        result["xgboost_imputed"] = _classifier_scores(xgb, x_imp, y_test)
        result["xgboost_gap"] = _score_gap(result["xgboost_real"], result["xgboost_imputed"])
    except Exception as exc:
        result["xgboost_error"] = str(exc)
    return result


def statistical_inference_report(
    train_frame: pd.DataFrame,
    real_test: pd.DataFrame,
    imputed_test: pd.DataFrame,
    config: DatasetConfig,
    n_bootstrap: int = 100,
    max_features: int = 12,
) -> dict[str, Any]:
    """CFMI-style statistical inference fidelity: PB, CR, and AW.

    The complete-data reference is a logistic model fitted on the unmasked
    evaluation frame. The imputed estimate and bootstrap interval are fitted on
    the corresponding imputed evaluation frame using the same features and
    scaling, so coefficients are comparable on a standardized scale.
    """

    label = _label_column(config)
    if label not in train_frame or label not in real_test or label not in imputed_test:
        return {"enabled": False, "reason": f"label column {label!r} not found"}
    y = pd.to_numeric(real_test[label], errors="coerce").fillna(0).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {"enabled": False, "label": label, "reason": "evaluation label has fewer than two classes"}

    feature_cols = _select_inference_features(train_frame, config, label, max_features=max_features)
    if not feature_cols:
        return {"enabled": False, "label": label, "reason": "no usable target features"}

    try:
        x_ref_raw, x_imp_raw = _paired_numeric_matrices(real_test, imputed_test, feature_cols)
        scaler = StandardScaler()
        x_ref = scaler.fit_transform(x_ref_raw)
        x_imp = scaler.transform(x_imp_raw)
        ref_coef = _fit_logistic_coefficients(x_ref, y)
        imp_coef = _fit_logistic_coefficients(x_imp, y)
    except Exception as exc:
        return {"enabled": False, "label": label, "features": feature_cols, "reason": str(exc)}

    boot = _bootstrap_logistic_coefficients(x_imp, y, n_bootstrap=n_bootstrap, seed=91027)
    if boot.shape[0] >= max(10, min(30, n_bootstrap // 4)):
        ci_low = np.percentile(boot, 2.5, axis=0)
        ci_high = np.percentile(boot, 97.5, axis=0)
    else:
        ci_low = np.full_like(imp_coef, np.nan, dtype=float)
        ci_high = np.full_like(imp_coef, np.nan, dtype=float)

    coef_scale = _coefficient_bias_scale(ref_coef)
    percent_bias = 100.0 * (imp_coef - ref_coef) / coef_scale
    ci_width = ci_high - ci_low
    covered = (ref_coef >= ci_low) & (ref_coef <= ci_high)
    rows = []
    for idx, feature in enumerate(feature_cols):
        row = {
            "feature": feature,
            "reference_coef": float(ref_coef[idx]),
            "imputed_coef": float(imp_coef[idx]),
            "percent_bias": float(percent_bias[idx]),
            "abs_percent_bias": float(abs(percent_bias[idx])),
            "ci_low_95": _finite_or_none(ci_low[idx]),
            "ci_high_95": _finite_or_none(ci_high[idx]),
            "covered_95": None if not np.isfinite(ci_low[idx]) or not np.isfinite(ci_high[idx]) else bool(covered[idx]),
            "ci_width_95": _finite_or_none(ci_width[idx]),
            "relative_ci_width_95": _finite_or_none(ci_width[idx] / coef_scale[idx]),
        }
        rows.append(row)

    pb_values = [row["percent_bias"] for row in rows if row["percent_bias"] is not None and np.isfinite(row["percent_bias"])]
    abs_pb_values = [
        row["abs_percent_bias"] for row in rows if row["abs_percent_bias"] is not None and np.isfinite(row["abs_percent_bias"])
    ]
    width_values = [row["ci_width_95"] for row in rows if row["ci_width_95"] is not None and np.isfinite(row["ci_width_95"])]
    rel_width_values = [
        row["relative_ci_width_95"]
        for row in rows
        if row["relative_ci_width_95"] is not None and np.isfinite(row["relative_ci_width_95"])
    ]
    coverage_values = [float(row["covered_95"]) for row in rows if row["covered_95"] is not None]
    summary = {
        "n_features": int(len(rows)),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_success": int(boot.shape[0]),
        "mean_percent_bias": _mean(pb_values),
        "mean_abs_percent_bias": _mean(abs_pb_values),
        "coverage_rate": _mean(coverage_values),
        "average_width": _mean(width_values),
        "relative_average_width": _mean(rel_width_values),
        "pb": _mean(abs_pb_values),
        "cr": _mean(coverage_values),
        "aw": _mean(width_values),
    }
    return {
        "enabled": True,
        "label": label,
        "model": "standardized_logistic",
        "features": feature_cols,
        "summary": summary,
        "by_feature": rows,
    }


def summary_from_report(report: dict[str, Any]) -> dict[str, Any]:
    imp = report["imputation"]
    clinical = report["clinical"]
    distribution = report.get("distribution", {})
    probabilistic = report.get("probabilistic", {})
    utility = report.get("utility", {})
    inference = report.get("inference", {})
    structural_vals = [
        v.get("scaled_mae")
        for v in clinical.get("structural", {}).values()
        if isinstance(v, dict) and v.get("scaled_mae") is not None
    ]
    cont_nrmse = imp["continuous"].get("mean_nrmse") or 0.0
    cat_error = imp["categorical"].get("mean_error") or 0.0
    structural = _mean(structural_vals, default=0.0)
    bounds = clinical.get("bounds", {}).get("mean_violation", 0.0)
    logic = _mean(list(clinical.get("logic", {}).values()), default=0.0)
    dist_w = distribution.get("continuous", {}).get("mean_wasserstein")
    dist_ks = distribution.get("continuous", {}).get("mean_ks_statistic")
    dist_js = distribution.get("continuous", {}).get("mean_js_distance")
    pearson = distribution.get("correlation", {}).get("pearson", {})
    spearman = distribution.get("correlation", {}).get("spearman", {})
    prob_cont = probabilistic.get("continuous", {})
    inf_summary = inference.get("summary", {}) if isinstance(inference, dict) else {}
    utility_abs_gap = _utility_abs_gap(utility)
    legacy_score = cont_nrmse + cat_error + 0.1 * structural + 0.05 * bounds
    full_score = (
        cont_nrmse
        + cat_error
        + 0.2 * structural
        + 0.1 * bounds
        + 0.2 * (dist_w or 0.0)
        + 0.2 * (prob_cont.get("mean_normalised_crps") or 0.0)
        + 0.2 * (logic or 0.0)
        + 0.1 * utility_abs_gap
    )
    summary = {
        "n_rows": report["n_rows"],
        "valid_cont_nrmse": cont_nrmse,
        "valid_cat_error": cat_error,
        "structural_residual_z": structural,
        "bound_violation_rate": bounds,
        "logic_violation_rate": logic,
        "distribution_wasserstein": dist_w,
        "distribution_ks": dist_ks,
        "distribution_js": dist_js,
        "pearson_corr_mae": pearson.get("mean_abs_error"),
        "spearman_corr_mae": spearman.get("mean_abs_error"),
        "crps": prob_cont.get("mean_crps"),
        "normalised_crps": prob_cont.get("mean_normalised_crps"),
        "coverage_90": prob_cont.get("mean_coverage_90"),
        "coverage_95": prob_cont.get("mean_coverage_95"),
        "interval_width_90": prob_cont.get("mean_interval_width_90"),
        "interval_width_95": prob_cont.get("mean_interval_width_95"),
        "inference_pb": inf_summary.get("pb"),
        "inference_abs_pb": inf_summary.get("mean_abs_percent_bias"),
        "inference_cr": inf_summary.get("cr"),
        "inference_aw": inf_summary.get("aw"),
        "inference_relative_aw": inf_summary.get("relative_average_width"),
        "inference_n_features": inf_summary.get("n_features"),
        "inference_n_bootstrap_success": inf_summary.get("n_bootstrap_success"),
        "utility_mean_abs_gap": utility_abs_gap,
        "valid_overall_score_legacy": legacy_score,
        "valid_overall_score": full_score,
    }
    for model_name in ("logistic", "xgboost"):
        gap = utility.get(f"{model_name}_gap", {})
        for metric in ("accuracy", "f1_macro", "roc_auc", "auprc"):
            if metric in gap:
                summary[f"utility_{model_name}_{metric}_gap"] = gap[metric]
    return summary


def write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)


def write_clinical_reports(output_dir: Path, clinical: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_dict(clinical.get("structural", {}), orient="index").to_csv(output_dir / "structural_report.csv")
    bounds = clinical.get("bounds", {}).get("by_feature", {})
    pd.DataFrame({"feature": list(bounds), "violation_rate": list(bounds.values())}).to_csv(
        output_dir / "bounds_report.csv",
        index=False,
    )
    severity = clinical.get("bounds", {}).get("by_feature_severity", {})
    pd.DataFrame({"feature": list(severity), "mean_violation_severity": list(severity.values())}).to_csv(
        output_dir / "bounds_severity_report.csv",
        index=False,
    )
    logic = clinical.get("logic", {})
    pd.DataFrame({"constraint": list(logic), "violation_rate": list(logic.values())}).to_csv(
        output_dir / "logic_report.csv",
        index=False,
    )


def write_distribution_reports(output_dir: Path, distribution: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_dict(distribution.get("continuous", {}).get("by_feature", {}), orient="index").to_csv(
        output_dir / "continuous_distribution_report.csv"
    )
    pd.DataFrame.from_dict(distribution.get("categorical", {}).get("by_feature", {}), orient="index").to_csv(
        output_dir / "categorical_distribution_report.csv"
    )
    corr_rows = []
    for method, values in distribution.get("correlation", {}).items():
        corr_rows.append({"method": method, **values})
    pd.DataFrame(corr_rows).to_csv(output_dir / "correlation_report.csv", index=False)


def write_probabilistic_reports(output_dir: Path, probabilistic: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cont = probabilistic.get("continuous", {})
    cat = probabilistic.get("categorical", {})
    pd.DataFrame.from_dict(cont.get("by_feature", {}), orient="index").to_csv(
        output_dir / "continuous_probabilistic_report.csv"
    )
    pd.DataFrame.from_dict(cat.get("by_feature", {}), orient="index").to_csv(
        output_dir / "categorical_probabilistic_report.csv"
    )
    summary_rows = []
    for key, value in cont.items():
        if key != "by_feature":
            summary_rows.append({"domain": "continuous", "metric": key, "value": value})
    for key, value in cat.items():
        if key != "by_feature":
            summary_rows.append({"domain": "categorical", "metric": key, "value": value})
    pd.DataFrame(summary_rows).to_csv(output_dir / "probabilistic_summary.csv", index=False)


def write_inference_reports(output_dir: Path, inference: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    inference = inference if isinstance(inference, dict) else {}
    rows = inference.get("by_feature", [])
    pd.DataFrame(rows).to_csv(output_dir / "statistical_inference_report.csv", index=False)
    summary = inference.get("summary", {})
    summary_rows = [{"metric": key, "value": value} for key, value in summary.items()]
    if "enabled" in inference:
        summary_rows.insert(0, {"metric": "enabled", "value": inference.get("enabled")})
    if "label" in inference:
        summary_rows.insert(1, {"metric": "label", "value": inference.get("label")})
    if "reason" in inference:
        summary_rows.append({"metric": "reason", "value": inference.get("reason")})
    pd.DataFrame(summary_rows).to_csv(output_dir / "statistical_inference_summary.csv", index=False)


def write_missingness_report(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "missingness_sensitivity.csv", index=False)


def _sample_split(
    model: WorkupFlowModel,
    split: TensorSplit,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
    constraint_engine: ClinicalConstraintEngine | None,
    batch_size: int,
    device: str | torch.device,
    nfe: int,
) -> dict[str, torch.Tensor]:
    loader = DataLoader(EHRImputationDataset(split), batch_size=batch_size, shuffle=False)
    xs = []
    ys = []
    y_probs = []
    anchor_xs = []
    anchor_ys = []
    proto_probs = []
    cmasks = []
    kmasks = []
    start = 0
    for batch in loader:
        end = start + batch["x_cont"].shape[0]
        batch = batch_to_device(batch, device)
        sample = sample_imputations(
            model,
            batch,
            cont_holdout[start:end].to(device),
            cat_holdout[start:end].to(device),
            constraint_engine,
            nfe=nfe,
        )
        xs.append(sample["x_cont"].cpu())
        ys.append(sample["cat_labels"].cpu())
        y_probs.append(sample["y_cat"].cpu())
        if sample.get("anchor_cont") is not None:
            anchor_xs.append(sample["anchor_cont"].cpu())
        if sample.get("anchor_y") is not None:
            anchor_ys.append(sample["anchor_y"].cpu())
        if sample.get("prototype_probs") is not None:
            proto_probs.append(sample["prototype_probs"].cpu())
        cmasks.append(sample["cont_impute_mask"].cpu())
        kmasks.append(sample["cat_impute_mask"].cpu())
        start = end
    result = {
        "x_cont": torch.cat(xs, dim=0),
        "cat_labels": torch.cat(ys, dim=0) if ys else split.x_cat,
        "y_cat": torch.cat(y_probs, dim=0) if y_probs else split.x_cat.new_zeros((len(split.frame), 0, 2), dtype=torch.float32),
        "cont_impute_mask": torch.cat(cmasks, dim=0),
        "cat_impute_mask": torch.cat(kmasks, dim=0) if kmasks else split.cat_mask.new_zeros(split.cat_mask.shape),
    }
    if anchor_xs:
        result["anchor_cont"] = torch.cat(anchor_xs, dim=0)
    if anchor_ys:
        result["anchor_y"] = torch.cat(anchor_ys, dim=0)
    if proto_probs:
        result["prototype_probs"] = torch.cat(proto_probs, dim=0)
    return result


def _limit_split(split: TensorSplit, max_rows: int | None) -> TensorSplit:
    if max_rows is None or len(split.frame) <= max_rows:
        return split
    n = int(max_rows)
    return TensorSplit(
        frame=split.frame.iloc[:n].reset_index(drop=True),
        x_cont=split.x_cont[:n],
        cont_mask=split.cont_mask[:n],
        x_cat=split.x_cat[:n],
        cat_mask=split.cat_mask[:n],
        cond_cont=split.cond_cont[:n],
        cond_cat=split.cond_cat[:n],
        action_features=split.action_features[:n],
    )


def _sample_split_rows(split: TensorSplit, max_rows: int | None, seed: int = 7) -> TensorSplit:
    if max_rows is None or len(split.frame) <= max_rows:
        return split
    n = int(max_rows)
    rng = np.random.default_rng(int(seed))
    indices_np = np.sort(rng.choice(len(split.frame), size=n, replace=False))
    indices = torch.as_tensor(indices_np, dtype=torch.long)
    return TensorSplit(
        frame=split.frame.iloc[indices_np].reset_index(drop=True),
        x_cont=split.x_cont[indices],
        cont_mask=split.cont_mask[indices],
        x_cat=split.x_cat[indices],
        cat_mask=split.cat_mask[indices],
        cond_cont=split.cond_cont[indices],
        cond_cat=split.cond_cat[indices],
        action_features=split.action_features[indices],
    )


def _normalise_scenarios(scenarios: list[str] | tuple[str, ...] | None) -> list[str]:
    values = list(scenarios or ["mixed"])
    out = []
    for value in values:
        key = str(value).strip().lower()
        out.append(SCENARIO_ALIASES.get(key, key))
    return out or ["mixed"]


def _resolve_cont_composer_mode(mode: str | None, cat_only_composer: bool = False) -> str:
    key = str(mode or "auto").strip().lower()
    resolved = CONT_COMPOSER_ALIASES.get(key)
    if resolved is None:
        raise ValueError(f"Unknown continuous composer mode: {mode!r}")
    if resolved == "auto":
        return "off" if cat_only_composer else "greedy"
    return resolved


def _make_holdout(
    split: TensorSplit,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    scenario: str,
    holdout_rate: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    policy = SCENARIO_ALIASES.get(scenario, scenario)
    return make_fixed_holdout_masks(
        split.cont_mask,
        split.cat_mask,
        config,
        preprocessor.target_panel_indices,
        scenario=policy,
        seed=seed,
        holdout_rate=holdout_rate,
    )


def _calibrate_sample_selection(
    model: WorkupFlowModel,
    train_split: TensorSplit,
    calibration_split: TensorSplit,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    constraint_engine: ClinicalConstraintEngine | None,
    batch_size: int,
    device: str | torch.device,
    nfe: int,
    n_samples: int,
    scenario: str,
    holdout_rate: float,
    calibrate_cont: bool = True,
    calibrate_cat: bool = True,
    cont_composer_mode: str = "greedy",
) -> dict[str, Any]:
    cont_composer_mode = _resolve_cont_composer_mode(cont_composer_mode, cat_only_composer=False)
    cont_possible = bool(calibrate_cont and config.spec.target_num)
    cat_possible = bool(calibrate_cat and config.spec.target_cat)
    if not cat_possible and (
        not cont_possible
        or (n_samples <= 1 and cont_composer_mode not in {"guarded", "clinical_safe", "split_clinical_safe"})
    ):
        return {
            "enabled": False,
            "target_num": list(config.spec.target_num),
            "target_cat": list(config.spec.target_cat),
            "cont_aggregation": {},
            "cont_aggregation_diagnostics": {},
            "cat_thresholds": {},
            "cont_composer_enabled": False,
            "cat_composer_enabled": False,
            "cont_composer_mode": "off",
        }
    if cont_composer_mode == "split_clinical_safe":
        return _calibrate_split_clinical_safe(
            model,
            train_split,
            calibration_split,
            config,
            preprocessor,
            constraint_engine,
            batch_size,
            device,
            nfe,
            n_samples,
            scenario,
            holdout_rate,
            cont_possible=cont_possible,
            cat_possible=cat_possible,
            calibrate_cat=calibrate_cat,
        )
    cal_split = _sample_split_rows(calibration_split, 512, seed=1701 + int(float(holdout_rate) * 1000))
    cont_holdout, cat_holdout = _make_holdout(
        cal_split,
        config,
        preprocessor,
        scenario=scenario,
        holdout_rate=holdout_rate,
        seed=1701,
    )
    cal_n_samples = max(1, min(int(n_samples), 3))
    cal_nfe = max(2, min(int(nfe), 8))
    outputs = [
        _sample_split(model, cal_split, cont_holdout, cat_holdout, constraint_engine, batch_size, device, cal_nfe)
        for _ in range(cal_n_samples)
    ]
    cat_train_priors = _cat_train_priors(train_split, config) if calibrate_cat else []
    cat_prototype_priors = (
        _cat_prototype_priors(model, train_split, config, batch_size, device, cat_train_priors)
        if calibrate_cat
        else None
    )
    cat_calibration = {
        "enabled": True,
        "target_cat": list(config.spec.target_cat),
        "cat_train_priors": cat_train_priors,
        "cat_prototype_priors": cat_prototype_priors,
    }
    cat_modes, cat_thresholds = (
        _choose_cat_calibration(outputs, cal_split, config, cat_holdout, cat_calibration)
        if calibrate_cat
        else ({}, {})
    )
    cont_train_priors = _cont_train_priors(train_split, config) if cont_possible else {}
    cont_prototype_centers = (
        _cont_prototype_centers(model, train_split, config, batch_size, device, cont_train_priors.get("mean", []))
        if cont_possible and cont_composer_mode in {"guarded", "clinical_safe", "split_clinical_safe"}
        else None
    )
    cont_calibration = {
        "enabled": True,
        "target_num": list(config.spec.target_num),
        "target_cat": list(config.spec.target_cat),
        "cont_train_priors": cont_train_priors,
        "cont_prototype_centers": cont_prototype_centers,
        "cat_probability_modes": cat_modes,
        "cat_thresholds": cat_thresholds,
        "cat_train_priors": cat_train_priors,
        "cat_prototype_priors": cat_prototype_priors,
    }
    cont_modes, cont_diagnostics = (
        _choose_cont_aggregation(
            outputs,
            cal_split,
            preprocessor,
            config,
            cont_holdout,
            calibration=cont_calibration,
            mode=cont_composer_mode,
            constraint_engine=constraint_engine,
            cat_holdout=cat_holdout,
        )
        if cont_possible
        else ({}, {})
    )
    return {
        "enabled": True,
        "n_rows": int(len(cal_split.frame)),
        "n_imputations": cal_n_samples,
        "nfe": cal_nfe,
        "target_num": list(config.spec.target_num),
        "target_cat": list(config.spec.target_cat),
        "cont_composer_enabled": bool(cont_possible),
        "cat_composer_enabled": bool(cat_possible),
        "cont_composer_mode": cont_composer_mode if cont_possible else "off",
        "cont_aggregation": cont_modes,
        "cont_aggregation_diagnostics": cont_diagnostics,
        "cont_train_priors": cont_train_priors,
        "cont_prototype_centers": cont_prototype_centers,
        "cat_probability_modes": cat_modes,
        "cat_thresholds": cat_thresholds,
        "cat_train_priors": cat_train_priors,
        "cat_prototype_priors": cat_prototype_priors,
    }


def _calibrate_split_clinical_safe(
    model: WorkupFlowModel,
    train_split: TensorSplit,
    calibration_split: TensorSplit,
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    constraint_engine: ClinicalConstraintEngine | None,
    batch_size: int,
    device: str | torch.device,
    nfe: int,
    n_samples: int,
    scenario: str,
    holdout_rate: float,
    cont_possible: bool,
    cat_possible: bool,
    calibrate_cat: bool = True,
) -> dict[str, Any]:
    cal_n_samples = max(1, min(int(n_samples), 3))
    cal_nfe = max(2, min(int(nfe), 8))

    cat_cal_split = _limit_split(train_split, 512)
    cat_cont_holdout, cat_holdout = _make_holdout(
        cat_cal_split,
        config,
        preprocessor,
        scenario=scenario,
        holdout_rate=holdout_rate,
        seed=1701,
    )
    cat_outputs = [
        _sample_split(model, cat_cal_split, cat_cont_holdout, cat_holdout, constraint_engine, batch_size, device, cal_nfe)
        for _ in range(cal_n_samples)
    ]
    cat_train_priors = _cat_train_priors(train_split, config) if calibrate_cat else []
    cat_prototype_priors = (
        _cat_prototype_priors(model, train_split, config, batch_size, device, cat_train_priors)
        if calibrate_cat
        else None
    )
    cat_calibration = {
        "enabled": True,
        "target_cat": list(config.spec.target_cat),
        "cat_train_priors": cat_train_priors,
        "cat_prototype_priors": cat_prototype_priors,
    }
    cat_modes, cat_thresholds = (
        _choose_cat_calibration(cat_outputs, cat_cal_split, config, cat_holdout, cat_calibration)
        if cat_possible
        else ({}, {})
    )

    cont_cal_split = _sample_split_rows(calibration_split, 512, seed=1701 + int(float(holdout_rate) * 1000))
    cont_holdout, cont_cat_holdout = _make_holdout(
        cont_cal_split,
        config,
        preprocessor,
        scenario=scenario,
        holdout_rate=holdout_rate,
        seed=1701,
    )
    cont_outputs = [
        _sample_split(model, cont_cal_split, cont_holdout, cont_cat_holdout, constraint_engine, batch_size, device, cal_nfe)
        for _ in range(cal_n_samples)
    ]
    cont_train_priors = _cont_train_priors(train_split, config) if cont_possible else {}
    cont_prototype_centers = (
        _cont_prototype_centers(model, train_split, config, batch_size, device, cont_train_priors.get("mean", []))
        if cont_possible
        else None
    )
    cont_calibration = {
        "enabled": True,
        "target_num": list(config.spec.target_num),
        "target_cat": list(config.spec.target_cat),
        "cont_train_priors": cont_train_priors,
        "cont_prototype_centers": cont_prototype_centers,
        "cat_probability_modes": cat_modes,
        "cat_thresholds": cat_thresholds,
        "cat_train_priors": cat_train_priors,
        "cat_prototype_priors": cat_prototype_priors,
    }
    cont_modes, cont_diagnostics = (
        _choose_cont_aggregation(
            cont_outputs,
            cont_cal_split,
            preprocessor,
            config,
            cont_holdout,
            calibration=cont_calibration,
            mode="clinical_safe",
            constraint_engine=constraint_engine,
            cat_holdout=cont_cat_holdout,
        )
        if cont_possible
        else ({}, {})
    )
    return {
        "enabled": True,
        "n_rows": int(len(cont_cal_split.frame)),
        "n_imputations": cal_n_samples,
        "nfe": cal_nfe,
        "target_num": list(config.spec.target_num),
        "target_cat": list(config.spec.target_cat),
        "cont_composer_enabled": bool(cont_possible),
        "cat_composer_enabled": bool(cat_possible),
        "cont_composer_mode": "split_clinical_safe" if cont_possible else "off",
        "cat_calibration_source": "train",
        "cat_calibration_n_rows": int(len(cat_cal_split.frame)),
        "cont_calibration_source": "calibration_split",
        "cont_calibration_n_rows": int(len(cont_cal_split.frame)),
        "cont_aggregation": cont_modes,
        "cont_aggregation_diagnostics": cont_diagnostics,
        "cont_train_priors": cont_train_priors,
        "cont_prototype_centers": cont_prototype_centers,
        "cat_probability_modes": cat_modes,
        "cat_thresholds": cat_thresholds,
        "cat_train_priors": cat_train_priors,
        "cat_prototype_priors": cat_prototype_priors,
    }


def _cont_train_priors(split: TensorSplit, config: DatasetConfig) -> dict[str, list[float]]:
    means: list[float] = []
    medians: list[float] = []
    for idx, _col in enumerate(config.spec.target_num):
        rows = split.cont_mask[:, idx].detach().cpu().numpy().astype(bool)
        if not rows.any():
            means.append(0.0)
            medians.append(0.0)
            continue
        values = split.x_cont[:, idx].detach().cpu().numpy()[rows].astype(float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            means.append(0.0)
            medians.append(0.0)
            continue
        means.append(float(np.mean(values)))
        medians.append(float(np.median(values)))
    return {"mean": means, "median": medians}


@torch.no_grad()
def _cont_prototype_centers(
    model: WorkupFlowModel,
    split: TensorSplit,
    config: DatasetConfig,
    batch_size: int,
    device: str | torch.device,
    global_mean: list[float],
) -> list[list[float]] | None:
    if not config.spec.target_num or not hasattr(model, "infer_prototypes"):
        return None
    n_proto = int(getattr(model.model_config, "n_prototypes", 0))
    n_cont = len(config.spec.target_num)
    if n_proto <= 0 or n_cont <= 0:
        return None
    prior = torch.as_tensor(global_mean, dtype=torch.float64)
    if prior.numel() != n_cont:
        prior = torch.zeros((n_cont,), dtype=torch.float64)
    sums = torch.zeros((n_proto, n_cont), dtype=torch.float64)
    mass = torch.zeros((n_proto, n_cont), dtype=torch.float64)
    loader = DataLoader(EHRImputationDataset(split), batch_size=batch_size, shuffle=False)
    was_training = model.training
    model.eval()
    for batch in loader:
        action = batch["action_features"].to(device)
        probs, _, _, _ = model.infer_prototypes(action)
        probs = probs.detach().cpu().to(dtype=torch.float64)
        values = batch["x_cont"].to(dtype=torch.float64)
        mask = batch["cont_mask"]
        for feat_idx in range(n_cont):
            rows = mask[:, feat_idx]
            if not bool(rows.any()):
                continue
            selected_probs = probs[rows]
            selected_values = values[rows, feat_idx]
            mass[:, feat_idx] += selected_probs.sum(dim=0)
            sums[:, feat_idx] += (selected_probs * selected_values[:, None]).sum(dim=0)
    model.train(was_training)
    smoothing = 10.0
    centers = (sums + smoothing * prior.unsqueeze(0)) / (mass + smoothing).clamp_min(1e-8)
    return centers.to(dtype=torch.float32).tolist()


def _cat_train_priors(split: TensorSplit, config: DatasetConfig) -> list[list[float]]:
    priors: list[list[float]] = []
    for idx, _col in enumerate(config.spec.target_cat):
        rows = split.cat_mask[:, idx].detach().cpu().numpy().astype(bool)
        if not rows.any():
            priors.append([0.5, 0.5])
            continue
        labels = split.x_cat[:, idx].detach().cpu().numpy()[rows].astype(int)
        counts = np.bincount(labels.clip(0, 1), minlength=2).astype(float) + 1.0
        probs = counts / counts.sum()
        priors.append([float(probs[0]), float(probs[1])])
    return priors


@torch.no_grad()
def _cat_prototype_priors(
    model: WorkupFlowModel,
    split: TensorSplit,
    config: DatasetConfig,
    batch_size: int,
    device: str | torch.device,
    global_priors: list[list[float]],
) -> list[list[list[float]]] | None:
    if not config.spec.target_cat or not hasattr(model, "infer_prototypes"):
        return None
    n_proto = int(getattr(model.model_config, "n_prototypes", 0))
    n_cat = len(config.spec.target_cat)
    if n_proto <= 0 or n_cat <= 0:
        return None
    counts = torch.zeros((n_proto, n_cat, 2), dtype=torch.float64)
    mass = torch.zeros((n_proto, n_cat), dtype=torch.float64)
    loader = DataLoader(EHRImputationDataset(split), batch_size=batch_size, shuffle=False)
    was_training = model.training
    model.eval()
    for batch in loader:
        action = batch["action_features"].to(device)
        probs, _, _, _ = model.infer_prototypes(action)
        probs = probs.detach().cpu().to(dtype=torch.float64)
        labels = batch["x_cat"]
        mask = batch["cat_mask"]
        for feat_idx in range(n_cat):
            rows = mask[:, feat_idx]
            if not bool(rows.any()):
                continue
            selected_probs = probs[rows]
            selected_labels = labels[rows, feat_idx].clamp(0, 1)
            mass[:, feat_idx] += selected_probs.sum(dim=0)
            for class_idx in (0, 1):
                class_rows = selected_labels == class_idx
                if bool(class_rows.any()):
                    counts[:, feat_idx, class_idx] += selected_probs[class_rows].sum(dim=0)
    model.train(was_training)
    prior = torch.as_tensor(global_priors, dtype=torch.float64)
    if prior.shape != (n_cat, 2):
        prior = torch.full((n_cat, 2), 0.5, dtype=torch.float64)
    smoothing = 10.0
    smoothed = counts + smoothing * prior.unsqueeze(0)
    denom = mass.unsqueeze(-1) + smoothing
    proto_prior = smoothed / denom.clamp_min(1e-8)
    proto_prior = proto_prior / proto_prior.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return proto_prior.to(dtype=torch.float32).tolist()


def _combine_sample_outputs(
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    calibration: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    x_cont = _aggregate_continuous_samples(sample_outputs, split, calibration or {})
    if sample_outputs[0]["y_cat"].numel():
        y_mean = _aggregate_categorical_samples(sample_outputs, calibration or {})
        labels = _labels_from_probs(y_mean, split, calibration or {})
    else:
        y_mean = split.x_cat.new_zeros((len(split.frame), 0, 2), dtype=torch.float32)
        labels = split.x_cat
    return {
        "x_cont": x_cont,
        "cat_labels": labels,
        "y_cat": y_mean,
        "cont_impute_mask": sample_outputs[0]["cont_impute_mask"],
        "cat_impute_mask": sample_outputs[0]["cat_impute_mask"],
    }


def _project_combined_samples(
    samples: dict[str, torch.Tensor],
    split: TensorSplit,
    constraint_engine: ClinicalConstraintEngine | None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    if constraint_engine is None:
        return samples
    if samples["x_cont"].numel() == 0 and samples["y_cat"].numel() == 0:
        return samples
    cont_observed = ~samples["cont_impute_mask"]
    cat_observed = ~samples["cat_impute_mask"]
    x_cont, y_cat = constraint_engine.project_joint(
        samples["x_cont"],
        samples["y_cat"],
        split.x_cont,
        cont_observed,
        samples["cont_impute_mask"],
        split.x_cat,
        cat_observed,
        samples["cat_impute_mask"],
    )
    out = dict(samples)
    out["x_cont"] = x_cont
    out["y_cat"] = y_cat
    out["cat_labels"] = _labels_from_probs(y_cat, split, calibration or {})
    return out


def _aggregate_continuous_samples(
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    calibration: dict[str, Any],
) -> torch.Tensor:
    if not sample_outputs[0]["x_cont"].numel():
        return sample_outputs[0]["x_cont"]
    candidates = _continuous_candidate_tensors(sample_outputs, calibration)
    if len(sample_outputs) == 1 and not calibration.get("enabled"):
        return candidates["single"]
    default = "trimmed_mean" if len(sample_outputs) >= 3 else "median"
    result = candidates.get(default, candidates["mean"]).clone()
    modes = calibration.get("cont_aggregation", {}) if calibration.get("enabled") else {}
    target_cols = calibration.get("target_num") or []
    return _apply_cont_modes(result, candidates, modes, target_cols)


def _continuous_candidate_tensors(
    sample_outputs: list[dict[str, torch.Tensor]],
    calibration: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    calibration = calibration or {}
    stack = torch.stack([sample["x_cont"] for sample in sample_outputs], dim=0)
    candidates = {
        "single": stack[0],
        "mean": stack.mean(dim=0),
        "median": torch.median(stack, dim=0).values,
        "trimmed_mean": _trimmed_mean_tensor(stack),
    }
    flow_base = candidates["trimmed_mean"] if len(sample_outputs) >= 3 else candidates["median"]
    anchors = [sample.get("anchor_cont") for sample in sample_outputs]
    if anchors and all(anchor is not None for anchor in anchors):
        anchor = torch.stack([a for a in anchors if a is not None], dim=0).mean(dim=0)
        candidates["anchor"] = anchor
        for weight in (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75):
            candidates[f"anchor_flow_{int(weight * 100)}"] = weight * anchor + (1.0 - weight) * flow_base
        for weight in (0.3, 0.4, 0.6, 0.7, 0.8, 0.9):
            candidates[f"anchor_flow_{int(weight * 100)}"] = weight * anchor + (1.0 - weight) * flow_base
    train_priors = calibration.get("cont_train_priors") or {}
    for prior_name in ("mean", "median"):
        prior = _constant_cont_tensor(train_priors.get(prior_name), flow_base)
        if prior is None:
            continue
        mode = f"train_{prior_name}"
        candidates[mode] = prior
        for weight in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
            candidates[f"{mode}_flow_{int(weight * 100)}"] = weight * prior + (1.0 - weight) * flow_base
    prototype_prior = _prototype_cont_tensor(sample_outputs, calibration.get("cont_prototype_centers"), flow_base)
    if prototype_prior is not None:
        candidates["prototype_mean"] = prototype_prior
        for weight in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
            candidates[f"prototype_flow_{int(weight * 100)}"] = weight * prototype_prior + (1.0 - weight) * flow_base
    return candidates


def _constant_cont_tensor(values: Any, reference: torch.Tensor) -> torch.Tensor | None:
    if values is None or not reference.numel():
        return None
    tensor = torch.as_tensor(values, dtype=reference.dtype, device=reference.device)
    if tensor.ndim != 1 or tensor.shape[0] != reference.shape[1]:
        return None
    if not bool(torch.isfinite(tensor).all()):
        return None
    return tensor.unsqueeze(0).expand_as(reference)


def _prototype_cont_tensor(
    sample_outputs: list[dict[str, torch.Tensor]],
    prototype_centers: Any,
    reference: torch.Tensor,
) -> torch.Tensor | None:
    if prototype_centers is None or not reference.numel():
        return None
    proto_entries = [sample.get("prototype_probs") for sample in sample_outputs]
    if not proto_entries or not all(entry is not None for entry in proto_entries):
        return None
    proto_probs = torch.stack([entry for entry in proto_entries if entry is not None], dim=0).mean(dim=0)
    proto_probs = proto_probs.to(device=reference.device, dtype=reference.dtype)
    centers = torch.as_tensor(prototype_centers, dtype=reference.dtype, device=reference.device)
    if centers.ndim != 2 or centers.shape[1] != reference.shape[1]:
        return None
    if proto_probs.shape[1] != centers.shape[0]:
        return None
    return torch.einsum("nk,kf->nf", proto_probs, centers)


def _aggregate_categorical_samples(
    sample_outputs: list[dict[str, torch.Tensor]],
    calibration: dict[str, Any],
) -> torch.Tensor:
    candidates = _categorical_candidate_tensors(sample_outputs, calibration)
    result = candidates["flow_mean"].clone()
    modes = calibration.get("cat_probability_modes", {}) if calibration.get("enabled") else {}
    target_cols = calibration.get("target_cat") or []
    if not target_cols:
        return result
    for idx, col in enumerate(target_cols):
        mode = modes.get(col)
        if mode in candidates:
            result[:, idx, :] = candidates[mode][:, idx, :]
    return result


def _categorical_candidate_tensors(
    sample_outputs: list[dict[str, torch.Tensor]],
    calibration: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    calibration = calibration or {}
    stack = torch.stack([sample["y_cat"] for sample in sample_outputs], dim=0)
    candidates = {"flow_mean": stack.mean(dim=0)}
    flow = candidates["flow_mean"]
    anchors = [sample.get("anchor_y") for sample in sample_outputs]
    if anchors and all(anchor is not None for anchor in anchors):
        anchor = torch.stack([a for a in anchors if a is not None], dim=0).mean(dim=0)
        candidates["anchor"] = anchor
        for weight in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
            candidates[f"anchor_flow_{int(weight * 100)}"] = _simplex_project_tensor(
                weight * anchor + (1.0 - weight) * flow
            )
    train_prior = _prior_tensor(calibration.get("cat_train_priors"), flow)
    if train_prior is not None:
        candidates["train_prior"] = train_prior
        for weight in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            candidates[f"prior_flow_{int(weight * 100)}"] = _simplex_project_tensor(
                weight * train_prior + (1.0 - weight) * flow
            )
    prototype_prior = _prototype_prior_tensor(sample_outputs, calibration.get("cat_prototype_priors"), flow)
    if prototype_prior is not None:
        candidates["prototype_prior"] = prototype_prior
        for weight in (0.1, 0.2, 0.3, 0.4, 0.5):
            candidates[f"prototype_flow_{int(weight * 100)}"] = _simplex_project_tensor(
                weight * prototype_prior + (1.0 - weight) * flow
            )
    return candidates


def _prior_tensor(priors: Any, reference: torch.Tensor) -> torch.Tensor | None:
    if priors is None or not reference.numel():
        return None
    prior = torch.as_tensor(priors, dtype=reference.dtype, device=reference.device)
    if prior.ndim != 2 or prior.shape[0] != reference.shape[1] or prior.shape[1] != reference.shape[2]:
        return None
    prior = _simplex_project_tensor(prior)
    return prior.unsqueeze(0).expand(reference.shape[0], -1, -1)


def _prototype_prior_tensor(
    sample_outputs: list[dict[str, torch.Tensor]],
    prototype_priors: Any,
    reference: torch.Tensor,
) -> torch.Tensor | None:
    if prototype_priors is None or not reference.numel():
        return None
    proto_entries = [sample.get("prototype_probs") for sample in sample_outputs]
    if not proto_entries or not all(entry is not None for entry in proto_entries):
        return None
    proto_probs = torch.stack([entry for entry in proto_entries if entry is not None], dim=0).mean(dim=0)
    proto_probs = proto_probs.to(device=reference.device, dtype=reference.dtype)
    priors = torch.as_tensor(prototype_priors, dtype=reference.dtype, device=reference.device)
    if priors.ndim != 3 or priors.shape[1] != reference.shape[1] or priors.shape[2] != reference.shape[2]:
        return None
    if proto_probs.shape[1] != priors.shape[0]:
        return None
    row_prior = torch.einsum("nk,kfc->nfc", proto_probs, _simplex_project_tensor(priors))
    return _simplex_project_tensor(row_prior)


def _simplex_project_tensor(y: torch.Tensor) -> torch.Tensor:
    y = y.clamp_min(1e-8)
    return y / y.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def _apply_cont_modes(
    result: torch.Tensor,
    candidates: dict[str, torch.Tensor],
    modes: dict[str, str],
    target_cols: list[str],
) -> torch.Tensor:
    if not target_cols:
        return result
    for idx, col in enumerate(target_cols):
        mode = modes.get(col)
        if mode in candidates:
            result[:, idx] = candidates[mode][:, idx]
    return result


def _trimmed_mean_tensor(stack: torch.Tensor) -> torch.Tensor:
    if stack.shape[0] < 4:
        return stack.mean(dim=0)
    sorted_values = torch.sort(stack, dim=0).values
    return sorted_values[1:-1].mean(dim=0)


def _labels_from_probs(y_probs: torch.Tensor, split: TensorSplit, calibration: dict[str, Any]) -> torch.Tensor:
    if not y_probs.numel():
        return split.x_cat
    if y_probs.shape[-1] != 2:
        return y_probs.argmax(dim=-1)
    thresholds = calibration.get("cat_thresholds", {}) if calibration.get("enabled") else {}
    labels = y_probs.argmax(dim=-1)
    for idx, col in enumerate(calibration.get("target_cat", [])):
        threshold = float(thresholds.get(col, 0.5))
        labels[:, idx] = (y_probs[:, idx, 1] >= threshold).long()
    return labels


def _choose_cont_aggregation(
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    preprocessor: EHRPreprocessor,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    calibration: dict[str, Any] | None = None,
    mode: str = "greedy",
    constraint_engine: ClinicalConstraintEngine | None = None,
    cat_holdout: torch.Tensor | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    if not config.spec.target_num or not sample_outputs[0]["x_cont"].numel():
        return {}, {}
    mode = _resolve_cont_composer_mode(mode, cat_only_composer=False)
    selection_mode = "clinical_safe" if mode == "split_clinical_safe" else mode
    candidates = _continuous_candidate_tensors(sample_outputs, calibration or {})
    if selection_mode == "clinical_safe":
        return _choose_clinical_safe_cont_aggregation(
            candidates,
            sample_outputs,
            split,
            preprocessor,
            config,
            cont_holdout,
            constraint_engine,
            calibration or {},
            cat_holdout,
        )
    return _choose_cont_aggregation_from_candidates(
        candidates,
        sample_outputs,
        split,
        preprocessor,
        config,
        cont_holdout,
        mode=selection_mode,
    )


def _choose_cont_aggregation_from_candidates(
    candidates: dict[str, torch.Tensor],
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    preprocessor: EHRPreprocessor,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    mode: str = "greedy",
) -> tuple[dict[str, str], dict[str, Any]]:
    candidate_frames = {
        name: preprocessor.target_cont_to_frame(values.detach().cpu().numpy())
        for name, values in candidates.items()
        if name != "single" or len(sample_outputs) == 1
    }
    mask = cont_holdout.detach().cpu().numpy()
    modes = {}
    diagnostics: dict[str, Any] = {}
    default_mode = "trimmed_mean" if len(sample_outputs) >= 3 else "median"
    if default_mode not in candidate_frames:
        default_mode = "mean" if "mean" in candidate_frames else next(iter(candidate_frames))
    for idx, col in enumerate(config.spec.target_num):
        rows = mask[:, idx]
        if not rows.any():
            modes[col] = default_mode
            diagnostics[col] = {"selected": default_mode, "reason": "no_calibration_holdout"}
            continue
        true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").to_numpy(dtype=float)
        base_frame = candidate_frames[default_mode]
        base_pred = pd.to_numeric(base_frame.loc[rows, col], errors="coerce").to_numpy(dtype=float)
        base_metrics = _continuous_candidate_metrics(true, base_pred)
        best_mode = default_mode
        best_metrics = base_metrics
        best_score = float("inf")
        if mode == "guarded":
            best_score = _guarded_cont_score(base_metrics)
        for candidate_mode, frame in candidate_frames.items():
            pred = pd.to_numeric(frame.loc[rows, col], errors="coerce").to_numpy(dtype=float)
            metrics = _continuous_candidate_metrics(true, pred)
            if metrics is None:
                continue
            score = metrics["nrmse"] if mode != "guarded" else _guarded_cont_score(metrics)
            if mode == "guarded" and not _passes_guarded_cont_gate(metrics, base_metrics):
                continue
            if score < best_score:
                best_score = score
                best_mode = candidate_mode
                best_metrics = metrics
        modes[col] = best_mode
        diagnostics[col] = {
            "selected": best_mode,
            "default": default_mode,
            "default_nrmse": None if base_metrics is None else base_metrics["nrmse"],
            "selected_nrmse": None if best_metrics is None else best_metrics["nrmse"],
            "nrmse_gain": (
                None
                if base_metrics is None or best_metrics is None
                else base_metrics["nrmse"] - best_metrics["nrmse"]
            ),
            "default_wasserstein": None if base_metrics is None else base_metrics["wasserstein"],
            "selected_wasserstein": None if best_metrics is None else best_metrics["wasserstein"],
            "mode": mode,
        }
    return modes, diagnostics


def _choose_clinical_safe_cont_aggregation(
    candidates: dict[str, torch.Tensor],
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    preprocessor: EHRPreprocessor,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    constraint_engine: ClinicalConstraintEngine | None,
    calibration: dict[str, Any],
    cat_holdout: torch.Tensor | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    target_cols = list(config.spec.target_num)
    default_mode = "trimmed_mean" if len(sample_outputs) >= 3 else "median"
    if default_mode not in candidates:
        default_mode = "mean" if "mean" in candidates else next(iter(candidates))
    candidate_modes = _clinical_safe_candidate_modes(candidates, default_mode)
    modes = {col: default_mode for col in target_cols}
    current_summary = _clinical_safe_cont_summary(
        sample_outputs,
        split,
        preprocessor,
        config,
        cont_holdout,
        cat_holdout,
        constraint_engine,
        calibration,
        candidates,
        modes,
    )
    diagnostics: dict[str, Any] = {
        "_baseline": _compact_cont_summary(current_summary),
        "_candidate_modes": candidate_modes,
        "_groups": [],
    }
    for group_name, group_cols in _clinical_safe_cont_groups(config):
        group_cols = [col for col in group_cols if col in modes]
        if not group_cols:
            continue
        best_mode = None
        best_summary = current_summary
        best_score = _clinical_safe_summary_score(current_summary)
        tried = []
        current_group_modes = {modes[col] for col in group_cols}
        for candidate_mode in candidate_modes:
            if len(current_group_modes) == 1 and candidate_mode in current_group_modes:
                continue
            trial_modes = dict(modes)
            for col in group_cols:
                trial_modes[col] = candidate_mode
            trial_summary = _clinical_safe_cont_summary(
                sample_outputs,
                split,
                preprocessor,
                config,
                cont_holdout,
                cat_holdout,
                constraint_engine,
                calibration,
                candidates,
                trial_modes,
            )
            tried.append(
                {
                    "mode": candidate_mode,
                    **_compact_cont_summary(trial_summary),
                }
            )
            if not _passes_clinical_safe_summary_gate(trial_summary, current_summary):
                continue
            score = _clinical_safe_summary_score(trial_summary)
            if score < best_score:
                best_score = score
                best_mode = candidate_mode
                best_summary = trial_summary
        accepted = best_mode is not None
        if accepted:
            for col in group_cols:
                modes[col] = best_mode
            current_summary = best_summary
        group_diag = {
            "group": group_name,
            "columns": group_cols,
            "accepted": accepted,
            "selected": best_mode or "unchanged",
            "after": _compact_cont_summary(current_summary),
            "tried": tried,
        }
        diagnostics["_groups"].append(group_diag)
        for col in group_cols:
            diagnostics[col] = {
                "selected": modes[col],
                "default": default_mode,
                "group": group_name,
                "accepted": accepted,
                "mode": "clinical_safe",
            }
    diagnostics["_final"] = _compact_cont_summary(current_summary)
    return modes, diagnostics


def _clinical_safe_candidate_modes(candidates: dict[str, torch.Tensor], default_mode: str) -> list[str]:
    modes = []
    for name in (default_mode, "trimmed_mean", "median", "mean"):
        if name in candidates and name not in modes:
            modes.append(name)
    for prefix in ("anchor_flow", "prototype_flow", "train_median_flow", "train_mean_flow"):
        for weight in (5, 10, 15, 20):
            name = f"{prefix}_{weight}"
            if name in candidates and name not in modes:
                modes.append(name)
    return modes


def _clinical_safe_cont_groups(config: DatasetConfig) -> list[tuple[str, list[str]]]:
    target_cols = set(config.spec.target_num)
    groups: list[tuple[str, set[str]]] = []
    for cons in config.structural_constraints:
        cols = {col for col in cons.columns if col in target_cols}
        if len(cols) > 1:
            _merge_group(groups, cons.name, cols)
    for cons in config.logic_constraints:
        if cons.count in target_cols:
            _merge_group(groups, cons.name, {cons.count})
    assigned = set().union(*(cols for _, cols in groups)) if groups else set()
    for col in config.spec.target_num:
        if col not in assigned:
            groups.append((col, {col}))
    return [(name, [col for col in config.spec.target_num if col in cols]) for name, cols in groups]


def _merge_group(groups: list[tuple[str, set[str]]], name: str, cols: set[str]) -> None:
    merged_name = name
    merged_cols = set(cols)
    keep = []
    for old_name, old_cols in groups:
        if merged_cols & old_cols:
            merged_name = f"{old_name}+{merged_name}"
            merged_cols |= old_cols
        else:
            keep.append((old_name, old_cols))
    keep.append((merged_name, merged_cols))
    groups[:] = keep


def _clinical_safe_cont_summary(
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    preprocessor: EHRPreprocessor,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor | None,
    constraint_engine: ClinicalConstraintEngine | None,
    calibration: dict[str, Any],
    candidates: dict[str, torch.Tensor],
    modes: dict[str, str],
) -> dict[str, Any]:
    sample = _sample_from_cont_modes(sample_outputs, split, candidates, modes, calibration)
    if constraint_engine is not None:
        sample = _project_combined_samples(sample, split, constraint_engine, calibration)
    imputed = completed_frame(
        split,
        preprocessor,
        sample["x_cont"],
        sample["cat_labels"],
        sample["cont_impute_mask"],
        sample["cat_impute_mask"],
    )
    if constraint_engine is not None:
        imputed = constraint_engine.postprocess_frame(imputed, sample["cont_impute_mask"], sample["cat_impute_mask"])
    cat_eval_mask = cat_holdout if cat_holdout is not None else sample["cat_impute_mask"]
    report = {
        "n_rows": int(len(split.frame)),
        "imputation": imputation_metrics(split, imputed, config, cont_holdout, cat_eval_mask),
        "clinical": constraint_engine.frame_report(imputed).__dict__ if constraint_engine is not None else {},
        "distribution": distribution_metrics(split, imputed, config, cont_holdout, cat_eval_mask),
        "probabilistic": {"continuous": {}, "categorical": {}},
        "utility": {},
    }
    return summary_from_report(report)


def _sample_from_cont_modes(
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    candidates: dict[str, torch.Tensor],
    modes: dict[str, str],
    calibration: dict[str, Any],
) -> dict[str, torch.Tensor]:
    default_mode = "trimmed_mean" if len(sample_outputs) >= 3 else "median"
    if default_mode not in candidates:
        default_mode = "mean" if "mean" in candidates else next(iter(candidates))
    x_cont = candidates[default_mode].clone()
    x_cont = _apply_cont_modes(x_cont, candidates, modes, list(calibration.get("target_num") or []))
    if sample_outputs[0]["y_cat"].numel():
        y_cat = _aggregate_categorical_samples(sample_outputs, calibration)
        cat_labels = _labels_from_probs(y_cat, split, calibration)
    else:
        y_cat = split.x_cat.new_zeros((len(split.frame), 0, 2), dtype=torch.float32)
        cat_labels = split.x_cat
    return {
        "x_cont": x_cont,
        "cat_labels": cat_labels,
        "y_cat": y_cat,
        "cont_impute_mask": sample_outputs[0]["cont_impute_mask"],
        "cat_impute_mask": sample_outputs[0]["cat_impute_mask"],
    }


def _compact_cont_summary(summary: dict[str, Any]) -> dict[str, float | None]:
    keys = (
        "valid_cont_nrmse",
        "valid_cat_error",
        "structural_residual_z",
        "bound_violation_rate",
        "distribution_wasserstein",
        "pearson_corr_mae",
        "valid_overall_score_legacy",
        "valid_overall_score",
    )
    return {key: _nullable_float(summary.get(key)) for key in keys}


def _nullable_float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _clinical_safe_summary_score(summary: dict[str, Any]) -> float:
    cont = _summary_value(summary, "valid_cont_nrmse")
    cat = _summary_value(summary, "valid_cat_error")
    structural = _summary_value(summary, "structural_residual_z")
    bounds = _summary_value(summary, "bound_violation_rate")
    wasserstein = _summary_value(summary, "distribution_wasserstein")
    corr = _summary_value(summary, "pearson_corr_mae")
    return cont + cat + 0.1 * structural + 0.05 * bounds + 0.03 * wasserstein + 0.02 * corr


def _passes_clinical_safe_summary_gate(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    base_cont = _summary_value(baseline, "valid_cont_nrmse")
    cand_cont = _summary_value(candidate, "valid_cont_nrmse")
    min_gain = max(0.0005, 0.001 * base_cont)
    if cand_cont > base_cont - min_gain:
        return False
    base_legacy = _summary_value(baseline, "valid_overall_score_legacy")
    cand_legacy = _summary_value(candidate, "valid_overall_score_legacy")
    if cand_legacy > base_legacy - 0.5 * min_gain:
        return False
    tolerances = {
        "valid_cat_error": 1e-8,
        "structural_residual_z": max(0.005, 0.01 * _summary_value(baseline, "structural_residual_z")),
        "bound_violation_rate": 1e-4,
        "distribution_wasserstein": max(0.02, 0.02 * _summary_value(baseline, "distribution_wasserstein")),
        "pearson_corr_mae": max(0.001, 0.05 * _summary_value(baseline, "pearson_corr_mae")),
    }
    for key, tolerance in tolerances.items():
        if _summary_value(candidate, key) > _summary_value(baseline, key) + tolerance:
            return False
    return True


def _summary_value(summary: dict[str, Any], key: str) -> float:
    value = summary.get(key)
    if value is None or not np.isfinite(float(value)):
        return 0.0
    return float(value)


def _continuous_candidate_metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float] | None:
    ok = np.isfinite(true) & np.isfinite(pred)
    if not ok.any():
        return None
    y = true[ok]
    p = pred[ok]
    err = p - y
    scale = max(float(np.nanstd(y)) or 1.0, 1e-6)
    rmse = float(np.sqrt(np.mean(err**2)))
    if wasserstein_distance is not None:
        wdist = float(wasserstein_distance(y, p)) / scale
    else:  # pragma: no cover
        wdist = float(np.mean(np.abs(np.sort(y) - np.sort(p)))) / scale
    bias = float(abs(np.mean(p) - np.mean(y))) / scale
    std_gap = float(abs(np.std(p) - np.std(y))) / scale
    return {
        "nrmse": rmse / scale,
        "wasserstein": wdist,
        "bias": bias,
        "std_gap": std_gap,
        "n": int(ok.sum()),
    }


def _guarded_cont_score(metrics: dict[str, float] | None) -> float:
    if metrics is None:
        return float("inf")
    return (
        metrics["nrmse"]
        + 0.03 * metrics["wasserstein"]
        + 0.02 * metrics["bias"]
        + 0.02 * metrics["std_gap"]
    )


def _passes_guarded_cont_gate(candidate: dict[str, float], baseline: dict[str, float] | None) -> bool:
    if baseline is None:
        return True
    min_gain = max(0.002, 0.005 * baseline["nrmse"])
    if candidate["nrmse"] > baseline["nrmse"] - min_gain:
        return False
    max_worse_w = max(0.03, 0.12 * baseline["wasserstein"])
    max_worse_std = max(0.03, 0.12 * baseline["std_gap"])
    max_worse_bias = max(0.03, 0.12 * baseline["bias"])
    if candidate["wasserstein"] > baseline["wasserstein"] + max_worse_w:
        return False
    if candidate["std_gap"] > baseline["std_gap"] + max_worse_std:
        return False
    if candidate["bias"] > baseline["bias"] + max_worse_bias:
        return False
    return True


def _choose_cat_calibration(
    sample_outputs: list[dict[str, torch.Tensor]],
    split: TensorSplit,
    config: DatasetConfig,
    cat_holdout: torch.Tensor,
    calibration: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, float]]:
    if not config.spec.target_cat or not sample_outputs[0]["y_cat"].numel():
        return {}, {}
    candidates = _categorical_candidate_tensors(sample_outputs, calibration or {})
    if candidates["flow_mean"].shape[-1] != 2:
        return {}, {}
    candidate_probs = {name: value.detach().cpu().numpy() for name, value in candidates.items()}
    mask = cat_holdout.detach().cpu().numpy()
    modes = {}
    thresholds = {}
    grid = np.linspace(0.01, 0.99, 99)
    for idx, col in enumerate(config.spec.target_cat):
        rows = mask[:, idx]
        if not rows.any():
            modes[col] = "flow_mean"
            thresholds[col] = 0.5
            continue
        true = pd.to_numeric(split.frame.loc[rows, col], errors="coerce").fillna(0).astype(int).to_numpy()
        best_mode = "flow_mean"
        best_threshold = 0.5
        best_error = float("inf")
        for mode, probs in candidate_probs.items():
            prob1 = probs[rows, idx, 1]
            for threshold in grid:
                pred = (prob1 >= threshold).astype(int)
                error = float(np.mean(pred != true))
                if error < best_error:
                    best_error = error
                    best_mode = mode
                    best_threshold = float(threshold)
        modes[col] = best_mode
        thresholds[col] = best_threshold
    return modes, thresholds


def _write_multiple_imputations(
    output_dir: Path,
    split_name: str,
    split: TensorSplit,
    preprocessor: EHRPreprocessor,
    sample_outputs: list[dict[str, torch.Tensor]],
    constraint_engine: ClinicalConstraintEngine | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, sample in enumerate(sample_outputs, start=1):
        frame = completed_frame(
            split,
            preprocessor,
            sample["x_cont"],
            sample["cat_labels"],
            sample["cont_impute_mask"],
            sample["cat_impute_mask"],
        )
        if constraint_engine is not None:
            frame = constraint_engine.postprocess_frame(frame, sample["cont_impute_mask"], sample["cat_impute_mask"])
        frame.to_csv(output_dir / f"imputed_{split_name}_{idx:02d}.csv", index=False)


def _subset_error_summary(
    split: TensorSplit,
    imputed: pd.DataFrame,
    config: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
    row_mask: np.ndarray | None = None,
    cont_col_mask: np.ndarray | None = None,
    cat_col_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    rows = np.ones(len(split.frame), dtype=bool) if row_mask is None else np.asarray(row_mask, dtype=bool)
    cont_cols = np.ones(len(config.spec.target_num), dtype=bool) if cont_col_mask is None else np.asarray(cont_col_mask, dtype=bool)
    cat_cols = np.ones(len(config.spec.target_cat), dtype=bool) if cat_col_mask is None else np.asarray(cat_col_mask, dtype=bool)
    cont_mask = cont_holdout.detach().cpu().numpy()
    cat_mask = cat_holdout.detach().cpu().numpy() if cat_holdout.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    maes = []
    rmses = []
    nrmses = []
    n_cont = 0
    for idx, col in enumerate(config.spec.target_num):
        if idx >= len(cont_cols) or not cont_cols[idx]:
            continue
        use = rows & cont_mask[:, idx]
        if not use.any():
            continue
        true = pd.to_numeric(split.frame.loc[use, col], errors="coerce").to_numpy(dtype=float)
        pred = pd.to_numeric(imputed.loc[use, col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(true) & np.isfinite(pred)
        if not ok.any():
            continue
        err = pred[ok] - true[ok]
        rmse = float(np.sqrt(np.mean(err**2)))
        maes.append(float(np.mean(np.abs(err))))
        rmses.append(rmse)
        nrmses.append(rmse / max(float(np.nanstd(true[ok])) or 1.0, 1e-6))
        n_cont += int(ok.sum())
    cat_errors = []
    n_cat = 0
    for idx, col in enumerate(config.spec.target_cat):
        if idx >= len(cat_cols) or not cat_cols[idx]:
            continue
        use = rows & cat_mask[:, idx]
        if not use.any():
            continue
        true = pd.to_numeric(split.frame.loc[use, col], errors="coerce").fillna(0).astype(int).to_numpy()
        pred = pd.to_numeric(imputed.loc[use, col], errors="coerce").fillna(0).astype(int).to_numpy()
        cat_errors.append(1.0 - float(accuracy_score(true, pred)))
        n_cat += int(len(true))
    return {
        "cont_mae": _mean(maes),
        "cont_rmse": _mean(rmses),
        "cont_nrmse": _mean(nrmses),
        "cat_error": _mean(cat_errors, default=0.0),
        "n_cont": n_cont,
        "n_cat": n_cat,
    }


def _wasserstein(true: np.ndarray, pred: np.ndarray) -> float | None:
    if wasserstein_distance is None:
        return None
    return float(wasserstein_distance(true, pred))


def _ks(true: np.ndarray, pred: np.ndarray) -> float | None:
    if ks_2samp is None:
        return None
    return float(ks_2samp(true, pred, method="asymp").statistic)


def _js_continuous(true: np.ndarray, pred: np.ndarray, bins: int = 20) -> float | None:
    combined = np.concatenate([true, pred])
    if combined.size < 2 or float(np.nanmax(combined)) <= float(np.nanmin(combined)):
        return None
    hist_true, edges = np.histogram(true, bins=bins, range=(float(np.nanmin(combined)), float(np.nanmax(combined))))
    hist_pred, _ = np.histogram(pred, bins=edges)
    return _js_from_probs(hist_true.astype(float), hist_pred.astype(float))


def _js_from_probs(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = float(np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0.0)))
    return float(np.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm))))


def _correlation_error(real: pd.DataFrame, imputed: pd.DataFrame, config: DatasetConfig, method: str) -> dict[str, Any]:
    cols = [c for c in config.spec.target_num + config.spec.target_cat if c in real.columns and c in imputed.columns]
    if len(cols) < 2:
        return {"mean_abs_error": None, "max_abs_error": None, "n_pairs": 0}
    real_num = real[cols].apply(pd.to_numeric, errors="coerce")
    imp_num = imputed[cols].apply(pd.to_numeric, errors="coerce")
    real_corr = real_num.corr(method=method, min_periods=3)
    imp_corr = imp_num.corr(method=method, min_periods=3)
    diff = (imp_corr - real_corr).to_numpy(dtype=float)
    upper = np.triu_indices_from(diff, k=1)
    values = diff[upper]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean_abs_error": None, "max_abs_error": None, "n_pairs": 0}
    return {
        "mean_abs_error": float(np.mean(np.abs(values))),
        "max_abs_error": float(np.max(np.abs(values))),
        "n_pairs": int(values.size),
    }


def _ensemble_crps(forecasts: np.ndarray, true: np.ndarray) -> np.ndarray:
    forecasts = np.asarray(forecasts, dtype=float)
    true = np.asarray(true, dtype=float)
    term1 = np.mean(np.abs(forecasts - true[None, :]), axis=0)
    pairwise = np.abs(forecasts[:, None, :] - forecasts[None, :, :]).mean(axis=(0, 1))
    return term1 - 0.5 * pairwise


def _robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    iqr = float(np.nanpercentile(values, 75) - np.nanpercentile(values, 25))
    std = float(np.nanstd(values))
    mean_abs = float(np.nanmean(np.abs(values)))
    return max(iqr, std, mean_abs, 1e-6)


def _expected_calibration_error(probs: np.ndarray, true: np.ndarray, n_bins: int = 10) -> float:
    confidence = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == true
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & (confidence < hi if hi < 1.0 else confidence <= hi)
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def _select_inference_features(
    train_frame: pd.DataFrame,
    config: DatasetConfig,
    label: str,
    max_features: int = 12,
) -> list[str]:
    candidates = [c for c in config.spec.target_num + config.spec.target_cat if c != label and c in train_frame.columns]
    if not candidates:
        return []
    priority: list[str] = []
    if config.name == "aki_structural":
        priority = [
            "creatinine",
            "bun",
            "anion_gap",
            "lactate",
            "nephrotoxic_drug_count",
            "mean_bp",
            "hemoglobin",
            "has_nephrotoxic_drug",
            "sepsis",
            "chronic_kidney_disease",
            "heart_failure",
            "diabetes",
        ]
    selected = [c for c in priority if c in candidates and _is_usable_inference_feature(train_frame, c)]
    ranked = _rank_features_by_label(train_frame, candidates, label)
    for col in ranked:
        if col not in selected and _is_usable_inference_feature(train_frame, col):
            selected.append(col)
        if len(selected) >= max_features:
            break
    return selected[:max_features]


def _label_column(config: DatasetConfig) -> str:
    return getattr(config, "label_col", None) or ("aki_label" if config.name == "aki_structural" else "label")


def _rank_features_by_label(frame: pd.DataFrame, cols: list[str], label: str) -> list[str]:
    if label not in frame:
        return list(cols)
    y = pd.to_numeric(frame[label], errors="coerce").to_numpy(dtype=float)
    scored = []
    for col in cols:
        x = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 5 or np.nanstd(x[ok]) < 1e-12 or np.nanstd(y[ok]) < 1e-12:
            score = 0.0
        else:
            corr = np.corrcoef(x[ok], y[ok])[0, 1]
            score = abs(float(corr)) if np.isfinite(corr) else 0.0
        scored.append((score, col))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [col for _, col in scored]


def _is_usable_inference_feature(frame: pd.DataFrame, col: str) -> bool:
    values = pd.to_numeric(frame[col], errors="coerce")
    finite = values[np.isfinite(values.to_numpy(dtype=float))]
    return bool(len(finite) >= 5 and finite.nunique(dropna=True) > 1)


def _paired_numeric_matrices(
    reference_frame: pd.DataFrame,
    imputed_frame: pd.DataFrame,
    cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    ref = reference_frame[cols].apply(pd.to_numeric, errors="coerce")
    imp = imputed_frame[cols].apply(pd.to_numeric, errors="coerce")
    fill = ref.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ref = ref.replace([np.inf, -np.inf], np.nan).fillna(fill).fillna(0.0)
    imp = imp.replace([np.inf, -np.inf], np.nan).fillna(fill).fillna(0.0)
    return ref.to_numpy(dtype=float), imp.to_numpy(dtype=float)


def _fit_logistic_coefficients(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("logistic fit requires at least two classes")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
    clf.fit(np.asarray(x, dtype=float), y)
    return clf.coef_[0].astype(float)


def _bootstrap_logistic_coefficients(
    x: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = 100,
    seed: int = 91027,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    values = []
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    for _ in range(max(int(n_bootstrap), 0)):
        indices = _stratified_bootstrap_indices(y, rng)
        try:
            coef = _fit_logistic_coefficients(x[indices], y[indices])
        except Exception:
            continue
        if np.isfinite(coef).all():
            values.append(coef)
    if not values:
        return np.empty((0, x.shape[1]), dtype=float)
    return np.stack(values, axis=0)


def _stratified_bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = np.asarray(y)
    pieces = []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        if cls_idx.size == 0:
            continue
        pieces.append(rng.choice(cls_idx, size=cls_idx.size, replace=True))
    if not pieces:
        return rng.choice(np.arange(len(y)), size=len(y), replace=True)
    indices = np.concatenate(pieces)
    rng.shuffle(indices)
    return indices


def _coefficient_bias_scale(reference_coef: np.ndarray) -> np.ndarray:
    reference_coef = np.asarray(reference_coef, dtype=float)
    finite_abs = np.abs(reference_coef[np.isfinite(reference_coef)])
    typical = float(np.median(finite_abs)) if finite_abs.size else 0.0
    floor = max(typical, 0.05)
    return np.maximum(np.abs(reference_coef), floor)


def _finite_or_none(value: Any) -> float | None:
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if np.isfinite(numeric) else None


def _numeric_matrix(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    values = frame[cols].apply(pd.to_numeric, errors="coerce")
    return values.fillna(values.median(numeric_only=True)).fillna(0.0).to_numpy(dtype=float)


def _classifier_scores(clf: Any, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = clf.predict(x)
    scores = {
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }
    if len(np.unique(y)) == 2:
        try:
            proba = clf.predict_proba(x)[:, 1]
            scores["roc_auc"] = float(roc_auc_score(y, proba))
            scores["auprc"] = float(average_precision_score(y, proba))
        except Exception:
            pass
    return scores


def _score_gap(real: dict[str, float], imputed: dict[str, float]) -> dict[str, float]:
    return {key: float(real[key] - imputed[key]) for key in real.keys() & imputed.keys()}


def _utility_abs_gap(utility: dict[str, Any]) -> float:
    values = []
    for model_name in ("logistic", "xgboost"):
        gap = utility.get(f"{model_name}_gap", {})
        for metric in ("accuracy", "f1_macro", "roc_auc", "auprc"):
            value = gap.get(metric)
            if value is not None and np.isfinite(value):
                values.append(abs(float(value)))
    return _mean(values, default=0.0) or 0.0


def _mean(values: list[float], default: float | None = None) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return default
    return float(np.mean(clean))
