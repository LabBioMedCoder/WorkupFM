from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from .constraints import ClinicalConstraintEngine
from .data import prepare_data
from .evaluation import (
    distribution_metrics,
    imputation_metrics,
    stratified_error_reports,
    summary_from_report,
    utility_report,
    write_clinical_reports,
    write_distribution_reports,
    write_summary_csv,
)
from .masks import make_fixed_holdout_masks
from .mice_pmm import MICEPMMImputer


def run_baselines(
    dataset: str,
    models: list[str],
    output_dir: Path,
    seed: int = 7,
    max_rows: int | None = None,
) -> pd.DataFrame:
    cfg, pre, splits = prepare_data(dataset, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    cont_holdout, cat_holdout = make_fixed_holdout_masks(
        splits["test"].cont_mask,
        splits["test"].cat_mask,
        cfg,
        pre.target_panel_indices,
        scenario="mixed",
        seed=2026,
    )
    rows = []
    for name in models:
        model_dir = output_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        imputed = _run_one_baseline(name, cfg, splits["train"].frame, splits["test"].frame, cont_holdout, cat_holdout, seed)
        if max_rows is not None:
            imputed = imputed.iloc[:max_rows].reset_index(drop=True)
            eval_split = _limit_raw_split(splits["test"], max_rows)
            ch = cont_holdout[:max_rows]
            kh = cat_holdout[:max_rows]
        else:
            eval_split = splits["test"]
            ch = cont_holdout
            kh = cat_holdout
        imputed.to_csv(model_dir / "imputed_test.csv", index=False)
        report = {
            "model": name,
            "n_rows": int(len(imputed)),
            "imputation": imputation_metrics(eval_split, imputed, cfg, ch, kh),
            "distribution": distribution_metrics(eval_split, imputed, cfg, ch, kh),
            "clinical": engine.frame_report(imputed).__dict__,
            "probabilistic": {"continuous": {}, "categorical": {}},
            "stratified": stratified_error_reports(eval_split, imputed, cfg, pre, ch, kh, model_dir / "stratified_reports"),
            "utility": utility_report(splits["train"].frame, eval_split.frame, imputed, cfg),
        }
        report["summary"] = summary_from_report({**report, "prototype": {}})
        (model_dir / "imputation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        write_summary_csv(model_dir / "summary_metrics.csv", report["summary"])
        write_clinical_reports(model_dir / "clinical_reports", report["clinical"])
        write_distribution_reports(model_dir / "distribution_reports", report["distribution"])
        rows.append({"model": name, **report["summary"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "baseline_summary.csv", index=False)
    return summary


def _run_one_baseline(
    name: str,
    cfg: Any,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    cont_holdout: Any,
    cat_holdout: Any,
    seed: int,
) -> pd.DataFrame:
    all_cols = cfg.spec.condition_cont + cfg.spec.condition_cat + cfg.spec.target_num + cfg.spec.target_cat
    train = train_frame[all_cols].apply(pd.to_numeric, errors="coerce")
    test = test_frame[all_cols].apply(pd.to_numeric, errors="coerce")
    test_masked = test.copy()
    for idx, col in enumerate(cfg.spec.target_num):
        test_masked.loc[cont_holdout[:, idx].numpy(), col] = np.nan
    for idx, col in enumerate(cfg.spec.target_cat):
        test_masked.loc[cat_holdout[:, idx].numpy(), col] = np.nan
    imputer = _make_imputer(name, seed)
    imputer.fit(train)
    transformed = pd.DataFrame(imputer.transform(test_masked), columns=all_cols)
    out = test_frame.copy()
    for col in cfg.spec.target_num:
        rows = test_masked[col].isna()
        values = transformed.loc[rows, col]
        if name == "mice_pmm":
            low, high = cfg.bounds.get(col, (None, None))
            values = values.clip(lower=low, upper=high)
        out.loc[rows, col] = values
    for col in cfg.spec.target_cat:
        rows = test_masked[col].isna()
        card = cfg.spec.cat_cardinalities.get(col, 2)
        out.loc[rows, col] = transformed.loc[rows, col].round().clip(0, card - 1).astype(int)
    return out


def _make_imputer(name: str, seed: int):
    if name == "simple":
        return SimpleImputer(strategy="median")
    if name == "knn":
        return KNNImputer(n_neighbors=5)
    if name == "iterative_bayes":
        return IterativeImputer(
            estimator=BayesianRidge(),
            initial_strategy="median",
            random_state=seed,
            max_iter=20,
            sample_posterior=False,
        )
    if name == "mice":
        return IterativeImputer(
            estimator=BayesianRidge(),
            initial_strategy="median",
            random_state=seed,
            max_iter=20,
            sample_posterior=True,
        )
    if name == "mice_pmm":
        return MICEPMMImputer(max_iter=20, n_neighbors=5, random_state=seed)
    if name == "extra_trees":
        return IterativeImputer(
            estimator=ExtraTreesRegressor(n_estimators=30, random_state=seed, n_jobs=-1, min_samples_leaf=2),
            random_state=seed,
            max_iter=5,
        )
    raise ValueError(f"Unknown baseline model {name!r}.")


def _limit_raw_split(split: Any, n: int) -> Any:
    from .data import TensorSplit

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
