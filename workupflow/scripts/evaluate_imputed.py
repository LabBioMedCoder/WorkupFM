from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from workupflow.config import DatasetConfig
from workupflow.constraints import ClinicalConstraintEngine
from workupflow.data import EHRPreprocessor, TensorSplit, prepare_data
from workupflow.evaluation import (
    distribution_metrics,
    imputation_metrics,
    probabilistic_metrics,
    statistical_inference_report,
    stratified_error_reports,
    summary_from_report,
    utility_report,
    write_clinical_reports,
    write_distribution_reports,
    write_inference_reports,
    write_probabilistic_reports,
    write_summary_csv,
)
from workupflow.masks import make_fixed_holdout_masks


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate external imputed CSV files with the WorkupFlow evaluator.")
    parser.add_argument("--dataset", required=True, help="Dataset config stem under configs/.")
    parser.add_argument("--imputed-csv", type=Path, nargs="+", required=True, help="One or more imputed CSV files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-name", default=None)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mask-seed", type=int, default=2026)
    parser.add_argument("--scenario", default="mixed", help="Holdout scenario: mixed, cell, panel, or mar.")
    parser.add_argument("--holdout-rate", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--restore-observed", dest="restore_observed", action="store_true", default=True)
    parser.add_argument("--no-restore-observed", dest="restore_observed", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate_imputed_csvs(
        dataset=args.dataset,
        imputed_csvs=args.imputed_csv,
        output_dir=args.output_dir,
        baseline_name=args.baseline_name,
        split_name=args.split,
        seed=args.seed,
        mask_seed=args.mask_seed,
        scenario=args.scenario,
        holdout_rate=args.holdout_rate,
        max_rows=args.max_rows,
        restore_observed=args.restore_observed,
    )
    print(report["summary"])


def evaluate_imputed_csvs(
    dataset: str,
    imputed_csvs: list[Path],
    output_dir: Path,
    baseline_name: str | None = None,
    split_name: str = "test",
    seed: int = 7,
    mask_seed: int = 2026,
    scenario: str = "mixed",
    holdout_rate: float = 0.2,
    max_rows: int | None = None,
    restore_observed: bool = True,
) -> dict[str, Any]:
    cfg, pre, splits = prepare_data(dataset, seed=seed)
    eval_split = _limit_split(splits[split_name], max_rows)
    scenario_name = SCENARIO_ALIASES.get(str(scenario).lower(), scenario)
    cont_holdout, cat_holdout = make_fixed_holdout_masks(
        eval_split.cont_mask,
        eval_split.cat_mask,
        cfg,
        pre.target_panel_indices,
        scenario=scenario_name,
        seed=mask_seed,
        holdout_rate=float(holdout_rate),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_frames = []
    missing_columns: dict[str, list[str]] = {}
    for path in imputed_csvs:
        frame, missing = _read_and_align_imputed(path, eval_split, cfg)
        missing_columns[str(path)] = missing
        aligned_frames.append(frame)

    raw_aggregated = _aggregate_imputed_frames(aligned_frames, eval_split, cfg)
    preservation = observed_preservation_report(raw_aggregated, eval_split, cfg, cont_holdout, cat_holdout)
    imputed = raw_aggregated.copy()
    if restore_observed:
        imputed = restore_observed_values(imputed, eval_split, cfg, cont_holdout, cat_holdout)

    imputed_path = output_dir / f"imputed_{split_name}.csv"
    imputed.to_csv(imputed_path, index=False)
    if len(aligned_frames) > 1:
        multi_dir = output_dir / "multiple_imputations"
        multi_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame in enumerate(aligned_frames, start=1):
            out = restore_observed_values(frame.copy(), eval_split, cfg, cont_holdout, cat_holdout) if restore_observed else frame
            out.to_csv(multi_dir / f"imputed_{split_name}_{idx:02d}.csv", index=False)

    engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    sample_outputs = [_frame_to_sample_output(frame, eval_split, cfg, pre, cont_holdout, cat_holdout) for frame in aligned_frames]
    report = {
        "model": baseline_name or Path(imputed_csvs[0]).stem,
        "dataset": dataset,
        "split": split_name,
        "n_rows": int(len(eval_split.frame)),
        "holdout": {
            "scenario": scenario_name,
            "holdout_rate": float(holdout_rate),
            "n_imputations": int(len(aligned_frames)),
            "mask_seed": int(mask_seed),
        },
        "external_source": {
            "imputed_csv": [str(path) for path in imputed_csvs],
            "missing_columns_filled_from_original": missing_columns,
            "restore_observed": bool(restore_observed),
        },
        "observed_preservation": preservation,
        "imputation": imputation_metrics(eval_split, imputed, cfg, cont_holdout, cat_holdout),
        "distribution": distribution_metrics(eval_split, imputed, cfg, cont_holdout, cat_holdout),
        "probabilistic": probabilistic_metrics(eval_split, sample_outputs, pre, cfg, cont_holdout, cat_holdout),
        "inference": statistical_inference_report(splits["train"].frame, eval_split.frame, imputed, cfg),
        "clinical": engine.frame_report(imputed).__dict__,
        "stratified": stratified_error_reports(eval_split, imputed, cfg, pre, cont_holdout, cat_holdout, output_dir / "stratified_reports"),
        "utility": utility_report(splits["train"].frame, eval_split.frame, imputed, cfg),
    }
    report["summary"] = summary_from_report(report)
    (output_dir / "imputation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_csv(output_dir / "summary_metrics.csv", report["summary"])
    write_clinical_reports(output_dir / "clinical_reports", report["clinical"])
    write_distribution_reports(output_dir / "distribution_reports", report["distribution"])
    write_probabilistic_reports(output_dir / "probabilistic_reports", report["probabilistic"])
    write_inference_reports(output_dir / "inference_reports", report["inference"])
    write_observed_preservation_report(output_dir / "observed_preservation_report.csv", preservation)
    return report


def observed_preservation_report(
    imputed: pd.DataFrame,
    split: TensorSplit,
    cfg: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> dict[str, Any]:
    rows = []
    cont_native = split.cont_mask.detach().cpu().numpy()
    cont_artificial = cont_holdout.detach().cpu().numpy()
    for idx, col in enumerate(cfg.spec.target_num):
        mask = cont_native[:, idx] & ~cont_artificial[:, idx]
        rows.append(_numeric_preservation_row("target_continuous", col, split.frame, imputed, mask))
    cat_native = split.cat_mask.detach().cpu().numpy() if split.cat_mask.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    cat_artificial = cat_holdout.detach().cpu().numpy() if cat_holdout.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    for idx, col in enumerate(cfg.spec.target_cat):
        mask = cat_native[:, idx] & ~cat_artificial[:, idx]
        rows.append(_categorical_preservation_row("target_categorical", col, split.frame, imputed, mask))
    for col in cfg.spec.condition_cont:
        mask = pd.to_numeric(split.frame[col], errors="coerce").notna().to_numpy(dtype=bool)
        rows.append(_numeric_preservation_row("condition_continuous", col, split.frame, imputed, mask))
    for col in cfg.spec.condition_cat:
        mask = split.frame[col].notna().to_numpy(dtype=bool)
        rows.append(_categorical_preservation_row("condition_categorical", col, split.frame, imputed, mask))
    drifted = [row for row in rows if row.get("drift_count", 0) > 0]
    return {
        "mean_drift_rate": float(np.mean([row["drift_rate"] for row in rows])) if rows else 0.0,
        "max_numeric_abs_diff": max([row.get("max_abs_diff") or 0.0 for row in rows], default=0.0),
        "n_drifted_columns": int(len(drifted)),
        "by_feature": rows,
    }


def restore_observed_values(
    imputed: pd.DataFrame,
    split: TensorSplit,
    cfg: DatasetConfig,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> pd.DataFrame:
    cont_native = split.cont_mask.detach().cpu().numpy()
    cont_artificial = cont_holdout.detach().cpu().numpy()
    for idx, col in enumerate(cfg.spec.target_num):
        rows = cont_native[:, idx] & ~cont_artificial[:, idx]
        imputed.loc[rows, col] = split.frame.loc[rows, col]
    cat_native = split.cat_mask.detach().cpu().numpy() if split.cat_mask.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    cat_artificial = cat_holdout.detach().cpu().numpy() if cat_holdout.numel() else np.zeros((len(split.frame), 0), dtype=bool)
    for idx, col in enumerate(cfg.spec.target_cat):
        rows = cat_native[:, idx] & ~cat_artificial[:, idx]
        imputed.loc[rows, col] = split.frame.loc[rows, col]
    for col in cfg.spec.condition_cont + cfg.spec.condition_cat:
        imputed[col] = split.frame[col]
    return imputed


def write_observed_preservation_report(path: Path, preservation: dict[str, Any]) -> None:
    pd.DataFrame(preservation.get("by_feature", [])).to_csv(path, index=False)


def _read_and_align_imputed(path: Path, split: TensorSplit, cfg: DatasetConfig) -> tuple[pd.DataFrame, list[str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    source = pd.read_csv(path)
    if len(source) != len(split.frame):
        raise ValueError(
            f"{path} has {len(source)} rows, but expected {len(split.frame)} rows for this split. "
            "Use --max-rows if the CSV was generated from a truncated smoke run."
        )
    required_targets = cfg.spec.target_num + cfg.spec.target_cat
    missing_targets = [col for col in required_targets if col not in source.columns]
    if missing_targets:
        raise ValueError(f"{path} is missing target columns required for evaluation: {missing_targets}")
    aligned = split.frame.copy()
    present = [col for col in split.frame.columns if col in source.columns]
    for col in present:
        aligned[col] = source[col].to_numpy()
    missing = [col for col in split.frame.columns if col not in source.columns]
    return aligned, missing


def _aggregate_imputed_frames(frames: list[pd.DataFrame], split: TensorSplit, cfg: DatasetConfig) -> pd.DataFrame:
    if len(frames) == 1:
        return frames[0].copy()
    out = split.frame.copy()
    first = frames[0]
    for col in split.frame.columns:
        if col not in cfg.spec.target_num + cfg.spec.target_cat:
            out[col] = first[col]
    for col in cfg.spec.target_num:
        values = np.stack([pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float) for frame in frames], axis=0)
        out[col] = np.nanmedian(values, axis=0)
    for col in cfg.spec.target_cat:
        values = np.stack([pd.to_numeric(frame[col], errors="coerce").fillna(0).round().astype(int).to_numpy() for frame in frames], axis=0)
        out[col] = [_majority_vote(values[:, i]) for i in range(values.shape[1])]
    return out


def _frame_to_sample_output(
    frame: pd.DataFrame,
    split: TensorSplit,
    cfg: DatasetConfig,
    pre: EHRPreprocessor,
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> dict[str, torch.Tensor]:
    cont_values = []
    for col in cfg.spec.target_num:
        series = pd.to_numeric(frame[col], errors="coerce")
        fallback = pd.to_numeric(split.frame[col], errors="coerce")
        series = series.fillna(fallback).fillna(pre.num_means[col])
        cont_values.append(series.to_numpy(dtype=np.float32))
    if cont_values:
        x_orig = torch.as_tensor(np.stack(cont_values, axis=1), dtype=torch.float32)
        x_cont = pre.normalize_target_cont(x_orig)
    else:
        x_cont = torch.zeros((len(frame), 0), dtype=torch.float32)
    labels = []
    probs = []
    for col in cfg.spec.target_cat:
        raw = frame[col]
        mapped = raw.map(pre.cat_maps.get(col, {}))
        numeric = pd.to_numeric(raw, errors="coerce").round()
        label = mapped.fillna(numeric).fillna(0).astype(int)
        card = max(int(cfg.spec.cat_cardinalities.get(col, 2)), int(label.max()) + 1, 2)
        label = label.clip(0, card - 1).to_numpy(dtype=np.int64)
        labels.append(label)
        probs.append(np.eye(card, dtype=np.float32)[label])
    x_cat = torch.as_tensor(np.stack(labels, axis=1), dtype=torch.long) if labels else torch.zeros((len(frame), 0), dtype=torch.long)
    if probs:
        max_card = max(prob.shape[1] for prob in probs)
        padded = []
        for prob in probs:
            if prob.shape[1] < max_card:
                pad = np.zeros((prob.shape[0], max_card - prob.shape[1]), dtype=np.float32)
                prob = np.concatenate([prob, pad], axis=1)
            padded.append(prob)
        y_cat = torch.as_tensor(np.stack(padded, axis=1), dtype=torch.float32)
    else:
        y_cat = torch.zeros((len(frame), 0, 2), dtype=torch.float32)
    return {
        "x_cont": x_cont,
        "cat_labels": x_cat,
        "y_cat": y_cat,
        "cont_impute_mask": (~(split.cont_mask & ~cont_holdout)).clone(),
        "cat_impute_mask": (~(split.cat_mask & ~cat_holdout)).clone(),
    }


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


def _numeric_preservation_row(
    role: str,
    col: str,
    original: pd.DataFrame,
    imputed: pd.DataFrame,
    mask: np.ndarray,
) -> dict[str, Any]:
    true = pd.to_numeric(original.loc[mask, col], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(imputed.loc[mask, col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(true) & np.isfinite(pred)
    diff = np.abs(pred[ok] - true[ok])
    drift = diff > 1e-6
    return {
        "role": role,
        "feature": col,
        "n_checked": int(ok.sum()),
        "drift_count": int(drift.sum()),
        "drift_rate": float(drift.mean()) if drift.size else 0.0,
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
    }


def _categorical_preservation_row(
    role: str,
    col: str,
    original: pd.DataFrame,
    imputed: pd.DataFrame,
    mask: np.ndarray,
) -> dict[str, Any]:
    true_num = pd.to_numeric(original.loc[mask, col], errors="coerce")
    pred_num = pd.to_numeric(imputed.loc[mask, col], errors="coerce")
    ok_num = true_num.notna().to_numpy() & pred_num.notna().to_numpy()
    if ok_num.any():
        true = true_num.to_numpy(dtype=float)[ok_num].round().astype(int)
        pred = pred_num.to_numpy(dtype=float)[ok_num].round().astype(int)
        mismatch = true != pred
        n_checked = int(ok_num.sum())
    else:
        true_obj = original.loc[mask, col]
        pred_obj = imputed.loc[mask, col]
        ok_obj = true_obj.notna().to_numpy() & pred_obj.notna().to_numpy()
        mismatch = true_obj.astype(str).to_numpy()[ok_obj] != pred_obj.astype(str).to_numpy()[ok_obj]
        n_checked = int(ok_obj.sum())
    return {
        "role": role,
        "feature": col,
        "n_checked": n_checked,
        "drift_count": int(mismatch.sum()),
        "drift_rate": float(mismatch.mean()) if mismatch.size else 0.0,
        "max_abs_diff": None,
        "mean_abs_diff": None,
    }


def _majority_vote(values: np.ndarray) -> int:
    values = np.asarray(values, dtype=int)
    if values.size == 0:
        return 0
    counts = np.bincount(np.clip(values, 0, None))
    return int(counts.argmax())


if __name__ == "__main__":
    main()
