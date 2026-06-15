from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from workupflow.data import TensorSplit, prepare_data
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
    parser = argparse.ArgumentParser(description="Export WorkupFlow splits and fixed holdout masks for external baselines.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset config stems under configs/.")
    parser.add_argument("--output-dir", type=Path, default=Path("baseline_data"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mask-seed", type=int, default=2026)
    parser.add_argument("--scenarios", nargs="+", default=["mixed", "cell", "panel", "mar"])
    parser.add_argument("--holdout-rates", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    parser.add_argument("--splits", nargs="+", choices=["valid", "test"], default=["valid", "test"])
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exported = []
    for dataset in args.datasets:
        payload = export_baseline_data(
            dataset=dataset,
            output_dir=args.output_dir,
            seed=args.seed,
            mask_seed=args.mask_seed,
            scenarios=args.scenarios,
            holdout_rates=args.holdout_rates,
            split_names=args.splits,
            max_rows=args.max_rows,
        )
        exported.append(payload)
    print(json.dumps(exported, indent=2, ensure_ascii=False))


def export_baseline_data(
    dataset: str,
    output_dir: Path,
    seed: int = 7,
    mask_seed: int = 2026,
    scenarios: list[str] | tuple[str, ...] = ("mixed", "cell", "panel", "mar"),
    holdout_rates: list[float] | tuple[float, ...] = (0.1, 0.3, 0.5),
    split_names: list[str] | tuple[str, ...] = ("valid", "test"),
    max_rows: int | None = None,
) -> dict[str, Any]:
    cfg, pre, splits = prepare_data(dataset, seed=seed)
    dataset_dir = output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    splits["train"].frame.to_csv(dataset_dir / "train.csv", index=False)
    pre.save(dataset_dir / "preprocessor.json")

    exported_masks = []
    for split_name in split_names:
        split = _limit_split(splits[split_name], max_rows)
        split.frame.to_csv(dataset_dir / f"{split_name}_full.csv", index=False)
        split.frame.isna().to_csv(dataset_dir / f"{split_name}_native_missing_mask.csv", index=False)
        for raw_scenario in scenarios:
            scenario = SCENARIO_ALIASES.get(str(raw_scenario).lower(), str(raw_scenario).lower())
            for rate in holdout_rates:
                rate_value = float(rate)
                tag = _mask_tag(split_name, scenario, rate_value)
                cont_holdout, cat_holdout = make_fixed_holdout_masks(
                    split.cont_mask,
                    split.cat_mask,
                    cfg,
                    pre.target_panel_indices,
                    scenario=scenario,
                    seed=mask_seed,
                    holdout_rate=rate_value,
                )
                masked = mask_split_frame(split, cfg, cont_holdout, cat_holdout)
                masked_path = dataset_dir / f"{tag}_masked.csv"
                mask_path = dataset_dir / f"{tag}_masks.npz"
                masked.to_csv(masked_path, index=False)
                np.savez_compressed(
                    mask_path,
                    cont_holdout=cont_holdout.cpu().numpy().astype(bool),
                    cat_holdout=cat_holdout.cpu().numpy().astype(bool),
                    cont_native=split.cont_mask.cpu().numpy().astype(bool),
                    cat_native=split.cat_mask.cpu().numpy().astype(bool),
                )
                exported_masks.append(
                    {
                        "split": split_name,
                        "scenario": scenario,
                        "holdout_rate": rate_value,
                        "masked_csv": str(masked_path),
                        "mask_npz": str(mask_path),
                    }
                )

    metadata = {
        "dataset": cfg.name,
        "seed": int(seed),
        "mask_seed": int(mask_seed),
        "max_rows": max_rows,
        "train_csv": str(dataset_dir / "train.csv"),
        "target_num": cfg.spec.target_num,
        "target_cat": cfg.spec.target_cat,
        "condition_cont": cfg.spec.condition_cont,
        "condition_cat": cfg.spec.condition_cat,
        "target_columns": cfg.spec.target_columns,
        "all_columns": list(splits["train"].frame.columns),
        "panels": cfg.panels,
        "bounds": {col: list(bounds) for col, bounds in cfg.bounds.items()},
        "masked_exports": exported_masks,
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def mask_split_frame(split: TensorSplit, cfg: Any, cont_holdout: Any, cat_holdout: Any) -> pd.DataFrame:
    frame = split.frame.copy()
    cont_mask = cont_holdout.cpu().numpy().astype(bool)
    for idx, col in enumerate(cfg.spec.target_num):
        frame.loc[cont_mask[:, idx], col] = np.nan
    if cfg.spec.target_cat:
        cat_mask = cat_holdout.cpu().numpy().astype(bool)
        for idx, col in enumerate(cfg.spec.target_cat):
            frame.loc[cat_mask[:, idx], col] = np.nan
    return frame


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


def _mask_tag(split_name: str, scenario: str, holdout_rate: float) -> str:
    rate = str(holdout_rate).replace(".", "p")
    return f"{split_name}_{scenario}_{rate}"


if __name__ == "__main__":
    main()
