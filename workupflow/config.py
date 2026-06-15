from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class FeatureSpec:
    condition_cont: list[str]
    condition_cat: list[str]
    target_num: list[str]
    target_cat: list[str]
    cat_cardinalities: dict[str, int]
    condition_cat_cardinalities: dict[str, int]

    @property
    def target_columns(self) -> list[str]:
        return self.target_num + self.target_cat

    @property
    def all_columns(self) -> list[str]:
        return self.condition_cont + self.condition_cat + self.target_num + self.target_cat


@dataclass(frozen=True)
class StructuralConstraintConfig:
    name: str
    mode: str
    columns: tuple[str, ...]
    formula: str


@dataclass(frozen=True)
class LogicConstraintConfig:
    name: str
    flag: str
    count: str


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    path: Path
    label_col: str | None
    spec: FeatureSpec
    panels: dict[str, list[str]]
    column_to_panel: dict[str, str]
    bounds: dict[str, tuple[float | None, float | None]]
    structural_constraints: list[StructuralConstraintConfig]
    logic_constraints: list[LogicConstraintConfig]
    aliases: dict[str, str]


def load_dataset_config(dataset: str, root: Path | None = None) -> DatasetConfig:
    root = root or PROJECT_ROOT
    dataset = "ams" if dataset == "high_altitude" else dataset
    cfg_path = root / "configs" / f"{dataset}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Dataset config {cfg_path} was not found. "
            "Create one from configs/template.yaml and pass its file stem to --dataset."
        )
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config_name = str(raw.get("name", dataset))
    path = (root / raw["path"]).resolve()
    columns = list(pd.read_csv(path, nrows=0).columns)

    condition_cont = list(raw.get("condition_cont", []))
    condition_cat = list(raw.get("condition_cat", []))
    label_col = raw.get("label_col")
    label_col = None if label_col is None else str(label_col)
    if raw.get("target_num") == "__all_except_conditions__":
        target_num = [c for c in columns if c not in set(condition_cont + condition_cat)]
    else:
        target_num = list(raw.get("target_num", []))
    target_cat = list(raw.get("target_cat", []))
    _assert_columns(columns, condition_cont + condition_cat + target_num + target_cat, dataset)
    if label_col is not None:
        _assert_columns(columns, [label_col], dataset)

    panels = _resolve_panels(raw, columns, condition_cont, condition_cat, target_num, target_cat)
    column_to_panel = {col: panel for panel, cols in panels.items() for col in cols}
    for col in condition_cont + condition_cat + target_num + target_cat:
        column_to_panel.setdefault(col, "other")

    structural = _resolve_structural(raw, columns)
    logic = [
        LogicConstraintConfig(
            name=str(item["name"]),
            flag=str(item["flag"]),
            count=str(item["count"]),
        )
        for item in raw.get("logic_constraints", [])
    ]
    bounds = _resolve_bounds(raw.get("bounds", {}), target_num)
    spec = FeatureSpec(
        condition_cont=condition_cont,
        condition_cat=condition_cat,
        target_num=target_num,
        target_cat=target_cat,
        cat_cardinalities={str(k): int(v) for k, v in raw.get("cat_cardinalities", {}).items()},
        condition_cat_cardinalities={
            str(k): int(v) for k, v in raw.get("condition_cat_cardinalities", {}).items()
        },
    )
    return DatasetConfig(
        name=config_name,
        path=path,
        label_col=label_col,
        spec=spec,
        panels=panels,
        column_to_panel=column_to_panel,
        bounds=bounds,
        structural_constraints=structural,
        logic_constraints=logic,
        aliases=_make_aliases(raw, dataset, columns),
    )


def _assert_columns(columns: list[str], needed: list[str], dataset: str) -> None:
    missing = [c for c in needed if c not in columns]
    if missing:
        raise ValueError(f"{dataset} config references missing columns: {missing}")


def _resolve_panels(
    raw: dict[str, Any],
    columns: list[str],
    condition_cont: list[str],
    condition_cat: list[str],
    target_num: list[str],
    target_cat: list[str],
) -> dict[str, list[str]]:
    if raw.get("panels"):
        return {str(k): list(v) for k, v in raw.get("panels", {}).items()}
    if not raw.get("derive_ams_panels", False):
        panels = {
            "conditions": condition_cont + condition_cat,
            "targets": target_num + target_cat,
        }
        return {k: v for k, v in panels.items() if v}
    panels: dict[str, list[str]] = {
        "demographics": condition_cont + condition_cat,
        "platelet": [],
        "red_cell": [],
        "white_cell": [],
        "liver_protein": [],
        "renal_metabolic": [],
        "blood_other": [],
    }
    for col in target_num + target_cat:
        panel = _infer_ams_panel(col)
        panels.setdefault(panel, []).append(col)
    return {k: v for k, v in panels.items() if v}


def _infer_ams_panel(column: str) -> str:
    platelet = ("P_LCR", "MPV", "PDW", "PCT", "PLT")
    red = ("MCV", "MCH", "MCHC", "HCT", "RBC", "HGB", "CV", "SD")
    white = ("WBC", "Neu", "Mon", "Bas", "Eos", "Lymph")
    liver = ("AST", "ALT", "TBIL", "DBIL", "IBIL", "Alb", "A/G", "TP", "(G)", "GT")
    renal = ("UA", "Crea")
    if any(token in column for token in platelet):
        return "platelet"
    if any(token in column for token in red):
        return "red_cell"
    if any(token in column for token in white):
        return "white_cell"
    if any(token in column for token in liver):
        return "liver_protein"
    if any(token in column for token in renal):
        return "renal_metabolic"
    return "blood_other"


def _resolve_structural(raw: dict[str, Any], columns: list[str]) -> list[StructuralConstraintConfig]:
    if raw.get("structural_constraints"):
        return [
            StructuralConstraintConfig(
                name=str(item["name"]),
                mode=str(item.get("mode", "soft")),
                columns=tuple(item["columns"]),
                formula=str(item.get("formula", "")),
            )
            for item in raw.get("structural_constraints", [])
        ]
    resolved = []
    used_children: set[str] = set()
    for item in raw.get("structural_markers", []):
        child = _find_column(columns, item["child_marker"], used_children)
        used_children.add(child)
        parents = tuple(_find_column(columns, marker, {child}) for marker in item["parent_markers"])
        resolved.append(
            StructuralConstraintConfig(
                name=str(item["name"]),
                mode=str(item.get("mode", "near_hard")),
                columns=(child,) + parents,
                formula=str(item.get("formula", "")),
            )
        )
    return resolved


def _find_column(columns: list[str], marker: str, exclude: set[str] | None = None) -> str:
    exclude = exclude or set()
    hits = [col for col in columns if marker in col and col not in exclude]
    if len(hits) != 1:
        raise ValueError(f"Expected one column containing marker {marker!r}, found {hits}.")
    return hits[0]


def _resolve_bounds(raw_bounds: dict[str, Any], target_num: list[str]) -> dict[str, tuple[float | None, float | None]]:
    default_min = raw_bounds.get("__default_min__", None)
    default_max = raw_bounds.get("__default_max__", None)
    bounds: dict[str, tuple[float | None, float | None]] = {}
    for col in target_num:
        item = raw_bounds.get(col)
        if item is None:
            low, high = default_min, default_max
        else:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"Bounds for {col!r} must be [min, max].")
            low, high = item
        bounds[col] = (_nullable_float(low), _nullable_float(high))
    return bounds


def _nullable_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _make_aliases(raw: dict[str, Any], dataset: str, columns: list[str]) -> dict[str, str]:
    if not (raw.get("derive_ams_aliases", False) or raw.get("derive_ams_panels", False) or dataset == "ams"):
        return {col: col for col in columns}
    aliases: dict[str, str] = {}
    used: set[str] = set()
    for idx, col in enumerate(columns):
        if col in {"AGE", "SEX", "label"}:
            alias = col
        elif "(" in col and ")" in col:
            alias = col.split("(")[-1].split(")")[0].replace("/", "_").replace("#", "num").replace("%", "pct")
        else:
            alias = f"ams_feature_{idx:02d}"
        alias = alias.replace("-", "_").replace(" ", "_")
        base = alias
        suffix = 2
        while alias in used:
            alias = f"{base}_{suffix}"
            suffix += 1
        used.add(alias)
        aliases[col] = alias
    return aliases
