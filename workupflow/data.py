from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import DatasetConfig, load_dataset_config


@dataclass
class SplitIndices:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


@dataclass
class TensorSplit:
    frame: pd.DataFrame
    x_cont: torch.Tensor
    cont_mask: torch.Tensor
    x_cat: torch.Tensor
    cat_mask: torch.Tensor
    cond_cont: torch.Tensor
    cond_cat: torch.Tensor
    action_features: torch.Tensor


class EHRImputationDataset(Dataset):
    def __init__(self, split: TensorSplit):
        self.split = split

    def __len__(self) -> int:
        return int(self.split.x_cont.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "x_cont": self.split.x_cont[idx],
            "cont_mask": self.split.cont_mask[idx],
            "x_cat": self.split.x_cat[idx],
            "cat_mask": self.split.cat_mask[idx],
            "cond_cont": self.split.cond_cont[idx],
            "cond_cat": self.split.cond_cat[idx],
            "action_features": self.split.action_features[idx],
        }


class EHRPreprocessor:
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.num_means: dict[str, float] = {}
        self.num_stds: dict[str, float] = {}
        self.num_transforms: dict[str, str] = {}
        self.num_bounds: dict[str, tuple[float | None, float | None]] = {}
        self.cat_maps: dict[str, dict[Any, int]] = {}
        self.panel_names = list(config.panels)
        self.target_panel_indices = self._target_panel_indices()

    def fit(self, frame: pd.DataFrame) -> "EHRPreprocessor":
        for col in self.config.spec.condition_cont + self.config.spec.target_num:
            values = pd.to_numeric(frame[col], errors="coerce").astype(float)
            base_low, base_high = self.config.bounds.get(col, (None, None))
            q_low = float(values.quantile(0.001)) if values.notna().any() else 0.0
            q_high = float(values.quantile(0.999)) if values.notna().any() else 1.0
            low = q_low if base_low is None else max(float(base_low), q_low)
            high = q_high if base_high is None else min(float(base_high), q_high)
            if not np.isfinite(high) or high <= low:
                high = float(values.max(skipna=True)) if values.notna().any() else low + 1.0
            clipped = values.clip(lower=low, upper=high)
            transform = _infer_numeric_transform(col, clipped, low)
            transformed = _apply_numeric_transform_series(clipped, transform)
            mean = float(transformed.median(skipna=True)) if transformed.notna().any() else 0.0
            iqr = (
                float(transformed.quantile(0.75) - transformed.quantile(0.25))
                if transformed.notna().sum() > 1
                else 0.0
            )
            std = iqr / 1.349 if np.isfinite(iqr) and iqr > 1e-6 else (
                float(transformed.std(skipna=True)) if transformed.notna().sum() > 1 else 1.0
            )
            if not np.isfinite(std) or std < 1e-6:
                std = 1.0
            self.num_means[col] = mean
            self.num_stds[col] = std
            self.num_transforms[col] = transform
            self.num_bounds[col] = (low, high)
        for col in self.config.spec.condition_cat + self.config.spec.target_cat:
            values = frame[col].dropna().tolist()
            unique = sorted(set(values))
            self.cat_maps[col] = {value: idx for idx, value in enumerate(unique)}
        return self

    def transform_split(self, frame: pd.DataFrame) -> TensorSplit:
        spec = self.config.spec
        x_cont, cont_mask = self._transform_numeric(frame, spec.target_num)
        cond_cont, _ = self._transform_numeric(frame, spec.condition_cont)
        x_cat, cat_mask = self._transform_categorical(frame, spec.target_cat)
        cond_cat, _ = self._transform_categorical(frame, spec.condition_cat)
        action = build_action_features(self.config, self, cont_mask.numpy(), cat_mask.numpy())
        return TensorSplit(
            frame=frame.reset_index(drop=True).copy(),
            x_cont=x_cont,
            cont_mask=cont_mask,
            x_cat=x_cat,
            cat_mask=cat_mask,
            cond_cont=cond_cont,
            cond_cat=cond_cat,
            action_features=torch.as_tensor(action, dtype=torch.float32),
        )

    def inverse_target_cont(self, x: torch.Tensor) -> torch.Tensor:
        if not self.config.spec.target_num:
            return x
        parts = []
        for idx, col in enumerate(self.config.spec.target_num):
            value = x[:, idx] * self.num_stds[col] + self.num_means[col]
            if self.num_transforms.get(col, "identity") == "log1p":
                value = torch.expm1(value)
            parts.append(value)
        return torch.stack(parts, dim=1)

    def normalize_target_cont(self, x_orig: torch.Tensor) -> torch.Tensor:
        if not self.config.spec.target_num:
            return x_orig
        parts = []
        for idx, col in enumerate(self.config.spec.target_num):
            value = x_orig[:, idx]
            if self.num_transforms.get(col, "identity") == "log1p":
                value = torch.log1p(value.clamp_min(-0.999999))
            parts.append((value - self.num_means[col]) / self.num_stds[col])
        return torch.stack(parts, dim=1)

    def target_cont_to_frame(self, x: np.ndarray) -> pd.DataFrame:
        arr = np.asarray(x, dtype=float)
        frame = pd.DataFrame(index=np.arange(arr.shape[0]))
        for idx, col in enumerate(self.config.spec.target_num):
            values = arr[:, idx] * self.num_stds[col] + self.num_means[col]
            if self.num_transforms.get(col, "identity") == "log1p":
                values = np.expm1(values)
            frame[col] = values
        return frame

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_means": self.num_means,
            "num_stds": self.num_stds,
            "num_transforms": self.num_transforms,
            "num_bounds": self.num_bounds,
            "cat_maps": {k: {str(kk): int(vv) for kk, vv in v.items()} for k, v in self.cat_maps.items()},
            "panel_names": self.panel_names,
            "target_panel_indices": self.target_panel_indices,
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.state_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, config: DatasetConfig, path: Path) -> "EHRPreprocessor":
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(config)
        obj.num_means = {str(k): float(v) for k, v in payload["num_means"].items()}
        obj.num_stds = {str(k): float(v) for k, v in payload["num_stds"].items()}
        obj.num_transforms = {
            str(k): str(v) for k, v in payload.get("num_transforms", {}).items()
        }
        for col in config.spec.condition_cont + config.spec.target_num:
            obj.num_transforms.setdefault(col, "identity")
        obj.num_bounds = {
            str(k): (None if v[0] is None else float(v[0]), None if v[1] is None else float(v[1]))
            for k, v in payload["num_bounds"].items()
        }
        obj.cat_maps = {
            str(k): {_parse_category_key(kk): int(vv) for kk, vv in v.items()}
            for k, v in payload.get("cat_maps", {}).items()
        }
        obj.panel_names = list(payload.get("panel_names", obj.panel_names))
        obj.target_panel_indices = [int(v) for v in payload.get("target_panel_indices", obj.target_panel_indices)]
        return obj

    def _transform_numeric(self, frame: pd.DataFrame, cols: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        values = []
        masks = []
        for col in cols:
            series = pd.to_numeric(frame[col], errors="coerce").astype(float)
            mask = series.notna().to_numpy(dtype=bool)
            low, high = self.num_bounds[col]
            clipped = series.clip(lower=low, upper=high)
            transformed = _apply_numeric_transform_series(clipped, self.num_transforms.get(col, "identity"))
            arr = ((transformed - self.num_means[col]) / self.num_stds[col]).to_numpy(dtype=np.float32)
            arr[~mask] = 0.0
            values.append(arr)
            masks.append(mask)
        if not cols:
            return torch.zeros((len(frame), 0), dtype=torch.float32), torch.zeros((len(frame), 0), dtype=torch.bool)
        return (
            torch.as_tensor(np.stack(values, axis=1), dtype=torch.float32),
            torch.as_tensor(np.stack(masks, axis=1), dtype=torch.bool),
        )

    def _transform_categorical(self, frame: pd.DataFrame, cols: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        values = []
        masks = []
        for col in cols:
            mapping = self.cat_maps.get(col, {})
            series = frame[col]
            mask = series.notna().to_numpy(dtype=bool)
            arr = series.map(mapping).fillna(0).astype(int).to_numpy(dtype=np.int64)
            values.append(arr)
            masks.append(mask)
        if not cols:
            return torch.zeros((len(frame), 0), dtype=torch.long), torch.zeros((len(frame), 0), dtype=torch.bool)
        return (
            torch.as_tensor(np.stack(values, axis=1), dtype=torch.long),
            torch.as_tensor(np.stack(masks, axis=1), dtype=torch.bool),
        )

    def _target_panel_indices(self) -> list[int]:
        panel_index = {name: idx for idx, name in enumerate(self.panel_names)}
        indices = []
        for col in self.config.spec.target_columns:
            indices.append(panel_index.get(self.config.column_to_panel.get(col, "other"), 0))
        return indices


def load_frame_and_config(dataset: str, root: Path | None = None) -> tuple[pd.DataFrame, DatasetConfig]:
    cfg = load_dataset_config(dataset, root=root)
    return pd.read_csv(cfg.path), cfg


def make_splits(n_rows: int, seed: int = 7, valid_fraction: float = 0.1, test_fraction: float = 0.1) -> SplitIndices:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rows)
    n_test = int(round(n_rows * test_fraction))
    n_valid = int(round(n_rows * valid_fraction))
    test = order[:n_test]
    valid = order[n_test : n_test + n_valid]
    train = order[n_test + n_valid :]
    return SplitIndices(train=np.sort(train), valid=np.sort(valid), test=np.sort(test))


def prepare_data(dataset: str, root: Path | None = None, seed: int = 7) -> tuple[DatasetConfig, EHRPreprocessor, dict[str, TensorSplit]]:
    frame, cfg = load_frame_and_config(dataset, root=root)
    splits = make_splits(len(frame), seed=seed)
    pre = EHRPreprocessor(cfg).fit(frame.iloc[splits.train])
    return cfg, pre, {
        "train": pre.transform_split(frame.iloc[splits.train]),
        "valid": pre.transform_split(frame.iloc[splits.valid]),
        "test": pre.transform_split(frame.iloc[splits.test]),
    }


def build_action_features(
    config: DatasetConfig,
    preprocessor: EHRPreprocessor,
    cont_mask: np.ndarray,
    cat_mask: np.ndarray,
) -> np.ndarray:
    target_mask = np.concatenate([cont_mask, cat_mask], axis=1) if cat_mask.shape[1] else cont_mask
    panel_ids = np.asarray(preprocessor.target_panel_indices, dtype=np.int64)
    n = target_mask.shape[0]
    p = len(preprocessor.panel_names)
    completeness = np.zeros((n, p), dtype=np.float32)
    observed = np.zeros((n, p), dtype=np.float32)
    for panel_idx in range(p):
        cols = np.where(panel_ids == panel_idx)[0]
        if cols.size == 0:
            continue
        completeness[:, panel_idx] = target_mask[:, cols].mean(axis=1)
        observed[:, panel_idx] = (target_mask[:, cols].sum(axis=1) > 0).astype(np.float32)
    missingness = 1.0 - completeness
    intensity = target_mask.mean(axis=1, keepdims=True).astype(np.float32)
    partial = ((completeness > 0.0) & (completeness < 1.0)).mean(axis=1, keepdims=True).astype(np.float32)
    co = np.einsum("bi,bj->bij", observed, observed).reshape(n, p * p).astype(np.float32)
    derived = _derived_availability(config, target_mask, config.spec.target_columns).astype(np.float32)
    return np.concatenate([observed, completeness, missingness, co, intensity, partial, derived], axis=1)


def _derived_availability(config: DatasetConfig, target_mask: np.ndarray, target_columns: list[str]) -> np.ndarray:
    if not config.structural_constraints:
        return np.zeros((target_mask.shape[0], 1), dtype=np.float32)
    col_to_idx = {c: i for i, c in enumerate(target_columns)}
    out = []
    for cons in config.structural_constraints:
        idx = [col_to_idx[c] for c in cons.columns if c in col_to_idx]
        if idx:
            out.append(target_mask[:, idx].mean(axis=1))
    return np.stack(out, axis=1) if out else np.zeros((target_mask.shape[0], 1), dtype=np.float32)


def _parse_category_key(value: str) -> Any:
    try:
        as_float = float(value)
    except ValueError:
        return value
    if as_float.is_integer():
        return int(as_float)
    return as_float


LONG_TAIL_MARKERS = (
    "creatinine",
    "crea",
    "bun",
    "bilirubin",
    "tbil",
    "dbil",
    "ibil",
    "ast",
    "alt",
    "lactate",
    "drug_count",
    "icu_los",
    "glucose",
    "ua",
    "gt",
)


def _infer_numeric_transform(col: str, values: pd.Series, low: float | None) -> str:
    if low is None or low < 0.0:
        return "identity"
    lower = col.lower()
    marker_match = any(marker in lower for marker in LONG_TAIL_MARKERS)
    finite = values.dropna()
    skewed = bool(len(finite) > 8 and np.isfinite(float(finite.skew())) and float(finite.skew()) > 1.0)
    return "log1p" if marker_match or skewed else "identity"


def _apply_numeric_transform_series(values: pd.Series, transform: str) -> pd.Series:
    if transform == "log1p":
        return np.log1p(values.clip(lower=-0.999999))
    return values
