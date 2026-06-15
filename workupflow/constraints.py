from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import DatasetConfig
from .data import EHRPreprocessor


@dataclass
class ConstraintReport:
    structural: dict[str, Any]
    bounds: dict[str, Any]
    logic: dict[str, Any]


class ClinicalConstraintEngine:
    def __init__(self, config: DatasetConfig, preprocessor: EHRPreprocessor, train_frame: pd.DataFrame | None = None):
        self.config = config
        self.preprocessor = preprocessor
        self.col_to_idx = {c: i for i, c in enumerate(config.spec.target_num)}
        self.scales = self._fit_scales(train_frame)

    def endpoint_loss(self, x_cont_norm: torch.Tensor, bound_weight: float = 0.1) -> torch.Tensor:
        if x_cont_norm.shape[1] == 0:
            return x_cont_norm.sum() * 0.0
        x_orig = self.preprocessor.inverse_target_cont(x_cont_norm)
        losses = []
        for cons in self.config.structural_constraints:
            residual = self._torch_residual(cons.name, cons.columns, x_orig)
            if residual is not None:
                scale = max(float(self.scales.get(cons.name, 1.0)), 1e-6)
                weight = 2.0 if cons.mode == "near_hard" else 1.0
                losses.append(weight * torch.mean((residual / scale) ** 2))
        losses.append(float(bound_weight) * self._bound_loss(x_orig))
        return torch.stack(losses).sum() if losses else x_cont_norm.sum() * 0.0

    def project(
        self,
        x_cont_norm: torch.Tensor,
        observed_values_norm: torch.Tensor,
        observed_mask: torch.Tensor,
        impute_mask: torch.Tensor,
    ) -> torch.Tensor:
        x_orig = self.preprocessor.inverse_target_cont(x_cont_norm)
        x_orig = self._clip_bounds(x_orig)
        x_orig = self._project_structural_equalities(x_orig, impute_mask)
        x_orig = self._clip_bounds(x_orig)
        x_norm = self.preprocessor.normalize_target_cont(x_orig)
        return torch.where(observed_mask, observed_values_norm, x_norm)

    def project_joint(
        self,
        x_cont_norm: torch.Tensor,
        y_cat_probs: torch.Tensor,
        observed_cont_values_norm: torch.Tensor,
        observed_cont_mask: torch.Tensor,
        cont_impute_mask: torch.Tensor,
        observed_cat_labels: torch.Tensor,
        observed_cat_mask: torch.Tensor,
        cat_impute_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_cont_norm = self.project(
            x_cont_norm,
            observed_cont_values_norm,
            observed_cont_mask,
            cont_impute_mask,
        )
        y_cat_probs = self.project_categorical_logic(
            y_cat_probs,
            x_cont_norm,
            observed_cat_labels,
            observed_cat_mask,
            cat_impute_mask,
        )
        x_cont_norm = self.project_count_logic(
            x_cont_norm,
            y_cat_probs,
            observed_cont_values_norm,
            observed_cont_mask,
            cont_impute_mask,
        )
        return x_cont_norm, y_cat_probs

    def project_categorical_logic(
        self,
        y_cat_probs: torch.Tensor,
        x_cont_norm: torch.Tensor,
        observed_cat_labels: torch.Tensor,
        observed_cat_mask: torch.Tensor,
        cat_impute_mask: torch.Tensor,
    ) -> torch.Tensor:
        if y_cat_probs.numel() == 0 or not self.config.logic_constraints:
            return y_cat_probs
        cat_to_idx = {c: i for i, c in enumerate(self.config.spec.target_cat)}
        y = y_cat_probs.clone()
        x_orig = self.preprocessor.inverse_target_cont(x_cont_norm)
        for cons in self.config.logic_constraints:
            flag_idx = cat_to_idx.get(cons.flag)
            count_idx = self.col_to_idx.get(cons.count)
            if flag_idx is None or count_idx is None:
                continue
            update = cat_impute_mask[:, flag_idx]
            if update.any():
                labels = (x_orig[:, count_idx] > 0.5).long().clamp(0, y.shape[-1] - 1)
                one_hot = F.one_hot(labels, num_classes=y.shape[-1]).to(dtype=y.dtype)
                y[:, flag_idx, :] = torch.where(update[:, None], one_hot, y[:, flag_idx, :])
        if observed_cat_mask.numel():
            observed_hot = F.one_hot(observed_cat_labels.clamp_min(0), num_classes=y.shape[-1]).to(dtype=y.dtype)
            y = torch.where(observed_cat_mask.unsqueeze(-1), observed_hot, y)
        return y

    def project_count_logic(
        self,
        x_cont_norm: torch.Tensor,
        y_cat_probs: torch.Tensor,
        observed_values_norm: torch.Tensor,
        observed_mask: torch.Tensor,
        impute_mask: torch.Tensor,
    ) -> torch.Tensor:
        if y_cat_probs.numel() == 0 or not self.config.logic_constraints:
            return x_cont_norm
        cat_to_idx = {c: i for i, c in enumerate(self.config.spec.target_cat)}
        x_orig = self.preprocessor.inverse_target_cont(x_cont_norm)
        x = x_orig.clone()
        labels = y_cat_probs.argmax(dim=-1)
        for cons in self.config.logic_constraints:
            flag_idx = cat_to_idx.get(cons.flag)
            count_idx = self.col_to_idx.get(cons.count)
            if flag_idx is None or count_idx is None:
                continue
            update = impute_mask[:, count_idx]
            if not update.any():
                continue
            flag = labels[:, flag_idx] > 0
            current = x[:, count_idx]
            current = torch.where(update & ~flag, torch.zeros_like(current), current)
            current = torch.where(update & flag, torch.maximum(current, torch.ones_like(current)), current)
            x[:, count_idx] = current
        x = self._clip_bounds(x)
        x_norm = self.preprocessor.normalize_target_cont(x)
        return torch.where(observed_mask, observed_values_norm, x_norm)

    def frame_report(self, frame: pd.DataFrame) -> ConstraintReport:
        structural = {}
        for cons in self.config.structural_constraints:
            residual = self._frame_residual(frame, cons.name, cons.columns)
            if residual is None:
                continue
            residual = residual.dropna()
            scale = max(float(self.scales.get(cons.name, residual.abs().median() if len(residual) else 1.0)), 1e-6)
            abs_residual = residual.abs()
            structural[cons.name] = {
                "n": int(len(residual)),
                "mae": None if residual.empty else float(abs_residual.mean()),
                "rmse": None if residual.empty else float(np.sqrt(np.mean(np.square(residual)))),
                "scaled_mae": None if residual.empty else float(abs_residual.mean() / scale),
                "median_abs": None if residual.empty else float(abs_residual.median()),
                "p95_abs": None if residual.empty else float(abs_residual.quantile(0.95)),
                "max_abs": None if residual.empty else float(abs_residual.max()),
            }
        bounds = {}
        bound_severity = {}
        for col, (low, high) in self.preprocessor.num_bounds.items():
            if col not in frame:
                continue
            values = pd.to_numeric(frame[col], errors="coerce")
            violation = pd.Series(False, index=values.index)
            severity = pd.Series(0.0, index=values.index)
            if low is not None:
                violation |= values < low
                severity = severity + (low - values).clip(lower=0).fillna(0.0)
            if high is not None:
                violation |= values > high
                severity = severity + (values - high).clip(lower=0).fillna(0.0)
            bounds[col] = float(violation.mean()) if len(violation) else 0.0
            bound_severity[col] = float(severity.mean()) if len(severity) else 0.0
        logic = {}
        for cons in self.config.logic_constraints:
            if cons.flag in frame and cons.count in frame:
                flag = pd.to_numeric(frame[cons.flag], errors="coerce").fillna(0) > 0.5
                count = pd.to_numeric(frame[cons.count], errors="coerce").fillna(0) > 0
                logic[cons.name] = float((flag != count).mean())
        return ConstraintReport(
            structural=structural,
            bounds={
                "mean_violation": float(np.mean(list(bounds.values()))) if bounds else 0.0,
                "mean_severity": float(np.mean(list(bound_severity.values()))) if bound_severity else 0.0,
                "by_feature": bounds,
                "by_feature_severity": bound_severity,
            },
            logic=logic,
        )

    def postprocess_frame(
        self,
        frame: pd.DataFrame,
        cont_impute_mask: torch.Tensor | np.ndarray | None = None,
        cat_impute_mask: torch.Tensor | np.ndarray | None = None,
    ) -> pd.DataFrame:
        out = frame.copy()
        cont_mask = _mask_to_numpy(cont_impute_mask, len(out), len(self.config.spec.target_num))
        cat_mask = _mask_to_numpy(cat_impute_mask, len(out), len(self.config.spec.target_cat))
        self._clip_frame_bounds(out, cont_mask)
        self._project_frame_structural(out, cont_mask)
        self._clip_frame_bounds(out, cont_mask)
        self._project_frame_logic(out, cont_mask, cat_mask)
        self._clip_frame_bounds(out, cont_mask)
        return out

    def _clip_frame_bounds(self, frame: pd.DataFrame, cont_mask: np.ndarray | None) -> None:
        for idx, col in enumerate(self.config.spec.target_num):
            if col not in frame:
                continue
            values = pd.to_numeric(frame[col], errors="coerce")
            low, high = self.preprocessor.num_bounds[col]
            if low is not None or high is not None:
                values = values.clip(lower=low, upper=high)
            rows = cont_mask[:, idx] if cont_mask is not None else np.ones(len(frame), dtype=bool)
            if rows.any():
                frame.loc[rows, col] = values.loc[rows]

    def _project_frame_structural(self, frame: pd.DataFrame, cont_mask: np.ndarray | None) -> None:
        for cons in self.config.structural_constraints:
            if any(col not in frame for col in cons.columns):
                continue
            child = cons.columns[0]
            child_idx = self.col_to_idx.get(child)
            if child_idx is None:
                continue
            rows = cont_mask[:, child_idx] if cont_mask is not None else np.ones(len(frame), dtype=bool)
            if not rows.any():
                continue
            data = {col: pd.to_numeric(frame[col], errors="coerce") for col in cons.columns}
            value = self._frame_direct_formula_value(cons.name, cons.columns, data)
            if value is not None:
                ok = rows & np.isfinite(value.to_numpy(dtype=float))
                if ok.any():
                    frame.loc[ok, child] = value.loc[ok]

    def _frame_direct_formula_value(
        self,
        name: str,
        columns: tuple[str, ...],
        data: dict[str, pd.Series],
    ) -> pd.Series | None:
        if name in {"bilirubin_sum", "protein_sum"}:
            return data[columns[1]] + data[columns[2]]
        if name in {"albumin_globulin_ratio", "ast_alt_ratio"}:
            return data[columns[1]] / data[columns[2]].clip(lower=1.0)
        if name == "anion_gap_formula":
            return data[columns[1]] - data[columns[2]] - data[columns[3]]
        if name == "map_formula":
            return (data[columns[1]] + 2.0 * data[columns[2]]) / 3.0
        if name == "hematocrit_hemoglobin":
            return 3.0 * data[columns[1]]
        return None

    def _project_frame_logic(
        self,
        frame: pd.DataFrame,
        cont_mask: np.ndarray | None,
        cat_mask: np.ndarray | None,
    ) -> None:
        cat_to_idx = {c: i for i, c in enumerate(self.config.spec.target_cat)}
        for cons in self.config.logic_constraints:
            if cons.flag not in frame or cons.count not in frame:
                continue
            flag_idx = cat_to_idx.get(cons.flag)
            count_idx = self.col_to_idx.get(cons.count)
            count = pd.to_numeric(frame[cons.count], errors="coerce").fillna(0.0)
            flag = pd.to_numeric(frame[cons.flag], errors="coerce").fillna(0).astype(float)
            if flag_idx is not None:
                flag_rows = cat_mask[:, flag_idx] if cat_mask is not None else np.ones(len(frame), dtype=bool)
                if flag_rows.any():
                    frame.loc[flag_rows, cons.flag] = (count.loc[flag_rows] > 0.5).astype(int)
            if count_idx is not None:
                count_rows = cont_mask[:, count_idx] if cont_mask is not None else np.ones(len(frame), dtype=bool)
                if count_rows.any():
                    current = count.copy()
                    flag_bool = pd.to_numeric(frame[cons.flag], errors="coerce").fillna(flag) > 0.5
                    current.loc[count_rows & ~flag_bool.to_numpy()] = 0.0
                    pos_rows = count_rows & flag_bool.to_numpy()
                    current.loc[pos_rows] = np.maximum(current.loc[pos_rows].to_numpy(dtype=float), 1.0)
                    frame.loc[count_rows, cons.count] = current.loc[count_rows]

    def _fit_scales(self, frame: pd.DataFrame | None) -> dict[str, float]:
        scales = {}
        if frame is None:
            return scales
        for cons in self.config.structural_constraints:
            residual = self._frame_residual(frame, cons.name, cons.columns)
            if residual is None:
                continue
            residual = residual.dropna()
            if residual.empty:
                scales[cons.name] = 1.0
            else:
                scales[cons.name] = max(float(residual.abs().median()), float(residual.std()), 1e-3)
        return scales

    def _bound_loss(self, x_orig: torch.Tensor) -> torch.Tensor:
        losses = []
        for idx, col in enumerate(self.config.spec.target_num):
            low, high = self.preprocessor.num_bounds[col]
            if low is not None:
                losses.append(torch.relu(torch.as_tensor(low, device=x_orig.device, dtype=x_orig.dtype) - x_orig[:, idx]) ** 2)
            if high is not None:
                losses.append(torch.relu(x_orig[:, idx] - torch.as_tensor(high, device=x_orig.device, dtype=x_orig.dtype)) ** 2)
        return torch.stack(losses, dim=1).mean() if losses else x_orig.sum() * 0.0

    def _clip_bounds(self, x_orig: torch.Tensor) -> torch.Tensor:
        parts = []
        for idx, col in enumerate(self.config.spec.target_num):
            low, high = self.preprocessor.num_bounds[col]
            value = x_orig[:, idx]
            if low is not None:
                value = torch.maximum(value, torch.as_tensor(low, device=x_orig.device, dtype=x_orig.dtype))
            if high is not None:
                value = torch.minimum(value, torch.as_tensor(high, device=x_orig.device, dtype=x_orig.dtype))
            parts.append(value)
        return torch.stack(parts, dim=1) if parts else x_orig

    def _project_structural_equalities(self, x_orig: torch.Tensor, impute_mask: torch.Tensor) -> torch.Tensor:
        x = x_orig.clone()
        for cons in self.config.structural_constraints:
            idx = [self.col_to_idx.get(c, -1) for c in cons.columns]
            if any(i < 0 for i in idx):
                continue
            child = idx[0]
            child_update = impute_mask[:, child]
            direct_value = self._direct_formula_value(cons.name, idx, x)
            if direct_value is not None and child_update.any():
                x[:, child] = torch.where(child_update, direct_value, x[:, child])
            if cons.name in {"albumin_globulin_ratio", "ast_alt_ratio"}:
                x = self._project_ratio_bases(idx, x, impute_mask)
                continue
            coeffs = self._linear_coefficients(cons.name, len(idx), x.device, x.dtype)
            if coeffs is None:
                continue
            residual = torch.sum(x[:, idx] * coeffs[None, :], dim=1)
            free_coeffs = coeffs[None, :] * impute_mask[:, idx].to(dtype=x.dtype)
            denom = torch.sum(free_coeffs**2, dim=1).clamp_min(1e-8)
            delta = -residual[:, None] * free_coeffs / denom[:, None]
            has_free = impute_mask[:, idx].any(dim=1)
            updated = x[:, idx] + delta
            x[:, idx] = torch.where(has_free[:, None], updated, x[:, idx])
        return x

    def _direct_formula_value(self, name: str, idx: list[int], x: torch.Tensor) -> torch.Tensor | None:
        if name in {"bilirubin_sum", "protein_sum"}:
            return x[:, idx[1]] + x[:, idx[2]]
        if name in {"albumin_globulin_ratio", "ast_alt_ratio"}:
            return x[:, idx[1]] / x[:, idx[2]].clamp_min(1.0)
        if name == "anion_gap_formula":
            return x[:, idx[1]] - x[:, idx[2]] - x[:, idx[3]]
        if name == "map_formula":
            return (x[:, idx[1]] + 2.0 * x[:, idx[2]]) / 3.0
        if name == "hematocrit_hemoglobin":
            return 3.0 * x[:, idx[1]]
        return None

    def _linear_coefficients(
        self,
        name: str,
        n_cols: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        coeffs: list[float] | None = None
        if name in {"bilirubin_sum", "protein_sum"}:
            coeffs = [1.0, -1.0, -1.0]
        elif name == "anion_gap_formula":
            coeffs = [1.0, -1.0, 1.0, 1.0]
        elif name == "map_formula":
            coeffs = [1.0, -1.0 / 3.0, -2.0 / 3.0]
        elif name == "hematocrit_hemoglobin":
            coeffs = [1.0, -3.0]
        if coeffs is None or len(coeffs) != n_cols:
            return None
        return torch.tensor(coeffs, device=device, dtype=dtype)

    def _project_ratio_bases(self, idx: list[int], x: torch.Tensor, impute_mask: torch.Tensor) -> torch.Tensor:
        child, numerator, denominator = idx[0], idx[1], idx[2]
        child_value = x[:, child].clamp_min(1e-6)
        num_update = impute_mask[:, numerator] & ~impute_mask[:, child]
        den_update = impute_mask[:, denominator] & ~impute_mask[:, child] & ~num_update
        numerator_value = child_value * x[:, denominator].clamp_min(1.0)
        denominator_value = x[:, numerator] / child_value
        x[:, numerator] = torch.where(num_update, numerator_value, x[:, numerator])
        x[:, denominator] = torch.where(den_update, denominator_value, x[:, denominator])
        return x

    def _torch_residual(self, name: str, columns: tuple[str, ...], x_orig: torch.Tensor) -> torch.Tensor | None:
        idx = [self.col_to_idx.get(c, -1) for c in columns]
        if any(i < 0 for i in idx):
            return None
        c = lambda pos: x_orig[:, idx[pos]]
        if name == "bilirubin_sum":
            return c(0) - c(1) - c(2)
        if name == "protein_sum":
            return c(0) - c(1) - c(2)
        if name == "albumin_globulin_ratio":
            return c(0) - c(1) / c(2).clamp_min(1.0)
        if name == "ast_alt_ratio":
            return c(0) - c(1) / c(2).clamp_min(1.0)
        if name == "anion_gap_formula":
            return c(0) - c(1) + c(2) + c(3)
        if name == "map_formula":
            return c(0) - (c(1) + 2.0 * c(2)) / 3.0
        if name == "hematocrit_hemoglobin":
            return c(0) - 3.0 * c(1)
        return None

    def _frame_residual(self, frame: pd.DataFrame, name: str, columns: tuple[str, ...]) -> pd.Series | None:
        if any(c not in frame for c in columns):
            return None
        data = {c: pd.to_numeric(frame[c], errors="coerce") for c in columns}
        if name in {"bilirubin_sum", "protein_sum"}:
            return data[columns[0]] - data[columns[1]] - data[columns[2]]
        if name in {"albumin_globulin_ratio", "ast_alt_ratio"}:
            return data[columns[0]] - data[columns[1]] / data[columns[2]].clip(lower=1.0)
        if name == "anion_gap_formula":
            return data[columns[0]] - data[columns[1]] + data[columns[2]] + data[columns[3]]
        if name == "map_formula":
            return data[columns[0]] - (data[columns[1]] + 2.0 * data[columns[2]]) / 3.0
        if name == "hematocrit_hemoglobin":
            return data[columns[0]] - 3.0 * data[columns[1]]
        return None


def _mask_to_numpy(mask: torch.Tensor | np.ndarray | None, n_rows: int, n_cols: int) -> np.ndarray | None:
    if mask is None or n_cols == 0:
        return None
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    if arr.shape != (n_rows, n_cols):
        return None
    return arr.astype(bool, copy=False)
