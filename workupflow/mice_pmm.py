from __future__ import annotations

import numpy as np
from sklearn.linear_model import BayesianRidge


class MICEPMMImputer:
    """Lightweight chained-equations imputer with predictive mean matching donors."""

    def __init__(self, max_iter: int = 20, n_neighbors: int = 5, random_state: int | None = None):
        self.max_iter = int(max_iter)
        self.n_neighbors = int(n_neighbors)
        self.random_state = random_state

    def fit(self, x: np.ndarray) -> "MICEPMMImputer":
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("MICEPMMImputer expects a 2D array.")
        self.train_ = x.copy()
        self.n_features_in_ = int(x.shape[1])
        self.initial_values_ = _column_initial_values(x)
        self.train_filled_ = _fill_with_values(x, self.initial_values_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "train_"):
            raise RuntimeError("MICEPMMImputer must be fitted before transform().")
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected shape (n, {self.n_features_in_}), got {x.shape}.")
        missing = np.isnan(x)
        filled = _fill_with_values(x, self.initial_values_)
        if not missing.any():
            return filled
        rng = np.random.default_rng(self.random_state)
        order = [idx for idx in range(self.n_features_in_) if missing[:, idx].any()]
        for _ in range(max(self.max_iter, 1)):
            for col_idx in order:
                rows = missing[:, col_idx]
                if not rows.any():
                    continue
                donor_values = self.train_[:, col_idx]
                donor_mask = np.isfinite(donor_values)
                if not donor_mask.any():
                    filled[rows, col_idx] = self.initial_values_[col_idx]
                    continue
                if self.n_features_in_ == 1:
                    sampled = rng.choice(donor_values[donor_mask], size=int(rows.sum()), replace=True)
                    filled[rows, col_idx] = sampled
                    continue
                pred_cols = [idx for idx in range(self.n_features_in_) if idx != col_idx]
                x_train = self.train_filled_[donor_mask][:, pred_cols]
                y_train = donor_values[donor_mask]
                x_missing = filled[rows][:, pred_cols]
                try:
                    model = BayesianRidge()
                    model.fit(x_train, y_train)
                    donor_pred = model.predict(x_train)
                    missing_pred = model.predict(x_missing)
                except Exception:
                    sampled = rng.choice(y_train, size=int(rows.sum()), replace=True)
                    filled[rows, col_idx] = sampled
                    continue
                filled[rows, col_idx] = _sample_pmm_donors(
                    donor_pred,
                    y_train,
                    missing_pred,
                    n_neighbors=self.n_neighbors,
                    rng=rng,
                )
        filled[~missing] = x[~missing]
        return filled

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def _sample_pmm_donors(
    donor_pred: np.ndarray,
    donor_values: np.ndarray,
    missing_pred: np.ndarray,
    n_neighbors: int,
    rng: np.random.Generator,
) -> np.ndarray:
    donor_pred = np.asarray(donor_pred, dtype=float)
    donor_values = np.asarray(donor_values, dtype=float)
    missing_pred = np.asarray(missing_pred, dtype=float)
    k = max(1, min(int(n_neighbors), donor_values.shape[0]))
    out = np.empty(missing_pred.shape[0], dtype=float)
    for row_idx, pred in enumerate(missing_pred):
        distances = np.abs(donor_pred - pred)
        nearest = np.argpartition(distances, kth=k - 1)[:k]
        donor_idx = int(rng.choice(nearest))
        out[row_idx] = donor_values[donor_idx]
    return out


def _column_initial_values(x: np.ndarray) -> np.ndarray:
    values = np.empty(x.shape[1], dtype=float)
    for idx in range(x.shape[1]):
        col = x[:, idx]
        finite = col[np.isfinite(col)]
        values[idx] = float(np.median(finite)) if finite.size else 0.0
    return values


def _fill_with_values(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    filled = np.asarray(x, dtype=float).copy()
    rows, cols = np.where(~np.isfinite(filled))
    if rows.size:
        filled[rows, cols] = values[cols]
    return filled
