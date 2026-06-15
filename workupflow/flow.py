from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .config import DatasetConfig
from .constraints import ClinicalConstraintEngine
from .model import STATUS_HELDOUT, STATUS_MEASURED, STATUS_NATIVE_MISSING, WorkupFlowModel


@dataclass
class LossWeights:
    lambda_clinical: float = 0.05
    lambda_point: float = 0.4
    point_huber_mix: float = 0.5
    point_huber_delta: float = 1.0
    clinical_bound_weight: float = 0.5
    lambda_distribution: float = 0.03
    lambda_correlation: float = 0.02
    lambda_workup_rec: float = 0.1
    lambda_workup_usage: float = 0.1
    lambda_workup_entropy: float = 2.0
    lambda_workup_diversity: float = 0.01
    lambda_mixture: float = 0.05
    lambda_cat_ce: float = 0.5
    lambda_cat_cls: float = 0.7
    cat_focal_gamma: float = 0.0
    cat_class_weights: torch.Tensor | None = None


def build_training_flow_batch(
    batch: dict[str, torch.Tensor],
    cont_holdout: torch.Tensor,
    cat_holdout: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    device = batch["x_cont"].device
    bsz = batch["x_cont"].shape[0]
    t = torch.rand(bsz, device=device).clamp(1e-4, 1.0 - 1e-4)
    x1 = batch["x_cont"]
    x0 = torch.randn_like(x1)
    x_t = torch.where(cont_holdout, (1.0 - t[:, None]) * x0 + t[:, None] * x1, x1)
    x_t = torch.where(batch["cont_mask"] | cont_holdout, x_t, torch.zeros_like(x_t))
    cont_target_v = x1 - x0

    y_cat_t, cat_target_v, y1 = _build_cat_path(batch["x_cat"], batch["cat_mask"], cat_holdout, t)
    status_cont = torch.full_like(batch["x_cont"], STATUS_MEASURED, dtype=torch.long)
    status_cont = torch.where(batch["cont_mask"], status_cont, torch.full_like(status_cont, STATUS_NATIVE_MISSING))
    status_cont = torch.where(cont_holdout, torch.full_like(status_cont, STATUS_HELDOUT), status_cont)
    status_cat = torch.full_like(batch["x_cat"], STATUS_MEASURED, dtype=torch.long)
    status_cat = torch.where(batch["cat_mask"], status_cat, torch.full_like(status_cat, STATUS_NATIVE_MISSING))
    status_cat = torch.where(cat_holdout, torch.full_like(status_cat, STATUS_HELDOUT), status_cat)

    model_batch = {
        **batch,
        "x_cont_t": x_t,
        "y_cat_t": y_cat_t,
        "status_cont": status_cont,
        "status_cat": status_cat,
    }
    targets = {
        "t": t,
        "cont_v": cont_target_v,
        "cat_v": cat_target_v,
        "cat_y1": y1,
        "cont_holdout": cont_holdout,
        "cat_holdout": cat_holdout,
    }
    return model_batch, targets


def compute_flow_loss(
    model: WorkupFlowModel,
    model_batch: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    constraint_engine: ClinicalConstraintEngine | None,
    weights: LossWeights,
) -> tuple[torch.Tensor, dict[str, float]]:
    anchor_out = None
    if getattr(model.model_config, "use_self_anchor", False):
        model_batch, targets, anchor_out = _apply_self_anchored_training_path(model, model_batch, targets)
    out = model(model_batch, targets["t"])
    cont_loss = masked_mse(out["cont_v"], targets["cont_v"], targets["cont_holdout"])
    point_pred = anchor_out["point_cont"] if anchor_out is not None else out["point_cont"]
    point_mse = masked_mse(point_pred, model_batch["x_cont"], targets["cont_holdout"])
    point_huber = masked_huber(point_pred, model_batch["x_cont"], targets["cont_holdout"], weights.point_huber_delta)
    mix = float(weights.point_huber_mix)
    point_loss = (1.0 - mix) * point_mse + mix * point_huber
    cat_flow = masked_mse(out["cat_v"], targets["cat_v"], targets["cat_holdout"].unsqueeze(-1).expand_as(out["cat_v"]))
    cat_ce = model_batch["x_cont_t"].sum() * 0.0
    cat_cls = model_batch["x_cont_t"].sum() * 0.0
    if out["cat_v"].numel() and targets["cat_holdout"].any():
        endpoint = simplex_project(model_batch["y_cat_t"] + (1.0 - targets["t"][:, None, None]) * out["cat_v"])
        labels = targets["cat_y1"].argmax(dim=-1)
        logp = torch.log(endpoint.clamp_min(1e-8))
        cat_ce = masked_categorical_nll(
            logp,
            labels,
            targets["cat_holdout"],
            weights.cat_class_weights,
            weights.cat_focal_gamma,
        )
        cat_cls = masked_categorical_nll(
            F.log_softmax(out["cat_logits"], dim=-1),
            labels,
            targets["cat_holdout"],
            weights.cat_class_weights,
            weights.cat_focal_gamma,
        )
        if anchor_out is not None:
            anchor_cls = masked_categorical_nll(
                F.log_softmax(anchor_out["cat_logits"], dim=-1),
                labels,
                targets["cat_holdout"],
                weights.cat_class_weights,
                weights.cat_focal_gamma,
            )
            cat_cls = 0.5 * (cat_cls + anchor_cls)
    endpoint_cont = model_batch["x_cont_t"] + (1.0 - targets["t"][:, None]) * out["cont_v"]
    endpoint_cont = torch.where(targets["cont_holdout"], endpoint_cont, model_batch["x_cont"])
    distribution = feature_moment_loss(endpoint_cont, model_batch["x_cont"], targets["cont_holdout"])
    correlation = correlation_loss(endpoint_cont, model_batch["x_cont"])
    clinical = (
        constraint_engine.endpoint_loss(endpoint_cont, bound_weight=weights.clinical_bound_weight)
        if constraint_engine is not None
        else endpoint_cont.sum() * 0.0
    )
    aux = out["aux_losses"]
    total = cont_loss + weights.lambda_point * point_loss
    total = total + cat_flow + weights.lambda_cat_ce * cat_ce + weights.lambda_cat_cls * cat_cls
    total = total + weights.lambda_clinical * clinical
    total = total + weights.lambda_distribution * distribution
    total = total + weights.lambda_correlation * correlation
    total = total + weights.lambda_workup_rec * aux.get("workup_rec", total.new_tensor(0.0))
    total = total + weights.lambda_workup_usage * aux.get("workup_usage", total.new_tensor(0.0))
    total = total + weights.lambda_workup_entropy * aux.get("workup_entropy", total.new_tensor(0.0))
    total = total + weights.lambda_workup_diversity * aux.get("workup_diversity", total.new_tensor(0.0))
    total = total + weights.lambda_mixture * aux.get("mixture_load_balance", total.new_tensor(0.0))
    total = total + weights.lambda_mixture * aux.get("mixture_entropy", total.new_tensor(0.0))
    logs = {
        "loss": float(total.detach().cpu()),
        "cont": float(cont_loss.detach().cpu()),
        "point": float(point_loss.detach().cpu()),
        "point_mse": float(point_mse.detach().cpu()),
        "point_huber": float(point_huber.detach().cpu()),
        "cat_flow": float(cat_flow.detach().cpu()),
        "cat_ce": float(cat_ce.detach().cpu()),
        "cat_cls": float(cat_cls.detach().cpu()),
        "clinical": float(clinical.detach().cpu()),
        "distribution": float(distribution.detach().cpu()),
        "correlation": float(correlation.detach().cpu()),
    }
    for key, value in aux.items():
        logs[key] = float(value.detach().cpu())
    return total, logs


def _apply_self_anchored_training_path(
    model: WorkupFlowModel,
    model_batch: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    t0 = torch.zeros_like(targets["t"])
    cont_context = torch.where(
        model_batch["cont_mask"] & ~targets["cont_holdout"],
        model_batch["x_cont"],
        torch.zeros_like(model_batch["x_cont"]),
    )
    cat_observed = model_batch["cat_mask"] & ~targets["cat_holdout"]
    cat_context = _observed_or_uniform_cat(model_batch["x_cat"], cat_observed)
    anchor_batch = {
        **model_batch,
        "x_cont_t": cont_context,
        "y_cat_t": cat_context,
    }
    anchor_out = model(anchor_batch, t0)
    noise_scale = float(getattr(model.model_config, "anchor_noise_scale", 0.0))
    if model_batch["x_cont"].numel():
        x0 = anchor_out["point_cont"].detach()
        if noise_scale > 0.0:
            x0 = x0 + noise_scale * torch.randn_like(x0)
        x1 = model_batch["x_cont"]
        t = targets["t"]
        x_t = torch.where(targets["cont_holdout"], (1.0 - t[:, None]) * x0 + t[:, None] * x1, x1)
        x_t = torch.where(model_batch["cont_mask"] | targets["cont_holdout"], x_t, torch.zeros_like(x_t))
        targets = {**targets, "cont_v": x1 - x0}
    else:
        x_t = model_batch["x_cont_t"]
    if model_batch["x_cat"].shape[1]:
        y0 = torch.softmax(anchor_out["cat_logits"].detach(), dim=-1)
        y_t, cat_target_v, y1 = _build_cat_path_from_start(
            model_batch["x_cat"],
            model_batch["cat_mask"],
            targets["cat_holdout"],
            targets["t"],
            y0,
        )
        targets = {**targets, "cat_v": cat_target_v, "cat_y1": y1}
    else:
        y_t = model_batch["y_cat_t"]
    model_batch = {**model_batch, "x_cont_t": x_t, "y_cat_t": y_t}
    return model_batch, targets, anchor_out


@torch.no_grad()
def sample_imputations(
    model: WorkupFlowModel,
    batch: dict[str, torch.Tensor],
    cont_artificial: torch.Tensor,
    cat_artificial: torch.Tensor,
    constraint_engine: ClinicalConstraintEngine | None,
    nfe: int = 30,
    solver: str = "heun",
) -> dict[str, torch.Tensor]:
    model.eval()
    cont_observed = batch["cont_mask"] & ~cont_artificial
    cat_observed = batch["cat_mask"] & ~cat_artificial
    cont_impute = ~cont_observed
    cat_impute = ~cat_observed
    x = torch.where(cont_observed, batch["x_cont"], torch.randn_like(batch["x_cont"]))
    y = _observed_or_uniform_cat(batch["x_cat"], cat_observed)
    status_cont = torch.full_like(batch["x_cont"], STATUS_MEASURED, dtype=torch.long)
    status_cont = torch.where(batch["cont_mask"], status_cont, torch.full_like(status_cont, STATUS_NATIVE_MISSING))
    status_cont = torch.where(cont_artificial, torch.full_like(status_cont, STATUS_HELDOUT), status_cont)
    status_cat = torch.full_like(batch["x_cat"], STATUS_MEASURED, dtype=torch.long)
    status_cat = torch.where(batch["cat_mask"], status_cat, torch.full_like(status_cat, STATUS_NATIVE_MISSING))
    status_cat = torch.where(cat_artificial, torch.full_like(status_cat, STATUS_HELDOUT), status_cat)
    anchor_x = None
    anchor_y = None
    prototype_probs = None
    if hasattr(model, "infer_prototypes"):
        prototype_probs, _, _, _ = model.infer_prototypes(batch["action_features"])
    if getattr(model.model_config, "use_self_anchor", False):
        context_x = torch.where(cont_observed, batch["x_cont"], torch.zeros_like(batch["x_cont"]))
        context_y = _observed_or_uniform_cat(batch["x_cat"], cat_observed)
        t0 = torch.zeros((x.shape[0],), device=x.device, dtype=x.dtype)
        point_cont, cat_logits = _point_heads(model, batch, context_x, context_y, status_cont, status_cat, t0)
        noise_scale = float(getattr(model.model_config, "anchor_noise_scale", 0.0))
        if x.shape[1]:
            anchor_x = point_cont
            start_x = point_cont
            if noise_scale > 0.0:
                start_x = start_x + noise_scale * torch.randn_like(start_x)
            x = torch.where(cont_impute, start_x, batch["x_cont"])
        if y.numel():
            anchor_y = torch.softmax(cat_logits, dim=-1)
            y = torch.where(cat_impute.unsqueeze(-1), anchor_y, y)

    dt = 1.0 / max(nfe, 1)
    for step in range(nfe):
        t = torch.full((x.shape[0],), step * dt, device=x.device, dtype=x.dtype)
        v1c, v1y = _velocity(model, batch, x, y, status_cont, status_cat, t)
        if solver == "heun" and step < nfe - 1:
            x_e = torch.where(cont_impute, x + dt * v1c, batch["x_cont"])
            y_e = simplex_project(torch.where(cat_impute.unsqueeze(-1), y + dt * v1y, y))
            t2 = torch.full((x.shape[0],), (step + 1) * dt, device=x.device, dtype=x.dtype)
            v2c, v2y = _velocity(model, batch, x_e, y_e, status_cont, status_cat, t2)
            x = torch.where(cont_impute, x + 0.5 * dt * (v1c + v2c), batch["x_cont"])
            y = simplex_project(torch.where(cat_impute.unsqueeze(-1), y + 0.5 * dt * (v1y + v2y), y))
        else:
            x = torch.where(cont_impute, x + dt * v1c, batch["x_cont"])
            y = simplex_project(torch.where(cat_impute.unsqueeze(-1), y + dt * v1y, y))
        x = torch.where(cont_observed, batch["x_cont"], x)
        y = torch.where(cat_observed.unsqueeze(-1), _one_hot_cat(batch["x_cat"], y.shape[-1]), y)
        if constraint_engine is not None and (x.shape[1] or y.numel()):
            x, y = constraint_engine.project_joint(
                x,
                y,
                batch["x_cont"],
                cont_observed,
                cont_impute,
                batch["x_cat"],
                cat_observed,
                cat_impute,
            )
    alpha = float(getattr(model.model_config, "point_blend_alpha", 1.0))
    if alpha < 1.0 and (x.shape[1] or y.numel()):
        t_final = torch.ones((x.shape[0],), device=x.device, dtype=x.dtype)
        point_cont, cat_logits = _point_heads(model, batch, x, y, status_cont, status_cat, t_final)
        if x.shape[1]:
            blended_x = alpha * x + (1.0 - alpha) * point_cont
            x = torch.where(cont_impute, blended_x, batch["x_cont"])
        if y.numel():
            cls_probs = torch.softmax(cat_logits, dim=-1)
            blended_y = simplex_project(alpha * y + (1.0 - alpha) * cls_probs)
            y = torch.where(cat_impute.unsqueeze(-1), blended_y, y)
            y = torch.where(cat_observed.unsqueeze(-1), _one_hot_cat(batch["x_cat"], y.shape[-1]), y)
        if constraint_engine is not None:
            x, y = constraint_engine.project_joint(
                x,
                y,
                batch["x_cont"],
                cont_observed,
                cont_impute,
                batch["x_cat"],
                cat_observed,
                cat_impute,
            )
    return {
        "x_cont": x,
        "y_cat": y,
        "anchor_cont": anchor_x,
        "anchor_y": anchor_y,
        "prototype_probs": prototype_probs,
        "cat_labels": y.argmax(dim=-1) if y.numel() else batch["x_cat"],
        "cont_impute_mask": cont_impute,
        "cat_impute_mask": cat_impute,
    }


def batch_to_device(batch: dict[str, torch.Tensor], device: torch.device | str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.numel() == 0 or not mask.any():
        return pred.sum() * 0.0
    return (((pred - target) ** 2) * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    if pred.numel() == 0 or not mask.any():
        return pred.sum() * 0.0
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=max(float(beta), 1e-6))
    return (loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def masked_categorical_nll(
    log_probs: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    if log_probs.numel() == 0 or not mask.any():
        return log_probs.sum() * 0.0
    labels = labels.clamp_min(0)
    true_logp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    loss = -true_logp
    weights = torch.ones_like(loss)
    if class_weights is not None and class_weights.numel():
        cat_weights = class_weights.to(device=log_probs.device, dtype=log_probs.dtype)
        if cat_weights.shape[0] == labels.shape[1] and cat_weights.shape[1] >= log_probs.shape[-1]:
            feature_idx = torch.arange(labels.shape[1], device=labels.device).unsqueeze(0).expand_as(labels)
            weights = cat_weights[feature_idx, labels]
            loss = loss * weights
    gamma = float(focal_gamma)
    if gamma > 0.0:
        prob = true_logp.exp().clamp(1e-6, 1.0 - 1e-6)
        loss = loss * ((1.0 - prob) ** gamma)
    weighted_mask = mask.float() * weights
    return (loss * mask.float()).sum() / weighted_mask.sum().clamp_min(1.0)


def feature_moment_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.numel() == 0 or not mask.any():
        return pred.sum() * 0.0
    losses = []
    for idx in range(pred.shape[1]):
        rows = mask[:, idx]
        if int(rows.sum()) < 2:
            continue
        p = pred[rows, idx]
        y = target[rows, idx]
        losses.append((p.mean() - y.mean()) ** 2)
        losses.append((p.std(unbiased=False) - y.std(unbiased=False)) ** 2)
    return torch.stack(losses).mean() if losses else pred.sum() * 0.0


def correlation_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[0] < 3 or pred.shape[1] < 2:
        return pred.sum() * 0.0
    pred_corr = _corrcoef(pred)
    target_corr = _corrcoef(target)
    mask = ~torch.eye(pred_corr.shape[0], device=pred_corr.device, dtype=torch.bool)
    return torch.mean(torch.abs(pred_corr[mask] - target_corr[mask]))


def _corrcoef(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    x = x / x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return torch.matmul(x.T, x) / max(x.shape[0] - 1, 1)


def simplex_project(y: torch.Tensor) -> torch.Tensor:
    if y.numel() == 0:
        return y
    y = y.clamp_min(1e-6)
    return y / y.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _velocity(
    model: WorkupFlowModel,
    batch: dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    status_cont: torch.Tensor,
    status_cat: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    model_batch = {
        **batch,
        "x_cont_t": x,
        "y_cat_t": y,
        "status_cont": status_cont,
        "status_cat": status_cat,
    }
    out = model(model_batch, t)
    return out["cont_v"], out["cat_v"]


def _point_heads(
    model: WorkupFlowModel,
    batch: dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    status_cont: torch.Tensor,
    status_cat: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    model_batch = {
        **batch,
        "x_cont_t": x,
        "y_cat_t": y,
        "status_cont": status_cont,
        "status_cat": status_cat,
    }
    out = model(model_batch, t)
    return out["point_cont"], out["cat_logits"]


def _build_cat_path(
    labels: torch.Tensor,
    native_mask: torch.Tensor,
    holdout: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if labels.shape[1] == 0:
        empty = labels.new_zeros((labels.shape[0], 0, 2), dtype=torch.float32)
        return empty, empty, empty
    y1 = _one_hot_cat(labels, 2)
    noise_logits = torch.randn_like(y1)
    y0 = torch.softmax(noise_logits, dim=-1)
    y_t = torch.where(holdout.unsqueeze(-1), (1.0 - t[:, None, None]) * y0 + t[:, None, None] * y1, y1)
    uniform = torch.full_like(y_t, 0.5)
    y_t = torch.where(native_mask.unsqueeze(-1) | holdout.unsqueeze(-1), y_t, uniform)
    return simplex_project(y_t), y1 - y0, y1


def _build_cat_path_from_start(
    labels: torch.Tensor,
    native_mask: torch.Tensor,
    holdout: torch.Tensor,
    t: torch.Tensor,
    y0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if labels.shape[1] == 0:
        empty = labels.new_zeros((labels.shape[0], 0, 2), dtype=torch.float32)
        return empty, empty, empty
    y1 = _one_hot_cat(labels, y0.shape[-1])
    y0 = simplex_project(y0)
    y_t = torch.where(holdout.unsqueeze(-1), (1.0 - t[:, None, None]) * y0 + t[:, None, None] * y1, y1)
    uniform = torch.full_like(y_t, 1.0 / float(y_t.shape[-1]))
    y_t = torch.where(native_mask.unsqueeze(-1) | holdout.unsqueeze(-1), y_t, uniform)
    return simplex_project(y_t), y1 - y0, y1


def _observed_or_uniform_cat(labels: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    if labels.shape[1] == 0:
        return labels.new_zeros((labels.shape[0], 0, 2), dtype=torch.float32)
    y = _one_hot_cat(labels, 2)
    uniform = torch.full_like(y, 0.5)
    return torch.where(observed.unsqueeze(-1), y, uniform)


def _one_hot_cat(labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    if labels.shape[1] == 0:
        return labels.new_zeros((labels.shape[0], 0, n_classes), dtype=torch.float32)
    return F.one_hot(labels.clamp_min(0), num_classes=n_classes).float()
