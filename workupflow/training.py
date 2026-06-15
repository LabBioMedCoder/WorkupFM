from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .constraints import ClinicalConstraintEngine
from .data import EHRImputationDataset, EHRPreprocessor, prepare_data
from .evaluation import evaluate_model
from .flow import LossWeights, batch_to_device, build_training_flow_batch, compute_flow_loss
from .masks import make_training_holdout_masks
from .model import WorkupFlowModel, WorkupFlowModelConfig


@dataclass
class TrainConfig:
    dataset: str
    run_name: str = "workupflow_run"
    output_dir: str = "runs"
    seed: int = 7
    epochs: int = 10
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.1
    n_prototypes: int = 6
    modulation: str = "film"
    gumbel_temperature: float = 0.7
    gumbel_temperature_start: float = 1.0
    point_blend_alpha: float = 0.65
    use_self_anchor: bool = True
    anchor_noise_scale: float = 0.12
    balance_prototypes: bool = True
    sinkhorn_iters: int = 3
    use_workup_prototypes: bool = True
    use_pme_metadata: bool = True
    use_prototype_modulation: bool = True
    holdout_rate: float = 0.2
    lambda_clinical: float = 0.05
    lambda_point: float = 0.7
    point_huber_mix: float = 0.5
    point_huber_delta: float = 1.0
    clinical_bound_weight: float = 1.0
    lambda_distribution: float = 0.005
    lambda_correlation: float = 0.005
    lambda_cat_ce: float = 1.0
    lambda_cat_cls: float = 1.5
    cat_class_weight_mode: str = "effective"
    cat_focal_gamma: float = 1.0
    lambda_workup_usage: float = 0.1
    lambda_workup_entropy: float = 2.0
    checkpoint_score_mode: str = "balanced_metric"
    device: str = "auto"
    max_batches: int | None = None
    max_valid_batches: int | None = None
    eval_nfe: int = 30
    eval_max_rows: int | None = None
    log_every: int = 20
    quiet: bool = False


def train_run(config: TrainConfig, root: Path | None = None, evaluate_after: bool = True) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parents[1]
    set_seed(config.seed)
    run_dir = (root / config.output_dir / config.run_name).resolve()
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg, pre, splits = prepare_data(config.dataset, root=root, seed=config.seed)
    pre.save(run_dir / "preprocessor.json")

    device = resolve_device(config.device)
    model_cfg = WorkupFlowModelConfig(
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        dropout=config.dropout,
        n_prototypes=config.n_prototypes,
        modulation=config.modulation,
        gumbel_temperature=config.gumbel_temperature,
        point_blend_alpha=config.point_blend_alpha,
        use_self_anchor=config.use_self_anchor,
        anchor_noise_scale=config.anchor_noise_scale,
        balance_prototypes=config.balance_prototypes,
        sinkhorn_iters=config.sinkhorn_iters,
        use_workup_prototypes=config.use_workup_prototypes,
        use_pme_metadata=config.use_pme_metadata,
        use_prototype_modulation=config.use_prototype_modulation,
    )
    model = WorkupFlowModel(cfg, splits["train"].action_features.shape[1], model_cfg).to(device)
    constraint_engine = ClinicalConstraintEngine(cfg, pre, splits["train"].frame)
    weights = LossWeights(
        lambda_clinical=config.lambda_clinical,
        lambda_point=config.lambda_point,
        point_huber_mix=config.point_huber_mix,
        point_huber_delta=config.point_huber_delta,
        clinical_bound_weight=config.clinical_bound_weight,
        lambda_distribution=config.lambda_distribution,
        lambda_correlation=config.lambda_correlation,
        lambda_cat_ce=config.lambda_cat_ce,
        lambda_cat_cls=config.lambda_cat_cls,
        cat_focal_gamma=config.cat_focal_gamma,
        cat_class_weights=build_cat_class_weights(splits["train"], config.cat_class_weight_mode),
        lambda_workup_usage=config.lambda_workup_usage,
        lambda_workup_entropy=config.lambda_workup_entropy,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    train_loader = DataLoader(EHRImputationDataset(splits["train"]), batch_size=config.batch_size, shuffle=True)
    valid_loader = DataLoader(EHRImputationDataset(splits["valid"]), batch_size=config.batch_size, shuffle=False)
    if not config.quiet:
        print(
            "[WorkupFlow] "
            f"run={run_dir} dataset={cfg.name} device={device} "
            f"train_rows={len(splits['train'].frame)} valid_rows={len(splits['valid'].frame)} "
            f"test_rows={len(splits['test'].frame)} epochs={config.epochs} batch_size={config.batch_size}",
            flush=True,
        )

    run_payload = {
        "train_config": asdict(config),
        "dataset": cfg.name,
        "project_root": str(root.resolve()),
        "model_config": asdict(model_cfg),
        "feature_spec": asdict(cfg.spec),
        "panels": cfg.panels,
        "aliases": cfg.aliases,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    best_score = float("inf")
    best_valid_loss = float("inf")
    best_epoch = 0
    events_path = run_dir / "events.jsonl"
    if events_path.exists():
        events_path.unlink()
    for epoch in range(1, config.epochs + 1):
        epoch_start = time.time()
        _set_epoch_temperature(model, config, epoch)
        train_logs = _run_epoch(
            model,
            train_loader,
            optimizer,
            cfg,
            pre,
            constraint_engine,
            weights,
            device,
            holdout_rate=config.holdout_rate,
            max_batches=config.max_batches,
            training=True,
            epoch=epoch,
            phase="train",
            log_every=0 if config.quiet else config.log_every,
        )
        valid_logs = _run_epoch(
            model,
            valid_loader,
            None,
            cfg,
            pre,
            constraint_engine,
            weights,
            device,
            holdout_rate=config.holdout_rate,
            max_batches=config.max_valid_batches,
            training=False,
            epoch=epoch,
            phase="valid",
            log_every=0 if config.quiet else config.log_every,
        )
        checkpoint_score = _checkpoint_score(valid_logs, cfg.name, config.checkpoint_score_mode)
        event = {
            "epoch": epoch,
            "train": train_logs,
            "valid": valid_logs,
            "checkpoint_score": checkpoint_score,
            "checkpoint_score_mode": config.checkpoint_score_mode,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        state = {
            "model_state": model.state_dict(),
            "model_config": asdict(model_cfg),
            "train_config": asdict(config),
            "epoch": epoch,
            "valid_loss": valid_logs["loss"],
            "checkpoint_score": checkpoint_score,
            "checkpoint_score_mode": config.checkpoint_score_mode,
            "action_dim": splits["train"].action_features.shape[1],
        }
        torch.save(state, run_dir / "checkpoints" / "last.pt")
        improved = False
        if checkpoint_score < best_score:
            best_score = checkpoint_score
            best_valid_loss = valid_logs["loss"]
            best_epoch = epoch
            torch.save(state, run_dir / "checkpoints" / "best.pt")
            improved = True
        if not config.quiet:
            print(
                "[WorkupFlow] "
                f"epoch {epoch}/{config.epochs} "
                f"train({_format_logs(train_logs)}) "
                f"valid({_format_logs(valid_logs)}) "
                f"score={checkpoint_score:.4f} "
                f"best={best_score:.4f}@{best_epoch} "
                f"elapsed={time.time() - epoch_start:.1f}s"
                f"{' *' if improved else ''}",
                flush=True,
            )

    report = None
    if evaluate_after:
        if not config.quiet:
            print(f"[WorkupFlow] evaluating best checkpoint with nfe={config.eval_nfe}", flush=True)
        best = torch.load(run_dir / "checkpoints" / "best.pt", map_location=device)
        model.load_state_dict(best["model_state"])
        report = evaluate_model(
            model,
            splits["test"],
            splits["train"],
            cfg,
            pre,
            constraint_engine,
            run_dir,
            split_name="test",
            batch_size=config.batch_size,
            device=device,
            nfe=config.eval_nfe,
            max_rows=config.eval_max_rows,
            calibration_split=splits["valid"],
        )
    if not config.quiet:
        print(f"[WorkupFlow] finished run={run_dir} best_score={best_score:.4f}@{best_epoch}", flush=True)
    return {
        "run_dir": str(run_dir),
        "best_valid_loss": best_valid_loss,
        "best_checkpoint_score": best_score,
        "best_epoch": best_epoch,
        "report": report,
    }


def load_trained_model(run_dir: Path, checkpoint: str = "best") -> tuple[WorkupFlowModel, Any, EHRPreprocessor, dict[str, Any]]:
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    dataset = run_config["dataset"]
    from .config import load_dataset_config

    root = Path(run_config.get("project_root", run_dir.parents[1]))
    if not (root / "configs").exists():
        cwd = Path.cwd()
        root = cwd if (cwd / "configs").exists() else run_dir.parents[1]
    cfg = load_dataset_config(dataset, root=root)
    pre = EHRPreprocessor.load(cfg, run_dir / "preprocessor.json")
    ckpt = torch.load(run_dir / "checkpoints" / f"{checkpoint}.pt", map_location="cpu")
    raw_model_cfg = dict(ckpt["model_config"])
    if "point_blend_alpha" not in raw_model_cfg:
        raw_model_cfg["point_blend_alpha"] = 1.0
    raw_model_cfg.setdefault("use_self_anchor", False)
    raw_model_cfg.setdefault("anchor_noise_scale", 0.0)
    raw_model_cfg.setdefault("balance_prototypes", True)
    raw_model_cfg.setdefault("sinkhorn_iters", 3)
    raw_model_cfg.setdefault("use_workup_prototypes", True)
    raw_model_cfg.setdefault("use_pme_metadata", True)
    raw_model_cfg.setdefault("use_prototype_modulation", True)
    model_cfg = WorkupFlowModelConfig(**raw_model_cfg)
    model = WorkupFlowModel(cfg, int(ckpt["action_dim"]), model_cfg)
    model.load_state_dict(ckpt["model_state"], strict=False)
    return model, cfg, pre, run_config


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cat_class_weights(split: Any, mode: str = "none") -> torch.Tensor | None:
    mode = str(mode or "none").lower()
    if mode in {"none", "off", "false", "0"} or split.x_cat.shape[1] == 0:
        return None
    weights = []
    for idx in range(split.x_cat.shape[1]):
        rows = split.cat_mask[:, idx]
        if not bool(rows.any()):
            weights.append(torch.tensor([1.0, 1.0], dtype=torch.float32))
            continue
        labels = split.x_cat[rows, idx].clamp(0, 1)
        counts = torch.stack([(labels == 0).sum(), (labels == 1).sum()]).float().clamp_min(1.0)
        if mode == "effective":
            beta = 0.999
            effective_num = (1.0 - torch.pow(torch.tensor(beta), counts)) / (1.0 - beta)
            class_weight = 1.0 / effective_num.clamp_min(1e-6)
        else:
            total = counts.sum()
            class_weight = total / (2.0 * counts)
        class_weight = class_weight / class_weight.mean().clamp_min(1e-6)
        weights.append(class_weight.float())
    return torch.stack(weights, dim=0)


def _checkpoint_score(logs: dict[str, float], dataset: str, mode: str = "balanced_metric") -> float:
    if str(mode or "loss").lower() in {"loss", "valid_loss"}:
        return _finite_metric(logs, "loss", 1e9)
    cont = _finite_metric(logs, "cont")
    point = _finite_metric(logs, "point")
    cat = _finite_metric(logs, "cat_ce") + _finite_metric(logs, "cat_cls")
    clinical = _finite_metric(logs, "clinical")
    distribution = _finite_metric(logs, "distribution")
    correlation = _finite_metric(logs, "correlation")
    if dataset == "aki_structural":
        return (
            1.3 * cont
            + 0.2 * point
            + 2.2 * cat
            + 0.08 * clinical
            + 0.05 * distribution
            + 0.05 * correlation
        )
    return 1.4 * cont + 0.25 * point + 0.08 * clinical + 0.05 * distribution + 0.05 * correlation


def _finite_metric(logs: dict[str, float], key: str, default: float = 0.0) -> float:
    value = float(logs.get(key, default))
    return value if np.isfinite(value) else default


def _run_epoch(
    model: WorkupFlowModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    cfg: Any,
    pre: EHRPreprocessor,
    constraint_engine: ClinicalConstraintEngine,
    weights: LossWeights,
    device: torch.device,
    holdout_rate: float,
    max_batches: int | None,
    training: bool,
    epoch: int = 0,
    phase: str = "train",
    log_every: int = 0,
) -> dict[str, float]:
    model.train(training)
    logs: dict[str, list[float]] = {}
    total_batches = len(loader)
    if max_batches is not None and max_batches > 0:
        total_batches = min(total_batches, max_batches)
    for batch_idx, batch in enumerate(loader, start=1):
        if max_batches is not None and max_batches > 0 and batch_idx > max_batches:
            break
        batch = batch_to_device(batch, device)
        cont_holdout, cat_holdout = make_training_holdout_masks(
            batch["cont_mask"],
            batch["cat_mask"],
            cfg,
            pre.target_panel_indices,
            holdout_rate=holdout_rate,
            policy="mixed",
        )
        model_batch, targets = build_training_flow_batch(batch, cont_holdout, cat_holdout)
        with torch.set_grad_enabled(training):
            loss, batch_logs = compute_flow_loss(model, model_batch, targets, constraint_engine, weights)
            if training and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        for key, value in batch_logs.items():
            logs.setdefault(key, []).append(float(value))
        if log_every and (batch_idx % log_every == 0 or batch_idx == total_batches):
            running = {key: float(np.mean(values)) for key, values in logs.items()}
            print(
                "[WorkupFlow] "
                f"epoch {epoch} {phase} batch {batch_idx}/{total_batches} "
                f"{_format_logs(running)}",
                flush=True,
            )
    return {key: float(np.mean(values)) for key, values in logs.items()} if logs else {"loss": float("nan")}


def _format_logs(logs: dict[str, float]) -> str:
    keys = ["loss", "cont", "point", "cat_flow", "cat_ce", "cat_cls", "clinical", "distribution", "correlation"]
    parts = []
    for key in keys:
        value = logs.get(key)
        if value is not None and np.isfinite(value):
            parts.append(f"{key}={value:.4f}")
    if not parts and "loss" in logs:
        parts.append(f"loss={logs['loss']:.4f}")
    return " ".join(parts)


def _set_epoch_temperature(model: WorkupFlowModel, config: TrainConfig, epoch: int) -> None:
    if config.epochs <= 1:
        model.cwpl.temperature = float(config.gumbel_temperature)
        return
    progress = float(epoch - 1) / float(max(config.epochs - 1, 1))
    start = float(config.gumbel_temperature_start)
    end = float(config.gumbel_temperature)
    model.cwpl.temperature = start + progress * (end - start)
