from __future__ import annotations

import torch

from .config import DatasetConfig


def make_training_holdout_masks(
    cont_mask: torch.Tensor,
    cat_mask: torch.Tensor,
    config: DatasetConfig,
    panel_indices: list[int],
    holdout_rate: float = 0.2,
    policy: str = "mixed",
) -> tuple[torch.Tensor, torch.Tensor]:
    device = cont_mask.device
    bsz = cont_mask.shape[0]
    cont_holdout = torch.zeros_like(cont_mask)
    cat_holdout = torch.zeros_like(cat_mask)
    total_targets = cont_mask.shape[1] + cat_mask.shape[1]
    if total_targets == 0:
        return cont_holdout, cat_holdout

    target_mask = torch.cat([cont_mask, cat_mask], dim=1) if cat_mask.numel() else cont_mask
    panel_ids = torch.tensor(panel_indices, device=device)
    row_mode = torch.rand(bsz, device=device)
    for i in range(bsz):
        observed = torch.where(target_mask[i])[0]
        if observed.numel() == 0:
            continue
        if policy == "cell" or (policy == "mixed" and row_mode[i] < 0.5):
            selected = observed[torch.rand(observed.numel(), device=device) < holdout_rate]
            if selected.numel() == 0:
                selected = observed[torch.randint(0, observed.numel(), (1,), device=device)]
        elif policy == "panel" or (policy == "mixed" and row_mode[i] < 0.8):
            obs_panels = torch.unique(panel_ids[observed])
            panel = obs_panels[torch.randint(0, obs_panels.numel(), (1,), device=device)]
            selected = observed[panel_ids[observed] == panel]
            if selected.numel() > 4:
                keep = torch.rand(selected.numel(), device=device) < 0.7
                selected = selected[keep]
        else:
            weights = torch.linspace(1.0, 2.0, observed.numel(), device=device)
            probs = weights / weights.sum()
            k = max(1, int(round(float(observed.numel()) * holdout_rate)))
            selected = observed[torch.multinomial(probs, num_samples=min(k, observed.numel()), replacement=False)]
        _scatter_target(selected, cont_holdout[i], cat_holdout[i], cont_mask.shape[1])
    return cont_holdout, cat_holdout


def make_fixed_holdout_masks(
    cont_mask: torch.Tensor,
    cat_mask: torch.Tensor,
    config: DatasetConfig,
    panel_indices: list[int],
    scenario: str = "mixed",
    seed: int = 7,
    holdout_rate: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=cont_mask.device)
    generator.manual_seed(seed)
    old_state = torch.random.get_rng_state()
    torch.random.manual_seed(seed)
    try:
        if scenario == "mixed":
            return make_training_holdout_masks(cont_mask, cat_mask, config, panel_indices, holdout_rate, "mixed")
        return make_training_holdout_masks(cont_mask, cat_mask, config, panel_indices, holdout_rate, scenario)
    finally:
        torch.random.set_rng_state(old_state)


def _scatter_target(indices: torch.Tensor, cont: torch.Tensor, cat: torch.Tensor, n_cont: int) -> None:
    cont_idx = indices[indices < n_cont]
    cat_idx = indices[indices >= n_cont] - n_cont
    if cont_idx.numel():
        cont[cont_idx] = True
    if cat_idx.numel():
        cat[cat_idx] = True
