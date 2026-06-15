from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .config import DatasetConfig


STATUS_MEASURED = 0
STATUS_NATIVE_MISSING = 1
STATUS_HELDOUT = 2
STATUS_CONDITION = 3


@dataclass
class WorkupFlowModelConfig:
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.1
    n_prototypes: int = 6
    modulation: str = "film"
    gumbel_temperature: float = 0.7
    point_blend_alpha: float = 0.65
    use_self_anchor: bool = True
    anchor_noise_scale: float = 0.12
    balance_prototypes: bool = True
    sinkhorn_iters: int = 3
    use_workup_prototypes: bool = True
    use_pme_metadata: bool = True
    use_prototype_modulation: bool = True


class ClinicalWorkupPrototypeLearner(nn.Module):
    def __init__(
        self,
        action_dim: int,
        d_model: int,
        n_prototypes: int,
        temperature: float = 0.7,
        balance_assignments: bool = True,
        sinkhorn_iters: int = 3,
    ):
        super().__init__()
        hidden = max(d_model, 64)
        self.n_prototypes = n_prototypes
        self.temperature = temperature
        self.balance_assignments = balance_assignments
        self.sinkhorn_iters = sinkhorn_iters
        self.encoder = nn.Sequential(
            nn.Linear(action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.logits = nn.Linear(hidden, n_prototypes)
        self.codebook = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.02)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, action_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        hidden = self.encoder(action_features)
        logits = self.logits(hidden)
        if self.training:
            probs = F.gumbel_softmax(logits, tau=self.temperature, hard=False, dim=-1)
            if self.balance_assignments and probs.shape[0] >= self.n_prototypes:
                probs = _sinkhorn_balance(probs, self.sinkhorn_iters)
        else:
            probs = torch.softmax(logits, dim=-1)
        prototype_emb = probs @ self.codebook
        recon = self.decoder(prototype_emb)
        usage = probs.mean(dim=0)
        uniform = torch.full_like(usage, 1.0 / self.n_prototypes)
        usage_loss = F.kl_div((usage + 1e-8).log(), uniform, reduction="batchmean")
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1).mean()
        entropy_loss = -0.01 * entropy
        norm_code = F.normalize(self.codebook, dim=-1)
        sim = norm_code @ norm_code.T
        diversity_loss = ((sim - torch.eye(self.n_prototypes, device=sim.device)) ** 2).mean()
        rec_loss = F.mse_loss(recon, action_features)
        losses = {
            "workup_rec": rec_loss,
            "workup_usage": usage_loss,
            "workup_entropy": entropy_loss,
            "workup_diversity": diversity_loss,
        }
        return probs, prototype_emb, torch.argmax(probs, dim=-1), losses


class RelationAwareEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, relation_bias: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        attn_mask = relation_bias.unsqueeze(0).repeat(bsz, 1, 1, 1).reshape(
            bsz * self.n_heads,
            relation_bias.shape[-2],
            relation_bias.shape[-1],
        )
        y, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.norm1(x + self.drop(y))
        return self.norm2(x + self.drop(self.ff(x)))


class PanelAwareMixedTypeEHREncoder(nn.Module):
    def __init__(
        self,
        config: DatasetConfig,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        use_metadata: bool = True,
    ):
        super().__init__()
        self.config = config
        self.spec = config.spec
        self.use_metadata = use_metadata
        self.token_columns = self.spec.condition_cont + self.spec.condition_cat + self.spec.target_num + self.spec.target_cat
        self.n_condition = len(self.spec.condition_cont) + len(self.spec.condition_cat)
        self.n_cont = len(self.spec.target_num)
        self.n_cat = len(self.spec.target_cat)
        self.d_model = d_model
        panel_names = sorted(set(config.column_to_panel.values()))
        panel_to_id = {name: idx for idx, name in enumerate(panel_names)}
        self.max_cond_card = max(list(self.spec.condition_cat_cardinalities.values()) + [2])

        self.value_proj = nn.Linear(1, d_model)
        self.feature_emb = nn.Embedding(len(self.token_columns), d_model)
        self.panel_emb = nn.Embedding(max(1, len(panel_names)), d_model)
        self.type_emb = nn.Embedding(6, d_model)
        self.role_emb = nn.Embedding(4, d_model)
        self.status_emb = nn.Embedding(4, d_model)
        self.derived_emb = nn.Embedding(5, d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.layers = nn.ModuleList(
            [RelationAwareEncoderLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.relation_embedding = nn.Embedding(6, n_heads)

        self.register_buffer("feature_ids", torch.arange(len(self.token_columns), dtype=torch.long), persistent=False)
        self.register_buffer(
            "panel_ids",
            torch.tensor([panel_to_id.get(config.column_to_panel.get(c, "other"), 0) for c in self.token_columns], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("type_ids", torch.tensor(self._type_ids(), dtype=torch.long), persistent=False)
        self.register_buffer("role_ids", torch.tensor(self._role_ids(), dtype=torch.long), persistent=False)
        self.register_buffer("derived_ids", torch.tensor(self._derived_ids(), dtype=torch.long), persistent=False)
        self.register_buffer("relation_ids", torch.tensor(self._relation_ids(), dtype=torch.long), persistent=False)

    def forward(
        self,
        x_cont: torch.Tensor,
        y_cat: torch.Tensor,
        cond_cont: torch.Tensor,
        cond_cat: torch.Tensor,
        status_cont: torch.Tensor,
        status_cat: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x_cont.shape[0]
        values = []
        if cond_cont.shape[1]:
            values.append(cond_cont)
        if cond_cat.shape[1]:
            denom = max(self.max_cond_card - 1, 1)
            values.append(cond_cat.float() / float(denom))
        if x_cont.shape[1]:
            values.append(x_cont)
        if y_cat.shape[1]:
            values.append(y_cat[..., 1])
        scalar = torch.cat(values, dim=1).unsqueeze(-1) if values else torch.zeros(bsz, 0, 1, device=x_cont.device)
        status = []
        if cond_cont.shape[1] or cond_cat.shape[1]:
            status.append(torch.full((bsz, self.n_condition), STATUS_CONDITION, dtype=torch.long, device=x_cont.device))
        if status_cont.shape[1]:
            status.append(status_cont.long())
        if status_cat.shape[1]:
            status.append(status_cat.long())
        status_ids = torch.cat(status, dim=1) if status else torch.zeros(bsz, 0, dtype=torch.long, device=x_cont.device)

        token = self.value_proj(scalar)
        token = token + self.feature_emb(self.feature_ids.to(x_cont.device)).unsqueeze(0)
        if self.use_metadata:
            token = token + self.panel_emb(self.panel_ids.to(x_cont.device)).unsqueeze(0)
            token = token + self.type_emb(self.type_ids.to(x_cont.device)).unsqueeze(0)
            token = token + self.role_emb(self.role_ids.to(x_cont.device)).unsqueeze(0)
            token = token + self.derived_emb(self.derived_ids.to(x_cont.device)).unsqueeze(0)
            token = token + self.status_emb(status_ids)
        token = token + self.time_mlp(sinusoidal_time_embedding(t, self.d_model)).unsqueeze(1)
        if self.use_metadata:
            relation_bias = self.relation_embedding(self.relation_ids.to(x_cont.device)).permute(2, 0, 1)
        else:
            n_tokens = len(self.token_columns)
            relation_bias = token.new_zeros((self.layers[0].n_heads if self.layers else 1, n_tokens, n_tokens))
        for layer in self.layers:
            token = layer(token, relation_bias)
        return token[:, self.n_condition :, :]

    def _type_ids(self) -> list[int]:
        ids = []
        ids += [0] * len(self.spec.condition_cont)
        ids += [2] * len(self.spec.condition_cat)
        for col in self.spec.target_num:
            ids.append(4 if _is_ratio_or_derived(col, self.config) else 0)
        ids += [2] * len(self.spec.target_cat)
        return ids

    def _role_ids(self) -> list[int]:
        return [0] * self.n_condition + [1] * len(self.spec.target_num) + [1] * len(self.spec.target_cat)

    def _derived_ids(self) -> list[int]:
        derived = {c: 0 for c in self.token_columns}
        for cons in self.config.structural_constraints:
            for pos, col in enumerate(cons.columns):
                if pos == 0:
                    derived[col] = 1 if "ratio" not in cons.name else 2
                else:
                    derived[col] = max(derived.get(col, 0), 3)
        return [derived.get(c, 0) for c in self.token_columns]

    def _relation_ids(self) -> list[list[int]]:
        n = len(self.token_columns)
        rel = [[0 for _ in range(n)] for _ in range(n)]
        for i, ci in enumerate(self.token_columns):
            for j, cj in enumerate(self.token_columns):
                if i == j:
                    continue
                if i < self.n_condition <= j:
                    rel[i][j] = 4
                elif self.config.column_to_panel.get(ci) == self.config.column_to_panel.get(cj):
                    rel[i][j] = 1
        col_to_idx = {c: i for i, c in enumerate(self.token_columns)}
        for cons in self.config.structural_constraints:
            if any(c not in col_to_idx for c in cons.columns):
                continue
            child = col_to_idx[cons.columns[0]]
            for parent_col in cons.columns[1:]:
                parent = col_to_idx[parent_col]
                rel[parent][child] = 2
                rel[child][parent] = 3
        return rel


class PrototypeConditionedVelocityModulationBlock(nn.Module):
    def __init__(self, d_model: int, n_prototypes: int, mode: str = "film"):
        super().__init__()
        if mode not in {"film", "adapter", "mixture"}:
            raise ValueError(f"Unknown modulation mode {mode!r}.")
        self.mode = mode
        self.n_prototypes = n_prototypes
        self.film = nn.Linear(d_model, 2 * d_model)
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model // 2),
                    nn.GELU(),
                    nn.Linear(d_model // 2, d_model),
                )
                for _ in range(n_prototypes)
            ]
        )
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(n_prototypes)
            ]
        )

    def forward(
        self,
        h: torch.Tensor,
        prototype_probs: torch.Tensor,
        prototype_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.mode == "film":
            gamma, beta = self.film(prototype_emb).chunk(2, dim=-1)
            return h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1), {}
        if self.mode == "adapter":
            stacked = torch.stack([adapter(h) for adapter in self.adapters], dim=2)
            delta = torch.sum(stacked * prototype_probs[:, None, :, None], dim=2)
            return h + delta, {}
        stacked = torch.stack([expert(h) for expert in self.experts], dim=2)
        mixed = torch.sum(stacked * prototype_probs[:, None, :, None], dim=2)
        usage = prototype_probs.mean(dim=0)
        uniform = torch.full_like(usage, 1.0 / self.n_prototypes)
        load_balance = F.kl_div((usage + 1e-8).log(), uniform, reduction="batchmean")
        entropy = -(prototype_probs * (prototype_probs + 1e-8).log()).sum(dim=-1).mean()
        return mixed, {"mixture_load_balance": load_balance, "mixture_entropy": -0.01 * entropy}


class WorkupFlowModel(nn.Module):
    def __init__(self, config: DatasetConfig, action_dim: int, model_config: WorkupFlowModelConfig):
        super().__init__()
        self.config = config
        self.model_config = model_config
        d_model = model_config.d_model
        self.cwpl = ClinicalWorkupPrototypeLearner(
            action_dim,
            d_model,
            model_config.n_prototypes,
            temperature=model_config.gumbel_temperature,
            balance_assignments=model_config.balance_prototypes,
            sinkhorn_iters=model_config.sinkhorn_iters,
        )
        self.encoder = PanelAwareMixedTypeEHREncoder(
            config,
            d_model=d_model,
            n_heads=model_config.n_heads,
            n_layers=model_config.n_layers,
            dropout=model_config.dropout,
            use_metadata=model_config.use_pme_metadata,
        )
        self.modulation = PrototypeConditionedVelocityModulationBlock(
            d_model,
            model_config.n_prototypes,
            mode=model_config.modulation,
        )
        self.cont_head = nn.Linear(d_model, 1)
        self.cat_head = nn.Linear(d_model, 2)
        self.point_cont_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.cat_logits_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

    def infer_prototypes(
        self,
        action_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if self.model_config.use_workup_prototypes:
            return self.cwpl(action_features)
        bsz = action_features.shape[0]
        n_prototypes = self.model_config.n_prototypes
        probs = action_features.new_full((bsz, n_prototypes), 1.0 / float(max(n_prototypes, 1)))
        proto_emb = action_features.new_zeros((bsz, self.model_config.d_model))
        proto_id = torch.zeros((bsz,), dtype=torch.long, device=action_features.device)
        return probs, proto_emb, proto_id, {}

    def forward(self, batch: dict[str, torch.Tensor], t: torch.Tensor) -> dict[str, Any]:
        probs, proto_emb, proto_id, workup_losses = self.infer_prototypes(batch["action_features"])
        target_h = self.encoder(
            batch["x_cont_t"],
            batch["y_cat_t"],
            batch["cond_cont"],
            batch["cond_cat"],
            batch["status_cont"],
            batch["status_cat"],
            t,
        )
        if self.model_config.use_prototype_modulation:
            target_h, mod_losses = self.modulation(target_h, probs, proto_emb)
        else:
            mod_losses = {}
        n_cont = len(self.config.spec.target_num)
        cont_h = target_h[:, :n_cont, :]
        cat_h = target_h[:, n_cont:, :]
        cont_v = self.cont_head(cont_h).squeeze(-1) if n_cont else batch["x_cont_t"].new_zeros(batch["x_cont_t"].shape)
        point_cont = (
            self.point_cont_head(cont_h).squeeze(-1)
            if n_cont
            else batch["x_cont_t"].new_zeros(batch["x_cont_t"].shape)
        )
        if len(self.config.spec.target_cat):
            cat_v = self.cat_head(cat_h)
            cat_v = cat_v - cat_v.mean(dim=-1, keepdim=True)
            cat_logits = self.cat_logits_head(cat_h)
        else:
            cat_v = batch["y_cat_t"].new_zeros(batch["y_cat_t"].shape)
            cat_logits = batch["y_cat_t"].new_zeros(batch["y_cat_t"].shape)
        losses = {**workup_losses, **mod_losses}
        return {
            "cont_v": cont_v,
            "cat_v": cat_v,
            "point_cont": point_cont,
            "cat_logits": cat_logits,
            "prototype_probs": probs,
            "prototype_id": proto_id,
            "aux_losses": losses,
        }


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
    )
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _is_ratio_or_derived(column: str, config: DatasetConfig) -> bool:
    for cons in config.structural_constraints:
        if column in cons.columns:
            return True
    return False


def _sinkhorn_balance(probs: torch.Tensor, n_iters: int) -> torch.Tensor:
    q = probs.clamp_min(1e-8)
    target_col = q.shape[0] / float(q.shape[1])
    for _ in range(max(int(n_iters), 0)):
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        q = q / q.sum(dim=0, keepdim=True).clamp_min(1e-8) * target_col
    return q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
