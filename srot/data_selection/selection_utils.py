"""Utilities for SROT data selection."""

import os
from typing import Any

import torch

from srot.data_selection.srot_solver import subset_select_srot

TARGET_TASKS = ("mmlu", "bbh", "tydiqa")


def _resolve_pt(path_or_dir: str) -> str:
    if os.path.isdir(path_or_dir):
        return os.path.join(path_or_dir, "all_orig.pt")
    return path_or_dir


def _ensure_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(device=device, dtype=torch.float32)
    return torch.tensor(x, device=device, dtype=torch.float32)


def _renorm_weights(ws: list) -> list:
    s = float(sum(ws))
    if s == 0.0:
        raise ValueError("checkpoint_weights sum to 0")
    if abs(s - 1.0) < 1e-12:
        return ws
    return [w / s for w in ws]


def _aggregate_all_mean(score_matrix: torch.Tensor) -> torch.Tensor:
    return score_matrix.mean(dim=1)


def _row_l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)


def _srot_plan(
    training_info: torch.Tensor,
    validation_info: torch.Tensor,
    *,
    c: float,
    gamma: float,
    max_outer_iter: int,
    max_inner_iter: int,
    wd: float,
    step_rule: str = "fixed",
) -> torch.Tensor:
    """Solve SROT with uniform marginals and return the transport plan of shape (n, m)."""
    n = training_info.shape[0]
    m = validation_info.shape[0]

    mu_source = torch.full((n,), 1.0 / n, device=training_info.device, dtype=torch.float32)
    nu_target = torch.full((m,), 1.0 / m, device=training_info.device, dtype=torch.float32)

    return subset_select_srot(
        training_info, validation_info, mu_source, nu_target,
        c=c, gamma=gamma,
        max_outer_iter=max_outer_iter, max_inner_iter=max_inner_iter,
        wd=wd, step_rule=step_rule,
    )
