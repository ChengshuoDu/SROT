"""SROT solver (Algorithm 1).

The outer loop performs Bregman proximal-point updates; the inner loop solves
the entropic subproblem under the SROT constraints. The target marginal is
matched by Sinkhorn normalization (alpha), and the capacity constraint on the
source marginal is handled by projected proximal-gradient updates (beta).
Internally, target examples index the rows and source examples the columns;
the returned plan has shape (n_source, m_target).
"""

import torch


def subset_select_srot(
    training_info: torch.Tensor,    # (n, d) source features
    validation_info: torch.Tensor,  # (m, d) target features
    mu: torch.Tensor,               # (n,) source marginal
    nu: torch.Tensor,               # (m,) target marginal
    *,
    c: float,
    gamma: float = 0.05,
    max_outer_iter: int = 50,
    max_inner_iter: int = 25,
    wd: float = 2.0,
    step_rule: str = "fixed",
) -> torch.Tensor:
    """Solve SROT with Algorithm 1 and return the transport plan of shape (n, m)."""
    if training_info.ndim != 2 or validation_info.ndim != 2:
        raise ValueError("training_info and validation_info must be 2D tensors")

    device = training_info.device
    dtype = torch.float32

    n = training_info.shape[0]    # source examples
    m = validation_info.shape[0]  # target examples

    mu = mu.to(device=device, dtype=dtype).reshape(-1, 1)  # (n, 1)
    nu = nu.to(device=device, dtype=dtype).reshape(-1, 1)  # (m, 1)

    # Internal layout: rows = target examples, columns = source examples.
    X = validation_info.to(dtype=dtype)  # (m, d)
    Y = training_info.to(dtype=dtype)    # (n, d)

    mu_row = nu   # (m, 1) target marginal
    nu_col = mu   # (n, 1) source marginal

    # Cost matrix M of shape (m, n), normalized by its maximum.
    X2 = (X * X).sum(dim=1, keepdim=True)        # (m, 1)
    Y2 = (Y * Y).sum(dim=1, keepdim=True).t()    # (1, n)
    M = (X2 + Y2 - 2.0 * (X @ Y.t())).clamp_min(0.0)  # (m, n) squared L2
    M = M.pow(float(wd) / 2.0)
    scale = M.max()
    if scale > 0:
        M = M / scale

    K = torch.exp(-M / float(gamma))  # (m, n)

    # Initialization
    P = torch.ones_like(K) / float(m * n)             # (m, n)
    alpha = torch.zeros([m, 1], dtype=dtype, device=device)
    beta  = torch.zeros([n, 1], dtype=dtype, device=device)
    # Step size 1/Lt of the beta update: "fixed" = gamma; "scaled" = gamma * n / (4c),
    # which enforces the capacity constraint more tightly.
    if step_rule == "fixed":
        Lt = torch.tensor(1.0 / float(gamma), dtype=dtype, device=device)
    elif step_rule == "scaled":
        Lt = torch.tensor(4.0 * float(c) / (float(gamma) * float(n)), dtype=dtype, device=device)
    else:
        raise ValueError(f"Unknown step_rule '{step_rule}'")

    alpha_best = alpha.clone()
    beta_best  = beta.clone()

    for outer_iter in range(int(max_outer_iter)):
        # Proximal-point update
        Q = K * P   # (m, n)

        y = beta_best.clone()
        t = torch.ones(1, dtype=dtype, device=device)

        for _ in range(int(max_inner_iter)):
            beta_prev = beta.clone()

            # Target-side scaling at the extrapolated point (Algorithm 1, lines 7-8).
            alpha = gamma * (
                torch.log((Q @ torch.exp(-y / gamma)).clamp_min(1e-300))
                - torch.log(mu_row.clamp_min(1e-300))
            )

            # Projected gradient step on beta (Algorithm 1, line 9).
            grad_y = (
                float(c) * nu_col
                - torch.exp(-y / gamma) * (Q.t() @ torch.exp(-alpha / gamma))
            )
            beta_0 = y - (1.0 / Lt) * grad_y
            beta = beta_0.clamp_min(0.0)

            # Momentum update (Algorithm 1, lines 10-11).
            t_prev = t.clone()
            t = (1.0 + torch.sqrt(1.0 + 4.0 * t ** 2)) / 2.0
            y = beta + ((t_prev - 1.0) / t) * (beta - beta_prev)

            alpha_best = alpha.clone()
            beta_best  = beta.clone()

        # Transport plan update (Algorithm 1, lines 13-16).
        alpha_best = gamma * (
            torch.log((Q @ torch.exp(-beta_best / gamma)).clamp_min(1e-300))
            - torch.log(mu_row.clamp_min(1e-300))
        )
        P = torch.exp(-alpha_best / gamma) * Q * torch.exp(-beta_best / gamma).t()

    # Return the plan with shape (n_source, m_target).
    return P.t().contiguous()
