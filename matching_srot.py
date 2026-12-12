"""SROT matching.

Loads the gradient features of the source pool and of each target task, applies
joint whitening and row-wise L2 normalization, solves the SROT problem with
Algorithm 1, and saves the transported mass of every source example as its
selection score.
"""

import argparse
import os
from typing import List, Optional, Tuple

import torch

from srot.data_selection.selection_utils import (
    TARGET_TASKS,
    _resolve_pt,
    _ensure_tensor,
    _renorm_weights,
    _aggregate_all_mean,
    _row_l2_normalize,
    _srot_plan,
)


# Joint whitening of source and target features (shared mean and covariance),
# followed by row-wise L2 normalization.
@torch.no_grad()
def _whiten_joint(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    eps: float = 1e-5,
    block_rows: int = 20000,
    l2_normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Expected 2D, got X{tuple(X.shape)} Y{tuple(Y.shape)}")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(f"Feature dim mismatch: X{tuple(X.shape)} Y{tuple(Y.shape)}")

    device = X.device
    d = X.shape[1]

    Xf = X.to(dtype=torch.float32)
    Yf = Y.to(dtype=torch.float32)

    n_all = Xf.shape[0] + Yf.shape[0]
    mean = (Xf.sum(dim=0) + Yf.sum(dim=0)) / float(n_all)

    Sigma = torch.zeros((d, d), device=device, dtype=torch.float32)

    def _accum(mat: torch.Tensor, mu: torch.Tensor) -> None:
        nonlocal Sigma
        for blk in torch.split(mat, block_rows, dim=0):
            blk_c = blk - mu
            Sigma += blk_c.t().matmul(blk_c)

    _accum(Xf, mean)
    _accum(Yf, mean)
    Sigma /= float(n_all)
    Sigma += torch.eye(d, device=device, dtype=torch.float32) * float(eps)

    L = torch.linalg.cholesky(Sigma)
    W = torch.inverse(L).t()

    def _apply(mat: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(mat)
        offset = 0
        for blk in torch.split(mat, block_rows, dim=0):
            chunk = (blk - mean).matmul(W)
            out[offset:offset + chunk.shape[0]].copy_(chunk)
            offset += chunk.shape[0]
        return out

    Xw = _apply(Xf)
    Yw = _apply(Yf)

    if l2_normalize:
        Xw = _row_l2_normalize(Xw)
        Yw = _row_l2_normalize(Yw)

    return Xw, Yw


@torch.no_grad()
def _load_source_pool(
    train_file_names: List[str],
    gradient_path_template: str,
    ckpts: List[int],
    weights: List[float],
    device: torch.device,
) -> Tuple[torch.Tensor, List[int], List[int]]:
    per_src_avg: List[torch.Tensor] = []
    src_sizes: List[int] = []

    for train_file_name in train_file_names:
        train_avg: Optional[torch.Tensor] = None
        for w, ckpt in zip(weights, ckpts):
            train_path = _resolve_pt(gradient_path_template.format(train_file_name, ckpt))
            train_curr = _ensure_tensor(torch.load(train_path), device)
            if train_avg is None:
                train_avg = torch.zeros_like(train_curr)
            train_avg.add_(train_curr, alpha=float(w))
            del train_curr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if train_avg is None:
            raise RuntimeError(f"No grads loaded for {train_file_name}")
        per_src_avg.append(train_avg)
        src_sizes.append(int(train_avg.shape[0]))

    pool = torch.cat(per_src_avg, dim=0).contiguous()
    del per_src_avg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    src_offsets: List[int] = [0]
    for n in src_sizes[:-1]:
        src_offsets.append(src_offsets[-1] + n)

    return pool, src_sizes, src_offsets


@torch.no_grad()
def _load_target_avg(
    target_task_name: str,
    val_grad_template: str,
    ckpts: List[int],
    weights: List[float],
    device: torch.device,
) -> torch.Tensor:
    valid_avg: Optional[torch.Tensor] = None
    for w, ckpt in zip(weights, ckpts):
        validation_path = _resolve_pt(val_grad_template.format(target_task_name, ckpt))
        valid_curr = _ensure_tensor(torch.load(validation_path), device)
        if valid_avg is None:
            valid_avg = torch.zeros_like(valid_curr)
        valid_avg.add_(valid_curr, alpha=float(w))
        del valid_curr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if valid_avg is None:
        raise RuntimeError(f"No val grads loaded for {target_task_name}")
    return valid_avg


def main():
    argparser = argparse.ArgumentParser(
        description="SROT matching: selection scores for each target task."
    )
    argparser.add_argument("--gradient_path", type=str, required=True)
    argparser.add_argument("--train_file_names", type=str, nargs="+", required=True)
    argparser.add_argument("--ckpts", type=int, nargs="+", required=True)
    argparser.add_argument("--checkpoint_weights", type=float, nargs="+", required=True)
    argparser.add_argument("--target_task_names", type=str, nargs="+", required=True)
    argparser.add_argument("--validation_gradient_path", type=str, required=True)
    argparser.add_argument("--output_path", type=str, default="selected_data")

    argparser.add_argument("--percentage", type=float, required=True)

    argparser.add_argument("--c", type=float, default=None)
    argparser.add_argument("--gamma", type=float, default=0.05)
    argparser.add_argument("--outer_iters", type=int, default=50)
    argparser.add_argument("--inner_iters", type=int, default=25)
    argparser.add_argument("--wd", type=float, default=2.0,
                           help="order q of the transport cost (squared Euclidean for q = 2)")
    argparser.add_argument("--step_rule", type=str, default="fixed", choices=["fixed", "scaled"],
                           help="step size of the capacity update: 'fixed' (gamma) or 'scaled' "
                                "(gamma*n/(4c), enforces the capacity constraint more tightly)")

    argparser.add_argument("--no_whiten", action="store_true",
                           help="skip the joint whitening of source and target features")
    argparser.add_argument("--no_whiten_l2norm", action="store_true",
                           help="skip the row-wise L2 normalization after whitening")

    args = argparser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.percentage <= 0.0:
        raise ValueError("--percentage must be > 0")
    if args.c is None:
        # Default capacity: c = 1 / percentage.
        args.c = 1.0 / float(args.percentage)
    if args.c < 1.0:
        raise ValueError("--c must be >= 1")

    if len(args.ckpts) != len(args.checkpoint_weights):
        raise ValueError("ckpts and checkpoint_weights must have the same length")
    weights = _renorm_weights(list(args.checkpoint_weights))

    whiten_enabled = not args.no_whiten
    whiten_l2norm = not args.no_whiten_l2norm

    os.makedirs(args.output_path, exist_ok=True)

    for target_task_name in args.target_task_names:
        if target_task_name not in TARGET_TASKS:
            raise ValueError(f"Unknown target task: {target_task_name}")

    # The source pool is shared by all target tasks.
    source_pool, src_sizes, src_offsets = _load_source_pool(
        train_file_names=args.train_file_names,
        gradient_path_template=args.gradient_path,
        ckpts=args.ckpts,
        weights=weights,
        device=device,
    )
    sum_N = int(source_pool.shape[0])

    for target_task_name in args.target_task_names:
        task_dir = os.path.join(args.output_path, target_task_name)
        os.makedirs(task_dir, exist_ok=True)

        print(f"[SROT] Task: {target_task_name}")

        valid_avg = _load_target_avg(
            target_task_name=target_task_name,
            val_grad_template=args.validation_gradient_path,
            ckpts=args.ckpts,
            weights=weights,
            device=device,
        )

        pool = source_pool
        if whiten_enabled:
            pool, valid_avg = _whiten_joint(
                source_pool, valid_avg,
                l2_normalize=whiten_l2norm,
            )

        # SROT solver (Algorithm 1).
        P = _srot_plan(
            training_info=pool,
            validation_info=valid_avg,
            c=args.c,
            gamma=args.gamma,
            max_outer_iter=args.outer_iters,
            max_inner_iter=args.inner_iters,
            wd=args.wd,
            step_rule=args.step_rule,
        )
        # Selection score: transported mass of each source example.
        score_vec = _aggregate_all_mean(P) * float(sum_N)

        if int(score_vec.numel()) != sum_N:
            raise RuntimeError(f"score_vec length {int(score_vec.numel())} != sum_N {sum_N}")

        score_cpu = score_vec.detach().cpu()
        for src_name, off, n_i in zip(args.train_file_names, src_offsets, src_sizes):
            slice_score = score_cpu[off : off + n_i].clone()
            if int(slice_score.numel()) != n_i:
                raise RuntimeError(
                    f"slice for {src_name}: got {int(slice_score.numel())} expected {n_i}")
            output_file = os.path.join(task_dir, f"{src_name}_srot_score.pt")
            torch.save(slice_score, output_file)
        print(f"[SROT] Scores saved to {task_dir}")

        del pool
        del valid_avg
        del P
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
