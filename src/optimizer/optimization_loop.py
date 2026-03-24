"""Core branch-and-bound optimization loop."""

import torch

from utils import (
    append_pruned_boxes,
    build_constraint_dependency_mask,
    build_domain_pruner,
    build_lower_bound_fn,
    get_convergence_checker,
    point_is_feasible,
    propagate_constraint_boxes,
    select_local_min_candidate,
    split_boxes_multidim,
    sympy_grad_lambdas,
)


torch.use_deterministic_algorithms(True)
torch.manual_seed(0)




def optimize(
    X,
    sp_symbols,
    sp_function,
    interval_cost,
    constraints,
    constraint_map,
    optimizer_rule="points",
    epsilon=1e-4,
    max_constraint_violation=0,
    split_dimensions: int = 5,
    split_points: int = 1,
    mc_cut_points: int = 3,
    mc_bundle_size: int = 8,
    top_k_boxes: int = 2000,
    npoints: int = 100,
    bound_method: str = "mccormick",
    grad_fn=None,
    constraint_dependency_mask: torch.Tensor | None = None,
    constraint_propagation_passes: int = 100,
    constraint_propagation_tol: float | None = None,
    constraint_chunk_size: int | None = None,
    use_distributed_propagation: bool = False,
    propagation_process_group=None,
):
    """Run the branch-and-bound search on the reduced Gibbs minimization problem.

    The loop maintains three aligned tensors:
    ``A`` and ``B`` store the active box lower and upper corners, while ``C``
    stores the corresponding valid lower bounds. Each iteration selects the
    most promising boxes, samples a feasible incumbent candidate, splits the
    selected boxes, prunes infeasible or dominated children, and checks the
    combined ``GUB OR width`` convergence rule.
    """
    check_convergence = get_convergence_checker(epsilon)
    gub = torch.tensor(float("inf"), dtype=X.lower.dtype, device=X.lower.device)

    if grad_fn is None:
        _, grad_fn = sympy_grad_lambdas(sp_function, sp_symbols)
    if constraint_dependency_mask is None:
        constraint_dependency_mask = build_constraint_dependency_mask(
            constraint_map,
            dim=len(sp_symbols),
            device=X.lower.device,
        )
    else:
        constraint_dependency_mask = constraint_dependency_mask.to(
            device=X.lower.device,
            dtype=torch.bool,
        )
    mins, maxes = X.lower, X.upper

    def _normalize_box_batch(lower: torch.Tensor, upper: torch.Tensor):
        """Keep propagated boxes in the 2D batch layout expected by the loop."""
        if lower.ndim == 1:
            if lower.numel() == 0:
                dim = int(mins.numel())
                return lower.reshape(0, dim), upper.reshape(0, dim)
            return lower.unsqueeze(0), upper.unsqueeze(0)
        return lower, upper

    prune_domains = build_domain_pruner(
        grad_fn=grad_fn,
        constraints=constraints,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
    )
    lower_bound_fn = build_lower_bound_fn(
        interval_cost,
        bound_method=bound_method,
        mc_cut_points=mc_cut_points,
        mc_bundle_size=mc_bundle_size,
    )
    propagation_kwargs = {
        "max_iter": constraint_propagation_passes,
        "tol": constraint_propagation_tol,
        "chunk_size": constraint_chunk_size,
        "use_distributed": use_distributed_propagation,
        "process_group": propagation_process_group,
    }

    A, B = split_boxes_multidim(
        mins, maxes, split_dimensions=split_dimensions, split_points=10
    )

    A, B, feasible_mask = propagate_constraint_boxes(
        A,
        B,
        constraints,
        **propagation_kwargs,
    )

    A, B = _normalize_box_batch(A, B)
    feasible_mask = torch.as_tensor(
        feasible_mask,
        dtype=torch.bool,
        device=A.device,
    )

    A = A[feasible_mask]
    B = B[feasible_mask]

    A, B = prune_domains(A, B)
    C = lower_bound_fn(A, B)

    if len(C) == 0:
        raise RuntimeError("No candidate boxes remain after the initial pruning pass.")
    converged = False
    iteration = 0
    current_place = ((A[0] + B[0]) / 2) if len(A) > 0 else (X.lower + X.upper) / 2

    while not converged:
        n = len(C)
        k = min(top_k_boxes, len(C))
        selected_indices = torch.topk(C, k=k, largest=False).indices
        selected_lower = A[selected_indices]
        selected_upper = B[selected_indices]
        new_A, new_B = split_boxes_multidim(
            selected_lower, selected_upper, split_dimensions, split_points
        )

        new_A, new_B, feasible_mask = propagate_constraint_boxes(
            new_A,
            new_B,
            constraints,
            **propagation_kwargs,
        )
        feasible_mask = torch.as_tensor(
            feasible_mask,
            dtype=torch.bool,
            device=new_A.device,
        )
        new_A = new_A[feasible_mask]
        new_B = new_B[feasible_mask]

        local_min = select_local_min_candidate(
            optimizer_rule=optimizer_rule,
            selected_lower=selected_lower,
            selected_upper=selected_upper,
            interval_cost=interval_cost,
            constraints=constraints,
            max_constraint_violation=max_constraint_violation,
            npoints=npoints,
        )

        if not isinstance(local_min, int):
            if point_is_feasible(local_min, constraints, max_constraint_violation):
                local_value = interval_cost(local_min)
                if local_value < gub:
                    gub = local_value
                    current_place = local_min

        keep_mask = torch.ones(len(C), dtype=torch.bool, device=C.device)
        keep_mask[selected_indices] = False
        keep_mask &= C <= gub
        A = A[keep_mask]
        B = B[keep_mask]
        C = C[keep_mask]
        dlf, dhf = prune_domains(new_A, new_B)
        A, B, C = append_pruned_boxes(
            A,
            B,
            C,
            dlf,
            dhf,
            lower_bound_fn,
            gub,
        )

        current_lb = C.min() if len(C) > 0 else gub
        print(iteration,len(A),n,current_lb,gub)
        converged = len(A) == 0 or check_convergence(gub, current_lb, A, B)
        iteration += 1
    return current_place, interval_cost(current_place)
