"""Core branch-and-bound optimization loop."""

import torch

from interval_analysis import IntervalTensor
from utils import (
    append_pruned_boxes,
    compute_mc_lower_bounds,
    get_convergence_checker,
    point_is_feasible,
    refine_candidate_boxes,
    rule_out_domains_constraints,
    rule_out_domains_derivatives,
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
    convergence_criterion="GUB",
    epsilon=1e-4,
    max_constraint_violation=0,
    split_dimensions: int = 5,
    split_points: int = 1,
    mc_cut_points: int = 3,
    top_k_boxes: int = 2000,
    npoints: int = 100,
):
    """Run the branch-and-bound search on the reduced Gibbs minimization problem.

    The loop maintains three aligned tensors:
    ``A`` and ``B`` store the active box lower and upper corners, while ``C``
    stores the corresponding valid lower bounds. Each iteration selects the
    most promising boxes, samples a feasible incumbent candidate, splits the
    selected boxes, prunes infeasible or dominated children, and checks the
    requested convergence criterion.
    """
    check_convergence = get_convergence_checker(convergence_criterion, epsilon)

    gub = torch.tensor(float("inf"), dtype=X.lower.dtype, device=X.lower.device)
    mins, maxes = X.lower, X.upper
    _, grad_fns = sympy_grad_lambdas(sp_function, sp_symbols)
    unit_points = torch.rand(
        (npoints, X.lower.numel()), dtype=X.lower.dtype, device=X.lower.device
    )

    A, B = split_boxes_multidim(
        X.lower, X.upper, split_dimensions, split_points=split_points
    )

    A, B = rule_out_domains_derivatives(
        grad_fns, A, B, constraints, mins, maxes, constraint_map
    )
    A, B = rule_out_domains_constraints(A, B, constraints=constraints)
    C = compute_mc_lower_bounds(A, B, interval_cost, num_cut_points=mc_cut_points)

    converged = False
    iteration = 0
    current_place = ((A[0] + B[0]) / 2) if len(A) > 0 else (X.lower + X.upper) / 2

    while not converged:
        m, _ = C.min(dim=0)
        n = len(C)

        k = min(top_k_boxes, len(C))
        selected_indices = torch.topk(C, k=k, largest=False).indices
        selected_lower = A[selected_indices]
        selected_upper = B[selected_indices]
        var_bounds = IntervalTensor(selected_lower, selected_upper)

        new_A, new_B = split_boxes_multidim(
            var_bounds.lower, var_bounds.upper, split_dimensions, split_points
        )

        local_min = select_local_min_candidate(
            optimizer_rule=optimizer_rule,
            var_bounds=var_bounds,
            selected_lower=selected_lower,
            selected_upper=selected_upper,
            interval_cost=interval_cost,
            constraints=constraints,
            max_constraint_violation=max_constraint_violation,
            unit_points=unit_points,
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
        A = A[keep_mask]
        B = B[keep_mask]
        C = C[keep_mask]

        keep_mask = C <= gub
        A = A[keep_mask]
        B = B[keep_mask]
        C = C[keep_mask]

        dlf, dhf = refine_candidate_boxes(
            new_A,
            new_B,
            grad_fns,
            constraints,
            mins,
            maxes,
            constraint_map,
        )
        A, B, C = append_pruned_boxes(
            A,
            B,
            C,
            dlf,
            dhf,
            interval_cost,
            gub,
            mc_cut_points=mc_cut_points,
        )

        converged = len(A) == 0 or check_convergence(gub, m, A, B)
        iteration += 1

        print(iteration, len(A), n, gub, m)

    return current_place, interval_cost(current_place)
