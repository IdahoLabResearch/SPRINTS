"""Core branch-and-bound optimization loop."""

import torch

from utils import (
    append_pruned_boxes,
    build_constraint_dependency_mask,
    build_domain_pruner,
    build_lower_bound_fn,
    compute_mc_lower_bounds_with_cut_state,
    evaluate_affine_lower_bounds,
    get_convergence_checker,
    point_is_feasible,
    select_local_min_candidate,
    split_boxes_multidim,
    sympy_grad_lambdas,
)


torch.use_deterministic_algorithms(True)
torch.manual_seed(0)


def _bound_tolerance(reference: torch.Tensor) -> float:
    """Return a conservative dtype-scaled tolerance for bound invariants."""
    return 100.0 * torch.finfo(reference.dtype).eps


def _validate_child_subset(
    child_lower: torch.Tensor,
    child_upper: torch.Tensor,
    parent_lower: torch.Tensor,
    parent_upper: torch.Tensor,
    tol: float,
):
    """Ensure every child box is contained in the parent box used for cut reuse."""
    if len(child_lower) == 0:
        return

    violations = torch.any(
        (child_lower < (parent_lower - tol)) | (child_upper > (parent_upper + tol)),
        dim=1,
    )
    if bool(torch.any(violations)):
        raise RuntimeError(
            "Attempted to reuse a McCormick affine cut on a box that is not a subset "
            "of the certified parent box."
        )


def _validate_cut_state(
    lower: torch.Tensor,
    upper: torch.Tensor,
    bounds: torch.Tensor,
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    tol: float,
):
    """Check that each stored affine cut certifies its aligned active-box bound."""
    if len(lower) == 0:
        return

    certified_bounds = evaluate_affine_lower_bounds(cut_a, cut_b, lower, upper)
    if not torch.allclose(bounds, certified_bounds, atol=tol, rtol=0.0):
        max_diff = torch.max(torch.abs(bounds - certified_bounds)).item()
        raise RuntimeError(
            "Stored McCormick affine cuts do not certify the aligned active-box "
            f"lower bounds (max diff {max_diff})."
        )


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
    bound_method: str = "mccormick",
    grad_fn=None,
    constraint_dependency_mask: torch.Tensor | None = None,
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
    use_mc_state = bound_method == "mccormick"

    gub = torch.tensor(float("inf"), dtype=X.lower.dtype, device=X.lower.device)
    bound_tol = _bound_tolerance(X.lower)
    mins, maxes = X.lower, X.upper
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

    prune_domains = build_domain_pruner(
        grad_fn=grad_fn,
        constraints=constraints,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
    )
    prune_domains_with_mask = build_domain_pruner(
        grad_fn=grad_fn,
        constraints=constraints,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
        return_keep_mask=True,
    )
    lower_bound_fn = build_lower_bound_fn(
        interval_cost,
        bound_method=bound_method,
        mc_cut_points=mc_cut_points,
    )

    A, B = split_boxes_multidim(
        X.lower, X.upper, split_dimensions, split_points=split_points
    )

    if use_mc_state:
        A, B, _ = prune_domains_with_mask(A, B)
        C, active_cut_a, active_cut_b = compute_mc_lower_bounds_with_cut_state(
            A,
            B,
            interval_cost,
            num_cut_points=mc_cut_points,
        )
        _validate_cut_state(A, B, C, active_cut_a, active_cut_b, bound_tol)
    else:
        A, B = prune_domains(A, B)
        C = lower_bound_fn(A, B)

    if len(C) == 0:
        raise RuntimeError("No candidate boxes remain after the initial pruning pass.")

    converged = False
    iteration = 0
    current_place = ((A[0] + B[0]) / 2) if len(A) > 0 else (X.lower + X.upper) / 2
    previous_lb = C.min()

    while not converged:
        n = len(C)

        k = min(top_k_boxes, len(C))
        selected_indices = torch.topk(C, k=k, largest=False).indices
        selected_lower = A[selected_indices]
        selected_upper = B[selected_indices]
        if use_mc_state:
            selected_cut_a = active_cut_a[selected_indices]
            selected_cut_b = active_cut_b[selected_indices]

        if use_mc_state:
            new_A, new_B, parent_index = split_boxes_multidim(
                selected_lower,
                selected_upper,
                split_dimensions,
                split_points,
                return_parent_index=True,
            )
        else:
            new_A, new_B = split_boxes_multidim(
                selected_lower, selected_upper, split_dimensions, split_points
            )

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
        A = A[keep_mask]
        B = B[keep_mask]
        C = C[keep_mask]
        if use_mc_state:
            active_cut_a = active_cut_a[keep_mask]
            active_cut_b = active_cut_b[keep_mask]

        keep_mask = C <= gub
        A = A[keep_mask]
        B = B[keep_mask]
        C = C[keep_mask]
        if use_mc_state:
            active_cut_a = active_cut_a[keep_mask]
            active_cut_b = active_cut_b[keep_mask]

        if use_mc_state:
            dlf, dhf, child_keep_mask = prune_domains_with_mask(new_A, new_B)
            if len(dlf) > 0:
                child_parent_index = parent_index[child_keep_mask]
                inherited_parent_lower = selected_lower[child_parent_index]
                inherited_parent_upper = selected_upper[child_parent_index]
                inherited_cut_a = selected_cut_a[child_parent_index]
                inherited_cut_b = selected_cut_b[child_parent_index]
                _validate_child_subset(
                    dlf,
                    dhf,
                    inherited_parent_lower,
                    inherited_parent_upper,
                    bound_tol,
                )
                child_bounds, child_cut_a, child_cut_b = (
                    compute_mc_lower_bounds_with_cut_state(
                        dlf,
                        dhf,
                        interval_cost,
                        num_cut_points=mc_cut_points,
                        inherited_cut_a=inherited_cut_a,
                        inherited_cut_b=inherited_cut_b,
                    )
                )
                child_keep = child_bounds <= gub
                dlf = dlf[child_keep]
                dhf = dhf[child_keep]
                child_bounds = child_bounds[child_keep]
                child_cut_a = child_cut_a[child_keep]
                child_cut_b = child_cut_b[child_keep]

                if len(dlf) > 0:
                    A = torch.vstack((A, dlf))
                    B = torch.vstack((B, dhf))
                    C = torch.cat((C, child_bounds))
                    active_cut_a = torch.vstack((active_cut_a, child_cut_a))
                    active_cut_b = torch.cat((active_cut_b, child_cut_b))

            _validate_cut_state(A, B, C, active_cut_a, active_cut_b, bound_tol)
        else:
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
        if use_mc_state and bool(current_lb < (previous_lb - bound_tol)):
            raise RuntimeError(
                "McCormick lower bound decreased after refinement despite inherited "
                "cut reuse."
            )

        converged = len(A) == 0 or check_convergence(gub, current_lb, A, B)
        iteration += 1

        print(iteration, len(A), n, gub, current_lb)
        previous_lb = current_lb

    return current_place, interval_cost(current_place)
