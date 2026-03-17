"""Core branch-and-bound optimization loop."""

import warnings
import torch

from utils import (
    append_pruned_boxes,
    build_constraint_dependency_mask,
    build_domain_pruner,
    build_lower_bound_fn,
    compute_mc_lower_bounds_with_cut_state,
    evaluate_affine_lower_bounds,
    get_convergence_checker,
    objective_supports_certified_mccormick,
    point_is_feasible,
    select_local_min_candidate,
    split_boxes_multidim,
    sympy_grad_lambdas,
    tighten_boxes_via_constraints,
)


torch.use_deterministic_algorithms(True)
torch.manual_seed(0)


def _bound_tolerance(reference: torch.Tensor) -> float:
    """Return a conservative dtype-scaled tolerance for bound invariants."""
    return 100.0 * torch.finfo(reference.dtype).eps


def _validate_cut_state(
    lower: torch.Tensor,
    upper: torch.Tensor,
    bounds: torch.Tensor,
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    cut_mask: torch.Tensor,
    tol: float,
):
    """Check that each stored affine cut certifies its aligned active-box bound."""
    if len(lower) == 0:
        return

    certified_bounds = evaluate_affine_lower_bounds(
        cut_a,
        cut_b,
        lower,
        upper,
        cut_mask=cut_mask,
    )
    if not torch.allclose(bounds, certified_bounds, atol=tol, rtol=0.0):
        max_diff = torch.max(torch.abs(bounds - certified_bounds)).item()
        raise RuntimeError(
            "Stored McCormick affine cuts do not certify the aligned active-box "
            f"lower bounds (max diff {max_diff})."
        )


def _should_validate_cut_state(runtime_checks: str, *, initial: bool) -> bool:
    """Decide when McCormick cut-state validation runs."""
    if runtime_checks == "debug":
        return True
    if runtime_checks == "strict":
        return initial
    if runtime_checks == "off":
        return False
    raise ValueError(
        f"Unsupported runtime_checks {runtime_checks!r}. Expected 'strict', 'debug', or 'off'."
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
    mc_bundle_size: int = 8,
    top_k_boxes: int = 2000,
    npoints: int = 100,
    bound_method: str = "mccormick",
    constraint_tightening_passes: int = 2,
    use_inherited_cut_bundles: bool = True,
    runtime_mode: str = "strict",
    runtime_checks: str = "strict",
    point_chunk_size: int | None = None,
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
    requested_mc_state = bound_method == "mccormick"
    mc_objective_supported = objective_supports_certified_mccormick(
        sp_function,
        sp_symbols,
    )
    use_mc_state = requested_mc_state and mc_objective_supported
    if runtime_mode not in {"strict", "fast"}:
        raise ValueError(
            f"Unsupported runtime_mode {runtime_mode!r}. Expected 'strict' or 'fast'."
        )
    if point_chunk_size is None:
        point_chunk_size = 65536 if runtime_mode == "strict" else 262144
    if requested_mc_state and not mc_objective_supported:
        warnings.warn(
            "Objective contains unresolved symbolic Piecewise, so certified "
            "McCormick bounds are unavailable. Falling back to interval bounds.",
            RuntimeWarning,
            stacklevel=2,
        )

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

    A, B = split_boxes_multidim(
        X.lower, X.upper, split_dimensions, split_points=30
    )

    A, B = tighten_boxes_via_constraints(
        A,
        B,
        constraints,
        passes=constraint_tightening_passes,
    )

    if use_mc_state:
        A, B, _ = prune_domains_with_mask(A, B)
        C, active_cut_a, active_cut_b, active_cut_mask = compute_mc_lower_bounds_with_cut_state(
            A,
            B,
            interval_cost,
            num_cut_points=mc_cut_points,
            mc_bundle_size=mc_bundle_size,
            use_inherited_cut_bundles=use_inherited_cut_bundles,
        )
        if _should_validate_cut_state(runtime_checks, initial=True):
            _validate_cut_state(
                A,
                B,
                C,
                active_cut_a,
                active_cut_b,
                active_cut_mask,
                bound_tol,
            )
    else:
        lower_bound_fn = build_lower_bound_fn(
            interval_cost,
            bound_method=bound_method,
            mc_cut_points=mc_cut_points,
            mc_bundle_size=mc_bundle_size,
            sp_function=sp_function,
            sp_symbols=sp_symbols,
        )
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
        if use_mc_state:
            selected_cut_a = active_cut_a[selected_indices]
            selected_cut_b = active_cut_b[selected_indices]
            selected_cut_mask = active_cut_mask[selected_indices]
            new_A, new_B, child_parent_index = split_boxes_multidim(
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
            point_chunk_size=point_chunk_size,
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
        if use_mc_state:
            active_cut_a = active_cut_a[keep_mask]
            active_cut_b = active_cut_b[keep_mask]
            active_cut_mask = active_cut_mask[keep_mask]

        if use_mc_state:
            tightened_lower, tightened_upper, tighten_keep = tighten_boxes_via_constraints(
                new_A,
                new_B,
                constraints,
                passes=constraint_tightening_passes,
                return_keep_mask=True,
            )
            child_parent_index = child_parent_index[tighten_keep]
            dlf, dhf, prune_keep = prune_domains_with_mask(tightened_lower, tightened_upper)
            child_parent_index = child_parent_index[prune_keep]
            if len(dlf) > 0:
                inherited_cut_a = selected_cut_a[child_parent_index]
                inherited_cut_b = selected_cut_b[child_parent_index]
                inherited_cut_mask = selected_cut_mask[child_parent_index]
                child_bounds, child_cut_a, child_cut_b, child_cut_mask = (
                    compute_mc_lower_bounds_with_cut_state(
                        dlf,
                        dhf,
                        interval_cost,
                        num_cut_points=mc_cut_points,
                        mc_bundle_size=mc_bundle_size,
                        inherited_cut_a=inherited_cut_a,
                        inherited_cut_b=inherited_cut_b,
                        inherited_cut_mask=inherited_cut_mask,
                        use_inherited_cut_bundles=use_inherited_cut_bundles,
                    )
                )
                child_keep = child_bounds <= gub
                dlf = dlf[child_keep]
                dhf = dhf[child_keep]
                child_bounds = child_bounds[child_keep]
                child_cut_a = child_cut_a[child_keep]
                child_cut_b = child_cut_b[child_keep]
                child_cut_mask = child_cut_mask[child_keep]

                if len(dlf) > 0:
                    A = torch.vstack((A, dlf))
                    B = torch.vstack((B, dhf))
                    C = torch.cat((C, child_bounds))
                    active_cut_a = torch.cat((active_cut_a, child_cut_a), dim=0)
                    active_cut_b = torch.cat((active_cut_b, child_cut_b), dim=0)
                    active_cut_mask = torch.cat((active_cut_mask, child_cut_mask), dim=0)

            if _should_validate_cut_state(runtime_checks, initial=False):
                _validate_cut_state(
                    A,
                    B,
                    C,
                    active_cut_a,
                    active_cut_b,
                    active_cut_mask,
                    bound_tol,
                )
        else:
            tightened_lower, tightened_upper = tighten_boxes_via_constraints(
                new_A,
                new_B,
                constraints,
                passes=constraint_tightening_passes,
            )
            dlf, dhf = prune_domains(tightened_lower, tightened_upper)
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
        converged = len(A) == 0 or check_convergence(gub, current_lb, A, B)
        iteration += 1

        print(iteration, len(A), n, gub, current_lb)

    return current_place, interval_cost(current_place)
