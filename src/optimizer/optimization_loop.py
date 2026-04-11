"""Core branch-and-bound optimization loop."""

import torch

from utilities.utils import (
    build_constraint_dependency_mask,
    build_domain_pruner,
    build_lower_bound_fn,
    get_convergence_checker,
    point_is_feasible,
    select_local_min_candidate,
    split_boxes_multidim,
    split_boxes_multidim_golden,
    sympy_grad_lambdas,
    sympy_constraint_hessian_lambdas,
    sympy_constraint_jacobian_lambdas,
    sympy_hessian_lambdas,
)


def _normalize_box_batch(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep propagated boxes in the 2D batch layout expected by the loop."""
    if lower.ndim == 1:
        if lower.numel() == 0:
            return lower.reshape(0, dim), upper.reshape(0, dim)
        return lower.unsqueeze(0), upper.unsqueeze(0)
    return lower, upper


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
    initial_split_points: int | None = None,
    initial_split_strategy: str = "uniform",
    split_strategy: str = "golden",
    top_k_boxes: int = 2000,
    npoints: int = 100,
    bound_method: str = "mccormick",
    mc_backend: str = "auto",
    grad_fn=None,
    hessian_fn=None,
    constraint_jacobian_fn=None,
    constraint_hessian_fn=None,
    constraint_dependency_mask: torch.Tensor | None = None,
    catch_feasible: bool = False,
    return_lower_bound: bool = False,
):
    """Run the branch-and-bound search on the reduced Gibbs minimization problem."""
    check_convergence = get_convergence_checker(epsilon)
    device = X.lower.device
    dim = int(X.lower.numel())
    gub = torch.tensor(float("inf"), dtype=X.lower.dtype, device=device)

    if grad_fn is None:
        _, grad_fn = sympy_grad_lambdas(sp_function, sp_symbols)
    if hessian_fn is None:
        _, hessian_fn = sympy_hessian_lambdas(sp_function, sp_symbols)
    if constraints is not None and constraint_jacobian_fn is None:
        constraint_exprs = getattr(constraints, "constraint_exprs", None)
        constraint_symbols = getattr(constraints, "constraint_symbols", None)
        if constraint_exprs is not None and constraint_symbols is not None:
            _, constraint_jacobian_fn = sympy_constraint_jacobian_lambdas(
                constraint_exprs,
                constraint_symbols,
            )
    if constraints is not None and constraint_hessian_fn is None:
        constraint_exprs = getattr(constraints, "constraint_exprs", None)
        constraint_symbols = getattr(constraints, "constraint_symbols", None)
        if constraint_exprs is not None and constraint_symbols is not None:
            _, constraint_hessian_fn = sympy_constraint_hessian_lambdas(
                constraint_exprs,
                constraint_symbols,
            )
    if constraint_dependency_mask is None:
        constraint_dependency_mask = build_constraint_dependency_mask(
            constraint_map,
            dim=len(sp_symbols),
            device=device,
        )
    else:
        constraint_dependency_mask = constraint_dependency_mask.to(
            device=device,
            dtype=torch.bool,
        )
    mins, maxes = X.lower, X.upper

    # Pure derivative pruning with no active constraints can eliminate the
    # entire initial frontier for simple monotone objectives. Keep the helper
    # behavior available in `rule_out_domains(...)`, but avoid wiring that
    # pruning mode into the continuous optimizer unless constraints are present.
    active_grad_fn = grad_fn if constraints is not None else None

    prune_domains = build_domain_pruner(
        grad_fn=active_grad_fn,
        constraints=constraints,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
        use_mccormick=(bound_method == "mccormick"),
    )
    calphad_runtime = getattr(interval_cost, "calphad_runtime", None)
    mc_stats = None
    if calphad_runtime is not None and bound_method == "mccormick":
        mc_stats = calphad_runtime.setdefault("mc_stats", {})
    lower_bound_fn = build_lower_bound_fn(
        interval_cost,
        bound_method=bound_method,
        mc_backend=mc_backend,
        mc_stats=mc_stats,
    )
    def _resolve_splitter(strategy: str):
        if strategy == "uniform":
            return split_boxes_multidim
        if strategy == "golden":
            return split_boxes_multidim_golden
        raise ValueError(
            f"Unsupported split strategy {strategy!r}. Expected 'golden' or 'uniform'."
        )

    root_split_boxes = _resolve_splitter(initial_split_strategy)
    split_boxes = _resolve_splitter(split_strategy)

    root_split_points = (
        split_points if initial_split_points is None else initial_split_points
    )

    A, B = root_split_boxes(
        mins,
        maxes,
        n=split_dimensions,
        split_points=root_split_points,
    )
    A, B = _normalize_box_batch(A, B, dim=dim)
    A, B = prune_domains(A, B)

    C = lower_bound_fn(A, B)

    if len(C) == 0:
        raise RuntimeError("No candidate boxes remain after the initial pruning pass.")

    converged = False
    current_place = ((A[0] + B[0]) / 2) if len(A) > 0 else (X.lower + X.upper) / 2
    current_lb = C.min()
    captured_feasible_points: list[torch.Tensor] = []
    its = 0
    while not converged:
        k = min(top_k_boxes, len(C))

        selected_indices = torch.topk(C, k=k, largest=False).indices
        selected_lower = A[selected_indices]
        selected_upper = B[selected_indices]

        local_result = select_local_min_candidate(
            optimizer_rule=optimizer_rule,
            selected_lower=selected_lower,
            selected_upper=selected_upper,
            interval_cost=interval_cost,
            constraints=constraints,
            max_constraint_violation=max_constraint_violation,
            npoints=npoints,
            catch_feasible=catch_feasible,
            grad_fn=grad_fn,
            hessian_fn=hessian_fn,
            constraint_jacobian_fn=constraint_jacobian_fn,
            constraint_hessian_fn=constraint_hessian_fn,
            integer_mask=None,
            sampling_batch_target_bytes=None,
        )
        if catch_feasible:
            local_min, feasible_points = local_result
            if feasible_points.numel() > 0:
                captured_feasible_points.append(feasible_points)
        else:
            local_min = local_result

        if not isinstance(local_min, int) and point_is_feasible(
            local_min,
            constraints,
            max_constraint_violation,
        ):
            local_value = interval_cost(local_min)
            if bool(local_value < gub):
                gub = local_value
                current_place = local_min

        keep_mask = torch.ones(len(C), dtype=torch.bool, device=C.device)
        keep_mask[selected_indices] = False
        keep_mask &= C <= gub
        kept_lower = A[keep_mask]
        kept_upper = B[keep_mask]
        kept_bounds = C[keep_mask]

        new_A, new_B = split_boxes(
            selected_lower,
            selected_upper,
            split_dimensions,
            split_points,
        )
        new_A, new_B = _normalize_box_batch(new_A, new_B, dim=dim)

        if len(new_A) > 0:
            pruned_lower, pruned_upper = prune_domains(new_A, new_B)
        else:
            pruned_lower = new_A
            pruned_upper = new_B

        if len(pruned_lower) > 0:
            candidate_bounds = lower_bound_fn(pruned_lower, pruned_upper)
            if calphad_runtime is not None:
                calphad_stats = calphad_runtime.get("stats")
                base_bounds = getattr(lower_bound_fn, "last_base_bounds", None)
                improved_mask = getattr(lower_bound_fn, "last_relaxation_improved", None)
                if (
                    calphad_stats is not None
                    and base_bounds is not None
                    and improved_mask is not None
                    and torch.isfinite(gub)
                ):
                    fathomed = improved_mask & (base_bounds <= gub) & (candidate_bounds > gub)
                    calphad_stats["objective_relaxation_fathomed"] += int(
                        fathomed.sum().item()
                    )
            candidate_keep = candidate_bounds <= gub
            candidate_lower = pruned_lower[candidate_keep]
            candidate_upper = pruned_upper[candidate_keep]
            candidate_bounds = candidate_bounds[candidate_keep]
        else:
            candidate_lower = pruned_lower
            candidate_upper = pruned_upper
            candidate_bounds = torch.empty((0,), dtype=C.dtype, device=C.device)

        if len(kept_lower) == 0:
            A, B, C = candidate_lower, candidate_upper, candidate_bounds
        elif len(candidate_lower) == 0:
            A, B, C = kept_lower, kept_upper, kept_bounds
        else:
            A = torch.cat((kept_lower, candidate_lower), dim=0)
            B = torch.cat((kept_upper, candidate_upper), dim=0)
            C = torch.cat((kept_bounds, candidate_bounds), dim=0)
        its+= 1
        current_lb = C.min() if len(C) > 0 else gub
        converged = len(A) == 0 or check_convergence(gub, current_lb, A, B) or its == 150
        print(len(A),current_lb,gub)
    value = interval_cost(current_place)
    if catch_feasible:
        if captured_feasible_points:
            feasible_points = torch.cat(captured_feasible_points, dim=0)
        else:
            feasible_points = torch.empty((0, dim), dtype=X.lower.dtype)
    if return_lower_bound:
        if catch_feasible:
            return current_place, value, current_lb, feasible_points
        return current_place, value, current_lb
    if catch_feasible:
        return current_place, value, feasible_points
    return current_place, value
