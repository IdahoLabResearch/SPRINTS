"""Core branch-and-bound optimization loop."""

import torch

from utilities.utils import (
    _normalize_box_batch_2d,
    build_constraint_dependency_mask,
    build_domain_pruner,
    build_lower_bound_fn,
    flush_gpu_stats,
    get_convergence_checker,
    propagate_constraint_boxes,
    select_local_min_candidate,
    split_boxes_multidim,
    split_boxes_multidim_golden,
    stack_constraint_values,
    sympy_grad_lambdas,
    sympy_constraint_hessian_lambdas,
    sympy_constraint_jacobian_lambdas,
    sympy_hessian_lambdas,
)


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
    max_iterations: int = 5000,
    initial_gub: float = float("inf"),
    initial_incumbent: torch.Tensor | None = None,
):
    """Run the branch-and-bound search on the reduced Gibbs minimization problem."""
    check_convergence = get_convergence_checker(epsilon)
    device = X.lower.device
    dim = int(X.lower.numel())
    gub = torch.tensor(float(initial_gub), dtype=X.lower.dtype, device=device)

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
        grad_fn=grad_fn,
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
    A, B = _normalize_box_batch_2d(A, B, dim=dim)
    A, B = prune_domains(A, B)

    C = lower_bound_fn(A, B)

    # Warm-start: if an incumbent point is provided (e.g., projected from a
    # prior sub-problem), evaluate it and use as the initial GUB if it is
    # feasible and improves on initial_gub.  This MUST happen before initial
    # fathoming so the tighter GUB enables more boxes to be fathomed.
    if initial_incumbent is not None:
        inc = initial_incumbent.to(dtype=X.lower.dtype, device=device)
        inc = torch.clamp(inc, min=X.lower, max=X.upper)
        # Check feasibility before accepting as incumbent.
        if constraints is not None:
            cv = stack_constraint_values(constraints, inc)
            _tol = torch.as_tensor(
                max_constraint_violation, dtype=inc.dtype, device=device,
            )
            inc_feasible = torch.all(cv <= _tol)
        else:
            inc_feasible = torch.tensor(True, device=device)
        if inc_feasible:
            inc_value = interval_cost(inc)
            if inc_value < gub:
                gub = inc_value

    # Fathom initial boxes whose lower bound exceeds the (possibly
    # warm-started) GUB.  Without this, the first B&B iteration would
    # wastefully evaluate the full pipeline before discovering the boxes
    # are suboptimal.
    if len(C) > 0 and torch.isfinite(gub):
        initial_keep = C <= gub
        A = A[initial_keep]
        B = B[initial_keep]
        C = C[initial_keep]

    if len(C) == 0:
        # Every initial box was pruned — the feasible region is at most a
        # single point (the domain midpoint).  Evaluate it and return
        # immediately so the incumbent propagates to subsequent sub-problems.
        midpoint = (X.lower + X.upper) / 2
        value = interval_cost(midpoint)
        current_lb = value
        if return_lower_bound:
            if catch_feasible:
                feasible = midpoint.unsqueeze(0)
                return midpoint, value, current_lb, feasible
            return midpoint, value, current_lb
        if catch_feasible:
            feasible = midpoint.unsqueeze(0)
            return midpoint, value, feasible
        return midpoint, value

    converged = False
    # Use the warm-started incumbent as the initial point if available.
    if initial_incumbent is not None and torch.isfinite(gub):
        current_place = torch.clamp(
            initial_incumbent.to(dtype=X.lower.dtype, device=device),
            min=X.lower, max=X.upper,
        )
    else:
        current_place = ((A[0] + B[0]) / 2) if len(A) > 0 else (X.lower + X.upper) / 2
    current_lb = C.min()
    captured_feasible_points: list[torch.Tensor] = []
    its = 0
    # Accumulate fathomed stats as a GPU tensor; sync only at end.
    _fathomed_acc = torch.tensor(0, dtype=torch.long, device=device)
    _max_cv_tol = torch.as_tensor(
        max_constraint_violation, dtype=X.lower.dtype, device=device,
    )
    # Track gub finiteness as a Python bool to avoid GPU syncs.
    # Updated from the convergence sync at the end of each iteration.
    # One-iteration delay in enabling smear weights is harmless.
    _gub_is_finite = initial_gub != float("inf")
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

        # Incumbent update — entirely on GPU, no CPU sync required.
        # Evaluate cost and feasibility as tensors; use torch.where to
        # conditionally update gub and current_place without branching.
        if not isinstance(local_min, int):
            cv = stack_constraint_values(constraints, local_min)
            is_feasible = torch.all(cv <= _max_cv_tol)
            local_value = interval_cost(local_min)
            improved = is_feasible & (local_value < gub)
            gub = torch.where(improved, local_value, gub)
            current_place = torch.where(improved, local_min, current_place)

        keep_mask = torch.ones(len(C), dtype=torch.bool, device=C.device)
        keep_mask[selected_indices] = False
        keep_mask &= C <= gub
        kept_lower = A[keep_mask]
        kept_upper = B[keep_mask]
        kept_bounds = C[keep_mask]

        # Smear-factor branching: weight dimensions by |∂f/∂x_i| × width_i.
        # Active from iteration 1 — the gradient at the domain midpoint is a
        # valid signal for dimension sensitivity even before a feasible
        # incumbent exists.
        smear_weights: torch.Tensor | None = None
        if grad_fn is not None:
            try:
                with torch.no_grad():
                    g = grad_fn(*current_place.unbind(0))
                    if isinstance(g, (list, tuple)):
                        g = torch.stack([t.reshape(()) for t in g])
                    smear_weights = g.abs().detach()
            except Exception:
                pass

        new_A, new_B = split_boxes(
            selected_lower,
            selected_upper,
            split_dimensions,
            split_points,
            smear_weights=smear_weights,
        )
        new_A, new_B = _normalize_box_batch_2d(new_A, new_B, dim=dim)

        if len(new_A) > 0:
            pruned_lower, pruned_upper = prune_domains(new_A, new_B)
        else:
            pruned_lower = new_A
            pruned_upper = new_B

        # Post-branch constraint propagation: one affine/linear pass over the
        # child boxes tightens site-fraction simplex bounds before the
        # (expensive) McCormick lower-bound computation.
        if len(pruned_lower) > 0 and constraints is not None:
            prop_lower, prop_upper, prop_feasible = propagate_constraint_boxes(
                pruned_lower, pruned_upper, constraints
            )
            feasible_mask = prop_feasible
            pruned_lower = prop_lower[feasible_mask]
            pruned_upper = prop_upper[feasible_mask]

        if len(pruned_lower) > 0:
            # Always pass the incumbent as a second McCormick anchor — it is
            # clamped to each box inside compute_compiled_mc_lower_bounds, so
            # it is always valid.  Before a feasible point is found it is the
            # domain midpoint, which still produces a valid (if loose) cut.
            candidate_bounds = lower_bound_fn(
                pruned_lower, pruned_upper, incumbent=current_place,
            )
            if calphad_runtime is not None:
                calphad_stats = calphad_runtime.get("stats")
                base_bounds = getattr(lower_bound_fn, "last_base_bounds", None)
                improved_mask = getattr(lower_bound_fn, "last_relaxation_improved", None)
                if (
                    calphad_stats is not None
                    and base_bounds is not None
                    and improved_mask is not None
                ):
                    gub_finite = torch.isfinite(gub)  # stays on GPU
                    fathomed = (
                        gub_finite & improved_mask
                        & (base_bounds <= gub) & (candidate_bounds > gub)
                    )
                    _fathomed_acc = _fathomed_acc + fathomed.sum().to(torch.long)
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

        # Cap the frontier to prevent unbounded growth.  Only active once
        # a finite GUB exists — without a GUB the lower-bound ordering is
        # not meaningful for deciding which boxes to discard.
        _max_frontier = top_k_boxes * 4
        if _gub_is_finite and len(C) > _max_frontier:
            _keep_idx = torch.topk(C, k=_max_frontier, largest=False).indices
            A, B, C = A[_keep_idx], B[_keep_idx], C[_keep_idx]

        its += 1

        # --- Single GPU→CPU sync per iteration for convergence + logging ---
        if len(A) == 0:
            current_lb = gub
            converged = True
        else:
            current_lb = C.min()
            gap_converged = check_convergence(gub, current_lb, A, B)

            # Variable-width convergence: if every variable's total span
            # across the entire frontier is < epsilon, the solution is
            # determined to within epsilon regardless of the objective gap.
            frontier_lo = A.min(dim=0).values
            frontier_hi = B.max(dim=0).values
            frontier_widths = frontier_hi - frontier_lo
            width_converged = (frontier_widths < epsilon).all()

            # Batch all scalars into one transfer.
            _gap_t = torch.as_tensor(gap_converged, dtype=gub.dtype, device=device)
            _width_t = width_converged.to(dtype=gub.dtype)
            _info = torch.stack([current_lb, gub, _gap_t, _width_t])
            _info_cpu = _info.tolist()
            converged = bool(_info_cpu[2]) or bool(_info_cpu[3]) or its >= max_iterations
            # Update gub finiteness from the synced values — no extra sync.
            _gub_is_finite = _gub_is_finite or (_info_cpu[1] != float("inf"))
            if bool(_info_cpu[3]):
                print(
                    len(A), _info_cpu[0], _info_cpu[1],
                    f"[it={its}] CONVERGED (variable widths < {epsilon})"
                )
            else:
                print(len(A), _info_cpu[0], _info_cpu[1], f"[it={its}]")

    # Flush all GPU-resident stat accumulators in one batched sync.
    if calphad_runtime is not None:
        calphad_stats = calphad_runtime.get("stats")
        if calphad_stats is not None:
            # Inject loop-level accumulators into the dict before flushing.
            _gpu_acc = calphad_stats.setdefault
            _gpu_acc("_gpu_objective_relaxation_fathomed", _fathomed_acc)
            relaxation_acc = getattr(lower_bound_fn, "_relaxation_improved_acc", None)
            if relaxation_acc is not None:
                calphad_stats["_gpu_objective_relaxation_improved"] = relaxation_acc
            flush_gpu_stats(calphad_stats)

    # Print final variable ranges and objective range from the frontier.
    if len(A) > 0:
        final_lo = A.min(dim=0).values
        final_hi = B.max(dim=0).values
        final_widths = final_hi - final_lo
        _ranges_cpu = torch.stack([final_lo, final_hi, final_widths]).tolist()
        print(f"  final frontier: {len(A)} boxes")
        print(f"  objective range: [{float(C.min()):.6g}, {float(gub):.6g}]")
        for d in range(dim):
            print(f"  x[{d}]: [{_ranges_cpu[0][d]:.6g}, {_ranges_cpu[1][d]:.6g}]  width={_ranges_cpu[2][d]:.2e}")

    value = interval_cost(current_place)
    if catch_feasible:
        if captured_feasible_points:
            feasible_points = torch.cat(captured_feasible_points, dim=0)
        else:
            feasible_points = torch.empty((0, dim), dtype=X.lower.dtype, device=X.lower.device)
    if return_lower_bound:
        if catch_feasible:
            return current_place, value, current_lb, feasible_points
        return current_place, value, current_lb
    if catch_feasible:
        return current_place, value, feasible_points
    return current_place, value
