"""Core mixed-integer branch-and-bound optimization loop.

This MINLP implementation is intentionally correctness-first. It reuses the
project's interval and McCormick lower bounds, samples feasible incumbents,
adds integer-aware branching, and can opportunistically apply interval
constraint pruning plus derivative-based domain pruning on continuous
coordinates when the problem definition supports it.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import torch

from interval_analysis import IntervalTensor
from utilities.utils import (
    _normalize_box_batch_2d,
    active_variable_diameters,
    build_domain_pruner,
    build_lower_bound_fn,
    create_tensor_tuple,
    feasibility_via_points,
    propagate_constraint_boxes,
    select_newton_min_candidate,
    stack_constraint_values,
)

SMALL_INTEGER_ENUMERATION_WIDTH = -1


def _extract_affine_metadata(
    constraints: Callable,
    *,
    dim: int,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> None:
    """Probe the constraint callable to detect and attach affine structure.

    For each constraint row ``g_i(x) <= 0``, independently test whether it is
    affine by evaluating at the domain midpoint, axis-shifted probes, and a
    random verification point.  Rows that pass the affinity check are attached
    as ``affine_a`` and ``affine_b`` on the callable; non-affine rows are
    skipped.  This enables ``propagate_constraint_boxes`` to tighten box
    bounds using the detected linear structure even when other constraints are
    nonlinear.

    Modifies ``constraints`` in-place (attaches attributes).  Does nothing if
    metadata already exists.
    """
    if constraints is None:
        return
    if getattr(constraints, "affine_a", None) is not None:
        return
    if getattr(constraints, "linear_a_ub", None) is not None:
        return

    dtype = lower.dtype
    device = lower.device
    mid = ((lower + upper) / 2).reshape(-1)

    # Evaluate at midpoint.
    try:
        g0 = constraints(mid)
    except Exception:
        return
    if not isinstance(g0, torch.Tensor):
        try:
            g0 = torch.as_tensor(g0, dtype=dtype, device=device)
        except Exception:
            return
    g0 = g0.reshape(-1).to(dtype=dtype, device=device).detach()
    m = g0.numel()
    if m == 0:
        return

    # Probe each dimension: shift midpoint by a small delta along axis j.
    delta = (upper - lower).reshape(-1).clamp(min=1e-10) * 0.1
    a_full = torch.zeros((m, dim), dtype=dtype, device=device)

    for j in range(dim):
        probe = mid.clone()
        probe[j] = probe[j] + delta[j]
        try:
            gj = constraints(probe)
        except Exception:
            return
        if not isinstance(gj, torch.Tensor):
            try:
                gj = torch.as_tensor(gj, dtype=dtype, device=device)
            except Exception:
                return
        gj = gj.reshape(-1).to(dtype=dtype, device=device).detach()
        if gj.numel() != m:
            return
        a_full[:, j] = (gj - g0) / delta[j]

    b_full = g0 - a_full @ mid

    # Per-row affinity verification at a random point.
    test_point = lower.reshape(-1) + torch.rand(dim, dtype=dtype, device=device) * (upper - lower).reshape(-1)
    try:
        g_test = constraints(test_point)
    except Exception:
        return
    if not isinstance(g_test, torch.Tensor):
        try:
            g_test = torch.as_tensor(g_test, dtype=dtype, device=device)
        except Exception:
            return
    g_test = g_test.reshape(-1).to(dtype=dtype, device=device).detach()
    if g_test.numel() != m:
        return

    predicted = a_full @ test_point + b_full
    residuals = (g_test - predicted).abs()
    # Per-row tolerance: relative to constraint magnitude + absolute floor.
    row_scale = torch.maximum(g0.abs(), (a_full @ mid + b_full).abs()).clamp(min=1.0)
    affine_mask = residuals < row_scale * 1e-6 + 1e-10

    n_affine = int(affine_mask.sum().item())
    if n_affine == 0:
        return

    # Extract only the affine rows, and record whether that subset covers the
    # full constraint system. Downstream point-feasibility code must never
    # treat a partial affine subset as the complete constraint map.
    constraints.affine_a = a_full[affine_mask]
    constraints.affine_b = b_full[affine_mask]
    constraints.affine_constraint_count = m
    constraints.affine_covers_all_constraints = (n_affine == m)


def _normalize_integer_mask(
    integer_indices: Sequence[int] | torch.Tensor | None,
    *,
    dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a dense boolean mask identifying integer-valued coordinates."""
    mask = torch.zeros((dim,), dtype=torch.bool, device=device)
    if integer_indices is None:
        return mask

    if isinstance(integer_indices, torch.Tensor):
        tensor = integer_indices.to(device=device).reshape(-1)
        if tensor.dtype == torch.bool:
            if tensor.numel() != dim:
                raise ValueError(
                    f"Boolean integer mask must have length {dim}, got {tensor.numel()}."
                )
            return tensor.clone()
        indices = tensor.to(dtype=torch.long)
    else:
        raw_values = list(integer_indices)
        if len(raw_values) == dim and all(isinstance(value, bool) for value in raw_values):
            return torch.as_tensor(raw_values, dtype=torch.bool, device=device)
        indices = torch.as_tensor(raw_values, dtype=torch.long, device=device)

    if indices.numel() == 0:
        return mask
    if torch.any(indices < 0) or torch.any(indices >= dim):
        raise ValueError(
            f"integer_indices must lie in [0, {dim - 1}] for dim={dim}, got {indices.tolist()}"
        )
    mask[indices] = True
    return mask



def _constraint_lower_matrix(values, *, num_boxes: int) -> torch.Tensor:
    """Normalize interval constraint evaluations into shape `(m, num_boxes)`."""
    if isinstance(values, IntervalTensor):
        raw = values.lower
    elif isinstance(values, torch.Tensor):
        raw = values
    elif isinstance(values, (tuple, list)):
        outputs = tuple(values)
        if len(outputs) == 0:
            return torch.empty((0, num_boxes))
        first = outputs[0]
        if isinstance(first, IntervalTensor):
            like = first.lower
            raw = torch.stack(
                tuple(
                    value.lower
                    if isinstance(value, IntervalTensor)
                    else torch.full_like(like, float(value))
                    for value in outputs
                ),
                dim=0,
            )
        else:
            like = first if isinstance(first, torch.Tensor) else torch.as_tensor(first)
            raw = torch.stack(
                tuple(
                    value
                    if isinstance(value, torch.Tensor)
                    else torch.full_like(like, float(value))
                    for value in outputs
                ),
                dim=0,
            )
    else:
        raise TypeError(f"Unsupported constraint output type: {type(values)!r}")

    if raw.ndim == 0:
        return raw.reshape(1, 1)
    if raw.ndim == 1:
        if num_boxes == 1:
            return raw.reshape(-1, 1)
        return raw.reshape(1, -1)
    if raw.shape[-1] == num_boxes:
        return raw.reshape(-1, num_boxes)
    if raw.shape[0] == num_boxes:
        return raw.transpose(0, 1).reshape(-1, num_boxes)
    return raw.reshape(-1, num_boxes)


def _constraint_upper_matrix(values, *, num_boxes: int) -> torch.Tensor:
    """Normalize interval constraint uppers into shape `(m, num_boxes)`."""
    if isinstance(values, IntervalTensor):
        raw = values.upper
    elif isinstance(values, torch.Tensor):
        raw = values
    elif isinstance(values, (tuple, list)):
        outputs = tuple(values)
        if len(outputs) == 0:
            return torch.empty((0, num_boxes))
        first = outputs[0]
        if isinstance(first, IntervalTensor):
            like = first.upper
            raw = torch.stack(
                tuple(
                    value.upper
                    if isinstance(value, IntervalTensor)
                    else torch.full_like(like, float(value))
                    for value in outputs
                ),
                dim=0,
            )
        else:
            like = first if isinstance(first, torch.Tensor) else torch.as_tensor(first)
            raw = torch.stack(
                tuple(
                    value
                    if isinstance(value, torch.Tensor)
                    else torch.full_like(like, float(value))
                    for value in outputs
                ),
                dim=0,
            )
    else:
        raise TypeError(f"Unsupported constraint output type: {type(values)!r}")

    if raw.ndim == 0:
        return raw.reshape(1, 1)
    if raw.ndim == 1:
        if num_boxes == 1:
            return raw.reshape(-1, 1)
        return raw.reshape(1, -1)
    if raw.shape[-1] == num_boxes:
        return raw.reshape(-1, num_boxes)
    if raw.shape[0] == num_boxes:
        return raw.transpose(0, 1).reshape(-1, num_boxes)
    return raw.reshape(-1, num_boxes)


def _constraint_value_matrix(values: torch.Tensor, *, num_points: int) -> torch.Tensor:
    """Normalize pointwise constraint values into shape `(m, num_points)`."""
    if values.ndim == 0:
        return values.reshape(1, 1)
    if values.ndim == 1:
        if num_points == 1:
            return values.reshape(-1, 1)
        return values.reshape(1, -1)
    if values.shape[-1] == num_points:
        return values.reshape(-1, num_points)
    if values.shape[0] == num_points:
        return values.transpose(0, 1).reshape(-1, num_points)
    return values.reshape(-1, num_points)


def _canonicalize_integer_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project integer-variable bounds to their integer hulls."""
    out_lower = lower.clone()
    out_upper = upper.clone()

    if bool(integer_mask.any().item()):
        idx = torch.nonzero(integer_mask, as_tuple=False).flatten()
        out_lower[:, idx] = torch.ceil(out_lower[:, idx])
        out_upper[:, idx] = torch.floor(out_upper[:, idx])

    tol = torch.full(
        (),
        100.0 * torch.finfo(out_lower.dtype).eps,
        dtype=out_lower.dtype,
        device=out_lower.device,
    )
    feasible_mask = torch.all(out_lower <= (out_upper + tol), dim=1)
    return out_lower, out_upper, feasible_mask


def _filter_by_interval_constraints(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    constraints: Callable | None,
    max_constraint_violation: float,
    return_keep_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop boxes that are interval-certifiably infeasible for `g(x) <= 0`."""
    if len(lower) == 0 or constraints is None:
        if return_keep_mask:
            keep_mask = torch.ones((len(lower),), dtype=torch.bool, device=lower.device)
            return lower, upper, keep_mask
        return lower, upper

    try:
        values = constraints(create_tensor_tuple(lower, upper))
    except (AttributeError, NotImplementedError, TypeError):
        if return_keep_mask:
            keep_mask = torch.ones((len(lower),), dtype=torch.bool, device=lower.device)
            return lower, upper, keep_mask
        return lower, upper

    if values is None:
        if return_keep_mask:
            keep_mask = torch.ones((len(lower),), dtype=torch.bool, device=lower.device)
            return lower, upper, keep_mask
        return lower, upper

    lowered = _constraint_lower_matrix(values, num_boxes=lower.shape[0])
    tol = torch.as_tensor(
        max_constraint_violation,
        dtype=lowered.dtype,
        device=lowered.device,
    )
    keep_mask = torch.all(lowered <= tol, dim=0)
    kept_lower = lower[keep_mask]
    kept_upper = upper[keep_mask]
    if return_keep_mask:
        return kept_lower, kept_upper, keep_mask
    return kept_lower, kept_upper


def _objective_value_vector(
    values,
    *,
    count: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize objective point evaluations into a flat vector of length `count`."""
    if isinstance(values, IntervalTensor):
        raw = values.lower
    elif isinstance(values, torch.Tensor):
        raw = values
    else:
        raw = torch.as_tensor(values, dtype=dtype, device=device)
    vector = raw.to(dtype=dtype, device=device).reshape(-1)
    if vector.numel() != count:
        raise ValueError(f"Expected {count} objective values, got {vector.numel()}.")
    return vector


def _objective_interval_vectors(
    values,
    *,
    count: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize interval objective evaluations into flat lower/upper vectors."""
    if isinstance(values, IntervalTensor):
        lower = values.lower.to(dtype=dtype, device=device).reshape(-1)
        upper = values.upper.to(dtype=dtype, device=device).reshape(-1)
    elif isinstance(values, torch.Tensor):
        lower = values.to(dtype=dtype, device=device).reshape(-1)
        upper = lower.clone()
    else:
        scalar = torch.as_tensor(values, dtype=dtype, device=device).reshape(-1)
        lower = scalar
        upper = scalar.clone()
    if lower.numel() != count or upper.numel() != count:
        raise ValueError(
            f"Expected {count} interval objective values, got ({lower.numel()}, {upper.numel()})."
        )
    return lower, upper


def _recover_frontier_midpoint_incumbent(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    interval_cost: Callable,
    constraints: Callable | None,
    max_constraint_violation: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Try to recover one feasible incumbent from the final frontier midpoints."""
    if len(lower) == 0:
        return None, None, 0

    canonical_lower, canonical_upper, hull_feasible = _canonicalize_integer_bounds(
        lower,
        upper,
        integer_mask=integer_mask,
    )
    if not bool(hull_feasible.any().item()):
        return None, None, 0

    candidate_lower = canonical_lower[hull_feasible]
    candidate_upper = canonical_upper[hull_feasible]
    midpoint_points = (candidate_lower + candidate_upper) / 2.0
    if bool(integer_mask.any().item()):
        int_idx = torch.nonzero(integer_mask, as_tuple=False).flatten()
        midpoint_points[:, int_idx] = torch.round(midpoint_points[:, int_idx])
        midpoint_points[:, int_idx] = torch.minimum(
            torch.maximum(midpoint_points[:, int_idx], candidate_lower[:, int_idx]),
            candidate_upper[:, int_idx],
        )

    if constraints is None:
        feasible_mask = torch.ones(
            (midpoint_points.shape[0],),
            dtype=torch.bool,
            device=midpoint_points.device,
        )
    else:
        values = stack_constraint_values(constraints, midpoint_points.transpose(0, 1))
        if isinstance(values, IntervalTensor):
            values = values.lower
        values = _constraint_value_matrix(values, num_points=midpoint_points.shape[0]).to(
            dtype=midpoint_points.dtype,
            device=midpoint_points.device,
        )
        tol = torch.as_tensor(
            max_constraint_violation,
            dtype=values.dtype,
            device=values.device,
        )
        feasible_mask = torch.all(values <= tol, dim=0)

    feasible_count = int(feasible_mask.sum().item())
    if feasible_count == 0:
        return None, None, 0

    all_costs = _objective_value_vector(
        interval_cost(midpoint_points.transpose(0, 1)),
        count=midpoint_points.shape[0],
        dtype=midpoint_points.dtype,
        device=midpoint_points.device,
    )
    inf_value = torch.full((), float("inf"), dtype=all_costs.dtype, device=all_costs.device)
    all_costs = torch.where(feasible_mask & torch.isfinite(all_costs), all_costs, inf_value)
    best_idx = all_costs.argmin(dim=0)
    best_cost = all_costs[best_idx]
    if not bool(torch.isfinite(best_cost).item()):
        return None, None, feasible_count
    return midpoint_points[best_idx], best_cost, feasible_count


def _compute_frontier_objective_interval(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    interval_cost: Callable,
    current_lb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return one objective interval covering the remaining active frontier."""
    if len(lower) == 0:
        return None

    try:
        values = interval_cost(create_tensor_tuple(lower, upper))
    except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return None

    lower_vec, upper_vec = _objective_interval_vectors(
        values,
        count=lower.shape[0],
        dtype=lower.dtype,
        device=lower.device,
    )
    finite_mask = torch.isfinite(upper_vec)
    if not bool(finite_mask.any().item()):
        return None

    upper_bound = upper_vec[finite_mask].min()
    lower_bound = current_lb
    if not bool(torch.isfinite(lower_bound).item()):
        lower_bound = lower_vec[finite_mask].min()
    upper_bound = torch.maximum(upper_bound, lower_bound)
    return lower_bound, upper_bound


def _compute_frontier_hull_objective_interval(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    interval_cost: Callable,
    current_lb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return one objective interval over the global hull of the active frontier."""
    if len(lower) == 0:
        return None

    hull_lower = lower.min(dim=0).values.unsqueeze(0)
    hull_upper = upper.max(dim=0).values.unsqueeze(0)
    try:
        values = interval_cost(create_tensor_tuple(hull_lower, hull_upper))
    except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return None

    lower_vec, upper_vec = _objective_interval_vectors(
        values,
        count=1,
        dtype=lower.dtype,
        device=lower.device,
    )
    lower_bound = current_lb
    if not bool(torch.isfinite(lower_bound).item()):
        lower_bound = lower_vec[0]
    upper_bound = upper_vec[0]
    if not bool(torch.isfinite(upper_bound).item()):
        return None
    upper_bound = torch.maximum(upper_bound, lower_bound)
    return lower_bound, upper_bound


def _expand_small_integer_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    max_enumeration_width: int = SMALL_INTEGER_ENUMERATION_WIDTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enumerate tiny integer spans into singleton-value boxes.

    Any integer coordinate with width 1 or 2 already contains only 2 or 3
    feasible integer values after canonicalization. Expanding those values
    eagerly prevents the solver from repeatedly rediscovering the same small
    integer intervals while continuing to branch on the continuous coordinates.
    """
    if max_enumeration_width < 1:
        return lower, upper
    if len(lower) == 0 or not bool(integer_mask.any().item()):
        return lower, upper

    integer_idx = torch.nonzero(integer_mask, as_tuple=False).flatten()
    widths = upper - lower
    small_integer_mask = (
        (widths[:, integer_idx] > 0.0)
        & (widths[:, integer_idx] <= float(max_enumeration_width))
    )
    if not bool(small_integer_mask.any().item()):
        return lower, upper

    expanded_lower = lower
    expanded_upper = upper

    for dim_idx in integer_idx.tolist():
        dim_width = expanded_upper[:, dim_idx] - expanded_lower[:, dim_idx]
        expand_mask = (dim_width > 0.0) & (dim_width <= float(max_enumeration_width))
        if not bool(expand_mask.any().item()):
            continue

        counts = torch.ones(
            (expanded_lower.shape[0],),
            dtype=torch.long,
            device=expanded_lower.device,
        )
        counts[expand_mask] = dim_width[expand_mask].to(dtype=torch.long) + 1

        repeated_lower = expanded_lower.repeat_interleave(counts, dim=0)
        repeated_upper = expanded_upper.repeat_interleave(counts, dim=0)

        source_indices = torch.repeat_interleave(
            torch.arange(expanded_lower.shape[0], device=expanded_lower.device),
            counts,
        )
        repeated_expand_mask = expand_mask[source_indices]
        if bool(repeated_expand_mask.any().item()):
            segment_starts = torch.cumsum(counts, dim=0) - counts
            local_offsets = torch.arange(
                repeated_lower.shape[0],
                dtype=torch.long,
                device=expanded_lower.device,
            ) - torch.repeat_interleave(segment_starts, counts)
            enumerated_values = (
                expanded_lower[source_indices, dim_idx]
                + local_offsets.to(dtype=expanded_lower.dtype)
            )
            repeated_lower[repeated_expand_mask, dim_idx] = enumerated_values[
                repeated_expand_mask
            ]
            repeated_upper[repeated_expand_mask, dim_idx] = enumerated_values[
                repeated_expand_mask
            ]

        expanded_lower = repeated_lower
        expanded_upper = repeated_upper

    return expanded_lower, expanded_upper


def _filter_box_batch(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    constraints: Callable | None,
    domain_pruner: Callable | None = None,
    max_constraint_violation: float,
    return_keep_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the MINLP-safe box filters used everywhere in the loop."""
    original_count = lower.shape[0]
    lower, upper, feasible_mask = _canonicalize_integer_bounds(
        lower,
        upper,
        integer_mask=integer_mask,
    )
    lower = lower[feasible_mask]
    upper = upper[feasible_mask]
    if SMALL_INTEGER_ENUMERATION_WIDTH >= 1:
        if return_keep_mask:
            raise RuntimeError(
                "return_keep_mask=True is unsupported when small integer enumeration is enabled."
            )
        lower, upper = _expand_small_integer_boxes(
            lower,
            upper,
            integer_mask=integer_mask,
        )
    if domain_pruner is not None:
        pruned = domain_pruner(lower, upper)
        if not isinstance(pruned, tuple) or len(pruned) not in (2, 3):
            raise RuntimeError("Domain pruner must return (lower, upper) or (lower, upper, keep_mask).")
        if return_keep_mask:
            if len(pruned) != 3:
                raise RuntimeError(
                    "return_keep_mask=True requires a domain pruner that returns keep_mask."
                )
            kept_lower, kept_upper, inner_keep_mask = pruned
            keep_mask = torch.zeros((original_count,), dtype=torch.bool, device=lower.device)
            keep_mask[feasible_mask] = inner_keep_mask
            return kept_lower, kept_upper, keep_mask
        if len(pruned) == 3:
            kept_lower, kept_upper, _ = pruned
            return kept_lower, kept_upper
        return pruned
    if return_keep_mask:
        kept_lower, kept_upper, inner_keep_mask = _filter_by_interval_constraints(
            lower,
            upper,
            constraints=constraints,
            max_constraint_violation=max_constraint_violation,
            return_keep_mask=True,
        )
        keep_mask = torch.zeros((original_count,), dtype=torch.bool, device=lower.device)
        keep_mask[feasible_mask] = inner_keep_mask
        return kept_lower, kept_upper, keep_mask
    return _filter_by_interval_constraints(
        lower,
        upper,
        constraints=constraints,
        max_constraint_violation=max_constraint_violation,
    )


def _resolve_constraint_dependency_mask(
    constraints: Callable | None,
    *,
    dim: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Recover a variable-to-constraint dependency mask when metadata exists."""
    if constraints is None:
        return None

    affine_a = getattr(constraints, "affine_a", None)
    if affine_a is None:
        return None
    if not bool(getattr(constraints, "affine_covers_all_constraints", False)):
        return None

    matrix = torch.as_tensor(affine_a, device=device)
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(0)
    if matrix.ndim != 2 or matrix.shape[1] != dim:
        return None
    return (matrix != 0).transpose(0, 1)


def _boxes_splittable(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    continuous_tolerance: float,
) -> torch.Tensor:
    """Return which boxes still admit valid mixed-variable branching."""
    if len(lower) == 0:
        return torch.zeros((0,), dtype=torch.bool, device=lower.device)

    widths = upper - lower
    integer_columns = integer_mask.unsqueeze(0)
    integer_branchable = integer_columns & (widths >= 1.0)
    continuous_branchable = (~integer_columns) & (widths > float(continuous_tolerance))
    return torch.any(integer_branchable | continuous_branchable, dim=1)


def _continuous_cut(lower: torch.Tensor, upper: torch.Tensor, *, strategy: str) -> torch.Tensor:
    """Return the continuous split point for one box column."""
    if strategy in ("uniform", "smear"):
        return (lower + upper) / 2.0
    if strategy == "golden":
        tau = torch.tensor(
            (math.sqrt(5.0) - 1.0) / 2.0,
            dtype=lower.dtype,
            device=lower.device,
        )
        return lower + tau * (upper - lower)
    raise ValueError(
        f"Unsupported split strategy {strategy!r}. Expected 'golden', 'uniform', or 'smear'."
    )


def _resolve_split_points(
    *,
    strategy: str,
    split_points: int,
    argument_name: str,
) -> int:
    """Validate split-point settings for the requested strategy."""
    resolved = max(int(split_points), 1)
    if strategy in ("uniform", "smear"):
        return resolved
    if strategy == "golden":
        if resolved != 1:
            raise ValueError(
                f"{argument_name} must be 1 when split strategy is 'golden'."
            )
        return resolved
    raise ValueError(
        f"Unsupported split strategy {strategy!r}. Expected 'golden', 'uniform', or 'smear'."
    )


def _gradient_smear_scores(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    grad_fn: Callable | None,
) -> torch.Tensor | None:
    """Compute batched smear scores `width * max(|grad|)` for active boxes.

    This is the standard smear-branching idea adapted to the current GPU-friendly
    tensor layout: estimate how much the objective can vary over each coordinate
    by combining interval width with interval gradient magnitude.
    """
    if grad_fn is None or len(lower) == 0:
        return None

    try:
        grad_values = grad_fn(*create_tensor_tuple(lower, upper))
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        try:
            grad_values = grad_fn(create_tensor_tuple(lower, upper))
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            return None

    if isinstance(grad_values, IntervalTensor):
        grad_lower = grad_values.lower
        grad_upper = grad_values.upper
    elif isinstance(grad_values, torch.Tensor):
        grad_lower = grad_values
        grad_upper = grad_values
    elif isinstance(grad_values, (tuple, list)) and len(grad_values) > 0:
        like = lower[:, 0] if lower.ndim == 2 else lower
        stacked = torch.stack(
            tuple(
                value
                if isinstance(value, torch.Tensor)
                else torch.full_like(like, float(value))
                for value in grad_values
            ),
            dim=0,
        )
        if isinstance(stacked, IntervalTensor):
            grad_lower = stacked.lower
            grad_upper = stacked.upper
        else:
            grad_lower = stacked
            grad_upper = stacked
    else:
        return None

    if grad_lower.ndim == 1:
        grad_lower = grad_lower.reshape(-1, 1)
        grad_upper = grad_upper.reshape(-1, 1)
    if grad_lower.shape[0] == lower.shape[0] and grad_lower.shape[-1] != lower.shape[0]:
        grad_lower = grad_lower.transpose(0, 1)
        grad_upper = grad_upper.transpose(0, 1)
    if grad_lower.shape[-1] != lower.shape[0]:
        grad_lower = grad_lower.reshape(-1, lower.shape[0])
        grad_upper = grad_upper.reshape(-1, lower.shape[0])

    widths = (upper - lower).transpose(0, 1)
    grad_magnitude = torch.maximum(torch.abs(grad_lower), torch.abs(grad_upper))
    if grad_magnitude.shape != widths.shape:
        return None
    return (widths * grad_magnitude).transpose(0, 1)


def _split_integer_uniform_segments(
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    segments: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition integer hulls into nearly equal contiguous integer segments."""
    integer_count = (hi - lo + 1.0).clamp_min(0.0)
    codes = torch.arange(segments, dtype=lo.dtype, device=lo.device)

    child_lower = lo.unsqueeze(1) + torch.floor(integer_count.unsqueeze(1) * codes / segments)
    child_upper = (
        lo.unsqueeze(1)
        + torch.floor(integer_count.unsqueeze(1) * (codes + 1.0) / segments)
        - 1.0
    )
    return child_lower, child_upper


def _split_continuous_uniform_segments(
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    segments: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition continuous intervals into equal-width uniform segments."""
    codes = torch.arange(segments, dtype=lo.dtype, device=lo.device)
    segment_width = (hi - lo) / segments
    child_lower = lo.unsqueeze(1) + segment_width.unsqueeze(1) * codes
    child_upper = child_lower + segment_width.unsqueeze(1)
    return child_lower, child_upper


def _split_once_mixed(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    strategy: str,
    split_points: int,
    grad_fn: Callable | None = None,
    continuous_tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each eligible box along one branchable dimension in one batched pass."""
    if len(lower) == 0:
        return lower, upper

    widths = upper - lower
    integer_columns = integer_mask.unsqueeze(0)
    branchable = (integer_columns & (widths >= 1.0)) | (
        (~integer_columns) & (widths > float(continuous_tolerance))
    )
    if not bool(branchable.any().item()):
        return lower, upper

    neg_inf = torch.full_like(widths, float("-inf"))
    if strategy == "smear":
        smear_scores = _gradient_smear_scores(
            lower,
            upper,
            grad_fn=grad_fn,
        )
        if smear_scores is not None:
            split_scores = torch.where(branchable, smear_scores, neg_inf)
        else:
            split_scores = torch.where(branchable, widths, neg_inf)
    else:
        split_scores = torch.where(branchable, widths, neg_inf)
    split_dims = torch.argmax(split_scores, dim=1)
    can_split = branchable.gather(1, split_dims.unsqueeze(1)).squeeze(1)
    if not bool(can_split.any().item()):
        return lower, upper

    keep_lower = lower[~can_split]
    keep_upper = upper[~can_split]

    split_lower = lower[can_split]
    split_upper = upper[can_split]
    split_dim_idx = split_dims[can_split]

    child_count = 2 if strategy == "golden" else max(int(split_points), 1) + 1
    child_lower = split_lower.repeat_interleave(child_count, dim=0)
    child_upper = split_upper.repeat_interleave(child_count, dim=0)

    child_row_idx = torch.arange(child_lower.shape[0], device=lower.device)
    child_dim_idx = split_dim_idx.repeat_interleave(child_count)
    lo = split_lower.gather(1, split_dim_idx.unsqueeze(1)).squeeze(1)
    hi = split_upper.gather(1, split_dim_idx.unsqueeze(1)).squeeze(1)

    if strategy == "golden":
        cut = _continuous_cut(lo, hi, strategy=strategy)
        child_codes = torch.arange(2, device=lower.device).repeat(split_lower.shape[0])
        repeated_cut = cut.repeat_interleave(2)
        left_mask = child_codes == 0
        right_mask = ~left_mask
        child_upper[child_row_idx[left_mask], child_dim_idx[left_mask]] = repeated_cut[left_mask]
        child_lower[child_row_idx[right_mask], child_dim_idx[right_mask]] = repeated_cut[right_mask]
    else:
        # Build all candidate child segments for the selected boxes at once,
        # then choose the integer or continuous partition row-wise.
        int_seg_lower, int_seg_upper = _split_integer_uniform_segments(
            lo,
            hi,
            segments=child_count,
        )
        cont_seg_lower, cont_seg_upper = _split_continuous_uniform_segments(
            lo,
            hi,
            segments=child_count,
        )
        is_integer = integer_mask[split_dim_idx].unsqueeze(1)
        seg_lower = torch.where(is_integer, int_seg_lower, cont_seg_lower).reshape(-1)
        seg_upper = torch.where(is_integer, int_seg_upper, cont_seg_upper).reshape(-1)
        child_lower[child_row_idx, child_dim_idx] = seg_lower
        child_upper[child_row_idx, child_dim_idx] = seg_upper

    if len(keep_lower) == 0:
        return child_lower, child_upper
    child_lower = torch.cat((keep_lower, child_lower), dim=0)
    child_upper = torch.cat((keep_upper, child_upper), dim=0)
    return child_lower, child_upper


def _split_boxes_mixed(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    n: int,
    strategy: str,
    split_points: int,
    grad_fn: Callable | None = None,
    continuous_tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply up to `n` rounds of one-dimension mixed splitting."""
    split_rounds = max(int(n), 0)
    child_lower = lower
    child_upper = upper
    for _ in range(split_rounds):
        next_lower, next_upper = _split_once_mixed(
            child_lower,
            child_upper,
            integer_mask=integer_mask,
            strategy=strategy,
            split_points=split_points,
            grad_fn=grad_fn,
            continuous_tolerance=continuous_tolerance,
        )
        if next_lower.shape == child_lower.shape and next_upper.shape == child_upper.shape:
            break
        child_lower, child_upper = next_lower, next_upper
    return child_lower, child_upper


def _draw_mixed_points(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    num_samples_per_box: int,
) -> torch.Tensor:
    """Draw uniformly distributed mixed-variable samples inside one box batch."""
    num_boxes, dim = lower.shape
    widths = upper - lower
    points = lower.unsqueeze(1) + torch.rand(
        (num_boxes, num_samples_per_box, dim),
        dtype=lower.dtype,
        device=lower.device,
    ) * widths.unsqueeze(1)

    if bool(integer_mask.any().item()):
        int_idx = torch.nonzero(integer_mask, as_tuple=False).flatten()
        int_lo = lower[:, None, int_idx]
        int_hi = upper[:, None, int_idx]
        span = (int_hi - int_lo + 1.0).clamp_min(1.0)
        draws = torch.floor(
            torch.rand(
                (num_boxes, num_samples_per_box, int_idx.numel()),
                dtype=lower.dtype,
                device=lower.device,
            ) * span
        )
        points[:, :, int_idx] = int_lo + draws
    return points


def _sample_feasible_candidates(
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    interval_cost: Callable,
    constraints: Callable | None,
    npoints: int,
    sampling_batch_target_bytes: int | None,
    max_constraint_violation: float,
    catch_feasible: bool,
    grad_fn: Callable | None = None,
):
    """Sample candidate points in selected boxes and return the best feasible one."""
    return feasibility_via_points(
        selected_lower,
        selected_upper,
        constraints,
        interval_cost,
        npoints=npoints,
        max_constraint_violation=max_constraint_violation,
        catch_feasible=catch_feasible,
        integer_mask=integer_mask,
        sampling_batch_target_bytes=sampling_batch_target_bytes,
        grad_fn=grad_fn,
    )


def _select_local_min_candidate(
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    *,
    optimizer_rule: str,
    integer_mask: torch.Tensor,
    interval_cost: Callable,
    constraints: Callable | None,
    grad_fn: Callable | None,
    hessian_fn: Callable | None,
    constraint_jacobian_fn: Callable | None,
    constraint_hessian_fn: Callable | None,
    npoints: int,
    sampling_batch_target_bytes: int | None,
    max_constraint_violation: float,
    catch_feasible: bool,
):
    """Return the best sampled feasible incumbent inside the selected boxes."""
    if optimizer_rule == "points":
        return _sample_feasible_candidates(
            selected_lower,
            selected_upper,
            integer_mask=integer_mask,
            interval_cost=interval_cost,
            constraints=constraints,
            npoints=npoints,
            sampling_batch_target_bytes=sampling_batch_target_bytes,
            max_constraint_violation=max_constraint_violation,
            catch_feasible=catch_feasible,
            grad_fn=grad_fn,
        )
    if optimizer_rule == "newton":
        return select_newton_min_candidate(
            selected_lower,
            selected_upper,
            interval_cost=interval_cost,
            constraints=constraints,
            max_constraint_violation=max_constraint_violation,
            grad_fn=grad_fn,
            hessian_fn=hessian_fn,
            constraint_jacobian_fn=constraint_jacobian_fn,
            constraint_hessian_fn=constraint_hessian_fn,
            npoints=npoints,
            integer_mask=integer_mask,
            catch_feasible=catch_feasible,
            return_stats=True,
        )
    raise ValueError(
        f"Unsupported optimizer_rule {optimizer_rule!r}. Expected 'points' or 'newton'."
    )
def _normalize_lower_bound_values(
    values: torch.Tensor,
    *,
    num_boxes: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize lower-bound outputs to one scalar bound per active box."""
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"Lower bounds must be returned as tensors, got {type(values)!r}.")

    bounds = values.to(dtype=dtype, device=device).reshape(-1)
    if bounds.numel() != num_boxes:
        raise ValueError(
            f"Expected {num_boxes} lower bounds, got {bounds.numel()}."
        )
    return bounds


def _compute_mccormick_lower_bounds_with_fallback(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    interval_lower_bound_fn: Callable,
    mc_lower_bound_fn: Callable,
) -> torch.Tensor:
    """Compute McCormick lower bounds with a batched interval fallback."""
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    interval_bounds = interval_lower_bound_fn(lower, upper)
    interval_bounds = _normalize_lower_bound_values(
        interval_bounds,
        num_boxes=len(lower),
        dtype=lower.dtype,
        device=lower.device,
    )

    try:
        mc_bounds = mc_lower_bound_fn(lower, upper)
        mc_bounds = _normalize_lower_bound_values(
            mc_bounds,
            num_boxes=len(lower),
            dtype=lower.dtype,
            device=lower.device,
        )
        valid_mask = torch.isfinite(mc_bounds)
    except (AttributeError, IndexError, NotImplementedError, RuntimeError, TypeError, ValueError):
        mc_bounds = interval_bounds.clone()
        valid_mask = torch.zeros(len(lower), dtype=torch.bool, device=lower.device)

    missing_mask = ~valid_mask
    if bool(missing_mask.any().item()):
        missing_indices = torch.nonzero(missing_mask, as_tuple=False).flatten()
        for box_index in missing_indices.tolist():
            try:
                single_bounds = mc_lower_bound_fn(
                    lower[box_index : box_index + 1],
                    upper[box_index : box_index + 1],
                )
                single_bounds = _normalize_lower_bound_values(
                    single_bounds,
                    num_boxes=1,
                    dtype=lower.dtype,
                    device=lower.device,
                )
            except (AttributeError, IndexError, NotImplementedError, RuntimeError, TypeError, ValueError):
                continue
            if bool(torch.isfinite(single_bounds[0]).item()):
                mc_bounds[box_index] = single_bounds[0]
                valid_mask[box_index] = True

    merged_bounds = interval_bounds.clone()
    if bool(valid_mask.any().item()):
        merged_bounds[valid_mask] = torch.maximum(
            mc_bounds[valid_mask],
            interval_bounds[valid_mask],
        )
    return merged_bounds


def _build_minlp_lower_bound_fn(
    interval_cost: Callable,
    *,
    bound_method: str,
    integer_indices: Sequence[int] | torch.Tensor | None = None,
    mc_artifacts: object | None = None,
    mc_backend: str = "auto",
    grad_fn: Callable | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Create the MINLP lower-bound function used by the branch-and-bound loop.

    When ``bound_method="mccormick"``, the returned callable accepts optional
    ``incumbent`` and ``grad_sign`` keyword arguments for multi-anchor
    McCormick relaxation (tighter bounds from midpoint + incumbent + gradient
    corner anchors).
    """
    mc_stats: dict[str, object] | None = None
    interval_lower_bound_fn = build_lower_bound_fn(
        interval_cost,
        bound_method="interval",
    )
    if bound_method == "interval":
        return interval_lower_bound_fn
    if bound_method == "affine":
        return build_lower_bound_fn(
            interval_cost,
            bound_method="affine",
        )
    if bound_method == "mccormick":
        mc_stats = {}
        mc_lower_bound_fn = build_lower_bound_fn(
            interval_cost,
            bound_method="mccormick",
            mc_artifacts=mc_artifacts,
            mc_backend=mc_backend,
            integer_indices=integer_indices,
            mc_stats=mc_stats,
            grad_fn=grad_fn,
        )

        def lower_bound_fn(
            lower: torch.Tensor,
            upper: torch.Tensor,
            incumbent: torch.Tensor | None = None,
            grad_sign: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # Try multi-anchor McCormick first (incumbent + gradient corners).
            try:
                mc_bounds = mc_lower_bound_fn(
                    lower, upper,
                    incumbent=incumbent,
                    grad_sign=grad_sign,
                )
                mc_bounds = _normalize_lower_bound_values(
                    mc_bounds,
                    num_boxes=len(lower),
                    dtype=lower.dtype,
                    device=lower.device,
                )
            except (AttributeError, IndexError, NotImplementedError, RuntimeError, TypeError, ValueError):
                # Fall back to the interval+MC fallback path.
                return _compute_mccormick_lower_bounds_with_fallback(
                    lower,
                    upper,
                    interval_lower_bound_fn=interval_lower_bound_fn,
                    mc_lower_bound_fn=mc_lower_bound_fn,
                )

            # Take max of McCormick and interval bounds for soundness.
            interval_bounds = interval_lower_bound_fn(lower, upper)
            interval_bounds = _normalize_lower_bound_values(
                interval_bounds,
                num_boxes=len(lower),
                dtype=lower.dtype,
                device=lower.device,
            )
            return torch.maximum(mc_bounds, interval_bounds)

        lower_bound_fn.mc_stats = mc_stats
        lower_bound_fn.mc_backend = mc_backend
        return lower_bound_fn
    raise ValueError(
        f"Unsupported bound_method {bound_method!r}. Expected 'interval', 'affine', or 'mccormick'."
    )


def _copy_affine_trace_stats(stats: object) -> dict[str, object] | None:
    """Return a JSON-like copy of affine trace stats for solver reporting."""
    if not isinstance(stats, dict):
        return None
    return {
        "evaluation_count": int(stats.get("evaluation_count", 0)),
        "fallback_event_count": int(stats.get("fallback_event_count", 0)),
        "fallback_element_count": int(stats.get("fallback_element_count", 0)),
        "final_result_affine_count": int(stats.get("final_result_affine_count", 0)),
        "fallback_free": bool(stats.get("fallback_free", False)),
        "fallback_ops": {
            str(name): int(count)
            for name, count in dict(stats.get("fallback_ops", {})).items()
        },
        "fallback_reasons": {
            str(name): int(count)
            for name, count in dict(stats.get("fallback_reasons", {})).items()
        },
    }


def _build_lower_bound_certificate(
    *,
    bound_method: str,
    lower_bound_fn: Callable,
) -> dict[str, object] | None:
    """Summarize the runtime lower-bound path used by the solver."""
    if bound_method != "affine":
        return {
            "scope": "objective_lower_bound_evaluations",
            "bound_method": bound_method,
            "certificate_label": (
                "standard_interval_lower_bound"
                if bound_method == "interval"
                else "mccormick_lower_bound"
            ),
            "runtime_verification_passed": True,
            "standard_interval_fallback_detected": False,
        }

    trace_stats = _copy_affine_trace_stats(
        getattr(lower_bound_fn, "affine_trace_stats", None),
    )
    if trace_stats is None:
        return {
            "scope": "objective_lower_bound_evaluations",
            "bound_method": bound_method,
            "certificate_label": "affine_trace_unavailable",
            "runtime_verification_passed": False,
            "standard_interval_fallback_detected": True,
        }

    evaluation_count = int(trace_stats["evaluation_count"])
    final_result_affine_count = int(trace_stats["final_result_affine_count"])
    fallback_free = bool(trace_stats["fallback_free"])
    all_results_affine = bool(
        evaluation_count > 0 and final_result_affine_count == evaluation_count
    )
    runtime_verification_passed = bool(fallback_free and all_results_affine)

    if evaluation_count == 0:
        certificate_label = "affine_requested_but_no_lower_bound_evaluations"
    elif runtime_verification_passed:
        certificate_label = "affine_only_no_standard_interval_fallback"
    elif not fallback_free:
        certificate_label = "affine_with_standard_interval_fallback"
    else:
        certificate_label = "affine_requested_but_final_result_lost_affine_tracking"

    return {
        "scope": "objective_lower_bound_evaluations",
        "bound_method": bound_method,
        "certificate_label": certificate_label,
        "runtime_verification_passed": runtime_verification_passed,
        "standard_interval_fallback_detected": not fallback_free,
        "all_final_results_retained_affine_tracking": all_results_affine,
        "evaluation_count": evaluation_count,
        "final_result_affine_count": final_result_affine_count,
        "fallback_event_count": int(trace_stats["fallback_event_count"]),
        "fallback_element_count": int(trace_stats["fallback_element_count"]),
        "fallback_ops": trace_stats["fallback_ops"],
        "fallback_reasons": trace_stats["fallback_reasons"],
    }


def _resolve_tolerance(
    value: float | None,
    *,
    fallback: float,
    name: str,
) -> float:
    """Return one validated nonnegative tolerance."""
    tolerance = float(fallback if value is None else value)
    if tolerance < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {tolerance}.")
    return tolerance


def _relative_gap(
    gub: torch.Tensor,
    lb: torch.Tensor,
) -> torch.Tensor:
    """Return the standard relative optimality gap."""
    finite_gap = bool((torch.isfinite(gub) & torch.isfinite(lb)).item())
    if not finite_gap:
        return torch.full_like(gub, float("inf"))

    scale = torch.maximum(torch.abs(gub), torch.ones_like(gub))
    return torch.abs(gub - lb) / scale


def _relative_gap_converged(
    gub: torch.Tensor,
    lb: torch.Tensor,
    tolerance: float,
) -> bool:
    """Check standard branch-and-bound relative-gap convergence."""
    return bool(_relative_gap(gub, lb) <= float(tolerance))


def _max_box_width(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Return the largest side length among all active boxes."""
    if len(lower) == 0:
        return torch.zeros((), dtype=upper.dtype, device=upper.device)
    return (upper - lower).max()


def _frontier_variable_ranges(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return active-frontier minima, maxima, and spans for each variable."""
    if len(lower) == 0:
        nan_values = torch.full(
            (dim,),
            float("nan"),
            dtype=upper.dtype,
            device=upper.device,
        )
        zero_spans = torch.zeros((dim,), dtype=upper.dtype, device=upper.device)
        return nan_values, nan_values.clone(), zero_spans

    minima = lower.min(dim=0).values
    maxima = upper.max(dim=0).values
    spans = active_variable_diameters(lower, upper)
    return minima, maxima, spans


def _frontier_variable_span_converged(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    dim: int,
    tolerance: float,
) -> bool:
    """Check whether every variable's active-frontier span is within tolerance."""
    _, _, spans = _frontier_variable_ranges(lower, upper, dim=dim)
    if spans.numel() == 0:
        return True
    return bool(torch.all(spans <= float(tolerance)).item())


def _collect_termination_metrics(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    gub: torch.Tensor,
    current_lb: torch.Tensor,
    dim: int,
) -> dict[str, torch.Tensor]:
    """Collect interpretable stopping metrics for the active frontier."""
    variable_minima, variable_maxima, variable_spans = _frontier_variable_ranges(
        lower,
        upper,
        dim=dim,
    )
    if variable_spans.numel() == 0:
        max_variable_span = torch.zeros((), dtype=upper.dtype, device=upper.device)
    else:
        max_variable_span = variable_spans.max()

    return {
        "relative_gap": _relative_gap(gub, current_lb),
        "max_box_width": _max_box_width(lower, upper),
        "frontier_variable_minima": variable_minima,
        "frontier_variable_maxima": variable_maxima,
        "frontier_variable_spans": variable_spans,
        "max_frontier_variable_span": max_variable_span,
    }


def _format_iteration_diagnostics(
    iteration: int,
    current_lb: torch.Tensor,
    gub: torch.Tensor,
    variable_spans: torch.Tensor,
    *,
    include_full_variable_spans: bool,
) -> str:
    """Format one readable MINLP progress line."""
    if variable_spans.numel() == 0:
        span_text = "[]"
        max_span = float("nan")
    else:
        max_span = variable_spans.max().detach().cpu().item()
        if include_full_variable_spans:
            span_values = ", ".join(
                f"{value:.6e}" for value in variable_spans.detach().cpu().tolist()
            )
            span_text = f"[{span_values}]"
        else:
            span_text = "[suppressed]"

    return (
        f"iteration={iteration} "
        f"current_lb={current_lb.detach().cpu().item():.16f} "
        f"gub={gub.detach().cpu().item():.16f} "
        f"max_variable_span={max_span:.6e} "
        f"variable_spans={span_text}"
    )


def _should_log_iteration(
    iteration: int,
    *,
    log_every: int,
) -> bool:
    """Return whether this iteration should emit progress diagnostics."""
    if log_every <= 0:
        return False
    return iteration % log_every == 0


def _build_termination_checker(
    *,
    dim: int,
    integer_mask: torch.Tensor,
    box_width_tolerance: float,
    relative_gap_tolerance: float,
    frontier_span_tolerance: float,
    max_iterations: int,
):
    """Return one reusable stop-condition classifier for the MINLP loop."""

    def classify(
        lower: torch.Tensor,
        upper: torch.Tensor,
        gub: torch.Tensor,
        current_lb: torch.Tensor,
        iterations: int,
    ) -> tuple[bool, str, bool, dict[str, torch.Tensor]]:
        metrics = _collect_termination_metrics(
            lower,
            upper,
            gub=gub,
            current_lb=current_lb,
            dim=dim,
        )

        if len(lower) == 0:
            certified = bool(torch.isfinite(gub).item())
            return True, "frontier_exhausted", certified, metrics

        if _relative_gap_converged(gub, current_lb, relative_gap_tolerance):
            return True, "relative_gap_tolerance", True, metrics

        if _frontier_variable_span_converged(
            lower,
            upper,
            dim=dim,
            tolerance=frontier_span_tolerance,
        ):
            return True, "frontier_variable_span_tolerance", False, metrics

        frontier_resolved = not bool(
            _boxes_splittable(
                lower,
                upper,
                integer_mask=integer_mask,
                continuous_tolerance=box_width_tolerance,
            ).any().item()
        )
        if frontier_resolved:
            certified = _relative_gap_converged(gub, current_lb, relative_gap_tolerance)
            return True, "terminal_frontier", certified, metrics

        if iterations >= int(max_iterations):
            return True, "iteration_cap", False, metrics

        return False, "active", False, metrics

    return classify


def _split_root_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    initial_split_dimensions: int,
    initial_split_strategy: str,
    initial_split_points: int,
    grad_fn: Callable | None,
    box_width_tolerance: float,
    constraints: Callable | None,
    domain_pruner: Callable | None,
    max_constraint_violation: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create the initial active frontier from the root box."""
    if initial_split_dimensions <= 0:
        return lower, upper

    child_lower, child_upper = _split_boxes_mixed(
        lower,
        upper,
        integer_mask=integer_mask,
        n=initial_split_dimensions,
        strategy=initial_split_strategy,
        split_points=initial_split_points,
        grad_fn=grad_fn,
        continuous_tolerance=box_width_tolerance,
    )
    return _filter_box_batch(
        child_lower,
        child_upper,
        integer_mask=integer_mask,
        constraints=constraints,
        domain_pruner=domain_pruner,
        max_constraint_violation=max_constraint_violation,
    )


def _expand_selected_boxes(
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    selected_bounds: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    split_dimensions: int,
    split_strategy: str,
    split_points: int,
    grad_fn: Callable | None,
    box_width_tolerance: float,
    constraints: Callable | None,
    domain_pruner: Callable | None,
    max_constraint_violation: float,
    lower_bound_fn: Callable,
    gub: torch.Tensor,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
    incumbent: torch.Tensor | None = None,
    grad_sign: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the selected boxes and return terminal and child candidate pools."""
    splittable_mask = _boxes_splittable(
        selected_lower,
        selected_upper,
        integer_mask=integer_mask,
        continuous_tolerance=box_width_tolerance,
    )

    terminal_lower = selected_lower[~splittable_mask]
    terminal_upper = selected_upper[~splittable_mask]
    terminal_bounds = selected_bounds[~splittable_mask]
    if len(terminal_lower) > 0:
        terminal_keep = terminal_bounds <= gub
        terminal_lower = terminal_lower[terminal_keep]
        terminal_upper = terminal_upper[terminal_keep]
        terminal_bounds = terminal_bounds[terminal_keep]

    split_lower = selected_lower[splittable_mask]
    split_upper = selected_upper[splittable_mask]
    if len(split_lower) == 0:
        empty_boxes = torch.empty((0, dim), dtype=dtype, device=device)
        empty_bounds = torch.empty((0,), dtype=dtype, device=device)
        return (
            terminal_lower,
            terminal_upper,
            terminal_bounds,
            empty_boxes,
            empty_boxes,
            empty_bounds,
        )

    child_lower, child_upper = _split_boxes_mixed(
        split_lower,
        split_upper,
        integer_mask=integer_mask,
        n=split_dimensions,
        strategy=split_strategy,
        split_points=split_points,
        grad_fn=grad_fn,
        continuous_tolerance=box_width_tolerance,
    )
    child_lower, child_upper = _filter_box_batch(
        child_lower,
        child_upper,
        integer_mask=integer_mask,
        constraints=constraints,
        domain_pruner=domain_pruner,
        max_constraint_violation=max_constraint_violation,
    )

    # Post-branch constraint propagation: tighten child boxes using affine,
    # bilinear, and McCormick infeasibility filtering from constraint metadata.
    if len(child_lower) > 0 and constraints is not None:
        prop_lower, prop_upper, prop_feasible = propagate_constraint_boxes(
            child_lower, child_upper, constraints,
        )
        child_lower = prop_lower[prop_feasible]
        child_upper = prop_upper[prop_feasible]

    if len(child_lower) == 0:
        empty_boxes = torch.empty((0, dim), dtype=dtype, device=device)
        empty_bounds = torch.empty((0,), dtype=dtype, device=device)
        return (
            terminal_lower,
            terminal_upper,
            terminal_bounds,
            empty_boxes,
            empty_boxes,
            empty_bounds,
        )

    try:
        child_bounds = lower_bound_fn(
            child_lower, child_upper,
            incumbent=incumbent,
            grad_sign=grad_sign,
        )
    except TypeError:
        # Fallback for lower_bound_fn that doesn't accept extra kwargs.
        child_bounds = lower_bound_fn(child_lower, child_upper)
    child_keep = child_bounds <= gub
    return (
        terminal_lower,
        terminal_upper,
        terminal_bounds,
        child_lower[child_keep],
        child_upper[child_keep],
        child_bounds[child_keep],
    )


def _merge_active_boxes(
    *,
    kept_lower: torch.Tensor,
    kept_upper: torch.Tensor,
    kept_bounds: torch.Tensor,
    terminal_lower: torch.Tensor,
    terminal_upper: torch.Tensor,
    terminal_bounds: torch.Tensor,
    child_lower: torch.Tensor,
    child_upper: torch.Tensor,
    child_bounds: torch.Tensor,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge the surviving frontier pieces into the next active pool."""
    lower_parts = []
    upper_parts = []
    bound_parts = []

    for lower_batch, upper_batch, bound_batch in (
        (kept_lower, kept_upper, kept_bounds),
        (terminal_lower, terminal_upper, terminal_bounds),
        (child_lower, child_upper, child_bounds),
    ):
        if len(lower_batch) == 0:
            continue
        lower_parts.append(lower_batch)
        upper_parts.append(upper_batch)
        bound_parts.append(bound_batch)

    if not lower_parts:
        empty_boxes = torch.empty((0, dim), dtype=dtype, device=device)
        empty_bounds = torch.empty((0,), dtype=dtype, device=device)
        return empty_boxes, empty_boxes, empty_bounds

    return (
        torch.cat(lower_parts, dim=0),
        torch.cat(upper_parts, dim=0),
        torch.cat(bound_parts, dim=0),
    )


def _build_result(
    *,
    point,
    value: torch.Tensor,
    lower_bound: torch.Tensor,
    feasible_points: torch.Tensor | None,
    info: dict | None,
    catch_feasible: bool,
    return_lower_bound: bool,
    return_info: bool,
):
    """Pack the solver outputs without duplicating tuple-shape logic."""
    outputs = [point, value]
    if return_lower_bound:
        outputs.append(lower_bound)
    if catch_feasible:
        outputs.append(feasible_points)
    if return_info:
        outputs.append(info)
    return tuple(outputs) if len(outputs) > 1 else outputs[0]


def optimize(
    X: IntervalTensor,
    interval_cost,
    constraints=None,
    *,
    integer_indices: Sequence[int] | torch.Tensor | None = None,
    optimizer_rule: str = "points",
    grad_fn: Callable | None = None,
    hessian_fn: Callable | None = None,
    constraint_jacobian_fn: Callable | None = None,
    constraint_hessian_fn: Callable | None = None,
    constraint_dependency_mask: torch.Tensor | None = None,
    epsilon: float = 1e-4,
    relative_gap_tolerance: float | None = None,
    box_width_tolerance: float | None = None,
    frontier_span_tolerance: float | None = None,
    max_constraint_violation: float = 0.0,
    split_dimensions: int = 1,
    initial_split_dimensions: int | None = None,
    split_points: int = 1,
    initial_split_points: int | None = None,
    initial_split_strategy: str = "uniform",
    split_strategy: str = "golden",
    top_k_boxes: int = 2000,
    npoints: int = 128,
    sampling_batch_target_bytes: int | None = None,
    bound_method: str = "interval",
    mc_artifacts: object | None = None,
    mc_backend: str = "auto",
    log_every: int = 0,
    log_full_variable_spans: bool = True,
    catch_feasible: bool = False,
    return_lower_bound: bool = False,
    return_info: bool = False,
    max_iterations: int = 200,
    initial_incumbent: torch.Tensor | None = None,
    initial_gub: float = float("inf"),
    require_affine_no_interval_fallback: bool = False,
):
    """Run interval-based branch-and-bound for a mixed-integer nonlinear program.

    Parameters
    ----------
    X:
        Root search box. Each coordinate may be continuous or integer-valued.
    interval_cost:
        Objective callable. It must work on:
        1. a point tensor of shape ``(dim,)``,
        2. a batched point tensor of shape ``(dim, batch)``,
        3. a tuple of per-variable ``IntervalTensor`` objects for interval bounds.
    constraints:
        Optional inequality callable using the convention ``g(x) <= 0``.
        For interval pruning, it should return a stacked ``torch.Tensor`` or
        ``IntervalTensor`` rather than a plain Python tuple.
    integer_indices:
        Integer coordinates, supplied either as indices or as a dense boolean mask.
    optimizer_rule:
        Local incumbent search rule. ``"points"`` samples feasible points,
        while ``"newton"`` attempts interval-Newton refinement with fallback.
    epsilon:
        Relative-gap tolerance fallback. When explicit stopping tolerances are
        omitted, this value is used as their default for backward compatibility.
    relative_gap_tolerance:
        Stop when ``(gub - lb) / max(|gub|, 1)`` is at most this tolerance.
        Defaults to ``epsilon`` when omitted.
    box_width_tolerance:
        Continuous scalar-box tolerance. Boxes with continuous widths at or
        below this value are no longer split and are treated as pointlike for
        terminal-frontier recovery. Defaults to ``epsilon`` when omitted.
    frontier_span_tolerance:
        Stop when, for every variable, the overall active-frontier span
        ``max(upper_j) - min(lower_j)`` is at most this tolerance. In that
        case the solver reports an objective interval over the remaining
        frontier hull. Defaults to ``epsilon`` when omitted.
    bound_method:
        Objective lower-bound method. ``"interval"`` uses interval arithmetic
        directly, ``"affine"`` uses interval arithmetic with affine dependency
        tracking, and ``"mccormick"`` uses McCormick relaxations with per-box
        interval fallback when the McCormick path is unusable.
    mc_backend:
        Internal McCormick engine selection. ``"auto"`` prefers the compiled
        batched cut backend and falls back to the legacy object-based path when
        tracing or operator support fails. ``"compiled"`` requires the compiled
        backend, and ``"legacy"`` disables compilation.
    sampling_batch_target_bytes:
        Target point-sampling batch size in bytes. When omitted, the solver uses
        a CUDA-friendly default on GPU and a smaller default on CPU.
    log_every:
        Progress logging interval. Use ``0`` to disable loop logging.
    log_full_variable_spans:
        When logging is enabled, print the full variable span vector instead of
        only the scalar max span.

    initial_incumbent:
        Optional warm-start point (e.g. from a prior solve). Clamped to domain
        and feasibility-checked before acceptance. Enables early fathoming.
    initial_gub:
        Starting global upper bound. Use with ``initial_incumbent`` to provide
        a known objective value, or alone to set a cutoff.

    Notes
    -----
    This MINLP loop uses interval or McCormick objective lower bounds,
    integer-aware branching, sampled incumbents with optional gradient polish,
    and post-branch constraint propagation (affine, bilinear, and McCormick
    infeasibility filtering). When ``bound_method="mccormick"`` and
    ``grad_fn`` is provided, the solver uses multi-anchor McCormick
    relaxation (midpoint + incumbent + gradient-corner anchors) for tighter
    lower bounds. The loop can stop on three explicit criteria: a relative
    objective gap, a collapsed active-frontier hull, or a terminal frontier
    with no remaining splittable boxes.
    """
    if X.lower.ndim != 1 or X.upper.ndim != 1:
        raise ValueError("X.lower and X.upper must be rank-1 vectors.")

    dim = int(X.lower.numel())
    device = X.lower.device
    dtype = X.lower.dtype

    # Auto-detect affine constraint structure for propagation.
    if constraints is not None:
        _extract_affine_metadata(
            constraints,
            dim=dim,
            lower=X.lower,
            upper=X.upper,
        )

    if optimizer_rule not in {"points", "newton"}:
        raise ValueError(
            f"Unsupported optimizer_rule {optimizer_rule!r}. Expected 'points' or 'newton'."
        )
    relative_gap_tolerance = _resolve_tolerance(
        relative_gap_tolerance,
        fallback=epsilon,
        name="relative_gap_tolerance",
    )
    box_width_tolerance = _resolve_tolerance(
        box_width_tolerance,
        fallback=epsilon,
        name="box_width_tolerance",
    )
    frontier_span_tolerance = _resolve_tolerance(
        frontier_span_tolerance,
        fallback=epsilon,
        name="frontier_span_tolerance",
    )
    split_points = _resolve_split_points(
        strategy=split_strategy,
        split_points=split_points,
        argument_name="split_points",
    )
    root_split_points = _resolve_split_points(
        strategy=initial_split_strategy,
        split_points=(split_points if initial_split_points is None else initial_split_points),
        argument_name="initial_split_points",
    )
    integer_mask = _normalize_integer_mask(
        integer_indices,
        dim=dim,
        device=device,
    )
    resolved_dependency_mask = constraint_dependency_mask
    if resolved_dependency_mask is None:
        resolved_dependency_mask = _resolve_constraint_dependency_mask(
            constraints,
            dim=dim,
            device=device,
        )
    domain_pruner = None
    if grad_fn is not None and (constraints is None or resolved_dependency_mask is not None):
        domain_pruner = build_domain_pruner(
            grad_fn=grad_fn,
            constraints=constraints,
            mins=X.lower,
            maxes=X.upper,
            constraint_dependency_mask=resolved_dependency_mask,
            prunable_mask=~integer_mask,
            return_keep_mask=True,
            use_mccormick=False,
        )
    check_termination = _build_termination_checker(
        dim=dim,
        integer_mask=integer_mask,
        box_width_tolerance=box_width_tolerance,
        relative_gap_tolerance=relative_gap_tolerance,
        frontier_span_tolerance=frontier_span_tolerance,
        max_iterations=max_iterations,
    )
    lower_bound_fn = _build_minlp_lower_bound_fn(
        interval_cost,
        bound_method=bound_method,
        integer_indices=integer_indices,
        mc_artifacts=mc_artifacts,
        mc_backend=mc_backend,
        grad_fn=grad_fn,
    )
    if bound_method == "affine" and hasattr(lower_bound_fn, "require_fallback_free"):
        lower_bound_fn.require_fallback_free = bool(require_affine_no_interval_fallback)

    root_lower, root_upper = _normalize_box_batch_2d(X.lower, X.upper, dim=dim)
    A, B = _filter_box_batch(
        root_lower,
        root_upper,
        integer_mask=integer_mask,
        constraints=constraints,
        domain_pruner=domain_pruner,
        max_constraint_violation=max_constraint_violation,
    )
    if len(A) == 0:
        raise RuntimeError("Initial mixed-integer domain is infeasible.")

    root_split_dimensions = (
        split_dimensions if initial_split_dimensions is None else initial_split_dimensions
    )
    A, B = _split_root_boxes(
        A,
        B,
        integer_mask=integer_mask,
        initial_split_dimensions=root_split_dimensions,
        initial_split_strategy=initial_split_strategy,
        initial_split_points=root_split_points,
        grad_fn=grad_fn,
        box_width_tolerance=box_width_tolerance,
        constraints=constraints,
        domain_pruner=domain_pruner,
        max_constraint_violation=max_constraint_violation,
    )
    if len(A) == 0:
        raise RuntimeError("No candidate boxes remain after the initial MINLP split.")

    # Constraint propagation on root boxes.
    if len(A) > 0 and constraints is not None:
        prop_lower, prop_upper, prop_feasible = propagate_constraint_boxes(
            A, B, constraints,
        )
        A = prop_lower[prop_feasible]
        B = prop_upper[prop_feasible]
    if len(A) == 0:
        raise RuntimeError("No candidate boxes remain after root constraint propagation.")

    C = lower_bound_fn(A, B)
    if len(C) == 0:
        raise RuntimeError("No candidate boxes remain after initial MINLP setup.")

    initial_active_boxes = int(len(A))
    expanded_boxes_total = 0
    generated_child_boxes_total = 0
    newton_stats = {
        "requested": 0,
        "attempted": 0,
        "parallel_attempted_boxes": 0,
        "succeeded": 0,
        "certified_unique": 0,
        "certified_local_minimum": 0,
        "kkt_consistent": 0,
        "fallback_points": 0,
        "fallback_reasons": {},
    }

    gub = torch.tensor(float(initial_gub), dtype=dtype, device=device)
    current_lb = C.min()
    current_place = -1
    captured_feasible_points: list[torch.Tensor] = []

    # Warm-start: if an incumbent point is provided, clamp to domain,
    # check feasibility, and use as initial GUB to enable early fathoming.
    if initial_incumbent is not None:
        inc = initial_incumbent.to(dtype=dtype, device=device)
        inc = torch.clamp(inc, min=X.lower, max=X.upper)
        if constraints is not None:
            cv = stack_constraint_values(constraints, inc)
            _tol = torch.as_tensor(max_constraint_violation, dtype=dtype, device=device)
            inc_feasible = bool(torch.all(cv <= _tol).item())
        else:
            inc_feasible = True
        if inc_feasible:
            inc_value = interval_cost(inc)
            if bool((inc_value <= gub).item()):
                gub = inc_value
                current_place = inc

    # Fathom initial boxes whose lower bound exceeds the (possibly warm-started) GUB.
    if len(C) > 0 and torch.isfinite(gub):
        initial_keep = C <= gub
        A = A[initial_keep]
        B = B[initial_keep]
        C = C[initial_keep]

    # Update current_lb after fathoming — the pre-fathoming value is stale.
    if len(C) > 0:
        current_lb = C.min()

    termination_reason = "active"
    certified = False
    termination_metrics = _collect_termination_metrics(
        A,
        B,
        gub=gub,
        current_lb=current_lb,
        dim=dim,
    )

    its = 0
    stop, termination_reason, certified, termination_metrics = check_termination(
        A,
        B,
        gub,
        current_lb,
        its,
    )
    while not stop:
        if len(C) == 0:
            break

        if _should_log_iteration(its, log_every=log_every):
            print(
                _format_iteration_diagnostics(
                    its,
                    current_lb,
                    gub,
                    termination_metrics["frontier_variable_spans"],
                    include_full_variable_spans=log_full_variable_spans,
                )
            )

        current_lb = C.min()
        k = min(int(top_k_boxes), int(len(C)))
        if k < 1:
            termination_reason = "empty_selection"
            break
        expanded_boxes_total += int(k)

        selected_indices = torch.topk(C, k=k, largest=False).indices
        selected_lower = A[selected_indices]
        selected_upper = B[selected_indices]
        selected_bounds = C[selected_indices]

        local_result = _select_local_min_candidate(
            selected_lower,
            selected_upper,
            optimizer_rule=optimizer_rule,
            integer_mask=integer_mask,
            interval_cost=interval_cost,
            constraints=constraints,
            grad_fn=grad_fn,
            hessian_fn=hessian_fn,
            constraint_jacobian_fn=constraint_jacobian_fn,
            constraint_hessian_fn=constraint_hessian_fn,
            npoints=npoints,
            sampling_batch_target_bytes=sampling_batch_target_bytes,
            max_constraint_violation=max_constraint_violation,
            catch_feasible=catch_feasible,
        )
        if catch_feasible:
            if isinstance(local_result, tuple) and len(local_result) == 3:
                local_min, feasible_points, local_stats = local_result
            else:
                local_min, feasible_points = local_result
                local_stats = None
            if feasible_points.numel() > 0:
                captured_feasible_points.append(feasible_points)
        else:
            if isinstance(local_result, tuple):
                local_min, local_stats = local_result
            else:
                local_min = local_result
                local_stats = None

        if local_stats is not None:
            for key in (
                "requested",
                "attempted",
                "parallel_attempted_boxes",
                "succeeded",
                "certified_unique",
                "certified_local_minimum",
                "kkt_consistent",
                "fallback_points",
            ):
                newton_stats[key] += int(local_stats.get(key, 0))
            for reason, count in local_stats.get("fallback_reasons", {}).items():
                newton_stats["fallback_reasons"][reason] = (
                    newton_stats["fallback_reasons"].get(reason, 0) + int(count)
                )

        if not isinstance(local_min, int):
            candidate_feasible = True
            if constraints is not None:
                candidate_constraint_values = stack_constraint_values(constraints, local_min)
                if isinstance(candidate_constraint_values, IntervalTensor):
                    candidate_constraint_values = candidate_constraint_values.lower
                candidate_constraint_values = candidate_constraint_values.to(
                    dtype=dtype,
                    device=device,
                )
                tol = torch.as_tensor(
                    max_constraint_violation,
                    dtype=candidate_constraint_values.dtype,
                    device=candidate_constraint_values.device,
                )
                candidate_feasible = bool(
                    torch.all(candidate_constraint_values <= tol).item()
                )
            if candidate_feasible:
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

        # Gradient-sign computation for multi-anchor McCormick.
        # Evaluates the objective gradient at the current incumbent to
        # determine which box corners minimize/maximize the linear
        # approximation, producing tighter McCormick cuts.
        _grad_sign: torch.Tensor | None = None
        _incumbent_ref: torch.Tensor | None = None
        if not isinstance(current_place, int):
            _incumbent_ref = current_place
            if grad_fn is not None:
                try:
                    with torch.no_grad():
                        g = grad_fn(*current_place.unbind(0))
                        if isinstance(g, IntervalTensor):
                            g = (g.lower + g.upper) / 2.0
                        if isinstance(g, (list, tuple)):
                            g = torch.stack(
                                [t.reshape(-1)[0] if t.numel() > 1 else t.reshape(()) for t in g]
                            )
                        _grad_sign = torch.sign(g).detach()
                except (RuntimeError, ValueError, TypeError, AttributeError):
                    pass

        (
            terminal_lower,
            terminal_upper,
            terminal_bounds,
            child_lower,
            child_upper,
            child_bounds,
        ) = _expand_selected_boxes(
            selected_lower,
            selected_upper,
            selected_bounds,
            integer_mask=integer_mask,
            split_dimensions=split_dimensions,
            split_strategy=split_strategy,
            split_points=split_points,
            grad_fn=grad_fn,
            box_width_tolerance=box_width_tolerance,
            constraints=constraints,
            domain_pruner=domain_pruner,
            max_constraint_violation=max_constraint_violation,
            lower_bound_fn=lower_bound_fn,
            gub=gub,
            dim=dim,
            dtype=dtype,
            device=device,
            incumbent=_incumbent_ref,
            grad_sign=_grad_sign,
        )
        generated_child_boxes_total += int(len(child_lower))

        A, B, C = _merge_active_boxes(
            kept_lower=kept_lower,
            kept_upper=kept_upper,
            kept_bounds=kept_bounds,
            terminal_lower=terminal_lower,
            terminal_upper=terminal_upper,
            terminal_bounds=terminal_bounds,
            child_lower=child_lower,
            child_upper=child_upper,
            child_bounds=child_bounds,
            dim=dim,
            dtype=dtype,
            device=device,
        )

        its += 1
        current_lb = C.min() if len(C) > 0 else gub
        stop, termination_reason, certified, termination_metrics = check_termination(
            A,
            B,
            gub,
            current_lb,
            its,
        )
    frontier_midpoint_feasible_count = 0
    frontier_incumbent_recovered = False
    reported_interval_lower = current_lb.detach().clone()
    reported_interval_upper: torch.Tensor | None = None
    reported_interval_kind = "none"
    reported_value_kind = "none"
    frontier_interval_primary = False

    if termination_reason == "frontier_variable_span_tolerance":
        frontier_interval = _compute_frontier_hull_objective_interval(
            A,
            B,
            interval_cost=interval_cost,
            current_lb=current_lb,
        )
        if frontier_interval is not None:
            reported_interval_lower, reported_interval_upper = frontier_interval
            reported_interval_kind = "frontier_hull_interval"
            reported_value_kind = "frontier_hull_interval"
            frontier_interval_primary = True

    if termination_reason == "terminal_frontier":
        recovered_point, recovered_value, frontier_midpoint_feasible_count = _recover_frontier_midpoint_incumbent(
            A,
            B,
            integer_mask=integer_mask,
            interval_cost=interval_cost,
            constraints=constraints,
            max_constraint_violation=max_constraint_violation,
        )
        if recovered_point is not None and recovered_value is not None:
            if isinstance(current_place, int) or bool((recovered_value < gub).item()):
                current_place = recovered_point
                gub = recovered_value
                frontier_incumbent_recovered = True
                reported_interval_kind = "frontier_recovered_feasible_point"
                reported_value_kind = "frontier_recovered_feasible_point"
                termination_metrics = _collect_termination_metrics(
                    A,
                    B,
                    gub=gub,
                    current_lb=current_lb,
                    dim=dim,
                )

    if not frontier_interval_primary and isinstance(current_place, int):
        if termination_reason != "terminal_frontier":
            recovered_point, recovered_value, frontier_midpoint_feasible_count = _recover_frontier_midpoint_incumbent(
                A,
                B,
                integer_mask=integer_mask,
                interval_cost=interval_cost,
                constraints=constraints,
                max_constraint_violation=max_constraint_violation,
            )
            if recovered_point is not None and recovered_value is not None:
                current_place = recovered_point
                gub = recovered_value
                frontier_incumbent_recovered = True
                reported_interval_kind = "frontier_recovered_feasible_point"
                reported_value_kind = "frontier_recovered_feasible_point"
                termination_metrics = _collect_termination_metrics(
                    A,
                    B,
                    gub=gub,
                    current_lb=current_lb,
                    dim=dim,
                )
        if isinstance(current_place, int):
            frontier_interval = _compute_frontier_objective_interval(
                A,
                B,
                interval_cost=interval_cost,
                current_lb=current_lb,
            )
            if frontier_interval is not None:
                reported_interval_lower, reported_interval_upper = frontier_interval
                reported_interval_kind = "frontier_conditional"
                reported_value_kind = "frontier_interval_upper_conditional"
            elif termination_reason == "frontier_exhausted":
                reported_value_kind = "infeasible"
                reported_interval_kind = "infeasible"
            else:
                reported_value_kind = "unresolved_without_incumbent"
                reported_interval_kind = "none"

    internal_incumbent_exists = not isinstance(current_place, int)

    if frontier_interval_primary:
        point = -1
        value = reported_interval_upper
    elif isinstance(current_place, int):
        point = -1
        if reported_interval_upper is None:
            value = torch.tensor(float("inf"), dtype=dtype, device=device)
        else:
            value = reported_interval_upper
    else:
        value = interval_cost(current_place)
        point = current_place
        reported_interval_upper = value.detach().clone()
        if frontier_incumbent_recovered:
            reported_value_kind = "frontier_recovered_feasible_point"
            reported_interval_kind = "frontier_recovered_feasible_point"
        else:
            reported_value_kind = "incumbent"
            reported_interval_kind = "certified_incumbent"

    feasible_points = None
    if catch_feasible:
        feasible_points = (
            torch.cat(captured_feasible_points, dim=0)
            if captured_feasible_points
            else torch.empty((0, dim), dtype=dtype, device=device)
        )

    incumbent_constraint_values = None
    if not isinstance(point, int) and constraints is not None:
        incumbent_constraint_values = stack_constraint_values(constraints, point)
        if isinstance(incumbent_constraint_values, IntervalTensor):
            incumbent_constraint_values = incumbent_constraint_values.lower
        incumbent_constraint_values = incumbent_constraint_values.detach().clone()

    if termination_reason == "terminal_frontier" and not isinstance(point, int):
        print("terminal frontier incumbent")
        print(f"  point: {point.detach().cpu()}")
        if incumbent_constraint_values is not None:
            print(f"  constraint values: {incumbent_constraint_values.detach().cpu()}")

    info = None
    if return_info:
        affine_trace_stats = _copy_affine_trace_stats(
            getattr(lower_bound_fn, "affine_trace_stats", None),
        )
        lower_bound_certificate = _build_lower_bound_certificate(
            bound_method=bound_method,
            lower_bound_fn=lower_bound_fn,
        )
        info = {
            "iterations": its,
            "termination_reason": termination_reason,
            "certified": certified,
            "active_boxes": int(len(A)),
            "initial_active_boxes": initial_active_boxes,
            "expanded_boxes_total": expanded_boxes_total,
            "generated_child_boxes_total": generated_child_boxes_total,
            "total_domains_analyzed": initial_active_boxes + generated_child_boxes_total,
            "incumbent_found": internal_incumbent_exists,
            "lower_bound": current_lb,
            "upper_bound": gub,
            "feasibility_status": (
                "feasible_incumbent"
                if internal_incumbent_exists
                else (
                    "infeasible"
                    if reported_value_kind == "infeasible"
                    else "unknown"
                )
            ),
            "bound_method": bound_method,
            "require_affine_no_interval_fallback": bool(require_affine_no_interval_fallback),
            "optimizer_rule": optimizer_rule,
            "mc_backend": mc_backend,
            "mc_stats": getattr(lower_bound_fn, "mc_stats", None),
            "affine_lower_bound_trace": affine_trace_stats,
            "lower_bound_certificate": lower_bound_certificate,
            "newton_stats": newton_stats if optimizer_rule == "newton" else None,
            "sampling_batch_target_bytes": sampling_batch_target_bytes,
            "log_every": int(log_every),
            "log_full_variable_spans": bool(log_full_variable_spans),
            "split_strategy": split_strategy,
            "split_points": split_points,
            "initial_split_strategy": initial_split_strategy,
            "initial_split_points": root_split_points,
            "branching_tolerance": box_width_tolerance,
            "relative_gap_tolerance": relative_gap_tolerance,
            "box_width_tolerance": box_width_tolerance,
            "frontier_span_tolerance": frontier_span_tolerance,
            "relative_gap": termination_metrics["relative_gap"],
            "max_box_width": termination_metrics["max_box_width"],
            "frontier_variable_minima": termination_metrics["frontier_variable_minima"],
            "frontier_variable_maxima": termination_metrics["frontier_variable_maxima"],
            "frontier_variable_spans": termination_metrics["frontier_variable_spans"],
            "max_frontier_variable_span": termination_metrics["max_frontier_variable_span"],
            "incumbent_constraint_values": incumbent_constraint_values,
            "frontier_incumbent_recovered": frontier_incumbent_recovered,
            "frontier_midpoint_feasible_count": frontier_midpoint_feasible_count,
            "reported_value_kind": reported_value_kind,
            "reported_objective_interval_lower": reported_interval_lower,
            "reported_objective_interval_upper": reported_interval_upper,
            "reported_objective_interval_kind": reported_interval_kind,
        }

    return _build_result(
        point=point,
        value=value,
        lower_bound=current_lb,
        feasible_points=feasible_points,
        info=info,
        catch_feasible=catch_feasible,
        return_lower_bound=return_lower_bound,
        return_info=return_info,
    )


optimize_minlp = optimize

__all__ = ["optimize", "optimize_minlp"]
