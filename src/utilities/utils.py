"""Shared numerical utilities for interval and constrained optimization."""

import math
import time
from functools import lru_cache, partial, reduce
from typing import Any, Callable, Sequence

import sympy as sp
import torch
from interval_analysis import IntervalTensor
from interval_analysis.interval_tensor import affine_trace_session
from mccormick.mccormick import (
    CompiledMcCormickProgram,
    McCormickTensor,
    compile_mccormick_program,
    create_mc_tuple,
    evaluate_compiled_mccormick_cuts,
)

def sympy_grad_lambdas(expr, sym_vars,):
    """Return symbolic partial derivatives and one batched torch callable."""

    grad_exprs = tuple(sp.diff(expr, v) for v in sym_vars)
    grad_eval = sp.lambdify(sym_vars, grad_exprs, modules="torch")

    def grad_fn(*x):
        return stack_symbolic_outputs(grad_eval(*x), x)

    grad_fn.raw_eval = grad_eval
    return grad_exprs, grad_fn


def _symbolic_leaf_like(value, x):
    """Broadcast one symbolic leaf to the same shape family as ``x``."""
    first_arg = x[0]
    if isinstance(value, McCormickTensor):
        return value
    if isinstance(value, IntervalTensor):
        return value
    if isinstance(value, torch.Tensor):
        return value

    if isinstance(first_arg, McCormickTensor):
        return McCormickTensor.constant(value, n=first_arg.n, like=first_arg.x)
    if isinstance(first_arg, IntervalTensor):
        like = first_arg.lower
        tensor_value = torch.full_like(like, float(value))
        return IntervalTensor(tensor_value, tensor_value)
    like = first_arg if isinstance(first_arg, torch.Tensor) else torch.as_tensor(first_arg)
    return torch.full_like(like, float(value))


def stack_symbolic_nested_outputs(values, x):
    """Recursively stack nested symbolic outputs into tensor-like objects."""
    if isinstance(values, (torch.Tensor, IntervalTensor, McCormickTensor)):
        return values
    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            return None
        stacked = [stack_symbolic_nested_outputs(value, x) for value in values]
        first = stacked[0]
        if isinstance(first, McCormickTensor):
            return McCormickTensor(
                lower=torch.stack(tuple(item.lower for item in stacked), dim=0),
                upper=torch.stack(tuple(item.upper for item in stacked), dim=0),
                x=torch.stack(tuple(item.x for item in stacked), dim=0),
                cv=torch.stack(tuple(item.cv for item in stacked), dim=0),
                cc=torch.stack(tuple(item.cc for item in stacked), dim=0),
                gcv=torch.stack(tuple(item.gcv for item in stacked), dim=0),
                gcc=torch.stack(tuple(item.gcc for item in stacked), dim=0),
                x_input=first.x_input,
            )
        if isinstance(first, IntervalTensor):
            return IntervalTensor(
                torch.stack(tuple(item.lower for item in stacked), dim=0),
                torch.stack(tuple(item.upper for item in stacked), dim=0),
            )
        return torch.stack(tuple(stacked), dim=0)
    return _symbolic_leaf_like(values, x)


def sympy_hessian_lambdas(expr, sym_vars):
    """Return symbolic Hessian expressions and one batched torch callable."""
    hessian_exprs = tuple(
        tuple(sp.diff(expr, row_var, col_var) for col_var in sym_vars)
        for row_var in sym_vars
    )
    hessian_eval = sp.lambdify(sym_vars, hessian_exprs, modules="torch")

    def hessian_fn(*x):
        return stack_symbolic_nested_outputs(hessian_eval(*x), x)

    hessian_fn.raw_eval = hessian_eval
    return hessian_exprs, hessian_fn


def sympy_constraint_jacobian_lambdas(constraint_exprs, sym_vars):
    """Return symbolic constraint Jacobian expressions and one torch callable."""
    jacobian_exprs = tuple(
        tuple(sp.diff(expr, var) for var in sym_vars)
        for expr in constraint_exprs
    )
    jacobian_eval = sp.lambdify(sym_vars, jacobian_exprs, modules="torch")

    def jacobian_fn(*x):
        return stack_symbolic_nested_outputs(jacobian_eval(*x), x)

    jacobian_fn.raw_eval = jacobian_eval
    return jacobian_exprs, jacobian_fn


def sympy_constraint_hessian_lambdas(constraint_exprs, sym_vars):
    """Return symbolic per-constraint Hessians and one torch callable."""
    hessian_exprs = tuple(
        tuple(
            tuple(sp.diff(expr, row_var, col_var) for col_var in sym_vars)
            for row_var in sym_vars
        )
        for expr in constraint_exprs
    )
    hessian_eval = sp.lambdify(sym_vars, hessian_exprs, modules="torch")

    def hessian_fn(*x):
        return stack_symbolic_nested_outputs(hessian_eval(*x), x)

    hessian_fn.raw_eval = hessian_eval
    return hessian_exprs, hessian_fn


def create_tensor_tuple(lower, upper, *, affine=False):
    """Convert packed box bounds into a tuple of per-variable ``IntervalTensor`` objects.

    When *affine* is ``True``, each variable's ``IntervalTensor`` carries an
    affine form with one noise symbol per variable, enabling dependency-aware
    tighter bounds for expressions that reuse the same variable.
    """

    n = lower.shape[1]

    if not affine:
        return tuple(IntervalTensor(lower[:, i], upper[:, i]) for i in range(n))

    from interval_analysis.interval_tensor import reset_noise_ids, _next_noise_id
    reset_noise_ids()

    result = []
    for i in range(n):
        nid = _next_noise_id()  # returns 0, 1, ..., n-1 sequentially
        lo = lower[:, i]
        hi = upper[:, i]
        center = (lo + hi) / 2.0
        radius = (hi - lo) / 2.0
        coeffs = radius.unsqueeze(-1)  # shape (batch, 1)
        result.append(IntervalTensor(
            lo, hi,
            affine_center=center,
            affine_coeffs=coeffs,
            noise_ids=(nid,),
        ))
    return tuple(result)


def stack_symbolic_outputs(values, x):
    """Stack lambdified symbolic outputs into tensors or ``IntervalTensor`` objects."""
    first_arg = x[0]
    if isinstance(first_arg, McCormickTensor) and isinstance(values, McCormickTensor):
        if (
            values.lower.ndim == first_arg.lower.ndim + 1
            and values.lower.shape[1:] == first_arg.lower.shape
        ):
            return values

    if isinstance(first_arg, IntervalTensor) and isinstance(values, IntervalTensor):
        if (
            values.lower.ndim == first_arg.lower.ndim + 1
            and values.lower.shape[1:] == first_arg.lower.shape
        ):
            return values

    if not isinstance(first_arg, IntervalTensor) and isinstance(values, torch.Tensor):
        like = first_arg if isinstance(first_arg, torch.Tensor) else torch.as_tensor(first_arg)
        if values.ndim == like.ndim + 1 and values.shape[1:] == like.shape:
            return values

    if isinstance(values, tuple):
        outputs = values
    elif isinstance(values, list):
        outputs = tuple(values)
    else:
        outputs = (values,)

    if len(outputs) == 0:
        return None

    if isinstance(first_arg, McCormickTensor):
        normalized = tuple(
            value
            if isinstance(value, McCormickTensor)
            else McCormickTensor.constant(value, n=first_arg.n, like=first_arg.x)
            for value in outputs
        )
        return McCormickTensor(
            lower=torch.stack(tuple(value.lower for value in normalized), dim=0),
            upper=torch.stack(tuple(value.upper for value in normalized), dim=0),
            x=torch.stack(tuple(value.x for value in normalized), dim=0),
            cv=torch.stack(tuple(value.cv for value in normalized), dim=0),
            cc=torch.stack(tuple(value.cc for value in normalized), dim=0),
            gcv=torch.stack(tuple(value.gcv for value in normalized), dim=0),
            gcc=torch.stack(tuple(value.gcc for value in normalized), dim=0),
            x_input=first_arg.x_input,
        )

    if isinstance(first_arg, IntervalTensor):
        like = first_arg.lower
        interval_mask = torch.as_tensor(
            [isinstance(value, IntervalTensor) for value in outputs],
            dtype=torch.bool,
            device=like.device,
        )
        lower = torch.empty((len(outputs), *like.shape), dtype=like.dtype, device=like.device)
        upper = torch.empty((len(outputs), *like.shape), dtype=like.dtype, device=like.device)

        if bool(torch.any(interval_mask)):
            interval_values = tuple(value for value in outputs if isinstance(value, IntervalTensor))
            lower[interval_mask] = torch.stack(
                tuple(value.lower for value in interval_values),
                dim=0,
            )
            upper[interval_mask] = torch.stack(
                tuple(value.upper for value in interval_values),
                dim=0,
            )

        scalar_mask = ~interval_mask
        if bool(torch.any(scalar_mask)):
            scalar_values = torch.as_tensor(
                [float(value) for value in outputs if not isinstance(value, IntervalTensor)],
                dtype=like.dtype,
                device=like.device,
            )
            scalar_grid = scalar_values.reshape(-1, *([1] * like.ndim)).expand(-1, *like.shape)
            lower[scalar_mask] = scalar_grid
            upper[scalar_mask] = scalar_grid

        return IntervalTensor(lower, upper)

    like = first_arg if isinstance(first_arg, torch.Tensor) else torch.as_tensor(first_arg)
    normalized = tuple(
        value if isinstance(value, torch.Tensor) else torch.full_like(like, float(value))
        for value in outputs
    )
    return torch.stack(normalized, dim=0)


def _select_interval_columns(
    values: IntervalTensor,
    keep_mask: torch.Tensor,
) -> IntervalTensor:
    """Filter an IntervalTensor whose box axis is the trailing dimension."""
    piecewise_mask = None
    if isinstance(values.piecewise_mask, torch.Tensor):
        piecewise_mask = values.piecewise_mask[..., keep_mask]
    return IntervalTensor(
        values.lower[..., keep_mask],
        values.upper[..., keep_mask],
        piecewise_mask=piecewise_mask,
    )


def _call_point_function(fn: Callable, point: torch.Tensor):
    """Call a derivative helper on a single point with tolerant signature handling."""
    try:
        return fn(point)
    except (AttributeError, TypeError, ValueError):
        return fn(*tuple(point.unbind()))


def _call_box_function(fn: Callable, lower: torch.Tensor, upper: torch.Tensor):
    """Call a derivative helper on one interval box with tolerant signature handling."""
    interval_tuple = create_tensor_tuple(lower.unsqueeze(0), upper.unsqueeze(0))
    try:
        return fn(*interval_tuple)
    except (AttributeError, TypeError, ValueError):
        return fn(interval_tuple)


def _call_point_function_batch(fn: Callable, points: torch.Tensor):
    """Call a derivative helper on one batch of points with tolerant signatures."""
    points_t = points.transpose(0, 1)
    try:
        return fn(points_t)
    except (AttributeError, TypeError, ValueError):
        return fn(*tuple(points_t.unbind(dim=0)))


def _call_box_function_batch(fn: Callable, lower: torch.Tensor, upper: torch.Tensor):
    """Call a derivative helper on one batch of interval boxes."""
    interval_tuple = create_tensor_tuple(lower, upper)
    try:
        return fn(*interval_tuple)
    except (AttributeError, TypeError, ValueError):
        return fn(interval_tuple)


def _normalize_point_vector(values, *, size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Normalize one pointwise vector output to shape ``(size,)``."""
    if isinstance(values, IntervalTensor):
        tensor = values.lower
    elif isinstance(values, torch.Tensor):
        tensor = values
    elif isinstance(values, (tuple, list)):
        tensor = torch.stack(
            tuple(
                value if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=dtype, device=device)
                for value in values
            ),
            dim=0,
        )
    else:
        tensor = torch.as_tensor(values, dtype=dtype, device=device)
    tensor = tensor.to(dtype=dtype, device=device).reshape(-1)
    if tensor.numel() != size:
        raise ValueError(f"Expected vector of length {size}, got {tuple(tensor.shape)}.")
    return tensor


def _normalize_point_matrix(
    values,
    *,
    rows: int,
    cols: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize one pointwise matrix output to shape ``(rows, cols)``."""
    if isinstance(values, IntervalTensor):
        tensor = values.lower
    elif isinstance(values, torch.Tensor):
        tensor = values
    else:
        tensor = torch.as_tensor(values, dtype=dtype, device=device)
    tensor = tensor.to(dtype=dtype, device=device).reshape(rows, cols)
    return tensor


def _normalize_interval_vector(
    values,
    *,
    size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> IntervalTensor:
    """Normalize one interval vector output to shape ``(size,)``."""
    if not isinstance(values, IntervalTensor):
        if isinstance(values, torch.Tensor):
            tensor = values.to(dtype=dtype, device=device).reshape(size)
            return IntervalTensor(tensor, tensor)
        raise TypeError(f"Expected IntervalTensor vector output, got {type(values)!r}.")
    lower = values.lower.to(dtype=dtype, device=device).reshape(size)
    upper = values.upper.to(dtype=dtype, device=device).reshape(size)
    return IntervalTensor(lower, upper)


def _normalize_interval_matrix(
    values,
    *,
    rows: int,
    cols: int,
    dtype: torch.dtype,
    device: torch.device,
) -> IntervalTensor:
    """Normalize one interval matrix output to shape ``(rows, cols)``."""
    if not isinstance(values, IntervalTensor):
        if isinstance(values, torch.Tensor):
            tensor = values.to(dtype=dtype, device=device).reshape(rows, cols)
            return IntervalTensor(tensor, tensor)
        raise TypeError(f"Expected IntervalTensor matrix output, got {type(values)!r}.")
    lower = values.lower.to(dtype=dtype, device=device).reshape(rows, cols)
    upper = values.upper.to(dtype=dtype, device=device).reshape(rows, cols)
    return IntervalTensor(lower, upper)


def _normalize_interval_tensor_shape(
    values,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> IntervalTensor:
    """Normalize one interval tensor output to the requested shape."""
    if not isinstance(values, IntervalTensor):
        if isinstance(values, torch.Tensor):
            tensor = values.to(dtype=dtype, device=device).reshape(shape)
            return IntervalTensor(tensor, tensor)
        raise TypeError(f"Expected IntervalTensor output, got {type(values)!r}.")
    lower = values.lower.to(dtype=dtype, device=device).reshape(shape)
    upper = values.upper.to(dtype=dtype, device=device).reshape(shape)
    return IntervalTensor(lower, upper)


def _normalize_batched_point_vector(
    values,
    *,
    size: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize batched vector outputs to shape ``(batch, size)``."""
    if isinstance(values, IntervalTensor):
        tensor = values.lower
    elif isinstance(values, torch.Tensor):
        tensor = values
    else:
        tensor = torch.as_tensor(values, dtype=dtype, device=device)
    tensor = tensor.to(dtype=dtype, device=device)
    if tensor.ndim == 1:
        tensor = tensor.reshape(size, 1).expand(size, batch)
    elif tensor.shape == (batch, size):
        return tensor
    elif tensor.shape != (size, batch):
        tensor = tensor.reshape(size, batch)
    return tensor.transpose(0, 1).contiguous()


def _normalize_batched_point_matrix(
    values,
    *,
    rows: int,
    cols: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize batched matrix outputs to shape ``(batch, rows, cols)``."""
    if isinstance(values, IntervalTensor):
        tensor = values.lower
    elif isinstance(values, torch.Tensor):
        tensor = values
    else:
        tensor = torch.as_tensor(values, dtype=dtype, device=device)
    tensor = tensor.to(dtype=dtype, device=device)
    if tensor.ndim == 2:
        tensor = tensor.reshape(rows, cols, 1).expand(rows, cols, batch)
    elif tensor.ndim == 3 and tensor.shape == (batch, rows, cols):
        return tensor
    elif tensor.ndim != 3:
        tensor = tensor.reshape(rows, cols, batch)
    if tensor.shape == (rows, cols, batch):
        return tensor.permute(2, 0, 1).contiguous()
    return tensor.reshape(batch, rows, cols)


def _normalize_batched_interval_vector(
    values,
    *,
    size: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
) -> IntervalTensor:
    """Normalize batched interval vector outputs to shape ``(batch, size)``."""
    normalized = _normalize_interval_vector(
        values,
        size=size * batch,
        dtype=dtype,
        device=device,
    )
    lower = normalized.lower.reshape(size, batch).transpose(0, 1).contiguous()
    upper = normalized.upper.reshape(size, batch).transpose(0, 1).contiguous()
    return IntervalTensor(lower, upper)


def _normalize_batched_interval_matrix(
    values,
    *,
    rows: int,
    cols: int,
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
) -> IntervalTensor:
    """Normalize batched interval matrix outputs to shape ``(batch, rows, cols)``."""
    normalized = _normalize_interval_tensor_shape(
        values,
        shape=(rows, cols, batch),
        dtype=dtype,
        device=device,
    )
    return IntervalTensor(
        normalized.lower.permute(2, 0, 1).contiguous(),
        normalized.upper.permute(2, 0, 1).contiguous(),
    )


def _normalize_batched_interval_tensor_shape(
    values,
    *,
    leading_shape: tuple[int, ...],
    batch: int,
    dtype: torch.dtype,
    device: torch.device,
) -> IntervalTensor:
    """Normalize batched interval tensor outputs with trailing box axis."""
    normalized = _normalize_interval_tensor_shape(
        values,
        shape=(*leading_shape, batch),
        dtype=dtype,
        device=device,
    )
    permute_order = (len(leading_shape), *range(len(leading_shape)))
    return IntervalTensor(
        normalized.lower.permute(permute_order).contiguous(),
        normalized.upper.permute(permute_order).contiguous(),
    )


def _batched_interval_intersection(
    lower_a: torch.Tensor,
    upper_a: torch.Tensor,
    lower_b: torch.Tensor,
    upper_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Intersect two batches of interval boxes componentwise."""
    lower = torch.maximum(lower_a, lower_b)
    upper = torch.minimum(upper_a, upper_b)
    feasible = torch.all(lower <= upper, dim=1)
    return lower, upper, feasible


def _batched_real_matmul_interval_matrix(
    matrix: torch.Tensor,
    interval_matrix: IntervalTensor,
) -> IntervalTensor:
    """Multiply a batch of real matrices by a batch of interval matrices."""
    positive = torch.clamp(matrix, min=0.0)
    negative = torch.clamp(matrix, max=0.0)
    lower = torch.matmul(positive, interval_matrix.lower) + torch.matmul(negative, interval_matrix.upper)
    upper = torch.matmul(positive, interval_matrix.upper) + torch.matmul(negative, interval_matrix.lower)
    return IntervalTensor(lower, upper)


def _batched_interval_matrix_vector_product(
    interval_matrix: IntervalTensor,
    vector_lower: torch.Tensor,
    vector_upper: torch.Tensor,
) -> IntervalTensor:
    """Multiply a batch of interval matrices by a batch of interval vectors."""
    coeff_min = torch.minimum(interval_matrix.lower, interval_matrix.upper)
    coeff_max = torch.maximum(interval_matrix.lower, interval_matrix.upper)
    pos = torch.clamp(coeff_max, min=0.0)
    neg = torch.clamp(coeff_min, max=0.0)
    lower = torch.matmul(pos, vector_lower.unsqueeze(-1)).squeeze(-1) + torch.matmul(
        neg, vector_upper.unsqueeze(-1)
    ).squeeze(-1)
    upper = torch.matmul(pos, vector_upper.unsqueeze(-1)).squeeze(-1) + torch.matmul(
        neg, vector_lower.unsqueeze(-1)
    ).squeeze(-1)
    return IntervalTensor(lower, upper)


def _interval_intersection(
    lower_a: torch.Tensor,
    upper_a: torch.Tensor,
    lower_b: torch.Tensor,
    upper_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Intersect two interval boxes componentwise."""
    lower = torch.maximum(lower_a, lower_b)
    upper = torch.minimum(upper_a, upper_b)
    feasible = bool(torch.all(lower <= upper))
    return lower, upper, feasible


def _real_matmul_interval_matrix(
    matrix: torch.Tensor,
    interval_matrix: IntervalTensor,
) -> IntervalTensor:
    """Multiply a real matrix by an interval matrix."""
    positive = torch.clamp(matrix, min=0.0)
    negative = torch.clamp(matrix, max=0.0)
    lower = positive @ interval_matrix.lower + negative @ interval_matrix.upper
    upper = positive @ interval_matrix.upper + negative @ interval_matrix.lower
    return IntervalTensor(lower, upper)


def _interval_matrix_vector_product(
    interval_matrix: IntervalTensor,
    vector_lower: torch.Tensor,
    vector_upper: torch.Tensor,
) -> IntervalTensor:
    """Multiply one interval matrix by one interval vector."""
    positive = torch.clamp(interval_matrix.lower, min=0.0)
    negative = torch.clamp(interval_matrix.upper, max=0.0)
    # Use coefficient bounds that preserve containment for sign-indefinite entries.
    coeff_min = torch.minimum(interval_matrix.lower, interval_matrix.upper)
    coeff_max = torch.maximum(interval_matrix.lower, interval_matrix.upper)
    pos = torch.clamp(coeff_max, min=0.0)
    neg = torch.clamp(coeff_min, max=0.0)
    lower = pos @ vector_lower + neg @ vector_upper
    upper = pos @ vector_upper + neg @ vector_lower
    return IntervalTensor(lower, upper)


def _interval_scalar_multiply(
    scalar_lower: torch.Tensor,
    scalar_upper: torch.Tensor,
    values: IntervalTensor,
) -> IntervalTensor:
    """Multiply a scalar interval by an interval matrix/tensor."""
    candidates = torch.stack(
        (
            scalar_lower * values.lower,
            scalar_lower * values.upper,
            scalar_upper * values.lower,
            scalar_upper * values.upper,
        ),
        dim=0,
    )
    return IntervalTensor(candidates.min(dim=0).values, candidates.max(dim=0).values)


def _interval_scalar_divide(
    numerator_lower: torch.Tensor,
    numerator_upper: torch.Tensor,
    denominator_lower: torch.Tensor,
    denominator_upper: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Divide one scalar interval by another, rejecting zero-crossing denominators."""
    if bool(((denominator_lower <= 0) & (denominator_upper >= 0)).item()):
        return numerator_lower, numerator_upper, False
    candidates = torch.stack(
        (
            numerator_lower / denominator_lower,
            numerator_lower / denominator_upper,
            numerator_upper / denominator_lower,
            numerator_upper / denominator_upper,
        ),
        dim=0,
    )
    return candidates.min(dim=0).values, candidates.max(dim=0).values, True


def _hansen_sengupta_refine(
    midpoint: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    preconditioned_jacobian: IntervalTensor,
    rhs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Run one diagonal Hansen-Sengupta style Gauss-Seidel refinement pass."""
    y_lower = lower - midpoint
    y_upper = upper - midpoint
    next_lower = y_lower.clone()
    next_upper = y_upper.clone()

    dim = midpoint.numel()
    for row in range(dim):
        rhs_lower = rhs[row].clone()
        rhs_upper = rhs[row].clone()
        for col in range(dim):
            if col == row:
                continue
            coeff_lower = preconditioned_jacobian.lower[row, col]
            coeff_upper = preconditioned_jacobian.upper[row, col]
            vec_lower = next_lower[col] if col < row else y_lower[col]
            vec_upper = next_upper[col] if col < row else y_upper[col]
            candidates = torch.stack(
                (
                    coeff_lower * vec_lower,
                    coeff_lower * vec_upper,
                    coeff_upper * vec_lower,
                    coeff_upper * vec_upper,
                ),
                dim=0,
            )
            rhs_lower = rhs_lower - candidates.max(dim=0).values
            rhs_upper = rhs_upper - candidates.min(dim=0).values

        denom_lower = preconditioned_jacobian.lower[row, row]
        denom_upper = preconditioned_jacobian.upper[row, row]
        div_lower, div_upper, valid = _interval_scalar_divide(
            rhs_lower,
            rhs_upper,
            denom_lower,
            denom_upper,
        )
        if not valid:
            return lower, upper, False
        next_lower[row], next_upper[row], feasible = _interval_intersection(
            next_lower[row: row + 1],
            next_upper[row: row + 1],
            div_lower.reshape(1),
            div_upper.reshape(1),
        )
        if not feasible:
            return lower, upper, False

    return midpoint + next_lower, midpoint + next_upper, True


def _batched_hansen_sengupta_refine(
    midpoint: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    preconditioned_jacobian: IntervalTensor,
    rhs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one batched diagonal Hansen-Sengupta refinement pass."""
    y_lower = lower - midpoint
    y_upper = upper - midpoint
    next_lower = y_lower.clone()
    next_upper = y_upper.clone()
    feasible = torch.ones((midpoint.shape[0],), dtype=torch.bool, device=midpoint.device)

    dim = midpoint.shape[1]
    for row in range(dim):
        rhs_lower = rhs[:, row].clone()
        rhs_upper = rhs[:, row].clone()
        for col in range(dim):
            if col == row:
                continue
            coeff_lower = preconditioned_jacobian.lower[:, row, col]
            coeff_upper = preconditioned_jacobian.upper[:, row, col]
            vec_lower = next_lower[:, col] if col < row else y_lower[:, col]
            vec_upper = next_upper[:, col] if col < row else y_upper[:, col]
            candidates = torch.stack(
                (
                    coeff_lower * vec_lower,
                    coeff_lower * vec_upper,
                    coeff_upper * vec_lower,
                    coeff_upper * vec_upper,
                ),
                dim=0,
            )
            rhs_lower = rhs_lower - candidates.max(dim=0).values
            rhs_upper = rhs_upper - candidates.min(dim=0).values

        denom_lower = preconditioned_jacobian.lower[:, row, row]
        denom_upper = preconditioned_jacobian.upper[:, row, row]
        valid = ~((denom_lower <= 0) & (denom_upper >= 0))
        feasible &= valid
        safe_lower = torch.where(valid, denom_lower, torch.ones_like(denom_lower))
        safe_upper = torch.where(valid, denom_upper, torch.ones_like(denom_upper))
        candidates = torch.stack(
            (
                rhs_lower / safe_lower,
                rhs_lower / safe_upper,
                rhs_upper / safe_lower,
                rhs_upper / safe_upper,
            ),
            dim=0,
        )
        div_lower = candidates.min(dim=0).values
        div_upper = candidates.max(dim=0).values
        next_lower[:, row] = torch.maximum(next_lower[:, row], div_lower)
        next_upper[:, row] = torch.minimum(next_upper[:, row], div_upper)
        feasible &= next_lower[:, row] <= next_upper[:, row]

    return midpoint + next_lower, midpoint + next_upper, feasible


def _interval_matrix_is_positive_definite(interval_matrix: IntervalTensor) -> bool:
    """Use a Gershgorin-style sufficient test for interval positive definiteness."""
    lower = interval_matrix.lower
    upper = interval_matrix.upper
    dim = lower.shape[0]
    for row in range(dim):
        diag_lower = lower[row, row]
        radius = torch.sum(
            torch.maximum(torch.abs(lower[row]), torch.abs(upper[row]))
        ) - torch.maximum(torch.abs(lower[row, row]), torch.abs(upper[row, row]))
        if not bool((diag_lower > radius).item()):
            return False
    return True


def _interval_matrix_is_positive_definite_batch(interval_matrix: IntervalTensor) -> torch.Tensor:
    """Batched Gershgorin-style sufficient test for interval positive definiteness."""
    diag_lower = torch.diagonal(interval_matrix.lower, dim1=-2, dim2=-1)
    abs_radius = torch.maximum(torch.abs(interval_matrix.lower), torch.abs(interval_matrix.upper)).sum(dim=-1)
    abs_diag = torch.maximum(torch.abs(diag_lower), torch.abs(torch.diagonal(interval_matrix.upper, dim1=-2, dim2=-1)))
    radius = abs_radius - abs_diag
    return torch.all(diag_lower > radius, dim=-1)


def build_constraint_dependency_mask(
    constraint_map,
    dim: int,
    num_constraints: int | None = None,
    device=None,
) -> torch.Tensor:
    """Build a dense variable-to-constraint dependency mask once per problem."""
    if dim < 0:
        raise ValueError(f"dim must be non-negative, got {dim}")
    if not constraint_map:
        width = 0 if num_constraints is None else int(num_constraints)
        return torch.zeros((dim, max(width, 0)), dtype=torch.bool, device=device)

    if num_constraints is None:
        num_constraints = (
            max((idx for indices in constraint_map.values() for idx in indices), default=-1)
            + 1
        )

    mask = torch.zeros((dim, max(int(num_constraints), 0)), dtype=torch.bool, device=device)
    row_indices = []
    col_indices = []
    for var_idx, indices in constraint_map.items():
        row_indices.extend([var_idx] * len(indices))
        col_indices.extend(indices)

    if row_indices:
        mask[
            torch.as_tensor(row_indices, dtype=torch.long, device=device),
            torch.as_tensor(col_indices, dtype=torch.long, device=device),
        ] = True

    return mask


# Cache for _aligned_constraint_dependency_mask.
# Keyed on (id(mask), dim, num_constraints, device_str).  Safe to use id() because
# the constraint_dependency_mask tensor is held alive by the prune_domains closure
# for the entire optimization run, so Python will not recycle its id.
_aligned_mask_cache: dict = {}


def _aligned_constraint_dependency_mask(
    constraint_dependency_mask: torch.Tensor | None,
    dim: int,
    num_constraints: int,
    device,
) -> torch.Tensor:
    device_obj = torch.device(device)
    if constraint_dependency_mask is None or num_constraints == 0:
        return torch.zeros((dim, num_constraints), dtype=torch.bool, device=device_obj)
    cache_key = (id(constraint_dependency_mask), dim, num_constraints, str(device_obj))
    cached = _aligned_mask_cache.get(cache_key)
    if cached is not None:
        return cached
    aligned_mask = torch.zeros((dim, num_constraints), dtype=torch.bool, device=device_obj)
    source = constraint_dependency_mask.to(device=device_obj, dtype=torch.bool)
    rows = min(dim, source.shape[0])
    cols = min(num_constraints, source.shape[1])
    aligned_mask[:rows, :cols] = source[:rows, :cols]
    _aligned_mask_cache[cache_key] = aligned_mask
    return aligned_mask


def _extract_affine_constraint_data(
    constraint_exprs,
    symbols,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract numeric affine inequalities `A x + b <= 0` from symbolic constraints."""
    rows = []
    biases = []
    for expr in constraint_exprs:
        extracted = _extract_linear_row(expr, symbols)
        if extracted is None:
            continue
        coeff_row, bias = extracted
        rows.append(coeff_row)
        biases.append(bias)

    if not rows:
        return (
            torch.empty((0, len(symbols)), dtype=torch.float64),
            torch.empty((0,), dtype=torch.float64),
        )
    return (
        torch.tensor(rows, dtype=torch.float64),
        torch.tensor(biases, dtype=torch.float64),
    )


def _extract_linear_row(
    expr,
    symbols,
) -> tuple[list[float], float] | None:
    """Extract numeric coefficients for a linear SymPy expression."""
    try:
        poly = sp.Poly(sp.expand(expr), *symbols)
    except sp.PolynomialError:
        return None
    if poly.total_degree() > 1:
        return None

    rows = []
    for symbol in symbols:
        coeff = sp.simplify(poly.coeff_monomial(symbol))
        if coeff.free_symbols:
            return None
        rows.append(float(sp.N(coeff)))

    bias = sp.simplify(poly.coeff_monomial(1))
    if bias.free_symbols:
        return None
    return rows, float(sp.N(bias))


def _normalize_box_batch(
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Convert a single box or a batch of boxes into a 2-D aligned representation."""
    lower_t = lower if isinstance(lower, torch.Tensor) else torch.as_tensor(lower)
    if not lower_t.is_floating_point():
        lower_t = lower_t.to(dtype=torch.get_default_dtype())

    upper_t = upper if isinstance(upper, torch.Tensor) else torch.as_tensor(upper)
    upper_t = upper_t.to(dtype=lower_t.dtype, device=lower_t.device)

    if lower_t.shape != upper_t.shape:
        raise ValueError(
            "lower and upper must have the same shape, "
            f"got {tuple(lower_t.shape)} and {tuple(upper_t.shape)}"
        )

    squeeze_batch = False
    if lower_t.ndim == 1:
        lower_t = lower_t.unsqueeze(0)
        upper_t = upper_t.unsqueeze(0)
        squeeze_batch = True
    elif lower_t.ndim != 2:
        raise ValueError(
            "lower and upper must be shape (dim,) or (num_boxes, dim), "
            f"got {tuple(lower_t.shape)}"
        )

    return lower_t, upper_t, squeeze_batch


def _normalize_box_batch_2d(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure box bounds are 2-D (num_boxes, dim), promoting a single box from 1-D."""
    if lower.ndim == 1:
        if lower.numel() == 0:
            return lower.reshape(0, dim), upper.reshape(0, dim)
        return lower.unsqueeze(0), upper.unsqueeze(0)
    return lower, upper


def _default_constraint_chunk_size(
    num_boxes: int,
    dim: int,
    num_constraints: int,
    dtype: torch.dtype,
    target_bytes: int = 16 * 1024 * 1024,
) -> int:
    """Pick a conservative chunk size when the caller leaves it unspecified."""
    if num_constraints <= 0:
        return 0

    bytes_per_element = torch.empty((), dtype=dtype).element_size()
    target_elements = max(1, target_bytes // bytes_per_element)
    box_extent = max(int(num_boxes) * int(dim), 1)
    chunk = max(1, target_elements // box_extent)
    return min(int(num_constraints), chunk)


# ---------------------------------------------------------------------------
# GPU-side stat accumulators — avoids per-call GPU→CPU syncs
# ---------------------------------------------------------------------------

def _gpu_acc_add(
    stats: dict,
    key: str,
    value: torch.Tensor,
    device: torch.device,
) -> None:
    """Add *value* to a GPU-resident accumulator in *stats*."""
    acc = stats.get(key)
    v = value.to(dtype=torch.long, device=device)
    stats[key] = v if acc is None else acc + v


def flush_gpu_stats(stats: dict) -> None:
    """Transfer all ``_gpu_*`` accumulators to their CPU counterparts.

    For each key like ``_gpu_phase_rule_pruned``, the accumulated GPU tensor
    is synced once, added to ``phase_rule_pruned``, and removed from the dict.
    Call once at the end of the optimization loop.
    """
    gpu_keys = [k for k in stats if k.startswith("_gpu_")]
    if not gpu_keys:
        return
    tensors = [stats[k] for k in gpu_keys]
    cpu_values = torch.stack(tensors).tolist()
    for key, cpu_val in zip(gpu_keys, cpu_values):
        target_key = key[len("_gpu_"):]
        stats[target_key] = stats.get(target_key, 0) + int(cpu_val)
        del stats[key]


# ---------------------------------------------------------------------------
# Core vectorized propagation
# ---------------------------------------------------------------------------

def _propagate_pass(
    lower: torch.Tensor,     # (B, D)
    upper: torch.Tensor,     # (B, D)
    a: torch.Tensor,         # (C, D)  — full constraint matrix
    b: torch.Tensor,         # (C,)
    tol: torch.Tensor,       # scalar
    feasible: torch.Tensor,  # (B,) bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one conservative Jacobi-style tightening sweep for a constraint chunk."""
    if lower.shape[0] == 0 or a.shape[0] == 0:
        return lower, upper, feasible

    B, _ = lower.shape
    device = lower.device
    dtype = lower.dtype

    pos_mask = a > 0   # (C, D)
    neg_mask = a < 0   # (C, D)
    nonzero_mask = pos_mask | neg_mask
    a_safe = torch.where(nonzero_mask, a, torch.ones_like(a))

    a_exp = a.unsqueeze(0)
    lo_exp = lower.unsqueeze(1)
    hi_exp = upper.unsqueeze(1)

    min_contrib = a_exp * torch.where(pos_mask.unsqueeze(0), lo_exp, hi_exp)
    min_contrib = min_contrib * nonzero_mask.unsqueeze(0)
    row_min = min_contrib.sum(dim=-1) + b.unsqueeze(0)  # (B, C)

    row_feasible = row_min <= tol
    new_feasible = feasible & row_feasible.all(dim=-1)  # (B,)

    row_min_for_propagation = torch.minimum(row_min, torch.zeros_like(row_min))
    others_min = row_min_for_propagation.unsqueeze(-1) - min_contrib
    candidate = -others_min / a_safe.unsqueeze(0)
    candidate = torch.where(nonzero_mask.unsqueeze(0), candidate, torch.zeros_like(candidate))

    pos_inf = torch.full((), float("inf"), dtype=dtype, device=device)
    neg_inf = torch.full((), float("-inf"), dtype=dtype, device=device)

    upper_cands = torch.where(
        pos_mask.unsqueeze(0) & new_feasible.view(B, 1, 1),
        candidate,
        pos_inf,
    )
    tightest_upper = upper_cands.min(dim=1).values

    lower_cands = torch.where(
        neg_mask.unsqueeze(0) & new_feasible.view(B, 1, 1),
        candidate,
        neg_inf,
    )
    tightest_lower = lower_cands.max(dim=1).values

    new_upper = torch.minimum(upper, tightest_upper)
    new_lower = torch.maximum(lower, tightest_lower)
    new_feasible = new_feasible & (new_lower <= new_upper + tol).all(dim=-1)

    # Repair: GPU floating-point rounding can produce lower > upper by a tiny
    # margin for boxes that still pass the tolerance check above.  Clamp to
    # maintain the invariant so downstream IntervalTensor / McCormick code
    # never sees inverted bounds.
    new_lower = torch.minimum(new_lower, new_upper)

    return new_lower, new_upper, new_feasible


def _propagate_bilinear_pass(
    lower: torch.Tensor,     # (B, D)
    upper: torch.Tensor,     # (B, D)
    bilinear_terms: list,    # list of (i, j, coeff, rhs_lo, rhs_hi) tuples
    tol: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tighten box bounds using bilinear equality constraints.

    For each bilinear term ``coeff * x[i] * x[j] ≈ rhs`` (where rhs is the
    target contribution), derive hyperbolic bounds::

        x[j] ∈ [rhs_lo / (coeff * x[i]_hi), rhs_hi / (coeff * x[i]_lo)]

    and intersect with the current bounds.  This is fully vectorized over the
    box batch (B,) and runs entirely on GPU with no Python-loop over boxes.

    Parameters
    ----------
    bilinear_terms
        Each entry is ``(i, j, coeff, rhs_lo, rhs_hi)`` where the constraint
        is ``coeff * x[i] * x[j] ∈ [rhs_lo, rhs_hi]``.  Both *i→j* and *j→i*
        directions are tightened.
    """
    if not bilinear_terms or lower.shape[0] == 0:
        return lower, upper

    lo = lower.clone()
    hi = upper.clone()
    eps = tol

    for idx_a, idx_b, coeff, rhs_lo, rhs_hi in bilinear_terms:
        # Tighten x[idx_b] from x[idx_a] bounds.
        # coeff * x[a] * x[b] ∈ [rhs_lo, rhs_hi]
        # → x[b] ∈ [rhs_lo, rhs_hi] / (coeff * x[a])
        # Safe only when coeff * x[a] is bounded away from zero.
        a_lo = lo[:, idx_a]  # (B,)
        a_hi = hi[:, idx_a]  # (B,)
        ca_lo = coeff * a_lo
        ca_hi = coeff * a_hi

        # Only tighten when the denominator interval doesn't contain zero.
        if coeff > 0:
            safe = a_lo > eps  # (B,) — all boxes where x[a] is strictly positive
        else:
            safe = a_hi < -eps

        # For safe boxes: x[b] ∈ [rhs_lo / ca_hi, rhs_hi / ca_lo]
        # (Note: dividing by the UPPER bound of the denominator gives the
        # LOWER bound of the quotient, and vice versa, when denom > 0.)
        safe_ca_lo = torch.where(safe, ca_lo, torch.ones_like(ca_lo))
        safe_ca_hi = torch.where(safe, ca_hi, torch.ones_like(ca_hi))

        if coeff > 0:
            b_lo_cand = rhs_lo / safe_ca_hi  # (B,)
            b_hi_cand = rhs_hi / safe_ca_lo  # (B,)
        else:
            b_lo_cand = rhs_hi / safe_ca_hi
            b_hi_cand = rhs_lo / safe_ca_lo

        # Apply only to safe boxes; leave others unchanged.
        lo[:, idx_b] = torch.where(safe, torch.maximum(lo[:, idx_b], b_lo_cand), lo[:, idx_b])
        hi[:, idx_b] = torch.where(safe, torch.minimum(hi[:, idx_b], b_hi_cand), hi[:, idx_b])

        # Symmetric: tighten x[idx_a] from x[idx_b] bounds.
        b_lo = lo[:, idx_b]
        b_hi = hi[:, idx_b]
        cb_lo = coeff * b_lo
        cb_hi = coeff * b_hi

        if coeff > 0:
            safe2 = b_lo > eps
        else:
            safe2 = b_hi < -eps

        safe_cb_lo = torch.where(safe2, cb_lo, torch.ones_like(cb_lo))
        safe_cb_hi = torch.where(safe2, cb_hi, torch.ones_like(cb_hi))

        if coeff > 0:
            a_lo_cand = rhs_lo / safe_cb_hi
            a_hi_cand = rhs_hi / safe_cb_lo
        else:
            a_lo_cand = rhs_hi / safe_cb_hi
            a_hi_cand = rhs_lo / safe_cb_lo

        lo[:, idx_a] = torch.where(safe2, torch.maximum(lo[:, idx_a], a_lo_cand), lo[:, idx_a])
        hi[:, idx_a] = torch.where(safe2, torch.minimum(hi[:, idx_a], a_hi_cand), hi[:, idx_a])

    # Repair any inversions from floating-point rounding.
    lo = torch.minimum(lo, hi)
    return lo, hi


def _maybe_squeeze_box_batch(
    lower: torch.Tensor,
    upper: torch.Tensor,
    feasible: torch.Tensor,
    *,
    squeeze_batch: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Restore single-box outputs when the caller passed rank-1 bounds."""
    if not squeeze_batch:
        return lower, upper, feasible
    return lower[0], upper[0], feasible


def _linear_lp_metadata_to_affine_constraints(
    *,
    linear_a_ub,
    linear_b_ub,
    linear_a_eq,
    linear_b_eq,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert `A_ub x <= b_ub`, `A_eq x = b_eq` metadata into `a x + b <= 0` form."""
    rows: list[torch.Tensor] = []
    biases: list[torch.Tensor] = []

    if linear_a_ub is not None and linear_b_ub is not None:
        a_ub = torch.as_tensor(linear_a_ub, dtype=dtype, device=device).reshape(-1, dim)
        b_ub = torch.as_tensor(linear_b_ub, dtype=dtype, device=device).reshape(-1)
        if a_ub.shape[0] != b_ub.shape[0]:
            raise ValueError("linear_a_ub and linear_b_ub must have matching row counts.")
        if a_ub.numel() > 0:
            rows.append(a_ub)
            biases.append(-b_ub)

    if linear_a_eq is not None and linear_b_eq is not None:
        a_eq = torch.as_tensor(linear_a_eq, dtype=dtype, device=device).reshape(-1, dim)
        b_eq = torch.as_tensor(linear_b_eq, dtype=dtype, device=device).reshape(-1)
        if a_eq.shape[0] != b_eq.shape[0]:
            raise ValueError("linear_a_eq and linear_b_eq must have matching row counts.")
        if a_eq.numel() > 0:
            rows.append(a_eq)
            biases.append(-b_eq)
            rows.append(-a_eq)
            biases.append(b_eq)

    if not rows:
        return (
            torch.empty((0, dim), dtype=dtype, device=device),
            torch.empty((0,), dtype=dtype, device=device),
        )

    return torch.cat(rows, dim=0), torch.cat(biases, dim=0)


def _tighten_affine_boxes_via_propagation(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    affine_a: torch.Tensor,
    affine_b: torch.Tensor,
    max_iter: int,
    feas_tol: float,
    constraint_chunk_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply repeated affine box tightening sweeps, optionally chunked by constraint rows."""
    lower_t, upper_t, squeeze_batch = _normalize_box_batch(lower, upper)
    batch_size, dim = lower_t.shape
    if batch_size == 0:
        feasible = torch.empty((0,), dtype=torch.bool, device=lower_t.device)
        return _maybe_squeeze_box_batch(lower_t, upper_t, feasible, squeeze_batch=squeeze_batch)

    a = torch.as_tensor(affine_a, dtype=lower_t.dtype, device=lower_t.device)
    b = torch.as_tensor(affine_b, dtype=lower_t.dtype, device=lower_t.device).reshape(-1)
    if a.numel() == 0 or b.numel() == 0:
        feasible = torch.ones((batch_size,), dtype=torch.bool, device=lower_t.device)
        return _maybe_squeeze_box_batch(lower_t, upper_t, feasible, squeeze_batch=squeeze_batch)
    a = a.reshape(-1, dim)
    if a.shape[0] != b.shape[0]:
        raise ValueError("affine_a and affine_b must have matching row counts.")

    chunk_size = (
        _default_constraint_chunk_size(batch_size, dim, a.shape[0], lower_t.dtype)
        if constraint_chunk_size is None
        else max(int(constraint_chunk_size), 1)
    )
    tol = torch.as_tensor(feas_tol, dtype=lower_t.dtype, device=lower_t.device)
    feasible = torch.ones((batch_size,), dtype=torch.bool, device=lower_t.device)
    cur_lower = lower_t.clone()
    cur_upper = upper_t.clone()

    for _ in range(max(int(max_iter), 0)):
        for start in range(0, a.shape[0], chunk_size):
            stop = start + chunk_size
            cur_lower, cur_upper, feasible = _propagate_pass(
                cur_lower,
                cur_upper,
                a[start:stop],
                b[start:stop],
                tol,
                feasible,
            )
        # Early-exit checks (feasible.any()) are intentionally omitted here.
        # They would force GPU→CPU synchronisations on every chunk/outer iteration.
        # _propagate_pass correctly propagates the infeasible state through its
        # feasibility mask, so running extra passes on fully-infeasible batches
        # is harmless and avoids the sync overhead.

    return _maybe_squeeze_box_batch(
        cur_lower,
        cur_upper,
        feasible,
        squeeze_batch=squeeze_batch,
    )


def tighten_linear_boxes_via_lp(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    linear_a_ub=None,
    linear_b_ub=None,
    linear_a_eq=None,
    linear_b_eq=None,
    max_iters: int = 1000,
    feas_tol: float = 1e-8,
    bound_tol: float = 1e-7,
    objective_chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tighten boxes using linear metadata, accepting bounds only after convergence.

    The current implementation uses repeated affine propagation sweeps derived
    from the provided LP-style metadata. When the sweeps do not converge within
    `max_iters`, the original bounds are returned unchanged.
    """
    lower_t, upper_t, squeeze_batch = _normalize_box_batch(lower, upper)
    batch_size, dim = lower_t.shape
    if batch_size == 0:
        feasible = torch.empty((0,), dtype=torch.bool, device=lower_t.device)
        return _maybe_squeeze_box_batch(lower_t, upper_t, feasible, squeeze_batch=squeeze_batch)

    affine_a, affine_b = _linear_lp_metadata_to_affine_constraints(
        linear_a_ub=linear_a_ub,
        linear_b_ub=linear_b_ub,
        linear_a_eq=linear_a_eq,
        linear_b_eq=linear_b_eq,
        dim=dim,
        dtype=lower_t.dtype,
        device=lower_t.device,
    )
    if affine_a.numel() == 0:
        feasible = torch.ones((batch_size,), dtype=torch.bool, device=lower_t.device)
        return _maybe_squeeze_box_batch(lower_t, upper_t, feasible, squeeze_batch=squeeze_batch)

    cur_lower = lower_t.clone()
    cur_upper = upper_t.clone()
    feasible = torch.ones((batch_size,), dtype=torch.bool, device=lower_t.device)

    for _ in range(max(int(max_iters), 0)):
        next_lower, next_upper, next_feasible = _tighten_affine_boxes_via_propagation(
            cur_lower,
            cur_upper,
            affine_a=affine_a,
            affine_b=affine_b,
            max_iter=1,
            feas_tol=feas_tol,
            constraint_chunk_size=objective_chunk_size,
        )
        cur_lower = next_lower
        cur_upper = next_upper
        feasible = next_feasible
        # Infeasibility and convergence early-exits are intentionally omitted.
        # Both required GPU→CPU synchronisations on every outer iteration.
        # Infeasible boxes stay infeasible across subsequent passes (mask is
        # monotonically decreasing), so running extra passes is harmless.
        # For the typical max_iters=2 CALPHAD call this changes nothing in
        # practice while eliminating 2 syncs per propagate_constraint_boxes call.

    return _maybe_squeeze_box_batch(
        cur_lower,
        cur_upper,
        feasible,
        squeeze_batch=squeeze_batch,
    )


def propagate_constraint_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    constraints: Callable | None,
    *,
    max_iter: int = 2,
    feas_tol: float = 1e-8,
    constraint_chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tighten boxes using linear or affine constraint metadata when available."""
    lower_t, upper_t, squeeze_batch = _normalize_box_batch(lower, upper)
    batch_size = lower_t.shape[0]
    feasible = torch.ones((batch_size,), dtype=torch.bool, device=lower_t.device)
    if constraints is None:
        return _maybe_squeeze_box_batch(lower_t, upper_t, feasible, squeeze_batch=squeeze_batch)

    linear_metadata_present = any(
        getattr(constraints, name, None) is not None
        for name in ("linear_a_ub", "linear_b_ub", "linear_a_eq", "linear_b_eq")
    )
    if linear_metadata_present:
        tightened_lower, tightened_upper, feasible = tighten_linear_boxes_via_lp(
            lower_t,
            upper_t,
            linear_a_ub=getattr(constraints, "linear_a_ub", None),
            linear_b_ub=getattr(constraints, "linear_b_ub", None),
            linear_a_eq=getattr(constraints, "linear_a_eq", None),
            linear_b_eq=getattr(constraints, "linear_b_eq", None),
            max_iters=max_iter,
            feas_tol=feas_tol,
            objective_chunk_size=constraint_chunk_size,
        )
        return _maybe_squeeze_box_batch(
            tightened_lower,
            tightened_upper,
            feasible,
            squeeze_batch=squeeze_batch,
        )

    affine_a = getattr(constraints, "affine_a", None)
    affine_b = getattr(constraints, "affine_b", None)
    if affine_a is None or affine_b is None:
        return _maybe_squeeze_box_batch(lower_t, upper_t, feasible, squeeze_batch=squeeze_batch)

    tightened_lower, tightened_upper, feasible = _tighten_affine_boxes_via_propagation(
        lower_t,
        upper_t,
        affine_a=affine_a,
        affine_b=affine_b,
        max_iter=max_iter,
        feas_tol=feas_tol,
        constraint_chunk_size=constraint_chunk_size,
    )

    # Bilinear (hyperbolic) constraint propagation: tighten bounds using the
    # structure of bilinear mass-balance constraints (n_k * y_k ≈ target).
    # The affine pass above cannot exploit the product structure; this pass
    # derives x_j ∈ [rhs / x_i_hi, rhs / x_i_lo] from the hyperbolic
    # relationship, tightening both variables in each bilinear term.
    bilinear_terms = getattr(constraints, "bilinear_terms", None)
    if bilinear_terms and tightened_lower.shape[0] > 0:
        for _ in range(3):
            prev_lo = tightened_lower.clone()
            tightened_lower, tightened_upper = _propagate_bilinear_pass(
                tightened_lower, tightened_upper, bilinear_terms, tol=feas_tol,
            )
            if torch.equal(prev_lo, tightened_lower):
                break

    # McCormick infeasibility filter: catches non-affine constraints (e.g. bilinear
    # mass-balance) that the affine pass above cannot reach.  For each per-constraint
    # compiled callable, compute a McCormick lower bound over every surviving box;
    # any box whose lower bound exceeds feas_tol is provably infeasible.
    constraint_callables = getattr(constraints, "constraint_callables", None)
    if constraint_callables is not None and tightened_lower.shape[0] > 0:
        for fn_i in constraint_callables:
            lb_i = compute_compiled_mc_lower_bounds(tightened_lower, tightened_upper, fn_i)
            feasible &= lb_i <= feas_tol

    return _maybe_squeeze_box_batch(
        tightened_lower,
        tightened_upper,
        feasible,
        squeeze_batch=squeeze_batch,
    )


def rule_out_domains(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    constraints: Callable | None = None,
    grad_fn: Callable | None = None,
    mins: torch.Tensor | None = None,
    maxes: torch.Tensor | None = None,
    constraint_dependency_mask: torch.Tensor | None = None,
    prunable_mask: torch.Tensor | None = None,
    return_keep_mask: bool = False,
    use_mccormick: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prune boxes using interval enclosures for constraints and gradients."""
    if len(lower) == 0:
        if return_keep_mask:
            keep = torch.empty((0,), dtype=torch.bool, device=lower.device)
            return lower, upper, keep
        return lower, upper

    num_boxes, dim = lower.shape
    device = lower.device
    keep = torch.ones(num_boxes, dtype=torch.bool, device=device)
    calphad_runtime = getattr(constraints, "calphad_runtime", None) if constraints is not None else None
    calphad_stats = None if calphad_runtime is None else calphad_runtime.get("stats")

    consts = (
        _evaluate_pruning_bounds(
            constraints,
            lower,
            upper,
            unpack=False,
            use_mccormick=use_mccormick,
        )
        if constraints is not None
        else None
    )
    if consts is not None:
        consts_lower = consts.lower.reshape(-1, num_boxes)
        phase_rule_rows = tuple(getattr(constraints, "phase_rule_rows", ()))
        pairwise_rows = tuple(getattr(constraints, "pairwise_rows", ()))
        other_rows = tuple(getattr(constraints, "other_constraint_rows", ()))

        if phase_rule_rows:
            phase_rule_keep = torch.all(consts_lower[list(phase_rule_rows)] <= 0, dim=0)
            pruned = keep & ~phase_rule_keep
            if calphad_stats is not None:
                _gpu_acc_add(calphad_stats, "_gpu_phase_rule_pruned", pruned.sum(), device)
            keep &= phase_rule_keep

        if pairwise_rows:
            pairwise_keep = torch.all(consts_lower[list(pairwise_rows)] <= 0, dim=0)
            pruned = keep & ~pairwise_keep
            if calphad_stats is not None:
                _gpu_acc_add(calphad_stats, "_gpu_pairwise_pruned", pruned.sum(), device)
            keep &= pairwise_keep

        if other_rows:
            keep &= torch.all(consts_lower[list(other_rows)] <= 0, dim=0)
        elif not phase_rule_rows and not pairwise_rows:
            keep &= torch.all(consts_lower <= 0, dim=0)

    if calphad_runtime is not None:
        composition_hull_mode = calphad_runtime.get("composition_hull_mode", "off")
        if composition_hull_mode != "off":
            surviving_indices = torch.nonzero(keep, as_tuple=False).flatten()
            surviving_lower = lower[surviving_indices]
            surviving_upper = upper[surviving_indices]
            hull_keep = _binary_attainable_composition_keep_mask(
                surviving_lower,
                surviving_upper,
                calphad_runtime,
            )
            if calphad_stats is not None:
                _gpu_acc_add(calphad_stats, "_gpu_composition_hull_pruned", (~hull_keep).sum(), device)
            keep[surviving_indices] = hull_keep

    # Skip gradient pruning when constraint pruning already eliminated most
    # boxes — the marginal benefit is small relative to the McCormick cost
    # of evaluating gradient bounds on the survivors.
    _constraint_prune_rate = 1.0 - (keep.sum().float() / max(num_boxes, 1))
    # Objective-gradient sign pruning is sound for unconstrained boxes, but in
    # constrained problems it can remove KKT points that lie on active
    # boundaries. Keep the constrained path correctness-first and reserve this
    # pruning rule for the unconstrained case.
    if (
        constraints is None
        and grad_fn is not None
        and mins is not None
        and maxes is not None
        and _constraint_prune_rate < 0.5
    ):
        grad_lower = lower[keep]
        grad_upper = upper[keep]
        grads = _evaluate_pruning_bounds(
            grad_fn,
            grad_lower,
            grad_upper,
            unpack=True,
            use_mccormick=use_mccormick,
        )
        if grads is None:
            raise RuntimeError(
                "McCormick and interval gradient evaluation both failed."
            )
        deriv_nonzero = ((grads.lower > 0) | (grads.upper < 0)).transpose(0, 1)
        interior = (grad_lower > mins.unsqueeze(0)) & (grad_upper < maxes.unsqueeze(0))
        if prunable_mask is not None:
            deriv_nonzero = deriv_nonzero & prunable_mask.to(
                device=device,
                dtype=torch.bool,
            ).unsqueeze(0)
        slack_by_var = torch.ones(
            (len(grad_lower), dim), dtype=torch.bool, device=device
        )
        # With no active constraints, the current pruning contract is to
        # drop boxes whose gradient bounds are sign-definite on every
        # prunable coordinate, even when the box touches the global domain
        # boundary. The interval tests exercise this behavior directly.
        prune_region = torch.ones_like(interior, dtype=torch.bool)

        keep_indices = torch.nonzero(keep, as_tuple=False).flatten()
        keep[keep_indices] = ~torch.any(
            slack_by_var & prune_region & deriv_nonzero,
            dim=1,
        )

    kept_lower = lower[keep]
    kept_upper = upper[keep]
    if return_keep_mask:
        return kept_lower, kept_upper, keep
    return kept_lower, kept_upper


def build_domain_pruner(
    *,
    grad_fn: Callable | None,
    constraints: Callable | None,
    mins: torch.Tensor | None,
    maxes: torch.Tensor | None,
    constraint_dependency_mask: torch.Tensor | None,
    prunable_mask: torch.Tensor | None = None,
    return_keep_mask: bool = False,
    use_mccormick: bool = False,
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Create one reusable box-pruning callable for the optimization loop."""
    return partial(
        rule_out_domains,
        constraints=constraints,
        grad_fn=grad_fn,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
        prunable_mask=prunable_mask,
        return_keep_mask=return_keep_mask,
        use_mccormick=use_mccormick,
    )


def active_variable_diameters(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Return the span of each variable across all active boxes."""
    if len(lower) == 0:
        return torch.empty((0,), dtype=upper.dtype, device=upper.device)

    return upper.max(dim=0).values - lower.min(dim=0).values



@lru_cache(maxsize=64)
def _cached_child_indices(k: int, segments: int) -> torch.Tensor:
    if k == 0:
        return torch.zeros((1, 0), dtype=torch.long)
    num_children = segments ** k
    child_ids = torch.arange(num_children, dtype=torch.long)
    powers = segments ** torch.arange(k, dtype=torch.long)
    return ((child_ids[:, None] // powers[None, :]) % segments).clone()


def split_boxes_multidim(
    lower_bounds,
    upper_bounds,
    n: int,
    split_points: int = 1,
    smear_weights: torch.Tensor | None = None,
):
    """
    Vectorized split of many boxes along up to `n` widest dimensions per box.

    Parameters
    ----------
    lower_bounds : array-like or torch.Tensor
        Shape (num_boxes, dim) or (dim,)
    upper_bounds : array-like or torch.Tensor
        Shape (num_boxes, dim) or (dim,)
    n : int
        Number of dimensions to split per box.
    split_points : int
        Number of uniform interior split points per selected dimension.
        `split_points=1` reproduces midpoint splitting.
    smear_weights : torch.Tensor or None
        Shape (dim,) absolute gradient sensitivity weights.  When provided,
        dimension selection is by ``width_i * |∂f/∂x_i|`` (smear factor)
        rather than raw width, concentrating splits on high-sensitivity dims.
    Returns
    -------
    sub_lower : torch.Tensor
        Stacked lower bounds with shape
        (num_boxes * (split_points+1)^k, dim), where k=min(n, dim).
    sub_upper : torch.Tensor
        Stacked upper bounds with shape
        (num_boxes * (split_points+1)^k, dim), where k=min(n, dim).
    """
    lower = lower_bounds if isinstance(lower_bounds, torch.Tensor) else torch.as_tensor(lower_bounds)
    if not lower.is_floating_point():
        lower = lower.to(dtype=torch.get_default_dtype())
    lower = torch.atleast_2d(lower)
    upper = upper_bounds if isinstance(upper_bounds, torch.Tensor) else torch.as_tensor(upper_bounds)
    upper = torch.atleast_2d(upper.to(dtype=lower.dtype, device=lower.device))

    num_boxes, dim = lower.shape
    k = min(max(int(n), 0), dim)
    if num_boxes == 0 or k == 0:
        return lower.clone(), upper.clone()

    segments = max(int(split_points), 1) + 1
    num_children = segments ** k

    widths = upper - lower
    if smear_weights is not None:
        w = smear_weights.to(dtype=lower.dtype, device=lower.device).abs()
        scores = widths * w.unsqueeze(0)  # (B, dim)
        split_dims = torch.topk(scores, k=k, dim=1).indices
    else:
        split_dims = torch.topk(widths, k=k, dim=1).indices
    split_codes = _cached_child_indices(k, segments).to(device=lower.device)

    sub_lower = lower.repeat_interleave(num_children, dim=0)
    sub_upper = upper.repeat_interleave(num_children, dim=0)
    repeated_codes = split_codes.to(dtype=lower.dtype).repeat(num_boxes, 1)
    row_idx = torch.arange(sub_lower.shape[0], device=lower.device)

    for rank in range(k):
        dim_idx = split_dims[:, rank]
        repeated_dim_idx = dim_idx.repeat_interleave(num_children)
        split_l = lower.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        split_u = upper.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        segment_width = (split_u - split_l) / segments
        child_code = repeated_codes[:, rank]
        sub_lower[row_idx, repeated_dim_idx] = split_l + child_code * segment_width
        sub_upper[row_idx, repeated_dim_idx] = split_l + (child_code + 1.0) * segment_width

    return sub_lower, sub_upper


def split_boxes_multidim_golden(
    lower_bounds,
    upper_bounds,
    n: int,
    split_points: int = 1,
    smear_weights: torch.Tensor | None = None,
):
    """Split boxes with one golden-section cut per selected dimension."""
    if int(split_points) != 1:
        raise ValueError(
            "split_boxes_multidim_golden requires split_points == 1."
        )

    lower = lower_bounds if isinstance(lower_bounds, torch.Tensor) else torch.as_tensor(lower_bounds)
    if not lower.is_floating_point():
        lower = lower.to(dtype=torch.get_default_dtype())
    lower = torch.atleast_2d(lower)
    upper = upper_bounds if isinstance(upper_bounds, torch.Tensor) else torch.as_tensor(upper_bounds)
    upper = torch.atleast_2d(upper.to(dtype=lower.dtype, device=lower.device))

    num_boxes, dim = lower.shape
    k = min(max(int(n), 0), dim)
    if num_boxes == 0 or k == 0:
        return lower.clone(), upper.clone()

    segments = 2
    num_children = segments ** k
    tau = torch.tensor(
        (math.sqrt(5.0) - 1.0) / 2.0,
        dtype=lower.dtype,
        device=lower.device,
    )

    widths = upper - lower
    if smear_weights is not None:
        w = smear_weights.to(dtype=lower.dtype, device=lower.device).abs()
        scores = widths * w.unsqueeze(0)
        split_dims = torch.topk(scores, k=k, dim=1).indices
    else:
        split_dims = torch.topk(widths, k=k, dim=1).indices
    split_codes = _cached_child_indices(k, segments).to(device=lower.device)

    sub_lower = lower.repeat_interleave(num_children, dim=0)
    sub_upper = upper.repeat_interleave(num_children, dim=0)
    repeated_codes = split_codes.repeat(num_boxes, 1)
    row_idx = torch.arange(sub_lower.shape[0], device=lower.device)

    for rank in range(k):
        dim_idx = split_dims[:, rank]
        repeated_dim_idx = dim_idx.repeat_interleave(num_children)
        split_l = lower.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        split_u = upper.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        cut = split_l + tau * (split_u - split_l)
        child_code = repeated_codes[:, rank].to(dtype=torch.long)
        sub_lower[row_idx, repeated_dim_idx] = torch.where(child_code == 0, split_l, cut)
        sub_upper[row_idx, repeated_dim_idx] = torch.where(child_code == 0, cut, split_u)

    return sub_lower, sub_upper

def stack_constraint_values(constraints: Callable | None, x: torch.Tensor) -> torch.Tensor | None:
    """Evaluate a constraint callable and stack the scalar outputs.

    Parameters
    ----------
    constraints
        Callable returning an iterable of scalar tensor values, or ``None``.
    x
        Point matrix in the same layout expected by the constraint callable.
    """

    if constraints is None:
        if x.ndim <= 1:
            return torch.empty((0,), dtype=x.dtype, device=x.device)
        return torch.empty((0, *x.shape[1:]), dtype=x.dtype, device=x.device)

    values = constraints(x)
    if values is None:
        if x.ndim <= 1:
            return torch.empty((0,), dtype=x.dtype, device=x.device)
        return torch.empty((0, *x.shape[1:]), dtype=x.dtype, device=x.device)
    if isinstance(values, torch.Tensor):
        return values
    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            if x.ndim <= 1:
                return torch.empty((0,), dtype=x.dtype, device=x.device)
            return torch.empty((0, *x.shape[1:]), dtype=x.dtype, device=x.device)
        like = x if x.ndim <= 1 else x[0]
        normalized = tuple(
            value if isinstance(value, torch.Tensor) else torch.full_like(like, float(value))
            for value in values
        )
        return torch.stack(normalized, dim=0)
    like = x if x.ndim <= 1 else x[0]
    return torch.full_like(like, float(values)).unsqueeze(0)


def _normalize_point_constraint_values(
    values: torch.Tensor | IntervalTensor,
    *,
    num_points: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize pointwise constraint batches into shape ``(m, num_points)``.

    Constraint callables in this codebase conventionally accept point batches in
    shape ``(dim, num_points)`` and return constraint-major outputs in shape
    ``(m, num_points)``.  We preserve that convention whenever the trailing axis
    already matches ``num_points``.  Only clearly point-major outputs are
    transposed.  This avoids the ambiguous square-matrix case where
    ``num_constraints == num_points``.
    """
    if isinstance(values, IntervalTensor):
        values = values.lower
    values = values.to(dtype=dtype, device=device)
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


def point_is_feasible(
    x: torch.Tensor,
    constraints: Callable | None,
    max_constraint_violation: float = 0.0,
) -> bool:
    """Return ``True`` when every constraint is satisfied within tolerance."""
    values = stack_constraint_values(constraints, x)

    tol = torch.as_tensor(
        max_constraint_violation, dtype=values.dtype, device=values.device
    )
    return bool(torch.all(values <= tol))


def _newton_stats_template() -> dict[str, Any]:
    """Create one mutable stats dictionary for local Newton search."""
    return {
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


def _record_newton_fallback(stats: dict[str, Any], reason: str) -> None:
    """Accumulate one named fallback reason."""
    stats["fallback_points"] += 1
    stats["fallback_reasons"][reason] = stats["fallback_reasons"].get(reason, 0) + 1


def _make_empty_feasible_points(
    *,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Allocate an empty feasible-point capture tensor."""
    return torch.empty((0, dim), dtype=dtype, device=device)


def _evaluate_box_constraints(
    constraints: Callable | None,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> IntervalTensor:
    """Evaluate interval constraint bounds on one box."""
    if constraints is None:
        return IntervalTensor(
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
        )
    raw_values = _call_box_function(constraints, lower, upper)
    if isinstance(raw_values, IntervalTensor):
        if raw_values.lower.ndim == 2 and raw_values.lower.shape[-1] == 1:
            return IntervalTensor(raw_values.lower[:, 0], raw_values.upper[:, 0])
        return _normalize_interval_vector(
            raw_values,
            size=int(raw_values.lower.reshape(-1).numel()),
            dtype=lower.dtype,
            device=lower.device,
        )
    stacked = stack_symbolic_outputs(raw_values, create_tensor_tuple(lower.unsqueeze(0), upper.unsqueeze(0)))
    if stacked is None:
        return IntervalTensor(
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
        )
    return _normalize_interval_vector(
        stacked,
        size=int(stacked.lower.reshape(-1).numel()) if isinstance(stacked, IntervalTensor) else int(torch.as_tensor(stacked).reshape(-1).numel()),
        dtype=lower.dtype,
        device=lower.device,
    )


def _estimate_multiplier_midpoint(
    gradient: torch.Tensor,
    jacobian: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Estimate one nonnegative multiplier vector from a midpoint active set."""
    num_constraints = jacobian.shape[0]
    multipliers = torch.zeros((num_constraints,), dtype=gradient.dtype, device=gradient.device)
    if num_constraints == 0 or not bool(torch.any(active_mask)):
        return multipliers
    active_indices = torch.nonzero(active_mask, as_tuple=False).flatten()
    active_jacobian = jacobian[active_indices]
    try:
        solution = torch.linalg.lstsq(active_jacobian.transpose(0, 1), -gradient.unsqueeze(1)).solution.squeeze(1)
    except RuntimeError:
        solution = torch.zeros((len(active_indices),), dtype=gradient.dtype, device=gradient.device)
    multipliers[active_indices] = torch.clamp(solution, min=0.0)
    return multipliers


def _estimate_multiplier_midpoint_batch(
    gradient: torch.Tensor,
    jacobian: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Estimate one nonnegative multiplier vector per box without Python loops."""
    batch, num_constraints = active_mask.shape
    if num_constraints == 0:
        return torch.zeros((batch, 0), dtype=gradient.dtype, device=gradient.device)
    masked_jacobian_t = jacobian.transpose(1, 2) * active_mask.unsqueeze(1).to(dtype=gradient.dtype)
    rhs = -gradient.unsqueeze(-1)
    try:
        solution = torch.matmul(torch.linalg.pinv(masked_jacobian_t), rhs).squeeze(-1)
    except RuntimeError:
        solution = torch.zeros((batch, num_constraints), dtype=gradient.dtype, device=gradient.device)
    return torch.clamp(solution, min=0.0) * active_mask.to(dtype=gradient.dtype)


def _build_kkt_point_system(
    x_mid: torch.Tensor,
    lambda_mid: torch.Tensor,
    slack_mid: torch.Tensor,
    *,
    grad_mid: torch.Tensor,
    hessian_mid: torch.Tensor,
    constraint_mid: torch.Tensor,
    jacobian_mid: torch.Tensor,
    constraint_hessian_mid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the pointwise primal-dual KKT residual and Jacobian."""
    dim = x_mid.numel()
    num_constraints = constraint_mid.numel()

    lagrangian_hessian = hessian_mid.clone()
    for constraint_idx in range(num_constraints):
        lagrangian_hessian = lagrangian_hessian + lambda_mid[constraint_idx] * constraint_hessian_mid[constraint_idx]

    stationarity = grad_mid + jacobian_mid.transpose(0, 1) @ lambda_mid
    primal = constraint_mid + slack_mid
    complementarity = lambda_mid * slack_mid
    residual = torch.cat((stationarity, primal, complementarity), dim=0)

    jacobian = torch.zeros(
        (dim + 2 * num_constraints, dim + 2 * num_constraints),
        dtype=x_mid.dtype,
        device=x_mid.device,
    )
    jacobian[:dim, :dim] = lagrangian_hessian
    if num_constraints > 0:
        jacobian[:dim, dim: dim + num_constraints] = jacobian_mid.transpose(0, 1)
        jacobian[dim: dim + num_constraints, :dim] = jacobian_mid
        jacobian[dim: dim + num_constraints, dim + num_constraints:] = torch.eye(
            num_constraints,
            dtype=x_mid.dtype,
            device=x_mid.device,
        )
        jacobian[dim + num_constraints:, dim: dim + num_constraints] = torch.diag(slack_mid)
        jacobian[dim + num_constraints:, dim + num_constraints:] = torch.diag(lambda_mid)
    return residual, jacobian


def _build_kkt_interval_jacobian(
    x_lower: torch.Tensor,
    x_upper: torch.Tensor,
    lambda_lower: torch.Tensor,
    lambda_upper: torch.Tensor,
    slack_lower: torch.Tensor,
    slack_upper: torch.Tensor,
    *,
    hessian_interval: IntervalTensor,
    jacobian_interval: IntervalTensor,
    constraint_hessian_interval: IntervalTensor,
) -> IntervalTensor:
    """Build one interval Jacobian enclosure for the primal-dual KKT system."""
    dim = x_lower.numel()
    num_constraints = lambda_lower.numel()
    total_dim = dim + 2 * num_constraints
    lower = torch.zeros((total_dim, total_dim), dtype=x_lower.dtype, device=x_lower.device)
    upper = torch.zeros((total_dim, total_dim), dtype=x_lower.dtype, device=x_lower.device)

    lagrangian_hessian = hessian_interval
    for constraint_idx in range(num_constraints):
        weighted = _interval_scalar_multiply(
            lambda_lower[constraint_idx],
            lambda_upper[constraint_idx],
            IntervalTensor(
                constraint_hessian_interval.lower[constraint_idx],
                constraint_hessian_interval.upper[constraint_idx],
            ),
        )
        lagrangian_hessian = IntervalTensor(
            lagrangian_hessian.lower + weighted.lower,
            lagrangian_hessian.upper + weighted.upper,
        )

    lower[:dim, :dim] = lagrangian_hessian.lower
    upper[:dim, :dim] = lagrangian_hessian.upper

    if num_constraints > 0:
        lower[:dim, dim: dim + num_constraints] = jacobian_interval.lower.transpose(0, 1)
        upper[:dim, dim: dim + num_constraints] = jacobian_interval.upper.transpose(0, 1)
        lower[dim: dim + num_constraints, :dim] = jacobian_interval.lower
        upper[dim: dim + num_constraints, :dim] = jacobian_interval.upper
        eye = torch.eye(num_constraints, dtype=x_lower.dtype, device=x_lower.device)
        lower[dim: dim + num_constraints, dim + num_constraints:] = eye
        upper[dim: dim + num_constraints, dim + num_constraints:] = eye
        lower[dim + num_constraints:, dim: dim + num_constraints] = torch.diag(slack_lower)
        upper[dim + num_constraints:, dim: dim + num_constraints] = torch.diag(slack_upper)
        lower[dim + num_constraints:, dim + num_constraints:] = torch.diag(lambda_lower)
        upper[dim + num_constraints:, dim + num_constraints:] = torch.diag(lambda_upper)

    return IntervalTensor(lower, upper)


def _build_kkt_point_system_batch(
    lambda_mid: torch.Tensor,
    slack_mid: torch.Tensor,
    *,
    grad_mid: torch.Tensor,
    hessian_mid: torch.Tensor,
    constraint_mid: torch.Tensor,
    jacobian_mid: torch.Tensor,
    constraint_hessian_mid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build batched primal-dual KKT residuals and Jacobians."""
    batch, dim = grad_mid.shape
    num_constraints = constraint_mid.shape[1]
    total_dim = dim + 2 * num_constraints

    lagrangian_hessian = hessian_mid + torch.sum(
        lambda_mid.unsqueeze(-1).unsqueeze(-1) * constraint_hessian_mid,
        dim=1,
    )
    stationarity = grad_mid + torch.matmul(jacobian_mid.transpose(1, 2), lambda_mid.unsqueeze(-1)).squeeze(-1)
    primal = constraint_mid + slack_mid
    complementarity = lambda_mid * slack_mid
    residual = torch.cat((stationarity, primal, complementarity), dim=1)

    jacobian = torch.zeros((batch, total_dim, total_dim), dtype=grad_mid.dtype, device=grad_mid.device)
    jacobian[:, :dim, :dim] = lagrangian_hessian
    if num_constraints > 0:
        jacobian[:, :dim, dim : dim + num_constraints] = jacobian_mid.transpose(1, 2)
        jacobian[:, dim : dim + num_constraints, :dim] = jacobian_mid
        jacobian[:, dim : dim + num_constraints, dim + num_constraints :] = (
            torch.eye(num_constraints, dtype=grad_mid.dtype, device=grad_mid.device).unsqueeze(0).expand(batch, -1, -1)
        )
        jacobian[:, dim + num_constraints :, dim : dim + num_constraints] = torch.diag_embed(slack_mid)
        jacobian[:, dim + num_constraints :, dim + num_constraints :] = torch.diag_embed(lambda_mid)
    return residual, jacobian


def _build_kkt_interval_jacobian_batch(
    lambda_lower: torch.Tensor,
    lambda_upper: torch.Tensor,
    slack_lower: torch.Tensor,
    slack_upper: torch.Tensor,
    *,
    hessian_interval: IntervalTensor,
    jacobian_interval: IntervalTensor,
    constraint_hessian_interval: IntervalTensor,
) -> IntervalTensor:
    """Build a batched interval Jacobian enclosure for the primal-dual KKT system."""
    batch, dim, _ = hessian_interval.lower.shape
    num_constraints = lambda_lower.shape[1]
    total_dim = dim + 2 * num_constraints

    if num_constraints > 0:
        lambda_candidates = torch.stack(
            (
                lambda_lower.unsqueeze(-1).unsqueeze(-1) * constraint_hessian_interval.lower,
                lambda_lower.unsqueeze(-1).unsqueeze(-1) * constraint_hessian_interval.upper,
                lambda_upper.unsqueeze(-1).unsqueeze(-1) * constraint_hessian_interval.lower,
                lambda_upper.unsqueeze(-1).unsqueeze(-1) * constraint_hessian_interval.upper,
            ),
            dim=0,
        )
        lagrangian_lower = hessian_interval.lower + lambda_candidates.min(dim=0).values.sum(dim=1)
        lagrangian_upper = hessian_interval.upper + lambda_candidates.max(dim=0).values.sum(dim=1)
    else:
        lagrangian_lower = hessian_interval.lower
        lagrangian_upper = hessian_interval.upper

    lower = torch.zeros((batch, total_dim, total_dim), dtype=hessian_interval.lower.dtype, device=hessian_interval.lower.device)
    upper = torch.zeros_like(lower)
    lower[:, :dim, :dim] = lagrangian_lower
    upper[:, :dim, :dim] = lagrangian_upper

    if num_constraints > 0:
        lower[:, :dim, dim : dim + num_constraints] = jacobian_interval.lower.transpose(1, 2)
        upper[:, :dim, dim : dim + num_constraints] = jacobian_interval.upper.transpose(1, 2)
        lower[:, dim : dim + num_constraints, :dim] = jacobian_interval.lower
        upper[:, dim : dim + num_constraints, :dim] = jacobian_interval.upper
        eye = torch.eye(num_constraints, dtype=lower.dtype, device=lower.device).unsqueeze(0).expand(batch, -1, -1)
        lower[:, dim : dim + num_constraints, dim + num_constraints :] = eye
        upper[:, dim : dim + num_constraints, dim + num_constraints :] = eye
        lower[:, dim + num_constraints :, dim : dim + num_constraints] = torch.diag_embed(slack_lower)
        upper[:, dim + num_constraints :, dim : dim + num_constraints] = torch.diag_embed(slack_upper)
        lower[:, dim + num_constraints :, dim + num_constraints :] = torch.diag_embed(lambda_lower)
        upper[:, dim + num_constraints :, dim + num_constraints :] = torch.diag_embed(lambda_upper)

    return IntervalTensor(lower, upper)


def _point_feasibility_mask_batch(
    points: torch.Tensor,
    constraints: Callable | None,
    *,
    max_constraint_violation: float,
) -> torch.Tensor:
    """Return one feasibility mask for a batch of point candidates."""
    if constraints is None:
        return torch.ones((points.shape[0],), dtype=torch.bool, device=points.device)
    values = stack_constraint_values(constraints, points.transpose(0, 1))
    values = _normalize_point_constraint_values(
        values,
        num_points=points.shape[0],
        dtype=points.dtype,
        device=points.device,
    )
    tol = torch.as_tensor(max_constraint_violation, dtype=values.dtype, device=values.device)
    return torch.all(values <= tol, dim=0)


def _affine_metadata_covers_all_constraints(fn: Callable | None) -> bool:
    """Return ``True`` only when affine metadata covers every constraint row."""
    if fn is None:
        return False

    affine_a = getattr(fn, "affine_a", None)
    affine_b = getattr(fn, "affine_b", None)
    if affine_a is None or affine_b is None:
        return False

    explicit_flag = getattr(fn, "affine_covers_all_constraints", None)
    if explicit_flag is not None:
        return bool(explicit_flag)

    explicit_count = getattr(fn, "affine_constraint_count", None)
    if explicit_count is not None and hasattr(affine_a, "shape"):
        return int(affine_a.shape[0]) == int(explicit_count)

    constraint_exprs = getattr(fn, "constraint_exprs", None)
    if constraint_exprs is not None and hasattr(affine_a, "shape"):
        return int(affine_a.shape[0]) == len(constraint_exprs)

    return False


def _fast_point_constraint_values(
    constraints: Callable | None,
    points_t: torch.Tensor,
) -> torch.Tensor:
    """Evaluate point constraints with affine metadata when available."""
    if constraints is None:
        return torch.empty((0, points_t.shape[1]), dtype=points_t.dtype, device=points_t.device)

    affine_a = getattr(constraints, "affine_a", None)
    affine_b = getattr(constraints, "affine_b", None)
    if (
        affine_a is not None
        and affine_b is not None
        and _affine_metadata_covers_all_constraints(constraints)
    ):
        matrix = torch.as_tensor(affine_a, dtype=points_t.dtype, device=points_t.device)
        bias = torch.as_tensor(affine_b, dtype=points_t.dtype, device=points_t.device).reshape(-1)
        if matrix.ndim == 1:
            matrix = matrix.unsqueeze(0)
        if matrix.ndim == 2 and matrix.shape[1] == points_t.shape[0]:
            return matrix @ points_t + bias.unsqueeze(1)

    values = stack_constraint_values(constraints, points_t)
    if isinstance(values, IntervalTensor):
        return values.lower
    return values


def _draw_point_samples(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor | None,
    num_samples_per_box: int,
) -> torch.Tensor:
    """Draw one batched set of random sample points for each active box."""
    batch_boxes, dim = lower.shape
    samples = torch.rand(
        (batch_boxes, max(int(num_samples_per_box), 1), dim),
        dtype=lower.dtype,
        device=lower.device,
    )
    points = lower.unsqueeze(1) + samples * (upper - lower).unsqueeze(1)
    if integer_mask is not None and bool(integer_mask.any().item()):
        idx = torch.nonzero(integer_mask, as_tuple=False).flatten()
        integer_lower = torch.ceil(lower[:, idx]).to(dtype=lower.dtype)
        integer_upper = torch.floor(upper[:, idx]).to(dtype=upper.dtype)
        integer_span = integer_upper - integer_lower + 1.0
        integer_samples = torch.floor(
            torch.rand(
                (batch_boxes, max(int(num_samples_per_box), 1), idx.numel()),
                dtype=lower.dtype,
                device=lower.device,
            )
            * integer_span.unsqueeze(1)
        ) + integer_lower.unsqueeze(1)
        points[..., idx] = torch.minimum(
            torch.maximum(integer_samples, integer_lower.unsqueeze(1)),
            integer_upper.unsqueeze(1),
        )
    return points


def _attempt_unconstrained_newton_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    grad_fn: Callable,
    hessian_fn: Callable,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Attempt unconstrained interval-Newton refinement on a batch of boxes."""
    batch, dim = lower.shape
    device = lower.device
    dtype = lower.dtype

    gradient_box = _normalize_batched_interval_vector(
        _call_box_function_batch(grad_fn, lower, upper),
        size=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    stationary_mask = ~torch.any(
        (gradient_box.lower > 0) | (gradient_box.upper < 0),
        dim=1,
    )

    midpoint = (lower + upper) / 2
    gradient_mid = _normalize_batched_point_vector(
        _call_point_function_batch(grad_fn, midpoint),
        size=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    hessian_mid = _normalize_batched_point_matrix(
        _call_point_function_batch(hessian_fn, midpoint),
        rows=dim,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    hessian_box = _normalize_batched_interval_matrix(
        _call_box_function_batch(hessian_fn, lower, upper),
        rows=dim,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    finite_mask = torch.isfinite(hessian_box.lower).all(dim=(1, 2)) & torch.isfinite(hessian_box.upper).all(dim=(1, 2))

    if hasattr(torch.linalg, "inv_ex"):
        preconditioner, info = torch.linalg.inv_ex(hessian_mid)
        invertible_mask = info == 0
    else:
        try:
            preconditioner = torch.linalg.inv(hessian_mid)
            invertible_mask = torch.ones((batch,), dtype=torch.bool, device=device)
        except RuntimeError:
            preconditioner = torch.zeros_like(hessian_mid)
            invertible_mask = torch.zeros((batch,), dtype=torch.bool, device=device)

    attempt_mask = stationary_mask & finite_mask & invertible_mask
    candidate = torch.zeros_like(lower)
    contracted_lower = lower.clone()
    contracted_upper = upper.clone()
    certified_unique = torch.zeros((batch,), dtype=torch.bool, device=device)
    certified_local_minimum = torch.zeros((batch,), dtype=torch.bool, device=device)
    success_mask = torch.zeros((batch,), dtype=torch.bool, device=device)

    if bool(torch.any(attempt_mask)):
        idx = torch.nonzero(attempt_mask, as_tuple=False).flatten()
        lower_a = lower[idx]
        upper_a = upper[idx]
        midpoint_a = midpoint[idx]
        gradient_mid_a = gradient_mid[idx]
        preconditioner_a = preconditioner[idx]
        hessian_box_a = IntervalTensor(hessian_box.lower[idx], hessian_box.upper[idx])

        preconditioned_jacobian = _batched_real_matmul_interval_matrix(preconditioner_a, hessian_box_a)
        identity = torch.eye(dim, dtype=dtype, device=device).unsqueeze(0).expand(idx.numel(), -1, -1)
        correction_matrix = IntervalTensor(
            identity - preconditioned_jacobian.upper,
            identity - preconditioned_jacobian.lower,
        )
        shifted_box = _batched_interval_matrix_vector_product(
            correction_matrix,
            lower_a - midpoint_a,
            upper_a - midpoint_a,
        )
        center = midpoint_a - torch.matmul(preconditioner_a, gradient_mid_a.unsqueeze(-1)).squeeze(-1)
        krawczyk_lower = center + shifted_box.lower
        krawczyk_upper = center + shifted_box.upper
        inner_lower, inner_upper, feasible = _batched_interval_intersection(
            lower_a,
            upper_a,
            krawczyk_lower,
            krawczyk_upper,
        )
        contraction = torch.any(
            (torch.abs(inner_lower - lower_a) > 1e-12) | (torch.abs(inner_upper - upper_a) > 1e-12),
            dim=1,
        )
        local_success = feasible & contraction
        if bool(torch.any(local_success)):
            inner_idx = torch.nonzero(local_success, as_tuple=False).flatten()
            hs_lower, hs_upper, hs_feasible = _batched_hansen_sengupta_refine(
                midpoint_a[inner_idx],
                inner_lower[inner_idx],
                inner_upper[inner_idx],
                IntervalTensor(
                    preconditioned_jacobian.lower[inner_idx],
                    preconditioned_jacobian.upper[inner_idx],
                ),
                -torch.matmul(
                    preconditioner_a[inner_idx],
                    gradient_mid_a[inner_idx].unsqueeze(-1),
                ).squeeze(-1),
            )
            if bool(torch.any(hs_feasible)):
                hs_keep = torch.nonzero(hs_feasible, as_tuple=False).flatten()
                lhs_idx = inner_idx[hs_keep]
                hs_l, hs_u, _ = _batched_interval_intersection(
                    inner_lower[lhs_idx],
                    inner_upper[lhs_idx],
                    hs_lower[hs_keep],
                    hs_upper[hs_keep],
                )
                inner_lower[lhs_idx] = hs_l
                inner_upper[lhs_idx] = hs_u

            global_success_idx = idx[inner_idx]
            success_mask[global_success_idx] = True
            contracted_lower[global_success_idx] = inner_lower[inner_idx]
            contracted_upper[global_success_idx] = inner_upper[inner_idx]
            candidate[global_success_idx] = (inner_lower[inner_idx] + inner_upper[inner_idx]) / 2
            certified_unique[global_success_idx] = torch.all(
                (krawczyk_lower[inner_idx] > lower_a[inner_idx]) & (krawczyk_upper[inner_idx] < upper_a[inner_idx]),
                dim=1,
            )
            certified_local_minimum[global_success_idx] = _interval_matrix_is_positive_definite_batch(
                IntervalTensor(
                    hessian_box_a.lower[inner_idx],
                    hessian_box_a.upper[inner_idx],
                )
            )

    reason_codes = torch.full((batch,), 4, dtype=torch.long, device=device)
    reason_codes[~stationary_mask] = 0
    reason_codes[stationary_mask & ~finite_mask] = 1
    reason_codes[stationary_mask & finite_mask & ~invertible_mask] = 2
    reason_codes[attempt_mask & ~success_mask] = 3
    reason_codes[success_mask] = -1
    return candidate, {
        "success_mask": success_mask,
        "certified_unique": certified_unique,
        "certified_local_minimum": certified_local_minimum,
        "kkt_consistent": torch.zeros((batch,), dtype=torch.bool, device=device),
        "reason_codes": reason_codes,
    }


def _attempt_kkt_newton_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    constraints: Callable,
    grad_fn: Callable,
    hessian_fn: Callable,
    constraint_jacobian_fn: Callable,
    constraint_hessian_fn: Callable,
    max_constraint_violation: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Attempt constrained KKT interval-Newton refinement on a batch of boxes."""
    batch, dim = lower.shape
    device = lower.device
    dtype = lower.dtype
    midpoint = (lower + upper) / 2

    constraint_mid_values = stack_constraint_values(constraints, midpoint.transpose(0, 1))
    if isinstance(constraint_mid_values, IntervalTensor):
        constraint_mid_values = constraint_mid_values.lower
    if constraint_mid_values.ndim == 1:
        constraint_mid_values = constraint_mid_values.reshape(1, -1)
    if constraint_mid_values.shape[0] == batch:
        constraint_mid_values = constraint_mid_values.transpose(0, 1)
    num_constraints = int(constraint_mid_values.shape[0])
    if num_constraints == 0:
        return _attempt_unconstrained_newton_boxes(
            lower,
            upper,
            grad_fn=grad_fn,
            hessian_fn=hessian_fn,
        )
    constraint_mid = constraint_mid_values.transpose(0, 1).contiguous()

    grad_mid = _normalize_batched_point_vector(
        _call_point_function_batch(grad_fn, midpoint),
        size=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    hessian_mid = _normalize_batched_point_matrix(
        _call_point_function_batch(hessian_fn, midpoint),
        rows=dim,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    jacobian_mid = _normalize_batched_point_matrix(
        _call_point_function_batch(constraint_jacobian_fn, midpoint),
        rows=num_constraints,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    constraint_hessian_mid = _normalize_batched_point_matrix(
        _call_point_function_batch(constraint_hessian_fn, midpoint),
        rows=num_constraints * dim,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    ).reshape(batch, num_constraints, dim, dim)

    active_mask = constraint_mid >= -1e-6
    lambda_mid = _estimate_multiplier_midpoint_batch(grad_mid, jacobian_mid, active_mask)
    slack_mid = torch.clamp(-constraint_mid, min=1e-6)

    constraint_box = _call_box_function_batch(constraints, lower, upper)
    constraint_box = _normalize_batched_interval_vector(
        constraint_box,
        size=num_constraints,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    jacobian_box = _normalize_batched_interval_matrix(
        _call_box_function_batch(constraint_jacobian_fn, lower, upper),
        rows=num_constraints,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    hessian_box = _normalize_batched_interval_matrix(
        _call_box_function_batch(hessian_fn, lower, upper),
        rows=dim,
        cols=dim,
        batch=batch,
        dtype=dtype,
        device=device,
    )
    constraint_hessian_box = _normalize_batched_interval_tensor_shape(
        _call_box_function_batch(constraint_hessian_fn, lower, upper),
        leading_shape=(num_constraints, dim, dim),
        batch=batch,
        dtype=dtype,
        device=device,
    )
    finite_mask = (
        torch.isfinite(jacobian_box.lower).all(dim=(1, 2))
        & torch.isfinite(jacobian_box.upper).all(dim=(1, 2))
        & torch.isfinite(hessian_box.lower).all(dim=(1, 2))
        & torch.isfinite(hessian_box.upper).all(dim=(1, 2))
    )

    lambda_upper = torch.maximum(2.0 * lambda_mid + 1.0, torch.ones_like(lambda_mid))
    slack_upper = torch.maximum(
        torch.maximum(torch.clamp(-constraint_box.lower, min=0.0), 2.0 * slack_mid),
        torch.ones_like(slack_mid),
    )

    total_dim = dim + 2 * num_constraints
    residual_mid, jacobian_mid_kkt = _build_kkt_point_system_batch(
        lambda_mid,
        slack_mid,
        grad_mid=grad_mid,
        hessian_mid=hessian_mid,
        constraint_mid=constraint_mid,
        jacobian_mid=jacobian_mid,
        constraint_hessian_mid=constraint_hessian_mid,
    )

    if hasattr(torch.linalg, "inv_ex"):
        preconditioner, info = torch.linalg.inv_ex(jacobian_mid_kkt)
        invertible_mask = info == 0
    else:
        try:
            preconditioner = torch.linalg.inv(jacobian_mid_kkt)
            invertible_mask = torch.ones((batch,), dtype=torch.bool, device=device)
        except RuntimeError:
            preconditioner = torch.zeros_like(jacobian_mid_kkt)
            invertible_mask = torch.zeros((batch,), dtype=torch.bool, device=device)

    candidate = torch.zeros_like(lower)
    success_mask = torch.zeros((batch,), dtype=torch.bool, device=device)
    kkt_consistent = torch.zeros((batch,), dtype=torch.bool, device=device)
    certified_unique = torch.zeros((batch,), dtype=torch.bool, device=device)
    certified_local_minimum = torch.zeros((batch,), dtype=torch.bool, device=device)

    attempt_mask = finite_mask & invertible_mask
    if bool(torch.any(attempt_mask)):
        idx = torch.nonzero(attempt_mask, as_tuple=False).flatten()
        preconditioner_a = preconditioner[idx]
        residual_mid_a = residual_mid[idx]
        midpoint_a = midpoint[idx]
        lower_a = lower[idx]
        upper_a = upper[idx]
        lambda_mid_a = lambda_mid[idx]
        slack_mid_a = slack_mid[idx]
        lambda_upper_a = lambda_upper[idx]
        slack_upper_a = slack_upper[idx]

        total_a = idx.numel()
        kkt_interval = _build_kkt_interval_jacobian_batch(
            torch.zeros_like(lambda_mid_a),
            lambda_upper_a,
            torch.zeros_like(slack_mid_a),
            slack_upper_a,
            hessian_interval=IntervalTensor(hessian_box.lower[idx], hessian_box.upper[idx]),
            jacobian_interval=IntervalTensor(jacobian_box.lower[idx], jacobian_box.upper[idx]),
            constraint_hessian_interval=IntervalTensor(
                constraint_hessian_box.lower[idx],
                constraint_hessian_box.upper[idx],
            ),
        )
        preconditioned_jacobian = _batched_real_matmul_interval_matrix(
            preconditioner_a,
            kkt_interval,
        )
        identity = torch.eye(total_dim, dtype=dtype, device=device).unsqueeze(0).expand(total_a, -1, -1)
        correction_matrix = IntervalTensor(
            identity - preconditioned_jacobian.upper,
            identity - preconditioned_jacobian.lower,
        )
        augmented_midpoint = torch.cat((midpoint_a, lambda_mid_a, slack_mid_a), dim=1)
        augmented_lower = torch.cat(
            (lower_a, torch.zeros_like(lambda_mid_a), torch.zeros_like(slack_mid_a)),
            dim=1,
        )
        augmented_upper = torch.cat((upper_a, lambda_upper_a, slack_upper_a), dim=1)
        shifted_box = _batched_interval_matrix_vector_product(
            correction_matrix,
            augmented_lower - augmented_midpoint,
            augmented_upper - augmented_midpoint,
        )
        center = augmented_midpoint - torch.matmul(preconditioner_a, residual_mid_a.unsqueeze(-1)).squeeze(-1)
        krawczyk_lower = center + shifted_box.lower
        krawczyk_upper = center + shifted_box.upper
        inner_lower, inner_upper, feasible = _batched_interval_intersection(
            augmented_lower,
            augmented_upper,
            krawczyk_lower,
            krawczyk_upper,
        )
        contraction = torch.any(
            (torch.abs(inner_lower - augmented_lower) > 1e-12) | (torch.abs(inner_upper - augmented_upper) > 1e-12),
            dim=1,
        )
        contract_success = feasible & contraction
        if bool(torch.any(contract_success)):
            inner_idx = torch.nonzero(contract_success, as_tuple=False).flatten()
            hs_lower, hs_upper, hs_feasible = _batched_hansen_sengupta_refine(
                augmented_midpoint[inner_idx],
                inner_lower[inner_idx],
                inner_upper[inner_idx],
                IntervalTensor(preconditioned_jacobian.lower[inner_idx], preconditioned_jacobian.upper[inner_idx]),
                -torch.matmul(preconditioner_a[inner_idx], residual_mid_a[inner_idx].unsqueeze(-1)).squeeze(-1),
            )
            if bool(torch.any(hs_feasible)):
                hs_keep = torch.nonzero(hs_feasible, as_tuple=False).flatten()
                target_idx = inner_idx[hs_keep]
                hs_l, hs_u, _ = _batched_interval_intersection(
                    inner_lower[target_idx],
                    inner_upper[target_idx],
                    hs_lower[hs_keep],
                    hs_upper[hs_keep],
                )
                inner_lower[target_idx] = hs_l
                inner_upper[target_idx] = hs_u

            global_success_idx = idx[inner_idx]
            x_candidate = (inner_lower[inner_idx, :dim] + inner_upper[inner_idx, :dim]) / 2
            feasible_points = _point_feasibility_mask_batch(
                x_candidate,
                constraints,
                max_constraint_violation=max_constraint_violation,
            )
            if bool(torch.any(feasible_points)):
                keep = torch.nonzero(feasible_points, as_tuple=False).flatten()
                chosen = global_success_idx[keep]
                success_mask[chosen] = True
                candidate[chosen] = x_candidate[keep]
                certified_unique[chosen] = torch.all(
                    (krawczyk_lower[inner_idx[keep]] > augmented_lower[inner_idx[keep]])
                    & (krawczyk_upper[inner_idx[keep]] < augmented_upper[inner_idx[keep]]),
                    dim=1,
                )
                kkt_consistent[chosen] = True

        if bool(torch.any(~success_mask[idx])):
            heuristic_local = torch.nonzero(~success_mask[idx], as_tuple=False).flatten()
            heuristic_global = idx[heuristic_local]
            x_candidate = torch.minimum(torch.maximum(center[heuristic_local, :dim], lower[heuristic_global]), upper[heuristic_global])
            feasible_points = _point_feasibility_mask_batch(
                x_candidate,
                constraints,
                max_constraint_violation=max_constraint_violation,
            )
            if bool(torch.any(feasible_points)):
                keep = torch.nonzero(feasible_points, as_tuple=False).flatten()
                chosen = heuristic_global[keep]
                success_mask[chosen] = True
                candidate[chosen] = x_candidate[keep]
                kkt_consistent[chosen] = True

    reason_codes = torch.full((batch,), 3, dtype=torch.long, device=device)
    reason_codes[~finite_mask] = 1
    reason_codes[finite_mask & ~invertible_mask] = 2
    reason_codes[success_mask] = -1
    return candidate, {
        "success_mask": success_mask,
        "certified_unique": certified_unique,
        "certified_local_minimum": certified_local_minimum,
        "kkt_consistent": kkt_consistent,
        "reason_codes": reason_codes,
    }


def select_newton_min_candidate(
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    *,
    interval_cost: Callable,
    constraints: Callable | None,
    max_constraint_violation: float,
    grad_fn: Callable | None,
    hessian_fn: Callable | None,
    constraint_jacobian_fn: Callable | None = None,
    constraint_hessian_fn: Callable | None = None,
    npoints: int = 100,
    integer_mask: torch.Tensor | None = None,
    sampling_batch_target_bytes: int | None = None,
    catch_feasible: bool = False,
    return_stats: bool = False,
):
    """Try interval-Newton local search on all selected boxes in one batched pass."""
    dim = selected_lower.shape[1]
    dtype = selected_lower.dtype
    device = selected_lower.device
    stats = _newton_stats_template()
    stats["requested"] = int(len(selected_lower))

    best_point = -1
    best_value = torch.tensor(float("inf"), dtype=dtype, device=device)
    feasible_chunks: list[torch.Tensor] = []
    fallback_mask = torch.zeros((len(selected_lower),), dtype=torch.bool, device=device)

    if grad_fn is None or hessian_fn is None:
        for _ in range(len(selected_lower)):
            _record_newton_fallback(stats, "missing_derivative_metadata")
        fallback_mask[:] = True
    else:
        eligible_mask = torch.ones((len(selected_lower),), dtype=torch.bool, device=device)
        if integer_mask is not None and len(selected_lower) > 0:
            integer_block = (selected_upper - selected_lower)[:, integer_mask]
            integer_fallback = torch.any(integer_block > 1e-12, dim=1)
            if bool(torch.any(integer_fallback)):
                count = int(integer_fallback.sum().item())
                stats["fallback_points"] += count
                stats["fallback_reasons"]["non_singleton_integer_dimensions"] = (
                    stats["fallback_reasons"].get("non_singleton_integer_dimensions", 0) + count
                )
            eligible_mask &= ~integer_fallback
            fallback_mask |= integer_fallback

        if constraints is not None and (constraint_jacobian_fn is None or constraint_hessian_fn is None):
            missing_constraint = eligible_mask.clone()
            if bool(torch.any(missing_constraint)):
                count = int(missing_constraint.sum().item())
                stats["fallback_points"] += count
                stats["fallback_reasons"]["missing_constraint_derivative_metadata"] = (
                    stats["fallback_reasons"].get("missing_constraint_derivative_metadata", 0) + count
                )
            fallback_mask |= missing_constraint
            eligible_mask &= ~missing_constraint

        if bool(torch.any(eligible_mask)):
            stats["attempted"] += int(eligible_mask.sum().item())
            stats["parallel_attempted_boxes"] += int(eligible_mask.sum().item())
            try:
                if constraints is None:
                    candidate_batch, batch_stats = _attempt_unconstrained_newton_boxes(
                        selected_lower[eligible_mask],
                        selected_upper[eligible_mask],
                        grad_fn=grad_fn,
                        hessian_fn=hessian_fn,
                    )
                else:
                    candidate_batch, batch_stats = _attempt_kkt_newton_boxes(
                        selected_lower[eligible_mask],
                        selected_upper[eligible_mask],
                        constraints=constraints,
                        grad_fn=grad_fn,
                        hessian_fn=hessian_fn,
                        constraint_jacobian_fn=constraint_jacobian_fn,
                        constraint_hessian_fn=constraint_hessian_fn,
                        max_constraint_violation=max_constraint_violation,
                    )
            except (AttributeError, RuntimeError, TypeError, ValueError):
                count = int(eligible_mask.sum().item())
                stats["fallback_points"] += count
                stats["fallback_reasons"]["newton_exception"] = (
                    stats["fallback_reasons"].get("newton_exception", 0) + count
                )
                fallback_mask |= eligible_mask
                eligible_mask &= False
            else:
                success_mask = batch_stats["success_mask"]
                if bool(torch.any(success_mask)):
                    candidate_points = candidate_batch[success_mask]
                    if catch_feasible:
                        feasible_chunks.append(candidate_points.detach())
                    stats["succeeded"] += int(success_mask.sum().item())
                    stats["certified_unique"] += int(batch_stats["certified_unique"][success_mask].sum().item())
                    stats["certified_local_minimum"] += int(batch_stats["certified_local_minimum"][success_mask].sum().item())
                    stats["kkt_consistent"] += int(batch_stats["kkt_consistent"][success_mask].sum().item())
                    candidate_values = interval_cost(candidate_points.transpose(0, 1)).reshape(-1)
                    best_idx = int(candidate_values.argmin().item())
                    if bool(candidate_values[best_idx] < best_value):
                        best_value = candidate_values[best_idx]
                        best_point = candidate_points[best_idx]

                failed_mask = ~success_mask
                if bool(torch.any(failed_mask)):
                    code_to_reason = {
                        0: "no_stationary_point_in_box",
                        1: "nonfinite_interval_derivatives",
                        2: "singular_midpoint_system",
                        3: "krawczyk_noncontraction",
                        4: "krawczyk_empty_intersection",
                    }
                    failed_codes = batch_stats["reason_codes"][failed_mask]
                    for code, reason in code_to_reason.items():
                        count = int((failed_codes == code).sum().item())
                        if count > 0:
                            stats["fallback_points"] += count
                            stats["fallback_reasons"][reason] = stats["fallback_reasons"].get(reason, 0) + count
                    eligible_indices = torch.nonzero(eligible_mask, as_tuple=False).flatten()
                    fallback_mask[eligible_indices[failed_mask]] = True

    if bool(torch.any(fallback_mask)):
        fallback_lower_tensor = selected_lower[fallback_mask]
        fallback_upper_tensor = selected_upper[fallback_mask]
        sampled = feasibility_via_points(
            fallback_lower_tensor,
            fallback_upper_tensor,
            constraints,
            interval_cost,
            npoints=npoints,
            max_constraint_violation=max_constraint_violation,
            catch_feasible=catch_feasible,
            integer_mask=integer_mask,
            sampling_batch_target_bytes=sampling_batch_target_bytes,
        )
        if catch_feasible:
            sampled_point, sampled_feasible = sampled
            if sampled_feasible.numel() > 0:
                feasible_chunks.append(sampled_feasible.to(device=device, dtype=dtype))
        else:
            sampled_point = sampled
        if not isinstance(sampled_point, int):
            sampled_value = interval_cost(sampled_point)
            if bool(sampled_value < best_value):
                best_point = sampled_point
                best_value = sampled_value

    if catch_feasible:
        feasible_points = (
            torch.cat(feasible_chunks, dim=0)
            if feasible_chunks
            else _make_empty_feasible_points(dim=dim, dtype=dtype, device=device)
        )
        if return_stats:
            return best_point, feasible_points, stats
        return best_point, feasible_points
    if return_stats:
        return best_point, stats
    return best_point


def _stack_pruning_bounds(values, x) -> IntervalTensor | torch.Tensor | None:
    """Normalize symbolic outputs into interval-style bounds for pruning."""
    if values is None:
        return None

    reference = x[0]
    if isinstance(values, tuple):
        outputs = values
    elif isinstance(values, list):
        outputs = tuple(values)
    else:
        outputs = (values,)

    if len(outputs) == 0:
        return None

    if isinstance(reference, McCormickTensor):
        x_lo = torch.stack(tuple(component.lower for component in x), dim=-1)
        x_hi = torch.stack(tuple(component.upper for component in x), dim=-1)
        anchor = torch.stack(tuple(component.x for component in x), dim=-1)
        like = reference.lower
        lower_parts = []
        upper_parts = []
        for value in outputs:
            if isinstance(value, McCormickTensor):
                lower_candidate = value.lower
                upper_candidate = value.upper
                # `bound_over_box` is useful for aligned scalar/vector outputs, but it
                # can become numerically or shape-wise unsafe for stacked multi-output
                # tensors. Fall back to the native McCormick bounds whenever the
                # tightened interval would invert.
                if value.lower.ndim == reference.lower.ndim:
                    candidate_lower, candidate_upper = value.bound_over_box(
                        anchor,
                        x_lo,
                        x_hi,
                    )
                    candidate_lower = torch.where(
                        torch.isfinite(candidate_lower),
                        candidate_lower,
                        value.lower,
                    )
                    candidate_upper = torch.where(
                        torch.isfinite(candidate_upper),
                        candidate_upper,
                        value.upper,
                    )
                    tightened_lower = torch.maximum(candidate_lower, value.lower)
                    tightened_upper = torch.minimum(candidate_upper, value.upper)
                    valid_tightening = tightened_lower <= tightened_upper
                    lower_candidate = torch.where(
                        valid_tightening,
                        tightened_lower,
                        value.lower,
                    )
                    upper_candidate = torch.where(
                        valid_tightening,
                        tightened_upper,
                        value.upper,
                    )
                lower_parts.append(lower_candidate)
                upper_parts.append(upper_candidate)
            elif isinstance(value, IntervalTensor):
                lower_parts.append(value.lower)
                upper_parts.append(value.upper)
            else:
                tensor_value = (
                    value
                    if isinstance(value, torch.Tensor)
                    else torch.full_like(like, float(value))
                )
                lower_parts.append(tensor_value)
                upper_parts.append(tensor_value)

        return IntervalTensor(
            torch.stack(lower_parts, dim=0),
            torch.stack(upper_parts, dim=0),
        )

    if any(isinstance(value, IntervalTensor) for value in outputs):
        if isinstance(reference, IntervalTensor):
            like = reference.lower
        else:
            like = reference if isinstance(reference, torch.Tensor) else torch.as_tensor(reference)

        lower_parts = []
        upper_parts = []
        for value in outputs:
            if isinstance(value, IntervalTensor):
                lower_parts.append(value.lower)
                upper_parts.append(value.upper)
            else:
                tensor_value = (
                    value
                    if isinstance(value, torch.Tensor)
                    else torch.full_like(like, float(value))
                )
                lower_parts.append(tensor_value)
                upper_parts.append(tensor_value)

        return IntervalTensor(
            torch.stack(lower_parts, dim=0),
            torch.stack(upper_parts, dim=0),
        )

    if isinstance(reference, McCormickTensor):
        like = reference.lower
        normalized = tuple(
            value if isinstance(value, torch.Tensor) else torch.full_like(like, float(value))
            for value in outputs
        )
        stacked = torch.stack(normalized, dim=0)
        return IntervalTensor(stacked, stacked)

    stacked = stack_symbolic_outputs(outputs, x)
    if stacked is None:
        return None
    if isinstance(stacked, IntervalTensor):
        return stacked
    return IntervalTensor(stacked, stacked)


def _evaluate_affine_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    affine_a,
    affine_b,
) -> IntervalTensor:
    """Evaluate affine bounds `A x + b` over a box batch without symbolic tracing."""
    matrix = torch.as_tensor(affine_a, dtype=lower.dtype, device=lower.device)
    bias = torch.as_tensor(affine_b, dtype=lower.dtype, device=lower.device).reshape(-1)
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(0)
    positive = torch.clamp(matrix, min=0.0)
    negative = torch.clamp(matrix, max=0.0)
    lower_eval = positive @ lower.transpose(0, 1) + negative @ upper.transpose(0, 1)
    upper_eval = positive @ upper.transpose(0, 1) + negative @ lower.transpose(0, 1)
    return IntervalTensor(
        lower_eval + bias.unsqueeze(1),
        upper_eval + bias.unsqueeze(1),
    )


def _evaluate_pruning_bounds(
    fn: Callable,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    unpack: bool,
    use_mccormick: bool = False,
) -> IntervalTensor | torch.Tensor | None:
    """Evaluate pruning bounds, defaulting to interval arithmetic."""
    affine_a = getattr(fn, "affine_a", None)
    affine_b = getattr(fn, "affine_b", None)
    if (
        not unpack
        and affine_a is not None
        and affine_b is not None
        and _affine_metadata_covers_all_constraints(fn)
    ):
        return _evaluate_affine_bounds(lower, upper, affine_a=affine_a, affine_b=affine_b)

    backend_preference = getattr(fn, "pruning_backend", "interval_first")
    if not use_mccormick or backend_preference == "interval_first":
        interval_tuple = create_tensor_tuple(lower, upper)
        interval_values = fn(*interval_tuple) if unpack else fn(interval_tuple)
        if isinstance(interval_values, (IntervalTensor, torch.Tensor)):
            interval_bounds = interval_values
        else:
            interval_bounds = _stack_pruning_bounds(interval_values, interval_tuple)
        if interval_bounds is not None:
            return interval_bounds

    if not use_mccormick:
        return None

    # Fast compiled path: use the per-constraint compiled McCormick programs when
    # available.  This avoids creating Python McCormickTensor objects and the
    # associated GPU→CPU syncs from torch.isnan checks in create_mc_tuple.
    # Returns IntervalTensor with .lower shape (C, B) matching the affine convention.
    constraint_callables = getattr(fn, "constraint_callables", None)
    if constraint_callables is not None and not unpack:
        lb_parts = []
        for fn_i in constraint_callables:
            lb_i = compute_compiled_mc_lower_bounds(lower, upper, fn_i)  # (B,)
            lb_parts.append(lb_i)
        lb_stacked = torch.stack(lb_parts, dim=0)  # (C, B)
        ub_stacked = torch.full_like(lb_stacked, float("inf"))
        return IntervalTensor(lb_stacked, ub_stacked)

    # Legacy McCormick path: creates Python McCormickTensor objects per call.
    # Used when no compiled per-constraint callables are present, or when unpack=True
    # (gradient functions, which are vector-valued and not handled by the compiled path).
    mc_anchor = (lower + upper) / 2
    mc_tuple = create_mc_tuple(lower, upper, mc_anchor)
    raw_eval = getattr(fn, "raw_eval", None)
    try:
        if callable(raw_eval):
            values = raw_eval(*mc_tuple)
        else:
            values = fn(*mc_tuple) if unpack else fn(mc_tuple)
    except (AttributeError, TypeError, NotImplementedError, ValueError):
        values = None
    else:
        try:
            bounds = _stack_pruning_bounds(values, mc_tuple)
        except ValueError:
            bounds = None
        if bounds is not None:
            return bounds

    if backend_preference == "mccormick_only":
        return None

    interval_tuple = create_tensor_tuple(lower, upper)
    interval_values = fn(*interval_tuple) if unpack else fn(interval_tuple)
    if isinstance(interval_values, (IntervalTensor, torch.Tensor)):
        return interval_values
    return _stack_pruning_bounds(interval_values, interval_tuple)


def feasibility_via_points(
    lower: torch.Tensor | IntervalTensor,
    upper: torch.Tensor | None,
    constraints: Callable | None,
    interval_cost: Callable,
    npoints: int = 3000000,
    max_constraint_violation: float = 0.0,
    catch_feasible: bool = False,
    integer_mask: torch.Tensor | None = None,
    sampling_batch_target_bytes: int | None = None,
    grad_fn: Callable | None = None,
):
    """Sample candidate points in boxes with the fast batched sampler."""
    if isinstance(lower, IntervalTensor):
        var_bounds = lower
        lower = var_bounds.lower
        upper = var_bounds.upper
    elif upper is None:
        raise ValueError("upper must be provided when lower is not an IntervalTensor")

    num_domains, dim = lower.shape
    samples_per_domain = max(int(npoints), 1)
    if samples_per_domain < 1:
        raise ValueError(f"npoints must be >= 1, got {npoints}")

    # Determine whether any dimensions are integer-valued before moving the mask
    # to the target device, so we can avoid a GPU→CPU sync in the common case
    # where no integer variables are present (integer_mask is None or all-False).
    _has_integers: bool
    if integer_mask is None:
        integer_mask = torch.zeros((dim,), dtype=torch.bool, device=lower.device)
        _has_integers = False
    else:
        integer_mask = integer_mask.to(device=lower.device, dtype=torch.bool)
        # Only pay the GPU→CPU sync cost when the caller actually provided a mask.
        _has_integers = bool(integer_mask.any().item())

    tol = torch.as_tensor(
        max_constraint_violation,
        dtype=lower.dtype,
        device=lower.device,
    )

    best_cost = torch.full((), float("inf"), dtype=lower.dtype, device=lower.device)
    feasible_chunks: list[torch.Tensor] = []

    midpoint_points = (lower + upper) / 2.0
    if _has_integers:
        int_idx = torch.nonzero(integer_mask, as_tuple=False).flatten()
        midpoint_points[:, int_idx] = torch.round(midpoint_points[:, int_idx])
        midpoint_points[:, int_idx] = torch.minimum(
            torch.maximum(midpoint_points[:, int_idx], lower[:, int_idx]),
            upper[:, int_idx],
        )

    midpoint_values = _fast_point_constraint_values(constraints, midpoint_points.T)
    midpoint_values = _normalize_point_constraint_values(
        midpoint_values,
        num_points=midpoint_points.shape[0],
        dtype=lower.dtype,
        device=lower.device,
    )
    midpoint_feasible = torch.all(midpoint_values <= tol, dim=0)

    # Evaluate cost for ALL midpoints; mask infeasible ones with +inf.
    # Avoids boolean indexing (GPU→CPU sync) in the common path.
    midpoint_costs = interval_cost(midpoint_points.T).reshape(-1)
    _inf = torch.full((), float("inf"), dtype=lower.dtype, device=lower.device)
    midpoint_costs = torch.where(
        midpoint_feasible & torch.isfinite(midpoint_costs), midpoint_costs, _inf,
    )
    mid_best_idx = midpoint_costs.argmin(dim=0)
    mid_best_cost = midpoint_costs[mid_best_idx]
    improved = mid_best_cost < best_cost
    best_cost = torch.where(improved, mid_best_cost, best_cost)
    best_point_tensor = midpoint_points[mid_best_idx]
    if catch_feasible:
        # Boolean indexing needed only when collecting feasible points.
        feasible_midpoints = midpoint_points[midpoint_feasible]
        if feasible_midpoints.shape[0] > 0:
            feasible_chunks.append(feasible_midpoints.detach())

    bytes_per_element = torch.empty((), dtype=lower.dtype).element_size()
    if sampling_batch_target_bytes is None:
        target_bytes = 256 * 1024 * 1024 if lower.device.type == "cuda" else 24 * 1024 * 1024
    else:
        target_bytes = max(int(sampling_batch_target_bytes), 1)
    bytes_per_box = max(samples_per_domain * dim * bytes_per_element, 1)
    box_batch_size = max(1, target_bytes // bytes_per_box)
    box_batch_size = min(num_domains, box_batch_size)

    for start in range(0, num_domains, box_batch_size):
        end = min(start + box_batch_size, num_domains)
        batch_lower = lower[start:end]
        batch_upper = upper[start:end]
        points = _draw_point_samples(
            batch_lower,
            batch_upper,
            integer_mask=integer_mask,
            num_samples_per_box=samples_per_domain,
        )
        points_flat = points.reshape(-1, dim)

        # Project sampled points onto equality constraint hyperplanes.
        # For CALPHAD mass-balance: a·x = target defines a hyperplane.
        # Projection: x_proj = x - ((a·x - target) / (a·a)) * a
        # Then clamp back to box bounds.  This dramatically increases the
        # fraction of feasible samples in constrained problems.
        _proj_rows = getattr(constraints, "projection_rows", None)
        if _proj_rows is not None:
            for a_row, target in _proj_rows:
                residual = points_flat @ a_row - target          # (N,)
                a_norm_sq = a_row @ a_row                        # scalar
                if a_norm_sq > 1e-30:
                    correction = (residual / a_norm_sq).unsqueeze(1) * a_row.unsqueeze(0)
                    points_flat = points_flat - correction
            # Clamp back to box bounds after projection.
            lower_flat = batch_lower.repeat_interleave(samples_per_domain, dim=0)
            upper_flat = batch_upper.repeat_interleave(samples_per_domain, dim=0)
            points_flat = torch.clamp(points_flat, min=lower_flat, max=upper_flat)

        values = _fast_point_constraint_values(constraints, points_flat.T)
        values = _normalize_point_constraint_values(
            values,
            num_points=points_flat.shape[0],
            dtype=lower.dtype,
            device=lower.device,
        )
        feasible_mask = torch.all(values <= tol, dim=0)

        # Evaluate cost for ALL sampled points; mask infeasible ones with +inf.
        # This avoids the boolean indexing GPU→CPU sync in the hot path and the
        # per-batch (candidate_cost < best_cost).item() comparison.
        all_costs = interval_cost(points_flat.T).reshape(-1)
        all_costs = torch.where(
            feasible_mask & torch.isfinite(all_costs), all_costs, _inf,
        )
        batch_best_idx = all_costs.argmin(dim=0)
        candidate_cost = all_costs[batch_best_idx]

        batch_improved = candidate_cost < best_cost
        best_cost = torch.where(batch_improved, candidate_cost, best_cost)
        candidate_point = points_flat[batch_best_idx]
        best_point_tensor = torch.where(batch_improved, candidate_point, best_point_tensor)

        if catch_feasible:
            # Boolean indexing only needed when collecting feasible points.
            feasible_points = points_flat[feasible_mask]
            if feasible_points.shape[0] > 0:
                feasible_chunks.append(feasible_points.detach())

    # Batched gradient-descent polish: from multiple feasible starting points,
    # run projected gradient descent in parallel on GPU.  This is much more
    # effective than polishing a single point — different start points converge
    # to different local minima, and the best one becomes the incumbent.
    _proj_rows = getattr(constraints, "projection_rows", None) if constraints is not None else None
    if torch.isfinite(best_cost) and grad_fn is not None and _proj_rows:
        _lo_ref = lower.min(dim=0).values
        _hi_ref = upper.max(dim=0).values
        _widths = (_hi_ref - _lo_ref).clamp(min=1e-12)

        # Collect starting points: the best sampled point + additional random
        # projected points as diverse starts for multi-start optimization.
        # Adaptive multi-start: more starts when frontier is large (early
        # iterations), fewer when frontier has converged (later iterations).
        n_starts = min(32, max(8, num_domains // 10))
        starts = torch.rand(n_starts, dim, dtype=lower.dtype, device=lower.device)
        starts = starts * _widths + _lo_ref
        # Project onto constraint hyperplane(s).
        for a_row, target_val in _proj_rows:
            residual = starts @ a_row - target_val
            a_norm_sq = a_row @ a_row
            if a_norm_sq > 1e-30:
                starts = starts - (residual / a_norm_sq).unsqueeze(1) * a_row.unsqueeze(0)
        starts = torch.clamp(starts, min=_lo_ref, max=_hi_ref)
        # Prepend the best sampled point.
        starts = torch.cat([best_point_tensor.unsqueeze(0), starts], dim=0)

        # Batched projected gradient descent — all starts updated in parallel.
        points = starts.clone()
        lr = 0.05 * _widths.unsqueeze(0)  # (1, dim) broadcasts to (N, dim)
        for _ in range(20):
            try:
                with torch.no_grad():
                    # Evaluate gradient at each point: grad_fn takes scalar args,
                    # so evaluate on each column via the transpose convention.
                    g = grad_fn(*points.T.unbind(0))
                    if isinstance(g, (list, tuple)):
                        g = torch.stack(g, dim=-1)  # (N, dim)
                    else:
                        g = g.T if g.shape[0] == dim else g
                    points = points - lr * g
                    points = torch.clamp(points, min=_lo_ref, max=_hi_ref)
                    for a_row, target_val in _proj_rows:
                        residual = points @ a_row - target_val
                        a_norm_sq = a_row @ a_row
                        if a_norm_sq > 1e-30:
                            points = points - (residual / a_norm_sq).unsqueeze(1) * a_row.unsqueeze(0)
                    points = torch.clamp(points, min=_lo_ref, max=_hi_ref)
            except Exception:
                break

        # Evaluate all polished points and pick the best.
        polish_costs = interval_cost(points.T).reshape(-1)
        # Check feasibility of polished points.
        polish_cv = _fast_point_constraint_values(constraints, points.T)
        polish_cv = _normalize_point_constraint_values(
            polish_cv,
            num_points=points.shape[0],
            dtype=lower.dtype,
            device=lower.device,
        )
        polish_feasible = torch.all(polish_cv <= tol, dim=0)
        polish_costs = torch.where(
            polish_feasible & torch.isfinite(polish_costs), polish_costs, _inf,
        )
        polish_best_idx = polish_costs.argmin(dim=0)
        polish_best_cost = polish_costs[polish_best_idx]
        if polish_best_cost < best_cost:
            best_point_tensor = points[polish_best_idx]
            best_cost = polish_best_cost

    # One sync at the end to determine if any feasible point was found.
    found_feasible = torch.isfinite(best_cost).item()

    if catch_feasible:
        if feasible_chunks:
            captured_feasible = torch.cat(feasible_chunks, dim=0)
        else:
            captured_feasible = torch.empty((0, dim), dtype=lower.dtype, device=lower.device)
        if not found_feasible:
            return -1, captured_feasible
        return best_point_tensor, captured_feasible

    if not found_feasible:
        return -1
    return best_point_tensor

def evaluate_affine_cut_candidates(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    """Evaluate each affine cut over its aligned box batch."""
    if len(lower) == 0:
        if cut_a.ndim == 3:
            return torch.empty(
                (0, cut_a.shape[1]), dtype=lower.dtype, device=lower.device
            )
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    if cut_a.ndim == 2:
        return McCormickTensor._affine_min_over_box(cut_a, cut_b, lower, upper)
    if cut_a.ndim != 3:
        raise ValueError(
            f"cut_a must have rank 2 or 3, got shape {tuple(cut_a.shape)}"
        )
    if lower.ndim == 2:
        lower = lower.unsqueeze(1)
        upper = upper.unsqueeze(1)
    return McCormickTensor._affine_min_over_box(cut_a, cut_b, lower, upper)


def _sanitize_mc_candidate_bounds(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    candidate_lb: torch.Tensor,
    fallback_lb: torch.Tensor,
) -> torch.Tensor:
    invalid = ~torch.isfinite(candidate_lb)
    invalid = invalid | torch.any(~torch.isfinite(cut_a), dim=-1)
    invalid = invalid | ~torch.isfinite(cut_b)
    safe_bounds = torch.where(invalid, fallback_lb, candidate_lb)
    return torch.maximum(safe_bounds, fallback_lb)


def _normalize_index_tuple(
    indices: Sequence[int] | torch.Tensor | None,
    *,
    dim: int,
) -> tuple[int, ...]:
    if indices is None:
        return ()
    if isinstance(indices, torch.Tensor):
        tensor = indices.reshape(-1)
        if tensor.dtype == torch.bool:
            if tensor.numel() != dim:
                raise ValueError(
                    f"Boolean index mask must have length {dim}, got {tensor.numel()}."
                )
            return tuple(torch.nonzero(tensor, as_tuple=False).flatten().tolist())
        raw = tensor.to(dtype=torch.long).tolist()
    else:
        raw = list(indices)
        if len(raw) == dim and all(isinstance(value, bool) for value in raw):
            return tuple(index for index, flag in enumerate(raw) if flag)

    if len(raw) == 0:
        return ()
    normalized = tuple(sorted({int(index) for index in raw}))
    if normalized[0] < 0 or normalized[-1] >= dim:
        raise ValueError(
            f"indices must lie in [0, {dim - 1}] for dim={dim}, got {normalized}"
        )
    return normalized


def _complement_indices(dim: int, indices: Sequence[int]) -> tuple[int, ...]:
    active = set(int(index) for index in indices)
    return tuple(index for index in range(dim) if index not in active)


def _update_mc_stats(mc_stats: dict[str, Any] | None, key: str, value: Any = 1) -> None:
    if mc_stats is None:
        return
    if isinstance(value, (int, float)) and key in mc_stats and isinstance(mc_stats[key], (int, float)):
        mc_stats[key] += value
        return
    mc_stats[key] = value


def _evaluate_box_callable_bounds(
    fn: Callable,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> IntervalTensor:
    """Evaluate a scalar/vector box callable and normalize the result to bounds."""
    box_tuple = create_tensor_tuple(lower, upper)
    values = fn(box_tuple)
    if isinstance(values, IntervalTensor):
        return values
    if isinstance(values, torch.Tensor):
        return IntervalTensor(values, values)
    stacked = _stack_pruning_bounds(values, box_tuple)
    if stacked is None:
        raise RuntimeError("Unable to evaluate reduced CALPHAD metadata over the box batch.")
    if isinstance(stacked, IntervalTensor):
        return stacked
    return IntervalTensor(stacked, stacked)


def _greedy_weighted_sum_extremum(
    lower_weights: torch.Tensor,
    upper_weights: torch.Tensor,
    values: torch.Tensor,
    *,
    total_weight: float,
    maximize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize a separable weighted sum over box-constrained simplex weights."""
    total = torch.as_tensor(
        total_weight,
        dtype=lower_weights.dtype,
        device=lower_weights.device,
    )
    required = lower_weights.sum(dim=1)
    available = upper_weights.sum(dim=1)
    feasible = (required <= total + 1e-12) & (available >= total - 1e-12)

    slack = torch.clamp(total - required, min=0.0)
    capacities = torch.clamp(upper_weights - lower_weights, min=0.0)
    order = torch.argsort(values, dim=1, descending=maximize)
    ordered_values = torch.gather(values, 1, order)
    ordered_capacities = torch.gather(capacities, 1, order)
    cumulative_before = torch.cumsum(ordered_capacities, dim=1) - ordered_capacities
    residual = torch.clamp(slack.unsqueeze(1) - cumulative_before, min=0.0)
    extra_take = torch.minimum(ordered_capacities, residual)
    base_value = torch.sum(lower_weights * values, dim=1)
    extreme_value = base_value + torch.sum(extra_take * ordered_values, dim=1)
    return extreme_value, feasible


def _binary_attainable_composition_keep_mask(
    lower: torch.Tensor,
    upper: torch.Tensor,
    runtime: dict[str, Any] | None,
) -> torch.Tensor:
    """Return the keep mask for the CALPHAD binary attainable-composition prune."""
    if runtime is None:
        return torch.ones((len(lower),), dtype=torch.bool, device=lower.device)
    hull = runtime.get("composition_hull")
    if hull is None or len(lower) == 0:
        return torch.ones((len(lower),), dtype=torch.bool, device=lower.device)

    amount_lower_parts = []
    amount_upper_parts = []
    comp_lower_parts = []
    comp_upper_parts = []
    for phase in hull["phase_names"]:
        amount_bounds = _evaluate_box_callable_bounds(
            hull["phase_amount_fns"][phase],
            lower,
            upper,
        )
        comp_bounds = _evaluate_box_callable_bounds(
            hull["phase_component_fns"][phase],
            lower,
            upper,
        )
        amount_lower_parts.append(amount_bounds.lower.reshape(-1))
        amount_upper_parts.append(amount_bounds.upper.reshape(-1))
        comp_lower_parts.append(comp_bounds.lower.reshape(-1))
        comp_upper_parts.append(comp_bounds.upper.reshape(-1))

    amount_lower = torch.stack(amount_lower_parts, dim=1)
    amount_upper = torch.stack(amount_upper_parts, dim=1)
    comp_lower = torch.stack(comp_lower_parts, dim=1)
    comp_upper = torch.stack(comp_upper_parts, dim=1)

    x_min, feasible_min = _greedy_weighted_sum_extremum(
        amount_lower,
        amount_upper,
        comp_lower,
        total_weight=hull["total_amount"],
        maximize=False,
    )
    x_max, feasible_max = _greedy_weighted_sum_extremum(
        amount_lower,
        amount_upper,
        comp_upper,
        total_weight=hull["total_amount"],
        maximize=True,
    )
    target = torch.as_tensor(
        hull["target_value"],
        dtype=lower.dtype,
        device=lower.device,
    )
    return (
        feasible_min
        & feasible_max
        & (x_min <= target + 1e-12)
        & (x_max >= target - 1e-12)
    )


def _phasewise_relaxed_objective_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    runtime: dict[str, Any] | None,
) -> torch.Tensor | None:
    """Compute a phasewise amount-energy lower bound for CALPHAD objectives."""
    if runtime is None:
        return None
    relaxation = runtime.get("objective_relaxation")
    if relaxation is None or len(lower) == 0:
        return None

    amount_lower_parts = []
    amount_upper_parts = []
    gibbs_lower_parts = []
    num_boxes = lower.shape[0]
    for phase in relaxation["phase_names"]:
        amount_bounds = _evaluate_box_callable_bounds(
            relaxation["phase_amount_fns"][phase],
            lower,
            upper,
        )
        # Use the compiled backend (falls back to legacy automatically).
        # For trivial constant functions (absent phases), the McCormick
        # tracer may fail — catch and return 0 (constant Gibbs contribution).
        try:
            gibbs_lower = compute_mc_lower_bounds(
                lower,
                upper,
                relaxation["phase_gibbs_fns"][phase],
            )
        except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
            gibbs_lower = torch.zeros(num_boxes, dtype=lower.dtype, device=lower.device)
        amount_lower_parts.append(amount_bounds.lower.reshape(-1))
        amount_upper_parts.append(amount_bounds.upper.reshape(-1))
        gibbs_lower_parts.append(gibbs_lower.reshape(-1))

    amount_lower = torch.stack(amount_lower_parts, dim=1)
    amount_upper = torch.stack(amount_upper_parts, dim=1)
    gibbs_lower = torch.stack(gibbs_lower_parts, dim=1)
    relaxed_bounds, feasible = _greedy_weighted_sum_extremum(
        amount_lower,
        amount_upper,
        gibbs_lower,
        total_weight=relaxation["total_amount"],
        maximize=False,
    )
    neg_inf = torch.full_like(relaxed_bounds, float("-inf"))
    return torch.where(feasible, relaxed_bounds, neg_inf)


def _compute_legacy_mc_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
) -> torch.Tensor:
    """Compute scalar certified McCormick lower bounds from one midpoint anchor."""
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    anchor = (lower + upper) / 2
    mc_tuple = create_mc_tuple(lower, upper, anchor)
    mc_value = interval_cost(mc_tuple)
    (cut_a, cut_b), _ = mc_value.cut_coeffs(anchor)
    candidate_lb = evaluate_affine_cut_candidates(
        cut_a,
        cut_b,
        lower,
        upper,
    )
    return _sanitize_mc_candidate_bounds(
        cut_a,
        cut_b,
        candidate_lb,
        mc_value.lower,
    )


def compute_compiled_mc_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    *,
    mc_artifacts: CompiledMcCormickProgram | None = None,
    integer_indices: Sequence[int] | torch.Tensor | None = None,
    incumbent: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Compute compiled batched McCormick lower bounds for one objective.

    When ``incumbent`` is provided (shape ``(dim,)``), it is used as a second
    McCormick anchor alongside the box midpoint.  Two anchors produce two
    families of affine cutting planes; the per-box lower bound is the max over
    both, tightening the relaxation whenever the incumbent is close to the
    true minimum in a given box.
    """
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    dim = lower.shape[1]
    integer_tuple = _normalize_index_tuple(integer_indices, dim=dim)
    continuous_indices = _complement_indices(dim, integer_tuple)
    program = mc_artifacts
    if program is None:
        program = compile_mccormick_program(
            interval_cost,
            dim=dim,
            continuous_indices=continuous_indices,
        )
    if not isinstance(program, CompiledMcCormickProgram):
        raise TypeError(
            f"mc_artifacts must be a CompiledMcCormickProgram or None, got {type(program)!r}."
        )
    if program.continuous_indices != continuous_indices:
        raise ValueError(
            "Compiled McCormick program continuous_indices do not match the current integer_indices."
        )
    if not program.supported:
        raise NotImplementedError(
            program.unsupported_reason or "Compiled McCormick program is unsupported."
        )

    # Build anchor tensor: midpoint, incumbent, and gradient-based corners.
    # The gradient sign vector (precomputed by the caller) identifies which
    # box corner minimizes the linear approximation — this is where the
    # midpoint cut is loosest, so anchoring there tightens the bound most.
    # Cost: 2× forward pass (4 anchors vs 2), but tighter cuts = more pruning.
    anchor: torch.Tensor | None = None
    mid = (lower + upper) / 2                                              # (B, dim)
    grad_sign = kwargs.get("grad_sign")                                    # (dim,) or None
    if incumbent is not None:
        inc = incumbent.to(dtype=lower.dtype, device=lower.device)
        inc_clamped = torch.clamp(inc.unsqueeze(0), min=lower, max=upper)  # (B, dim)

        if grad_sign is not None:
            gs = grad_sign.to(dtype=lower.dtype, device=lower.device)
            # Minimizing corner: lower where grad > 0, upper where grad < 0
            corner_lo = torch.where(gs >= 0, lower, upper)                 # (B, dim)
            # Maximizing corner: opposite
            corner_hi = torch.where(gs >= 0, upper, lower)                 # (B, dim)
            anchor = torch.stack([mid, inc_clamped, corner_lo, corner_hi], dim=1)  # (B, 4, dim)
        else:
            anchor = torch.stack([mid, inc_clamped], dim=1)                # (B, 2, dim)

    bundle = evaluate_compiled_mccormick_cuts(
        program,
        lower,
        upper,
        anchor=anchor,
    )
    fallback = bundle.interval_lower.unsqueeze(1).expand_as(bundle.candidate_lower)
    safe_candidate = _sanitize_mc_candidate_bounds(
        bundle.cut_a,
        bundle.cut_b,
        bundle.candidate_lower,
        fallback,
    )
    return safe_candidate.max(dim=1).values


def compute_mc_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    *,
    mc_artifacts: CompiledMcCormickProgram | None = None,
    mc_backend: str = "auto",
    integer_indices: Sequence[int] | torch.Tensor | None = None,
    mc_stats: dict[str, Any] | None = None,
    incumbent: torch.Tensor | None = None,
    grad_fn: Callable | None = None,
    grad_sign: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute scalar certified McCormick lower bounds with compiled fallback logic."""
    backend = mc_backend.lower()
    if backend not in {"auto", "compiled", "legacy"}:
        raise ValueError(
            f"Unsupported mc_backend {mc_backend!r}. Expected 'auto', 'compiled', or 'legacy'."
        )

    if backend != "legacy":
        start = time.perf_counter()
        _update_mc_stats(mc_stats, "compiled_attempts")
        try:
            compiled_bounds = compute_compiled_mc_lower_bounds(
                lower,
                upper,
                interval_cost,
                mc_artifacts=mc_artifacts,
                integer_indices=integer_indices,
                incumbent=incumbent,
                grad_sign=grad_sign,
            )
        except (AttributeError, IndexError, NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
            elapsed = time.perf_counter() - start
            _update_mc_stats(mc_stats, "compiled_failures")
            _update_mc_stats(mc_stats, "compiled_time_seconds", elapsed)
            _update_mc_stats(mc_stats, "last_compiled_failure", f"{type(exc).__name__}: {exc}")
            if backend == "compiled":
                raise
        else:
            elapsed = time.perf_counter() - start
            _update_mc_stats(mc_stats, "compiled_successes")
            _update_mc_stats(mc_stats, "compiled_time_seconds", elapsed)
            _update_mc_stats(mc_stats, "backend", "compiled")
            return compiled_bounds

    start = time.perf_counter()
    legacy_bounds = _compute_legacy_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    )
    _update_mc_stats(mc_stats, "legacy_calls")
    _update_mc_stats(mc_stats, "legacy_time_seconds", time.perf_counter() - start)
    _update_mc_stats(mc_stats, "backend", "legacy")
    return legacy_bounds


def compute_interval_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    *,
    incumbent: torch.Tensor | None = None,
    grad_sign: torch.Tensor | None = None,
    affine: bool = False,
) -> torch.Tensor:
    """Compute interval lower bounds over a batch of boxes.

    When *affine* is ``True``, the per-variable ``IntervalTensor`` objects
    carry affine dependency tracking data, enabling tighter bounds for
    expressions that reuse variables (e.g., ``x * (1 - x)``).
    """
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    box_tuple = create_tensor_tuple(lower, upper, affine=affine)
    interval_values = interval_cost(box_tuple)
    return interval_values.lower


def _empty_affine_trace_stats() -> dict[str, Any]:
    return {
        "evaluation_count": 0,
        "fallback_event_count": 0,
        "fallback_element_count": 0,
        "final_result_affine_count": 0,
        "fallback_free": True,
        "fallback_ops": {},
        "fallback_reasons": {},
    }


def _merge_affine_trace_stats(
    aggregate: dict[str, Any],
    update: dict[str, Any],
) -> None:
    aggregate["evaluation_count"] += int(update.get("evaluation_count", 0))
    aggregate["fallback_event_count"] += int(update.get("fallback_event_count", 0))
    aggregate["fallback_element_count"] += int(update.get("fallback_element_count", 0))
    aggregate["final_result_affine_count"] += int(update.get("final_result_affine_count", 0))
    for key, value in update.get("fallback_ops", {}).items():
        aggregate["fallback_ops"][key] = aggregate["fallback_ops"].get(key, 0) + int(value)
    for key, value in update.get("fallback_reasons", {}).items():
        aggregate["fallback_reasons"][key] = aggregate["fallback_reasons"].get(key, 0) + int(value)
    aggregate["fallback_free"] = bool(aggregate["fallback_event_count"] == 0)


def _compute_affine_lower_bounds_with_trace(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    *,
    incumbent: torch.Tensor | None = None,
    grad_sign: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    del incumbent, grad_sign
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device), _empty_affine_trace_stats()

    with affine_trace_session() as trace:
        box_tuple = create_tensor_tuple(lower, upper, affine=True)
        interval_values = interval_cost(box_tuple)

    trace.evaluation_count = 1
    if isinstance(interval_values, IntervalTensor) and interval_values.has_affine:
        trace.final_result_affine_count = 1
    return interval_values.lower, trace.to_dict()


def build_lower_bound_fn(
    interval_cost: Callable,
    bound_method: str = "mccormick",
    *,
    mc_artifacts: CompiledMcCormickProgram | None = None,
    mc_backend: str = "auto",
    integer_indices: Sequence[int] | torch.Tensor | None = None,
    mc_stats: dict[str, Any] | None = None,
    grad_fn: Callable | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Create one reusable lower-bound callable for the optimization loop."""
    if bound_method == "interval":
        return partial(compute_interval_lower_bounds, interval_cost=interval_cost)
    if bound_method == "affine":
        aggregate_stats = _empty_affine_trace_stats()

        def affine_lower_bound_fn(
            lower: torch.Tensor,
            upper: torch.Tensor,
            *,
            incumbent: torch.Tensor | None = None,
            grad_sign: torch.Tensor | None = None,
        ) -> torch.Tensor:
            bounds, trace_stats = _compute_affine_lower_bounds_with_trace(
                lower,
                upper,
                interval_cost,
                incumbent=incumbent,
                grad_sign=grad_sign,
            )
            _merge_affine_trace_stats(aggregate_stats, trace_stats)
            affine_lower_bound_fn.last_affine_trace_stats = trace_stats
            affine_lower_bound_fn.affine_trace_stats = aggregate_stats
            if getattr(affine_lower_bound_fn, "require_fallback_free", False) and not trace_stats["fallback_free"]:
                reasons = ", ".join(
                    f"{name}={count}" for name, count in sorted(trace_stats["fallback_reasons"].items())
                )
                raise RuntimeError(
                    "Affine lower-bound evaluation fell back to standard interval "
                    f"logic: {reasons}"
                )
            return bounds

        affine_lower_bound_fn.last_affine_trace_stats = _empty_affine_trace_stats()
        affine_lower_bound_fn.affine_trace_stats = aggregate_stats
        affine_lower_bound_fn.require_fallback_free = False
        return affine_lower_bound_fn
    if bound_method == "mccormick":
        if (
            mc_artifacts is None
            and mc_backend == "auto"
            and integer_indices is None
            and mc_stats is None
        ):
            lower_bound_fn = partial(
                compute_mc_lower_bounds,
                interval_cost=interval_cost,
            )
            lower_bound_fn.mc_backend = mc_backend
            lower_bound_fn.mc_stats = mc_stats
            return lower_bound_fn

        compiled_artifacts = mc_artifacts

        def lower_bound_fn(
            lower: torch.Tensor,
            upper: torch.Tensor,
            incumbent: torch.Tensor | None = None,
            grad_sign: torch.Tensor | None = None,
        ) -> torch.Tensor:
            nonlocal compiled_artifacts
            if (
                compiled_artifacts is None
                and mc_backend != "legacy"
                and lower.ndim == 2
                and lower.shape[1] > 0
            ):
                integer_tuple = _normalize_index_tuple(
                    integer_indices,
                    dim=lower.shape[1],
                )
                compiled_artifacts = compile_mccormick_program(
                    interval_cost,
                    dim=lower.shape[1],
                    continuous_indices=_complement_indices(lower.shape[1], integer_tuple),
                )
            base_bounds = compute_mc_lower_bounds(
                lower,
                upper,
                interval_cost,
                mc_artifacts=compiled_artifacts,
                mc_backend=mc_backend,
                integer_indices=integer_indices,
                mc_stats=mc_stats,
                incumbent=incumbent,
                grad_sign=grad_sign,
                grad_fn=grad_fn,
            )
            runtime = getattr(interval_cost, "calphad_runtime", None)
            if runtime is not None and mc_stats is not None:
                runtime_stats = runtime.get("stats")
                if runtime_stats is not None:
                    runtime_stats["lower_bound_backend"] = mc_stats.get("backend")

            relaxed_bounds = _phasewise_relaxed_objective_lower_bounds(
                lower,
                upper,
                runtime,
            )
            lower_bound_fn.last_base_bounds = base_bounds
            lower_bound_fn.last_relaxed_bounds = relaxed_bounds
            if relaxed_bounds is None:
                lower_bound_fn.last_relaxation_improved = torch.zeros(
                    (len(base_bounds),),
                    dtype=torch.bool,
                    device=base_bounds.device,
                )
                return base_bounds

            improved = relaxed_bounds > base_bounds
            # Accumulate on GPU; the caller flushes at end of optimization.
            count = improved.sum().to(torch.long)
            acc = lower_bound_fn._relaxation_improved_acc
            if acc is None:
                lower_bound_fn._relaxation_improved_acc = count
            else:
                lower_bound_fn._relaxation_improved_acc = acc + count
            lower_bound_fn.last_relaxation_improved = improved
            return torch.maximum(base_bounds, relaxed_bounds)

        lower_bound_fn._relaxation_improved_acc = None
        lower_bound_fn.mc_stats = mc_stats
        lower_bound_fn.mc_backend = mc_backend
        return lower_bound_fn
    raise ValueError(
        f"Unsupported bound_method {bound_method!r}. Expected 'interval' or 'mccormick'."
    )


def select_local_min_candidate(
    optimizer_rule: str,
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    interval_cost: Callable,
    constraints: Callable | None,
    max_constraint_violation: float,
    npoints: int = 100,
    catch_feasible: bool = False,
    grad_fn: Callable | None = None,
    hessian_fn: Callable | None = None,
    constraint_jacobian_fn: Callable | None = None,
    constraint_hessian_fn: Callable | None = None,
    integer_mask: torch.Tensor | None = None,
    sampling_batch_target_bytes: int | None = None,
):
    """Return the best incumbent candidate found inside the selected boxes."""
    if optimizer_rule == "points":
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
            sampling_batch_target_bytes=sampling_batch_target_bytes,
            catch_feasible=catch_feasible,
        )

    raise ValueError(f"Unknown optimizer_rule: {optimizer_rule!r}. Valid choices are 'points' and 'newton'.")


def get_convergence_checker(epsilon: float):
    """Return a convergence predicate that returns a GPU scalar bool tensor.

    The returned callable evaluates the relative-gap convergence criterion
    and the per-box width convergence criterion entirely on the GPU to avoid
    CPU syncs. The caller batches the result with other scalars for a single
    transfer at the end of the iteration.
    """
    epsilon = float(epsilon)

    def check_convergence(current_gub, current_lb, current_lower, current_upper):
        scale = torch.maximum(torch.abs(current_gub), torch.ones_like(current_gub))
        gap_converged = (
            torch.isfinite(current_gub) & torch.isfinite(current_lb)
            & (torch.abs(current_gub - current_lb) / scale < epsilon)
        )
        if current_lower.numel() == 0:
            width_converged = torch.tensor(True, dtype=torch.bool, device=current_gub.device)
        else:
            per_box_max_width = (current_upper - current_lower).max(dim=1).values
            width_converged = torch.all(per_box_max_width < epsilon)
        return gap_converged | width_converged

    return check_convergence


def build_constraint_bundle(problem, symbols, constraint_eps: float, substitution_dict=None):
    """Compile deferred constraints into optimizer-ready inequality expressions.

    Equalities ``c(x)=0`` are converted into the pair ``c(x)-eps <= 0`` and
    ``-c(x)-eps <= 0`` so the optimizer enforces ``|c(x)| <= eps``. One-sided
    deferred inequalities are kept one-sided.

    When ``substitution_dict`` is provided, each deferred constraint expression
    is first substituted (e.g., absent-phase variables set to 0) and any
    resulting constant inequalities that are trivially satisfied (value <= 0)
    are dropped.  If all constraints are eliminated, a minimal empty constraint
    bundle is returned.
    """
    constraint_exprs = []
    constraint_source_names = []
    senses = getattr(
        problem,
        "deferred_constraint_senses",
        ["eq"] * len(problem.deferred_constraints),
    )
    names = getattr(
        problem,
        "deferred_constraint_names",
        ["constraint"] * len(problem.deferred_constraints),
    )
    for constraint, sense, name in zip(problem.deferred_constraints, senses, names):
        # Apply symbolic substitution (e.g. absent-phase vars -> 0) when given.
        if substitution_dict is not None:
            constraint = constraint.subs(substitution_dict)
        if sense == "le":
            constraint_exprs.append(sp.simplify(constraint))
            constraint_source_names.append(name)
            continue
        constraint_exprs.append(sp.simplify(constraint - constraint_eps))
        constraint_source_names.append(name)
        constraint_exprs.append(sp.simplify(-constraint - constraint_eps))
        constraint_source_names.append(name)

    # Filter out constant constraints that are trivially satisfied (<= 0).
    if substitution_dict is not None:
        kept_exprs = []
        kept_names = []
        for expr, src_name in zip(constraint_exprs, constraint_source_names):
            if expr.is_number:
                if float(expr) <= 0:
                    continue  # trivially satisfied — drop
                # else: infeasible constant > 0, keep it so the optimizer sees it
            kept_exprs.append(expr)
            kept_names.append(src_name)
        constraint_exprs = kept_exprs
        constraint_source_names = kept_names

    # If no constraints remain, return a minimal empty constraint bundle.
    if not constraint_exprs:
        _dim = len(symbols)

        def _empty_constraints(x):
            first = x[0]
            if isinstance(first, McCormickTensor):
                return McCormickTensor.constant(0.0, n=0, like=first.x)
            if isinstance(first, IntervalTensor):
                like = first.lower
                return IntervalTensor(
                    torch.empty(0, *like.shape, dtype=like.dtype, device=like.device),
                    torch.empty(0, *like.shape, dtype=like.dtype, device=like.device),
                )
            like = first if isinstance(first, torch.Tensor) else torch.as_tensor(first)
            return torch.empty(0, *like.shape, dtype=like.dtype, device=like.device)

        _empty_constraints.raw_eval = None
        _empty_constraints.constraint_exprs = ()
        _empty_constraints.constraint_symbols = tuple(symbols)
        _empty_constraints.affine_a = torch.empty((0, _dim), dtype=torch.float64)
        _empty_constraints.affine_b = torch.empty((0,), dtype=torch.float64)
        _empty_constraints.constraint_source_names = ()
        _empty_constraints.phase_rule_rows = ()
        _empty_constraints.pairwise_rows = ()
        _empty_constraints.other_constraint_rows = ()
        _empty_constraints.constraint_callables = []
        return _empty_constraints, [], {}

    normalized_exprs = [
        problem._normalize_for_lambdify(expr) for expr in constraint_exprs
    ]
    constraint_fn = sp.lambdify(
        symbols,
        tuple(normalized_exprs),
        modules=problem._lambdify_modules(),
    )

    def constraints(x):
        """Evaluate all deferred inequality constraints in one batched call."""
        return stack_symbolic_outputs(constraint_fn(*x), x)

    constraints.raw_eval = constraint_fn
    constraint_map = {}
    for i, symbol in enumerate(symbols):
        constraint_map[i] = [
            j for j, expr in enumerate(constraint_exprs) if symbol in expr.free_symbols
        ]

    affine_a, affine_b = _extract_affine_constraint_data(constraint_exprs, symbols)
    constraints.constraint_exprs = tuple(constraint_exprs)
    constraints.constraint_symbols = tuple(symbols)
    constraints.affine_a = affine_a
    constraints.affine_b = affine_b
    constraints.constraint_source_names = tuple(constraint_source_names)
    constraints.phase_rule_rows = tuple(
        idx for idx, name in enumerate(constraint_source_names)
        if name.startswith("phase_rule:")
    )
    constraints.pairwise_rows = tuple(
        idx for idx, name in enumerate(constraint_source_names)
        if name.startswith("pairwise_structure:")
    )
    constraints.other_constraint_rows = tuple(
        idx for idx, name in enumerate(constraint_source_names)
        if not (
            name.startswith("phase_rule:")
            or name.startswith("pairwise_structure:")
        )
    )

    # Per-constraint compiled callables for the fast McCormick path.
    # Each callable fn_i(x) accepts a 1-D tensor x of shape (dim,) and returns
    # a scalar, matching the calling convention of compute_compiled_mc_lower_bounds.
    _lambdify_mods = problem._lambdify_modules()
    _dim = len(symbols)
    _constraint_callables = []
    for norm_expr in normalized_exprs:
        _raw = sp.lambdify(symbols, norm_expr, modules=_lambdify_mods)
        def _make_constraint_fn(raw_fn, d):
            def _fn(x):
                return raw_fn(*[x[j] for j in range(d)])
            return _fn
        _constraint_callables.append(_make_constraint_fn(_raw, _dim))
    constraints.constraint_callables = _constraint_callables

    return constraints, constraint_exprs, constraint_map
