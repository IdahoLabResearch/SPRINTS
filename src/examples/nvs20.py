"""Entry point for the MINLPLib `nvs20` benchmark."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize
from utilities.utils import stack_symbolic_outputs

VARIABLE_NAMES = (
    "i1",
    "i2",
    "i3",
    "i4",
    "i5",
    "x6",
    "x7",
    "x8",
    "x9",
    "x10",
    "x11",
    "x12",
    "x13",
    "x14",
    "x15",
    "x16",
)

INTEGER_INDICES = (0, 1, 2, 3, 4)
KNOWN_GLOBAL_OBJECTIVE = 230.922165208129002
KNOWN_GLOBAL_SOLUTION = (
    1.0,
    0.0,
    0.0,
    1.0,
    1.0,
    0.818451133868612,
    0.951456310679612,
    0.0,
    1.675795617992900,
    1.128834951456310,
    0.0,
    0.0,
    1.051094413541790,
    0.0,
    0.407655354516278,
    0.0,
)

EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "affine"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = 1e-8
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 17
SPLIT_DIMENSIONS = 5
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 20000
NPOINTS = 100
MAX_ITERATIONS = 200000
SAMPLING_BATCH_TARGET_BYTES = 100000000000000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False

OBJECTIVE_LINEAR_COEFFS = (
    6.0,
    5.0,
    7.0,
    6.0,
    6.0,
    5.0,
    8.0,
    6.0,
    5.0,
    7.0,
    5.0,
    5.0,
    5.0,
    6.0,
    5.0,
    5.0,
)
OBJECTIVE_QUADRATIC_COEFFS = (
    7.0,
    6.0,
    8.0,
    7.0,
    7.0,
    6.0,
    9.0,
    7.0,
    6.0,
    8.0,
    6.0,
    6.0,
    6.0,
    7.0,
    6.0,
    6.0,
)
OBJECTIVE_INFLUENCER_SOURCES = (
    1,
    0,
    4,
    0,
    1,
    2,
    3,
    0,
    5,
    2,
    1,
    2,
    4,
    7,
    3,
    6,
    4,
    8,
    6,
    10,
    2,
    9,
    11,
    12,
    3,
    5,
    7,
    0,
    4,
    8,
)
OBJECTIVE_INFLUENCER_TARGETS = (
    2,
    3,
    5,
    6,
    6,
    6,
    6,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    10,
    10,
    11,
    11,
    12,
    12,
    13,
    13,
    13,
    13,
    14,
    14,
    14,
    15,
    15,
    15,
)
CONSTRAINT_A_DATA = (
    (-0.22, -0.20, -0.19, -0.25, -0.15, -0.11, -0.12, -0.13, -1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.46, 0.0, 1.30, -1.82, 1.15, 0.0, -0.80, 0.0, 0.0, -1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1.29, 0.89, 0.0, 0.0, 1.16, 0.96, 0.0, 0.49, 0.0, 0.0, -1.00, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.10, 1.06, -0.95, 0.54, 0.0, 1.78, 0.41, 0.0, 0.0, 0.0, 0.0, -1.00, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.43, -1.51, -0.59, 0.33, 0.43, 0.0, 0.0, 0.0, 0.0, -1.00, 0.0, 0.0, 0.0),
    (0.0, 1.72, 0.33, 0.0, -1.62, -1.24, -0.21, 0.26, 0.0, 0.0, 0.0, 0.0, 0.0, -1.00, 0.0, 0.0),
    (-1.12, 0.0, 0.0, -0.31, 0.0, 0.0, -1.12, 0.0, 0.36, 0.0, 0.0, 0.0, 0.0, 0.0, -1.00, 0.0),
    (0.0, -0.45, -0.26, 1.10, -0.58, 0.0, 1.03, -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.00),
)
CONSTRAINT_B_DATA = (
    2.5,
    1.1,
    -3.1,
    -3.5,
    1.3,
    2.1,
    2.3,
    -1.5,
)

_OBJECTIVE_COEFFICIENT_CACHE: dict[
    tuple[torch.dtype, str],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_CONSTRAINT_MATRIX_CACHE: dict[
    tuple[torch.dtype, str],
    tuple[torch.Tensor, torch.Tensor],
] = {}


def configure_runtime(device: str = "auto") -> torch.device:
    """Apply benchmark runtime defaults in one place."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if device == "auto":
        resolved = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved = device

    resolved_device = torch.device(resolved)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device {resolved!r}, but CUDA is not available."
        )
    return resolved_device


def _as_problem_tensor(values, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, dtype=dtype, device=device)


def _constraint_matrices(*, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cache_key = (dtype, str(torch.device(device)))
    cached = _CONSTRAINT_MATRIX_CACHE.get(cache_key)
    if cached is None:
        cached = (
            _as_problem_tensor(CONSTRAINT_A_DATA, dtype=dtype, device=device),
            _as_problem_tensor(CONSTRAINT_B_DATA, dtype=dtype, device=device),
        )
        _CONSTRAINT_MATRIX_CACHE[cache_key] = cached
    return cached


def _objective_coefficients(
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cache_key = (dtype, str(torch.device(device)))
    cached = _OBJECTIVE_COEFFICIENT_CACHE.get(cache_key)
    if cached is None:
        cached = (
            _as_problem_tensor(OBJECTIVE_LINEAR_COEFFS, dtype=dtype, device=device),
            _as_problem_tensor(OBJECTIVE_QUADRATIC_COEFFS, dtype=dtype, device=device),
            _as_problem_tensor(
                OBJECTIVE_INFLUENCER_SOURCES,
                dtype=torch.long,
                device=device,
            ),
            _as_problem_tensor(
                OBJECTIVE_INFLUENCER_TARGETS,
                dtype=torch.long,
                device=device,
            ),
        )
        _OBJECTIVE_COEFFICIENT_CACHE[cache_key] = cached
    return cached


def _quartic_block(y, linear_coeff: float, quadratic_coeff: float, influencers=()):
    """Return the repeated quartic pattern used throughout `nvs20`."""
    value = linear_coeff * y + quadratic_coeff * (y ** 2) + 2.0 * (y ** 3) + (y ** 4)
    y_sq = y ** 2
    for z in influencers:
        z_sq = z ** 2
        value = value + z * y + z_sq * y + z * y_sq + z_sq * y_sq
    return value


def _stack_interval_components(x) -> IntervalTensor:
    """Pack a tuple of per-variable intervals into one interval tensor."""
    return IntervalTensor(
        torch.stack(tuple(component.lower for component in x), dim=0),
        torch.stack(tuple(component.upper for component in x), dim=0),
    )


def _sum_interval(interval: IntervalTensor, dim: int) -> IntervalTensor:
    """Sum interval entries along one dimension with outward rounding."""
    return IntervalTensor(
        IntervalTensor._down(interval.lower.sum(dim=dim)),
        IntervalTensor._up(interval.upper.sum(dim=dim)),
    )


def _nvs20_objective_interval_tensor(x: IntervalTensor) -> IntervalTensor:
    """Evaluate the `nvs20` objective on one interval box batch."""
    linear, quadratic, sources, targets = _objective_coefficients(
        dtype=x.lower.dtype,
        device=x.lower.device,
    )
    linear_coeffs = linear.unsqueeze(1).expand_as(x.lower)
    quadratic_coeffs = quadratic.unsqueeze(1).expand_as(x.lower)
    x_sq = x * x
    cubic_and_quartic = 2.0 * x_sq * x + x_sq * x_sq
    z = IntervalTensor(x.lower[sources], x.upper[sources])
    y = IntervalTensor(x.lower[targets], x.upper[targets])
    z_sq = z * z
    y_sq = y * y
    coupling = z * y + z_sq * y + z * y_sq + z_sq * y_sq
    return (
        46.0
        + _sum_interval(IntervalTensor(linear_coeffs, linear_coeffs) * x, dim=0)
        + _sum_interval(IntervalTensor(quadratic_coeffs, quadratic_coeffs) * x_sq, dim=0)
        + _sum_interval(cubic_and_quartic, dim=0)
        + _sum_interval(coupling, dim=0)
    )


def _nvs20_objective_gradient_interval_tensor(x: IntervalTensor) -> IntervalTensor:
    """Evaluate the `nvs20` objective gradient on one interval box batch."""
    linear, quadratic, sources, targets = _objective_coefficients(
        dtype=x.lower.dtype,
        device=x.lower.device,
    )
    linear_coeffs = linear.unsqueeze(1).expand_as(x.lower)
    quadratic_coeffs = quadratic.unsqueeze(1).expand_as(x.lower)
    x_sq = x * x
    grads = (
        IntervalTensor(linear_coeffs, linear_coeffs)
        + 2.0 * IntervalTensor(quadratic_coeffs, quadratic_coeffs) * x
        + 6.0 * x_sq
        + 4.0 * x_sq * x
    )
    z = IntervalTensor(x.lower[sources], x.upper[sources])
    y = IntervalTensor(x.lower[targets], x.upper[targets])
    z_sq = z * z
    y_sq = y * y
    source_contrib = y + 2.0 * z * y + y_sq + 2.0 * z * y_sq
    target_contrib = z + z_sq + 2.0 * z * y + 2.0 * z_sq * y
    grad_lower = grads.lower.clone()
    grad_upper = grads.upper.clone()
    grad_lower.index_add_(0, sources, source_contrib.lower)
    grad_upper.index_add_(0, sources, source_contrib.upper)
    grad_lower.index_add_(0, targets, target_contrib.lower)
    grad_upper.index_add_(0, targets, target_contrib.upper)
    return IntervalTensor(
        IntervalTensor._down(grad_lower),
        IntervalTensor._up(grad_upper),
    )


def _nvs20_objective_tensor(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the `nvs20` objective on one point or a point batch."""
    linear, quadratic, sources, targets = _objective_coefficients(
        dtype=x.dtype,
        device=x.device,
    )
    x_sq = x * x
    cubic_and_quartic = 2.0 * x_sq * x + x_sq * x_sq

    if x.ndim == 1:
        value = (
            torch.dot(linear, x)
            + torch.dot(quadratic, x_sq)
            + torch.sum(cubic_and_quartic)
        )
        z = x[sources]
        y = x[targets]
        z_sq = z * z
        y_sq = y * y
        return 46.0 + value + torch.sum(z * y + z_sq * y + z * y_sq + z_sq * y_sq)

    if x.ndim != 2:
        raise ValueError(
            f"`nvs20_objective` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )

    value = linear @ x + quadratic @ x_sq + torch.sum(cubic_and_quartic, dim=0)
    z = x[sources]
    y = x[targets]
    z_sq = z * z
    y_sq = y * y
    return 46.0 + value + torch.sum(z * y + z_sq * y + z * y_sq + z_sq * y_sq, dim=0)


def _nvs20_objective_gradient_tensor(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the `nvs20` objective gradient on one point or a point batch."""
    linear, quadratic, sources, targets = _objective_coefficients(
        dtype=x.dtype,
        device=x.device,
    )

    if x.ndim == 1:
        x_sq = x * x
        grads = linear + 2.0 * quadratic * x + 6.0 * x_sq + 4.0 * x_sq * x
        z = x[sources]
        y = x[targets]
        z_sq = z * z
        y_sq = y * y
        source_contrib = y + 2.0 * z * y + y_sq + 2.0 * z * y_sq
        target_contrib = z + z_sq + 2.0 * z * y + 2.0 * z_sq * y
        grads = grads.clone()
        grads.index_add_(0, sources, source_contrib)
        grads.index_add_(0, targets, target_contrib)
        return grads

    if x.ndim != 2:
        raise ValueError(
            f"`nvs20_objective_gradient` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )

    x_sq = x * x
    grads = (
        linear.unsqueeze(1)
        + 2.0 * quadratic.unsqueeze(1) * x
        + 6.0 * x_sq
        + 4.0 * x_sq * x
    )
    z = x[sources]
    y = x[targets]
    z_sq = z * z
    y_sq = y * y
    source_contrib = y + 2.0 * z * y + y_sq + 2.0 * z * y_sq
    target_contrib = z + z_sq + 2.0 * z * y + 2.0 * z_sq * y
    grads = grads.clone()
    grads.index_add_(0, sources, source_contrib)
    grads.index_add_(0, targets, target_contrib)
    return grads


def _nvs20_objective_gradient_raw(*x):
    """Return symbolic-compatible `nvs20` objective partial derivatives."""
    variables = tuple(x)
    grads = [
        linear_coeff
        + 2.0 * quadratic_coeff * value
        + 6.0 * (value ** 2)
        + 4.0 * (value ** 3)
        for linear_coeff, quadratic_coeff, value in zip(
            OBJECTIVE_LINEAR_COEFFS,
            OBJECTIVE_QUADRATIC_COEFFS,
            variables,
        )
    ]

    for source_idx, target_idx in zip(
        OBJECTIVE_INFLUENCER_SOURCES,
        OBJECTIVE_INFLUENCER_TARGETS,
    ):
        z = variables[source_idx]
        y = variables[target_idx]
        z_sq = z ** 2
        y_sq = y ** 2
        grads[source_idx] = grads[source_idx] + y + 2.0 * z * y + y_sq + 2.0 * z * y_sq
        grads[target_idx] = grads[target_idx] + z + z_sq + 2.0 * z * y + 2.0 * z_sq * y

    return tuple(grads)


def nvs20_objective(x):
    """Objective for MINLPLib instance `nvs20`."""
    if isinstance(x, torch.Tensor):
        return _nvs20_objective_tensor(x)
    if len(x) == len(VARIABLE_NAMES) and isinstance(x[0], IntervalTensor):
        return _nvs20_objective_interval_tensor(_stack_interval_components(x))

    (
        i1,
        i2,
        i3,
        i4,
        i5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
        x16,
    ) = x

    value = 46.0
    value = value + _quartic_block(i1, 6.0, 7.0)
    value = value + _quartic_block(i2, 5.0, 6.0)
    value = value + _quartic_block(i3, 7.0, 8.0, influencers=(i2,))
    value = value + _quartic_block(i4, 6.0, 7.0, influencers=(i1,))
    value = value + _quartic_block(i5, 6.0, 7.0)
    value = value + _quartic_block(x6, 5.0, 6.0, influencers=(i5,))
    value = value + _quartic_block(x7, 8.0, 9.0, influencers=(i1, i2, i3, i4))
    value = value + _quartic_block(x8, 6.0, 7.0, influencers=(i1, x6))
    value = value + _quartic_block(x9, 5.0, 6.0, influencers=(i3,))
    value = value + _quartic_block(x10, 7.0, 8.0, influencers=(i2, i3, i5, x8))
    value = value + _quartic_block(x11, 5.0, 6.0, influencers=(i4, x7))
    value = value + _quartic_block(x12, 5.0, 6.0, influencers=(i5, x9))
    value = value + _quartic_block(x13, 5.0, 6.0, influencers=(x7, x11))
    value = value + _quartic_block(x14, 6.0, 7.0, influencers=(i3, x10, x12, x13))
    value = value + _quartic_block(x15, 5.0, 6.0, influencers=(i4, x6, x8))
    value = value + _quartic_block(x16, 5.0, 6.0, influencers=(i1, i5, x9))
    return value


def nvs20_objective_gradient(*x):
    """Return `nvs20` objective partial derivatives."""
    if len(x) == 1 and isinstance(x[0], torch.Tensor):
        return _nvs20_objective_gradient_tensor(x[0])
    if len(x) == len(VARIABLE_NAMES) and isinstance(x[0], IntervalTensor):
        return _nvs20_objective_gradient_interval_tensor(_stack_interval_components(x))
    return stack_symbolic_outputs(_nvs20_objective_gradient_raw(*x), x)


nvs20_objective_gradient.raw_eval = _nvs20_objective_gradient_raw
nvs20_objective_gradient.pruning_backend = "interval_first"


def nvs20_constraints(x):
    """Return the `nvs20` linear constraints in the solver's `g(x) <= 0` form."""
    if isinstance(x, torch.Tensor):
        affine_a, affine_b = _constraint_matrices(dtype=x.dtype, device=x.device)
        if x.ndim == 1:
            return affine_a @ x + affine_b
        if x.ndim == 2:
            return affine_a @ x + affine_b.unsqueeze(1)
        raise ValueError(
            f"`nvs20_constraints` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )

    if len(x) == len(VARIABLE_NAMES) and isinstance(x[0], IntervalTensor):
        affine_a, affine_b = _constraint_matrices(
            dtype=x[0].lower.dtype,
            device=x[0].lower.device,
        )
        lower = torch.stack(tuple(component.lower for component in x), dim=0)
        upper = torch.stack(tuple(component.upper for component in x), dim=0)
        positive = torch.clamp(affine_a, min=0.0)
        negative = torch.clamp(affine_a, max=0.0)
        return IntervalTensor(
            positive @ lower + negative @ upper + affine_b.unsqueeze(1),
            positive @ upper + negative @ lower + affine_b.unsqueeze(1),
        )

    (
        i1,
        i2,
        i3,
        i4,
        i5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
        x16,
    ) = x

    values = (
        2.5
        - (
            0.22 * i1
            + 0.20 * i2
            + 0.19 * i3
            + 0.25 * i4
            + 0.15 * i5
            + 0.11 * x6
            + 0.12 * x7
            + 0.13 * x8
            + x9
        ),
        1.1 - (-1.46 * i1 - 1.30 * i3 + 1.82 * i4 - 1.15 * i5 + 0.80 * x7 + x10),
        -3.1 - (1.29 * i1 - 0.89 * i2 - 1.16 * i5 - 0.96 * x6 - 0.49 * x8 + x11),
        -3.5
        - (-1.10 * i1 - 1.06 * i2 + 0.95 * i3 - 0.54 * i4 - 1.78 * x6 - 0.41 * x7 + x12),
        1.3 - (-1.43 * i4 + 1.51 * i5 + 0.59 * x6 - 0.33 * x7 - 0.43 * x8 + x13),
        2.1 - (-1.72 * i2 - 0.33 * i3 + 1.62 * i5 + 1.24 * x6 + 0.21 * x7 - 0.26 * x8 + x14),
        2.3 - (1.12 * i1 + 0.31 * i4 + 1.12 * x7 - 0.36 * x9 + x15),
        -1.5 - (0.45 * i2 + 0.26 * i3 - 1.10 * i4 + 0.58 * i5 - 1.03 * x7 + 0.10 * x8 + x16),
    )
    return stack_symbolic_outputs(values, x)


nvs20_constraints.pruning_backend = "interval_first"


def _synchronize_if_needed(device: torch.device | str | None) -> None:
    """Synchronize CUDA before/after timing so reported wall time is accurate."""
    if device is None:
        return
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved_device)


def build_problem_setup(
    *,
    device: torch.device | str | None = None,
):
    """Build the `nvs20` problem in the format expected by `optimizer.MINLP.optimize`.

    For a different benchmark, the reusable pattern is:
    1. create an `IntervalTensor` domain,
    2. write an objective callable that supports point tensors and interval tuples,
    3. write constraints as `g(x) <= 0`,
    4. pass the integer coordinate indices to `optimizer.MINLP.optimize`.
    """
    tensor_kwargs = {"dtype": torch.get_default_dtype()}
    if device is not None:
        tensor_kwargs["device"] = torch.device(device)

    lower = torch.zeros(len(VARIABLE_NAMES), **tensor_kwargs)
    upper = 200.0 * torch.ones(len(VARIABLE_NAMES), **tensor_kwargs)
    affine_a, affine_b = _constraint_matrices(dtype=lower.dtype, device=lower.device)
    _objective_coefficients(dtype=lower.dtype, device=lower.device)
    nvs20_constraints.affine_a = affine_a
    nvs20_constraints.affine_b = affine_b
    nvs20_constraints.affine_covers_all_constraints = True
    domain = IntervalTensor(lower, upper)
    known_solution = torch.tensor(
        KNOWN_GLOBAL_SOLUTION,
        **tensor_kwargs,
    )
    return {
        "domain": domain,
        "interval_cost": nvs20_objective,
        "constraints": nvs20_constraints,
        "objective_gradient": nvs20_objective_gradient,
        "constraint_dependency_mask": (affine_a != 0).transpose(0, 1),
        "integer_indices": INTEGER_INDICES,
        "known_solution": known_solution,
        "known_objective": KNOWN_GLOBAL_OBJECTIVE,
    }


def solve_nvs20(
    *,
    epsilon: float = EPSILON,
    relative_gap_tolerance: float = RELATIVE_GAP_TOLERANCE,
    box_width_tolerance: float = BOX_WIDTH_TOLERANCE,
    frontier_span_tolerance: float = FRONTIER_SPAN_TOLERANCE,
    max_constraint_violation: float = MAX_CONSTRAINT_VIOLATION,
    bound_method: str = BOUND_METHOD,
    initial_split_dimensions: int = INITIAL_SPLIT_DIMENSIONS,
    split_dimensions: int = SPLIT_DIMENSIONS,
    split_points: int = SPLIT_POINTS,
    initial_split_points: int = INITIAL_SPLIT_POINTS,
    initial_split_strategy: str = INITIAL_SPLIT_STRATEGY,
    split_strategy: str = SPLIT_STRATEGY,
    top_k_boxes: int = TOP_K_BOXES,
    npoints: int = NPOINTS,
    max_iterations: int = MAX_ITERATIONS,
    sampling_batch_target_bytes: int | None = SAMPLING_BATCH_TARGET_BYTES,
    log_every: int = LOG_EVERY,
    log_full_variable_spans: bool = LOG_FULL_VARIABLE_SPANS,
    device: torch.device | str | None = None,
    return_lower_bound: bool = True,
    return_info: bool = True,
):
    """Run the local MINLP solver on `nvs20`."""
    problem = build_problem_setup(
        device=device,
    )
    resolved_sampling_batch_target_bytes = (
        None
        if sampling_batch_target_bytes is None or int(sampling_batch_target_bytes) <= 0
        else int(sampling_batch_target_bytes)
    )
    solve_device = problem["domain"].lower.device
    _synchronize_if_needed(solve_device)
    start_time = time.perf_counter()
    result = optimize(
        problem["domain"],
        problem["interval_cost"],
        problem["constraints"],
        integer_indices=problem["integer_indices"],
        grad_fn=problem["objective_gradient"],
        constraint_dependency_mask=problem["constraint_dependency_mask"],
        epsilon=epsilon,
        relative_gap_tolerance=relative_gap_tolerance,
        box_width_tolerance=box_width_tolerance,
        frontier_span_tolerance=frontier_span_tolerance,
        max_constraint_violation=max_constraint_violation,
        bound_method=bound_method,
        split_dimensions=split_dimensions,
        split_points=split_points,
        initial_split_dimensions=initial_split_dimensions,
        initial_split_points=initial_split_points,
        initial_split_strategy=initial_split_strategy,
        split_strategy=split_strategy,
        top_k_boxes=top_k_boxes,
        npoints=npoints,
        sampling_batch_target_bytes=resolved_sampling_batch_target_bytes,
        log_every=log_every,
        log_full_variable_spans=log_full_variable_spans,
        return_lower_bound=return_lower_bound,
        return_info=return_info,
        max_iterations=max_iterations,
    )
    _synchronize_if_needed(solve_device)
    optimization_time_seconds = time.perf_counter() - start_time

    if not return_info:
        return result

    if return_lower_bound:
        point, value, lower_bound, info = result
        info = {} if info is None else dict(info)
        info["optimization_time_seconds"] = optimization_time_seconds
        return point, value, lower_bound, info

    point, value, info = result
    info = {} if info is None else dict(info)
    info["optimization_time_seconds"] = optimization_time_seconds
    return point, value, info


def parse_args():
    """Parse runtime configuration for the `nvs20` benchmark entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    parser.add_argument(
        "--relative-gap-tolerance",
        type=float,
        default=RELATIVE_GAP_TOLERANCE,
    )
    parser.add_argument(
        "--box-width-tolerance",
        type=float,
        default=BOX_WIDTH_TOLERANCE,
    )
    parser.add_argument(
        "--frontier-span-tolerance",
        type=float,
        default=FRONTIER_SPAN_TOLERANCE,
    )
    parser.add_argument(
        "--max-constraint-violation",
        type=float,
        default=MAX_CONSTRAINT_VIOLATION,
    )
    parser.add_argument(
        "--bound-method",
        choices=("interval", "mccormick"),
        default=BOUND_METHOD,
    )
    parser.add_argument(
        "--initial-split-dimensions",
        type=int,
        default=INITIAL_SPLIT_DIMENSIONS,
    )
    parser.add_argument("--split-dimensions", type=int, default=SPLIT_DIMENSIONS)
    parser.add_argument("--split-points", type=int, default=SPLIT_POINTS)
    parser.add_argument(
        "--initial-split-points",
        type=int,
        default=INITIAL_SPLIT_POINTS,
    )
    parser.add_argument(
        "--initial-split-strategy",
        choices=("uniform", "golden"),
        default=INITIAL_SPLIT_STRATEGY,
    )
    parser.add_argument(
        "--split-strategy",
        choices=("uniform", "golden"),
        default=SPLIT_STRATEGY,
    )
    parser.add_argument("--top-k-boxes", type=int, default=TOP_K_BOXES)
    parser.add_argument("--npoints", type=int, default=NPOINTS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument(
        "--sampling-batch-target-bytes",
        type=int,
        default=SAMPLING_BATCH_TARGET_BYTES,
    )
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument(
        "--log-full-variable-spans",
        action="store_true",
        default=LOG_FULL_VARIABLE_SPANS,
    )
    return parser.parse_args()


def _format_named_point(point: torch.Tensor) -> str:
    rows = []
    for name, value in zip(VARIABLE_NAMES, point.tolist()):
        rows.append(f"  {name:>3} = {value:.15f}")
    return "\n".join(rows)


def _format_frontier_ranges(
    minima: torch.Tensor,
    maxima: torch.Tensor,
    spans: torch.Tensor,
) -> str:
    rows = []
    for name, lo, hi, span in zip(
        VARIABLE_NAMES,
        minima.tolist(),
        maxima.tolist(),
        spans.tolist(),
    ):
        rows.append(
            f"  {name:>3}: min={lo:.6f}  max={hi:.6f}  span={span:.6e}"
        )
    return "\n".join(rows)


def _relative_difference_from_known_bound(reference_value: float, known_value: float) -> float:
    return abs(reference_value - known_value) / max(abs(known_value), 1.0)


def main():
    """Run the benchmark and report the solver's status."""
    args = parse_args()
    device = configure_runtime(args.device)
    problem = build_problem_setup(device=device)

    known_point = problem["known_solution"].to(device=device)
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)

    print("nvs20 benchmark")
    print(f"  device: {device}")
    print(f"  bound method: {args.bound_method}")
    print(f"  known objective (MINLPLib): {problem['known_objective']:.15f}")
    print(
        "  objective from local implementation at known point: "
        f"{known_value.item():.15f}"
    )
    print(
        "  max constraint value at known point (should be <= 0): "
        f"{torch.max(known_constraints).item():.6e}"
    )

    point, value, lower_bound, info = solve_nvs20(
        epsilon=args.epsilon,
        relative_gap_tolerance=args.relative_gap_tolerance,
        box_width_tolerance=args.box_width_tolerance,
        frontier_span_tolerance=args.frontier_span_tolerance,
        max_constraint_violation=args.max_constraint_violation,
        bound_method=args.bound_method,
        initial_split_dimensions=args.initial_split_dimensions,
        split_dimensions=args.split_dimensions,
        split_points=args.split_points,
        initial_split_points=args.initial_split_points,
        initial_split_strategy=args.initial_split_strategy,
        split_strategy=args.split_strategy,
        top_k_boxes=args.top_k_boxes,
        npoints=args.npoints,
        max_iterations=args.max_iterations,
        sampling_batch_target_bytes=args.sampling_batch_target_bytes,
        log_every=args.log_every,
        log_full_variable_spans=args.log_full_variable_spans,
        device=device,
        return_lower_bound=True,
        return_info=True,
    )

    relative_difference = (
        float("inf")
        if isinstance(point, int)
        else _relative_difference_from_known_bound(value.item(), problem["known_objective"])
    )
    incumbent_text = "inf" if isinstance(point, int) else f"{value.item():.15f}"

    print("\ntermination summary")
    print(f"  iterations: {info['iterations']}")
    print(f"  relative difference from known bound: {relative_difference:.6e}")
    print(f"  number of domains explored: {info['total_domains_analyzed']}")
    print(f"  number of frontier domains: {info['active_boxes']}")
    print(f"  time (s): {info['optimization_time_seconds']:.6f}")
    print(f"  incumbent: {incumbent_text}")
    print(f"  certified: {info['certified']}")

    print("\nsolver result")
    print(f"  bound method: {info['bound_method']}")
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  certified: {info['certified']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  active boxes remaining: {info['active_boxes']}")
    print(f"  initial active boxes: {info['initial_active_boxes']}")
    print(f"  expanded boxes total: {info['expanded_boxes_total']}")
    print(f"  generated child boxes total: {info['generated_child_boxes_total']}")
    print(f"  total domains analyzed: {info['total_domains_analyzed']}")
    print(f"  optimization time (s): {info['optimization_time_seconds']:.6f}")
    print(f"  initial split strategy: {info['initial_split_strategy']}")
    print(f"  initial split points: {info['initial_split_points']}")
    print(f"  split strategy: {info['split_strategy']}")
    print(f"  split points: {info['split_points']}")
    if info["sampling_batch_target_bytes"] is None:
        print("  sampling batch target bytes: auto")
    else:
        print(f"  sampling batch target bytes: {info['sampling_batch_target_bytes']}")
    print(f"  log every: {info['log_every']}")
    print(f"  log full variable spans: {info['log_full_variable_spans']}")
    print(f"  branching tolerance: {info['branching_tolerance']:.3e}")
    print(f"  relative-gap tolerance: {info['relative_gap_tolerance']:.3e}")
    print(f"  box-width tolerance: {info['box_width_tolerance']:.3e}")
    print(f"  frontier-span tolerance: {info['frontier_span_tolerance']:.3e}")
    print(f"  final relative gap: {info['relative_gap'].item():.6e}")
    print(f"  final max box width: {info['max_box_width'].item():.6e}")
    print(
        "  final max frontier variable span: "
        f"{info['max_frontier_variable_span'].item():.6e}"
    )

    if isinstance(point, int):
        print("  no feasible incumbent was found")
        print(f"  returned objective: {value.item():.15f}")
        print(f"  returned lower bound: {lower_bound.item():.15f}")
        if info["active_boxes"] > 0:
            print("  active frontier variable ranges:")
            print(
                _format_frontier_ranges(
                    info["frontier_variable_minima"].detach().cpu(),
                    info["frontier_variable_maxima"].detach().cpu(),
                    info["frontier_variable_spans"].detach().cpu(),
                )
            )
        return

    point_cpu = point.detach().cpu()
    constraint_values = problem["constraints"](point)
    integer_columns = torch.tensor(INTEGER_INDICES, dtype=torch.long)
    integer_error = torch.max(
        torch.abs(
            point_cpu[integer_columns]
            - torch.round(point_cpu[integer_columns])
        )
    ).item()

    print(f"  incumbent objective: {incumbent_text}")
    print(f"  lower bound: {lower_bound.item():.15f}")
    print(
        "  relative difference from known bound: "
        f"{relative_difference:.6e}"
    )
    print(
        "  max constraint value (should be <= 0): "
        f"{torch.max(constraint_values).item():.6e}"
    )
    print(f"  max integrality error on integer variables: {integer_error:.6e}")
    if info["active_boxes"] > 0:
        print("  active frontier variable ranges:")
        print(
            _format_frontier_ranges(
                info["frontier_variable_minima"].detach().cpu(),
                info["frontier_variable_maxima"].detach().cpu(),
                info["frontier_variable_spans"].detach().cpu(),
            )
        )
    print("  incumbent point:")
    print(_format_named_point(point_cpu))


if __name__ == "__main__":
    main()
