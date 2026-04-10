"""Alpine02 benchmark family derived from the local GPU global-opt paper.

This example implements the plain Alpine02 objective used in the paper and the
paper's constrained two-dimensional variants, lifted naturally to dimension
``d`` through a CLI toggle. The ANN surrogate objective from the paper is
intentionally excluded per the local benchmark request.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize
from utilities.utils import build_constraint_dependency_mask, stack_symbolic_outputs

PAPER_TITLE = "Accelerating Deterministic Global Optimization via GPU-parallel Interval Arithmetic"
PAPER_CONSTRAINT_SECTION = "Table 1 / Section 4.3.2"
PAPER_TABLE2_SECTION = "Table 2 / Section 4.3.3"
DEFAULT_CASE = "unconstrained"
DEFAULT_DIMENSION = 2
DEFAULT_PROBLEM_FAMILY = "alpine02"
STANDARD_LOWER_BOUND = 3.0
STANDARD_UPPER_BOUND = 9.0
EQUALITY_LOWER_BOUND = 4.0
EQUALITY_UPPER_BOUND = 8.0
STYBLINSKI_TANG_LOWER_BOUND = -5.0
STYBLINSKI_TANG_UPPER_BOUND = 5.0
STYBLINSKI_TANG_MINIMIZER = -2.903534027771177
STYBLINSKI_TANG_MINIMUM_PER_DIMENSION = -39.166165703771415

CASE_ORDER = (
    "unconstrained",
    "nonlinear_inequality",
    "nonlinear_equality",
    "linear_inequality",
    "linear_equality",
    "objective_floor",
    "combined_inequalities",
)
CASE_ALIASES = {
    "unconstrained": "unconstrained",
    "nonlinear_inequality": "nonlinear_inequality",
    "sphere_leq": "nonlinear_inequality",
    "nonlinear_equality": "nonlinear_equality",
    "sphere_eq": "nonlinear_equality",
    "linear_inequality": "linear_inequality",
    "sum_geq": "linear_inequality",
    "linear_equality": "linear_equality",
    "sum_eq": "linear_equality",
    "objective_floor": "objective_floor",
    "alpine_geq": "objective_floor",
    "combined_inequalities": "combined_inequalities",
    "combined": "combined_inequalities",
}
EQUALITY_CASES = {"nonlinear_equality", "linear_equality"}
CASE_DESCRIPTIONS = {
    "unconstrained": "Plain Alpine02 minimization on [3, 9]^d.",
    "nonlinear_inequality": "Paper nonlinear inequality case: sum_i (x_i - 6)^2 <= 4.",
    "nonlinear_equality": "Paper nonlinear equality case: sum_i (x_i - 6)^2 = 4.",
    "linear_inequality": "Paper linear inequality case: sum_i x_i >= 6 d.",
    "linear_equality": "Paper linear equality case: sum_i x_i = 6 d.",
    "objective_floor": "Paper nonlinear objective-floor case: Alpine02_d(x) >= 2 d.",
    "combined_inequalities": (
        "Paper combined inequality case: sum_i (x_i - 6)^2 <= 4, "
        "sum_i x_i >= 6 d, and Alpine02_d(x) >= 2 d."
    ),
}

EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 0.0
BOUND_METHOD = "interval"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = EPSILON
FRONTIER_SPAN_TOLERANCE = EPSILON
SPLIT_POINTS = 8
INITIAL_SPLIT_POINTS = 600
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 12000
NPOINTS = 1000
MAX_ITERATIONS = 200000
SAMPLING_BATCH_TARGET_BYTES = 10000000000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False
OPTIMIZER_RULE = "points"

PROBLEM_FAMILY_ALIASES = {
    "alpine02": "alpine02",
    "alpine": "alpine02",
    "styblinski_tang": "styblinski_tang",
    "styblinski-tang": "styblinski_tang",
    "styblinski": "styblinski_tang",
}
PROBLEM_FAMILY_LABELS = {
    "alpine02": "Alpine02",
    "styblinski_tang": "Styblinski-Tang",
}

ALPINE02_2D_SERIAL_RUNS = (
    {"label": "Alpine02 2D unconstrained", "problem_family": "alpine02", "case": "unconstrained", "dimension": 2},
    {"label": "Alpine02 2D nonlinear inequality", "problem_family": "alpine02", "case": "nonlinear_inequality", "dimension": 2},
    {"label": "Alpine02 2D nonlinear equality", "problem_family": "alpine02", "case": "nonlinear_equality", "dimension": 2},
    {"label": "Alpine02 2D linear inequality", "problem_family": "alpine02", "case": "linear_inequality", "dimension": 2},
    {"label": "Alpine02 2D linear equality", "problem_family": "alpine02", "case": "linear_equality", "dimension": 2},
    {"label": "Alpine02 2D objective floor", "problem_family": "alpine02", "case": "objective_floor", "dimension": 2},
    {"label": "Alpine02 2D combined inequalities", "problem_family": "alpine02", "case": "combined_inequalities", "dimension": 2},
)

ALPINE02_2D_SHARED_SOLVER_SETTINGS = {
    "optimizer_rule": OPTIMIZER_RULE,
    "bound_method": BOUND_METHOD,
    "epsilon": EPSILON,
    "relative_gap_tolerance": RELATIVE_GAP_TOLERANCE,
    "box_width_tolerance": BOX_WIDTH_TOLERANCE,
    "frontier_span_tolerance": FRONTIER_SPAN_TOLERANCE,
    "max_constraint_violation": MAX_CONSTRAINT_VIOLATION,
    "split_dimensions": 2,
    "initial_split_dimensions": 2,
    "split_points": 6,
    "initial_split_points": 500,
    "initial_split_strategy": INITIAL_SPLIT_STRATEGY,
    "split_strategy": SPLIT_STRATEGY,
    "top_k_boxes": TOP_K_BOXES,
    "npoints": NPOINTS,
    "max_iterations": MAX_ITERATIONS,
    "sampling_batch_target_bytes": SAMPLING_BATCH_TARGET_BYTES,
    "log_every": LOG_EVERY,
    "log_full_variable_spans": LOG_FULL_VARIABLE_SPANS,
}

TABLE2_SERIAL_RUNS = (
    {
        "label": "Alpine02 function 6d",
        "problem_family": "alpine02",
        "case": "unconstrained",
        "dimension": 6,
        "solver_settings": {
            "optimizer_rule": OPTIMIZER_RULE,
            "bound_method": BOUND_METHOD,
            "split_dimensions": 6,
            "initial_split_dimensions": 6,
            "npoints": NPOINTS,
            "max_iterations": MAX_ITERATIONS,
            "sampling_batch_target_bytes": SAMPLING_BATCH_TARGET_BYTES,
            "log_every": LOG_EVERY,
            "log_full_variable_spans": LOG_FULL_VARIABLE_SPANS,
            "top_k_boxes": TOP_K_BOXES,
            "split_points": 1,
            "initial_split_points":4
        },
    },
    {
        "label": "Styblinski-Tang function 6d",
        "problem_family": "styblinski_tang",
        "case": "unconstrained",
        "dimension": 6,
        "solver_settings": {
            "optimizer_rule": OPTIMIZER_RULE,
            "bound_method": BOUND_METHOD,
            "split_dimensions": 6,
            "initial_split_dimensions": 6,
            "npoints": NPOINTS,
            "max_iterations": MAX_ITERATIONS,
            "sampling_batch_target_bytes": SAMPLING_BATCH_TARGET_BYTES,
            "log_every": LOG_EVERY,
            "log_full_variable_spans": LOG_FULL_VARIABLE_SPANS,
            "top_k_boxes": TOP_K_BOXES,
            "split_points": 1,
            "initial_split_points":4
        },
    },
    {
        "label": "Alpine02 function 7d",
        "problem_family": "alpine02",
        "case": "unconstrained",
        "dimension": 7,
        "solver_settings": {
            "optimizer_rule": OPTIMIZER_RULE,
            "bound_method": BOUND_METHOD,
            "split_dimensions": 6,
            "initial_split_dimensions": 6,
            "npoints": NPOINTS,
            "max_iterations": MAX_ITERATIONS,
            "sampling_batch_target_bytes": SAMPLING_BATCH_TARGET_BYTES,
            "log_every": LOG_EVERY,
            "log_full_variable_spans": LOG_FULL_VARIABLE_SPANS,
            "top_k_boxes": TOP_K_BOXES,
            "split_points": 1,
            "initial_split_points":4
        },
    },
    {
        "label": "Styblinski-Tang function 7d",
        "problem_family": "styblinski_tang",
        "case": "unconstrained",
        "dimension": 7,
        "solver_settings": {
            "optimizer_rule": OPTIMIZER_RULE,
            "bound_method": BOUND_METHOD,
            "split_dimensions": 6,
            "initial_split_dimensions": 6,
            "npoints": NPOINTS,
            "max_iterations": MAX_ITERATIONS,
            "sampling_batch_target_bytes": SAMPLING_BATCH_TARGET_BYTES,
            "log_every": LOG_EVERY,
            "log_full_variable_spans": LOG_FULL_VARIABLE_SPANS,
            "top_k_boxes": TOP_K_BOXES,
            "split_points": 1,
            "initial_split_points":4,

        },
    },
)


def configure_runtime(device: str = "auto") -> torch.device:
    """Apply deterministic runtime defaults in one place."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    if device == "auto":
        resolved = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved = device

    resolved_device = torch.device(resolved)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device {resolved!r}, but CUDA is not available."
        )
    if hasattr(torch, "set_default_device"):
        torch.set_default_device(str(resolved_device))
    return resolved_device


def _synchronize_if_needed(device: torch.device | str | None) -> None:
    if device is None:
        return
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved_device)


def _variable_names(dimension: int) -> tuple[str, ...]:
    return tuple(f"x{i}" for i in range(1, dimension + 1))


def _canonical_case(case: str) -> str:
    normalized = CASE_ALIASES.get(str(case))
    if normalized is None:
        raise ValueError(
            f"Unsupported Alpine02 case {case!r}. Expected one of {tuple(CASE_ALIASES)}."
        )
    return normalized


def _canonical_problem_family(problem_family: str) -> str:
    normalized = PROBLEM_FAMILY_ALIASES.get(str(problem_family))
    if normalized is None:
        raise ValueError(
            f"Unsupported problem family {problem_family!r}. Expected one of {tuple(PROBLEM_FAMILY_ALIASES)}."
        )
    return normalized


def _validate_dimension(dimension: int) -> int:
    if int(dimension) < 1:
        raise ValueError(f"dimension must be positive, got {dimension}.")
    return int(dimension)


def _as_variable_tuple(x, *, dimension: int):
    if isinstance(x, torch.Tensor):
        if x.ndim == 1:
            if x.numel() != dimension:
                raise ValueError(
                    f"Expected tensor with {dimension} entries, got shape {tuple(x.shape)}."
                )
        elif x.ndim == 2:
            if x.shape[0] != dimension:
                raise ValueError(
                    f"Expected tensor with leading dimension {dimension}, got shape {tuple(x.shape)}."
                )
        else:
            raise ValueError(
                f"Expected rank-1 or rank-2 tensor for Alpine02, got shape {tuple(x.shape)}."
            )
        return tuple(x[i] for i in range(dimension))

    values = tuple(x)
    if len(values) != dimension:
        raise ValueError(
            f"Expected {dimension} Alpine02 variables, got {len(values)}."
        )
    return values


def _sum_expressions(values):
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


def _sqrt_like(value):
    if isinstance(value, (torch.Tensor, IntervalTensor)):
        return torch.sqrt(value)
    return math.sqrt(float(value))


def _sin_like(value):
    if isinstance(value, (torch.Tensor, IntervalTensor)):
        return torch.sin(value)
    return math.sin(float(value))


def _cos_like(value):
    if isinstance(value, (torch.Tensor, IntervalTensor)):
        return torch.cos(value)
    return math.cos(float(value))


def _alpine_terms_from_variables(variables):
    return tuple(_sqrt_like(value) * _sin_like(value) for value in variables)


def _styblinski_tang_terms_from_variables(variables):
    return tuple(0.5 * (value**4 - 16.0 * (value**2) + 5.0 * value) for value in variables)


def make_alpine_objective(dimension: int):
    """Build the Alpine02 objective and gradient for a fixed dimension."""
    dimension = _validate_dimension(dimension)

    def alpine_objective(x):
        if isinstance(x, torch.Tensor):
            if x.ndim == 1:
                if x.numel() != dimension:
                    raise ValueError(
                        f"Expected tensor with {dimension} entries, got shape {tuple(x.shape)}."
                    )
                return torch.prod(torch.sqrt(x) * torch.sin(x))
            if x.ndim == 2:
                if x.shape[0] != dimension:
                    raise ValueError(
                        f"Expected tensor with leading dimension {dimension}, got shape {tuple(x.shape)}."
                    )
                return torch.prod(torch.sqrt(x) * torch.sin(x), dim=0)
            raise ValueError(
                f"Expected rank-1 or rank-2 tensor for Alpine02, got shape {tuple(x.shape)}."
            )

        variables = _as_variable_tuple(x, dimension=dimension)
        terms = _alpine_terms_from_variables(variables)
        value = terms[0]
        for term in terms[1:]:
            value = value * term
        return value

    def alpine_objective_gradient_raw(*x):
        variables = _as_variable_tuple(x, dimension=dimension)
        terms = _alpine_terms_from_variables(variables)
        grads = []
        for idx, value in enumerate(variables):
            sqrt_value = _sqrt_like(value)
            grad_factor = (
                0.5 * _sin_like(value) / sqrt_value
                + sqrt_value * _cos_like(value)
            )
            product_terms = [grad_factor]
            for term_idx, term in enumerate(terms):
                if term_idx == idx:
                    continue
                product_terms.append(term)
            grad_value = product_terms[0]
            for term in product_terms[1:]:
                grad_value = grad_value * term
            grads.append(grad_value)
        return tuple(grads)

    def alpine_objective_gradient(*x):
        if len(x) == 1 and isinstance(x[0], torch.Tensor):
            tensor = x[0]
            if tensor.ndim == 1:
                if tensor.numel() != dimension:
                    raise ValueError(
                        f"Expected tensor with {dimension} entries, got shape {tuple(tensor.shape)}."
                    )
            elif tensor.ndim == 2:
                if tensor.shape[0] != dimension:
                    raise ValueError(
                        f"Expected tensor with leading dimension {dimension}, got shape {tuple(tensor.shape)}."
                    )
            else:
                raise ValueError(
                    f"Expected rank-1 or rank-2 tensor for Alpine02 gradient, got shape {tuple(tensor.shape)}."
                )
            terms = torch.sqrt(tensor) * torch.sin(tensor)
            grads = []
            for idx in range(dimension):
                sqrt_value = torch.sqrt(tensor[idx])
                grad_factor = 0.5 * torch.sin(tensor[idx]) / sqrt_value + sqrt_value * torch.cos(tensor[idx])
                if dimension == 1:
                    grads.append(grad_factor)
                    continue
                other_indices = [term_idx for term_idx in range(dimension) if term_idx != idx]
                grads.append(grad_factor * torch.prod(terms[other_indices], dim=0))
            return torch.stack(grads, dim=0)

        return stack_symbolic_outputs(
            alpine_objective_gradient_raw(*x),
            x,
        )

    alpine_objective_gradient.raw_eval = alpine_objective_gradient_raw
    alpine_objective_gradient.pruning_backend = "interval_first"
    return alpine_objective, alpine_objective_gradient


def make_styblinski_tang_objective(dimension: int):
    """Build the Styblinski-Tang objective and gradient for a fixed dimension."""
    dimension = _validate_dimension(dimension)

    def styblinski_tang_objective(x):
        if isinstance(x, torch.Tensor):
            if x.ndim == 1:
                if x.numel() != dimension:
                    raise ValueError(
                        f"Expected tensor with {dimension} entries, got shape {tuple(x.shape)}."
                    )
                return torch.sum(0.5 * (x**4 - 16.0 * (x**2) + 5.0 * x))
            if x.ndim == 2:
                if x.shape[0] != dimension:
                    raise ValueError(
                        f"Expected tensor with leading dimension {dimension}, got shape {tuple(x.shape)}."
                    )
                return torch.sum(0.5 * (x**4 - 16.0 * (x**2) + 5.0 * x), dim=0)
            raise ValueError(
                f"Expected rank-1 or rank-2 tensor for Styblinski-Tang, got shape {tuple(x.shape)}."
            )

        variables = _as_variable_tuple(x, dimension=dimension)
        return _sum_expressions(_styblinski_tang_terms_from_variables(variables))

    def styblinski_tang_gradient_raw(*x):
        variables = _as_variable_tuple(x, dimension=dimension)
        return tuple(2.0 * (value**3) - 16.0 * value + 2.5 for value in variables)

    def styblinski_tang_gradient(*x):
        if len(x) == 1 and isinstance(x[0], torch.Tensor):
            tensor = x[0]
            if tensor.ndim == 1:
                if tensor.numel() != dimension:
                    raise ValueError(
                        f"Expected tensor with {dimension} entries, got shape {tuple(tensor.shape)}."
                    )
            elif tensor.ndim == 2:
                if tensor.shape[0] != dimension:
                    raise ValueError(
                        f"Expected tensor with leading dimension {dimension}, got shape {tuple(tensor.shape)}."
                    )
            else:
                raise ValueError(
                    f"Expected rank-1 or rank-2 tensor for Styblinski-Tang gradient, got shape {tuple(tensor.shape)}."
                )
            return 2.0 * (tensor**3) - 16.0 * tensor + 2.5

        return stack_symbolic_outputs(
            styblinski_tang_gradient_raw(*x),
            x,
        )

    styblinski_tang_gradient.raw_eval = styblinski_tang_gradient_raw
    styblinski_tang_gradient.pruning_backend = "interval_first"
    return styblinski_tang_objective, styblinski_tang_gradient


def make_styblinski_tang_objective(dimension: int):
    """Build the Styblinski-Tang objective and gradient for a fixed dimension."""
    dimension = _validate_dimension(dimension)

    def styblinski_tang_objective(x):
        if isinstance(x, torch.Tensor):
            if x.ndim == 1:
                if x.numel() != dimension:
                    raise ValueError(
                        f"Expected tensor with {dimension} entries, got shape {tuple(x.shape)}."
                    )
                return 0.5 * torch.sum(x ** 4 - 16.0 * x ** 2 + 5.0 * x)
            if x.ndim == 2:
                if x.shape[0] != dimension:
                    raise ValueError(
                        f"Expected tensor with leading dimension {dimension}, got shape {tuple(x.shape)}."
                    )
                return 0.5 * torch.sum(x ** 4 - 16.0 * x ** 2 + 5.0 * x, dim=0)
            raise ValueError(
                f"Expected rank-1 or rank-2 tensor for Styblinski-Tang, got shape {tuple(x.shape)}."
            )

        variables = _as_variable_tuple(x, dimension=dimension)
        terms = tuple(0.5 * (value ** 4 - 16.0 * value ** 2 + 5.0 * value) for value in variables)
        return _sum_expressions(terms)

    def styblinski_tang_gradient_raw(*x):
        variables = _as_variable_tuple(x, dimension=dimension)
        return tuple(2.0 * value ** 3 - 16.0 * value + 2.5 for value in variables)

    def styblinski_tang_gradient(*x):
        if len(x) == 1 and isinstance(x[0], torch.Tensor):
            tensor = x[0]
            if tensor.ndim == 1:
                if tensor.numel() != dimension:
                    raise ValueError(
                        f"Expected tensor with {dimension} entries, got shape {tuple(tensor.shape)}."
                    )
                return 2.0 * tensor ** 3 - 16.0 * tensor + 2.5
            if tensor.ndim == 2:
                if tensor.shape[0] != dimension:
                    raise ValueError(
                        f"Expected tensor with leading dimension {dimension}, got shape {tuple(tensor.shape)}."
                    )
                return 2.0 * tensor ** 3 - 16.0 * tensor + 2.5
            raise ValueError(
                f"Expected rank-1 or rank-2 tensor for Styblinski-Tang gradient, got shape {tuple(tensor.shape)}."
            )
        return stack_symbolic_outputs(styblinski_tang_gradient_raw(*x), x)

    styblinski_tang_gradient.raw_eval = styblinski_tang_gradient_raw
    styblinski_tang_gradient.pruning_backend = "interval_first"
    return styblinski_tang_objective, styblinski_tang_gradient


def _nonlinear_ball_expression(variables):
    return _sum_expressions(tuple((value - 6.0) ** 2 for value in variables))


def _linear_sum_expression(variables):
    return _sum_expressions(tuple(variables))


def _constraint_values(case: str, variables, objective_fn):
    case = _canonical_case(case)
    dimension = len(variables)
    linear_threshold = 6.0 * dimension
    objective_threshold = 2.0 * dimension
    nonlinear_ball = _nonlinear_ball_expression(variables)
    linear_sum = _linear_sum_expression(variables)
    alpine_value = objective_fn(variables)

    if case == "nonlinear_inequality":
        return (nonlinear_ball - 4.0,)
    if case == "nonlinear_equality":
        return (nonlinear_ball - 4.0, 4.0 - nonlinear_ball)
    if case == "linear_inequality":
        return (linear_threshold - linear_sum,)
    if case == "linear_equality":
        return (linear_sum - linear_threshold, linear_threshold - linear_sum)
    if case == "objective_floor":
        return (objective_threshold - alpine_value,)
    if case == "combined_inequalities":
        return (
            nonlinear_ball - 4.0,
            linear_threshold - linear_sum,
            objective_threshold - alpine_value,
        )
    if case == "unconstrained":
        return ()
    raise ValueError(f"Unsupported Alpine02 case {case!r}.")


def make_alpine_constraints(case: str, dimension: int, objective_fn):
    """Build the paper's constraint cases for a fixed dimension."""
    case = _canonical_case(case)
    if case == "unconstrained":
        return None, None

    num_constraints = {
        "nonlinear_inequality": 1,
        "nonlinear_equality": 2,
        "linear_inequality": 1,
        "linear_equality": 2,
        "objective_floor": 1,
        "combined_inequalities": 3,
    }[case]

    def alpine_constraints(x):
        variables = _as_variable_tuple(x, dimension=dimension)
        values = _constraint_values(case, variables, objective_fn)
        return stack_symbolic_outputs(values, variables)

    dependency_map = {
        idx: list(range(num_constraints))
        for idx in range(dimension)
    }
    dependency_mask = build_constraint_dependency_mask(
        dependency_map,
        dim=dimension,
        num_constraints=num_constraints,
    )
    return alpine_constraints, dependency_mask


def _domain_bounds_for_case(case: str) -> tuple[float, float]:
    case = _canonical_case(case)
    if case == "nonlinear_equality":
        return EQUALITY_LOWER_BOUND, EQUALITY_UPPER_BOUND
    if case == "combined_inequalities":
        return EQUALITY_LOWER_BOUND, EQUALITY_UPPER_BOUND
    return STANDARD_LOWER_BOUND, STANDARD_UPPER_BOUND


def _reference_point_for_case(
    *,
    case: str,
    dimension: int,
    constraints,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> torch.Tensor | None:
    case = _canonical_case(case)
    if case == "unconstrained":
        candidate = torch.full((dimension,), 7.0, dtype=dtype, device=device)
    elif case == "nonlinear_inequality":
        candidate = torch.full((dimension,), 6.0, dtype=dtype, device=device)
    elif case == "nonlinear_equality":
        candidate = torch.full((dimension,), 6.0, dtype=dtype, device=device)
        candidate[0] = 8.0
    elif case == "linear_inequality":
        candidate = torch.full((dimension,), 6.0, dtype=dtype, device=device)
    elif case == "linear_equality":
        candidate = torch.full((dimension,), 6.0, dtype=dtype, device=device)
    elif case == "objective_floor":
        candidate = torch.full((dimension,), 8.0, dtype=dtype, device=device)
    elif case == "combined_inequalities":
        if dimension != 2:
            return None
        candidate = torch.tensor((7.4, 7.4), dtype=dtype, device=device)
    else:
        return None

    if constraints is None:
        return candidate

    values = constraints(candidate)
    if values is None:
        return candidate

    if torch.max(values).item() <= 100.0 * torch.finfo(candidate.dtype).eps:
        return candidate
    return None


def _resolve_build_arguments(
    *,
    problem_family: str | None,
    case: str | None,
    dimension: int | None,
    constraint_case: str | None,
    num_variables: int | None,
) -> tuple[str, str, int]:
    resolved_problem_family = DEFAULT_PROBLEM_FAMILY if problem_family is None else problem_family
    resolved_case = constraint_case if constraint_case is not None else case
    if resolved_case is None:
        resolved_case = DEFAULT_CASE
    resolved_dimension = num_variables if num_variables is not None else dimension
    if resolved_dimension is None:
        resolved_dimension = DEFAULT_DIMENSION
    canonical_problem_family = _canonical_problem_family(resolved_problem_family)
    if canonical_problem_family != "alpine02":
        resolved_case = "unconstrained"
    return canonical_problem_family, _canonical_case(resolved_case), _validate_dimension(resolved_dimension)


def _identity_reconstruct_full_point(point: torch.Tensor) -> torch.Tensor:
    return point


def _stack_full_state(values, *, like: torch.Tensor | None = None):
    if isinstance(values, torch.Tensor):
        return values
    if len(values) == 0:
        if like is None:
            return torch.empty((0,), dtype=torch.get_default_dtype())
        shape = (0,) if like.ndim == 1 else (0, like.shape[1])
        return torch.empty(shape, dtype=like.dtype, device=like.device)
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.stack(values, dim=0)
    if like is None:
        return torch.tensor(values, dtype=torch.get_default_dtype())
    return torch.as_tensor(values, dtype=like.dtype, device=like.device)


def _reconstruct_linear_equality_state(x, *, dimension: int):
    reduced = _as_variable_tuple(x, dimension=dimension - 1)
    dependent = 6.0 * dimension - _sum_expressions(reduced)
    return reduced + (dependent,)


def linear_equality_reconstruct_full_point(point: torch.Tensor, *, dimension: int) -> torch.Tensor:
    if point.ndim != 1 or point.numel() != (dimension - 1):
        raise ValueError(
            f"Expected reduced point of shape ({dimension - 1},), got {tuple(point.shape)}."
        )
    return _stack_full_state(
        _reconstruct_linear_equality_state(tuple(point), dimension=dimension),
        like=point,
    )


def _nonlinear_equality_radicand(reduced_variables):
    return 4.0 - _sum_expressions(tuple((value - 6.0) ** 2 for value in reduced_variables))


def _reconstruct_nonlinear_equality_state(x, *, dimension: int, branch: int):
    reduced = _as_variable_tuple(x, dimension=dimension - 1)
    radicand = _nonlinear_equality_radicand(reduced)
    dependent = 6.0 + float(branch) * _sqrt_like(radicand)
    return reduced + (dependent,)


def nonlinear_equality_reconstruct_full_point(
    point: torch.Tensor,
    *,
    dimension: int,
    branch: int,
) -> torch.Tensor:
    if point.ndim != 1 or point.numel() != (dimension - 1):
        raise ValueError(
            f"Expected reduced point of shape ({dimension - 1},), got {tuple(point.shape)}."
        )
    return _stack_full_state(
        _reconstruct_nonlinear_equality_state(tuple(point), dimension=dimension, branch=branch),
        like=point,
    )


def _equality_reduced_problem(
    *,
    case: str,
    dimension: int,
    dtype: torch.dtype,
    device: torch.device | str | None,
    equality_branch: int | None,
):
    full_objective, _full_gradient = make_alpine_objective(dimension)
    full_variable_names = _variable_names(dimension)
    reduced_variable_names = _variable_names(dimension - 1)

    if case == "linear_equality":
        reconstruct_state = lambda x: _reconstruct_linear_equality_state(x, dimension=dimension)
        reconstruct_point = lambda point: linear_equality_reconstruct_full_point(point, dimension=dimension)

        def reduced_constraints(x):
            if dimension <= 2:
                return None
            full_state = reconstruct_state(x)
            dependent = full_state[-1]
            values = (dependent - STANDARD_UPPER_BOUND, STANDARD_LOWER_BOUND - dependent)
            return stack_symbolic_outputs(values, x)

        num_constraints = 0 if dimension <= 2 else 2
    else:
        branch = 1 if equality_branch is None else int(equality_branch)
        if branch not in (-1, 1):
            raise ValueError(
                f"nonlinear equality branch must be -1 or 1, got {equality_branch}."
            )
        reconstruct_state = lambda x: _reconstruct_nonlinear_equality_state(
            x,
            dimension=dimension,
            branch=branch,
        )
        reconstruct_point = lambda point: nonlinear_equality_reconstruct_full_point(
            point,
            dimension=dimension,
            branch=branch,
        )

        def reduced_constraints(x):
            if dimension <= 2:
                return None
            reduced = _as_variable_tuple(x, dimension=dimension - 1)
            values = (_sum_expressions(tuple((value - 6.0) ** 2 for value in reduced)) - 4.0,)
            return stack_symbolic_outputs(values, x)

        num_constraints = 0 if dimension <= 2 else 1

    lower = torch.full((dimension - 1,), _domain_bounds_for_case(case)[0], dtype=dtype, device=device)
    upper = torch.full((dimension - 1,), _domain_bounds_for_case(case)[1], dtype=dtype, device=device)
    domain = IntervalTensor(lower, upper)

    def reduced_objective(x):
        return full_objective(reconstruct_state(x))

    dependency_mask = None
    constraints = None
    if num_constraints > 0:
        constraints = reduced_constraints
        dependency_map = {
            idx: list(range(num_constraints))
            for idx in range(dimension - 1)
        }
        dependency_mask = build_constraint_dependency_mask(
            dependency_map,
            dim=dimension - 1,
            num_constraints=num_constraints,
            device=lower.device,
        )

    def full_constraints(x):
        full_state = _as_variable_tuple(x, dimension=dimension)
        return stack_symbolic_outputs(
            _constraint_values(case, full_state, full_objective),
            full_state,
        )

    return {
        "domain": domain,
        "interval_cost": reduced_objective,
        "objective_gradient": None,
        "constraints": constraints,
        "constraint_dependency_mask": dependency_mask,
        "variable_names": reduced_variable_names,
        "full_variable_names": full_variable_names,
        "reconstruct_full_point": reconstruct_point,
        "full_constraints": full_constraints,
        "equality_eliminated": True,
        "equality_branch": equality_branch if case == "linear_equality" else branch,
    }


def build_problem_setup(
    *,
    problem_family: str | None = None,
    case: str | None = None,
    dimension: int | None = None,
    constraint_case: str | None = None,
    num_variables: int | None = None,
    equality_branch: int | None = None,
    device: torch.device | str | None = None,
):
    problem_family, case, dimension = _resolve_build_arguments(
        problem_family=problem_family,
        case=case,
        dimension=dimension,
        constraint_case=constraint_case,
        num_variables=num_variables,
    )

    dtype = torch.get_default_dtype()
    if problem_family == "styblinski_tang":
        lower = torch.full(
            (dimension,),
            STYBLINSKI_TANG_LOWER_BOUND,
            dtype=dtype,
            device=device,
        )
        upper = torch.full(
            (dimension,),
            STYBLINSKI_TANG_UPPER_BOUND,
            dtype=dtype,
            device=device,
        )
        domain = IntervalTensor(lower, upper)
        objective_fn, objective_gradient = make_styblinski_tang_objective(dimension)
        reference_point = torch.full(
            (dimension,),
            STYBLINSKI_TANG_MINIMIZER,
            dtype=dtype,
            device=device,
        )
        return {
            "paper_title": PAPER_TITLE,
            "paper_constraint_section": PAPER_TABLE2_SECTION,
            "problem_family": problem_family,
            "problem_label": PROBLEM_FAMILY_LABELS[problem_family],
            "case": "unconstrained",
            "constraint_case": "unconstrained",
            "case_description": "Unconstrained Styblinski-Tang on [-5, 5]^d.",
            "dimension": dimension,
            "num_variables": dimension,
            "solver_dimension": dimension,
            "variable_names": _variable_names(dimension),
            "full_variable_names": _variable_names(dimension),
            "domain": domain,
            "interval_cost": objective_fn,
            "objective_gradient": objective_gradient,
            "constraints": None,
            "constraint_dependency_mask": None,
            "full_constraints": None,
            "integer_indices": (),
            "reference_point": reference_point,
            "reference_full_point": reference_point,
            "reconstruct_full_point": _identity_reconstruct_full_point,
            "equality_eliminated": False,
            "equality_branch": None,
            "known_objective": STYBLINSKI_TANG_MINIMUM_PER_DIMENSION * dimension,
        }

    objective_fn, objective_gradient = make_alpine_objective(dimension)

    if case in EQUALITY_CASES and dimension >= 2:
        reduced_problem = _equality_reduced_problem(
            case=case,
            dimension=dimension,
            dtype=dtype,
            device=device,
            equality_branch=equality_branch,
        )
        domain = reduced_problem["domain"]
        constraints = reduced_problem["constraints"]
        dependency_mask = reduced_problem["constraint_dependency_mask"]
        reference_point = _reference_point_for_case(
            case=case,
            dimension=dimension,
            constraints=reduced_problem["full_constraints"],
            dtype=dtype,
            device=device,
        )
        reduced_reference_point = None
        if reference_point is not None:
            reduced_reference_point = reference_point[:-1].clone()
        return {
            "paper_title": PAPER_TITLE,
            "paper_constraint_section": PAPER_CONSTRAINT_SECTION,
            "problem_family": problem_family,
            "problem_label": PROBLEM_FAMILY_LABELS[problem_family],
            "case": case,
            "constraint_case": case,
            "case_description": CASE_DESCRIPTIONS[case],
            "dimension": dimension,
            "num_variables": dimension,
            "solver_dimension": dimension - 1,
            "variable_names": reduced_problem["variable_names"],
            "full_variable_names": reduced_problem["full_variable_names"],
            "domain": domain,
            "interval_cost": reduced_problem["interval_cost"],
            "objective_gradient": reduced_problem["objective_gradient"],
            "constraints": constraints,
            "constraint_dependency_mask": dependency_mask,
            "full_constraints": reduced_problem["full_constraints"],
            "integer_indices": (),
            "reference_point": reduced_reference_point,
            "reference_full_point": reference_point,
            "reconstruct_full_point": reduced_problem["reconstruct_full_point"],
            "equality_eliminated": True,
            "equality_branch": reduced_problem["equality_branch"],
        }

    lower_bound, upper_bound = _domain_bounds_for_case(case)
    lower = torch.full((dimension,), lower_bound, dtype=dtype, device=device)
    upper = torch.full((dimension,), upper_bound, dtype=dtype, device=device)
    domain = IntervalTensor(lower, upper)

    constraints, dependency_mask = make_alpine_constraints(case, dimension, objective_fn)
    if dependency_mask is not None:
        dependency_mask = dependency_mask.to(device=domain.lower.device)

    reference_point = _reference_point_for_case(
        case=case,
        dimension=dimension,
        constraints=constraints,
        dtype=dtype,
        device=device,
    )

    return {
        "paper_title": PAPER_TITLE,
        "paper_constraint_section": PAPER_CONSTRAINT_SECTION,
        "problem_family": problem_family,
        "problem_label": PROBLEM_FAMILY_LABELS[problem_family],
        "case": case,
        "constraint_case": case,
        "case_description": CASE_DESCRIPTIONS[case],
        "dimension": dimension,
        "num_variables": dimension,
        "solver_dimension": dimension,
        "variable_names": _variable_names(dimension),
        "full_variable_names": _variable_names(dimension),
        "domain": domain,
        "interval_cost": objective_fn,
        "objective_gradient": objective_gradient,
        "constraints": constraints,
        "constraint_dependency_mask": dependency_mask,
        "full_constraints": constraints,
        "integer_indices": (),
        "reference_point": reference_point,
        "reference_full_point": reference_point,
        "reconstruct_full_point": _identity_reconstruct_full_point,
        "equality_eliminated": False,
        "equality_branch": None,
    }


def _evaluate_constraints_at_point(problem: dict[str, object], point):
    if point is None or isinstance(point, int):
        return None
    full_constraints = problem.get("full_constraints")
    if full_constraints is None:
        return None
    full_point = problem.get("reconstruct_full_point", _identity_reconstruct_full_point)(point)
    return full_constraints(full_point)


def solve_alpine(
    *,
    problem_family: str | None = None,
    case: str | None = None,
    dimension: int | None = None,
    constraint_case: str | None = None,
    num_variables: int | None = None,
    equality_branch: int | None = None,
    optimizer_rule: str = OPTIMIZER_RULE,
    epsilon: float = EPSILON,
    relative_gap_tolerance: float = RELATIVE_GAP_TOLERANCE,
    box_width_tolerance: float = BOX_WIDTH_TOLERANCE,
    frontier_span_tolerance: float = FRONTIER_SPAN_TOLERANCE,
    max_constraint_violation: float = MAX_CONSTRAINT_VIOLATION,
    bound_method: str = BOUND_METHOD,
    split_dimensions: int | None = None,
    initial_split_dimensions: int | None = None,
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
    problem_family, case, dimension = _resolve_build_arguments(
        problem_family=problem_family,
        case=case,
        dimension=dimension,
        constraint_case=constraint_case,
        num_variables=num_variables,
    )
    if (
        problem_family == "alpine02"
        and case == "nonlinear_equality"
        and dimension >= 2
        and equality_branch is None
    ):
        branch_results = []
        for branch in (-1, 1):
            branch_results.append(
                solve_alpine(
                    problem_family=problem_family,
                    case=case,
                    dimension=dimension,
                    optimizer_rule=optimizer_rule,
                    epsilon=epsilon,
                    relative_gap_tolerance=relative_gap_tolerance,
                    box_width_tolerance=box_width_tolerance,
                    frontier_span_tolerance=frontier_span_tolerance,
                    max_constraint_violation=max_constraint_violation,
                    bound_method=bound_method,
                    split_points=split_points,
                    initial_split_points=initial_split_points,
                    initial_split_strategy=initial_split_strategy,
                    split_strategy=split_strategy,
                    top_k_boxes=top_k_boxes,
                    npoints=npoints,
                    max_iterations=max_iterations,
                    sampling_batch_target_bytes=sampling_batch_target_bytes,
                    log_every=log_every,
                    log_full_variable_spans=log_full_variable_spans,
                    device=device,
                    return_lower_bound=return_lower_bound,
                    return_info=return_info,
                    equality_branch=branch,
                )
            )
        best_result = None
        best_value = None
        for candidate in branch_results:
            point = candidate[0]
            value = candidate[1]
            if isinstance(point, int):
                continue
            candidate_value = float(value.item())
            if best_value is None or candidate_value < best_value:
                best_value = candidate_value
                best_result = candidate
        if best_result is not None:
            return best_result
        return branch_results[0]

    problem = build_problem_setup(
        problem_family=problem_family,
        case=case,
        dimension=dimension,
        equality_branch=equality_branch,
        device=device,
    )
    resolved_sampling_batch_target_bytes = (
        None
        if sampling_batch_target_bytes is None or int(sampling_batch_target_bytes) <= 0
        else int(sampling_batch_target_bytes)
    )
    resolved_split_dimensions = (
        min(max(problem["solver_dimension"], 1), 5)
        if split_dimensions is None
        else int(split_dimensions)
    )
    resolved_initial_split_dimensions = (
        problem["solver_dimension"]
        if initial_split_dimensions is None
        else int(initial_split_dimensions)
    )

    solve_device = problem["domain"].lower.device
    _synchronize_if_needed(solve_device)
    start_time = time.perf_counter()
    result = optimize(
        problem["domain"],
        problem["interval_cost"],
        problem["constraints"],
        integer_indices=problem["integer_indices"],
        optimizer_rule=optimizer_rule,
        grad_fn=problem["objective_gradient"],
        constraint_dependency_mask=problem["constraint_dependency_mask"],
        epsilon=epsilon,
        relative_gap_tolerance=relative_gap_tolerance,
        box_width_tolerance=box_width_tolerance,
        frontier_span_tolerance=frontier_span_tolerance,
        max_constraint_violation=max_constraint_violation,
        bound_method=bound_method,
        split_dimensions=resolved_split_dimensions,
        split_points=split_points,
        initial_split_dimensions=resolved_initial_split_dimensions,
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
        info["returned_point_constraints"] = _evaluate_constraints_at_point(problem, point)
        info["optimization_time_seconds"] = optimization_time_seconds
        info["num_variables"] = problem["dimension"]
        info["constraint_case"] = problem["case"]
        info["problem_family"] = problem["problem_family"]
        info["solver_dimension"] = problem["solver_dimension"]
        info["equality_eliminated"] = problem["equality_eliminated"]
        info["equality_branch"] = problem["equality_branch"]
        return point, value, lower_bound, info

    point, value, info = result
    info = {} if info is None else dict(info)
    info["returned_point_constraints"] = _evaluate_constraints_at_point(problem, point)
    info["optimization_time_seconds"] = optimization_time_seconds
    info["num_variables"] = problem["dimension"]
    info["constraint_case"] = problem["case"]
    info["problem_family"] = problem["problem_family"]
    info["solver_dimension"] = problem["solver_dimension"]
    info["equality_eliminated"] = problem["equality_eliminated"]
    info["equality_branch"] = problem["equality_branch"]
    return point, value, info


def parse_args():
    """Parse runtime configuration for the benchmark entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--suite",
        choices=("single", "current_examples", "table2", "all_serial"),
        default="single",
    )
    parser.add_argument(
        "--problem-family",
        choices=tuple(PROBLEM_FAMILY_ALIASES),
        default=DEFAULT_PROBLEM_FAMILY,
    )
    parser.add_argument(
        "--case",
        choices=CASE_ORDER + ("all",),
        default=DEFAULT_CASE,
    )
    parser.add_argument("--dimension", type=int, default=DEFAULT_DIMENSION)
    parser.add_argument(
        "--optimizer-rule",
        choices=("points", "newton"),
        default=OPTIMIZER_RULE,
    )
    parser.add_argument(
        "--bound-method",
        choices=("interval", "mccormick"),
        default=BOUND_METHOD,
    )
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--npoints", type=int, default=NPOINTS)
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


def _format_named_point(variable_names: tuple[str, ...], point: torch.Tensor) -> str:
    rows = []
    for name, value in zip(variable_names, point.tolist()):
        rows.append(f"  {name:>4} = {value:.15f}")
    return "\n".join(rows)


def _merge_solver_settings(
    shared_settings: dict[str, object] | None,
    per_run_settings: dict[str, object] | None,
) -> dict[str, object]:
    merged = {}
    if shared_settings is not None:
        merged.update(shared_settings)
    if per_run_settings is not None:
        merged.update(per_run_settings)
    return merged


def _single_suite_cases(problem_family: str, requested_case: str) -> tuple[str, ...]:
    canonical_problem_family = _canonical_problem_family(problem_family)
    if canonical_problem_family != "alpine02":
        return ("unconstrained",)
    if requested_case == "all":
        return CASE_ORDER
    return (_canonical_case(requested_case),)


def _run_single_spec(
    *,
    spec: dict[str, object],
    device: torch.device,
    solver_settings: dict[str, object],
) -> None:
    problem_family = _canonical_problem_family(
        str(spec.get("problem_family", DEFAULT_PROBLEM_FAMILY))
    )
    case = _canonical_case(str(spec.get("case", DEFAULT_CASE)))
    dimension = _validate_dimension(int(spec.get("dimension", DEFAULT_DIMENSION)))
    label = str(
        spec.get(
            "label",
            f"{PROBLEM_FAMILY_LABELS[problem_family]} {dimension}D {case}",
        )
    )
    problem = build_problem_setup(
        problem_family=problem_family,
        case=case,
        dimension=dimension,
        device=device,
    )
    reference_point = problem["reference_point"]

    print("benchmark run")
    print(f"  label: {label}")
    print(f"  family: {problem['problem_label']}")
    print(f"  paper: {problem['paper_title']}")
    print(f"  source section: {problem['paper_constraint_section']}")
    print(f"  case: {problem['case']}")
    print(f"  description: {problem['case_description']}")
    print(f"  dimension: {problem['dimension']}")
    print(f"  device: {device}")
    print(
        "  domain bounds: "
        f"[{problem['domain'].lower[0].item():.1f}, {problem['domain'].upper[0].item():.1f}]^{problem['solver_dimension']}"
    )
    if problem["equality_eliminated"]:
        print("  equality handling: one design variable eliminated analytically before branch-and-bound")
        print(f"  reduced solver dimension: {problem['solver_dimension']}")
    print(f"  optimizer rule: {solver_settings['optimizer_rule']}")
    print(f"  bound method: {solver_settings['bound_method']}")

    if reference_point is not None:
        reference_value = problem["interval_cost"](reference_point)
        print(f"  reference feasible objective: {reference_value.item():.15f}")
        reference_constraints = _evaluate_constraints_at_point(problem, reference_point)
        if reference_constraints is not None:
            print(
                "  max constraint value at reference point: "
                f"{torch.max(reference_constraints).item():.6e}"
            )
    else:
        print("  reference feasible point: not available for this case/dimension")

    point, value, lower_bound, info = solve_alpine(
        problem_family=problem_family,
        case=case,
        dimension=dimension,
        device=device,
        return_lower_bound=True,
        return_info=True,
        **solver_settings,
    )

    print(f"  termination reason: {info['termination_reason']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  lower bound: {lower_bound.item():.15f}")
    print(f"  optimization time (s): {info['optimization_time_seconds']:.6f}")
    if isinstance(point, int):
        print("  returned point: no feasible incumbent found")
        print(f"  incumbent objective: {value.item():.15f}")
        return

    print(f"  incumbent objective: {value.item():.15f}")
    print("  returned point:")
    print(_format_named_point(problem["variable_names"], point))
    if problem["equality_eliminated"]:
        full_point = problem["reconstruct_full_point"](point).detach().cpu()
        print("  reconstructed full point:")
        print(_format_named_point(problem["full_variable_names"], full_point))
    returned_constraints = info.get("returned_point_constraints")
    if returned_constraints is not None:
        print(f"  constraint values at returned point: {returned_constraints}")
        print(
            "  max constraint value at returned point: "
            f"{torch.max(returned_constraints).item():.6e}"
        )


def _run_serial_specs(
    *,
    title: str,
    specs,
    shared_solver_settings: dict[str, object] | None,
    device: torch.device,
) -> None:
    print(title)
    for idx, spec in enumerate(specs):
        if idx > 0:
            print()
        per_run_settings = spec.get("solver_settings")
        solver_settings = _merge_solver_settings(
            shared_solver_settings,
            per_run_settings if isinstance(per_run_settings, dict) else None,
        )
        _run_single_spec(
            spec=spec,
            device=device,
            solver_settings=solver_settings,
        )


def main():
    """Run one benchmark or one of the serial benchmark suites."""
    args = parse_args()
    device = configure_runtime(args.device)
    cli_solver_settings = {
        "optimizer_rule": args.optimizer_rule,
        "bound_method": args.bound_method,
        "max_iterations": args.max_iterations,
        "npoints": args.npoints,
        "sampling_batch_target_bytes": args.sampling_batch_target_bytes,
        "log_every": args.log_every,
        "log_full_variable_spans": args.log_full_variable_spans,
    }

    if args.suite == "single":
        problem_family = _canonical_problem_family(args.problem_family)
        cases = _single_suite_cases(problem_family, args.case)
        for idx, case in enumerate(cases):
            if idx > 0:
                print()
            _run_single_spec(
                spec={
                    "label": f"{PROBLEM_FAMILY_LABELS[problem_family]} {args.dimension}D {case}",
                    "problem_family": problem_family,
                    "case": case,
                    "dimension": args.dimension,
                },
                device=device,
                solver_settings=cli_solver_settings,
            )
        return

    if args.suite in {"current_examples", "all_serial"}:
        _run_serial_specs(
            title="Current 2D Alpine examples",
            specs=ALPINE02_2D_SERIAL_RUNS,
            shared_solver_settings=ALPINE02_2D_SHARED_SOLVER_SETTINGS,
            device=device,
        )

    if args.suite == "all_serial":
        print()

    if args.suite in {"table2", "all_serial"}:
        _run_serial_specs(
            title="Table 2 unconstrained problems",
            specs=TABLE2_SERIAL_RUNS,
            shared_solver_settings=None,
            device=device,
        )


if __name__ == "__main__":
    main()
