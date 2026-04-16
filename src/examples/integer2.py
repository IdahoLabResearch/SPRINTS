"""High-dimensional pure-integer benchmark with wider variable bounds."""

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

BENCHMARK_NAME = "integer2"
BENCHMARK_SOURCE = "Synthetic pure-integer benchmark with uniform wide bounds"
NUM_VARIABLES = 20
VARIABLE_NAMES = tuple(f"x{i}" for i in range(1, NUM_VARIABLES + 1))
INTEGER_INDICES = tuple(range(NUM_VARIABLES))

LOWER_BOUNDS = tuple(0 for _ in range(NUM_VARIABLES))
UPPER_BOUNDS = tuple(10 for _ in range(NUM_VARIABLES))
TARGET_POINT = tuple(
    min(upper, 1 + ((idx * 5 + 2) % max(2, upper)))
    for idx, upper in enumerate(UPPER_BOUNDS)
)
QUADRATIC_WEIGHTS = tuple(
    1.0 + 0.15 * ((idx * 11 + 1) % 9)
    for idx in range(NUM_VARIABLES)
)
QUARTIC_WEIGHTS = tuple(
    0.015 + 0.01 * ((idx * 13 + 4) % 7)
    for idx in range(NUM_VARIABLES)
)
PAIR_WEIGHTS = tuple(
    0.08 + 0.03 * ((idx * 17 + 5) % 5)
    for idx in range(NUM_VARIABLES - 1)
)
PAIR_SHIFTS = tuple(
    0.20 + 0.05 * ((idx * 19 + 3) % 4)
    for idx in range(NUM_VARIABLES - 1)
)
BLOCK_SIZE = 8
BLOCK_COUNT = NUM_VARIABLES // BLOCK_SIZE
BLOCK_TARGET_SUMS = tuple(
    sum(TARGET_POINT[block_idx * BLOCK_SIZE:(block_idx + 1) * BLOCK_SIZE])
    for block_idx in range(BLOCK_COUNT)
)
EVEN_TARGET_SUM = sum(TARGET_POINT[0::2])
ODD_TARGET_SUM = sum(TARGET_POINT[1::2])
FIRST_HALF_TARGET_SUM = sum(TARGET_POINT[: NUM_VARIABLES // 2])
SECOND_HALF_TARGET_SUM = sum(TARGET_POINT[NUM_VARIABLES // 2 :])
KNOWN_GLOBAL_OBJECTIVE = 0.0
KNOWN_GLOBAL_SOLUTION = TARGET_POINT

EPSILON = 1e-3
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "affine"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = 1e-8
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 17
SPLIT_DIMENSIONS = 3
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 9000
NPOINTS = 1000
MAX_ITERATIONS = 50000
SAMPLING_BATCH_TARGET_BYTES = 100000000000000000000000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False

_OBJECTIVE_CACHE: dict[tuple[torch.dtype, str], tuple[torch.Tensor, ...]] = {}
_CONSTRAINT_CACHE: dict[tuple[torch.dtype, str], tuple[torch.Tensor, torch.Tensor]] = {}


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


def _objective_tensors(*, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Return cached objective coefficient tensors."""
    cache_key = (dtype, str(torch.device(device)))
    cached = _OBJECTIVE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    target = _as_problem_tensor(TARGET_POINT, dtype=dtype, device=device)
    quadratic = _as_problem_tensor(QUADRATIC_WEIGHTS, dtype=dtype, device=device)
    quartic = _as_problem_tensor(QUARTIC_WEIGHTS, dtype=dtype, device=device)
    pair_weights = _as_problem_tensor(PAIR_WEIGHTS, dtype=dtype, device=device)
    pair_shifts = _as_problem_tensor(PAIR_SHIFTS, dtype=dtype, device=device)
    _OBJECTIVE_CACHE[cache_key] = (
        target,
        quadratic,
        quartic,
        pair_weights,
        pair_shifts,
    )
    return _OBJECTIVE_CACHE[cache_key]


def _constraint_tensors(*, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached affine constraint tensors `(A, b)` for `A x + b <= 0`."""
    cache_key = (dtype, str(torch.device(device)))
    cached = _CONSTRAINT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    rows: list[torch.Tensor] = []
    rhs: list[float] = []

    for block_idx, target_sum in enumerate(BLOCK_TARGET_SUMS):
        row = torch.zeros(NUM_VARIABLES, dtype=dtype, device=device)
        start = block_idx * BLOCK_SIZE
        stop = start + BLOCK_SIZE
        row[start:stop] = 1.0
        rows.append(row)
        rhs.append(float(target_sum))
        rows.append(-row)
        rhs.append(float(-target_sum))

    parity_row = torch.zeros(NUM_VARIABLES, dtype=dtype, device=device)
    parity_row[0::2] = 1.0
    rows.append(parity_row)
    rhs.append(float(EVEN_TARGET_SUM))
    rows.append(-parity_row)
    rhs.append(float(-EVEN_TARGET_SUM))

    odd_row = torch.zeros(NUM_VARIABLES, dtype=dtype, device=device)
    odd_row[1::2] = 1.0
    rows.append(odd_row)
    rhs.append(float(ODD_TARGET_SUM))
    rows.append(-odd_row)
    rhs.append(float(-ODD_TARGET_SUM))

    half_row = torch.zeros(NUM_VARIABLES, dtype=dtype, device=device)
    half_row[: NUM_VARIABLES // 2] = 1.0
    rows.append(half_row)
    rhs.append(float(FIRST_HALF_TARGET_SUM))
    rows.append(-half_row)
    rhs.append(float(-FIRST_HALF_TARGET_SUM))

    tail_row = torch.zeros(NUM_VARIABLES, dtype=dtype, device=device)
    tail_row[NUM_VARIABLES // 2 :] = 1.0
    rows.append(tail_row)
    rhs.append(float(SECOND_HALF_TARGET_SUM))
    rows.append(-tail_row)
    rhs.append(float(-SECOND_HALF_TARGET_SUM))

    affine_a = torch.stack(rows, dim=0)
    affine_b = -_as_problem_tensor(rhs, dtype=dtype, device=device)
    _CONSTRAINT_CACHE[cache_key] = (affine_a, affine_b)
    return _CONSTRAINT_CACHE[cache_key]


def pure_integer_objective(x):
    """Asymmetric separable-plus-coupled objective with a known integer minimizer."""
    if isinstance(x, torch.Tensor):
        target, quadratic, quartic, pair_weights, pair_shifts = _objective_tensors(
            dtype=x.dtype,
            device=x.device,
        )
        delta = x - target.unsqueeze(-1) if x.ndim == 2 else x - target
        quadratic_term = quadratic.unsqueeze(-1) * delta.square() if x.ndim == 2 else quadratic * delta.square()
        quartic_term = quartic.unsqueeze(-1) * delta.pow(4) if x.ndim == 2 else quartic * delta.pow(4)
        pair_delta = delta[:-1] + pair_shifts.unsqueeze(-1) * delta[1:] if x.ndim == 2 else delta[:-1] + pair_shifts * delta[1:]
        pair_term = pair_weights.unsqueeze(-1) * pair_delta.square() if x.ndim == 2 else pair_weights * pair_delta.square()
        if x.ndim == 1:
            return quadratic_term.sum() + quartic_term.sum() + pair_term.sum()
        if x.ndim == 2:
            return quadratic_term.sum(dim=0) + quartic_term.sum(dim=0) + pair_term.sum(dim=0)
        raise ValueError(
            f"`pure_integer_objective` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )
    if len(x) == NUM_VARIABLES and isinstance(x[0], IntervalTensor):
        lower = torch.stack(tuple(component.lower for component in x), dim=0)
        upper = torch.stack(tuple(component.upper for component in x), dim=0)
        target, quadratic, quartic, pair_weights, pair_shifts = _objective_tensors(
            dtype=lower.dtype,
            device=lower.device,
        )
        quadratic_interval = IntervalTensor(
            quadratic.unsqueeze(1).expand_as(lower),
            quadratic.unsqueeze(1).expand_as(upper),
        )
        quartic_interval = IntervalTensor(
            quartic.unsqueeze(1).expand_as(lower),
            quartic.unsqueeze(1).expand_as(upper),
        )
        pair_weights_interval = IntervalTensor(
            pair_weights.unsqueeze(1).expand(lower.shape[0] - 1, lower.shape[1]),
            pair_weights.unsqueeze(1).expand(lower.shape[0] - 1, lower.shape[1]),
        )
        pair_shifts_interval = IntervalTensor(
            pair_shifts.unsqueeze(1).expand(lower.shape[0] - 1, lower.shape[1]),
            pair_shifts.unsqueeze(1).expand(lower.shape[0] - 1, lower.shape[1]),
        )
        delta = IntervalTensor(
            lower - target.unsqueeze(1),
            upper - target.unsqueeze(1),
        )
        quadratic_term = quadratic_interval * (delta * delta)
        quartic_term = quartic_interval * ((delta * delta) * (delta * delta))
        delta_head = IntervalTensor(delta.lower[:-1], delta.upper[:-1])
        delta_tail = IntervalTensor(delta.lower[1:], delta.upper[1:])
        pair_delta = delta_head + pair_shifts_interval * delta_tail
        pair_term = pair_weights_interval * (pair_delta * pair_delta)
        return (
            IntervalTensor(
                IntervalTensor._down(quadratic_term.lower.sum(dim=0) + quartic_term.lower.sum(dim=0) + pair_term.lower.sum(dim=0)),
                IntervalTensor._up(quadratic_term.upper.sum(dim=0) + quartic_term.upper.sum(dim=0) + pair_term.upper.sum(dim=0)),
            )
        )

    value = 0.0
    deltas = []
    for var, target in zip(x, TARGET_POINT):
        deltas.append(var - target)
    for idx, delta in enumerate(deltas):
        value = value + QUADRATIC_WEIGHTS[idx] * delta * delta
        value = value + QUARTIC_WEIGHTS[idx] * delta * delta * delta * delta
    for idx in range(NUM_VARIABLES - 1):
        pair_delta = deltas[idx] + PAIR_SHIFTS[idx] * deltas[idx + 1]
        value = value + PAIR_WEIGHTS[idx] * pair_delta * pair_delta
    return value


def pure_integer_constraints(x):
    """Affine feasibility constraints that keep the known target point feasible."""
    if isinstance(x, torch.Tensor):
        affine_a, affine_b = _constraint_tensors(dtype=x.dtype, device=x.device)
        if x.ndim == 1:
            return affine_a @ x + affine_b
        if x.ndim == 2:
            return affine_a @ x + affine_b.unsqueeze(1)
        raise ValueError(
            f"`pure_integer_constraints` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )

    values = []
    for block_idx, target_sum in enumerate(BLOCK_TARGET_SUMS):
        start = block_idx * BLOCK_SIZE
        stop = start + BLOCK_SIZE
        block_sum = 0.0
        for value in x[start:stop]:
            block_sum = block_sum + value
        values.append(block_sum - float(target_sum))
        values.append(float(target_sum) - block_sum)

    even_sum = 0.0
    odd_sum = 0.0
    first_half_sum = 0.0
    second_half_sum = 0.0
    half_index = NUM_VARIABLES // 2
    for idx, value in enumerate(x):
        if idx % 2 == 0:
            even_sum = even_sum + value
        else:
            odd_sum = odd_sum + value
        if idx < half_index:
            first_half_sum = first_half_sum + value
        else:
            second_half_sum = second_half_sum + value

    values.append(even_sum - float(EVEN_TARGET_SUM))
    values.append(float(EVEN_TARGET_SUM) - even_sum)
    values.append(odd_sum - float(ODD_TARGET_SUM))
    values.append(float(ODD_TARGET_SUM) - odd_sum)
    values.append(first_half_sum - float(FIRST_HALF_TARGET_SUM))
    values.append(float(FIRST_HALF_TARGET_SUM) - first_half_sum)
    values.append(second_half_sum - float(SECOND_HALF_TARGET_SUM))
    values.append(float(SECOND_HALF_TARGET_SUM) - second_half_sum)
    return stack_symbolic_outputs(tuple(values), x)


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
    """Build the wide-bound pure-integer benchmark in the format expected by `optimizer.MINLP.optimize`."""
    tensor_kwargs = {"dtype": torch.get_default_dtype()}
    if device is not None:
        tensor_kwargs["device"] = torch.device(device)

    lower = torch.as_tensor(LOWER_BOUNDS, **tensor_kwargs)
    upper = torch.as_tensor(UPPER_BOUNDS, **tensor_kwargs)
    affine_a, affine_b = _constraint_tensors(dtype=lower.dtype, device=lower.device)
    pure_integer_constraints.affine_a = affine_a
    pure_integer_constraints.affine_b = affine_b
    pure_integer_constraints.affine_covers_all_constraints = True
    _objective_tensors(dtype=lower.dtype, device=lower.device)
    domain = IntervalTensor(lower, upper)
    return {
        "domain": domain,
        "interval_cost": pure_integer_objective,
        "constraints": pure_integer_constraints,
        "integer_indices": INTEGER_INDICES,
        "known_solution": KNOWN_GLOBAL_SOLUTION,
        "known_objective": KNOWN_GLOBAL_OBJECTIVE,
    }


def solve_integer2(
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
    """Solve the pure-integer benchmark with the shared branch-and-bound driver."""
    problem = build_problem_setup(device=device)
    resolved_sampling_batch_target_bytes = (
        None
        if sampling_batch_target_bytes is None or int(sampling_batch_target_bytes) <= 0
        else int(sampling_batch_target_bytes)
    )

    solve_device = problem["domain"].lower.device
    _synchronize_if_needed(solve_device)
    start = time.perf_counter()
    result = optimize(
        problem["domain"],
        problem["interval_cost"],
        problem["constraints"],
        integer_indices=problem["integer_indices"],
        grad_fn=None,
        constraint_dependency_mask=None,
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
    optimization_time_seconds = time.perf_counter() - start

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
    """Parse runtime configuration for the wide-bound pure-integer benchmark entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    parser.add_argument("--relative-gap-tolerance", type=float, default=RELATIVE_GAP_TOLERANCE)
    parser.add_argument("--box-width-tolerance", type=float, default=BOX_WIDTH_TOLERANCE)
    parser.add_argument("--frontier-span-tolerance", type=float, default=FRONTIER_SPAN_TOLERANCE)
    parser.add_argument("--max-constraint-violation", type=float, default=MAX_CONSTRAINT_VIOLATION)
    parser.add_argument("--bound-method", choices=("interval", "mccormick"), default=BOUND_METHOD)
    parser.add_argument("--initial-split-dimensions", type=int, default=INITIAL_SPLIT_DIMENSIONS)
    parser.add_argument("--split-dimensions", type=int, default=SPLIT_DIMENSIONS)
    parser.add_argument("--split-points", type=int, default=SPLIT_POINTS)
    parser.add_argument("--initial-split-points", type=int, default=INITIAL_SPLIT_POINTS)
    parser.add_argument("--initial-split-strategy", choices=("uniform", "golden"), default=INITIAL_SPLIT_STRATEGY)
    parser.add_argument("--split-strategy", choices=("uniform", "golden"), default=SPLIT_STRATEGY)
    parser.add_argument("--top-k-boxes", type=int, default=TOP_K_BOXES)
    parser.add_argument("--npoints", type=int, default=NPOINTS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--sampling-batch-target-bytes", type=int, default=SAMPLING_BATCH_TARGET_BYTES)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--log-full-variable-spans", action="store_true", default=LOG_FULL_VARIABLE_SPANS)
    return parser.parse_args()


def _format_named_point(point: torch.Tensor) -> str:
    rows = []
    for name, value in zip(VARIABLE_NAMES, point.tolist()):
        rows.append(f"  {name:>4} = {value:.15f}")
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
        rows.append(f"  {name:>4}: min={lo:.6f}  max={hi:.6f}  span={span:.6e}")
    return "\n".join(rows)


def _relative_difference_from_known_bound(reference_value: float, known_value: float) -> float:
    return abs(reference_value - known_value) / max(abs(known_value), 1.0)


def main():
    """Run the wide-bound benchmark and report the solver's status."""
    args = parse_args()
    device = configure_runtime(args.device)
    problem = build_problem_setup(device=device)

    print(BENCHMARK_NAME)
    print(f"  source: {BENCHMARK_SOURCE}")
    print(f"  device: {device}")
    print(f"  bound method: {args.bound_method}")
    print("  derivative pruning: disabled")
    print(f"  known objective: {problem['known_objective']:.15f}")
    print(f"  max upper bound: {max(UPPER_BOUNDS)}")
    print(f"  mean upper bound: {sum(UPPER_BOUNDS) / len(UPPER_BOUNDS):.6f}")

    point, value, lower_bound, info = solve_integer2(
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
        torch.abs(point_cpu[integer_columns] - torch.round(point_cpu[integer_columns]))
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
    print(f"  max integrality error: {integer_error:.6e}")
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
