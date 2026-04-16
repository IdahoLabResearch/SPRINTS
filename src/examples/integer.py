"""Entry point for the published OR-Library set partitioning benchmark `sppnw41`."""

from __future__ import annotations

import argparse
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize
from utilities.utils import stack_symbolic_outputs

BENCHMARK_NAME = "sppnw41"
BENCHMARK_SOURCE = "OR-Library set partitioning benchmark"
NUM_ROWS = 17
NUM_VARIABLES = 197
VARIABLE_NAMES = tuple(f"x{i}" for i in range(1, NUM_VARIABLES + 1))
INTEGER_INDICES = tuple(range(NUM_VARIABLES))
KNOWN_GLOBAL_OBJECTIVE = 11307.0
KNOWN_GLOBAL_SOLUTION = None

EPSILON = 1e-6
MAX_CONSTRAINT_VIOLATION = 0.0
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
TOP_K_BOXES = 10000
NPOINTS = 1000
MAX_ITERATIONS = 50000
SAMPLING_BATCH_TARGET_BYTES = 0
LOG_EVERY = 0
LOG_FULL_VARIABLE_SPANS = False

RAW_INSTANCE_DATA = """17 197 2259 5 1 3 4 8 10 3309 4 1 3 4 11 4497 3 1 3 4 4965 4 1 4 9 11 5961 3 1 4 9 768 2 1 4 3915 2 1 4 3417 2 1 8 4752 3 2 5 11 5454 5 2 6 11 13 17 2112 3 2 7 11 3675 2 2 7 5943 5 2 11 13 14 17 5247 4 2 11 13 17 5298 4 2 11 14 15 4542 3 2 11 14 5484 3 2 11 15 3810 2 2 11 5385 1 2 4140 4 3 5 8 10 5199 3 3 5 11 4809 6 3 6 8 10 13 17 5868 5 3 6 11 13 17 5796 4 3 7 8 10 5307 6 3 8 10 13 14 17 6252 6 3 8 10 13 15 17 4611 5 3 8 10 13 17 4662 5 3 8 10 14 15 3897 4 3 8 10 14 2862 3 3 8 10 6357 5 3 11 13 14 17 5661 4 3 11 13 17 5712 4 3 11 14 15 4956 3 3 11 14 3912 2 3 11 5100 1 3 4767 5 4 5 10 12 16 3822 5 4 5 10 16 17 4047 3 4 5 10 5661 3 4 9 10 5562 5 4 10 12 13 14 4548 5 4 10 12 14 16 6261 5 4 10 12 15 16 4767 5 4 10 13 14 17 6507 5 4 10 13 15 17 4608 4 4 10 14 15 3603 5 4 10 14 16 17 3357 3 4 10 14 5316 5 4 10 15 16 17 4746 3 4 10 15 2820 2 4 10 6345 4 5 7 12 16 6090 4 5 7 16 17 4239 5 5 8 10 12 16 5739 5 5 8 10 16 17 3294 5 5 8 10 16 17 3507 3 5 8 10 6525 5 5 12 13 16 17 1833 3 5 12 16 5268 3 5 12 16 1158 3 5 16 17 1158 3 5 16 17 1272 1 5 6423 5 6 7 9 13 17 6141 6 6 7 12 13 16 17 6375 5 6 9 11 12 16 5958 5 6 9 11 13 17 5421 5 6 9 11 16 17 5667 3 6 9 11 5079 5 6 9 13 15 17 3477 4 6 9 13 17 6426 4 6 9 16 17 6495 6 6 11 12 13 16 17 3918 7 6 12 13 14 15 16 17 4077 6 6 12 13 15 16 17 2700 5 6 12 13 16 17 2445 3 6 12 13 5313 3 6 12 16 2727 5 6 13 14 15 17 2661 4 6 13 15 17 2301 3 6 13 17 4368 3 6 16 17 1569 1 6 4563 5 7 9 11 12 16 4599 4 7 9 11 15 3606 5 7 9 11 16 17 3831 3 7 9 11 5559 4 7 9 12 16 6225 4 7 9 13 17 5508 3 7 9 14 5595 3 7 9 15 4614 4 7 9 16 17 4836 2 7 9 5901 5 7 12 13 14 15 6477 6 7 12 13 15 16 17 6078 4 7 12 13 15 4887 5 7 12 14 15 16 6123 4 7 12 14 16 5040 4 7 12 15 16 3486 3 7 12 16 5100 5 7 13 14 15 17 5286 4 7 13 15 17 3933 5 7 14 15 16 17 3699 3 7 14 15 5868 4 7 14 16 17 4095 4 7 15 16 17 3522 2 7 15 2541 3 7 16 17 204 1 7 4995 4 8 9 10 14 5133 3 8 9 10 6585 6 8 10 12 13 14 15 5418 7 8 10 12 13 14 16 17 5031 5 8 10 12 13 14 5571 6 8 10 12 14 15 16 4017 5 8 10 12 14 16 5730 5 8 10 12 15 16 5478 6 8 10 13 14 15 17 5841 6 8 10 13 14 15 17 4239 5 8 10 13 14 17 5979 5 8 10 13 15 17 4626 6 8 10 14 15 16 17 4080 4 8 10 14 15 3075 5 8 10 14 16 17 2829 3 8 10 14 4788 5 8 10 15 16 17 4215 3 8 10 15 5544 4 8 10 16 17 165 2 8 10 5901 4 9 11 12 16 5760 4 9 11 13 17 5046 3 9 11 14 5988 3 9 11 15 4956 4 9 11 16 17 1608 2 9 11 5214 2 9 11 3975 4 9 13 14 17 4884 4 9 13 15 17 3282 3 9 13 17 3333 3 9 14 15 3333 3 9 14 15 2565 2 9 14 3519 2 9 15 5373 3 9 16 17 2913 1 9 5637 5 11 12 13 16 17 5250 3 11 12 13 5661 5 11 12 14 15 16 6456 4 11 12 14 16 5814 4 11 12 15 16 4212 3 11 12 16 5874 5 11 13 14 15 17 5697 4 11 13 15 17 4458 3 11 13 17 4707 5 11 14 15 16 17 4473 3 11 14 15 6201 4 11 14 16 17 4869 4 11 15 16 17 4296 2 11 15 3267 3 11 16 17 156 1 11 3720 6 12 13 14 15 16 17 3360 4 12 13 14 15 6303 5 12 13 14 16 17 2988 5 12 13 14 16 17 2601 3 12 13 14 3870 5 12 13 15 16 17 3546 3 12 13 15 2724 4 12 13 16 17 2466 2 12 13 3174 4 12 14 15 16 2646 4 12 14 15 16 1818 3 12 14 16 5877 3 12 14 16 3375 3 12 15 16 4893 2 12 16 2664 2 12 16 2529 4 13 14 15 17 3048 4 13 14 15 17 2280 3 13 14 17 2685 3 13 15 17 2325 2 13 17 6291 4 14 15 16 17 5595 4 14 15 16 17 5787 4 14 15 16 17 2091 4 14 15 16 17 5913 4 14 15 16 17 1776 2 14 15 4767 3 14 16 17 1263 3 14 16 17 948 1 14 2820 3 15 16 17 5412 3 15 16 17 2451 1 15 4044 2 16 17 2109 2 16 17 4797 2 16 17"""

_DATA_CACHE: dict[tuple[torch.dtype, str], tuple[torch.Tensor, torch.Tensor]] = {}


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


@lru_cache(maxsize=1)
def _parse_instance_data() -> tuple[tuple[float, ...], tuple[tuple[int, ...], ...]]:
    """Parse the OR-Library `sppnw41` column-oriented file contents."""
    tokens = tuple(int(token) for token in RAW_INSTANCE_DATA.split())
    if len(tokens) < 2:
        raise ValueError("Benchmark data is malformed.")

    num_rows, num_columns = tokens[0], tokens[1]
    if num_rows != NUM_ROWS or num_columns != NUM_VARIABLES:
        raise ValueError(
            f"Expected ({NUM_ROWS}, {NUM_VARIABLES}) benchmark, got ({num_rows}, {num_columns})."
        )

    cursor = 2
    costs: list[float] = []
    column_rows: list[tuple[int, ...]] = []
    for _ in range(num_columns):
        cost = float(tokens[cursor])
        cursor += 1
        row_count = tokens[cursor]
        cursor += 1
        rows = tuple(tokens[cursor + idx] - 1 for idx in range(row_count))
        cursor += row_count
        costs.append(cost)
        column_rows.append(rows)

    if cursor != len(tokens):
        raise ValueError("Benchmark data contains trailing tokens.")
    return tuple(costs), tuple(column_rows)


@lru_cache(maxsize=1)
def _row_to_columns() -> tuple[tuple[int, ...], ...]:
    """Return the row-wise sparse incidence lists for fallback evaluation."""
    _, column_rows = _parse_instance_data()
    mapping: list[list[int]] = [[] for _ in range(NUM_ROWS)]
    for column_idx, rows in enumerate(column_rows):
        for row_idx in rows:
            mapping[row_idx].append(column_idx)
    return tuple(tuple(columns) for columns in mapping)


def _benchmark_tensors(*, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached objective and affine-constraint tensors."""
    cache_key = (dtype, str(torch.device(device)))
    cached = _DATA_CACHE.get(cache_key)
    if cached is not None:
        return cached

    costs, column_rows = _parse_instance_data()
    cost_tensor = _as_problem_tensor(costs, dtype=dtype, device=device)
    cover_matrix = torch.zeros((NUM_ROWS, NUM_VARIABLES), dtype=dtype, device=device)
    for column_idx, rows in enumerate(column_rows):
        cover_matrix[list(rows), column_idx] = 1.0

    affine_a = torch.cat((cover_matrix, -cover_matrix), dim=0)
    affine_b = torch.cat(
        (
            -torch.ones((NUM_ROWS,), dtype=dtype, device=device),
            torch.ones((NUM_ROWS,), dtype=dtype, device=device),
        ),
        dim=0,
    )
    _DATA_CACHE[cache_key] = (cost_tensor, affine_a)
    return _DATA_CACHE[cache_key]


def _constraint_data(*, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached affine constraint tensors `(A, b)` for `A x + b <= 0`."""
    cost_tensor, affine_a = _benchmark_tensors(dtype=dtype, device=device)
    del cost_tensor
    affine_b = torch.cat(
        (
            -torch.ones((NUM_ROWS,), dtype=dtype, device=device),
            torch.ones((NUM_ROWS,), dtype=dtype, device=device),
        ),
        dim=0,
    )
    return affine_a, affine_b


def pure_integer_objective(x):
    """Linear set-partitioning objective for `sppnw41`."""
    if isinstance(x, torch.Tensor):
        costs, _ = _benchmark_tensors(dtype=x.dtype, device=x.device)
        if x.ndim == 1:
            return torch.dot(costs, x)
        if x.ndim == 2:
            return costs @ x
        raise ValueError(
            f"`pure_integer_objective` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )
    if len(x) == NUM_VARIABLES and isinstance(x[0], IntervalTensor):
        lower = torch.stack(tuple(component.lower for component in x), dim=0)
        upper = torch.stack(tuple(component.upper for component in x), dim=0)
        costs, _ = _benchmark_tensors(dtype=lower.dtype, device=lower.device)
        positive = torch.clamp(costs, min=0.0).unsqueeze(1)
        negative = torch.clamp(costs, max=0.0).unsqueeze(1)
        return IntervalTensor(
            positive.mul(lower).sum(dim=0) + negative.mul(upper).sum(dim=0),
            positive.mul(upper).sum(dim=0) + negative.mul(lower).sum(dim=0),
        )

    costs, _ = _parse_instance_data()
    value = 0.0
    for coeff, var in zip(costs, x):
        value = value + coeff * var
    return value


def pure_integer_constraints(x):
    """Set partitioning equalities encoded as paired inequalities `g(x) <= 0`."""
    if isinstance(x, torch.Tensor):
        affine_a, affine_b = _constraint_data(dtype=x.dtype, device=x.device)
        if x.ndim == 1:
            return affine_a @ x + affine_b
        if x.ndim == 2:
            return affine_a @ x + affine_b.unsqueeze(1)
        raise ValueError(
            f"`pure_integer_constraints` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
        )

    row_to_columns = _row_to_columns()
    values = []
    for columns in row_to_columns:
        cover = 0.0
        for column_idx in columns:
            cover = cover + x[column_idx]
        values.append(cover - 1.0)
    for columns in row_to_columns:
        cover = 0.0
        for column_idx in columns:
            cover = cover + x[column_idx]
        values.append(1.0 - cover)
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
    """Build the published `sppnw41` problem in the format expected by `optimizer.MINLP.optimize`."""
    tensor_kwargs = {"dtype": torch.get_default_dtype()}
    if device is not None:
        tensor_kwargs["device"] = torch.device(device)

    lower = torch.zeros(NUM_VARIABLES, **tensor_kwargs)
    upper = torch.ones(NUM_VARIABLES, **tensor_kwargs)
    affine_a, affine_b = _constraint_data(dtype=lower.dtype, device=lower.device)
    pure_integer_constraints.affine_a = affine_a
    pure_integer_constraints.affine_b = affine_b
    pure_integer_constraints.affine_covers_all_constraints = True
    _benchmark_tensors(dtype=lower.dtype, device=lower.device)
    domain = IntervalTensor(lower, upper)
    return {
        "domain": domain,
        "interval_cost": pure_integer_objective,
        "constraints": pure_integer_constraints,
        "integer_indices": INTEGER_INDICES,
        "known_solution": KNOWN_GLOBAL_SOLUTION,
        "known_objective": KNOWN_GLOBAL_OBJECTIVE,
    }


def solve_integer(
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
    """Run the published `sppnw41` pure-integer benchmark."""
    problem = build_problem_setup(device=device)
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
    """Parse runtime configuration for the published pure-integer benchmark entrypoint."""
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
    """Run the benchmark and report the solver's status."""
    args = parse_args()
    device = configure_runtime(args.device)
    problem = build_problem_setup(device=device)

    print(BENCHMARK_NAME)
    print(f"  source: {BENCHMARK_SOURCE}")
    print(f"  device: {device}")
    print(f"  bound method: {args.bound_method}")
    print("  derivative pruning: disabled")
    print(f"  published best objective: {problem['known_objective']:.15f}")

    point, value, lower_bound, info = solve_integer(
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
