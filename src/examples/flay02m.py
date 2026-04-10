"""Entry point for the MINLPLib `flay02m` benchmark with one binary eliminated."""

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
from utilities.utils import build_constraint_dependency_mask, stack_symbolic_outputs

VARIABLE_NAMES = (
    "x1", "x2", "x3", "x4", "x5", "x6", "x7",
    "x8", "x9", "x10", "b11", "b12", "b13",
)
FULL_VARIABLE_NAMES = VARIABLE_NAMES + ("b14",)
INTEGER_INDICES = (10, 11, 12)
MINLPLIB_INSTANCE_URL = "https://www.minlplib.org/flay02m.html"
KNOWN_BEST_OBJECTIVE = 37.94733192
PUBLISHED_DUAL_BOUND = 37.94733192
KNOWN_SOLUTION = (
    0.0, 0.0, 5.270462766947300, 0.0,
    9.486832980505140, 9.486832980505140, 4.216370213557840, 5.270462766947300,
    9.486832980505140, 9.486832980505129,
    0.0, 0.0, 0.0,
)
KNOWN_FULL_SOLUTION = (
    0.0, 0.0, 5.270462766947300, 0.0,
    9.486832980505140, 9.486832980505140, 4.216370213557840, 5.270462766947300,
    9.486832980505140, 9.486832980505129,
    0.0, 0.0, 0.0, 1.0,
)

EPSILON = 1e-9
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "interval"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = EPSILON
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 13
SPLIT_DIMENSIONS = 5
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 10000
NPOINTS = 1000
MAX_ITERATIONS = 200000
SAMPLING_BATCH_TARGET_BYTES = 10000000000
LOG_EVERY = 100
LOG_FULL_VARIABLE_SPANS = False

LOWER_BOUNDS = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
UPPER_BOUNDS = (29.0, 29.0, 29.0, 29.0, 40.0, 50.0, 40.0, 50.0, 30.0, 30.0, 1.0, 1.0, 1.0)


def configure_runtime(device: str = "auto") -> torch.device:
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
        raise RuntimeError(f"Requested CUDA device {resolved!r}, but CUDA is not available.")
    if hasattr(torch, "set_default_device"):
        torch.set_default_device(str(resolved_device))
    return resolved_device


def _flay02m_substituted_state(x):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, b11, b12, b13 = x
    b14 = 1.0 - b11 - b12 - b13
    return (
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        b11,
        b12,
        b13,
        b14,
    )


def flay02m_reconstruct_full_point(point: torch.Tensor) -> torch.Tensor:
    if point.ndim != 1 or point.numel() != len(VARIABLE_NAMES):
        raise ValueError(
            f"Expected reduced point of shape ({len(VARIABLE_NAMES)},), got {tuple(point.shape)}."
        )
    full_state = _flay02m_substituted_state(tuple(point))
    return torch.stack(
        tuple(
            value
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, dtype=point.dtype, device=point.device)
            for value in full_state
        )
    )


def flay02m_objective(x):
    if isinstance(x, torch.Tensor):
        return 2.0 * x[8] + 2.0 * x[9]
    return 2.0 * x[8] + 2.0 * x[9]


def _flay02m_objective_gradient_raw(*x):
    grads = [0.0] * len(VARIABLE_NAMES)
    grads[8] = 2.0
    grads[9] = 2.0
    return tuple(grads)


def flay02m_objective_gradient(*x):
    if len(x) == 1 and isinstance(x[0], torch.Tensor):
        tensor = x[0]
        if tensor.ndim == 1:
            grads = torch.zeros((len(VARIABLE_NAMES),), dtype=tensor.dtype, device=tensor.device)
            grads[8] = 2.0
            grads[9] = 2.0
            return grads
        grads = torch.zeros((len(VARIABLE_NAMES), tensor.shape[1]), dtype=tensor.dtype, device=tensor.device)
        grads[8] = 2.0
        grads[9] = 2.0
        return grads
    if len(x) == len(VARIABLE_NAMES) and isinstance(x[0], IntervalTensor):
        lower = torch.zeros((len(VARIABLE_NAMES), x[0].lower.shape[0]), dtype=x[0].lower.dtype, device=x[0].lower.device)
        upper = torch.zeros_like(lower)
        lower[8] = 2.0
        lower[9] = 2.0
        upper.copy_(lower)
        return IntervalTensor(lower, upper)
    return stack_symbolic_outputs(_flay02m_objective_gradient_raw(*x), x)


flay02m_objective_gradient.raw_eval = _flay02m_objective_gradient_raw


def flay02m_constraints(x):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, b11, b12, b13, b14 = _flay02m_substituted_state(x)
    values = (
        x1 + x5 - x9,
        x2 + x6 - x9,
        x3 + x7 - x10,
        x4 + x8 - x10,
        40.0 / x7 - x5,
        50.0 / x8 - x6,
        x1 - x2 + x5 + 69.0 * b11 - 69.0,
        -x1 + x2 + x6 + 79.0 * b12 - 79.0,
        x3 - x4 + x7 + 69.0 * b13 - 69.0,
        -x3 + x4 + x8 + 79.0 * b14 - 79.0,
        -b14,
    )
    return stack_symbolic_outputs(values, x)


def _synchronize_if_needed(device: torch.device | str | None) -> None:
    if device is None:
        return
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved_device)


def _relative_difference_from_known_bound(reference_value: float, known_value: float) -> float:
    return abs(reference_value - known_value) / max(abs(known_value), 1.0)


def build_problem_setup():
    dtype = torch.get_default_dtype()
    domain = IntervalTensor(
        torch.tensor(LOWER_BOUNDS, dtype=dtype),
        torch.tensor(UPPER_BOUNDS, dtype=dtype),
    )
    known_solution = torch.tensor(KNOWN_SOLUTION, dtype=dtype)
    known_full_solution = torch.tensor(KNOWN_FULL_SOLUTION, dtype=dtype)
    dependency_map = {
        0: [0, 6, 7], 1: [1, 6, 7], 2: [2, 8, 9], 3: [3, 8, 9],
        4: [0, 4, 6], 5: [1, 5, 7], 6: [2, 4, 8], 7: [3, 5, 9],
        8: [0, 1], 9: [2, 3],
        10: [6, 9, 10], 11: [7, 9, 10], 12: [8, 9, 10],
    }
    return {
        "domain": domain,
        "interval_cost": flay02m_objective,
        "objective_gradient": flay02m_objective_gradient,
        "constraints": flay02m_constraints,
        "constraint_dependency_mask": build_constraint_dependency_mask(
            dependency_map,
            dim=len(VARIABLE_NAMES),
            num_constraints=11,
            device=domain.lower.device,
        ),
        "integer_indices": INTEGER_INDICES,
        "known_solution": known_solution,
        "known_full_solution": known_full_solution,
        "known_objective": KNOWN_BEST_OBJECTIVE,
        "published_dual_bound": PUBLISHED_DUAL_BOUND,
        "instance_url": MINLPLIB_INSTANCE_URL,
    }


def solve_flay02m(*, max_iterations: int = MAX_ITERATIONS, return_lower_bound: bool = True, return_info: bool = True):
    problem = build_problem_setup()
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
        epsilon=EPSILON,
        relative_gap_tolerance=RELATIVE_GAP_TOLERANCE,
        box_width_tolerance=BOX_WIDTH_TOLERANCE,
        frontier_span_tolerance=FRONTIER_SPAN_TOLERANCE,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        bound_method=BOUND_METHOD,
        split_dimensions=SPLIT_DIMENSIONS,
        split_points=SPLIT_POINTS,
        initial_split_dimensions=INITIAL_SPLIT_DIMENSIONS,
        initial_split_points=INITIAL_SPLIT_POINTS,
        initial_split_strategy=INITIAL_SPLIT_STRATEGY,
        split_strategy=SPLIT_STRATEGY,
        top_k_boxes=TOP_K_BOXES,
        npoints=NPOINTS,
        sampling_batch_target_bytes=None,
        log_every=LOG_EVERY,
        log_full_variable_spans=LOG_FULL_VARIABLE_SPANS,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    args = parser.parse_args()
    device = configure_runtime(args.device)
    problem = build_problem_setup()
    known = problem["known_solution"].to(device=device)
    known_full = problem["known_full_solution"].to(device=device)
    print("flay02m benchmark")
    print("  formulation: reduced model with b14 = 1 - b11 - b12 - b13")
    print(f"  source: {problem['instance_url']}")
    print(f"  device: {device}")
    print(f"  published objective: {problem['known_objective']:.15f}")
    print(f"  published dual bound: {problem['published_dual_bound']:.15f}")
    print(f"  objective at known point: {problem['interval_cost'](known).item():.15f}")
    print(f"  max constraint value at known point: {torch.max(problem['constraints'](known)).item():.6e}")
    print(f"  reconstructed known full solution: {known_full}")
    point, value, lower_bound, info = solve_flay02m(max_iterations=args.max_iterations, return_lower_bound=True, return_info=True)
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
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  total domains analyzed: {info['total_domains_analyzed']}")
    print(f"  incumbent objective: {incumbent_text}")
    print(f"  lower bound: {lower_bound.item():.15f}")
    if not isinstance(point, int):
        full_point = flay02m_reconstruct_full_point(point.detach())
        print(f"  reconstructed incumbent full point: {full_point.cpu()}")


if __name__ == "__main__":
    main()
