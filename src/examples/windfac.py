"""Entry point for the MINLPLib `windfac` benchmark with equality substitutions."""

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

VARIABLE_NAMES = ("i1",)
FULL_VARIABLE_NAMES = (
    "i1",
    "i2",
    "x3",
    "x4",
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
)

INTEGER_INDICES = (0,)
MINLPLIB_INSTANCE_URL = "https://www.minlplib.org/windfac.html"
KNOWN_BEST_OBJECTIVE = 0.25448730
PUBLISHED_DUAL_BOUND = 0.25448730
KNOWN_SOLUTION = (2.0,)
KNOWN_FULL_SOLUTION = (
    2.0,
    24.0,
    0.523598775666667,
    6.0,
    5.0,
    0.965925826280221,
    0.707106781114032,
    0.258819044937425,
    0.965925826333305,
    -0.707106781549123,
    0.258819045927998,
    -0.500000000205103,
    0.066987298278700,
    0.933012701926403,
)

EPSILON = 1e-3
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "interval"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = 1e-10
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 1
SPLIT_DIMENSIONS = 1
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "golden"
TOP_K_BOXES = 10000
NPOINTS = 1000
MAX_ITERATIONS = 200000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = True

LOWER_BOUNDS = (1.0,)
UPPER_BOUNDS = (8.0,)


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


def _windfac_substituted_state(x):
    i1 = x[0]
    i2 = 12.0 * i1
    x3 = 12.566370616 / i2
    x4 = 0.25 * i2
    i5 = x4 - 1.0
    x6 = torch.sin(0.5 * i1 * x3) / (i1 * torch.sin(0.5 * x3))
    x7 = torch.sin(1.5 * i1 * x3) / (i1 * torch.sin(1.5 * x3))
    x8 = torch.sin(2.5 * i1 * x3) / (i1 * torch.sin(2.5 * x3))
    x9 = torch.sin(1.570796327 * i5 / x4)
    x10 = torch.sin(4.712388981 * i5 / x4)
    x11 = torch.sin(7.853981635 * i5 / x4)
    x12 = x10 * x7
    x13 = x11 * x8
    x14 = x9 * x6
    return (
        i1,
        i2,
        x3,
        x4,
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
    )


def windfac_reconstruct_full_point(point: torch.Tensor) -> torch.Tensor:
    if point.ndim != 1 or point.numel() != 1:
        raise ValueError(f"Expected reduced point of shape (1,), got {tuple(point.shape)}.")
    full_state = _windfac_substituted_state((point[0],))
    return torch.stack(tuple(value if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=point.dtype, device=point.device) for value in full_state))


def windfac_objective(x):
    full_state = _windfac_substituted_state(x)
    x12 = full_state[11]
    x13 = full_state[12]
    return x12 * x12 + x13 * x13


def windfac_constraints(x):
    full_state = _windfac_substituted_state(x)
    x14 = full_state[13]
    values = (
        0.8 - x14,
    )
    return stack_symbolic_outputs(values, x)


def windfac_original_equalities(x):
    full_state = _windfac_substituted_state(x)
    (
        i1,
        i2,
        x3,
        x4,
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
    ) = full_state
    values = (
        -12.0 * i1 + i2,
        -12.566370616 / i2 + x3,
        -0.25 * i2 + x4,
        -x4 + i5 + 1.0,
        torch.sin(0.5 * x3) * i1 * x6 - torch.sin(0.5 * i1 * x3),
        -torch.sin(1.570796327 * i5 / x4) + x9,
        -x9 * x6 + x14,
        torch.sin(1.5 * x3) * i1 * x7 - torch.sin(1.5 * i1 * x3),
        -torch.sin(4.712388981 * i5 / x4) + x10,
        -x10 * x7 + x12,
        torch.sin(2.5 * x3) * i1 * x8 - torch.sin(2.5 * i1 * x3),
        -torch.sin(7.853981635 * i5 / x4) + x11,
        -x11 * x8 + x13,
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
    return {
        "domain": domain,
        "interval_cost": windfac_objective,
        "constraints": windfac_constraints,
        "integer_indices": INTEGER_INDICES,
        "known_solution": known_solution,
        "known_full_solution": known_full_solution,
        "known_objective": KNOWN_BEST_OBJECTIVE,
        "published_dual_bound": PUBLISHED_DUAL_BOUND,
        "instance_url": MINLPLIB_INSTANCE_URL,
    }


def solve_windfac(*, max_iterations: int = MAX_ITERATIONS, return_lower_bound: bool = True, return_info: bool = True):
    problem = build_problem_setup()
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
    print("windfac benchmark")
    print("  formulation: equality-substituted reduced model")
    print(f"  source: {problem['instance_url']}")
    print(f"  device: {device}")
    print(f"  published objective: {problem['known_objective']:.15f}")
    print(f"  published dual bound: {problem['published_dual_bound']:.15f}")
    print(f"  objective at known reduced point: {problem['interval_cost'](known).item():.15f}")
    print(f"  max reduced constraint value at known point: {torch.max(problem['constraints'](known)).item():.6e}")
    print(f"  max reconstructed equality residual at known point: {torch.max(torch.abs(windfac_original_equalities(known))).item():.6e}")
    print(f"  reconstructed full solution: {known_full}")
    point, value, lower_bound, info = solve_windfac(
        max_iterations=args.max_iterations,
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
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  total domains analyzed: {info['total_domains_analyzed']}")
    print(f"  incumbent objective: {incumbent_text}")
    print(f"  lower bound: {lower_bound.item():.15f}")
    if not isinstance(point, int):
        full_point = windfac_reconstruct_full_point(point.detach())
        print(f"  reconstructed incumbent full point: {full_point.cpu()}")


if __name__ == "__main__":
    main()
