"""Entry point for the MINLPLib `himmel16` benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize
from utilities.utils import build_constraint_dependency_mask, stack_symbolic_outputs

VARIABLE_NAMES = tuple(f"x{i}" for i in range(1, 19))
MINLPLIB_INSTANCE_URL = "https://www.minlplib.org/himmel16.html"
KNOWN_BEST_OBJECTIVE = -0.86602540
PUBLISHED_DUAL_BOUND = -0.86602540
KNOWN_SOLUTION = (
    0.0,
    -1.0,
    -0.5,
    -0.000000000000122,
    -1.0,
    -0.500000000000042,
    0.0,
    0.0,
    -0.866025403784487,
    0.000000000000070,
    0.0,
    -0.866025403784511,
    0.0,
    0.433012701892244,
    -0.000000000000070,
    0.000000000000035,
    0.433012701892255,
    0.0,
)

EPSILON = 1e-3
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "mccormick"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = EPSILON
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 5
SPLIT_DIMENSIONS = 1
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 15
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 10000
NPOINTS = 10000
MAX_ITERATIONS = 200000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False

LOWER_BOUNDS = (
    0.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    0.0,
    0.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
)
UPPER_BOUNDS = (
    0.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    0.0,
    0.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
)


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


def himmel16_objective(x):
    return -(x[12] + x[13] + x[14] + x[15] + x[16] + x[17])


def _himmel16_objective_gradient_raw(*x):
    return (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
    )


def himmel16_objective_gradient(*x):
    if len(x) == 1 and isinstance(x[0], torch.Tensor):
        tensor = x[0]
        if tensor.ndim == 1:
            grads = torch.zeros((len(VARIABLE_NAMES),), dtype=tensor.dtype, device=tensor.device)
            grads[12:] = -1.0
            return grads
        grads = torch.zeros((len(VARIABLE_NAMES), tensor.shape[1]), dtype=tensor.dtype, device=tensor.device)
        grads[12:] = -1.0
        return grads
    if len(x) == len(VARIABLE_NAMES) and isinstance(x[0], IntervalTensor):
        lower = torch.zeros((len(VARIABLE_NAMES), x[0].lower.shape[0]), dtype=x[0].lower.dtype, device=x[0].lower.device)
        upper = torch.zeros_like(lower)
        lower[12:] = -1.0
        upper[12:] = -1.0
        return IntervalTensor(lower, upper)
    return stack_symbolic_outputs(_himmel16_objective_gradient_raw(*x), x)


himmel16_objective_gradient.raw_eval = _himmel16_objective_gradient_raw


def _himmel16_equalities(x):
    (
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
        x11,
        x12,
        x13,
        x14,
        x15,
        x16,
        x17,
        x18,
    ) = x
    return (
        -0.5 * (x1 * x8 - x7 * x2) + x13,
        -0.5 * (x2 * x9 - x8 * x3) + x14,
        -0.5 * (x3 * x10 - x9 * x4) + x15,
        -0.5 * (x4 * x11 - x10 * x5) + x16,
        -0.5 * (x5 * x12 - x11 * x6) + x17,
        -0.5 * (x6 * x7 - x12 * x1) + x18,
    )


def himmel16_constraints(x):
    (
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
        x11,
        x12,
        _x13,
        _x14,
        _x15,
        _x16,
        _x17,
        _x18,
    ) = x
    inequalities = (
        (x1 - x2) ** 2 + (x7 - x8) ** 2 - 1.0,
        (x1 - x3) ** 2 + (x7 - x9) ** 2 - 1.0,
        (x1 - x4) ** 2 + (x7 - x10) ** 2 - 1.0,
        (x1 - x5) ** 2 + (x7 - x11) ** 2 - 1.0,
        (x1 - x6) ** 2 + (x7 - x12) ** 2 - 1.0,
        (x2 - x3) ** 2 + (x8 - x9) ** 2 - 1.0,
        (x2 - x4) ** 2 + (x8 - x10) ** 2 - 1.0,
        (x2 - x5) ** 2 + (x8 - x11) ** 2 - 1.0,
        (x2 - x6) ** 2 + (x8 - x12) ** 2 - 1.0,
        (x3 - x4) ** 2 + (x9 - x10) ** 2 - 1.0,
        (x3 - x5) ** 2 + (x9 - x11) ** 2 - 1.0,
        (x3 - x6) ** 2 + (x9 - x12) ** 2 - 1.0,
        (x4 - x5) ** 2 + (x10 - x11) ** 2 - 1.0,
        (x4 - x6) ** 2 + (x10 - x12) ** 2 - 1.0,
        (x5 - x6) ** 2 + (x11 - x12) ** 2 - 1.0,
    )
    equalities = _himmel16_equalities(x)
    values = inequalities + equalities + tuple(-value for value in equalities)
    return stack_symbolic_outputs(values, x)


def build_problem_setup():
    dtype = torch.get_default_dtype()
    domain = IntervalTensor(
        torch.tensor(LOWER_BOUNDS, dtype=dtype),
        torch.tensor(UPPER_BOUNDS, dtype=dtype),
    )
    known_solution = torch.tensor(KNOWN_SOLUTION, dtype=dtype)
    base_dependencies = {
        0: [0, 1, 2, 3, 4, 15, 20],
        1: [0, 5, 6, 7, 8, 15, 16],
        2: [1, 5, 9, 10, 11, 16, 17],
        3: [2, 6, 9, 12, 13, 17, 18],
        4: [3, 7, 10, 12, 14, 18, 19],
        5: [4, 8, 11, 13, 14, 19, 20],
        6: [0, 1, 2, 3, 4, 15, 20],
        7: [0, 5, 6, 7, 8, 15, 16],
        8: [1, 5, 9, 10, 11, 16, 17],
        9: [2, 6, 9, 12, 13, 17, 18],
        10: [3, 7, 10, 12, 14, 18, 19],
        11: [4, 8, 11, 13, 14, 19, 20],
        12: [15],
        13: [16],
        14: [17],
        15: [18],
        16: [19],
        17: [20],
    }
    dependency_map = {}
    for idx, base in base_dependencies.items():
        eq_only = [constraint for constraint in base if constraint >= 15]
        dependency_map[idx] = sorted(base + [constraint + 6 for constraint in eq_only])
    return {
        "domain": domain,
        "interval_cost": himmel16_objective,
        "objective_gradient": himmel16_objective_gradient,
        "constraints": himmel16_constraints,
        "constraint_dependency_mask": build_constraint_dependency_mask(
            dependency_map,
            dim=len(VARIABLE_NAMES),
            num_constraints=27,
            device=domain.lower.device,
        ),
        "integer_indices": (),
        "known_solution": known_solution,
        "known_objective": KNOWN_BEST_OBJECTIVE,
        "published_dual_bound": PUBLISHED_DUAL_BOUND,
        "instance_url": MINLPLIB_INSTANCE_URL,
    }


def solve_himmel16(*, max_iterations: int = MAX_ITERATIONS, return_lower_bound: bool = True, return_info: bool = True):
    problem = build_problem_setup()
    return optimize(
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    args = parser.parse_args()
    device = configure_runtime(args.device)
    problem = build_problem_setup()
    known = problem["known_solution"].to(device=device)
    print("himmel16 benchmark")
    print(f"  source: {problem['instance_url']}")
    print(f"  device: {device}")
    print(f"  published objective: {problem['known_objective']:.15f}")
    print(f"  published dual bound: {problem['published_dual_bound']:.15f}")
    print(f"  objective at known point: {problem['interval_cost'](known).item():.15f}")
    print(f"  max constraint value at known point: {torch.max(problem['constraints'](known)).item():.6e}")
    _, value, lower_bound, info = solve_himmel16(
        max_iterations=args.max_iterations,
        return_lower_bound=True,
        return_info=True,
    )
    print(f"  termination: {info['termination_reason']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  total domains analyzed: {info['total_domains_analyzed']}")
    print(f"  incumbent objective: {value.item():.15f}")
    print(f"  lower bound: {lower_bound.item():.15f}")


if __name__ == "__main__":
    main()
