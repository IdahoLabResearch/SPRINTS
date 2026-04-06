"""Continuous launch-vehicle benchmark from the local GPU global-opt paper.

The requested local paper does not contain a moon-landing problem. Its case
study is a continuous 13-variable three-stage launch-vehicle design NLP. This
module preserves the requested filename while implementing the paper's
published optimization model in the same style as the other benchmark files.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import lru_cache
from pathlib import Path

import sympy as sp
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize
from utilities.utils import (
    stack_symbolic_outputs,
    sympy_constraint_hessian_lambdas,
    sympy_constraint_jacobian_lambdas,
    sympy_grad_lambdas,
    sympy_hessian_lambdas,
)

VARIABLE_NAMES = (
    "x1",
    "x2",
    "x3",
    "x4",
    "x5",
    "x6",
    "x7",
    "x8",
    "x9",
    "x10",
    "x11",
    "x12",
    "x13",
)

INTEGER_INDICES: tuple[int, ...] = ()
PAPER_TITLE = "Enclosing the Global Optimum: A GPU-Based Global Optimization Method for Engineering Design"
CASE_STUDY_NAME = "three-stage launch vehicle design"
PUBLISHED_OBJECTIVE_INTERVAL = (780.620, 780.621)
PAPER_FINAL_INTERVAL_LOWER = (
    100.00000,
    4715.25,
    3000.00,
    125.000,
    10.0000,
    369.999,
    300.000,
    75.0000,
    5.00000,
    50.0000,
    50.0000,
    50.0000,
    2.50000,
)
PAPER_FINAL_INTERVAL_UPPER = (
    100.00100,
    4715.28,
    3000.02,
    125.002,
    10.0028,
    370.000,
    300.005,
    75.0046,
    5.00138,
    50.0046,
    50.0046,
    50.0074,
    2.50005,
)

# Use the lower corner of the paper's published consolidated region as a
# deterministic reference point. Its objective lies inside the published
# interval and it satisfies the published constraints to numerical tolerance.
REFERENCE_SOLUTION = (
    100.0000,
    4715.25,
    3000.00,
    125.0000,
    10.0000,
    369.999,
    300.000,
    75.0000,
    5.00000,
    50.0000,
    50.0000,
    50.0000,
    2.50000,
)

LOWER_BOUNDS = (
    100.0,
    4700.0,
    3000.0,
    125.0,
    10.0,
    365.0,
    300.0,
    75.0,
    5.0,
    50.0,
    50.0,
    50.0,
    2.5,
)
UPPER_BOUNDS = (
    120.0,
    4900.0,
    3500.0,
    150.0,
    100.0,
    370.0,
    380.0,
    100.0,
    50.0,
    200.0,
    200.0,
    70.0,
    4.0,
)

EPSILON = 1e-15
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "interval"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = EPSILON
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = len(VARIABLE_NAMES)
SPLIT_DIMENSIONS = 5
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 12000
NPOINTS = 10
MAX_ITERATIONS = 200000
SAMPLING_BATCH_TARGET_BYTES = 100000000000000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False
OPTIMIZER_RULE = "points"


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


def _moon_landing_mass_fractions(x):
    x1, _, x3, _, x5, _, x7, _, x9, _, x11, _, x13 = x
    payload = 20000.0
    stage3_inert = (10.0 / 7.0) * x9
    stage2_inert = (5.0 / 3.0) * x5
    stage1_inert = 2.0 * x1

    mf1 = (
        stage1_inert + stage2_inert + x7 + stage3_inert + x11 + x13 + payload
    ) / (
        stage1_inert + x3 + stage2_inert + x7 + stage3_inert + x11 + x13 + payload
    )
    mf2 = (
        stage2_inert + stage3_inert + x11 + x13 + payload
    ) / (
        stage2_inert + x7 + stage3_inert + x11 + x13 + payload
    )
    mf3 = (
        stage3_inert + x13 + payload
    ) / (
        stage3_inert + x11 + x13 + payload
    )
    return mf1, mf2, mf3


def moon_landing_objective(x):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13 = x
    mf1, mf2, mf3 = _moon_landing_mass_fractions(x)

    stage1_cost = (
        185214.0
        * (x1 ** 0.3322)
        * (mf1 ** -1.5935)
        * (x3 ** 0.2362)
        * (x4 ** 0.1079)
        * (5.0 ** 0.1616)
        * (10.0 ** -5.10)
    )
    stage1_cost = stage1_cost + (
        0.2085 * ((0.2 * x2) / (10.0**3.0))
        + 2.509 * (((0.2 * x2) / (10.0**3.0)) ** 0.736)
        + 0.9744 * (((0.2 * x2) / (10.0**3.0)) ** -0.229)
    ) * (50.0 ** 0.93)

    stage2_cost = (
        185214.0
        * (x5 ** 0.3322)
        * (mf2 ** -1.5935)
        * (x7 ** 0.2362)
        * (x8 ** 0.1079)
        * (5.0 ** 0.1616)
        * (10.0 ** -5.10)
    )
    stage2_cost = stage2_cost + (
        0.2085 * ((0.2 * x6) / (10.0**3.0))
        + 2.509 * (((0.2 * x6) / (10.0**3.0)) ** 0.736)
        + 0.9744 * (((0.2 * x6) / (10.0**3.0)) ** -0.229)
    ) * (50.0 ** 0.93)

    stage3_cost = (
        185214.0
        * (x9 ** 0.3322)
        * (mf3 ** -1.5935)
        * (x11 ** 0.2362)
        * (x12 ** 0.1079)
        * (1.0 ** 0.1616)
        * (10.0 ** -5.10)
    )
    stage3_cost = stage3_cost + (
        0.0705 * (x10 / (10.0**2.0))
        - 0.1807 * ((x10 / (10.0**2.0)) ** -1.33)
        + 166.87 * ((x10 / (10.0**2.0)) ** 0.498)
    ) * (10.0 ** -0.07)

    instrument_cost = (
        15822.0
        * ((x13 * (10.0**3.0)) ** 0.786)
        * (10.0 ** -5.10)
    )
    launch_cost = 85.0 * (((3.0 * (x3 + x7 + x11)) / 1000.0) ** 0.460)

    return stage1_cost + stage2_cost + stage3_cost + instrument_cost + launch_cost


def moon_landing_constraints(x):
    x1, x2, x3, _, x5, x6, x7, _, x9, x10, x11, _, x13 = x
    stage1_weight = (
        2.0 * x1
        + x3
        + (5.0 / 3.0) * x5
        + x7
        + (10.0 / 7.0) * x9
        + x11
        + x13
        + 20000.0
    )

    values = (
        24.0 * x1 - x3,
        x3 - 32.0 * x1,
        240.0 - 200.0 * x2 / x3,
        200.0 * x2 / x3 - 320.0,
        0.2 - x2 / stage1_weight,
        x2 / stage1_weight - 5.0,
        (50.0 / 3.0) * x5 - x7,
        240.0 - 250.0 * x6 / x7,
        250.0 * x6 / x7 - 310.0,
        10.0 * x9 - x11,
        x11 - (90.0 / 7.0) * x9,
        300.0 - 300.0 * x10 / x11,
        300.0 * x10 / x11 - 375.0,
    )
    return stack_symbolic_outputs(values, x)


@lru_cache(maxsize=1)
def _symbolic_moon_landing_artifacts():
    """Build one symbolic source of truth for the benchmark and its derivatives."""
    symbols = sp.symbols(" ".join(VARIABLE_NAMES), real=True, positive=True)
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13 = symbols

    payload = sp.Float(20000.0)
    stage3_inert = sp.Float(10.0 / 7.0) * x9
    stage2_inert = sp.Float(5.0 / 3.0) * x5
    stage1_inert = sp.Float(2.0) * x1

    mf1 = (
        stage1_inert + stage2_inert + x7 + stage3_inert + x11 + x13 + payload
    ) / (
        stage1_inert + x3 + stage2_inert + x7 + stage3_inert + x11 + x13 + payload
    )
    mf2 = (
        stage2_inert + stage3_inert + x11 + x13 + payload
    ) / (
        stage2_inert + x7 + stage3_inert + x11 + x13 + payload
    )
    mf3 = (
        stage3_inert + x13 + payload
    ) / (
        stage3_inert + x11 + x13 + payload
    )

    stage1_cost = (
        sp.Float(185214.0)
        * (x1 ** sp.Float(0.3322))
        * (mf1 ** sp.Float(-1.5935))
        * (x3 ** sp.Float(0.2362))
        * (x4 ** sp.Float(0.1079))
        * (sp.Float(5.0) ** sp.Float(0.1616))
        * (sp.Float(10.0) ** sp.Float(-5.10))
    )
    stage1_cost = stage1_cost + (
        sp.Float(0.2085) * ((sp.Float(0.2) * x2) / (sp.Float(10.0) ** sp.Float(3.0)))
        + sp.Float(2.509) * (((sp.Float(0.2) * x2) / (sp.Float(10.0) ** sp.Float(3.0))) ** sp.Float(0.736))
        + sp.Float(0.9744) * (((sp.Float(0.2) * x2) / (sp.Float(10.0) ** sp.Float(3.0))) ** sp.Float(-0.229))
    ) * (sp.Float(50.0) ** sp.Float(0.93))

    stage2_cost = (
        sp.Float(185214.0)
        * (x5 ** sp.Float(0.3322))
        * (mf2 ** sp.Float(-1.5935))
        * (x7 ** sp.Float(0.2362))
        * (x8 ** sp.Float(0.1079))
        * (sp.Float(5.0) ** sp.Float(0.1616))
        * (sp.Float(10.0) ** sp.Float(-5.10))
    )
    stage2_cost = stage2_cost + (
        sp.Float(0.2085) * ((sp.Float(0.2) * x6) / (sp.Float(10.0) ** sp.Float(3.0)))
        + sp.Float(2.509) * (((sp.Float(0.2) * x6) / (sp.Float(10.0) ** sp.Float(3.0))) ** sp.Float(0.736))
        + sp.Float(0.9744) * (((sp.Float(0.2) * x6) / (sp.Float(10.0) ** sp.Float(3.0))) ** sp.Float(-0.229))
    ) * (sp.Float(50.0) ** sp.Float(0.93))

    stage3_cost = (
        sp.Float(185214.0)
        * (x9 ** sp.Float(0.3322))
        * (mf3 ** sp.Float(-1.5935))
        * (x11 ** sp.Float(0.2362))
        * (x12 ** sp.Float(0.1079))
        * (sp.Float(1.0) ** sp.Float(0.1616))
        * (sp.Float(10.0) ** sp.Float(-5.10))
    )
    stage3_cost = stage3_cost + (
        sp.Float(0.0705) * (x10 / (sp.Float(10.0) ** sp.Float(2.0)))
        - sp.Float(0.1807) * ((x10 / (sp.Float(10.0) ** sp.Float(2.0))) ** sp.Float(-1.33))
        + sp.Float(166.87) * ((x10 / (sp.Float(10.0) ** sp.Float(2.0))) ** sp.Float(0.498))
    ) * (sp.Float(10.0) ** sp.Float(-0.07))

    instrument_cost = (
        sp.Float(15822.0)
        * ((x13 * (sp.Float(10.0) ** sp.Float(3.0))) ** sp.Float(0.786))
        * (sp.Float(10.0) ** sp.Float(-5.10))
    )
    launch_cost = sp.Float(85.0) * (((sp.Float(3.0) * (x3 + x7 + x11)) / sp.Float(1000.0)) ** sp.Float(0.460))
    objective_expr = sp.simplify(stage1_cost + stage2_cost + stage3_cost + instrument_cost + launch_cost)

    stage1_weight = (
        sp.Float(2.0) * x1
        + x3
        + sp.Float(5.0 / 3.0) * x5
        + x7
        + sp.Float(10.0 / 7.0) * x9
        + x11
        + x13
        + payload
    )
    constraint_exprs = (
        sp.Float(24.0) * x1 - x3,
        x3 - sp.Float(32.0) * x1,
        sp.Float(240.0) - sp.Float(200.0) * x2 / x3,
        sp.Float(200.0) * x2 / x3 - sp.Float(320.0),
        sp.Float(0.2) - x2 / stage1_weight,
        x2 / stage1_weight - sp.Float(5.0),
        sp.Float(50.0 / 3.0) * x5 - x7,
        sp.Float(240.0) - sp.Float(250.0) * x6 / x7,
        sp.Float(250.0) * x6 / x7 - sp.Float(310.0),
        sp.Float(10.0) * x9 - x11,
        x11 - sp.Float(90.0 / 7.0) * x9,
        sp.Float(300.0) - sp.Float(300.0) * x10 / x11,
        sp.Float(300.0) * x10 / x11 - sp.Float(375.0),
    )

    _, objective_gradient = sympy_grad_lambdas(objective_expr, symbols)
    _, objective_hessian = sympy_hessian_lambdas(objective_expr, symbols)
    _, constraint_jacobian = sympy_constraint_jacobian_lambdas(constraint_exprs, symbols)
    _, constraint_hessian = sympy_constraint_hessian_lambdas(constraint_exprs, symbols)
    return {
        "symbols": symbols,
        "objective_expr": objective_expr,
        "constraint_exprs": constraint_exprs,
        "objective_gradient": objective_gradient,
        "objective_hessian": objective_hessian,
        "constraint_jacobian": constraint_jacobian,
        "constraint_hessian": constraint_hessian,
    }


def _synchronize_if_needed(device: torch.device | str | None) -> None:
    if device is None:
        return
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved_device)


def _evaluate_constraints_at_point(problem: dict[str, object], point):
    if point is None:
        return None
    constraints = problem["constraints"]
    return constraints(point)


def _build_paper_final_interval_box(*, dtype, device=None) -> IntervalTensor:
    lower = torch.tensor(PAPER_FINAL_INTERVAL_LOWER, dtype=dtype, device=device)
    upper = torch.tensor(PAPER_FINAL_INTERVAL_UPPER, dtype=dtype, device=device)
    return IntervalTensor(lower, upper)


def _unpack_interval_box(box: IntervalTensor):
    return tuple(
        IntervalTensor(box.lower[i], box.upper[i])
        for i in range(box.lower.numel())
    )


def build_problem_setup():
    dtype = torch.get_default_dtype()
    domain = IntervalTensor(
        torch.tensor(LOWER_BOUNDS, dtype=dtype),
        torch.tensor(UPPER_BOUNDS, dtype=dtype),
    )
    reference_solution = torch.tensor(REFERENCE_SOLUTION, dtype=dtype)
    paper_final_interval_box = _build_paper_final_interval_box(dtype=dtype)
    symbolic = _symbolic_moon_landing_artifacts()
    return {
        "domain": domain,
        "interval_cost": moon_landing_objective,
        "constraints": moon_landing_constraints,
        "integer_indices": INTEGER_INDICES,
        "objective_gradient": symbolic["objective_gradient"],
        "objective_hessian": symbolic["objective_hessian"],
        "constraint_jacobian": symbolic["constraint_jacobian"],
        "constraint_hessian": symbolic["constraint_hessian"],
        "known_solution": reference_solution,
        "paper_final_interval_box": paper_final_interval_box,
        "known_objective_interval": PUBLISHED_OBJECTIVE_INTERVAL,
        "paper_title": PAPER_TITLE,
        "case_study_name": CASE_STUDY_NAME,
    }


def solve_moon_landing(
    *,
    optimizer_rule: str = OPTIMIZER_RULE,
    max_iterations: int = MAX_ITERATIONS,
    return_lower_bound: bool = True,
    return_info: bool = True,
):
    problem = build_problem_setup()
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
        hessian_fn=problem["objective_hessian"],
        constraint_jacobian_fn=problem["constraint_jacobian"],
        constraint_hessian_fn=problem["constraint_hessian"],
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
        sampling_batch_target_bytes=SAMPLING_BATCH_TARGET_BYTES,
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
        info["returned_point_constraints"] = _evaluate_constraints_at_point(problem, point)
        info["optimization_time_seconds"] = optimization_time_seconds
        return point, value, lower_bound, info

    point, value, info = result
    info = {} if info is None else dict(info)
    info["returned_point_constraints"] = _evaluate_constraints_at_point(problem, point)
    info["optimization_time_seconds"] = optimization_time_seconds
    return point, value, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--optimizer-rule", choices=("points", "newton"), default=OPTIMIZER_RULE)
    args = parser.parse_args()

    device = configure_runtime(args.device)
    problem = build_problem_setup()
    known = problem["known_solution"].to(device=device)
    known_value = problem["interval_cost"](known)
    known_constraints = problem["constraints"](known)
    paper_final_interval_box = IntervalTensor(
        problem["paper_final_interval_box"].lower.to(device=device),
        problem["paper_final_interval_box"].upper.to(device=device),
    )
    paper_final_interval_constraints = problem["constraints"](
        _unpack_interval_box(paper_final_interval_box)
    )

    print("moon_landing benchmark")
    print("  note: the referenced paper's actual case study is a launch vehicle design NLP")
    print(f"  paper: {problem['paper_title']}")
    print(f"  case study: {problem['case_study_name']}")
    print(f"  device: {device}")
    print(
        "  published objective interval: "
        f"[{problem['known_objective_interval'][0]:.3f}, {problem['known_objective_interval'][1]:.3f}]"
    )
    print(f"  objective at reference point: {known_value.item():.15f}")
    print(f"  max constraint value at reference point: {torch.max(known_constraints).item():.6e}")
    print(
        "  paper final interval box lower bounds: "
        f"{paper_final_interval_box.lower}"
    )
    print(
        "  paper final interval box upper bounds: "
        f"{paper_final_interval_box.upper}"
    )
    print(
        "  interval constraint lower bounds over paper final interval box: "
        f"{paper_final_interval_constraints.lower}"
    )
    print(
        "  interval constraint upper bounds over paper final interval box: "
        f"{paper_final_interval_constraints.upper}"
    )
    print(
        "  worst-case constraint upper bound over paper final interval box: "
        f"{torch.max(paper_final_interval_constraints.upper).item():.6e}"
    )

    point, value, lower_bound, info = solve_moon_landing(
        optimizer_rule=args.optimizer_rule,
        max_iterations=args.max_iterations,
        return_lower_bound=True,
        return_info=True,
    )
    print(f"  returned point: {point}")
    print(f"  objective value: {value.item():.15f}")
    print(f"  lower bound: {lower_bound.item():.15f}")
    returned_constraints = info.get("returned_point_constraints")
    if returned_constraints is not None:
        print(f"  constraint values at returned point: {returned_constraints}")
        print(
            "  max constraint value at returned point: "
            f"{torch.max(returned_constraints).item():.6e}"
        )
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  optimizer rule: {args.optimizer_rule}")
    if info.get("newton_stats") is not None:
        print(f"  newton stats: {info['newton_stats']}")
    print(f"  optimization time (s): {info['optimization_time_seconds']:.6f}")


if __name__ == "__main__":
    main()
