"""Entry point for the MINLPLib `chimera_mgw-c8-507-onc8-01` benchmark."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimizer.MINLP import optimize
from interval_analysis import IntervalTensor
if __package__ in (None, ""):
    from examples.chimera_mgw_c8_507_onc8_common import (
        INTEGER_INDICES,
        LOWER_BOUNDS,
        NUM_VARIABLES,
        UPPER_BOUNDS,
        build_binary_solution,
        build_reference_pyomo_model as _build_reference_pyomo_model,
        chimera_minimization_objective,
        evaluate_reference_pyomo_objective,
        instance_data,
    )
else:
    from .chimera_mgw_c8_507_onc8_common import (
        INTEGER_INDICES,
        LOWER_BOUNDS,
        NUM_VARIABLES,
        UPPER_BOUNDS,
        build_binary_solution,
        build_reference_pyomo_model as _build_reference_pyomo_model,
        chimera_minimization_objective,
        evaluate_reference_pyomo_objective,
        instance_data,
    )

BENCHMARK_NAME = "chimera_mgw-c8-507-onc8-01"
MINLPLIB_INSTANCE_URL = "https://www.minlplib.org/chimera_mgw-c8-507-onc8-01.html"
MINLPLIB_PYOMO_URL = "https://www.minlplib.org/py/chimera_mgw-c8-507-onc8-01.py"
OBJECTIVE_SENSE = "max"

_INSTANCE_DATA = instance_data("01")
_ENCODED_SIGNS = _INSTANCE_DATA["signs_b85"]
BEST_PRIMAL_OBJECTIVE = float(_INSTANCE_DATA["best_primal_objective"])
KNOWN_OBJECTIVE = -BEST_PRIMAL_OBJECTIVE
KNOWN_SOLUTION_ONES = tuple(int(idx) for idx in _INSTANCE_DATA["known_solution_ones"])

EPSILON = 1e-3
MAX_CONSTRAINT_VIOLATION = 0
BOUND_METHOD = "interval"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = EPSILON
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 14
SPLIT_DIMENSIONS = 1
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
TOP_K_BOXES = 10000
NPOINTS = 10
MAX_ITERATIONS = 200000
SAMPLING_BATCH_TARGET_BYTES = 10000000000000000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False


def configure_runtime(device: str = "auto") -> torch.device:
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    resolved = "cuda:0" if device == "auto" and torch.cuda.is_available() else device
    resolved = "cpu" if resolved == "auto" else resolved
    resolved_device = torch.device(resolved)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {resolved!r}, but CUDA is not available.")
    if hasattr(torch, "set_default_device"):
        torch.set_default_device(str(resolved_device))
    return resolved_device


def chimera_mgw_c8_507_onc8_01_objective(x):
    return chimera_minimization_objective(x, encoded_signs=_ENCODED_SIGNS)


def build_reference_pyomo_model():
    return _build_reference_pyomo_model(model_name=BENCHMARK_NAME, encoded_signs=_ENCODED_SIGNS)


def build_problem_setup(*, device: torch.device | str | None = None):
    tensor_kwargs = {"dtype": torch.get_default_dtype()}
    if device is not None:
        tensor_kwargs["device"] = torch.device(device)
    domain = IntervalTensor(
        torch.tensor(LOWER_BOUNDS, **tensor_kwargs),
        torch.tensor(UPPER_BOUNDS, **tensor_kwargs),
    )
    known_solution = build_binary_solution(KNOWN_SOLUTION_ONES, **tensor_kwargs)
    return {
        "domain": domain,
        "interval_cost": chimera_mgw_c8_507_onc8_01_objective,
        "constraints": None,
        "integer_indices": INTEGER_INDICES,
        "known_solution": known_solution,
        "known_objective": KNOWN_OBJECTIVE,
        "known_official_objective": BEST_PRIMAL_OBJECTIVE,
        "pyomo_model_builder": build_reference_pyomo_model,
    }


def solve_chimera_mgw_c8_507_onc8_01(
    *,
    max_iterations: int = MAX_ITERATIONS,
    device: torch.device | str | None = None,
    return_lower_bound: bool = True,
    return_info: bool = True,
):
    problem = build_problem_setup(device=device)
    solve_device = problem["domain"].lower.device
    if solve_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(solve_device)
    start_time = time.perf_counter()
    result = optimize(
        problem["domain"],
        problem["interval_cost"],
        problem["constraints"],
        integer_indices=problem["integer_indices"],
        epsilon=EPSILON,
        relative_gap_tolerance=RELATIVE_GAP_TOLERANCE,
        box_width_tolerance=BOX_WIDTH_TOLERANCE,
        frontier_span_tolerance=FRONTIER_SPAN_TOLERANCE,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        bound_method=BOUND_METHOD,
        initial_split_dimensions=INITIAL_SPLIT_DIMENSIONS,
        split_dimensions=SPLIT_DIMENSIONS,
        split_points=SPLIT_POINTS,
        initial_split_points=INITIAL_SPLIT_POINTS,
        initial_split_strategy=INITIAL_SPLIT_STRATEGY,
        split_strategy=SPLIT_STRATEGY,
        top_k_boxes=TOP_K_BOXES,
        npoints=NPOINTS,
        max_iterations=max_iterations,
        sampling_batch_target_bytes=SAMPLING_BATCH_TARGET_BYTES,
        log_every=LOG_EVERY,
        log_full_variable_spans=LOG_FULL_VARIABLE_SPANS,
        return_lower_bound=return_lower_bound,
        return_info=return_info,
    )
    if solve_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(solve_device)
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
    problem = build_problem_setup(device=device)
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    pyomo_value_at_reference = evaluate_reference_pyomo_objective(
        encoded_signs=_ENCODED_SIGNS,
        solution=known_point,
        model_name=BENCHMARK_NAME,
    )

    print(BENCHMARK_NAME)
    print(f"  source: {MINLPLIB_INSTANCE_URL}")
    print(f"  official Pyomo model: {MINLPLIB_PYOMO_URL}")
    print(f"  variables: {NUM_VARIABLES} binary")
    print(f"  device: {device}")
    print(f"  official best primal objective: {BEST_PRIMAL_OBJECTIVE:.15f}")
    print(f"  transformed minimization objective at reference point: {known_value.item():.15f}")
    print(f"  official maximization objective at reference point: {-known_value.item():.15f}")
    print(f"  Pyomo objective at reference point: {pyomo_value_at_reference:.15f}")

    point, value, lower_bound, info = solve_chimera_mgw_c8_507_onc8_01(
        device=device,
        max_iterations=args.max_iterations,
        return_lower_bound=True,
        return_info=True,
    )
    print(f"  returned point: {point}")
    print(f"  transformed minimization objective: {value.item():.15f}")
    print(f"  official maximization objective: {-value.item():.15f}")
    print(f"  transformed lower bound: {lower_bound.item():.15f}")
    print(f"  official upper bound from transformed lower bound: {-lower_bound.item():.15f}")
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  optimization time (s): {info['optimization_time_seconds']:.6f}")


if __name__ == "__main__":
    main()
