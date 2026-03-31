"""Entry point for the MINLPLib `kriging_peaks-full010` benchmark."""

from __future__ import annotations

import argparse

import torch

from interval_analysis import IntervalTensor
from MINLP import optimize
from utils import stack_symbolic_outputs

VARIABLE_NAMES = tuple(f"x{i}" for i in range(1, 27))
INTEGER_INDICES = ()
MINLPLIB_INSTANCE_URL = "https://www.minlplib.org/kriging_peaks-full010.html"
KNOWN_BEST_OBJECTIVE = 0.291120782173534
KNOWN_GLOBAL_SOLUTION = (
    -2.169611849568590,
    0.295734621146953,
    0.138398025071902,
    0.549289103524492,
    19.930634921610601,
    0.000524051391253,
    25.530144352111900,
    0.000174480552561,
    6.224673324854990,
    0.016434368383259,
    31.271860117128799,
    0.000062494129481,
    38.872688308131004,
    0.000018042097222,
    0.089556691681063,
    0.239020861288090,
    0.402431656080567,
    0.191935550589119,
    3.736894978292080,
    0.039328047117720,
    12.759617437673100,
    0.002637899868578,
    0.361203064499411,
    0.197210931738392,
    -0.234092920072322,
    0.291120782173534,
)

EPSILON = 1e-3
MAX_CONSTRAINT_VIOLATION = 1e-8
BOUND_METHOD = "interval"
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = EPSILON
FRONTIER_SPAN_TOLERANCE = EPSILON
INITIAL_SPLIT_DIMENSIONS = 8
SPLIT_DIMENSIONS = 1
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "golden"
TOP_K_BOXES = 1500
NPOINTS = 1000
MAX_ITERATIONS = 200000
SAMPLING_BATCH_TARGET_BYTES = 0
LOG_EVERY = 0
LOG_FULL_VARIABLE_SPANS = False

SQUARED_DISTANCE_POINTS = (
    (0.694030125231034, 0.095158202540104),
    (0.768324435572052, 0.279169765904797),
    (0.449417796221557, 0.690399166851636),
    (0.835653234585859, 0.819274707641782),
    (0.916115262788179, 0.417060019884486),
    (0.175655940777394, 0.577517381141589),
    (0.210585980433571, 0.162363431410791),
    (0.379111099961924, 0.374896738086211),
    (0.58269047049772, 0.958984274331446),
    (0.064807191405694, 0.720400711043696),
)

KERNEL_LINEAR_WEIGHTS = (
    -0.554050919391022,
    -0.182361458467212,
    1.70198363249747,
    -0.15810145595015,
    -0.149505342468411,
    -0.88102258631443,
    -0.215467740313008,
    0.85857179829172,
    -0.171283188932011,
    -0.218571179976833,
)

ABSOLUTE_UPPER_BOUNDS = (
    3.0,
    3.0,
    1.0,
    1.0,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
    1.0e7,
)

LOWER_BOUNDS = (
    -3.0,
    -3.0,
    -1.0,
    -1.0,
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
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -1.0e7,
    -1.0e7,
)


def configure_runtime(device: str = "auto") -> torch.device:
    """Apply benchmark runtime defaults in one place."""
    torch.use_deterministic_algorithms(False)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    torch.backends.cudnn.deterministic = False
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


def _kernel_value(z):
    sqrt_z = torch.sqrt(z)
    return (
        0.256658143048259
        * (1.0 + 2.23606797749979 * sqrt_z + 1.66666666666667 * z)
        * torch.exp(-2.23606797749979 * sqrt_z)
    )


def kriging_peaks_full010_objective(x):
    """Objective for MINLPLib instance `kriging_peaks-full010`."""
    return x[25]


def _equality_residuals(x):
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
        x19,
        x20,
        x21,
        x22,
        x23,
        x24,
        x25,
        x26,
    ) = x

    residuals = [
        x3 - (x1 / 6.0) - 0.5,
        x4 - (x2 / 6.0) - 0.5,
    ]

    quadratic_variables = (x5, x7, x9, x11, x13, x15, x17, x19, x21, x23)
    kernel_variables = (x6, x8, x10, x12, x14, x16, x18, x20, x22, x24)
    for (px, py), quadratic_var, kernel_var in zip(
        SQUARED_DISTANCE_POINTS,
        quadratic_variables,
        kernel_variables,
    ):
        squared_distance = (
            64.2558879895505 * ((px - x3) ** 2)
            + 0.451453304154821 * ((py - x4) ** 2)
        )
        residuals.append(squared_distance - quadratic_var)
        residuals.append(_kernel_value(quadratic_var) - kernel_var)

    residuals.append(
        sum(
            weight * variable
            for weight, variable in zip(
                KERNEL_LINEAR_WEIGHTS,
                kernel_variables,
            )
        )
        - x25
    )
    residuals.append(1.86360571672641 * x25 - x26 + 0.727377686265491)
    return tuple(residuals)


def kriging_peaks_full010_constraints(x):
    """Return equality constraints as paired `g(x) <= 0` inequalities."""
    residuals = _equality_residuals(x)
    values = residuals + tuple(-value for value in residuals)
    return stack_symbolic_outputs(values, x)


def build_problem_setup():
    """Build the `kriging_peaks-full010` problem for `MINLP.optimize`."""
    dtype = torch.float64
    lower = torch.tensor(LOWER_BOUNDS, dtype=dtype)
    upper = torch.tensor(ABSOLUTE_UPPER_BOUNDS, dtype=dtype)
    domain = IntervalTensor(lower, upper)
    known_solution = torch.tensor(
        KNOWN_GLOBAL_SOLUTION,
        dtype=dtype,
    )
    return {
        "domain": domain,
        "interval_cost": kriging_peaks_full010_objective,
        "constraints": kriging_peaks_full010_constraints,
        "integer_indices": INTEGER_INDICES,
        "known_solution": known_solution,
        "known_objective": KNOWN_BEST_OBJECTIVE,
        "instance_url": MINLPLIB_INSTANCE_URL,
    }


def solve_kriging_peaks_full010(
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
    return_lower_bound: bool = True,
    return_info: bool = True,
):
    """Run the local MINLP solver on `kriging_peaks-full010`."""
    problem = build_problem_setup()
    resolved_sampling_batch_target_bytes = (
        None
        if sampling_batch_target_bytes is None or int(sampling_batch_target_bytes) <= 0
        else int(sampling_batch_target_bytes)
    )
    return optimize(
        problem["domain"],
        problem["interval_cost"],
        problem["constraints"],
        integer_indices=problem["integer_indices"],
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


def parse_args():
    """Parse runtime configuration for the benchmark entrypoint."""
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


def main():
    """Run the benchmark and report the solver's status."""
    args = parse_args()
    device = configure_runtime(args.device)
    problem = build_problem_setup()

    known_point = problem["known_solution"].to(device=device)
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)

    print("kriging_peaks-full010 benchmark")
    print(f"  device: {device}")
    print(f"  bound method: {args.bound_method}")
    print(f"  source: {problem['instance_url']}")
    print(f"  known objective (MINLPLib): {problem['known_objective']:.15f}")
    print(
        "  objective from local implementation at known point: "
        f"{known_value.item():.15f}"
    )
    print(
        "  max constraint value at known point (should be <= 0): "
        f"{torch.max(known_constraints).item():.6e}"
    )

    point, value, lower_bound, info = solve_kriging_peaks_full010(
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
        return_lower_bound=True,
        return_info=True,
    )

    print("\nsolver result")
    print(f"  bound method: {info['bound_method']}")
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  certified: {info['certified']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  active boxes remaining: {info['active_boxes']}")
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

    print(f"  incumbent objective: {value.item():.15f}")
    print(f"  lower bound: {lower_bound.item():.15f}")
    print(
        "  objective gap vs MINLPLib best known: "
        f"{(value.item() - problem['known_objective']):.6e}"
    )
    print(
        "  max constraint value (should be <= 0): "
        f"{torch.max(constraint_values).item():.6e}"
    )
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
