"""Entry point for the MINLPLib `eq6_1` benchmark."""

from __future__ import annotations

import argparse

import torch

from interval_analysis import IntervalTensor
from MINLP import optimize
from utils import stack_symbolic_outputs

VARIABLE_NAMES = tuple(f"x{i}" for i in range(1, 17))
INTEGER_INDICES = ()
MINLPLIB_INSTANCE_URL = "https://www.minlplib.org/eq6_1.html"
KNOWN_BEST_OBJECTIVE = 670.69411040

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

PAIRWISE_DISTANCE_LOWER_BOUNDS = (
    (0, 1, 2.995353),
    (0, 2, 2.532248),
    (0, 3, 2.638959),
    (0, 4, 2.638959),
    (0, 5, 2.121321),
    (0, 6, 1.914214),
    (0, 7, 2.828428),
    (1, 2, 2.699173),
    (1, 3, 2.805884),
    (1, 4, 2.805884),
    (1, 5, 2.288246),
    (1, 6, 2.081139),
    (1, 7, 2.995353),
    (2, 3, 2.342779),
    (2, 4, 2.342779),
    (2, 5, 1.825141),
    (2, 6, 1.618034),
    (2, 7, 2.532248),
    (3, 4, 2.44949),
    (3, 5, 1.931852),
    (3, 6, 1.724745),
    (3, 7, 2.638959),
    (4, 5, 1.931852),
    (4, 6, 1.724745),
    (4, 7, 2.638959),
    (5, 6, 1.207107),
    (5, 7, 2.121321),
    (6, 7, 1.914214),
)

ABSOLUTE_BOUNDS = (
    1.210786,
    1.043861,
    1.506966,
    1.400255,
    1.400255,
    1.917893,
    2.125,
    1.210786,
    3.710786,
    3.543861,
    4.006966,
    3.900255,
    3.900255,
    4.417893,
    4.625,
    3.710786,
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


def eq6_1_objective(x):
    """Objective for MINLPLib instance `eq6_1`."""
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
    ) = x

    expression = (
        10.0 * x2 * x1
        - 18.0 * (x1 ** 2)
        - 14.0 * (x2 ** 2)
        - 18.0 * (x9 ** 2)
        + 10.0 * x10 * x9
        - 14.0 * (x10 ** 2)
        + 4.0 * x3 * x1
        + 6.0 * x3 * x2
        - 10.0 * (x3 ** 2)
        + 4.0 * x11 * x9
        + 6.0 * x11 * x10
        - 10.0 * (x11 ** 2)
        + 8.0 * x4 * x1
        - 23.0 * (x4 ** 2)
        + 8.0 * x12 * x9
        - 23.0 * (x12 ** 2)
        + 2.0 * x5 * x1
        + 4.0 * x5 * x2
        + 10.0 * x5 * x4
        - 18.0 * (x5 ** 2)
        + 2.0 * x13 * x9
        + 4.0 * x13 * x10
        + 10.0 * x13 * x12
        - 18.0 * (x13 ** 2)
        + 4.0 * x6 * x2
        + 4.0 * x6 * x4
        + 20.0 * x6 * x5
        - 20.0 * (x6 ** 2)
        + 4.0 * x14 * x10
        + 4.0 * x14 * x12
        + 20.0 * x14 * x13
        - 20.0 * (x14 ** 2)
        + 12.0 * x8 * x1
        + 10.0 * x8 * x3
        + 20.0 * x8 * x4
        + 2.0 * x8 * x6
        - 32.0 * (x8 ** 2)
        + 12.0 * x16 * x9
        + 10.0 * x16 * x11
        + 20.0 * x16 * x12
        + 2.0 * x16 * x14
        - 32.0 * (x16 ** 2)
        + 4.0 * x7 * x2
        + 4.0 * x7 * x4
        + 10.0 * x7 * x6
        + 20.0 * x7 * x8
        - 19.0 * (x7 ** 2)
        + 4.0 * x15 * x10
        + 4.0 * x15 * x12
        + 10.0 * x15 * x14
        + 20.0 * x15 * x16
        - 19.0 * (x15 ** 2)
    )
    return -expression


def eq6_1_constraints(x):
    """Return the `eq6_1` constraints in the solver's `g(x) <= 0` form."""
    xs = x[:8]
    ys = x[8:]
    values = tuple(
        distance_lb - torch.sqrt((xs[i] - xs[j]) ** 2 + (ys[i] - ys[j]) ** 2)
        for i, j, distance_lb in PAIRWISE_DISTANCE_LOWER_BOUNDS
    )
    return stack_symbolic_outputs(values, x)


def build_problem_setup():
    """Build the `eq6_1` problem in the format expected by `MINLP.optimize`."""
    upper = torch.tensor(ABSOLUTE_BOUNDS, dtype=torch.get_default_dtype())
    lower = -upper
    domain = IntervalTensor(lower, upper)
    return {
        "domain": domain,
        "interval_cost": eq6_1_objective,
        "constraints": eq6_1_constraints,
        "integer_indices": INTEGER_INDICES,
        "known_objective": KNOWN_BEST_OBJECTIVE,
        "instance_url": MINLPLIB_INSTANCE_URL,
    }


def solve_eq6_1(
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
    """Run the local MINLP solver on `eq6_1`."""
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
    """Parse runtime configuration for the `eq6_1` benchmark entrypoint."""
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

    print("eq6_1 benchmark")
    print(f"  device: {device}")
    print(f"  bound method: {args.bound_method}")
    print(f"  source: {problem['instance_url']}")
    print(f"  best published objective (MINLPLib): {problem['known_objective']:.10f}")

    point, value, lower_bound, info = solve_eq6_1(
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
        "  objective gap vs MINLPLib best published point: "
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
