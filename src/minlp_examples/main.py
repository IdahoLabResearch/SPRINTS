"""Run the curated minlp_examples benchmark suite."""
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from minlp_examples.adapter import build_problem_setup
from minlp_examples.catalog import BENCHMARK_SPECS, benchmark_by_name, benchmark_spec_by_name
from optimizer.MINLP import optimize

BOUND_METHOD = "affine"
EPSILON = 1e-3
MAX_CONSTRAINT_VIOLATION = 1e-10
RELATIVE_GAP_TOLERANCE = EPSILON
BOX_WIDTH_TOLERANCE = 1e-16
FRONTIER_SPAN_TOLERANCE = 1e-8
INITIAL_SPLIT_DIMENSIONS = 17
SPLIT_DIMENSIONS = 7
SPLIT_POINTS = 1
INITIAL_SPLIT_POINTS = 1
TOP_K_BOXES = 30000
NPOINTS = 1000
MAX_ITERATIONS = 1000000000
SAMPLING_BATCH_TARGET_BYTES = 1000000000
LOG_EVERY = 1
LOG_FULL_VARIABLE_SPANS = False
REQUIRE_AFFINE_NO_INTERVAL_FALLBACK = True
FAMILY_CHOICES = tuple(dict.fromkeys(spec.source_family for spec in BENCHMARK_SPECS))


def configure_runtime(device: str = "auto") -> torch.device:
    """Apply deterministic runtime defaults once for the suite."""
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


def _synchronize_if_needed(device: torch.device | str | None) -> None:
    if device is None:
        return
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved_device)


def _max_constraint_violation(constraints, point: torch.Tensor | None) -> float | None:
    if constraints is None or point is None:
        return None
    values = constraints(point)
    if isinstance(values, IntervalTensor):
        return float(torch.max(values.upper).item())
    return float(torch.max(values).item())


def _select_benchmark_specs(names: list[str] | None, family: str | None):
    if names:
        selected = tuple(benchmark_spec_by_name(name) for name in names)
    else:
        selected = BENCHMARK_SPECS
    if family is None:
        return selected
    return tuple(spec for spec in selected if spec.source_family == family)


def _format_lower_bound_certificate(certificate: dict[str, object] | None) -> str | None:
    if certificate is None:
        return None
    label = certificate.get("certificate_label")
    if label is None:
        return None
    pieces = [str(label)]
    evaluation_count = certificate.get("evaluation_count")
    if evaluation_count is not None:
        pieces.append(f"evaluations={int(evaluation_count)}")
    final_result_affine_count = certificate.get("final_result_affine_count")
    if final_result_affine_count is not None and evaluation_count is not None:
        pieces.append(
            "final_affine_results="
            f"{int(final_result_affine_count)}/{int(evaluation_count)}"
        )
    fallback_event_count = certificate.get("fallback_event_count")
    if fallback_event_count is not None:
        pieces.append(f"fallback_events={int(fallback_event_count)}")
    return ", ".join(pieces)


def _run_one_benchmark(
    spec,
    *,
    device: torch.device,
    shared_solver_settings: dict[str, object],
    skip_optimize: bool,
):
    setup_start = time.perf_counter()
    benchmark = benchmark_by_name(spec.name)
    problem = build_problem_setup(benchmark)
    setup_elapsed = time.perf_counter() - setup_start
    domain = IntervalTensor(
        problem["domain"].lower.to(device=device),
        problem["domain"].upper.to(device=device),
    )
    constraints = problem["constraints"]
    known_solution = problem["known_solution"]
    if known_solution is not None:
        known_solution = known_solution.to(device=device)

    print(benchmark.name)
    print(f"  source: {problem['instance_url']}")
    print(f"  reference implementation: {problem['pyomo_url']}")
    print(f"  problem type: {problem['problem_type']}")
    print(f"  operators: {problem['objective_operands']}")
    if len(benchmark.variable_names) == len(problem["full_variable_names"]):
        print(f"  variables: {len(benchmark.variable_names)}")
    else:
        print(
            f"  variables: {len(benchmark.variable_names)} reduced "
            f"(from {len(problem['full_variable_names'])})"
        )
    print(f"  raw constraints: {benchmark.full_constraint_count}")
    print(f"  reduced normalized constraints: {len(problem['constraint_names'])}")
    print(f"  exact equalities: {benchmark.equality_constraint_count}")
    print(f"  integer indices: {len(problem['integer_indices'])}")
    print(f"  setup time (s): {setup_elapsed:.6f}")
    if problem["eliminated_variable_names"]:
        substitutions = ", ".join(
            f"{item.variable_name} <- {item.constraint_name}"
            for item in problem["equality_substitutions"]
        )
        print(f"  equality substitutions: {substitutions}")

    if known_solution is not None:
        known_value = benchmark.interval_cost(known_solution)
        known_residual = _max_constraint_violation(constraints, known_solution)
        print(f"  official objective at reference point: {problem['known_official_objective']}")
        print(f"  minimization objective at reference point: {float(known_value.item()):.15f}")
        if known_residual is not None:
            print(f"  max constraint value at reference point: {known_residual:.6e}")

    if skip_optimize:
        return {
            "name": benchmark.name,
            "status": "skipped",
            "termination_reason": "skip_optimize",
            "objective": None,
            "lower_bound": None,
        }

    _synchronize_if_needed(device)
    start_time = time.perf_counter()
    result = optimize(
        domain,
        benchmark.interval_cost,
        constraints,
        integer_indices=problem["integer_indices"],
        grad_fn=None,
        epsilon=shared_solver_settings["epsilon"],
        relative_gap_tolerance=shared_solver_settings["relative_gap_tolerance"],
        box_width_tolerance=shared_solver_settings["box_width_tolerance"],
        frontier_span_tolerance=shared_solver_settings["frontier_span_tolerance"],
        max_constraint_violation=shared_solver_settings["max_constraint_violation"],
        bound_method=shared_solver_settings["bound_method"],
        split_dimensions=shared_solver_settings["split_dimensions"],
        split_points=shared_solver_settings["split_points"],
        initial_split_dimensions=shared_solver_settings["initial_split_dimensions"],
        initial_split_points=shared_solver_settings["initial_split_points"],
        top_k_boxes=shared_solver_settings["top_k_boxes"],
        npoints=shared_solver_settings["npoints"],
        sampling_batch_target_bytes=shared_solver_settings["sampling_batch_target_bytes"],
        log_every=shared_solver_settings["log_every"],
        log_full_variable_spans=shared_solver_settings["log_full_variable_spans"],
        return_lower_bound=True,
        return_info=True,
        max_iterations=shared_solver_settings["max_iterations"],
        require_affine_no_interval_fallback=shared_solver_settings["require_affine_no_interval_fallback"],
    )
    _synchronize_if_needed(device)
    elapsed = time.perf_counter() - start_time

    point, value, lower_bound, info = result
    if not isinstance(point, int):
        point = point.to(device=device)
    returned_residual = None if isinstance(point, int) else _max_constraint_violation(constraints, point)
    reported_value_kind = info.get("reported_value_kind")
    reported_interval_lower = info.get("reported_objective_interval_lower")
    reported_interval_upper = info.get("reported_objective_interval_upper")
    lower_bound_certificate = info.get("lower_bound_certificate")
    affine_trace = info.get("affine_lower_bound_trace")

    print(f"  returned point type: {type(point).__name__}")
    if reported_value_kind == "incumbent":
        print(f"  objective value: {float(value.item()):.15f}")
    elif reported_value_kind == "frontier_recovered_feasible_point":
        print(f"  recovered frontier objective value: {float(value.item()):.15f}")
    elif reported_value_kind == "frontier_hull_interval":
        print(
            "  objective interval over the collapsed frontier hull: "
            f"[{float(reported_interval_lower.item()):.15f}, {float(reported_interval_upper.item()):.15f}]"
        )
    elif reported_value_kind == "frontier_interval_upper_conditional":
        print("  no feasible incumbent was found")
        print(
            "  conditional objective interval over the terminal frontier: "
            f"[{float(reported_interval_lower.item()):.15f}, {float(reported_interval_upper.item()):.15f}]"
        )
    elif reported_value_kind == "infeasible":
        print("  no feasible region remained on the terminal frontier")
    else:
        print("  no feasible incumbent or frontier objective interval was found")
    print(f"  lower bound: {float(lower_bound.item()):.15f}")
    certificate_line = _format_lower_bound_certificate(lower_bound_certificate)
    if certificate_line is not None:
        print(f"  lower-bound certificate: {certificate_line}")
    if affine_trace is not None and affine_trace.get("fallback_reasons"):
        reasons = ", ".join(
            f"{name}={count}"
            for name, count in sorted(affine_trace["fallback_reasons"].items())
        )
        print(f"  affine fallback reasons: {reasons}")
    if returned_residual is not None:
        print(f"  max constraint value at returned point: {returned_residual:.6e}")
    print(f"  termination reason: {info['termination_reason']}")
    print(f"  iterations: {info['iterations']}")
    print(f"  optimization time (s): {elapsed:.6f}")

    return {
        "name": benchmark.name,
        "status": "ok",
        "termination_reason": info["termination_reason"],
        "objective": float(value.item()) if reported_value_kind in {"incumbent", "frontier_recovered_feasible_point"} else None,
        "objective_interval": (
            float(reported_interval_lower.item()),
            float(reported_interval_upper.item()),
        )
        if reported_interval_upper is not None
        else None,
        "objective_kind": reported_value_kind,
        "lower_bound": float(lower_bound.item()),
        "lower_bound_certificate": lower_bound_certificate,
    }


def _format_benchmark_listing(specs) -> str:
    lines = [f"available benchmarks: {len(specs)}"]
    for spec in specs:
        operators = ", ".join(spec.objective_operands) if spec.objective_operands else "none"
        lines.append(
            f"  {spec.name}: type={spec.problem_type}, "
            f"constraints={spec.constraint_profile}, operators={operators}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--benchmark", nargs="*", default=None)
    parser.add_argument("--family", choices=FAMILY_CHOICES, default=None)
    parser.add_argument("--list", dest="list_benchmarks", action="store_true")
    parser.add_argument("--skip-optimize", action="store_true")
    parser.add_argument("--bound-method", default=BOUND_METHOD, choices=("interval", "affine", "mccormick"))
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    parser.add_argument("--box-width-tolerance", type=float, default=BOX_WIDTH_TOLERANCE)
    parser.add_argument("--frontier-span-tolerance", type=float, default=FRONTIER_SPAN_TOLERANCE)
    parser.add_argument("--split-points", type=int, default=SPLIT_POINTS)
    parser.add_argument("--initial-split-points", type=int, default=INITIAL_SPLIT_POINTS)
    parser.add_argument("--split-dimensions", type=int, default=SPLIT_DIMENSIONS)
    parser.add_argument("--initial-split-dimensions", type=int, default=INITIAL_SPLIT_DIMENSIONS)
    parser.add_argument("--top-k-boxes", type=int, default=TOP_K_BOXES)
    parser.add_argument("--npoints", type=int, default=NPOINTS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--sampling-batch-target-bytes", type=int, default=SAMPLING_BATCH_TARGET_BYTES)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--log-full-variable-spans", action="store_true", default=LOG_FULL_VARIABLE_SPANS)
    parser.add_argument("--allow-affine-lower-bound-fallbacks", action="store_true", default=False)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    selected_specs = _select_benchmark_specs(args.benchmark, args.family)
    if args.list_benchmarks:
        print(_format_benchmark_listing(selected_specs))
        return

    device = configure_runtime(args.device)
    shared_solver_settings = {
        "bound_method": args.bound_method,
        "require_affine_no_interval_fallback": (
            args.bound_method == "affine"
            and REQUIRE_AFFINE_NO_INTERVAL_FALLBACK
            and not args.allow_affine_lower_bound_fallbacks
        ),
        "epsilon": args.epsilon,
        "relative_gap_tolerance": args.epsilon,
        "box_width_tolerance": args.box_width_tolerance,
        "frontier_span_tolerance": args.frontier_span_tolerance,
        "max_constraint_violation": MAX_CONSTRAINT_VIOLATION,
        "split_dimensions": args.split_dimensions,
        "split_points": args.split_points,
        "initial_split_dimensions": args.initial_split_dimensions,
        "initial_split_points": args.initial_split_points,
        "top_k_boxes": args.top_k_boxes,
        "npoints": args.npoints,
        "max_iterations": args.max_iterations,
        "sampling_batch_target_bytes": args.sampling_batch_target_bytes,
        "log_every": args.log_every,
        "log_full_variable_spans": args.log_full_variable_spans,
    }

    print("minlp_examples suite")
    print(f"  device: {device}")
    print(f"  benchmarks: {len(selected_specs)}")
    if args.family is not None:
        print(f"  family: {args.family}")
    print(
        "  shared settings: "
        f"bound_method={args.bound_method}, "
        f"epsilon={args.epsilon}, box_width_tolerance={args.box_width_tolerance}, "
        f"frontier_span_tolerance={args.frontier_span_tolerance}, split_points={args.split_points}, "
        f"initial_split_points={args.initial_split_points}, split_dimensions={args.split_dimensions}, "
        f"initial_split_dimensions={args.initial_split_dimensions}, top_k_boxes={args.top_k_boxes}, "
        f"npoints={args.npoints}, max_iterations={args.max_iterations}, "
        "require_affine_no_interval_fallback="
        f"{shared_solver_settings['require_affine_no_interval_fallback']}"
    )

    summary = []
    for idx, spec in enumerate(selected_specs):
        if idx > 0:
            print()
        print(f"case {idx + 1}/{len(selected_specs)}: {spec.note} [{spec.constraint_profile}]")
        try:
            summary.append(
                _run_one_benchmark(
                    spec,
                    device=device,
                    shared_solver_settings=shared_solver_settings,
                    skip_optimize=args.skip_optimize,
                )
            )
        except Exception as exc:  # pragma: no cover - suite should continue on individual failures
            print(f"  error: {type(exc).__name__}: {exc}")
            summary.append(
                {
                    "name": spec.name,
                    "status": "error",
                    "termination_reason": f"{type(exc).__name__}: {exc}",
                    "objective": None,
                    "lower_bound": None,
                }
            )

    print()
    print("summary")
    for item in summary:
        certificate = item.get("lower_bound_certificate")
        certificate_suffix = ""
        if certificate is not None and certificate.get("certificate_label") is not None:
            certificate_suffix = (
                ", lower_bound_certificate="
                f"{certificate['certificate_label']}"
            )
        if item.get("objective_kind") == "frontier_hull_interval":
            interval = item["objective_interval"]
            print(
                f"  {item['name']}: status={item['status']}, "
                f"termination={item['termination_reason']}, "
                "frontier_hull_interval="
                f"[{interval[0]}, {interval[1]}], lower_bound={item['lower_bound']}"
                f"{certificate_suffix}"
            )
        elif item.get("objective_kind") == "frontier_interval_upper_conditional":
            interval = item["objective_interval"]
            print(
                f"  {item['name']}: status={item['status']}, "
                f"termination={item['termination_reason']}, "
                "conditional_objective_interval="
                f"[{interval[0]}, {interval[1]}], lower_bound={item['lower_bound']}"
                f"{certificate_suffix}"
            )
        elif item.get("objective_kind") == "infeasible":
            print(
                f"  {item['name']}: status={item['status']}, "
                f"termination={item['termination_reason']}, "
                f"objective=infeasible, lower_bound={item['lower_bound']}"
                f"{certificate_suffix}"
            )
        else:
            print(
                f"  {item['name']}: status={item['status']}, "
                f"termination={item['termination_reason']}, "
                f"objective={item['objective']}, lower_bound={item['lower_bound']}"
                f"{certificate_suffix}"
            )


if __name__ == "__main__":
    main()
