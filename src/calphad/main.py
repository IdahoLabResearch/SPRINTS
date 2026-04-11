"""Entry point for the interval Gibbs-energy optimizer."""

import argparse
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.optimization_loop import optimize
from utilities.utils import (
    build_constraint_bundle,
    build_constraint_dependency_mask,
    propagate_constraint_boxes,
    sympy_constraint_hessian_lambdas,
    sympy_constraint_jacobian_lambdas,
    sympy_grad_lambdas,
    sympy_hessian_lambdas,
)
if __package__ in (None, ""):
    from calphad.tdb import CalphadGibbsProblem
else:
    from .tdb import CalphadGibbsProblem

DEFAULT_TDB_PATH = "CrFe_Jacob.tdb"

COMPONENTS = ["CR", "FE", "VA"]
PHASES = ["FCC_A1", "BCC_A2","SIGMA"]
X_TARGET = {"CR": 0.2}

T = 800.0
P = 1.0
N_TOTAL = 1.0

CONSTRAINT_EPS = 5e-9
PHASE_RULE_MODE = "generic_hard"
COMPOSITION_HULL_MODE = "binary_attainable"
OBJECTIVE_RELAXATION_MODE = "off"
OPTIMIZER_RULE = "points"
EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 5e-9
SPLIT_DIMENSIONS = 7
SPLIT_POINTS = 1
TOP_K_BOXES = 25000
NPOINTS = 10
BOUND_METHOD = "mccormick"
MC_BACKEND = "auto"
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
INITIAL_SPLIT_POINTS = 8


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a simple boolean runtime flag from the environment."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def configure_runtime():
    """Apply the solver's runtime configuration in one entrypoint-owned place."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.set_default_device("cuda:0")


def _fresh_calphad_stats() -> dict[str, float | int | str | None]:
    """Create a fresh telemetry container for one CALPHAD optimization run."""
    return {
        "phase_rule_pruned": 0,
        "pairwise_pruned": 0,
        "composition_hull_pruned": 0,
        "objective_relaxation_improved": 0,
        "objective_relaxation_fathomed": 0,
        "lower_bound_backend": None,
    }


def _tensor_view_cache_key(x):
    """Build a stable cache key for one packed box tuple."""
    if not isinstance(x, tuple) or len(x) == 0:
        return id(x)
    first = x[0]
    lower = getattr(first, "lower", None)
    upper = getattr(first, "upper", None)
    if isinstance(lower, torch.Tensor) and isinstance(upper, torch.Tensor):
        return (
            lower.data_ptr(),
            lower.storage_offset(),
            tuple(lower.shape),
            tuple(lower.stride()),
            upper.data_ptr(),
            upper.storage_offset(),
            tuple(upper.shape),
            tuple(upper.stride()),
            str(lower.device),
            str(lower.dtype),
        )
    return id(x)


def _slice_stacked_symbolic_output(values, index):
    """Select one stacked output while preserving tensor-like type information."""
    if isinstance(values, torch.Tensor):
        return values[index]
    if isinstance(values, IntervalTensor):
        piecewise_mask = None
        if isinstance(values.piecewise_mask, torch.Tensor):
            piecewise_mask = values.piecewise_mask[index]
        return IntervalTensor(
            values.lower[index],
            values.upper[index],
            piecewise_mask=piecewise_mask,
        )
    if all(hasattr(values, name) for name in ("lower", "upper", "x", "cv", "cc", "gcv", "gcc")):
        kwargs = {
            "lower": values.lower[index],
            "upper": values.upper[index],
            "x": values.x[index],
            "cv": values.cv[index],
            "cc": values.cc[index],
            "gcv": values.gcv[index],
            "gcc": values.gcc[index],
            "x_input": getattr(values, "x_input", None),
        }
        entropy_source = getattr(values, "entropy_source", None)
        if entropy_source is not None:
            kwargs["entropy_source"] = entropy_source
        return values.__class__(**kwargs)
    raise TypeError(f"Unsupported stacked symbolic output type {type(values)!r}.")


def _build_vector_runtime_views(vector_fn, names):
    """Expose one stacked evaluator plus per-name cached views for compatibility."""
    cache = {"key": None, "value": None}

    def cached_vector_fn(x):
        key = _tensor_view_cache_key(x)
        if key != cache["key"]:
            cache["key"] = key
            cache["value"] = vector_fn(x)
        return cache["value"]

    def make_column_fn(index):
        def column_fn(x, _index=index):
            return _slice_stacked_symbolic_output(cached_vector_fn(x), _index)

        return column_fn

    return cached_vector_fn, {
        name: make_column_fn(index)
        for index, name in enumerate(names)
    }


def _build_calphad_runtime_template(problem, sp_symbols):
    """Compile reduced CALPHAD metadata into runtime box evaluators."""
    runtime = {
        "phase_names": tuple(problem.phases),
        "composition_hull_mode": COMPOSITION_HULL_MODE,
        "objective_relaxation_mode": OBJECTIVE_RELAXATION_MODE,
        "stats": None,
    }
    phase_names = tuple(problem.phases)
    phase_amount_vector_fn = None
    if problem.reduced_phase_amount_exprs:
        phase_amount_vector_fn = problem._compile_vector_from_sympy(
            [problem.reduced_phase_amount_exprs[phase] for phase in phase_names],
            sp_symbols,
            normalize=False,
        )
    phase_amount_vector_view_fn = None
    phase_amount_fns = None
    if phase_amount_vector_fn is not None:
        phase_amount_vector_view_fn, phase_amount_fns = _build_vector_runtime_views(
            phase_amount_vector_fn,
            phase_names,
        )
    hull_metadata = getattr(problem, "composition_hull_metadata", None)
    if hull_metadata is not None:
        target_component = hull_metadata.target_component
        hull_phase_names = tuple(hull_metadata.phase_names)
        phase_component_vector_fn = problem._compile_vector_from_sympy(
            [
                problem.reduced_phase_component_exprs[phase][target_component]
                for phase in hull_phase_names
            ],
            sp_symbols,
            normalize=False,
        )
        phase_component_vector_view_fn, phase_component_fns = _build_vector_runtime_views(
            phase_component_vector_fn,
            hull_phase_names,
        )
        runtime["composition_hull"] = {
            "phase_names": hull_phase_names,
            "target_component": target_component,
            "target_value": hull_metadata.target_value,
            "total_amount": hull_metadata.total_amount,
            "phase_amount_fns": phase_amount_fns,
            "phase_amount_vector_fn": phase_amount_vector_view_fn,
            "phase_component_fns": phase_component_fns,
            "phase_component_vector_fn": phase_component_vector_view_fn,
        }
    if OBJECTIVE_RELAXATION_MODE != "off":
        phase_gibbs_vector_fn = problem._compile_vector_from_sympy(
            [problem.reduced_phase_gibbs_exprs[phase] for phase in phase_names],
            sp_symbols,
        )
        phase_gibbs_vector_view_fn, phase_gibbs_fns = _build_vector_runtime_views(
            phase_gibbs_vector_fn,
            phase_names,
        )
        runtime["objective_relaxation"] = {
            "phase_names": phase_names,
            "total_amount": float(N_TOTAL),
            "phase_amount_fns": phase_amount_fns,
            "phase_amount_vector_fn": phase_amount_vector_view_fn,
            "phase_gibbs_fns": phase_gibbs_fns,
            "phase_gibbs_vector_fn": phase_gibbs_vector_view_fn,
        }
    return runtime


@lru_cache(maxsize=8)
def _build_cached_problem_artifacts(
    resolved_tdb_path: str,
    components: tuple[str, ...],
    phases: tuple[str, ...],
    x_target_items: tuple[tuple[str, float], ...],
    temperature: float,
    pressure: float,
    n_total: float,
    constraint_eps: float,
    phase_rule_mode: str,
    composition_hull_mode: str,
):
    """Cache repeated symbolic setup work for identical thermodynamic problems."""
    problem = CalphadGibbsProblem(
        resolved_tdb_path,
        list(components),
        list(phases),
        dependent_component=None,
    )
    x_target = dict(x_target_items)
    sp_function, sp_symbols, symbol_order = problem.gibbs_energy_sympy_fixedTP(
        temperature,
        pressure,
        x_target,
        n_total,
        phase_rule_mode=phase_rule_mode,
        composition_hull_mode=composition_hull_mode,
        objective_relaxation_mode=OBJECTIVE_RELAXATION_MODE,
    )
    interval_cost = problem._compile_scalar_from_sympy(
        sp_function,
        sp_symbols,
        normalize=False,
    )
    constraints, constraint_exprs, constraint_map = build_constraint_bundle(
        problem,
        sp_symbols,
        constraint_eps,
    )
    _, grad_fn = sympy_grad_lambdas(sp_function, sp_symbols)
    _, hessian_fn = sympy_hessian_lambdas(sp_function, sp_symbols)
    _, constraint_jacobian_fn = sympy_constraint_jacobian_lambdas(
        constraint_exprs,
        sp_symbols,
    )
    _, constraint_hessian_fn = sympy_constraint_hessian_lambdas(
        constraint_exprs,
        sp_symbols,
    )
    return {
        "problem": problem,
        "interval_cost": interval_cost,
        "sp_function": sp_function,
        "sp_symbols": sp_symbols,
        "symbol_order": symbol_order,
        "constraints": constraints,
        "constraint_exprs": constraint_exprs,
        "constraint_map": constraint_map,
        "grad_fn": grad_fn,
        "hessian_fn": hessian_fn,
        "constraint_jacobian_fn": constraint_jacobian_fn,
        "constraint_hessian_fn": constraint_hessian_fn,
        "calphad_runtime_template": _build_calphad_runtime_template(problem, sp_symbols),
    }


def resolve_tdb_path(tdb_path: str) -> Path:
    """Resolve relative TDB paths from this file so runtime overrides stay flexible."""
    path = Path(tdb_path).expanduser()
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def build_problem_setup(
    tdb_path: str,
):
    """Build the CALPHAD problem, reduced objective, and optimizer metadata.

    This entrypoint freezes the thermodynamic state, eliminates solvable
    equality constraints symbolically, compiles the remaining objective and
    deferred constraints, and returns the pieces needed by the branch-and-bound
    optimizer.
    """
    artifacts = _build_cached_problem_artifacts(
        str(resolve_tdb_path(tdb_path)),
        tuple(COMPONENTS),
        tuple(PHASES),
        tuple(sorted((name, float(value)) for name, value in X_TARGET.items())),
        float(T),
        float(P),
        float(N_TOTAL),
        float(CONSTRAINT_EPS),
        PHASE_RULE_MODE,
        COMPOSITION_HULL_MODE,
    )
    problem = artifacts["problem"]
    sp_symbols = artifacts["sp_symbols"]
    constraints = artifacts["constraints"]
    constraint_exprs = artifacts["constraint_exprs"]
    constraint_map = artifacts["constraint_map"]
    constraints.pruning_backend = "mccormick_only"
    artifacts["grad_fn"].pruning_backend = "mccormick_only"
    runtime_template = artifacts.get("calphad_runtime_template")
    calphad_runtime = None
    if runtime_template is not None:
        calphad_runtime = {
            key: value
            for key, value in runtime_template.items()
            if key != "stats"
        }
        calphad_runtime["stats"] = _fresh_calphad_stats()
        constraints.calphad_runtime = calphad_runtime
        artifacts["interval_cost"].calphad_runtime = calphad_runtime
    domain = IntervalTensor(
        torch.zeros(len(sp_symbols), dtype=torch.get_default_dtype()),
        torch.ones(len(sp_symbols), dtype=torch.get_default_dtype()),
    )
    for name in ("affine_a", "affine_b"):
        value = getattr(constraints, name, None)
        if value is None:
            continue
        setattr(
            constraints,
            name,
            value.to(device=domain.lower.device, dtype=domain.lower.dtype),
        )

    constraint_dependency_mask = build_constraint_dependency_mask(
        constraint_map,
        dim=len(sp_symbols),
        num_constraints=len(constraint_exprs),
        device=domain.lower.device,
    )
    tightened_lower, tightened_upper, feasible = propagate_constraint_boxes(
        domain.lower,
        domain.upper,
        constraints,
    )
    if not bool(feasible.all().item()):
        raise RuntimeError("Initial reduced CALPHAD domain is infeasible after tightening.")
    domain = IntervalTensor(tightened_lower, tightened_upper)

    return {
        "problem": problem,
        "domain": domain,
        "interval_cost": artifacts["interval_cost"],
        "sp_function": artifacts["sp_function"],
        "sp_symbols": artifacts["sp_symbols"],
        "symbol_order": artifacts["symbol_order"],
        "constraints": constraints,
        "constraint_exprs": constraint_exprs,
        "constraint_map": constraint_map,
        "grad_fn": artifacts["grad_fn"],
        "hessian_fn": artifacts["hessian_fn"],
        "constraint_jacobian_fn": artifacts["constraint_jacobian_fn"],
        "constraint_hessian_fn": artifacts["constraint_hessian_fn"],
        "constraint_dependency_mask": constraint_dependency_mask,
        "calphad_runtime": calphad_runtime,
    }


def parse_args():
    """Parse runtime configuration for the optimization entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tdb-path",
        default=os.environ.get("TDB_PATH", DEFAULT_TDB_PATH),
        help=(
            "Path to the TDB file. Accepts absolute or relative paths. "
            f"Defaults to {DEFAULT_TDB_PATH!r} or the TDB_PATH environment variable."
        ),
    )
    parser.add_argument(
        "--bound-method",
        choices=("mccormick", "interval"),
        default=os.environ.get("BOUND_METHOD", BOUND_METHOD),
        help=(
            "Lower-bound method used inside branch-and-bound. "
            "Choose 'mccormick' for McCormickTensor relaxations or "
            "'interval' for IntervalTensor lower bounds."
        ),
    )
    parser.add_argument(
        "--optimizer-rule",
        choices=("points", "newton"),
        default=os.environ.get("OPTIMIZER_RULE", OPTIMIZER_RULE),
        help="Local incumbent selection rule used inside branch-and-bound.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=float(os.environ.get("EPSILON", EPSILON)),
        help="Tolerance used by the combined GUB-or-width convergence rule.",
    )
    parser.add_argument(
        "--initial-split-strategy",
        choices=("golden", "uniform"),
        default=os.environ.get("INITIAL_SPLIT_STRATEGY", INITIAL_SPLIT_STRATEGY),
        help="Box splitting strategy used only for the initial/root split.",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("golden", "uniform"),
        default=os.environ.get("SPLIT_STRATEGY", SPLIT_STRATEGY),
        help="Box splitting strategy used after the initial/root split.",
    )
    parser.add_argument(
        "--catch-feasible",
        action="store_true",
        default=_env_flag("CATCH_FEASIBLE", False),
        help=(
            "Capture every feasible point found by the incumbent point sampler and "
            "return that list alongside the incumbent solution."
        ),
    )
    return parser.parse_args()


def main():
    """Execute the configured optimization run and print the final solution."""
    configure_runtime()
    args = parse_args()
    total_start = time.perf_counter()
    setup_start = time.perf_counter()
    setup = build_problem_setup(args.tdb_path)
    setup_elapsed = time.perf_counter() - setup_start

    optimize_start = time.perf_counter()
    optimize_result = optimize(
        X=setup["domain"],
        sp_symbols=setup["sp_symbols"],
        sp_function=setup["sp_function"],
        interval_cost=setup["interval_cost"],
        constraints=setup["constraints"],
        constraint_map=setup["constraint_map"],
        grad_fn=setup["grad_fn"],
        hessian_fn=setup["hessian_fn"],
        constraint_jacobian_fn=setup["constraint_jacobian_fn"],
        constraint_hessian_fn=setup["constraint_hessian_fn"],
        constraint_dependency_mask=setup["constraint_dependency_mask"],
        optimizer_rule=args.optimizer_rule,
        epsilon=args.epsilon,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        split_dimensions=SPLIT_DIMENSIONS,
        split_points=SPLIT_POINTS,
        initial_split_points=INITIAL_SPLIT_POINTS,
        initial_split_strategy=args.initial_split_strategy,
        split_strategy=args.split_strategy,
        top_k_boxes=TOP_K_BOXES,
        npoints=NPOINTS,
        bound_method=args.bound_method,
        mc_backend=MC_BACKEND,
        catch_feasible=args.catch_feasible,
        return_lower_bound=True,
    )
    if args.catch_feasible:
        point, value, current_lb, feasible_points = optimize_result
    else:
        point, value, current_lb = optimize_result
    optimize_elapsed = time.perf_counter() - optimize_start
    total_elapsed = time.perf_counter() - total_start

    print("symbols:", setup["symbol_order"])
    print("point:", point)
    print("objective:", value)
    print("current_lb:", current_lb)
    if args.catch_feasible:
        print("feasible_points_found:", int(feasible_points.shape[0]))
        print("feasible points:", feasible_points)
    print(f"epsilon: {args.epsilon}")
    print(f"setup_time_s: {setup_elapsed:.6f}")
    print(f"optimize_time_s: {optimize_elapsed:.6f}")
    print(f"total_time_s: {total_elapsed:.6f}")


if __name__ == "__main__":
    main()
