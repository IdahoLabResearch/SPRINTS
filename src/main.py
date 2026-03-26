"""Entry point for the interval Gibbs-energy optimizer."""

import argparse
import os
import time
from functools import lru_cache
from pathlib import Path

import torch

from interval_analysis import IntervalTensor
from optimizer.optimization_loop import optimize
from tdb import CalphadGibbsProblem
from utils import (
    build_constraint_bundle,
    build_constraint_dependency_mask,
    propagate_constraint_boxes,
    sympy_grad_lambdas,
)

DEFAULT_TDB_PATH = "CrFe_Jacob.tdb"

COMPONENTS = ["CR", "FE", "VA"]
PHASES = ["FCC_A1", "BCC_A2","SIGMA"]
X_TARGET = {"CR": 0.2}

T = 800.0
P = 1.0
N_TOTAL = 1.0

CONSTRAINT_EPS = 5e-11
OPTIMIZER_RULE = "points"
EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 5e-11
SPLIT_DIMENSIONS = 7
SPLIT_POINTS = 1
TOP_K_BOXES = 10000
NPOINTS = 1000
BOUND_METHOD = "mccormick"
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "golden"
CONSTRAINT_PROPAGATION_PASSES = 3
INITIAL_SPLIT_POINTS = 6
LINEAR_TIGHTENING_MAX_ITERS = 1000
LINEAR_TIGHTENING_FEAS_TOL = 1e-8
LINEAR_TIGHTENING_BOUND_TOL = 1e-7
LINEAR_TIGHTENING_OBJECTIVE_CHUNK_SIZE = 16


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a simple boolean runtime flag from the environment."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def configure_runtime():
    """Apply the solver's runtime configuration in one entrypoint-owned place."""
    torch.use_deterministic_algorithms(False)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.set_default_device("cuda:0")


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
    )
    interval_cost = problem._compile_scalar_from_sympy(sp_function, sp_symbols)
    constraints, constraint_exprs, constraint_map = build_constraint_bundle(
        problem,
        sp_symbols,
        constraint_eps,
    )
    _, grad_fn = sympy_grad_lambdas(sp_function, sp_symbols)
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
    }


def resolve_tdb_path(tdb_path: str) -> Path:
    """Resolve relative TDB paths from this file so runtime overrides stay flexible."""
    path = Path(tdb_path).expanduser()
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def build_problem_setup(
    tdb_path: str,
    *,
    linear_tightening_max_iters: int = LINEAR_TIGHTENING_MAX_ITERS,
    linear_tightening_feas_tol: float = LINEAR_TIGHTENING_FEAS_TOL,
    linear_tightening_bound_tol: float = LINEAR_TIGHTENING_BOUND_TOL,
    linear_tightening_objective_chunk_size: int = LINEAR_TIGHTENING_OBJECTIVE_CHUNK_SIZE,
):
    """Build the CALPHAD problem, reduced objective, and optimizer metadata.

    This entrypoint freezes the thermodynamic state, eliminates solvable
    equality constraints symbolically, compiles the remaining objective and
    deferred constraints, and returns the pieces needed by the branch-and-bound
    optimizer. The current root linear pass contracts the initial box to the
    tightest axis-aligned box found by the Torch LP relaxations.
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
    )
    problem = artifacts["problem"]
    sp_symbols = artifacts["sp_symbols"]
    constraints = artifacts["constraints"]
    constraint_exprs = artifacts["constraint_exprs"]
    constraint_map = artifacts["constraint_map"]
    domain = IntervalTensor(
        torch.zeros(len(sp_symbols), dtype=torch.get_default_dtype()),
        torch.ones(len(sp_symbols), dtype=torch.get_default_dtype()),
    )
    for name in (
        "affine_a",
        "affine_b",
        "linear_a_ub",
        "linear_b_ub",
        "linear_a_eq",
        "linear_b_eq",
    ):
        value = getattr(constraints, name, None)
        if value is None:
            continue
        setattr(
            constraints,
            name,
            value.to(device=domain.lower.device, dtype=domain.lower.dtype),
        )

    tightened_lower, tightened_upper, feasible_mask = propagate_constraint_boxes(
        domain.lower.unsqueeze(0),
        domain.upper.unsqueeze(0),
        constraints,
        max_iter=linear_tightening_max_iters,
        feas_tol=linear_tightening_feas_tol,
    )
    if tightened_lower.numel() == 0 or not torch.as_tensor(feasible_mask).all().item():
        raise RuntimeError(
            "Initial domain became infeasible after linear LP tightening."
        )
    if tightened_lower.ndim == 2 and tightened_lower.shape[0] == 1:
        tightened_lower = tightened_lower[0]
        tightened_upper = tightened_upper[0]
    domain = IntervalTensor(tightened_lower, tightened_upper)
    constraint_dependency_mask = build_constraint_dependency_mask(
        constraint_map,
        dim=len(sp_symbols),
        num_constraints=len(constraint_exprs),
        device=domain.lower.device,
    )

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
        "constraint_dependency_mask": constraint_dependency_mask,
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
        "--linear-tightening-max-iters",
        type=int,
        default=int(os.environ.get("LINEAR_TIGHTENING_MAX_ITERS", LINEAR_TIGHTENING_MAX_ITERS)),
        help="Maximum PDHG iterations for root linear LP tightening.",
    )
    parser.add_argument(
        "--linear-tightening-feas-tol",
        type=float,
        default=float(os.environ.get("LINEAR_TIGHTENING_FEAS_TOL", LINEAR_TIGHTENING_FEAS_TOL)),
        help="Feasibility tolerance for root linear LP tightening.",
    )
    parser.add_argument(
        "--linear-tightening-bound-tol",
        type=float,
        default=float(os.environ.get("LINEAR_TIGHTENING_BOUND_TOL", LINEAR_TIGHTENING_BOUND_TOL)),
        help="Accepted bound slack for root linear LP tightening.",
    )
    parser.add_argument(
        "--linear-tightening-objective-chunk-size",
        type=int,
        default=int(
            os.environ.get(
                "LINEAR_TIGHTENING_OBJECTIVE_CHUNK_SIZE",
                LINEAR_TIGHTENING_OBJECTIVE_CHUNK_SIZE,
            )
        ),
        help="Number of LP objectives solved together in each root tightening chunk.",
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
    setup = build_problem_setup(
        args.tdb_path,
        linear_tightening_max_iters=args.linear_tightening_max_iters,
        linear_tightening_feas_tol=args.linear_tightening_feas_tol,
        linear_tightening_bound_tol=args.linear_tightening_bound_tol,
        linear_tightening_objective_chunk_size=args.linear_tightening_objective_chunk_size,
    )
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
        constraint_dependency_mask=setup["constraint_dependency_mask"],
        optimizer_rule=OPTIMIZER_RULE,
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
        constraint_propagation_passes=CONSTRAINT_PROPAGATION_PASSES,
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
