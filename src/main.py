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
    sympy_grad_lambdas,
)


torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=16)
torch.backends.cudnn.deterministic = True
#torch.set_default_device('cuda:0')

DEFAULT_TDB_PATH = "CrFe_Jacob.tdb"

COMPONENTS = ["CR", "FE", "VA"]
PHASES = ["FCC_A1", "BCC_A2","LIQUID"]
X_TARGET = {"CR": 0.2}

T = 5000.0
P = 1.0
N_TOTAL = 1.0

CONSTRAINT_EPS = 5e-9
OPTIMIZER_RULE = "points"
CONVERGENCE_CRITERION = "width"
EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 5e-9
SPLIT_DIMENSIONS = 5
SPLIT_POINTS = 2
MC_CUT_POINTS = 20
MC_BUNDLE_SIZE = 20
TOP_K_BOXES = 10000
NPOINTS = 100
BOUND_METHOD = "mccormick"
RUNTIME_MODE = "fast"
CONSTRAINT_TIGHTENING_PASSES = 2
USE_INHERITED_CUT_BUNDLES = True


def configure_runtime(runtime_mode: str):
    """Apply deterministic settings for the requested runtime mode."""
    if runtime_mode == "strict":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return
    if runtime_mode == "fast":
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        return
    raise ValueError(
        f"Unsupported runtime_mode {runtime_mode!r}. Expected 'strict' or 'fast'."
    )


def resolve_runtime_checks(runtime_mode: str, runtime_checks: str | None) -> str:
    """Pick the validation policy when the CLI leaves it unspecified."""
    if runtime_checks is not None:
        return runtime_checks
    return "strict" if runtime_mode == "strict" else "off"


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


def build_problem_setup(tdb_path: str):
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
        "--runtime-mode",
        choices=("strict", "fast"),
        default=os.environ.get("RUNTIME_MODE", RUNTIME_MODE),
        help=(
            "Runtime policy used for optimizer execution. "
            "Use 'strict' for deterministic validation-heavy execution or "
            "'fast' for reduced checks and faster repeated runs."
        ),
    )
    parser.add_argument(
        "--runtime-checks",
        choices=("strict", "debug", "off"),
        default=os.environ.get("RUNTIME_CHECKS"),
        help=(
            "Validation policy for McCormick cut-state checks. "
            "Defaults to 'strict' in strict mode and 'off' in fast mode."
        ),
    )
    parser.add_argument(
        "--convergence-criterion",
        choices=("GUB", "width", "diameter"),
        default=os.environ.get("CONVERGENCE_CRITERION", CONVERGENCE_CRITERION),
        help=(
            "Stopping rule for branch-and-bound. "
            "Use 'GUB' for incumbent/lower-bound gap convergence or "
            "'width' for per-box variable-width convergence. "
            "'diameter' is kept as a compatibility alias for 'width'."
        ),
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=float(os.environ.get("EPSILON", EPSILON)),
        help="Tolerance used by the selected convergence criterion.",
    )
    parser.add_argument(
        "--mc-bundle-size",
        type=int,
        default=int(os.environ.get("MC_BUNDLE_SIZE", MC_BUNDLE_SIZE)),
        help="Maximum number of certified McCormick affine cuts retained per box.",
    )
    parser.add_argument(
        "--constraint-tightening-passes",
        type=int,
        default=int(
            os.environ.get(
                "CONSTRAINT_TIGHTENING_PASSES",
                CONSTRAINT_TIGHTENING_PASSES,
            )
        ),
        help="Number of certified affine constraint-tightening passes per box batch.",
    )
    parser.add_argument(
        "--use-inherited-cut-bundles",
        action=argparse.BooleanOptionalAction,
        default=str(
            os.environ.get("USE_INHERITED_CUT_BUNDLES", USE_INHERITED_CUT_BUNDLES)
        ).lower()
        not in {"0", "false", "no"},
        help="Reuse re-certified parent McCormick cut bundles on child boxes.",
    )
    return parser.parse_args()


def main():
    """Execute the configured optimization run and print the final solution."""
    args = parse_args()
    configure_runtime(args.runtime_mode)
    runtime_checks = resolve_runtime_checks(args.runtime_mode, args.runtime_checks)
    total_start = time.time()
    setup_start = time.time()
    setup = build_problem_setup(args.tdb_path)
    setup_elapsed = time.time() - setup_start

    optimize_start = time.time()
    point, value = optimize(
        X=setup["domain"],
        sp_symbols=setup["sp_symbols"],
        sp_function=setup["sp_function"],
        interval_cost=setup["interval_cost"],
        constraints=setup["constraints"],
        constraint_map=setup["constraint_map"],
        grad_fn=setup["grad_fn"],
        constraint_dependency_mask=setup["constraint_dependency_mask"],
        optimizer_rule=OPTIMIZER_RULE,
        convergence_criterion=args.convergence_criterion,
        epsilon=args.epsilon,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        split_dimensions=SPLIT_DIMENSIONS,
        split_points=SPLIT_POINTS,
        mc_cut_points=MC_CUT_POINTS,
        mc_bundle_size=args.mc_bundle_size,
        top_k_boxes=TOP_K_BOXES,
        npoints=NPOINTS,
        bound_method=args.bound_method,
        constraint_tightening_passes=args.constraint_tightening_passes,
        use_inherited_cut_bundles=args.use_inherited_cut_bundles,
        runtime_mode=args.runtime_mode,
        runtime_checks=runtime_checks,
    )
    optimize_elapsed = time.time() - optimize_start
    total_elapsed = time.time() - total_start

    print("symbols:", setup["symbol_order"])
    print("point:", point)
    print("objective:", value)
    print(f"runtime_mode: {args.runtime_mode}")
    print(f"runtime_checks: {runtime_checks}")
    print(f"convergence_criterion: {args.convergence_criterion}")
    print(f"epsilon: {args.epsilon}")
    print(f"mc_bundle_size: {args.mc_bundle_size}")
    print(f"constraint_tightening_passes: {args.constraint_tightening_passes}")
    print(f"use_inherited_cut_bundles: {args.use_inherited_cut_bundles}")
    print(f"setup_time_s: {setup_elapsed:.6f}")
    print(f"optimize_time_s: {optimize_elapsed:.6f}")
    print(f"total_time_s: {total_elapsed:.6f}")


if __name__ == "__main__":
    main()
