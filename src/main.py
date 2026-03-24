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


torch.use_deterministic_algorithms(False)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=16)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
#torch.set_default_device('cuda:0')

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
SPLIT_DIMENSIONS = 5
SPLIT_POINTS = 1
MC_CUT_POINTS = 10
MC_BUNDLE_SIZE = 1
TOP_K_BOXES = 10000
NPOINTS = 1000
BOUND_METHOD = "mccormick"
CONSTRAINT_PROPAGATION_PASSES = 1
CONSTRAINT_PROPAGATION_TOL = None
CONSTRAINT_CHUNK_SIZE = None
USE_DISTRIBUTED_PROPAGATION = False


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
print(1)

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
    propagation_kwargs = {
        "max_iter": CONSTRAINT_PROPAGATION_PASSES,
        "tol": CONSTRAINT_PROPAGATION_TOL,
        "chunk_size": CONSTRAINT_CHUNK_SIZE,
        "use_distributed": USE_DISTRIBUTED_PROPAGATION,
    }
    print(1)
    domain = IntervalTensor(
        torch.zeros(len(sp_symbols), dtype=torch.get_default_dtype()),
        torch.ones(len(sp_symbols), dtype=torch.get_default_dtype()),
    )
    affine_a = getattr(constraints, "affine_a", None)
    affine_b = getattr(constraints, "affine_b", None)
    if affine_a is not None and affine_b is not None:
        constraints.affine_a = affine_a.to(
            device=domain.lower.device,
            dtype=domain.lower.dtype,
        )
        constraints.affine_b = affine_b.to(
            device=domain.lower.device,
            dtype=domain.lower.dtype,
        )
    tightened_lower, tightened_upper, feasible_mask = propagate_constraint_boxes(
        domain.lower.unsqueeze(0),
        domain.upper.unsqueeze(0),
        constraints,
        **propagation_kwargs,
    )
    if tightened_lower.numel() == 0 or not bool(
        torch.as_tensor(feasible_mask).all().item()
    ):
        raise RuntimeError(
            "Initial domain became infeasible after constraint propagation."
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
        "--mc-bundle-size",
        type=int,
        default=int(os.environ.get("MC_BUNDLE_SIZE", MC_BUNDLE_SIZE)),
        help="Maximum number of certified McCormick affine cuts retained per box.",
    )
    return parser.parse_args()


def main():
    """Execute the configured optimization run and print the final solution."""
    args = parse_args()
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
        epsilon=args.epsilon,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        split_dimensions=SPLIT_DIMENSIONS,
        split_points=SPLIT_POINTS,
        mc_cut_points=MC_CUT_POINTS,
        mc_bundle_size=args.mc_bundle_size,
        top_k_boxes=TOP_K_BOXES,
        npoints=NPOINTS,
        bound_method=args.bound_method,
        constraint_propagation_passes=CONSTRAINT_PROPAGATION_PASSES,
        constraint_propagation_tol=CONSTRAINT_PROPAGATION_TOL,
        constraint_chunk_size=CONSTRAINT_CHUNK_SIZE,
        use_distributed_propagation=USE_DISTRIBUTED_PROPAGATION,
    )
    optimize_elapsed = time.time() - optimize_start
    total_elapsed = time.time() - total_start

    print("symbols:", setup["symbol_order"])
    print("point:", point)
    print("objective:", value)
    print(f"epsilon: {args.epsilon}")
    print(f"mc_bundle_size: {args.mc_bundle_size}")
    print(f"setup_time_s: {setup_elapsed:.6f}")
    print(f"optimize_time_s: {optimize_elapsed:.6f}")
    print(f"total_time_s: {total_elapsed:.6f}")


if __name__ == "__main__":
    main()
