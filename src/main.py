"""Entry point for the interval Gibbs-energy optimizer."""

import argparse
import os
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


DEFAULT_TDB_PATH = "CrFe_Jacob.tdb"

COMPONENTS = ["CR", "FE", "VA"]
PHASES = ["FCC_A1", "BCC_A2","LIQUID"]
X_TARGET = {"CR": 0.2}

T = 10000.0
P = 1.0
N_TOTAL = 1.0

CONSTRAINT_EPS = 5e-9
OPTIMIZER_RULE = "points"
CONVERGENCE_CRITERION = "GUB"
EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 5e-9
SPLIT_DIMENSIONS = 5
SPLIT_POINTS = 1
MC_CUT_POINTS = 1
TOP_K_BOXES = 1000
NPOINTS = 100
BOUND_METHOD = "mccormick"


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
    problem = CalphadGibbsProblem(
        str(resolve_tdb_path(tdb_path)), COMPONENTS, PHASES, dependent_component=None
    )
    interval_cost, _, _ = problem.gibbs_energy_python_fixedTP(
        T, P, X_TARGET, N_TOTAL, eliminate_constraints=True
    )
    sp_function, sp_symbols, symbol_order = problem.gibbs_energy_sympy_fixedTP(
        T, P, X_TARGET, N_TOTAL
    )

    constraints, constraint_exprs, constraint_map = build_constraint_bundle(
        problem, sp_symbols, CONSTRAINT_EPS
    )
    _, grad_fn = sympy_grad_lambdas(sp_function, sp_symbols)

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
        "interval_cost": interval_cost,
        "sp_function": sp_function,
        "sp_symbols": sp_symbols,
        "symbol_order": symbol_order,
        "constraints": constraints,
        "constraint_exprs": constraint_exprs,
        "constraint_map": constraint_map,
        "grad_fn": grad_fn,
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
    return parser.parse_args()


def main():
    """Execute the configured optimization run and print the final solution."""
    args = parse_args()
    setup = build_problem_setup(args.tdb_path)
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
        convergence_criterion=CONVERGENCE_CRITERION,
        epsilon=EPSILON,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        split_dimensions=SPLIT_DIMENSIONS,
        split_points=SPLIT_POINTS,
        mc_cut_points=MC_CUT_POINTS,
        top_k_boxes=TOP_K_BOXES,
        npoints=NPOINTS,
        bound_method=args.bound_method,
    )

    print("symbols:", setup["symbol_order"])
    print("point:", point)
    print("objective:", value)


if __name__ == "__main__":
    main()
