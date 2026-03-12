"""Entry point for the interval Gibbs-energy optimizer."""

import torch

from interval_analysis import IntervalTensor
from optimizer.optimization_loop import optimize
from tdb import CalphadGibbsProblem
from utils import build_constraint_bundle


torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=16)
torch.backends.cudnn.deterministic = True


TDB_PATH = "/Users/kittan/optim/IntervalAnalysis/src/CrFe_Jacob.tdb"

COMPONENTS = ["CR", "FE", "VA"]
PHASES = ["FCC_A1", "BCC_A2", "LIQUID"]
X_TARGET = {"CR": 0.2}

T = 1300.0
P = 1.0
N_TOTAL = 1.0

CONSTRAINT_EPS = 5e-9
OPTIMIZER_RULE = "points"
CONVERGENCE_CRITERION = "GUB"
EPSILON = 1e-4
MAX_CONSTRAINT_VIOLATION = 5e-9
SPLIT_POINTS = 2
MC_CUT_POINTS = 10


def build_problem_setup():
    """Build the CALPHAD problem, reduced objective, and optimizer metadata.

    This entrypoint freezes the thermodynamic state, eliminates solvable
    equality constraints symbolically, compiles the remaining objective and
    deferred constraints, and returns the pieces needed by the branch-and-bound
    optimizer.
    """
    problem = CalphadGibbsProblem(
        TDB_PATH, COMPONENTS, PHASES, dependent_component=None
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
    print(constraint_exprs)
    domain = IntervalTensor(
        torch.zeros(len(sp_symbols), dtype=torch.get_default_dtype()),
        torch.ones(len(sp_symbols), dtype=torch.get_default_dtype()),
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
    }


def main():
    """Execute the configured optimization run and print the final solution."""
    setup = build_problem_setup()
    point, value = optimize(
        X=setup["domain"],
        sp_symbols=setup["sp_symbols"],
        sp_function=setup["sp_function"],
        interval_cost=setup["interval_cost"],
        constraints=setup["constraints"],
        constraint_map=setup["constraint_map"],
        optimizer_rule=OPTIMIZER_RULE,
        convergence_criterion=CONVERGENCE_CRITERION,
        epsilon=EPSILON,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        split_points=SPLIT_POINTS,
        mc_cut_points=MC_CUT_POINTS,
    )

    print("symbols:", setup["symbol_order"])
    print("point:", point)
    print("objective:", value)


if __name__ == "__main__":
    main()
