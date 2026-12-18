# CALPHAD Workflow
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This document covers the thermodynamic side of the repository: building a reduced fixed-`T,P` Gibbs-energy problem from a TDB file, compiling torch-callable objectives and constraints, and solving the reduced problem with interval branch-and-bound.

## Relevant Files

- [`../src/calphad/main.py`](../src/calphad/main.py)
  - entrypoint, runtime configuration, and fixed experiment constants.
- [`../src/calphad/tdb.py`](../src/calphad/tdb.py)
  - CALPHAD model construction, symbolic reduction, and deferred-constraint bookkeeping.
- [`../src/utilities/utils.py`](../src/utilities/utils.py)
  - constraint bundling, affine propagation, lower bounds, and shared numerical helpers.
- [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
  - continuous branch-and-bound loop for the reduced problem.
- [`../src/calphad/CrFe_Jacob.tdb`](../src/calphad/CrFe_Jacob.tdb)
  - sample TDB file used by the default entrypoint.

## Repository Goal On This Path

The CALPHAD path is trying to solve a reduced Gibbs-energy minimization problem conservatively:

- build the fixed-`T,P` symbolic Gibbs objective from `pycalphad`,
- eliminate cheap equalities symbolically when it is structurally safe,
- keep harder equalities and inequalities as deferred constraints,
- search the reduced variable box with interval or McCormick lower bounds.

The goal is not to symbolically solve the whole thermodynamic system. The goal is to reduce what is cheap, preserve what is hard, and keep the remaining numerical search valid.

## Execution Flow

1. [`build_problem_setup(...)`](../src/calphad/main.py) resolves the TDB path and thermodynamic constants.
2. [`CalphadGibbsProblem`](../src/calphad/tdb.py) loads the TDB, builds phase models, and constructs symbolic Gibbs expressions.
3. [`../src/calphad/tdb.py`](../src/calphad/tdb.py) freezes `T`, `P`, and `R` numerically and collapses the active `Piecewise` branches.
4. Conservative elimination removes selected affine or otherwise cheap equalities.
5. Remaining constraints are recorded as deferred constraints with names and senses.
6. [`build_constraint_bundle(...)`](../src/utilities/utils.py) compiles those deferred constraints into the solver's `g(x) <= 0` convention.
7. [`optimize(...)`](../src/optimizer/optimization_loop.py) runs branch-and-bound on the reduced unit box.

## Symbolic Reduction Policy

The current elimination policy is intentionally conservative.

What is typically eliminated:

- internal normalization equalities that are affine and cheap,
- selected total-amount relationships,
- tiny affine systems when they meet the configured safety limits.

What is often deferred:

- coupled mass-balance relations under the default policy,
- nonlinear equalities,
- anything whose substitution would make the reduced problem structurally worse or harder to trust.

Tests for this behavior live in [`../tests/test_constraint_elimination.py`](../tests/test_constraint_elimination.py).

## Constraint Handling

Deferred constraints are compiled in [`../src/utilities/utils.py`](../src/utilities/utils.py).

- one-sided inequalities stay one-sided,
- equalities become paired inequalities with tolerance `CONSTRAINT_EPS`,
- affine rows are extracted as `constraints.affine_a` and `constraints.affine_b`,
- nonlinear deferred constraints are enforced through interval feasibility checks.

Affine propagation helpers exist in [`../src/utilities/utils.py`](../src/utilities/utils.py), and
[`build_problem_setup(...)`](../src/calphad/main.py) now uses the shared tightening
helper once on the initial reduced box. The current shipped loop in
[`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
also propagates the root frontier once after the initial split. The current
loop still does not run full affine propagation after every branch, so treat
the shipped behavior as setup-time and root-frontier tightening rather than
full in-loop propagation.

## Lower Bounds

The CALPHAD loop currently supports two objective lower-bound modes:

- `interval`
  - direct interval lower bounds.
- `mccormick`
  - scalar certified McCormick lower bounds built from one midpoint anchor.

The lower-bound selection is made in [`../src/calphad/main.py`](../src/calphad/main.py) and consumed by [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py).

## Running The Entrypoint

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default example:

```bash
PYTHONPATH=src python -m calphad.main
```

Useful overrides:

```bash
PYTHONPATH=src python -m calphad.main \
  --tdb-path src/calphad/CrFe_Jacob.tdb \
  --bound-method mccormick \
  --epsilon 1e-4
```

You can also capture every feasible point found by the point sampler:

```bash
PYTHONPATH=src python -m calphad.main --catch-feasible
```

## Runtime Configuration Surface

The CLI currently exposes:

- `--tdb-path`
- `--bound-method`
- `--epsilon`
- `--catch-feasible`

The main script still keeps most problem definition and solver defaults as
module constants in [`../src/calphad/main.py`](../src/calphad/main.py).

### CALPHAD Problem Definition Knobs

- thermodynamic state: `T`, `P`, `N_TOTAL`
- system definition: `COMPONENTS`, `PHASES`, `X_TARGET`
- reduction and feasibility policy: `CONSTRAINT_EPS`, `PHASE_RULE_MODE`, `COMPOSITION_HULL_MODE`, `OBJECTIVE_RELAXATION_MODE`

### CALPHAD Solver Knobs

- `BOUND_METHOD`
  - current lower-bound mode for the continuous branch-and-bound loop.
- `EPSILON`
  - convergence tolerance for the continuous solver.
- `MAX_CONSTRAINT_VIOLATION`
  - feasibility tolerance used when accepting incumbents.
- `SPLIT_POINTS`
  - number of interior cut points per split dimension.
- `MAX_ITERATIONS`
  - hard cap on branch-and-bound iterations.
- `TARGET_BOXES_PER_ITER`, `TARGET_INITIAL_BOXES`, `TARGET_SAMPLE_POINTS`, `NPOINTS_PER_BOX`
  - runtime batch and sampling targets. These are auto-tuned in
    `configure_runtime()` from the available hardware.

The continuous solver now uses one branching policy only:

- widest-dimension uniform splitting,
- point-sampled incumbent updates,
- shared constraint propagation at setup time and on the root frontier.

The repository no longer carries alternate golden-section split modes or
interval-Newton local search on this path.

## What Works Today

- Conservative symbolic reduction is useful. The current `tdb.py` path safely
  removes cheap equalities and preserves harder relations as deferred
  constraints instead of forcing fragile symbolic elimination.
- The reduced two-phase FCC/BCC problems, without the sigma phase active, are
  the strongest CALPHAD success case in the repository today.
- Gibbs Phase Rule subproblem decomposition is conceptually correct and useful:
  it breaks the search into smaller present/absent-phase cases and keeps the
  phase-compatibility logic explicit.
- Shared affine tightening helps at the root. Even one safe propagation pass
  removes obvious infeasible volume before the expensive lower-bounding loop.

## Current Limits

- Lower bounds are still too loose for the harder CALPHAD cases. This is the
  main reason the Gibbs Phase Rule decomposition does not yet deliver the
  runtime gains it should in theory.
- The sigma-containing problems remain difficult because the coupled phase
  amounts and site fractions create a much weaker relaxation than the simple
  FCC/BCC case.
- `OBJECTIVE_RELAXATION_MODE` only matters when the lower-bound path is using
  McCormick data. With `BOUND_METHOD="interval"`, that extra runtime metadata
  is carried but does not materially tighten the bound.
- The mass-balance elimination policy is intentionally conservative. That keeps
  the reduced model trustworthy, but it also leaves some solvable structure on
  the table.

For a repository-level summary of successes, failures, and next steps, see
[`STATUS.md`](STATUS.md).

## Set Up A New CALPHAD Problem

If you want to study a different thermodynamic system, the current setup path
is:

1. put the TDB file somewhere accessible, typically under
   [`../src/calphad`](../src/calphad) or another explicit path,
2. edit the problem-definition constants in
   [`../src/calphad/main.py`](../src/calphad/main.py):
   - `COMPONENTS`
     - components present in the database, usually including `VA` when the
       phase models use vacancies.
   - `PHASES`
     - the phases you want active in the reduced search.
   - `X_TARGET`
     - overall composition targets for the independent components.
   - `T`, `P`, `N_TOTAL`
     - fixed thermodynamic state for the reduced Gibbs problem.
3. choose the reduction and feasibility policy:
   - `CONSTRAINT_EPS`
     - tolerance used when equalities are turned into paired inequalities.
   - `PHASE_RULE_MODE`
     - whether extra phase-rule constraints are added.
   - `COMPOSITION_HULL_MODE`
     - how the composition-hull pruning metadata is built.
   - `OBJECTIVE_RELAXATION_MODE`
     - whether extra McCormick-oriented objective metadata is compiled.
4. choose the continuous solver settings:
   - `BOUND_METHOD`
   - `EPSILON`
   - `MAX_CONSTRAINT_VIOLATION`
   - `SPLIT_POINTS`
   - `MAX_ITERATIONS`
5. run the entrypoint against the TDB:

```bash
PYTHONPATH=src python -m calphad.main --tdb-path path/to/your_system.tdb
```

If you want the setup pieces without running the CLI, use
`build_problem_setup(...)` directly:

```python
from calphad.main import build_problem_setup

setup = build_problem_setup("src/calphad/CrFe_Jacob.tdb")
print(setup["symbol_order"])
```

This CALPHAD path is still script-configured rather than fully
configuration-driven. If you need several permanent thermodynamic studies at
once, the cleanest current pattern is to copy
[`../src/calphad/main.py`](../src/calphad/main.py) to a new entrypoint module
for that system instead of repeatedly overwriting one global set of constants.

## Outputs

`src/calphad/main.py` prints:

- the reduced symbol order,
- the incumbent point,
- the incumbent objective,
- the current certified lower bound,
- timing information,
- and optionally the feasible points captured during point sampling.

Interpret the final point in the reduced symbol order printed by the script.
