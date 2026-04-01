# CALPHAD Workflow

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
does not repeatedly call affine propagation after branching, so treat that
behavior as setup-time tightening rather than full in-loop propagation.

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
  --epsilon 1e-4 \
  --initial-split-strategy uniform \
  --split-strategy golden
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
- `--initial-split-strategy`
- `--split-strategy`
- `--catch-feasible`

The main script still keeps most problem definition and solver defaults as constants:

- thermodynamic state: `T`, `P`, `N_TOTAL`
- system definition: `COMPONENTS`, `PHASES`, `X_TARGET`
- feasibility tolerances: `CONSTRAINT_EPS`, `MAX_CONSTRAINT_VIOLATION`
- branching controls: `SPLIT_DIMENSIONS`, `SPLIT_POINTS`, `INITIAL_SPLIT_POINTS`, `TOP_K_BOXES`
- incumbent sampling: `NPOINTS`

## How To Modify The CALPHAD Example

If you want to study a different thermodynamic system, the current workflow is:

1. replace the constants in [`../src/calphad/main.py`](../src/calphad/main.py),
2. point `--tdb-path` at the desired database,
3. rerun the entrypoint,
4. update docs and tests if the symbolic-reduction behavior changes.

This path is not yet a generic configuration-driven application. The script itself is still the main configuration surface.

## Outputs

`src/calphad/main.py` prints:

- the reduced symbol order,
- the incumbent point,
- the incumbent objective,
- the current certified lower bound,
- timing information,
- and optionally the feasible points captured during point sampling.

Interpret the final point in the reduced symbol order printed by the script.
