# DESIGN.md

## Purpose

This repository implements a deterministic prototype for reduced CALPHAD Gibbs-energy optimization in PyTorch. The current design combines:

- symbolic model construction and equality elimination in [`../src/tdb.py`](../src/tdb.py)
- interval arithmetic in [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
- McCormick relaxations in [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
- affine constraint propagation, pruning, splitting, and lower-bound helpers in [`../src/utils.py`](../src/utils.py)
- a batched branch-and-bound loop in [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
- a single experiment-style entrypoint in [`../src/main.py`](../src/main.py)

This document describes the code that exists today.

## Execution Model

The current run path is:

1. [`build_problem_setup(...)`](../src/main.py) resolves the TDB path and builds a [`CalphadGibbsProblem`](../src/tdb.py).
2. [`../src/tdb.py`](../src/tdb.py) freezes the thermodynamic state, eliminates solvable equalities symbolically, and returns a reduced symbolic Gibbs objective together with torch-callable evaluation functions.
3. [`build_constraint_bundle(...)`](../src/utils.py) compiles deferred constraints into one batched inequality callable and records the affine subset as `constraints.affine_a` and `constraints.affine_b`.
4. The initial unit box over the reduced variables is tightened once with [`propagate_constraint_boxes(...)`](../src/utils.py).
5. [`optimize(...)`](../src/optimizer/optimization_loop.py) performs batched branch-and-bound over active lower corners `A`, upper corners `B`, and scalar lower bounds `C`.

## Current Solver Flow

The optimization loop currently works like this:

1. Start from the propagated reduced domain from [`build_problem_setup(...)`](../src/main.py).
2. Split the active domain along the widest selected dimensions using [`split_boxes_multidim(...)`](../src/utils.py).
3. Tighten the resulting box batch with affine constraint propagation.
4. Prune boxes using:
   - deferred-constraint infeasibility via interval evaluation
   - derivative screening against global box bounds
   - incumbent comparison through scalar lower bounds
5. Build lower bounds with [`build_lower_bound_fn(...)`](../src/utils.py) using either:
   - interval lower bounds, or
   - McCormick bundle lower bounds
6. Search for better incumbents by point sampling or local optimization via [`select_local_min_candidate(...)`](../src/utils.py).
7. Split promising boxes, propagate and prune the children, then append survivors with [`append_pruned_boxes(...)`](../src/utils.py).
8. Stop when no active boxes remain or the chosen convergence rule is met.

## Constraint Design

Constraint handling is intentionally split into two layers:

- symbolic reduction in [`../src/tdb.py`](../src/tdb.py)
- numerical enforcement and pruning in [`../src/utils.py`](../src/utils.py)

The current design choices are:

- deferred equalities are converted into paired inequalities using `CONSTRAINT_EPS`
- the affine subset is extracted once and attached to the compiled constraint callable
- affine rows are propagated by [`propagate_affine_box_domains(...)`](../src/utils.py)
- nonlinear deferred constraints are not propagated symbolically; they are handled by interval infeasibility checks

Propagation is applied:

- once to the initial unit box in [`../src/main.py`](../src/main.py)
- once to the initial split batch in [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
- once to every newly created child batch before pruning and lower-bound evaluation

The propagation helper is chunked by default so the temporary `(num_boxes, num_constraints, dim)` working set does not always materialize in full.

## Lower-Bound Design

The codebase currently supports three related McCormick paths in [`../src/utils.py`](../src/utils.py):

- `compute_mc_lower_bounds_single_cut(...)` for legacy single-cut comparisons
- `compute_mc_lower_bounds_with_cut_state(...)` for diagnostics that need retained affine bundles
- `compute_mc_lower_bounds(...)` for the scalar lower bounds used by the optimization loop

The active branch-and-bound loop currently uses only scalar bounds through [`build_lower_bound_fn(...)`](../src/utils.py). It does not carry parent cut state forward in the active set.

## GPU-Oriented Choices

The present design tries to keep hot numerical work in torch:

- interval and McCormick kernels are batched tensor operations
- active boxes are stored in aligned tensors
- affine propagation is vectorized across boxes and constraint chunks
- symbolic setup is cached with `lru_cache` in [`../src/main.py`](../src/main.py)

Important non-goals or limits of the current design:

- the repository is not yet a full configuration-driven CLI
- local optimization remains Python-heavy
- some pruning logic still converts box batches into interval tuples
- distributed propagation support exists only as an internal helper option and is not wired into the main entrypoint

## Current Configuration Surface

The main configuration still lives mostly in constants in [`../src/main.py`](../src/main.py):

- thermodynamic state
- components, phases, and target composition
- feasibility tolerances
- branching controls
- lower-bound controls
- incumbent-search controls

The runtime CLI currently exposes:

- `--tdb-path`
- `--bound-method`
- `--convergence-criterion`
- `--epsilon`
- `--mc-bundle-size`

## Repository Layout Today

```text
IntervalAnalysis/
  README.md
  docs/
    AGENTS.md
    DESIGN.md
  src/
    main.py
    lower_bound_benchmark.py
    tdb.py
    utils.py
    optimizer/
      optimization_loop.py
    interval_analysis/
      interval_tensor.py
    mccormick/
      mccormick.py
  tests/
    test_interval_tensor.py
    test_runtime_controls.py
```

## Validation Expectations

After documentation or structural updates:

```bash
python -m py_compile src/main.py src/lower_bound_benchmark.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

After numerical changes:

```bash
pytest
```
