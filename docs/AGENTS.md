# AGENTS.md

Keep `README.md`, `docs/DESIGN.md`, and this file aligned with the code that actually exists in `src/`.

## Repository State

This repository is a reduced CALPHAD Gibbs-energy optimization prototype in PyTorch. The current implementation is centered on:

- symbolic model construction and equality elimination in [`../src/tdb.py`](../src/tdb.py)
- interval arithmetic in [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
- McCormick relaxations in [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
- shared propagation, pruning, splitting, incumbent search, and lower-bound helpers in [`../src/utils.py`](../src/utils.py)
- branch-and-bound orchestration in [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
- one experiment-style entrypoint in [`../src/main.py`](../src/main.py)
- lower-bound comparison helpers in [`../src/lower_bound_benchmark.py`](../src/lower_bound_benchmark.py)

Do not document files or workflows that are absent from `src/`.

## Global Guardrails

- Use `torch.float64` unless there is a strong reason not to.
- Preserve deterministic behavior in existing seeded paths.
- Prefer vectorized tensor operations in hot numerical code.
- Keep pruning conservative. A lower bound must remain valid before a box is discarded.
- Keep symbolic CALPHAD logic in `tdb.py`, not in optimizer files.
- Update docs when workflow, file layout, or solver behavior changes.

## Current Layout

- [`../src/main.py`](../src/main.py)
  Defines the current experiment constants, builds the reduced problem, propagates the initial domain, and runs the optimizer.

- [`../src/tdb.py`](../src/tdb.py)
  Builds fixed-`T,P` symbolic Gibbs expressions, eliminates solvable equalities, and records deferred constraints.

- [`../src/utils.py`](../src/utils.py)
  Holds shared numerical helpers, including:
  - constraint bundling
  - affine constraint propagation
  - interval and derivative pruning
  - lower-bound construction
  - box splitting
  - incumbent search
  - convergence checks
  - the custom `LBFGSB`

- [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
  Runs the active-set branch-and-bound loop over lower corners `A`, upper corners `B`, and scalar lower bounds `C`.

- [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
  Implements outward-rounded interval arithmetic with torch dispatch.

- [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
  Implements McCormick convex and concave relaxations.

- [`../src/lower_bound_benchmark.py`](../src/lower_bound_benchmark.py)
  Compares interval, legacy single-cut McCormick, and bundle McCormick lower bounds.

- [`../tests`](../tests)
  Holds the current regression tests.

## How The Solver Works Today

1. [`build_problem_setup(...)`](../src/main.py) creates a reduced CALPHAD problem and compiles the objective and constraints.
2. [`build_constraint_bundle(...)`](../src/utils.py) converts deferred equalities into paired inequalities and extracts affine rows for propagation.
3. [`propagate_constraint_boxes(...)`](../src/utils.py) tightens:
   - the initial reduced domain
   - the first split batch
   - every newly created child batch
4. [`optimize(...)`](../src/optimizer/optimization_loop.py) repeatedly:
   - selects the lowest-bound active boxes
   - samples or locally optimizes for a better incumbent
   - splits the selected boxes
   - propagates and prunes the children
   - computes scalar lower bounds
   - appends surviving children back into the active set

## What Is True Right Now

- The main entrypoint is `src/main.py`.
- Runtime overrides currently include `--tdb-path`, `--bound-method`, `--convergence-criterion`, `--epsilon`, and `--mc-bundle-size`.
- Deferred equalities are enforced as paired inequalities with tolerance.
- Affine constraint propagation only uses the affine subset of deferred constraints.
- Nonlinear deferred constraints are still handled by interval pruning, not symbolic propagation.
- The active optimization loop currently uses scalar interval or McCormick lower bounds. It does not carry affine cut state from parent boxes to children.
- The propagation helper internally supports chunking and an optional distributed path, but the main entrypoint runs it in local mode.

## File-Specific Guidance

### `src/tdb.py`

- Preserve deterministic reduced-symbol ordering.
- Be cautious with `sp.simplify(...)` in hot setup paths.
- Re-check deferred constraints and reduced variable order after any elimination change.

### `src/utils.py`

- Treat this as the main numerical glue layer.
- Keep propagation and pruning conservative.
- Prefer improving batching and tensor shape hygiene here before changing the optimizer loop.
- Be careful with:
  - `propagate_affine_box_domains(...)`
  - `rule_out_domains(...)`
  - `compute_mc_lower_bounds(...)`
  - `split_boxes_multidim(...)`
  - `select_local_min_candidate(...)`

### `src/optimizer/optimization_loop.py`

- Keep `A[i]`, `B[i]`, and `C[i]` aligned at every step.
- Preserve the current semantics of pruning, incumbent updates, and convergence checks.
- Avoid adding unnecessary host synchronization in the hot loop.

### `src/interval_analysis/interval_tensor.py`

- Conservative enclosure matters more than cosmetic tightness.
- Prefer masked tensor code over host branching when practical.
- Keep NaN and domain-edge handling conservative.

### `src/mccormick/mccormick.py`

- Lower-bound validity is more important than aggressive cuts.
- Any new cut or anchor logic must remain certified.
- Keep hot operator paths tensor-friendly.

## Safe Change Patterns

- Good targets:
  - vectorizing hot tensor kernels
  - reducing Python overhead in pruning and propagation helpers
  - improving documentation and diagnostics
  - tightening validation around shapes, devices, and tolerances

- High-risk targets:
  - symbolic elimination changes in `tdb.py`
  - deferred-constraint semantics
  - pruning logic that can incorrectly discard feasible boxes
  - active-set bookkeeping in the optimizer loop
  - McCormick bound validity

## Suggested Validation After Changes

```bash
python -m py_compile src/main.py src/lower_bound_benchmark.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

When numerical behavior changes:

```bash
pytest
```
