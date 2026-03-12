# AGENTS.md

## Repository State

This repository is a PyTorch-based global optimization prototype for reduced CALPHAD Gibbs-energy problems. The current implementation combines:

- symbolic model construction and constraint elimination in [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py)
- interval arithmetic in [`src/interval_analysis/interval_tensor.py`](/Users/kittan/optim/IntervalAnalysis/src/interval_analysis/interval_tensor.py)
- McCormick relaxations in [`src/mccormick/mccormick.py`](/Users/kittan/optim/IntervalAnalysis/src/mccormick/mccormick.py)
- branch-and-bound orchestration in [`src/optimizer/optimization_loop.py`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py)
- shared pruning, splitting, sampling, and local-search helpers in [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py)
- a runnable entrypoint in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py)

This file is meant to orient coding agents to the code that exists now, not to a planned future architecture.

## Global Guardrails

- Use `torch.float64` for numerical work unless there is a very strong reason not to.
- Preserve deterministic behavior. The repository currently seeds PyTorch and NumPy in the main execution paths.
- Prefer vectorized tensor operations over Python loops when changing numerical kernels.
- Be careful with pruning logic. Any lower-bound change must remain a valid underestimate before using it to discard boxes.
- Keep CALPHAD-specific symbolic logic in `tdb.py`; do not scatter TDB parsing logic into optimizer files.
- Update docstrings and this file when the repository structure or workflow meaningfully changes.

## Current Layout

- [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py)
  Configures one optimization run: database path, phases, composition target, tolerances, split settings, and McCormick cut-point count.

- [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py)
  Builds fixed-`T,P` symbolic Gibbs expressions from pycalphad, eliminates solvable equality constraints symbolically, and compiles reduced torch callables.

- [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py)
  Holds most shared mechanics:
  - custom `LBFGSB`
  - constraint bundling
  - interval/McCormick box construction helpers
  - derivative and constraint pruning
  - box splitting
  - incumbent search by sampling or local optimization
  - convergence checks

- [`src/optimizer/optimization_loop.py`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py)
  Runs the active-set branch-and-bound loop over box tensors `A`, `B`, and lower bounds `C`.

- [`src/interval_analysis/interval_tensor.py`](/Users/kittan/optim/IntervalAnalysis/src/interval_analysis/interval_tensor.py)
  Implements outward-rounded interval arithmetic with torch dispatch.

- [`src/mccormick/mccormick.py`](/Users/kittan/optim/IntervalAnalysis/src/mccormick/mccormick.py)
  Implements McCormick convex/concave relaxations and torch dispatch for the same operator family.

- [`tests/`](/Users/kittan/optim/IntervalAnalysis/tests)
  Contains regression and behavior tests for the current prototype.

## How The Solver Works Today

1. [`main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py) builds a [`CalphadGibbsProblem`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py) and asks it for:
   - a reduced torch objective callable
   - a reduced symbolic expression
   - the reduced decision-variable ordering

2. [`build_constraint_bundle(...)`](/Users/kittan/optim/IntervalAnalysis/src/utils.py) converts deferred equalities into paired inequality constraints with tolerance.

3. [`optimize(...)`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py) initializes a box domain, splits it, prunes by:
   - derivative screening
   - interval constraint infeasibility
   - incumbent comparison using McCormick lower bounds

4. The loop repeatedly:
   - selects the lowest-bound active boxes
   - samples or optimizes locally for a better incumbent
   - splits selected boxes
   - prunes the resulting children
   - appends surviving children back into the active set

## Agent Guidance By File

### `src/tdb.py`

- Treat this file as the symbolic front-end.
- Preserve deterministic symbol ordering.
- Avoid adding `sp.simplify(...)` in hot or global build paths unless necessary; this file intentionally uses targeted simplification and branch collapse.
- If you change constraint elimination, re-check:
  - deferred constraint generation
  - reduced symbol ordering
  - compatibility with both interval and McCormick backends

### `src/utils.py`

- This is the heaviest “glue” file in the repository.
- Prefer improving tensor batching here before changing the high-level optimizer loop.
- Be careful when changing:
  - `rule_out_domains_derivatives`
  - `rule_out_domains_constraints`
  - `compute_mc_lower_bounds`
  - `split_boxes_multidim`
- These routines directly affect correctness and throughput.

### `src/optimizer/optimization_loop.py`

- Keep the active-box tensors aligned: `A[i]`, `B[i]`, and `C[i]` must always refer to the same box.
- Any change to pruning or selection order can change determinism and search behavior.
- If you change box ranking or branching, verify that incumbent updates and convergence checks still use compatible semantics.

### `src/interval_analysis/interval_tensor.py`

- This file is a tensor kernel, not just a container.
- Favor masked tensor code over host-side `if torch.any(...)` branching where practical.
- Conservative enclosure is more important than prettiness of bounds.
- NaN handling should remain conservative.

### `src/mccormick/mccormick.py`

- Validity of lower bounds matters more than aggressiveness.
- Multi-cut logic must only intersect bounds that were actually built at those anchors.
- Keep an eye on GPU-friendliness here too: avoid unnecessary host-side branching in hot operator paths.

## What Is True Right Now

- The repository supports both interval arithmetic and McCormick relaxations.
- The branch-and-bound path currently uses McCormick lower bounds for pruning.
- Constraint evaluation is batched through a single lambdified callable in `build_constraint_bundle`.
- `split_boxes_multidim` is currently written to be permissive about input shape and split-count normalization.
- `main.py` is configured as a concrete experiment script, not a general CLI.

## Safe Change Patterns

- Good targets:
  - vectorizing tensor kernels
  - reducing Python overhead in pruning helpers
  - improving documentation and diagnostics
  - adding correctness checks around pruning

- High-risk targets:
  - changing McCormick bound validity
  - altering symbolic elimination in `tdb.py`
  - changing the meaning of deferred constraints
  - modifying active-set bookkeeping in the optimizer loop

## Suggested Validation After Changes

- Run:
```bash
python -m py_compile src/main.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

- When numerical behavior changes, also run:
```bash
pytest
```

- If you touched a hot tensor path, note whether the change is intended to improve:
  - correctness
  - determinism
  - GPU throughput
  - all three

## Documentation Policy

When updating this repository:

- prefer concise docstrings on functions and methods
- keep README high-level
- keep this file aligned with the code that actually exists
- do not leave this file describing components that are not present in `src/`
