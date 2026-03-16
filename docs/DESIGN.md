# DESIGN.md

## Purpose

This repository currently implements a deterministic prototype for reduced CALPHAD Gibbs-energy optimization in PyTorch. The present codebase combines:

- symbolic model construction and equality elimination in [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py)
- interval arithmetic in [`src/interval_analysis/interval_tensor.py`](/Users/kittan/optim/IntervalAnalysis/src/interval_analysis/interval_tensor.py)
- McCormick relaxations in [`src/mccormick/mccormick.py`](/Users/kittan/optim/IntervalAnalysis/src/mccormick/mccormick.py)
- a branch-and-bound loop in [`src/optimizer/optimization_loop.py`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py)
- shared pruning, sampling, splitting, and local-search helpers in [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py)
- a single-run experiment entrypoint in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py)
- a comparison entrypoint in [`src/comparison.py`](/Users/kittan/optim/IntervalAnalysis/src/comparison.py) that reuses the same setup and reports against a PyCalphad reference

This document describes the current implementation and the next planned direction, not a larger future framework that has not yet been built.

## Current Execution Model

The repository is presently organized around one configured optimization run plus a reference-comparison helper:

1. [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py) defines the thermodynamic state, components, phases, target composition, and optimizer settings.
2. The entrypoint resolves the TDB path and builds a [`CalphadGibbsProblem`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py).
3. [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py) generates reduced symbolic and torch-callable Gibbs expressions at fixed `T` and `P`.
4. [`build_constraint_bundle(...)`](/Users/kittan/optim/IntervalAnalysis/src/utils.py) compiles deferred constraints into batched inequality callables.
5. [`optimize(...)`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py) runs the active-set branch-and-bound loop over lower corners `A`, upper corners `B`, and lower bounds `C`.
6. [`src/comparison.py`](/Users/kittan/optim/IntervalAnalysis/src/comparison.py) can reuse the same setup, run the optimizer, evaluate the matching PyCalphad equilibrium, and print projection diagnostics for side-by-side inspection.

## Current Solver Flow

The optimization loop currently works like this:

1. Start from the unit box over the reduced decision variables.
2. Split the domain along the widest selected dimensions.
3. Prune boxes using:
   - interval derivative screening
   - deferred-constraint infeasibility
   - incumbent comparison against McCormick lower bounds
4. In McCormick mode, keep one certified affine lower cut per active box and reuse it only on subset child boxes so the active-set guaranteed lower bound remains nondecreasing.
5. Sample feasible candidates or use local optimization to improve the incumbent.
6. Split promising boxes, refine the children, and append survivors back into the active set.
7. Stop when either:
   - no active domains remain, or
   - the configured convergence rule is satisfied

## Current GPU-Oriented Choices

The codebase is not fully GPU-native end to end, but it already leans in that direction:

- interval and McCormick kernels are implemented with torch tensors and dispatch
- the branch-and-bound loop batches boxes in tensor form
- shared point samples for point-based incumbent search are generated once per optimization run and reused across domains
- symbolic gradient lambdas are generated once per optimization run and reused during derivative pruning
- numerical work is intended to remain in `torch.float64`

Important limitations still remain:

- local optimization in [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py) is still Python-heavy and not a strong GPU path
- some pruning orchestration still rebuilds Python tuples and iterates in Python
- progress printing in the hot loop can force host synchronization if left enabled

## Current Configuration Surface

The current run configuration lives mostly as constants in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py):

- TDB path
- components and phases
- target composition
- `T`, `P`, and `N_TOTAL`
- `CONSTRAINT_EPS`
- `OPTIMIZER_RULE`
- `CONVERGENCE_CRITERION`
- `EPSILON`
- `MAX_CONSTRAINT_VIOLATION`
- `SPLIT_DIMENSIONS`
- `SPLIT_POINTS`
- `MC_CUT_POINTS`
- `TOP_K_BOXES`
- `NPOINTS`

At runtime, `--tdb-path` and the `TDB_PATH` environment variable can override the database path. The rest of the experiment configuration still lives in code.

## Near-Term Design Goal

The next planned feature is readable input-file compatibility for the full optimization model configuration.

The desired outcome is:

- `main.py` should be able to read all relevant optimization parameters from a human-readable config file
- users should not need to edit Python source for ordinary experiment changes
- the config format should map directly onto the current single-run experiment model
- validation should fail early with readable errors when the input file is malformed or incomplete

## Proposed Input-File Plan

### Scope for the first version

The first version should support one optimization run per file and mirror the current `main.py` settings closely.

Suggested fields:

- database path
- components
- phases
- composition target
- thermodynamic state
- numerical tolerances
- branching and splitting settings
- McCormick cut settings
- incumbent-sampling settings

### Suggested implementation path

1. Introduce a small config schema in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py) or a nearby helper module.
2. Add a `--config` argument for a readable external file.
3. Merge values in this order:
   - hard-coded defaults
   - config file values
   - explicit command-line overrides
4. Validate types, required keys, and path-like fields before building the thermodynamic problem.
5. Keep the solver internals unchanged at first; the config layer should adapt to the current API instead of reshaping the whole program.

### Non-goals for the first version

- multi-run sweeps
- a full experiment database
- refactoring the entire program into a large CLI framework
- changing solver mathematics as part of configuration work

## Repository Layout Today

```text
IntervalAnalysis/
  README.md
  docs/
    AGENTS.md
    DESIGN.md
  src/
    main.py
    comparison.py
    tdb.py
    utils.py
    optimizer/
      optimization_loop.py
    interval_analysis/
      interval_tensor.py
    mccormick/
      mccormick.py
  tests/
```

## Validation Expectations

After documentation or configuration updates:

```bash
python -m py_compile src/main.py src/comparison.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

When numerical behavior changes:

```bash
pytest
```

When config-file support lands, validation should also include:

- a run using current defaults
- a run using a config file only
- a run where command-line overrides intentionally replace config values
