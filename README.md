# IntervalAnalysis

IntervalAnalysis is a PyTorch-based prototype for reduced CALPHAD Gibbs-energy optimization. It combines symbolic reduction from pycalphad with interval arithmetic, McCormick relaxations, affine constraint propagation, and a batched branch-and-bound loop.

## Current Repository Shape

The current codebase is organized around one experiment-style optimization entrypoint in [`src/main.py`](src/main.py). The main components are:

- fixed-`T,P` CALPHAD model construction and symbolic equality elimination in [`src/tdb.py`](src/tdb.py)
- interval arithmetic in [`src/interval_analysis/interval_tensor.py`](src/interval_analysis/interval_tensor.py)
- McCormick relaxations in [`src/mccormick/mccormick.py`](src/mccormick/mccormick.py)
- branch-and-bound search in [`src/optimizer/optimization_loop.py`](src/optimizer/optimization_loop.py)
- shared pruning, propagation, splitting, incumbent search, and lower-bound helpers in [`src/utils.py`](src/utils.py)
- lower-bound comparison helpers in [`src/lower_bound_benchmark.py`](src/lower_bound_benchmark.py)

This is still an experiment-oriented solver. Most run settings remain Python constants in `src/main.py`, with a small CLI for the most common runtime overrides.

## Current Solver Flow

1. [`src/main.py`](src/main.py) defines the thermodynamic state, components, phases, composition target, and optimization settings.
2. [`build_problem_setup(...)`](src/main.py) constructs a [`CalphadGibbsProblem`](src/tdb.py), compiles the reduced torch objective, and builds the deferred constraint bundle.
3. [`build_constraint_bundle(...)`](src/utils.py) converts deferred equalities into paired inequalities using `CONSTRAINT_EPS`, compiles a batched constraint callable, and extracts the affine subset as `constraints.affine_a` and `constraints.affine_b`.
4. The initial unit box is tightened once by [`propagate_constraint_boxes(...)`](src/utils.py) before optimization starts.
5. [`optimize(...)`](src/optimizer/optimization_loop.py) runs a batched branch-and-bound loop:
   - split boxes along wide dimensions
   - tighten new boxes with affine constraint propagation
   - prune infeasible or derivative-inconsistent boxes
   - compute interval or McCormick lower bounds
   - sample feasible incumbents
   - keep boxes whose lower bound does not exceed the current incumbent
6. The loop stops when no active boxes remain or the selected convergence rule is satisfied.

## Constraint Handling

Deferred constraints are built from the reduced symbolic problem in [`src/tdb.py`](src/tdb.py) and compiled in [`src/utils.py`](src/utils.py).

- one-sided deferred inequalities stay one-sided
- deferred equalities become two inequalities with tolerance `CONSTRAINT_EPS`
- the affine subset is propagated with [`propagate_affine_box_domains(...)`](src/utils.py)
- nonlinear deferred constraints are still handled conservatively by interval feasibility pruning

Constraint propagation currently runs:

- once on the initial reduced domain in [`build_problem_setup(...)`](src/main.py)
- on the first split batch in [`optimize(...)`](src/optimizer/optimization_loop.py)
- on every newly generated child batch before pruning and lower-bound evaluation

The propagation helper is vectorized over box batches and constraints within each chunk, and it automatically chooses a conservative chunk size when the caller does not provide one.

## Lower Bounds

The solver supports two lower-bound modes:

- `interval`: plain interval lower bounds
- `mccormick`: bundle McCormick lower bounds built from multiple anchors and pruned to `MC_BUNDLE_SIZE`

The optimization loop currently uses [`build_lower_bound_fn(...)`](src/utils.py) to evaluate scalar lower bounds for active and child boxes. The codebase still contains helpers that expose retained affine cut bundles for diagnostics and benchmarking, but the active branch-and-bound loop does not currently carry cut state from parent boxes to children.

## Running The Entrypoint

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default experiment:

```bash
python src/main.py
```

Useful runtime overrides:

```bash
python src/main.py \
  --tdb-path /path/to/file.tdb \
  --bound-method mccormick \
  --convergence-criterion GUB \
  --epsilon 1e-4 \
  --mc-bundle-size 4
```

Environment variables are also supported for the same runtime-facing settings:

- `TDB_PATH`
- `BOUND_METHOD`
- `CONVERGENCE_CRITERION`
- `EPSILON`
- `MC_BUNDLE_SIZE`

Relative TDB paths are resolved from the `src/` directory.

## Current Configuration Surface

Most experiment settings still live as constants in [`src/main.py`](src/main.py):

- thermodynamic inputs: `T`, `P`, `N_TOTAL`
- system definition: `COMPONENTS`, `PHASES`, `X_TARGET`
- feasibility tolerances: `CONSTRAINT_EPS`, `MAX_CONSTRAINT_VIOLATION`
- optimizer behavior: `OPTIMIZER_RULE`, `CONVERGENCE_CRITERION`, `EPSILON`
- branching settings: `SPLIT_DIMENSIONS`, `SPLIT_POINTS`, `TOP_K_BOXES`
- lower-bound settings: `BOUND_METHOD`, `MC_CUT_POINTS`, `MC_BUNDLE_SIZE`
- incumbent search settings: `NPOINTS`

Only a subset of these are exposed through the CLI today.

## GPU-Oriented Choices

The code is not fully GPU-native end to end, but the hot numerical paths lean that way:

- interval and McCormick kernels operate on torch tensors
- active boxes are stored in batched tensor form
- affine constraint propagation is vectorized and chunked for memory safety
- symbolic setup is cached in [`_build_cached_problem_artifacts(...)`](src/main.py)
- derivative pruning and lower-bound evaluation operate over batches

Important limitations remain:

- local optimization in [`src/utils.py`](src/utils.py) is still Python-heavy
- nonlinear constraint handling still builds interval tuples on the host side
- the optimization loop still prints every iteration
- the documented propagation distributed mode is an internal helper path, not part of the current main entrypoint

## Validation

Syntax-check the main modules:

```bash
python -m py_compile src/main.py src/lower_bound_benchmark.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

Run the test suite:

```bash
pytest
```
