# MINLP Workflow

This document covers the generic mixed-integer branch-and-bound solver in [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py) and the problem-definition pattern used by the benchmark scripts in [`../src/examples`](../src/examples).

## Relevant Files

- [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py)
  - generic mixed-integer branch-and-bound engine.
- [`../src/utilities/utils.py`](../src/utilities/utils.py)
  - shared lower-bound, sampling, and gradient-pruning helpers.
- [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
  - interval domain representation.
- [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
  - McCormick relaxation support.
- benchmark/problem scripts in [`../src/examples`](../src/examples)
  - explicit problem encodings and runtime defaults.

## Solver Contract

`optimizer.MINLP.optimize(...)` expects:

- `X`
  - an [`IntervalTensor`](../src/interval_analysis/interval_tensor.py) root domain.
- `interval_cost`
  - an objective callable that supports:
    - a point tensor of shape `(dim,)`,
    - a batched point tensor of shape `(dim, batch)`,
    - a tuple of per-variable interval objects for interval evaluation.
- `constraints`
  - optional inequality callable using the convention `g(x) <= 0`.
- `integer_indices`
  - integer coordinates as indices or a dense boolean mask.

Optional inputs include:

- `grad_fn`
  - used for gradient-aware pruning on continuous coordinates.
- `constraint_dependency_mask`
  - variable-to-constraint dependency metadata.
- `bound_method`
  - `interval` or `mccormick`.
- branching, logging, sampling, and termination controls.

## How The Solver Works

At a high level, the MINLP loop:

1. canonicalizes integer coordinates to their integer hull,
2. filters obviously infeasible boxes,
3. performs an initial split,
4. computes objective lower bounds,
5. samples or locally refines incumbents,
6. branches on active boxes,
7. stops when a termination criterion is met.

The loop is correctness-first:

- it uses explicit mixed-variable branching,
- it preserves conservative interval or McCormick lower bounds,
- it favors auditable problem encodings over heavy abstraction.

## Lower Bounds

The MINLP solver supports two lower-bound modes:

- `interval`
  - evaluate the interval objective directly on each box.
- `mccormick`
  - use McCormick relaxations, with interval fallback when the compiled or legacy McCormick path cannot certify a better bound.

The lower-bound mode is set per problem script. Most current benchmark files default to `interval`.

## Termination Controls

The solver can stop on any of these conditions:

- relative incumbent gap,
- maximum box width across the active frontier,
- maximum active-frontier variable span,
- iteration limit,
- or exhaustion of active boxes.

Benchmark files usually define these values as script-level constants such as:

- `EPSILON`
- `RELATIVE_GAP_TOLERANCE`
- `BOX_WIDTH_TOLERANCE`
- `FRONTIER_SPAN_TOLERANCE`
- `MAX_ITERATIONS`

## Problem-Definition Pattern

Most benchmark files follow the same structure:

1. declare bounds, integer indices, and reference metadata,
2. define `objective(...)`,
3. define `constraints(...)` in `g(x) <= 0` form,
4. expose `build_problem_setup(...)`,
5. optionally expose `solve_*`,
6. provide a `main()` function for command-line execution.

Typical dictionary keys returned by `build_problem_setup(...)`:

- `domain`
- `interval_cost`
- `constraints`
- `integer_indices`
- `known_objective` or similar reference metadata
- benchmark-specific extras such as gradients, dependency masks, or Pyomo builders

## Minimal Programmatic Example

```python
import torch

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize

torch.set_default_dtype(torch.float64)

def objective(x):
    return (x[0] - 2.0) ** 2

domain = IntervalTensor(
    torch.tensor([0.0], dtype=torch.float64),
    torch.tensor([5.0], dtype=torch.float64),
)

point, value, lower_bound, info = optimize(
    domain,
    objective,
    constraints=None,
    integer_indices=[0],
    bound_method="interval",
    return_lower_bound=True,
    return_info=True,
)
```

See [`../tests/test_minlp.py`](../tests/test_minlp.py) for more complete usage patterns.

## Writing A New Benchmark

Use the existing problem scripts as templates.

For a new benchmark:

1. keep the problem constants and formulation in one file,
2. document the source and sign convention,
3. encode constraints as `g(x) <= 0`,
4. return explicit reference metadata when known,
5. update [`BENCHMARKS.md`](BENCHMARKS.md).

If the source problem is a maximization problem, state clearly whether the repository file:

- preserves maximization externally, or
- negates the objective to fit the repository's minimization convention.

The Chimera scripts are the current example of a negated objective with explicit documentation.
