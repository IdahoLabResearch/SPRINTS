# MINLP Workflow
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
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
  - `interval`, `affine`, or `mccormick`.
- branching, logging, sampling, and termination controls.

## Optimizer Settings

`optimizer.MINLP.optimize(...)` is the authoritative settings surface for the
generic mixed-integer solver. The parameters fall into a few groups.

### Problem Metadata And Safety

- `integer_indices`
  - marks which coordinates must stay integral. Accepts explicit indices or a
    dense boolean mask.
- `grad_fn`
  - optional point gradient used for gradient-aware pruning and tighter
    McCormick anchors on continuous coordinates.
- `constraint_dependency_mask`
  - optional variable-to-constraint dependency metadata. Supplying it avoids
    rediscovering that structure repeatedly.
- `max_constraint_violation`
  - feasibility tolerance applied when checking sampled or warm-start points
    against `g(x) <= 0`.

### Stopping Rules

- `epsilon`
  - backward-compatible fallback tolerance. If the more specific stopping
    tolerances below are omitted, this value is used for them.
- `relative_gap_tolerance`
  - stop when the certified relative incumbent gap is small enough.
- `box_width_tolerance`
  - stop splitting continuous coordinates once their box widths are below this
    threshold.
- `frontier_span_tolerance`
  - stop when the entire active frontier has collapsed to a small enough hull.
- `max_iterations`
  - hard cap on branch-and-bound iterations.

### Branching And Frontier Size

- `split_dimensions`
  - how many branchable coordinates to split at each non-root iteration.
- `initial_split_dimensions`
  - separate root-frontier version of `split_dimensions`. Leave `None` to reuse
    `split_dimensions`.
- `split_points`
  - how many interior cut points to use when splitting a coordinate after the
    root step.
- `initial_split_points`
  - separate root-frontier version of `split_points`. Leave `None` to reuse
    `split_points`.
- `top_k_boxes`
  - maximum frontier size kept after ranking boxes by lower bound.

### Incumbent Search And Warm Starts

- `npoints`
  - number of point samples used when looking for feasible incumbents inside
    active boxes.
- `sampling_batch_target_bytes`
  - sampling batch-size budget. Useful when large point batches would otherwise
    overrun device memory.
- `initial_incumbent`
  - optional warm-start point from a prior solve or known feasible solution.
- `initial_gub`
  - initial objective cutoff. Use it with or without `initial_incumbent`.
- `catch_feasible`
  - when `True`, retain the feasible points found by the sampler instead of
    only the best incumbent.

### Lower-Bound Controls

- `bound_method`
  - lower-bound engine. `interval` uses direct interval arithmetic, `affine`
    adds affine dependency tracking, and `mccormick` uses McCormick relaxations
    with interval fallback where needed.
- `mc_backend`
  - internal McCormick backend selection. `auto` is the normal choice.
- `mc_artifacts`
  - advanced/internal hook for precompiled McCormick artifacts. Most
    handwritten problems should leave this as `None`.
- `require_affine_no_interval_fallback`
  - stricter affine-mode guard. When `True`, the solver raises instead of
    silently falling back to plain interval lower bounds.

### Logging And Return Values

- `log_every`
  - iteration logging interval. Use `0` to disable progress logs.
- `log_full_variable_spans`
  - when logging is on, print the whole variable-span vector instead of only
    the maximum span.
- `return_lower_bound`
  - include the final certified lower bound in the return tuple.
- `return_info`
  - include the solver telemetry dictionary in the return tuple.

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

The current branching policy is intentionally simple:

- split the widest branchable dimension,
- partition it uniformly,
- sample feasible incumbents inside the selected boxes.

Earlier golden-section and interval-Newton branches were removed because they
were either unused or not reliable enough to justify the extra surface area.

## Lower Bounds

The MINLP solver supports two lower-bound modes:

- `interval`
  - evaluate the interval objective directly on each box.
- `affine`
  - evaluate the interval objective with affine dependency tracking.
- `mccormick`
  - use McCormick relaxations, with interval fallback when the compiled or legacy McCormick path cannot certify a better bound.

The lower-bound mode is set per problem script. Most current benchmark files default to `interval`.

`OBJECTIVE_RELAXATION_MODE` is not a generic MINLP accelerator. That knob is
part of the CALPHAD runtime metadata path and only affects lower bounds when a
CALPHAD objective is carrying the matching McCormick relaxation metadata.

## Empirical Status

The generic MINLP path is the strongest part of the repository today on
bounded algebraic models with moderate structure reuse.

- It works well on the curated algebraic examples such as NVS20, Flay02m,
  Windfac, Integer2, and the moon-landing benchmark, where interval or
  McCormick lower bounds remain informative enough for sampled incumbents to
  drive pruning.
- The affine and McCormick machinery is still conservative, but it is usually
  good enough on these smaller structured problems to make branch-and-bound
  productive.
- The hardest adapter-backed MINLPLib cases remain the clearest failure mode.
  When a problem contains dense repeated arithmetic or weakly informative
  interval structure, the solver can still end up exploring a large frontier
  with limited certification progress.

For a cross-repository summary of what succeeded, what failed, and where to
push next, see [`STATUS.md`](STATUS.md).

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

## CLI Mapping For The Curated MINLPLib Runner

[`../src/minlp_examples/main.py`](../src/minlp_examples/main.py) exposes the
most useful `optimize(...)` controls directly on the command line.

- `--bound-method`
  - maps to `bound_method`.
- `--epsilon`
  - used for `epsilon` and `relative_gap_tolerance`.
- `--box-width-tolerance`
  - maps to `box_width_tolerance`.
- `--frontier-span-tolerance`
  - maps to `frontier_span_tolerance`.
- `--split-points`
  - maps to `split_points`.
- `--initial-split-points`
  - maps to `initial_split_points`.
- `--split-dimensions`
  - maps to `split_dimensions`.
- `--initial-split-dimensions`
  - maps to `initial_split_dimensions`.
- `--top-k-boxes`
  - maps to `top_k_boxes`.
- `--npoints`
  - maps to `npoints`.
- `--max-iterations`
  - maps to `max_iterations`.
- `--sampling-batch-target-bytes`
  - maps to `sampling_batch_target_bytes`.
- `--log-every`
  - maps to `log_every`.
- `--log-full-variable-spans`
  - maps to `log_full_variable_spans`.
- `--allow-affine-lower-bound-fallbacks`
  - relaxes the runner's stricter affine-only certification requirement.

The curated runner also adds a few workflow-level flags that are not solver
knobs themselves:

- `--device`
  - choose `auto` or an explicit torch device.
- `--benchmark`
  - choose specific named cases.
- `--family`
  - filter the catalog by family.
- `--list`
  - print the active benchmark names and metadata.
- `--skip-optimize`
  - inspect metadata and the reduced model without running branch-and-bound.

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

Use [`HOW_TO_USE.md`](HOW_TO_USE.md) for the step-by-step setup and copy-paste template.

At minimum, a new file in [`../src/examples`](../src/examples) should:

1. keep the problem constants and formulation in one file,
2. expose `build_problem_setup(...)`,
3. encode constraints as `g(x) <= 0`,
4. return explicit reference metadata when known,
5. expose `main()` so the file can be run with `python -m examples.<name>`,
6. update [`BENCHMARKS.md`](BENCHMARKS.md) when the file is meant to stay in the repository.

If the source problem is a maximization problem, state clearly whether the repository file:

- preserves maximization externally, or
- negates the objective to fit the repository's minimization convention.
