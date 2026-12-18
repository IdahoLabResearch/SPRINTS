# Design
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This repository has one shared numerical core and two solver-facing workflows built on top of it.

## Architectural Split

### Shared numerical core

These modules support both workflows:

- [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
  - outward-rounded interval arithmetic over torch tensors.
- [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
  - McCormick convex/concave relaxation machinery and compiled cut support.
- [`../src/utilities/utils.py`](../src/utilities/utils.py)
  - shared helpers for constraint bundling, affine propagation, lower bounds, point sampling, and local optimization.

### Workflow 1: reduced CALPHAD optimization

This path is centered on:

- [`../src/calphad/main.py`](../src/calphad/main.py)
- [`../src/calphad/tdb.py`](../src/calphad/tdb.py)
- [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)

It builds a fixed-`T,P` Gibbs-energy problem from a TDB file, performs conservative symbolic elimination, then solves the reduced continuous problem with interval or McCormick lower bounds.

### Workflow 2: generic MINLP and benchmark scripts

This path is centered on:

- [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py)
- the problem scripts in [`../src/examples`](../src/examples)
- the adapter-backed suite in [`../src/minlp_examples`](../src/minlp_examples)

It packages benchmark problems as explicit objective/constraint files and solves them with a correctness-first mixed-integer branch-and-bound loop.

## CALPHAD Workflow

The CALPHAD execution path is:

1. [`build_problem_setup(...)`](../src/calphad/main.py) resolves the TDB path and thermodynamic constants.
2. [`CalphadGibbsProblem`](../src/calphad/tdb.py) builds symbolic phase expressions with `pycalphad`, freezes `T`, `P`, and `R`, and performs conservative symbolic elimination.
3. [`build_constraint_bundle(...)`](../src/utilities/utils.py) converts deferred equalities into paired inequalities and extracts any affine rows for propagation.
4. [`../src/calphad/main.py`](../src/calphad/main.py) constructs the reduced unit box and a constraint-dependency mask.
5. [`optimize(...)`](../src/optimizer/optimization_loop.py) runs batched branch-and-bound with:
   - interval feasibility checks,
   - derivative-based pruning for continuous variables,
   - scalar interval or McCormick lower bounds,
   - point sampling or local search for incumbents.

Important design choices:

- Symbolic elimination is conservative by default. Cheap internal normalizations and selected affine equalities are substituted; harder constraints remain deferred.
- Affine constraint rows are compiled as metadata in [`../src/utilities/utils.py`](../src/utilities/utils.py), and the CALPHAD setup uses shared constraint tightening once on the root box. The current shipped CALPHAD loop does not repeatedly call affine propagation after branching.
- Nonlinear deferred constraints are enforced numerically, not symbolically propagated.
- The active set carries scalar lower bounds, not a growing cut bundle per box.

## MINLP Workflow

The MINLP execution path is:

1. A problem file creates an [`IntervalTensor`](../src/interval_analysis/interval_tensor.py) root domain and objective/constraint callables.
2. The problem file provides integer-variable metadata and any benchmark-specific reference values.
3. [`optimize(...)`](../src/optimizer/MINLP.py) canonicalizes integer bounds, optionally prunes with interval constraints and gradient information, and performs mixed-variable branching.
4. Lower bounds come from either:
   - direct interval evaluation,
   - or McCormick relaxations with fallback to interval bounds when needed.
5. The solver stops on explicit termination criteria:
   - relative incumbent gap,
   - per-box width tolerance,
   - active-frontier span tolerance,
   - or iteration limit.

Compared with the CALPHAD loop, the MINLP loop currently favors explicit problem definitions and correctness over aggressive propagation.

## Benchmark Layer

The files in [`../src`](../src) are not all equivalent.

- [`../src/calphad/main.py`](../src/calphad/main.py) is the CALPHAD example/entrypoint.
- [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py) is the generic MINLP solver.
- The remaining top-level problem scripts define benchmark instances or reconstructed published problems and usually expose:
  - `build_problem_setup(...)`
  - `solve_*`
  - `main()`

The benchmark catalog lives in [`BENCHMARKS.md`](BENCHMARKS.md).

## Pyomo Validation Layer

Pyomo is used only as a reference-model bridge for the curated MINLPLib workflow:

- [`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py)
- [`../src/minlp_examples/catalog.py`](../src/minlp_examples/catalog.py)
- [`../src/minlp_examples/main.py`](../src/minlp_examples/main.py)

That code loads official MINLPLib `py` exports, reconstructs reference models, and cross-checks official `p1.sol` solution files. It is validation tooling, not a generic Pyomo frontend for the repository.

## Runtime Philosophy

The current codebase prefers:

- `torch.float64`,
- deterministic settings in most benchmark scripts,
- vectorized tensor operations in hot paths,
- explicit benchmark definitions over heavy abstraction.

The repository does not yet provide:

- a single unified CLI,
- a packaging layer with stable public APIs,
- or a configuration system that covers every script.

## File Responsibilities

```text
src/
  calphad/main.py             CALPHAD entrypoint and runtime configuration
  calphad/tdb.py              symbolic CALPHAD model construction and elimination
  calphad/CrFe_Jacob.tdb      sample thermodynamic database
  optimizer/optimization_loop.py
                              CALPHAD branch-and-bound loop
  optimizer/MINLP.py          generic mixed-integer branch-and-bound solver
  minlp_examples/             curated MINLPLib adapter, catalog, and CLI runner
  interval_analysis/interval_tensor.py
                              interval primitives
  mccormick/mccormick.py      McCormick primitives
  utilities/utils.py          shared numerical helpers
  examples/                   benchmark definitions and benchmark-specific drivers
```

## Validation Expectations

After documentation or structural changes:

```bash
python -m py_compile \
  src/calphad/main.py \
  src/optimizer/MINLP.py \
  src/utilities/utils.py \
  src/calphad/tdb.py \
  src/optimizer/optimization_loop.py \
  src/interval_analysis/interval_tensor.py \
  src/mccormick/mccormick.py
```

After numerical or solver changes:

```bash
pytest
```
