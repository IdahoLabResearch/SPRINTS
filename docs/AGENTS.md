Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
# AGENTS.md

Keep the repository-facing docs aligned with the code that actually exists today:

- [`../README.md`](../README.md)
- [`STATUS.md`](STATUS.md)
- [`HOW_TO_USE.md`](HOW_TO_USE.md)
- [`../CONTRIBUTING.md`](../CONTRIBUTING.md)
- [`DESIGN.md`](DESIGN.md)
- [`CALPHAD.md`](CALPHAD.md)
- [`MINLP.md`](MINLP.md)
- [`PYOMO.md`](PYOMO.md)
- [`BENCHMARKS.md`](BENCHMARKS.md)
- [`REPO_LAYOUT.md`](REPO_LAYOUT.md)
- [`TESTING.md`](TESTING.md)
- this file

Do not describe workflows, packaging, or abstractions that are not present in `src/`.

## Repository Truths

This codebase has two solver-facing paths:

- a reduced CALPHAD workflow built around [`../src/calphad/main.py`](../src/calphad/main.py), [`../src/calphad/tdb.py`](../src/calphad/tdb.py), and [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py),
- a generic MINLP workflow built around [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py), the problem scripts in [`../src/examples`](../src/examples), and the adapter-backed suite in [`../src/minlp_examples`](../src/minlp_examples).

Both paths reuse:

- [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
- [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
- [`../src/utilities/utils.py`](../src/utilities/utils.py)

Pyomo is only used in the MINLPLib adapter bridge. It is not the repository's primary optimizer interface.

## Global Guardrails

- Use `torch.float64` unless there is a strong reason not to.
- Preserve deterministic behavior in benchmark scripts that currently seed torch and enable deterministic algorithms.
- Keep pruning conservative. A lower bound must remain valid before a box is discarded.
- Keep symbolic CALPHAD logic in [`../src/calphad/tdb.py`](../src/calphad/tdb.py), not in the optimizer loops.
- Keep benchmark formulations auditable inside their own files.
- Update the docs when solver behavior, file layout, or user-facing workflow changes.

## What Each Area Owns

### CALPHAD

- [`../src/calphad/main.py`](../src/calphad/main.py)
  - runtime configuration, fixed thermodynamic constants, problem setup, and CLI.
- [`../src/calphad/tdb.py`](../src/calphad/tdb.py)
  - symbolic CALPHAD model construction, `T,P,R` freezing, and conservative elimination.
- [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
  - continuous branch-and-bound loop for the reduced CALPHAD problem.

### Generic MINLP

- [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py)
  - mixed-integer branch-and-bound, branching, termination, and lower-bound selection.
- benchmark/problem files in [`../src/examples`](../src/examples)
  - explicit benchmark encodings, reference metadata, and script-local solver defaults.
- adapter-backed catalog in [`../src/minlp_examples`](../src/minlp_examples)
  - official MINLPLib export loading, reference-model metadata, and suite-level runners.

### Shared numerical layer

- [`../src/utilities/utils.py`](../src/utilities/utils.py)
  - numerical glue and correctness-sensitive helpers.
- [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
  - interval arithmetic primitives.
- [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
  - McCormick primitives and compiled relaxations.

## Doc Update Rules

When code changes, update the matching docs:

- repository shape or install instructions: [`../README.md`](../README.md)
- current repo status and known workflow limits: [`STATUS.md`](STATUS.md)
- onboarding flow and example-authoring pattern: [`HOW_TO_USE.md`](HOW_TO_USE.md)
- contributor checklist and PR guidance: [`../CONTRIBUTING.md`](../CONTRIBUTING.md)
- architecture or file responsibilities: [`DESIGN.md`](DESIGN.md)
- CALPHAD workflow or runtime controls: [`CALPHAD.md`](CALPHAD.md)
- `optimizer.MINLP.optimize(...)` contract or benchmark-authoring pattern: [`MINLP.md`](MINLP.md)
- MINLPLib/Pyomo bridge behavior: [`PYOMO.md`](PYOMO.md)
- added or changed problem scripts: [`BENCHMARKS.md`](BENCHMARKS.md)
- moved files or changed responsibilities: [`REPO_LAYOUT.md`](REPO_LAYOUT.md)
- changed validation guidance: [`TESTING.md`](TESTING.md)

## Correctness-Sensitive Areas

### `src/calphad/tdb.py`

- Preserve deterministic reduced-symbol ordering.
- Be cautious with symbolic simplification in setup paths.
- Re-check deferred constraints, senses, and reduced variable order after elimination changes.

### `src/utilities/utils.py`

- Treat this as the main conservative-pruning layer.
- Be careful with:
  - `propagate_affine_box_domains(...)`
  - `rule_out_domains(...)`
  - `compute_mc_lower_bounds(...)`
  - `build_constraint_bundle(...)`
  - `select_local_min_candidate(...)`

### `src/optimizer/optimization_loop.py`

- Keep `A`, `B`, and `C` aligned.
- Preserve incumbent and convergence semantics.
- Avoid extra host synchronization in hot loops.

### `src/optimizer/MINLP.py`

- Keep integer canonicalization and branching semantics stable unless the benchmark tests are updated with a clear reason.
- Preserve the documented callable contract for objectives and constraints.
- Be explicit about sign conventions when a source problem is originally a maximization model.

### `src/interval_analysis/interval_tensor.py`

- Conservative enclosures matter more than cosmetically tight intervals.
- Keep domain-edge and NaN handling conservative.

### `src/mccormick/mccormick.py`

- Lower-bound validity matters more than aggressive cuts.
- Any new compiled or traced path must preserve certification or fall back safely.

## Safe Change Patterns

- documentation, benchmark cataloging, and PR tooling,
- better validation around shapes, devices, and tolerances,
- vectorization or batching improvements that do not change solver semantics,
- clearer benchmark metadata and runtime diagnostics.

## High-Risk Change Patterns

- symbolic elimination policy in [`../src/calphad/tdb.py`](../src/calphad/tdb.py)
- deferred-constraint semantics
- pruning rules that could discard feasible domains
- active-set bookkeeping in either optimizer loop
- McCormick lower-bound validity

## Suggested Validation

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

Run `pytest` after numerical changes.
