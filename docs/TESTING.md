# Testing
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This repository has a small but focused test layout. The tests are intended to
protect conservative behavior, live solver contracts, and benchmark/problem
encodings without keeping coverage for deleted solver modes or redundant branch
variants.

## Test Configuration

[`../pytest.ini`](../pytest.ini) configures:

- `testpaths = tests`
- `pythonpath = src/`

That means `pytest` can import modules such as `optimizer.MINLP`, `calphad.tdb`, `examples.nvs20`, and `interval_analysis` directly from `src/`.

## Test Inventory

### Interval arithmetic

- [`../tests/test_interval_tensor.py`](../tests/test_interval_tensor.py)
  - interval construction,
  - interval operations,
  - behavior that depends on conservative enclosures.
- [`../tests/test_affine_interval.py`](../tests/test_affine_interval.py)
  - affine interval behavior,
  - interval lower-bound checks on affine-tracked expressions.

### CALPHAD symbolic reduction

- [`../tests/test_constraint_elimination.py`](../tests/test_constraint_elimination.py)
  - elimination policy,
  - deferred-constraint behavior,
  - elimination report contents,
  - constraint-bundle compilation.

### Runtime controls and shared utilities

- [`../tests/test_runtime_controls.py`](../tests/test_runtime_controls.py)
  - feasibility sampling,
  - convergence checks,
  - pruning shortcuts.
- [`../tests/test_optimizer_helpers.py`](../tests/test_optimizer_helpers.py)
  - MINLP helper contracts,
  - mixed-box filtering,
  - split normalization,
  - McCormick fallback behavior.

### MINLP behavior

- [`../tests/test_minlp.py`](../tests/test_minlp.py)
  - pure-integer and mixed-variable solver behavior,
  - lower-bound mode support,
  - branching semantics,
  - benchmark-specific correctness checks,
  - Pyomo-backed reference-model cross-checks,
  - optional legacy-example coverage that skips when those modules are absent on the current branch.
- [`../tests/test_minlp_examples_catalog.py`](../tests/test_minlp_examples_catalog.py)
  - curated catalog self-consistency,
  - `p1.sol` objective checks,
  - equality-substitution reconstruction checks.
- [`../tests/test_alpine_example.py`](../tests/test_alpine_example.py)
  - optional Alpine example coverage,
  - equality elimination metadata,
  - skips cleanly when `examples.alpine` is not present on the current branch.

## Recommended Validation

Fast syntax check:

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

Full tests:

```bash
pytest
```

Coverage report:

```bash
pytest --cov=src --cov-report=term-missing:skip-covered
```

Targeted tests:

```bash
pytest -q tests/test_interval_tensor.py
pytest -q tests/test_affine_interval.py
pytest -q tests/test_constraint_elimination.py
pytest -q tests/test_runtime_controls.py
pytest -q tests/test_optimizer_helpers.py
pytest -q tests/test_minlp.py
pytest -q tests/test_minlp_examples_catalog.py
pytest -q tests/test_alpine_example.py
```

## Practical Notes

- Some tests and imports set environment variables such as `KMP_USE_SHM=0` and thread-count limits to avoid OpenMP shared-memory issues in constrained environments.
- [`../requirements.txt`](../requirements.txt) pins `numpy<2` because the current `torch` build used by this repository warns when imported against NumPy 2.x.
- The Pyomo-backed adapter tests require `pyomo`, which is listed in [`../requirements.txt`](../requirements.txt).
- Some legacy example tests are intentionally optional on this branch and will report `SKIPPED` rather than `FAILED` when the underlying example module is not shipped.
- When numerical logic changes, prefer running the relevant targeted tests first, then `pytest` for a full pass.
