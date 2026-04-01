# Testing

This repository has a small but focused test layout. The tests are intended to protect conservative behavior, solver contracts, and benchmark/problem encodings.

## Test Configuration

[`../pytest.ini`](../pytest.ini) configures:

- `testpaths = tests`
- `pythonpath = src/`

That means `pytest` can import modules such as `MINLP`, `calphad.tdb`, `examples.nvs20`, and `interval_analysis` directly from `src/`.

## Test Inventory

### Interval arithmetic

- [`../tests/test_interval_tensor.py`](../tests/test_interval_tensor.py)
  - interval construction,
  - interval operations,
  - behavior that depends on conservative enclosures.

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

### MINLP behavior

- [`../tests/test_minlp.py`](../tests/test_minlp.py)
  - pure-integer and mixed-variable solver behavior,
  - lower-bound mode support,
  - branching semantics,
  - benchmark-specific correctness checks,
  - Pyomo-backed Chimera cross-checks.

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
pytest -q tests/test_constraint_elimination.py
pytest -q tests/test_runtime_controls.py
pytest -q tests/test_minlp.py
```

## Practical Notes

- Some tests and imports set environment variables such as `KMP_USE_SHM=0` and thread-count limits to avoid OpenMP shared-memory issues in constrained environments.
- The Chimera/Pyomo tests require `pyomo`, which is listed in [`../requirements.txt`](../requirements.txt).
- When numerical logic changes, prefer running the relevant targeted tests first, then `pytest` for a full pass.
