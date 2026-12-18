Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
## Summary

- What changed?
- Why did it change?

## Solver Path

- [ ] Continuous CALPHAD path (`src/calphad/main.py`, `src/calphad/tdb.py`, `src/optimizer/optimization_loop.py`)
- [ ] Generic MINLP path (`src/optimizer/MINLP.py` and benchmark/problem scripts)
- [ ] Shared arithmetic/utilities (`src/interval_analysis`, `src/mccormick`, `src/utilities/utils.py`)
- [ ] Docs or contributor workflow only

## Documentation

- [ ] I updated the relevant markdown files for any user-facing or contributor-facing change.
- [ ] I checked that commands, file paths, and benchmark/reference claims still match the code.

Docs updated:

- 

## Validation

Tests run:

- [ ] `pytest`
- [ ] `pytest -q tests/test_constraint_elimination.py`
- [ ] `pytest -q tests/test_interval_tensor.py`
- [ ] `pytest -q tests/test_affine_interval.py`
- [ ] `pytest -q tests/test_minlp.py`
- [ ] `pytest -q tests/test_minlp_examples_catalog.py`
- [ ] `pytest -q tests/test_runtime_controls.py`
- [ ] Not applicable

## Benchmarks And Reference Values

- [ ] No benchmark/reference values changed.
- [ ] Benchmark/reference values changed and I described the impact below.

Details:

- 

## Risks Or Follow-Ups

- 
