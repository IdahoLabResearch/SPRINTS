# Repository Layout
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This repository is organized by solver responsibility rather than by Python package boundaries alone.

## Top Level

- [`../README.md`](../README.md)
  - repository overview, quickstart, and documentation map.
- [`../CONTRIBUTING.md`](../CONTRIBUTING.md)
  - PR expectations and validation checklist.
- [`../requirements.txt`](../requirements.txt)
  - runtime and test dependencies.
- [`../pytest.ini`](../pytest.ini)
  - pytest configuration, including `pythonpath = src/`.

## Documentation

- [`HOW_TO_USE.md`](HOW_TO_USE.md)
  - quickest clone-to-run guide and new-problem template.
- [`STATUS.md`](STATUS.md)
  - current strengths, limitations, and next-step ideas.
- [`DESIGN.md`](DESIGN.md)
  - architecture and solver split.
- [`CALPHAD.md`](CALPHAD.md)
  - reduced Gibbs-energy workflow.
- [`MINLP.md`](MINLP.md)
  - generic mixed-integer solver interface.
- [`PYOMO.md`](PYOMO.md)
  - MINLPLib Pyomo-export reference-model bridge.
- [`BENCHMARKS.md`](BENCHMARKS.md)
  - benchmark and problem catalog.
- [`TESTING.md`](TESTING.md)
  - test layout and validation commands.
- [`AGENTS.md`](AGENTS.md)
  - maintenance guidance for future edits.

## Source Tree

### Core solver modules

- [`../src/interval_analysis/interval_tensor.py`](../src/interval_analysis/interval_tensor.py)
  - interval arithmetic primitives.
- [`../src/mccormick/mccormick.py`](../src/mccormick/mccormick.py)
  - McCormick relaxation primitives and compiled support.
- [`../src/utilities/utils.py`](../src/utilities/utils.py)
  - shared numerical glue.

### CALPHAD path

- [`../src/calphad/main.py`](../src/calphad/main.py)
  - CALPHAD entrypoint.
- [`../src/calphad/tdb.py`](../src/calphad/tdb.py)
  - symbolic model construction and reduction.
- [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py)
  - continuous branch-and-bound driver.
- [`../src/calphad/CrFe_Jacob.tdb`](../src/calphad/CrFe_Jacob.tdb)
  - sample thermodynamic database.

### Generic MINLP path

- [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py)
  - mixed-integer branch-and-bound engine.
- problem scripts in [`../src/examples`](../src/examples)
  - benchmark encodings and problem-specific drivers.
- [`../src/examples/README.md`](../src/examples/README.md)
  - source-level standalone example index.
- [`../src/minlp_examples`](../src/minlp_examples)
  - curated MINLPLib adapter, catalog, and CLI runner.
- [`../src/minlp_examples/README.md`](../src/minlp_examples/README.md)
  - source-level curated-suite usage guide.
- [`../src/minlp_examples/CURATED_SELECTION.md`](../src/minlp_examples/CURATED_SELECTION.md)
  - active curated catalog and rationale.

## Tests

- [`../tests/test_interval_tensor.py`](../tests/test_interval_tensor.py)
  - interval arithmetic coverage.
- [`../tests/test_affine_interval.py`](../tests/test_affine_interval.py)
  - affine interval and lower-bound coverage.
- [`../tests/test_constraint_elimination.py`](../tests/test_constraint_elimination.py)
  - CALPHAD symbolic reduction behavior.
- [`../tests/test_optimizer_helpers.py`](../tests/test_optimizer_helpers.py)
  - shared MINLP helper coverage.
- [`../tests/test_runtime_controls.py`](../tests/test_runtime_controls.py)
  - convergence and sampling helpers.
- [`../tests/test_minlp.py`](../tests/test_minlp.py)
  - MINLP loop behavior and benchmark encodings.
- [`../tests/test_minlp_examples_catalog.py`](../tests/test_minlp_examples_catalog.py)
  - curated MINLPLib catalog consistency checks.

## Working Mental Model

If you are looking for:

- interval or McCormick math, start in `src/interval_analysis/` and `src/mccormick/`,
- thermodynamic reduction, start in `src/calphad/tdb.py`,
- generic benchmark solving, start in `src/optimizer/MINLP.py`,
- benchmark formulations, read the individual script in `src/examples/`.
