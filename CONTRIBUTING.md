# Contributing
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This repository is a research codebase, so good contributions are usually a mix of careful numerical changes, honest documentation, and reproducible validation.

## Setup

Use Python 3.10+ for this repository, create a virtual environment from the repository root, and install the declared dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run script entrypoints from the repository root with `PYTHONPATH=src`. `pytest` already injects `src/` through [`pytest.ini`](pytest.ini), so the test commands below do not need that prefix.

Run the full test suite before opening a solver-facing PR:

```bash
pytest
```

## What To Update When You Change Things

- Update `README.md` when the top-level repo story, quickstart, or user-facing entrypoints change.
- Update `docs/HOW_TO_USE.md` when the supported setup flow or the recommended new-problem pattern changes.
- Update the relevant workflow doc in `docs/` when a solver path changes.
- Update `docs/BENCHMARKS.md` when benchmark files, known objectives, or sign conventions change.
- Update `docs/REPO_LAYOUT.md` when files move or responsibilities shift.

## Adding A New Benchmark

Follow the current benchmark pattern in `src/` and the runnable template in `docs/HOW_TO_USE.md`:

1. define bounds, objective, constraints, and any known reference metadata close to the problem file
2. expose `build_problem_setup(...)`
3. expose a `solve_*` helper that forwards sensible defaults into `optimizer.MINLP.optimize(...)`
4. expose a CLI `main()`
5. add or update tests if the new benchmark is part of the intended regression surface

Keep sign conventions explicit. If the source problem is a maximization problem but the solver minimizes a transformed objective, document that in the script and in `docs/BENCHMARKS.md`.

## Solver Guardrails

- Prefer `torch.float64` unless there is a strong reason to change it.
- Keep pruning conservative. It is better to keep an extra box than to discard a feasible one.
- Do not describe helper code as active solver behavior unless it is actually wired into the shipped path.
- Keep Pyomo usage limited to the documented reference-model bridge unless you are intentionally expanding that surface.

## Recommended Validation Before A PR

- Docs only: sanity-check commands, file paths, and changed claims against the code.
- CALPHAD changes: `pytest -q tests/test_constraint_elimination.py`
- Interval or lower-bound changes: `pytest -q tests/test_interval_tensor.py` and `pytest -q tests/test_affine_interval.py`
- MINLP or benchmark changes: `pytest -q tests/test_minlp.py`
- Adapter or curated-catalog changes: `pytest -q tests/test_minlp_examples_catalog.py`
- Runtime/termination changes: `pytest -q tests/test_runtime_controls.py`

If a change crosses multiple areas, run `pytest`.

## PR Expectations

A good PR should say:

- which solver path it touched
- whether benchmark/reference values changed
- which docs were updated
- which tests were run
- whether the change is correctness-facing, documentation-only, or workflow-only

Use the pull request template in [`.github/pull_request_template.md`](.github/pull_request_template.md).
