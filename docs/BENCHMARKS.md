# Benchmarks
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This repository exposes two ways to run optimization problems:

1. standalone benchmark scripts in [`../src/examples`](../src/examples)
2. the curated MINLPLib suite in [`../src/minlp_examples`](../src/minlp_examples)

The sections below document the live problem files on this branch and the role each group plays.

## Repository Map

### CALPHAD entrypoint

- [`../src/calphad/main.py`](../src/calphad/main.py)
  - Builds a reduced fixed-`T,P` CALPHAD Gibbs-energy problem from a TDB file.
  - Uses [`../src/calphad/tdb.py`](../src/calphad/tdb.py) for symbolic reduction and deferred constraints.
  - Uses [`../src/utilities/utils.py`](../src/utilities/utils.py) and [`../src/optimizer/optimization_loop.py`](../src/optimizer/optimization_loop.py) for interval and McCormick branch-and-bound.

### Generic MINLP solver

- [`../src/optimizer/MINLP.py`](../src/optimizer/MINLP.py)
  - Shared mixed-integer branch-and-bound engine used by both the standalone examples and the adapter-backed suite.

### Standalone example scripts

- [`../src/examples/nvs20.py`](../src/examples/nvs20.py)
- [`../src/examples/windfac.py`](../src/examples/windfac.py)
- [`../src/examples/flay02m.py`](../src/examples/flay02m.py)
- [`../src/examples/integer.py`](../src/examples/integer.py)
- [`../src/examples/integer2.py`](../src/examples/integer2.py)
- [`../src/examples/moon_landing.py`](../src/examples/moon_landing.py)
- [`../src/examples/README.md`](../src/examples/README.md)
  - source-level index with one-line descriptions and direct run commands.

### Curated MINLPLib suite

- [`../src/minlp_examples/main.py`](../src/minlp_examples/main.py)
  - CLI runner for the curated suite.
- [`../src/minlp_examples/catalog.py`](../src/minlp_examples/catalog.py)
  - benchmark selection and metadata.
- [`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py)
  - loader that converts official MINLPLib Pyomo exports into solver-ready problem definitions.
- [`../src/minlp_examples/README.md`](../src/minlp_examples/README.md)
  - source-level usage guide for the curated suite.
- [`../src/minlp_examples/CURATED_SELECTION.md`](../src/minlp_examples/CURATED_SELECTION.md)
  - active benchmark list and curation rationale for this branch.

## Benchmark Families

### Standalone example scripts

These files are hand-maintained problem definitions that follow the `build_problem_setup(...)` plus `main()` pattern:

- `nvs20`
  - MINLPLib-style quartic mixed-integer benchmark with 5 integer coordinates.
- `windfac`
  - reduced MINLPLib benchmark with equality substitutions and reconstructed full-state metadata.
- `flay02m`
  - reduced facility-layout benchmark with one eliminated binary variable.
- `integer`
  - OR-Library `sppnw41` set-partitioning benchmark.
- `integer2`
  - synthetic pure-integer stress test with wide box bounds.
- `moon_landing`
  - continuous launch-vehicle design benchmark reconstructed from the cited paper in the module docstring.

See [`../src/examples/README.md`](../src/examples/README.md) for the direct run commands.

### Curated MINLPLib suite

[`../src/minlp_examples/main.py`](../src/minlp_examples/main.py) runs the currently curated set from [`../src/minlp_examples/catalog.py`](../src/minlp_examples/catalog.py). Those cases are loaded from official MINLPLib `py` exports and `p1.sol` reference files through the generic adapter.

This path is useful when you want:

- a larger set of bounded reference models without hand-writing each script,
- official source URLs and Pyomo-export links printed with every run,
- conservative equality substitution on supported models before solving.

See [`../src/minlp_examples/README.md`](../src/minlp_examples/README.md) for the CLI entrypoints and [`../src/minlp_examples/CURATED_SELECTION.md`](../src/minlp_examples/CURATED_SELECTION.md) for the active catalog.

## Script Index

| Script | Type | Objective / reference metadata | Notes |
| --- | --- | --- | --- |
| `src/calphad/main.py` | CALPHAD | No single benchmark optimum is hard-coded | Fixed-`T,P` CALPHAD Gibbs-energy reduction from a TDB file. |
| `src/examples/nvs20.py` | MINLP | `KNOWN_GLOBAL_OBJECTIVE = 230.922165208129002` | MINLPLib-style quartic benchmark with 5 integer coordinates. |
| `src/examples/windfac.py` | MINLP | `KNOWN_BEST_OBJECTIVE = 0.25448730`, `PUBLISHED_DUAL_BOUND = 0.25448730` | Reduced one-variable MINLPLib benchmark with reconstructed full-state metadata. |
| `src/examples/flay02m.py` | MINLP | `KNOWN_BEST_OBJECTIVE = 37.94733192`, `PUBLISHED_DUAL_BOUND = 37.94733192` | Facility-layout benchmark with one eliminated binary variable. |
| `src/examples/integer.py` | MINLP | `KNOWN_GLOBAL_OBJECTIVE = 11307.0` | OR-Library `sppnw41` set-partitioning benchmark. |
| `src/examples/integer2.py` | MINLP | `KNOWN_GLOBAL_OBJECTIVE = 0.0`, `KNOWN_GLOBAL_SOLUTION = TARGET_POINT` | Synthetic pure-integer benchmark with wide box bounds. |
| `src/examples/moon_landing.py` | MINLP | `PUBLISHED_OBJECTIVE_INTERVAL = (780.620, 780.621)` | Continuous launch-vehicle design benchmark from the paper cited in the module. |
| `src/minlp_examples/main.py` | MINLP suite | official `p1.sol` reference points for the curated catalog entries | Adapter-backed suite for bounded official MINLPLib Pyomo exports. |

## Metadata Conventions

- `KNOWN_GLOBAL_OBJECTIVE` means the file carries a reference optimum in the repository's minimization convention.
- `KNOWN_BEST_OBJECTIVE` usually comes from benchmark literature or MINLPLib metadata and is the best known primal value.
- `PUBLISHED_DUAL_BOUND` is the literature dual bound when the file records one.
- `KNOWN_SOLUTION` and `KNOWN_FULL_SOLUTION` are reference points used to sanity-check the encoding and reconstructed full variable vector.
- `PUBLISHED_OBJECTIVE_INTERVAL` is used when the cited source gives a small certified objective interval instead of one exact minimizer.

## Pyomo Bridge

Pyomo is used by the adapter-backed MINLPLib suite rather than the standalone example scripts.

- [`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py) rebuilds official MINLPLib `py` exports as reference models.
- [`../src/minlp_examples/main.py`](../src/minlp_examples/main.py) prints both the instance page URL and the official Pyomo export URL.
- `build_problem_setup(...)` for adapter-backed problems includes `pyomo_model_builder` and `pyomo_url` in addition to the tensor-based solver inputs.

See [`PYOMO.md`](PYOMO.md) for the details.

## Typical Usage

### CALPHAD run

```bash
PYTHONPATH=src python -m calphad.main --tdb-path src/calphad/CrFe_Jacob.tdb --bound-method mccormick --epsilon 1e-4
```

### Standalone example run

See [`../src/examples/README.md`](../src/examples/README.md) for the one-line descriptions behind each command.

```bash
PYTHONPATH=src python -m examples.nvs20
PYTHONPATH=src python -m examples.flay02m
PYTHONPATH=src python -m examples.integer
PYTHONPATH=src python -m examples.integer2
PYTHONPATH=src python -m examples.moon_landing
PYTHONPATH=src python -m examples.windfac
```

### Curated suite run

```bash
PYTHONPATH=src python -m minlp_examples.main --list
PYTHONPATH=src python -m minlp_examples.main --benchmark gear
PYTHONPATH=src python -m minlp_examples.main --benchmark batchdes nvs04 st_test8 --bound-method affine
```

### Programmatic Use

Most standalone example files expose `build_problem_setup(...)`, which returns:

- `domain`
- `interval_cost`
- `constraints`
- `integer_indices`
- known-solution metadata when available

The adapter-backed suite follows the same pattern through [`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py), with additional reference fields such as `instance_url`, `pyomo_url`, and `pyomo_model_builder`.

For a step-by-step guide to adding your own problem file, see [`HOW_TO_USE.md`](HOW_TO_USE.md).

## What To Expect From These Files

- The standalone example scripts are intentionally self-contained and explicit.
- The curated MINLPLib suite favors one generic loader plus a maintained catalog over hand-written per-instance wrappers.
- The problem files are reference encodings first, not a polished public API layer.
