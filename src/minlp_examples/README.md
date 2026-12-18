# Curated MINLPLib Suite
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This directory contains the adapter-backed MINLPLib workflow: official `py` exports, official `p1.sol` reference points, and the CLI runner that executes the currently curated catalog.

## Main Entry Points

- [`main.py`](main.py)
  - CLI runner for selected benchmarks or the full curated catalog.
- [`catalog.py`](catalog.py)
  - active `BenchmarkSpec` list for this branch.
- [`adapter.py`](adapter.py)
  - loader that converts official MINLPLib exports into solver-ready problem definitions.
- [`CURATED_SELECTION.md`](CURATED_SELECTION.md)
  - rationale and active benchmark list.

## Typical Usage

Run one benchmark:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark gear
```

Run several with shared solver settings:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark batchdes nvs04 st_test8 --bound-method affine
```

Inspect benchmark metadata without solving:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark gear --skip-optimize
```

List the currently active benchmark names:

```bash
PYTHONPATH=src python -m minlp_examples.main --list
```

## Shared CLI Flags

The runner exposes both selection flags and shared solver flags.

- `--benchmark`
  - run only the named cases.
- `--family`
  - filter the active catalog by family.
- `--list`
  - print the active benchmark names and metadata.
- `--skip-optimize`
  - load and report the reduced model without running branch-and-bound.
- `--device`
  - choose `auto` or an explicit torch device.
- `--bound-method`, `--epsilon`, `--box-width-tolerance`, `--frontier-span-tolerance`
  - core lower-bound and stopping controls.
- `--split-points`, `--initial-split-points`, `--split-dimensions`, `--initial-split-dimensions`
  - frontier branching controls.
- `--top-k-boxes`, `--npoints`, `--max-iterations`, `--sampling-batch-target-bytes`
  - frontier-size and incumbent-sampling controls.
- `--log-every`, `--log-full-variable-spans`
  - progress logging controls.
- `--allow-affine-lower-bound-fallbacks`
  - permit the affine path to fall back to interval lower bounds instead of
    raising.

## Notes

- The active catalog is whatever is currently uncommented in [`catalog.py`](catalog.py).
- Every loaded benchmark carries official source URLs, Pyomo-export URLs, and parsed `p1.sol` data through the adapter.
- This path is separate from the hand-maintained examples in [`../examples`](../examples).
- For bringing in a freshly downloaded MINLPLib `py` export, see
  [`../../docs/PYOMO.md`](../../docs/PYOMO.md).

For a higher-level overview, see [`../../docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md) and [`../../docs/PYOMO.md`](../../docs/PYOMO.md).
