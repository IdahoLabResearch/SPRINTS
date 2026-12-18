# Standalone Examples
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This directory contains the hand-maintained benchmark and demonstration scripts that run directly against [`../optimizer/MINLP.py`](../optimizer/MINLP.py).

Run any example from the repository root with:

```bash
PYTHONPATH=src python -m examples.<module_name>
```

## Example Index

| File | What it is | Good for | Run |
| --- | --- | --- | --- |
| [`nvs20.py`](nvs20.py) | MINLPLib-style quartic mixed-integer benchmark with 5 integer variables | representative mixed-integer benchmark with gradient and dependency metadata | `PYTHONPATH=src python -m examples.nvs20` |
| [`windfac.py`](windfac.py) | reduced one-variable MINLPLib benchmark with equality substitutions | smallest example of the substitution and reconstruction pattern | `PYTHONPATH=src python -m examples.windfac` |
| [`flay02m.py`](flay02m.py) | facility-layout MINLPLib benchmark with one eliminated binary | compact benchmark with affine constraints and reduced integer structure | `PYTHONPATH=src python -m examples.flay02m` |
| [`integer.py`](integer.py) | OR-Library `sppnw41` set-partitioning benchmark | large pure-integer example with many binary decisions | `PYTHONPATH=src python -m examples.integer` |
| [`integer2.py`](integer2.py) | synthetic pure-integer stress test with wide bounds | local high-dimensional integer smoke and regression case | `PYTHONPATH=src python -m examples.integer2` |
| [`moon_landing.py`](moon_landing.py) | continuous 13-variable launch-vehicle design NLP reconstructed from the cited paper | continuous benchmark with SymPy-generated derivatives | `PYTHONPATH=src python -m examples.moon_landing` |
| [`objective_surfaces.ipynb`](objective_surfaces.ipynb) | optional visualization notebook for `flay02m` and `windfac` objective geometry | exploratory plots and presentations rather than solver regression | `jupyter lab src/examples/objective_surfaces.ipynb` |

## Notes

- Each script exposes `build_problem_setup(...)` for programmatic use.
- Most scripts also expose a `solve_<name>(...)` helper that forwards local defaults into the generic solver.
- The module docstrings are the best short source of truth for benchmark origin and sign conventions.
- The notebook is optional, not part of the default automated test surface, and relies on `matplotlib`.

For the full benchmark catalog, see [`../../docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md). For the copy-paste template for adding a new file here, see [`../../docs/HOW_TO_USE.md`](../../docs/HOW_TO_USE.md).
