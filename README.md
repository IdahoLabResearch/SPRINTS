# IntervalAnalysis
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
IntervalAnalysis is a research codebase for deterministic global optimization with interval methods in PyTorch. It currently combines two related solver tracks:

- a continuous CALPHAD Gibbs-energy workflow that reduces fixed-`T,P` thermodynamic models from TDB files
- a generic mixed-integer nonlinear branch-and-bound workflow used by the benchmark/problem scripts in [`src/examples/`](src/examples/)
- a curated MINLPLib Pyomo-export suite in [`src/minlp_examples/`](src/minlp_examples/)

The repository is best read as a collection of shared arithmetic kernels, two branch-and-bound drivers, and a set of executable problem encodings that exercise them.

## Repository Goals

- Implement conservative interval arithmetic and McCormick relaxations on torch tensors.
- Reduce pycalphad/SymPy thermodynamic models into optimizer-facing objective and constraint callables.
- Run deterministic branch-and-bound on continuous and mixed-integer problems.
- Keep executable benchmark encodings with reference objectives and cross-checks close to the solver code.

## Solver Tracks

### CALPHAD workflow

- Entrypoint: [`src/calphad/main.py`](src/calphad/main.py)
- Symbolic model construction: [`src/calphad/tdb.py`](src/calphad/tdb.py)
- Continuous branch-and-bound loop: [`src/optimizer/optimization_loop.py`](src/optimizer/optimization_loop.py)
- Shared interval, McCormick, pruning, and compilation helpers: [`src/utilities/utils.py`](src/utilities/utils.py)

This path builds a reduced Gibbs-energy objective at fixed temperature and pressure, keeps unresolved equalities as deferred constraints, and runs a continuous branch-and-bound search over the reduced variable box.

### Generic MINLP workflow

- Entrypoint API: [`src/optimizer/MINLP.py`](src/optimizer/MINLP.py)
- Arithmetic kernels: [`src/interval_analysis/interval_tensor.py`](src/interval_analysis/interval_tensor.py) and [`src/mccormick/mccormick.py`](src/mccormick/mccormick.py)
- Standalone problem scripts: [`src/examples/nvs20.py`](src/examples/nvs20.py), [`src/examples/windfac.py`](src/examples/windfac.py), [`src/examples/flay02m.py`](src/examples/flay02m.py), [`src/examples/moon_landing.py`](src/examples/moon_landing.py), [`src/examples/integer.py`](src/examples/integer.py), and [`src/examples/integer2.py`](src/examples/integer2.py). See [`src/examples/README.md`](src/examples/README.md) for the one-line index and direct run commands.
- Curated MINLPLib suite: [`src/minlp_examples/main.py`](src/minlp_examples/main.py) runs a maintained batch of bounded, sampler-oriented benchmarks sourced from official MINLPLib `py` exports and `p1.sol` files, with conservative equality substitution when the solved divisor stays interval-safe. See [`src/minlp_examples/README.md`](src/minlp_examples/README.md) and [`src/minlp_examples/CURATED_SELECTION.md`](src/minlp_examples/CURATED_SELECTION.md) for the active catalog and usage notes.

This path accepts an [`IntervalTensor`](src/interval_analysis/interval_tensor.py) search box, an objective callable, optional `g(x) <= 0` constraints, and integer-variable metadata. It exposes richer stopping criteria, diagnostics, and certification metadata than the continuous CALPHAD loop.

## Quickstart

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python 3.10+ for this repository. Run script entrypoints from the repository root with `PYTHONPATH=src`; `pytest` already injects `src/` through [`pytest.ini`](pytest.ini).

`requirements.txt` pins `numpy<2` because the current `torch` workflow in this repository still warns against NumPy 2.x.

Run the CALPHAD entrypoint:

```bash
PYTHONPATH=src python -m calphad.main --tdb-path src/calphad/CrFe_Jacob.tdb --bound-method mccormick --epsilon 1e-4
```

Run a few benchmark scripts:

See [`src/examples/README.md`](src/examples/README.md) for what each standalone example represents.

```bash
PYTHONPATH=src python -m examples.nvs20
PYTHONPATH=src python -m examples.flay02m
PYTHONPATH=src python -m examples.integer
PYTHONPATH=src python -m examples.integer2
PYTHONPATH=src python -m examples.windfac
PYTHONPATH=src python -m examples.moon_landing
PYTHONPATH=src python -m minlp_examples.main --list
PYTHONPATH=src python -m minlp_examples.main --benchmark gear
```

Use a benchmark programmatically:

```python
from optimizer.MINLP import optimize
from examples.nvs20 import build_problem_setup

problem = build_problem_setup()
point, value, lower_bound, info = optimize(
    problem["domain"],
    problem["interval_cost"],
    problem["constraints"],
    integer_indices=problem["integer_indices"],
    return_lower_bound=True,
    return_info=True,
)
```

For the shortest path to adding and running your own problem file under `src/examples/`, see [`docs/HOW_TO_USE.md`](docs/HOW_TO_USE.md).
For the generic optimizer settings, see [`docs/MINLP.md`](docs/MINLP.md).
For turning a newly downloaded MINLPLib `py` export into a runnable model, see [`docs/PYOMO.md`](docs/PYOMO.md).
For setting up a new thermodynamic TDB problem, see [`docs/CALPHAD.md`](docs/CALPHAD.md).

## Documentation Map

- [`docs/DESIGN.md`](docs/DESIGN.md): architecture and current solver behavior
- [`docs/STATUS.md`](docs/STATUS.md): what is currently working, failing, and worth trying next
- [`docs/HOW_TO_USE.md`](docs/HOW_TO_USE.md): clone-to-run guide and template for new problem files
- [`docs/CALPHAD.md`](docs/CALPHAD.md): TDB-backed reduced Gibbs workflow and CALPHAD setup knobs
- [`docs/MINLP.md`](docs/MINLP.md): generic mixed-integer solver interface, settings, and stopping controls
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): benchmark/problem catalog
- [`docs/PYOMO.md`](docs/PYOMO.md): MINLPLib Pyomo-export workflow, including new downloaded export setup
- [`docs/REPO_LAYOUT.md`](docs/REPO_LAYOUT.md): directory and responsibility map
- [`docs/TESTING.md`](docs/TESTING.md): test inventory and recommended validation commands
- [`docs/AGENTS.md`](docs/AGENTS.md): contributor guardrails for future edits
- [`CONTRIBUTING.md`](CONTRIBUTING.md): contribution and PR expectations

## Repository Map

- [`src/`](src/): solver code, package roots, and shared numerical modules
- [`src/calphad/`](src/calphad/): CALPHAD entrypoint, symbolic reduction, and the sample TDB file
- [`src/examples/`](src/examples/): executable MINLP examples and benchmark definitions
- [`src/minlp_examples/`](src/minlp_examples/): curated MINLPLib Pyomo-export suite plus downloaded benchmark artifacts
- [`src/interval_analysis/`](src/interval_analysis/): interval arithmetic core
- [`src/mccormick/`](src/mccormick/): McCormick relaxation machinery
- [`src/optimizer/`](src/optimizer/): continuous CALPHAD optimization loop
- [`tests/`](tests/): interval, CALPHAD, runtime-control, and MINLP regression tests
- [`docs/`](docs/): repo narrative, workflow guides, and contributor-facing references

## Validation

Run the full test suite:

```bash
pytest
```

Useful targeted checks:

```bash
pytest -q tests/test_interval_tensor.py
pytest -q tests/test_constraint_elimination.py
pytest -q tests/test_minlp.py
pytest -q tests/test_minlp_examples_catalog.py
```

## Current Status

- The continuous CALPHAD path is still an experimental research workflow with most configuration in module constants inside [`src/calphad/main.py`](src/calphad/main.py).
- The mixed-integer path in [`src/optimizer/MINLP.py`](src/optimizer/MINLP.py) is the more fully documented and instrumented solver surface today.
- Pyomo is used only for reference-model construction and objective cross-checking in the adapter-backed MINLPLib path; it is not the optimization backend for the repo.
- The CALPHAD setup now tightens the initial reduced box once through the shared constraint-tightening helper in [`src/utilities/utils.py`](src/utilities/utils.py), but [`src/optimizer/optimization_loop.py`](src/optimizer/optimization_loop.py) does not repeatedly apply affine propagation after branching.
- The repository no longer carries the unused LBFGS-B, golden-section branching, or interval-Newton solver modes; the active solver surface is now the one documented in the workflow guides.
