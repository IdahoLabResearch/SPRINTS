# IntervalAnalysis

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
- Representative problem scripts: [`src/examples/nvs20.py`](src/examples/nvs20.py), [`src/examples/windfac.py`](src/examples/windfac.py), [`src/examples/flay02m.py`](src/examples/flay02m.py), [`src/examples/himmel16.py`](src/examples/himmel16.py), [`src/examples/kriging_peaks_full030.py`](src/examples/kriging_peaks_full030.py), [`src/examples/alpine.py`](src/examples/alpine.py), [`src/examples/moon_landing.py`](src/examples/moon_landing.py), [`src/examples/integer.py`](src/examples/integer.py), [`src/examples/integer2.py`](src/examples/integer2.py), [`src/examples/chimera_mgw_c8_507_onc8_01.py`](src/examples/chimera_mgw_c8_507_onc8_01.py), and [`src/examples/chimera_mgw_c8_507_onc8_02.py`](src/examples/chimera_mgw_c8_507_onc8_02.py)
- Curated MINLPLib suite: [`src/minlp_examples/main.py`](src/minlp_examples/main.py) runs 24 bounded, sampler-oriented benchmarks sourced from official MINLPLib `py` exports and `p1.sol` files, with conservative equality substitution when the solved divisor stays interval-safe.

This path accepts an [`IntervalTensor`](src/interval_analysis/interval_tensor.py) search box, an objective callable, optional `g(x) <= 0` constraints, and integer-variable metadata. It exposes richer stopping criteria, diagnostics, and certification metadata than the continuous CALPHAD loop.

## Quickstart

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Run the CALPHAD entrypoint:

```bash
PYTHONPATH=src python -m calphad.main --tdb-path src/calphad/CrFe_Jacob.tdb --bound-method mccormick --epsilon 1e-4
```

Run a few benchmark scripts:

```bash
PYTHONPATH=src python -m examples.nvs20
PYTHONPATH=src python -m examples.alpine --dimension 6 --constraint-case unconstrained
PYTHONPATH=src python -m examples.windfac
PYTHONPATH=src python -m examples.chimera_mgw_c8_507_onc8_01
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

## Documentation Map

- [`docs/DESIGN.md`](docs/DESIGN.md): architecture and current solver behavior
- [`docs/CALPHAD.md`](docs/CALPHAD.md): TDB-backed reduced Gibbs workflow
- [`docs/MINLP.md`](docs/MINLP.md): generic mixed-integer solver interface and conventions
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): benchmark/problem catalog
- [`docs/PYOMO.md`](docs/PYOMO.md): Chimera reference-model integration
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
```

## Current Status

- The continuous CALPHAD path is still an experimental research workflow with most configuration in module constants inside [`src/calphad/main.py`](src/calphad/main.py).
- The mixed-integer path in [`src/optimizer/MINLP.py`](src/optimizer/MINLP.py) is the more fully documented and instrumented solver surface today.
- Pyomo is used only for reference-model construction and objective cross-checking in the Chimera benchmark path; it is not the optimization backend for the repo.
- The CALPHAD setup now tightens the initial reduced box once through the shared constraint-tightening helper in [`src/utilities/utils.py`](src/utilities/utils.py), but [`src/optimizer/optimization_loop.py`](src/optimizer/optimization_loop.py) does not repeatedly apply affine propagation after branching.
