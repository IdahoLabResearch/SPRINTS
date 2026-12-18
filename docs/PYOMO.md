# Pyomo Bridge
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
Pyomo is used in this repository only as a reference-model bridge for the curated MINLPLib workflow in [`../src/minlp_examples`](../src/minlp_examples).

## Relevant Files

- [`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py)
- [`../src/minlp_examples/catalog.py`](../src/minlp_examples/catalog.py)
- [`../src/minlp_examples/main.py`](../src/minlp_examples/main.py)
- [`../src/minlp_examples/models`](../src/minlp_examples/models)
- [`../src/minlp_examples/solutions`](../src/minlp_examples/solutions)
- [`../tests/test_minlp_examples_catalog.py`](../tests/test_minlp_examples_catalog.py)
- [`../tests/test_minlp.py`](../tests/test_minlp.py)

No shipped solver path uses Pyomo as the optimization backend.

## Why Pyomo Is Here

The curated MINLPLib suite is sourced from official MINLPLib `py` exports. Pyomo gives the repository a stable way to:

- load the official model structure,
- inspect variables, bounds, objective, and constraints,
- rebuild a reference model for cross-checks,
- evaluate official `p1.sol` solution files without maintaining a second hand-written source of truth.

## What The Bridge Exposes

[`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py) exposes the adapter surface used by the rest of the repository:

- `load_minlplib_problem(...)`
- `build_problem_setup(...)`
- `build_reference_pyomo_model(...)`

Loaded problems include reference metadata such as:

- `instance_url`
- `pyomo_url`
- `known_solution_values`
- `known_minimization_objective`
- `pyomo_model_builder`

[`../src/minlp_examples/main.py`](../src/minlp_examples/main.py) prints the official instance URL and Pyomo source URL for each selected case before optionally running the tensor-based solver.

## Typical Use

To inspect or run one curated instance:

```bash
PYTHONPATH=src python -m minlp_examples.main --list
PYTHONPATH=src python -m minlp_examples.main --benchmark gear --skip-optimize
PYTHONPATH=src python -m minlp_examples.main --benchmark gear
```

To load one problem programmatically:

```python
from minlp_examples.catalog import benchmark_by_name
from minlp_examples.adapter import build_problem_setup

benchmark = benchmark_by_name("gear")
problem = build_problem_setup(benchmark)
pyomo_model = problem["pyomo_model_builder"]()
```

That gives you the tensor-based problem definition and a rebuildable Pyomo reference model for the same official export.

## Turn A New MINLPLib Pyomo Export Into A Runnable Problem

If you download a fresh MINLPLib `py` export, the adapter path today is
name-based rather than arbitrary-path based. The expected workflow is:

1. Save the downloaded file as
   [`../src/minlp_examples/models/<name>.py`](../src/minlp_examples/models).
2. If MINLPLib provides a matching `p1.sol`, save it as
   [`../src/minlp_examples/solutions/<name>.p1.sol`](../src/minlp_examples/solutions).
3. Decide the metadata you want to carry with the case:
   - `problem_type`
     - short label such as `MINLP`, `MIQCP`, `INLP`, or `MBNLP`.
   - `objective_operands`
     - tuple of notable nonlinear operators such as `("exp",)`,
       `("log", "sqrt")`, or `tuple()`.
   - `substitution_strategy`
     - `default` for the normal conservative equality-elimination policy.
     - `continuous_bound_safe` when continuous substitutions should only be
       accepted if the solved expression stays within the eliminated variable's
       published bounds over the full remaining box.

You can then load and run it directly from Python without editing the curated
catalog:

```python
from minlp_examples.adapter import build_problem_setup, load_minlplib_problem
from optimizer.MINLP import optimize

problem = load_minlplib_problem(
    name="my_case",
    problem_type="MINLP",
    objective_operands=("exp",),
    substitution_strategy="default",
)
setup = build_problem_setup(problem)

point, value, lower_bound, info = optimize(
    setup["domain"],
    setup["interval_cost"],
    setup["constraints"],
    integer_indices=setup["integer_indices"],
    bound_method="affine",
    epsilon=1e-3,
    return_lower_bound=True,
    return_info=True,
)
```

If you want that new case to become runnable through the shared CLI:

1. add a `BenchmarkSpec(...)` entry in [`../src/minlp_examples/catalog.py`](../src/minlp_examples/catalog.py),
2. keep the downloaded artifacts under `models/` and `solutions/`,
3. run:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark my_case --skip-optimize
PYTHONPATH=src python -m minlp_examples.main --benchmark my_case
```

## Adapter Acceptance Checklist

The loader is meant for official scalar-variable MINLPLib `py` exports. In
practice, a new file is much more likely to work when all of the following are
true:

- the module exposes a top-level `model` object,
- every decision variable has finite scalar lower and upper bounds,
- the AST shape matches the patterns handled by
  [`../src/minlp_examples/adapter.py`](../src/minlp_examples/adapter.py),
- the symbolic expressions only use arithmetic plus operators the adapter
  already knows how to evaluate, such as `abs`, `cos`, `exp`, `log`, `log10`,
  `sin`, `sqrt`, and `tanh`,
- any equality elimination that happens remains interval-safe under the chosen
  substitution strategy.

When a case fails to load, the usual causes are missing finite bounds,
unsupported expression structure, or a substitution that would not stay safe
over the remaining search box.

## Practical Notes

- You do not need an external Pyomo solver to build the reference model or evaluate the objective expression at a known point.
- `pyomo` is included in [`../requirements.txt`](../requirements.txt) because the adapter and validation tests import it directly.
- Treat this bridge as validation and data-loading infrastructure for official MINLPLib exports, not as the main user interface to the repository.
- Use [`MINLP.md`](MINLP.md) for the actual solver settings once the Pyomo
  export has been turned into a `build_problem_setup(...)` dictionary.
