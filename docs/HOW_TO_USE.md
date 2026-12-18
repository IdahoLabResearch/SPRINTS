# How To Use
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This is the shortest path from clone to running a problem in this repository, plus the template to follow when you want to add a new MINLP-style benchmark under [`../src/examples`](../src/examples).

## Install

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python 3.10+ for this repository.

`requirements.txt` now pins `numpy<2` because the current `torch` build used by this codebase still emits ABI warnings against NumPy 2.x.

## Run An Existing Problem

All example commands below assume you are in the repository root.

Standalone scripts in this repository are run from the repository root with `PYTHONPATH=src`. `pytest` already gets `src/` from [`../pytest.ini`](../pytest.ini), so you do not need to prefix test commands with `PYTHONPATH=src`.

If you want a quick “what should I run first?” guide:

- [`../src/examples/README.md`](../src/examples/README.md) lists every standalone example, what it represents, and the direct run command.
- [`../src/minlp_examples/README.md`](../src/minlp_examples/README.md) explains the adapter-backed MINLPLib runner.
- [`../src/minlp_examples/CURATED_SELECTION.md`](../src/minlp_examples/CURATED_SELECTION.md) lists the active curated MINLPLib cases on this branch.
- [`MINLP.md`](MINLP.md) explains the generic optimizer settings and stopping controls.
- [`PYOMO.md`](PYOMO.md) explains how to take a new MINLPLib `py` export and turn it into a runnable model here.
- [`CALPHAD.md`](CALPHAD.md) explains how to configure and run the thermodynamic TDB workflow.

Run one of the standalone benchmark files:

```bash
PYTHONPATH=src python -m examples.nvs20
PYTHONPATH=src python -m examples.flay02m
PYTHONPATH=src python -m examples.integer
PYTHONPATH=src python -m examples.integer2
PYTHONPATH=src python -m examples.moon_landing
PYTHONPATH=src python -m examples.windfac
```

Run one of the curated adapter-backed MINLPLib cases:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark gear
PYTHONPATH=src python -m minlp_examples.main --benchmark batchdes
PYTHONPATH=src python -m minlp_examples.main --benchmark gear --skip-optimize
PYTHONPATH=src python -m minlp_examples.main --list
```

The batch runner also accepts multiple names and shared solver settings:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark gear nvs04 st_test8 --bound-method affine
```

## Tune Optimizer Settings

There are two main places where solver settings show up in this repository:

- `optimizer.MINLP.optimize(...)`
  - the generic mixed-integer solver API used by the standalone examples and
    by the adapter-backed MINLPLib workflow.
- `src/calphad/main.py`
  - the continuous CALPHAD entrypoint, where a smaller CLI sits on top of a
    larger set of script-level constants.

Use these guides as the source of truth:

- [`MINLP.md`](MINLP.md)
  - full grouped description of the generic `optimize(...)` parameters such as
    `bound_method`, `epsilon`, branching controls, sampling controls, logging,
    warm starts, and return-value flags.
- [`PYOMO.md`](PYOMO.md)
  - how those settings are surfaced through the `minlp_examples.main` runner
    after a MINLPLib Pyomo export has been loaded.
- [`CALPHAD.md`](CALPHAD.md)
  - the CALPHAD-specific knobs such as `COMPONENTS`, `PHASES`, `X_TARGET`,
    `BOUND_METHOD`, and the branch-and-bound runtime constants.

## Use A New MINLPLib Pyomo Export

If you download a new MINLPLib `py` file and want to run it here, the shortest
path is:

1. place `<name>.py` in [`../src/minlp_examples/models`](../src/minlp_examples/models),
2. optionally place `<name>.p1.sol` in [`../src/minlp_examples/solutions`](../src/minlp_examples/solutions),
3. load it with `load_minlplib_problem(...)`,
4. turn it into a solver-ready dictionary with `build_problem_setup(...)`,
5. if you want CLI support, add a `BenchmarkSpec(...)` entry in
   [`../src/minlp_examples/catalog.py`](../src/minlp_examples/catalog.py).

[`PYOMO.md`](PYOMO.md) includes the concrete code snippet and the acceptance
checklist for this workflow.

## Set Up A CALPHAD Problem

If you want to run a different thermodynamic system rather than the bundled
Cr-Fe example:

1. point `--tdb-path` at the desired `.tdb` file,
2. edit the system-definition constants in
   [`../src/calphad/main.py`](../src/calphad/main.py),
3. rerun `python -m calphad.main`,
4. use [`CALPHAD.md`](CALPHAD.md) as the step-by-step reference for what each
   constant means.

## Add A New Problem

For a custom problem, put a new file in [`../src/examples`](../src/examples). The fastest starting point is to copy one of:

- [`../src/examples/windfac.py`](../src/examples/windfac.py) for a compact mixed-integer example
- [`../src/examples/nvs20.py`](../src/examples/nvs20.py) for a larger example with gradients and dependency metadata
- [`../src/examples/moon_landing.py`](../src/examples/moon_landing.py) for a continuous problem with SymPy-generated derivatives

Your new file only needs four required pieces to be runnable:

1. `build_problem_setup(...)` returning `domain`, `interval_cost`, `constraints`, and `integer_indices`
2. an objective callable that works on tensors and interval-backed evaluations through the same `x[i]` indexing pattern
3. constraints written in `g(x) <= 0` form
4. a `main()` entrypoint so the problem can be run with `python -m examples.<name>`

## Minimal Template

```python
from __future__ import annotations

import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.MINLP import optimize
from utilities.utils import stack_symbolic_outputs

VARIABLE_NAMES = ("x1", "x2")
INTEGER_INDICES = (0,)
LOWER_BOUNDS = (0.0, 0.0)
UPPER_BOUNDS = (5.0, 5.0)

EPSILON = 1e-4
BOUND_METHOD = "interval"


def configure_runtime(device: str = "auto") -> torch.device:
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)

    if device == "auto":
        resolved = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved = device

    resolved_device = torch.device(resolved)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device {resolved!r}, but CUDA is not available."
        )
    return resolved_device


def my_problem_objective(x):
    x1 = x[0]
    x2 = x[1]
    return (x1 - 1.0) ** 2 + (x2 - 2.0) ** 2


def my_problem_constraints(x):
    x1 = x[0]
    x2 = x[1]
    values = (
        x1 + x2 - 4.0,
    )
    return stack_symbolic_outputs(values, x)


def build_problem_setup(*, device: torch.device | str | None = None):
    tensor_kwargs = {"dtype": torch.get_default_dtype()}
    if device is not None:
        tensor_kwargs["device"] = torch.device(device)

    domain = IntervalTensor(
        torch.tensor(LOWER_BOUNDS, **tensor_kwargs),
        torch.tensor(UPPER_BOUNDS, **tensor_kwargs),
    )
    return {
        "domain": domain,
        "interval_cost": my_problem_objective,
        "constraints": my_problem_constraints,
        "integer_indices": INTEGER_INDICES,
    }


def solve_my_problem(*, device: torch.device | str | None = None):
    problem = build_problem_setup(device=device)
    return optimize(
        problem["domain"],
        problem["interval_cost"],
        problem["constraints"],
        integer_indices=problem["integer_indices"],
        epsilon=EPSILON,
        bound_method=BOUND_METHOD,
        return_lower_bound=True,
        return_info=True,
    )


def main():
    device = configure_runtime("auto")
    point, value, lower_bound, info = solve_my_problem(device=device)
    print("point:", point)
    print("value:", value)
    print("lower bound:", lower_bound)
    print("termination reason:", info["termination_reason"])


if __name__ == "__main__":
    main()
```

## Run Your New File

If the file is named `src/examples/my_problem.py`, run it from the repository root with:

```bash
PYTHONPATH=src python -m examples.my_problem
```

If you only want to use the problem definition programmatically:

```python
from examples.my_problem import build_problem_setup
from optimizer.MINLP import optimize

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

## Optional Extras

Add these only when the problem benefits from them:

- `objective_gradient` when you can provide a reliable gradient for continuous coordinates
- `constraint_dependency_mask` when you know which variables affect which constraints
- `known_solution`, `known_objective`, and source URLs when the benchmark has published reference data
- a `solve_<name>(...)` helper that forwards your preferred runtime defaults into [`optimizer.MINLP.optimize`](../src/optimizer/MINLP.py)

## Before Opening A PR

- Update [`../README.md`](../README.md) if the top-level quickstart or entrypoints changed.
- Update [`BENCHMARKS.md`](BENCHMARKS.md) if you added, removed, or renamed a benchmark file.
- Add at least one regression or smoke test when the new problem is intended to stay in the repository.
- Run the relevant commands from [`TESTING.md`](TESTING.md).
