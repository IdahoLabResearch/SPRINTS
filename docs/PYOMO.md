# Pyomo Bridge

Pyomo is used in this repository only as a reference-model bridge for the Chimera max-cut benchmarks.

## Relevant Files

- [`../src/examples/chimera_mgw_c8_507_onc8_common.py`](../src/examples/chimera_mgw_c8_507_onc8_common.py)
- [`../src/examples/chimera_mgw_c8_507_onc8_01.py`](../src/examples/chimera_mgw_c8_507_onc8_01.py)
- [`../src/examples/chimera_mgw_c8_507_onc8_02.py`](../src/examples/chimera_mgw_c8_507_onc8_02.py)
- [`../tests/test_minlp.py`](../tests/test_minlp.py)

No other current benchmark or solver path depends on Pyomo.

## Why Pyomo Is Here

The Chimera files encode a minimization form for the repository's tensor-based solver, but the published MINLPLib problem is a maximization model. Pyomo provides a convenient way to:

- rebuild the official objective convention,
- assign a candidate binary solution,
- evaluate the reference objective directly,
- compare the transformed minimization encoding against the published maximization value.

## What The Bridge Exposes

[`../src/examples/chimera_mgw_c8_507_onc8_common.py`](../src/examples/chimera_mgw_c8_507_onc8_common.py) provides:

- `build_reference_pyomo_model(...)`
- `assign_solution_to_pyomo_model(...)`
- `evaluate_reference_pyomo_objective(...)`

The instance scripts:

- expose `build_reference_pyomo_model()`,
- return `pyomo_model_builder` from `build_problem_setup(...)`,
- print both the transformed minimization objective and the official maximization objective in `main()`.

## Sign Convention

This is the main thing to keep straight.

- The repository solver minimizes.
- The Chimera source problem is a maximization problem.
- The Chimera scripts therefore minimize the negated official objective.

That means:

- `KNOWN_OBJECTIVE` in the repository files is the negated official best primal objective,
- `BEST_PRIMAL_OBJECTIVE` is the published maximization value,
- the Pyomo model reports the official maximization objective.

## Typical Use

The instance scripts already demonstrate the intended pattern:

1. build the repository problem with `build_problem_setup(...)`,
2. evaluate the repository objective at a known point,
3. evaluate the Pyomo reference objective at the same point,
4. compare the signs and magnitudes explicitly.

The instance-level helpers are usually easier to use than the common-layer helpers directly.

## Practical Notes

- You do not need an external Pyomo solver just to build the model and evaluate the objective expression.
- `pyomo` is included in [`../requirements.txt`](../requirements.txt) because the Chimera scripts and tests import it directly.
- Treat this bridge as validation tooling for the Chimera instances, not as the main user interface to the repository.
