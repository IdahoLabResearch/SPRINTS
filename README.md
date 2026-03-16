# IntervalAnalysis

This repository is a PyTorch-based prototype for reduced CALPHAD Gibbs-energy optimization. It combines symbolic model reduction from pycalphad with interval arithmetic, McCormick relaxations, and a branch-and-bound search loop.

## Current Status

The current codebase is organized around one experiment-style optimization entrypoint in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py) plus a comparison companion in [`src/comparison.py`](/Users/kittan/optim/IntervalAnalysis/src/comparison.py). Today it supports:

- fixed-`T,P` CALPHAD Gibbs model construction through [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py)
- interval arithmetic through [`src/interval_analysis/interval_tensor.py`](/Users/kittan/optim/IntervalAnalysis/src/interval_analysis/interval_tensor.py)
- McCormick lower bounds through [`src/mccormick/mccormick.py`](/Users/kittan/optim/IntervalAnalysis/src/mccormick/mccormick.py)
- active-set branch-and-bound search through [`src/optimizer/optimization_loop.py`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py)
- shared pruning, splitting, sampling, and constraint helpers through [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py)

In McCormick mode, the branch-and-bound loop now carries one certified affine lower cut per active box and reuses it on descendant boxes only when subset validity is preserved, so the active-set guaranteed lower bound stays nondecreasing across iterations.

The repository is not yet a general-purpose packaged solver CLI. Most run parameters still live as Python constants in `src/main.py`.

## Running the Current Entrypoint

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the current experiment:

```bash
python src/main.py
```

Override the TDB path at runtime:

```bash
python src/main.py --tdb-path /path/to/file.tdb
```

or:

```bash
TDB_PATH=/path/to/file.tdb python src/main.py
```

Relative TDB paths are resolved from the `src/` directory.

Run the comparison entrypoint against a matching PyCalphad equilibrium reference:

```bash
python src/comparison.py
```

`src/comparison.py` reuses the shared setup from [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py), so `--tdb-path`, `BOUND_METHOD`, and the in-code experiment constants stay aligned across both entrypoints.

## Current Configuration Knobs

The current entrypoint exposes these settings in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py):

- thermodynamic inputs: `T`, `P`, `N_TOTAL`
- system definition: `COMPONENTS`, `PHASES`, `X_TARGET`
- feasibility tolerance: `CONSTRAINT_EPS`, `MAX_CONSTRAINT_VIOLATION`
- optimizer behavior: `OPTIMIZER_RULE`, `CONVERGENCE_CRITERION`, `EPSILON`
- branching settings: `SPLIT_DIMENSIONS`, `SPLIT_POINTS`, `TOP_K_BOXES`
- lower-bound settings: `MC_CUT_POINTS`
- incumbent sampling settings: `NPOINTS`

## Near-Term Direction

The next planned improvement is readable input-file compatibility for the full optimization configuration, so users can specify the current `main.py` settings without editing Python source.

The intended first step is a single-run config file that covers:

- TDB path
- components and phases
- target composition
- thermodynamic state
- optimizer tolerances and branching settings
- sampling and McCormick settings

## Tests

Syntax-check the main code paths:

```bash
python -m py_compile src/main.py src/comparison.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

Run the test suite:

```bash
pytest
```
