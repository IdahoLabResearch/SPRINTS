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
- lower-bound settings: `MC_CUT_POINTS`, `MC_BUNDLE_SIZE`
- incumbent sampling settings: `NPOINTS`
- tightening and bundle reuse: `CONSTRAINT_TIGHTENING_PASSES`, `USE_INHERITED_CUT_BUNDLES`

The most important lower-bound controls are also available as CLI flags:

```bash
python src/main.py \
  --mc-cut-points 6 \
  --mc-bundle-size 12 \
  --constraint-tightening-passes 2 \
  --use-inherited-cut-bundles
```

## Certified Gibbs Log Handling

For certification, the code now makes a strict distinction between raw `log(x)` and
the Gibbs entropy contribution `x*log(x)`.

- Raw `log(x)` is only certified on boxes with `x > 0` everywhere.
- If a box contains any `x <= 0`, the raw interval and McCormick `log` operators
  fail closed to `-inf/+inf` rather than claiming a finite lower bound.
- Gibbs energy is different: the physically meaningful entropy term uses the
  protected continuation `Piecewise((x*log(x), x>eps), (0, True))`, whose limit at
  `x = 0` is finite.
- During lambdify normalization in [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py),
  multiplicative factors of the form `x*log(x)` are rewritten to a dedicated
  protected entropy operator before interval or McCormick evaluation.

This means a finite lower bound is certified for the full Gibbs objective when:

- the only nonpositive-log situations come from entropy factors that are
  represented as protected `x*log(x)` terms,
- the affected variables are constrained to the nonnegative thermodynamic domain,
  such as site fractions or phase fractions,
- and any remaining unresolved symbolic `Piecewise` has already been collapsed or
  is handled conservatively.

It is not certified to use a finite-clamped `log` as a generic lower bound for an
arbitrary expression on a box that crosses zero.

## Lower-Bound Tuning Guide

### `MC_CUT_POINTS`

How many anchor points are used when building certified affine McCormick lower
cuts for each box.

- `1`: midpoint only. Fastest, but usually loosest.
- `4` to `8`: good default range when you want meaningfully tighter bounds.
- `> 8`: useful only if lower-bound quality is clearly the bottleneck and the GPU
  still has headroom.

Increasing `MC_CUT_POINTS` improves lower-bound quality by sampling more anchors,
but it also increases per-iteration evaluation cost.

### `MC_BUNDLE_SIZE`

How many certified affine cuts are retained per box after pruning.

- Smaller bundles reduce memory traffic and make inherited bundles cheaper.
- Larger bundles keep more useful cuts alive for descendant boxes and can improve
  lower-bound reuse.
- Practical starting range: `4` to `16`.

If bounds stop improving when `MC_CUT_POINTS` grows, increasing `MC_BUNDLE_SIZE`
can help preserve the extra useful cuts instead of pruning them away immediately.

### `CONSTRAINT_TIGHTENING_PASSES`

How many certified affine propagation passes are run on the active boxes before
branching and lower-bound evaluation.

- `0`: disable tightening entirely.
- `1`: cheapest useful setting.
- `2`: current default and usually a good balance.
- `> 2`: only worthwhile when linear constraints are strong enough to noticeably
  shrink boxes before branching.

More passes can tighten boxes and improve both interval and McCormick bounds, but
they do extra work every iteration.

### `USE_INHERITED_CUT_BUNDLES`

Whether child boxes reuse certified affine cuts inherited from their parent boxes.

- `True`: usually the best choice for performance and bound quality.
- `False`: useful for debugging, ablation studies, or checking how much inherited
  bundles are helping on a problem.

Inherited bundles are only reused on verified child subsets, so keeping this on
does not weaken certification.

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
