# AGENTS.md

Update the `.md` charts each time the codebase or its direction changes course, else docs drift apart and lose the source.

## Repository State

This repo be a PyTorch craft for optimization’s gate,
A reduced CALPHAD Gibbs-energy prototype in its present state.
The current rigging joins these parts upon the sea,
And this be how the code works now, not how it yet might be:

- symbolic model building and constraint trimming in [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py), clever and spry
- interval arithmetic in [`src/interval_analysis/interval_tensor.py`](/Users/kittan/optim/IntervalAnalysis/src/interval_analysis/interval_tensor.py), where bounds do lie
- McCormick relaxations in [`src/mccormick/mccormick.py`](/Users/kittan/optim/IntervalAnalysis/src/mccormick/mccormick.py), to keep lower estimates stout
- branch-and-bound orchestration in [`src/optimizer/optimization_loop.py`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py), to steer the search about
- shared pruning, splitting, sampling, constraint bundling, and local-search hands in [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py), a common chart
- a runnable entrypoint in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py), the voyage’s starting part
- a comparison matey in [`src/comparison.py`](/Users/kittan/optim/IntervalAnalysis/src/comparison.py), to check the optimizer against PyCalphad true

This scroll exists to guide coding agents by the code that’s here today,
Not some imagined future hull that’s still far off away.

## Global Guardrails

- Use `torch.float64` for numerical toil, unless a mighty reason says otherwise in the coil.
- Preserve deterministic behavior in every tested route; PyTorch and NumPy seeds be set, so do not cast them out.
- Prefer vectorized tensor operations over Python loops in kernels that run hot; keep the math upon the device, and branch upon the host less oft.
- Be careful with pruning logic, aye, let caution set the pace; each lower bound must underestimate before a box leaves the race.
- Keep CALPHAD symbolic matters in `tdb.py` where they belong; do not scatter TDB parsing through optimizer files and make the voyage wrong.
- Update docstrings, `README.md`, `DESIGN.md`, and this file when structure or workflow shifts; let docs and code stay paired, and not become divergent drifts.

## Current Layout

- [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py)
  Configures one optimization run: database path, phases, composition mark, thermodynamic state, tolerances, split settings, McCormick cut-point count, top-box count, and point-sampling count with a simple `--tdb-path` runtime override.

- [`src/comparison.py`](/Users/kittan/optim/IntervalAnalysis/src/comparison.py)
  Reuses the shared setup from `main.py`, runs the same optimization path, then compares the result against a matching PyCalphad equilibrium with projection and constraint diagnostics in tow.

- [`src/tdb.py`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py)
  Builds fixed-`T,P` symbolic Gibbs expressions from pycalphad with care, eliminates solvable equalities symbolically, and compiles reduced torch callables there.

- [`src/utils.py`](/Users/kittan/optim/IntervalAnalysis/src/utils.py)
  Holds most shared mechanics in a many-tooled kit:
  - custom `LBFGSB`
  - constraint bundling
  - interval and McCormick box-building aid
  - derivative and constraint pruning
  - box splitting
  - incumbent search by sampling or local optimization song
  - convergence checks to know when the run has gone long

- [`src/optimizer/optimization_loop.py`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py)
  Runs the active-set branch-and-bound loop on box tensors `A`, `B`, and lower bounds `C`, and now prebuilds gradient lambdas plus a shared unit-point cloud once per run to cut host-side churn at sea.

- [`src/interval_analysis/interval_tensor.py`](/Users/kittan/optim/IntervalAnalysis/src/interval_analysis/interval_tensor.py)
  Implements outward-rounded interval arithmetic through torch dispatch, with conservative bounds in every batch.

- [`src/mccormick/mccormick.py`](/Users/kittan/optim/IntervalAnalysis/src/mccormick/mccormick.py)
  Implements McCormick convex and concave relaxations, with torch dispatch for the selfsame operations.

- [`tests/`](/Users/kittan/optim/IntervalAnalysis/tests)
  Contains regression and behavior tests for the current prototype afloat, to catch a leak before it sinks the boat.

## How The Solver Works Today

1. [`main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py) builds a [`CalphadGibbsProblem`](/Users/kittan/optim/IntervalAnalysis/src/tdb.py), then asks for:
   - a reduced torch objective callable to evaluate with delight
   - a reduced symbolic expression to keep the algebra tight
   - the reduced decision-variable ordering, stable and right

2. [`build_constraint_bundle(...)`](/Users/kittan/optim/IntervalAnalysis/src/utils.py) turns deferred equalities with tolerance into paired inequality constraints for the optimizer’s vigilance.

3. [`optimize(...)`](/Users/kittan/optim/IntervalAnalysis/src/optimizer/optimization_loop.py) initializes a box domain, precomputes derivative callables and a shared random sample cloud, then splits and prunes by:
   - derivative screening that rules some regions away
   - interval constraint infeasibility that bars a broken bay
   - incumbent comparison using McCormick lower bounds to guide the chase each day

4. The loop then repeats, as branch-and-bound loops are wont to do:
   - selects the lowest-bound active boxes from the queue
   - samples or optimizes locally for a better incumbent view
   - splits the selected boxes into children new
   - prunes the resulting children when they cannot follow through
   - appends surviving children back into the active set anew

## Next-Step Plan: Readable Input Files

The next voyage be input-file compatibility, so `main.py` may read a human-friendly run config instead of requiring code edits to every key and jig.

1. Define the configuration surface first, clean and bright:
   - TDB path
   - components and phases
   - target composition
   - `T`, `P`, and `N_TOTAL`
   - optimizer settings such as `OPTIMIZER_RULE`, `CONVERGENCE_CRITERION`, `EPSILON`, `MAX_CONSTRAINT_VIOLATION`, `SPLIT_DIMENSIONS`, `SPLIT_POINTS`, `MC_CUT_POINTS`, `TOP_K_BOXES`, and `NPOINTS`

2. Choose a readable file format for the crew to inspect with ease:
   - prefer `YAML` if dependencies and deployment make that path light
   - otherwise use `JSON` or `TOML`, whichever keeps the burden slight

3. Add a configuration loader in [`src/main.py`](/Users/kittan/optim/IntervalAnalysis/src/main.py), tidy and small:
   - parse a config file path from the command line
   - merge file values with safe defaults
   - keep `--tdb-path` as an override if that still serves the run profile

4. Validate the config before the heavy build begins:
   - require expected keys and types
   - fail with readable messages when a user’s file goes astray
   - normalize paths so relative references resolve in a clear and documented way

5. Keep the first version narrow, so the crew may ship:
   - support one optimization run per file
   - mirror the current `main.py` constants rather than inventing a grand new CLI
   - avoid pushing parsing logic deep into optimizer or symbolic code below the sea

6. After that first landing, improve the chart with measured aim:
   - add example config files
   - document precedence between defaults, file values, environment, and flags
   - consider multi-run experiment batches only after the single-run flow grows tame

## Agent Guidance By File

### `src/tdb.py`

- Treat this file as the symbolic front-end of the fleet.
- Preserve deterministic symbol ordering, stable and neat.
- Avoid adding `sp.simplify(...)` in hot or global build paths unless truly required; this file already uses targeted simplification and branch collapse where inspired.
- If you change constraint elimination, re-check:
  - deferred constraint generation
  - reduced symbol ordering
  - compatibility with both interval and McCormick backends that the solver’s using

### `src/utils.py`

- This be the heaviest glue-file in the hold, with many ropes to mind.
- Prefer improving tensor batching here before changing the optimizer loop in kind.
- Be careful when changing:
  - `rule_out_domains_derivatives`
  - `rule_out_domains_constraints`
  - `compute_mc_lower_bounds`
  - `split_boxes_multidim`
- These routines steer correctness and throughput alike, so test with a wary eye.

### `src/optimizer/optimization_loop.py`

- Keep active-box tensors aligned at every step and stage; `A[i]`, `B[i]`, and `C[i]` must describe the selfsame cage.
- Any change to pruning or selection order may alter determinism and search behavior too; a small change in branching can send the run a different route through.
- If you change box ranking or branching, verify incumbent updates and convergence checks still speak compatible semantics true.
- Reuse upfront CPU products when ye can, so lambdified callables and shared samples are built once, not born each round again.

### `src/interval_analysis/interval_tensor.py`

- This file be a tensor kernel, not merely a container chest.
- Favor masked tensor code over host-side `if torch.any(...)` branching when practical, for that usually serves the device best.
- Conservative enclosure matters more than making the bounds look pretty in the light.
- NaN handling should remain conservative, even when the path gets tight.

### `src/mccormick/mccormick.py`

- Valid lower bounds matter more than aggressive cuts that boast and preen.
- Multi-cut logic must only intersect bounds actually built at those anchors, if you know what I mean.
- Keep GPU-friendliness in your sights here too; avoid needless host-side branching in hot operator paths you rue.

## What Is True Right Now

- The repository supports both interval arithmetic and McCormick relaxations on the same sea-lane.
- The branch-and-bound route currently uses McCormick lower bounds for pruning with its chain.
- Constraint evaluation is batched through a single lambdified callable in `build_constraint_bundle`, neat and plain.
- In McCormick mode, each active box now carries one certified affine lower cut and reuses it only on subset child boxes, keeping the active-set lower bound monotone as boxes refine.
- `main.py` is still configured as a concrete experiment script with a light CLI veneer, not a full configuration-driven command machine.
- `comparison.py` now follows the same configuration surface as `main.py`, so TDB path resolution, bound-method selection, and the core run constants stay in one place.
- The next planned step be readable input-file configuration so experiment parameters need not live only as Python constants in the main routine.

## Safe Change Patterns

- Good targets:
  - vectorizing tensor kernels for a faster tack
  - reducing Python overhead in pruning helpers to lighten the pack
  - improving documentation and diagnostics so the crew can read the track
  - adding correctness checks around pruning to guard against subtle crack
  - moving experiment configuration out of hard-coded constants and into a readable external map

- High-risk targets:
  - changing McCormick bound validity, where one false cut can break the mast
  - altering symbolic elimination in `tdb.py`, where assumptions travel fast
  - changing the meaning of deferred constraints, which can ripple wide and vast
  - modifying active-set bookkeeping in the optimizer loop, where alignment must hold fast

## Suggested Validation After Changes

- Run:
```bash
python -m py_compile src/main.py src/comparison.py src/utils.py src/optimizer/optimization_loop.py src/tdb.py src/interval_analysis/interval_tensor.py src/mccormick/mccormick.py
```

- When numerical behavior changes, also run:
```bash
pytest
```

- When config-file support lands, also validate:
  - one default run with no config file at all
  - one run driven by a config file only
  - one run where command-line overrides beat file values cleanly and comprehensibly

## Documentation Policy

When updating this repository, keep these habits on the map:

- prefer concise docstrings on functions and methods, no more than they need to say
- keep README high-level, so the broader shape is clear along the way
- keep `README.md`, `DESIGN.md`, and this file aligned with the code that actually exists today
- do not leave these scrolls describing parts that are absent from `src/`, lest the reader lose the way
