# Benchmarks

This repository mixes one CALPHAD Gibbs-energy entrypoint with a set of standalone MINLP benchmarks. The benchmark scripts all follow the same broad pattern:

1. define a problem-specific domain, objective, and constraints,
2. package that state in `build_problem_setup(...)`,
3. call the generic branch-and-bound solver in `src/optimizer/MINLP.py`, and
4. print a deterministic incumbent together with reference metadata when it exists.

The sections below document what each script represents and how the benchmark families fit together.

## Repository Map

### CALPHAD entrypoint

- `src/calphad/main.py`
  - Builds a reduced fixed-`T,P` CALPHAD Gibbs-energy problem from a TDB file.
  - Uses `src/calphad/tdb.py` for symbolic reduction and deferred constraints.
  - Uses `src/utilities/utils.py` and `src/optimizer/optimization_loop.py` for interval/McCormick branch-and-bound.
  - This is the repository's CALPHAD path, not a generic MINLP benchmark.

### Generic MINLP solver

- `src/optimizer/MINLP.py`
  - Shared mixed-integer branch-and-bound engine used by the benchmark scripts below.
  - Consumes `IntervalTensor` domains, objective callables, optional constraints, and integer-variable metadata.

### Benchmark scripts

- `src/examples/nvs20.py`
- `src/examples/alpine.py`
- `src/examples/integer.py`
- `src/examples/integer2.py`
- `src/examples/windfac.py`
- `src/examples/flay02m.py`
- `src/examples/himmel16.py`
- `src/examples/kriging_peaks_full030.py`
- `src/examples/moon_landing.py`
- `src/examples/chimera_mgw_c8_507_onc8_01.py`
- `src/examples/chimera_mgw_c8_507_onc8_02.py`
- `src/minlp_examples/main.py`

## Benchmark Families

### CALPHAD

Only `src/calphad/main.py` belongs to the CALPHAD workflow. It is the thermodynamic optimization path for a reduced Gibbs-energy model, with symbolic equality elimination and deferred constraints coming from the TDB model.

### MINLP Library and Published Benchmarks

These scripts package published or reconstructed benchmark problems for the generic solver:

- `nvs20`, `windfac`, `flay02m`, `himmel16`, and the Chimera scripts are benchmark-driven encodings based on published or MINLPLib-style sources.
- `alpine` packages the paper's Alpine02 benchmark family, including the constrained two-dimensional cases and the scalable unconstrained `n`-variable form.
- `integer` is the OR-Library `sppnw41` set-partitioning benchmark.
- `integer2` is a synthetic pure-integer stress test in this repository.
- `windfac`, `flay02m`, and `himmel16` are published benchmark problems with known reference objectives.
- `kriging_peaks_full030` is the MINLPLib full-space Gaussian-process regression benchmark with 30 datapoints.
- `moon_landing` is a continuous engineering-design benchmark from the local paper cited in the module.
- `chimera_mgw_c8_507_onc8_01` and `chimera_mgw_c8_507_onc8_02` are MINLPLib Chimera max-cut instances with a Pyomo reference model bridge.
- `minlp_examples/main.py` runs a curated batch of 24 additional bounded MINLPLib instances sourced directly from official `py` exports and `p1.sol` files via a generic adapter, with the curation biased toward point-sampling-friendly search spaces and conservative equality substitution when the implied division stays away from zero over the interval box.

## Script Index

| Script | Type | Objective / reference metadata | Notes |
| --- | --- | --- | --- |
| `src/calphad/main.py` | CALPHAD | No single benchmark optimum is hard-coded | Fixed-`T,P` CALPHAD Gibbs-energy reduction from a TDB file. |
| `src/examples/nvs20.py` | MINLP | `KNOWN_GLOBAL_OBJECTIVE = 230.922165208129002` | MINLPLib-style quartic benchmark with 5 integer coordinates. |
| `src/examples/alpine.py` | MINLP | `known_objective = -(2.80813118000701^n)` for unconstrained and any constraint case where the unconstrained maximizer remains feasible | Alpine02 maximization family from the local GPU interval-arithmetic paper, encoded in the solver's minimization convention. |
| `src/examples/integer.py` | MINLP | `KNOWN_GLOBAL_OBJECTIVE = 11307.0` | OR-Library `sppnw41` set-partitioning benchmark. |
| `src/examples/integer2.py` | MINLP | `KNOWN_GLOBAL_OBJECTIVE = 0.0`, `KNOWN_GLOBAL_SOLUTION = TARGET_POINT` | Synthetic pure-integer benchmark with wide box bounds. |
| `src/examples/windfac.py` | MINLP | `KNOWN_BEST_OBJECTIVE = 0.25448730`, `PUBLISHED_DUAL_BOUND = 0.25448730`, `KNOWN_SOLUTION = (2.0,)` | MINLPLib benchmark with equality substitutions and a reconstructed full solution. |
| `src/examples/flay02m.py` | MINLP | `KNOWN_BEST_OBJECTIVE = 37.94733192`, `PUBLISHED_DUAL_BOUND = 37.94733192` | MINLPLib benchmark with one binary eliminated. |
| `src/examples/himmel16.py` | MINLP | `KNOWN_BEST_OBJECTIVE = -0.86602540`, `PUBLISHED_DUAL_BOUND = -0.86602540` | Continuous benchmark with box bounds on 18 variables. |
| `src/examples/kriging_peaks_full030.py` | MINLP | `KNOWN_BEST_OBJECTIVE = -1.58658791830859`, `PUBLISHED_DUAL_BOUND = -1.58658792` | MINLPLib full-space kriging benchmark with 66 continuous variables and 64 equality constraints encoded as paired inequalities. |
| `src/examples/moon_landing.py` | MINLP | `PUBLISHED_OBJECTIVE_INTERVAL = (780.620, 780.621)` | Continuous launch-vehicle design benchmark from the cited paper. |
| `src/examples/chimera_mgw_c8_507_onc8_01.py` | MINLP | `BEST_PRIMAL_OBJECTIVE` from instance data, `KNOWN_OBJECTIVE = -BEST_PRIMAL_OBJECTIVE` | Chimera max-cut instance 01; solver minimizes the negated official max-cut score. |
| `src/examples/chimera_mgw_c8_507_onc8_02.py` | MINLP | `BEST_PRIMAL_OBJECTIVE` from instance data, `KNOWN_OBJECTIVE = -BEST_PRIMAL_OBJECTIVE` | Chimera max-cut instance 02; same Pyomo bridge and sign convention as instance 01. |
| `src/minlp_examples/main.py` | MINLP suite | 24 curated official MINLPLib `p1.sol` reference points | Generic adapter-backed suite for bounded official Pyomo exports, spanning continuous, pure-integer, binary, and mixed-binary instances chosen to be more informative for the point-sampling workflow, with interval-safe equality substitutions where applicable. |

## Metadata Conventions

- `KNOWN_GLOBAL_OBJECTIVE` means the benchmark has a reference optimum in the solver's minimization convention.
- `KNOWN_BEST_OBJECTIVE` usually comes from the benchmark literature or MINLPLib metadata and is the best known primal value.
- `PUBLISHED_DUAL_BOUND` is the literature dual bound when the file records one.
- `KNOWN_OBJECTIVE` may be negated for problems whose source convention is maximization. The Chimera scripts do this because the solver minimizes the negated max-cut objective.
- `KNOWN_SOLUTION` and `KNOWN_FULL_SOLUTION` are reference points used to sanity-check the encoding and reconstructed full variable vector.

## Pyomo Bridge

Only the Chimera benchmarks currently expose a Pyomo reference model:

- `src/chimera_mgw_c8_507_onc8_common.py`
  - Builds the Pyomo model, assigns a candidate solution, and evaluates the reference objective.
- `src/examples/chimera_mgw_c8_507_onc8_01.py`
  - Exposes `build_reference_pyomo_model()` and returns it from `build_problem_setup(...)` under `pyomo_model_builder`.
- `src/examples/chimera_mgw_c8_507_onc8_02.py`
  - Same pattern as instance 01.

Those scripts are useful when you want to compare the tensor-based solver output against the official MINLPLib Pyomo model. The rest of the benchmark scripts do not currently depend on Pyomo.

## Typical Usage

### CALPHAD run

```bash
PYTHONPATH=src python -m calphad.main --tdb-path src/calphad/CrFe_Jacob.tdb --bound-method mccormick --epsilon 1e-4
```

### MINLP benchmark run

```bash
PYTHONPATH=src python -m examples.nvs20
PYTHONPATH=src python -m examples.alpine --dimension 6 --constraint-case unconstrained
PYTHONPATH=src python -m examples.integer
PYTHONPATH=src python -m examples.windfac
PYTHONPATH=src python -m examples.chimera_mgw_c8_507_onc8_01
```

Each benchmark script configures deterministic torch settings, builds a problem-specific `IntervalTensor` domain, and invokes `optimizer.MINLP.optimize(...)` with the script's own branching, sampling, and convergence defaults.

### Programmatic use

Most benchmark files expose `build_problem_setup(...)` so they can be imported instead of executed as scripts. The returned dictionary usually contains:

- `domain`
- `interval_cost`
- `constraints`
- `integer_indices` when the problem is mixed-integer
- `known_objective` or similar reference metadata
- `pyomo_model_builder` for the Chimera instances

That makes it easy to plug a benchmark into a custom driver or regression test without rewriting the problem definition.

## What To Expect From These Files

- The benchmark scripts are intentionally self-contained and verbose.
- They are reference problem definitions first, not reusable abstractions.
- Most of the problem-specific logic lives next to the constants that define the benchmark, so the file itself is usually the best place to check bounds, integer coordinates, and validation metadata.
