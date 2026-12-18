# Repository Status
Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This file records the current state of the codebase after the solver-surface
cleanup: what is working well, what is still weak, and where the next research
effort is most likely to pay off.

## Recent Cleanup

- Removed the unused LBFGS-B path.
- Removed golden-section split logic and the split-strategy branching around it.
- Removed the interval-Newton local-search path and its Hessian/Jacobian
  plumbing.
- Kept one live branching policy in each solver: widest-dimension uniform
  splitting with point-sampled incumbents.

The goal of this cleanup was not only to delete dead code. It was to make the
documented solver surface match the solver surface that actually matters.

## What Worked

### CALPHAD

- The two-phase Gibbs minimization without the sigma phase, especially the
  FCC/BCC case, is the strongest CALPHAD success in the repository.
- Conservative symbolic reduction works well. The code safely removes cheap
  equalities and leaves the harder structure as deferred constraints instead of
  over-substituting and making the reduced problem untrustworthy.
- Gibbs Phase Rule subproblem solving is a good structural idea. It breaks the
  thermodynamic search into present/absent-phase cases and keeps the branching
  logic physically interpretable.
- Shared constraint propagation at setup time and on the root frontier removes
  obvious infeasible volume before the expensive lower-bound loop starts.

### Generic MINLP

- The MINLP solver works well on bounded algebraic models where interval or
  McCormick bounds stay informative enough for sampling to find a good
  incumbent early.
- Representative successes include NVS20, Flay02m, Windfac, Integer2, and the
  moon-landing benchmark.
- Conservative equality elimination in the curated MINLPLib path is useful when
  the solved divisor stays interval-safe. It reduces dimension without changing
  the mathematical problem.
- The solver instrumentation is in much better shape here than in the CALPHAD
  path: termination reasons, lower-bound certificates, and frontier diagnostics
  make it easier to understand why a run stalled or succeeded.

## What Did Not Work Well

### CALPHAD

- The main weakness is still the lower bounder. Even with Gibbs Phase Rule
  subproblem decomposition, the bound is often too loose to create a major
  runtime win.
- The sigma-containing problems remain hard because the coupled phase amounts
  and site fractions create relaxations that are much weaker than the simple
  FCC/BCC case.
- `OBJECTIVE_RELAXATION_MODE` is not a general fix. It only helps when the
  solver is actually on the McCormick path with CALPHAD runtime metadata
  attached; it does not materially accelerate the default interval-bound path.
- The mass-balance elimination policy is still conservative enough that some
  potentially removable structure stays in the numerical problem.

### Generic MINLP

- The hardest adapter-backed MINLPLib cases are still a poor fit for the
  current lower bounders. They contain too much repeated arithmetic or too
  little interval structure for the present affine and McCormick relaxations
  to stay tight.
- When the lower bound is weak, the solver pays for many branch-and-bound
  iterations without getting the certification progress that the algorithm
  needs.
- In other words, the issue is not only that some instances are "hard"; it is
  that the hardness is concentrated in exactly the sort of repeated nonlinear
  structure that defeats the present relaxation machinery.

## Why The MINLP Path Worked Better

- The benchmark problems are bounded and comparatively explicit.
- The mixed-integer solver keeps the search mechanics simple and predictable.
- Point sampling often finds a useful incumbent quickly enough for pruning to
  matter.
- The lower-bound gap is still conservative, but on these problems it is often
  informative enough to keep the frontier under control.

## Most Important Open Problem

The highest-value missing piece is a tighter lower bounder that still batches
well and stays conservative.

Today the repository can branch, propagate, sample, and report diagnostics
reasonably well. The place where progress stalls is that affine and current
McCormick bounds are often too loose on the hardest CALPHAD and dense
adapter-backed MINLPLib instances.

## Future Work

- Build a tighter parallel lower bounder that is still cheaper than full local
  nonlinear solves and materially tighter than the current affine path.
- Parallelize CALPHAD subproblem solves across present/absent-phase cases.
- Reuse incumbent information more aggressively for box contraction and
  lower-bound anchoring.
- Push more safe symbolic reduction into CALPHAD, especially around
  mass-balance structure and sigma-specific simplifications.
- Profile repeated-arithmetic benchmarks and design relaxations that recognize
  shared factors instead of re-enclosing them independently.
- Keep the test suite focused on live solver contracts rather than adding more
  variants of the same optimization-loop regression.

## Practical Notes

- `OBJECTIVE_RELAXATION_MODE` is CALPHAD-specific. It is not a generic MINLP
  speed switch.
- The current cleanup intentionally favors one understandable solver path over
  several experimental branches that were not carrying their weight.
