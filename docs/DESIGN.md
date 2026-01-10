# DESIGN.md

# Deterministic Global Optimization Solver (PyTorch, OOP)

## 0) Purpose
A deterministic global optimizer for factorable functions on a bounded box. It uses interval analysis and (optionally) McCormick relaxations within a branch–contract–bound framework. PyTorch is used for all numerics and tensor orchestration; the design is modular and GPU-friendly.

---

## 1) Problem Statement

We solve
\[
\min_{x\in X} f(x)\quad\text{s.t.}\quad g_i(x)\le 0,\; h_j(x)=0,
\]
where \(X=\prod_{k=1}^n [\ell_k,u_k]\) is a bounded box. Functions are **factorable** (composition of a finite set of elemental operations). We aim to produce:
- A candidate solution \(x^\star\) and value \(f^\star\).
- A **rigorous certificate** that \(f^\star - f_{\text{global}} \le \varepsilon_f\) (and optionally diameter ≤ \(\varepsilon_x\)).

Out-of-scope (for v0): discrete variables, stochastic/noisy objectives, unbounded domains, black-box functions lacking a factorable representation.

---

## 2) Design Principles

- **Determinism & Soundness:** outward rounding for interval ops; reproducible reductions; documented tolerances.
- **PyTorch-first:** all numerics are `torch.float64` tensors on a chosen `device` (CPU/GPU). Avoid fast-math that could break guarantees.
- **OOP & Swap-ability:** clear interfaces for `Evaluator`, `Contractor`, `Bounder`, `Brancher`, `NodeStore`, `Scheduler`. Components can be replaced without touching the main loop.
- **Vectorized Batching:** process thousands of boxes per pass on GPU; compact survivors; minimize Python overhead.
- **Certificates:** every prune is justified (empty, lower-bound dominated, existence tests, etc.).

---

## 3) Architecture Overview

```
GlobalSolver
 ├─ Problem                # objective/constraints, domain, expression DAG
 ├─ NodeStore              # frontier queues, best-first/hybrid policies
 ├─ Evaluator              # point + interval evaluation (forward mode)
 ├─ ContractorStack        # HC4, Newton–Krawczyk (v1)
 ├─ Bounder                # IntervalBounder (v0), McCormickBounder (v1)
 ├─ Brancher               # LargestWidth, Smear, etc.
 ├─ Scheduler              # batching to GPU, compaction, stats
 ├─ IncumbentManager       # best UB and candidate x
 └─ CertificateLogger      # JSONL ledger of pruning justifications
```

### Module Responsibilities

- **Problem**: Holds `Expression` DAGs for \(f, g, h\), and the initial box.
- **Expression**: Factorable DAG with common-subexpression elimination; supports `eval_point`, `eval_interval`.
- **Evaluator**: Implements interval and point evaluation using `IntervalOps`.
- **IntervalOps**: Outward-rounded arithmetic and elementary functions (`exp`, `log`, `sin`, …) built from PyTorch + `torch.nextafter`.
- **ContractorStack** (v1): Applies HC4 / Newton–Krawczyk passes to shrink boxes.
- **Bounder**: Computes rigorous LBs and heuristic UBs (midpoint or short local descent).
- **Brancher**: Splits a node’s box into children (largest width by default).
- **Scheduler**: Vectorizes a whole batch of nodes; runs on `device`; compacts survivors.
- **NodeStore**: Priority/heap for best-first; supports `pop_batch` and `push`.
- **CertificateLogger**: Records prune reasons and final proof summary.

---

## 4) Key Data Classes (PyTorch)

```python
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple
import torch

@dataclass
class Box:
    lo: torch.Tensor  # [n], float64
    hi: torch.Tensor  # [n], float64

@dataclass
class Interval:
    lo: torch.Tensor  # broadcastable
    hi: torch.Tensor

@dataclass
class Node:
    box: Box
    lower_bound: torch.Tensor   # scalar
    upper_bound: torch.Tensor   # scalar
    depth: int
    meta: Dict[str, torch.Tensor] = field(default_factory=dict)
```

---

## 5) Interval Arithmetic Policy (Soundness)

- **Data type:** `float64` everywhere for intervals.
- **Outward rounding:** After each operation, *inflate* bounds with `torch.nextafter(lo, -inf)` and `torch.nextafter(hi, +inf)`. Encapsulate this in `IntervalOps.inflate`.
- **Elementary functions:** Implement safe interval extensions with monotonicity checks and critical point handling (e.g., `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `pow` for limited exponents).
- **No fused fast-math:** Keep compound ops explicit.

---

## 6) Algorithms

### 6.1 Branch–Contract–Bound Loop (MVP)
1. **Pop batch** of nodes from `NodeStore` (best-first by LB).
2. **Contract** (optional in v0): Run `ContractorStack` for a small number of passes; drop empty boxes.
3. **Bound:**
   - Compute interval range of \(f\) → **LB** = interval lower endpoint.
   - Compute quick **UB**: evaluate at midpoint; optionally a few gradient steps (point arithmetic).
4. **Prune**:
   - Remove nodes with `LB ≥ bestUB`.
   - Update `bestUB` with any improved UB.
5. **Branch** survivors (largest-width split).
6. **Stop** when `bestUB - min(LB_frontier) ≤ eps_f` **and** max box width ≤ `eps_x`.

### 6.2 Contractors (v1)
- **HC4**: Forward/backward constraint propagation on the expression DAG.
- **Interval Newton / Krawczyk**: Existence/uniqueness or infeasibility tests to certify emptiness or reduce boxes.

### 6.3 Better Lower Bounds (v1)
- **McCormickBounder**: Convex underestimators bottom-up on the expression DAG; combine with OBBT.

---

## 7) GPU Batching & Scheduler

- Stack a batch of `B` nodes into `Lo∈ℝ^{B×n}`, `Hi∈ℝ^{B×n}` (device tensors).
- Vectorized interval evaluation over the DAG (re-using subresults per node where possible).
- Boolean mask for pruning; stream-compaction via tensor indexing.
- Determinism: pairwise reductions; stable sort `(LB, depth, index)` before compaction when needed.

---

## 8) Public API

```python
result = minimize(
    f_expr: Expression,
    domain: Box,
    g: Optional[List[Expression]] = None,
    h: Optional[List[Expression]] = None,
    device: str = "cuda",
    method: str = "interval",     # "interval" | "mccormick"
    eps_f: float = 1e-6,
    eps_x: float = 1e-6,
    max_nodes: int = 1_000_000,
    time_limit_s: Optional[float] = None,
    log_certificate: bool = True,
)
# => dict: {'x', 'f', 'gap', 'stats', 'certificate_path'}
```

---

## 9) Repository Layout

```
/optimizer
  /core
    box.py
    interval.py
    expression.py
    evaluator.py
    contractor.py
    bounder.py
    brancher.py
    nodestore.py
    scheduler.py
    incumbent.py
    solver.py
    certificates.py
  /ops
    interval_ops.py          # outward-rounded primitives
    mccormick_ops.py         # v1
  /tests
    test_interval_ops.py
    test_expression.py
    test_solver_branin.py
    test_determinism.py
  /bench
    problems.py              # named problems (Branin, Hartmann6, ...)
    run_bench.py
  DESIGN.md
  AGENTS.md
```

---

## 10) Milestones & Deliverables

- **M0 (Scaffold):** data classes, `NodeStore`, `Brancher`, skeleton, unit tests.
- **M1 (Interval MVP):** `IntervalOps`, `Expression.eval_interval`, `Evaluator`, `Bounder`, `Scheduler`, `GlobalSolver`. Pass Branin/SixHump with certified gaps.
- **M2 (Perf/Determinism):** vectorized batches, compaction, deterministic reductions, profiling.
- **M3 (Contractors):** HC4 + stack; prune-to-empty and tighten tests; simple constraints.
- **M4 (McCormick):** underestimators on DAG, OBBT.
- **M5 (Certificates & Harness):** JSONL ledger, summary, benchmark scripts.

---

## 11) Testing & Benchmarks

- **Correctness:** Branin, Six-Hump Camel, Goldstein–Price, Hartmann-6.
- **Scaling:** GKLS (dims 2,5,10; easy→hard).
- **Regression:** node expansions, contraction rate, LB tightness, wall time, determinism hash of certificate.

---

## 12) Risks & Mitigations

- **Rounding soundness in PyTorch:** property tests vs. a CPU interval reference; optional extra-ULP inflation.
- **Expression DAG complexity:** start small; add operators as needed; cache subresults.
- **GPU underutilization:** enforce minimum batch size; pre-split when frontier is small.

---

## 13) Coding Standards

- `torch.float64` for intervals; explicit `dtype`/`device` on construction.
- No implicit broadcasting that masks dimension errors; assert shapes.
- No global mutable state; central RNG seeding.
- Docstrings and type hints; high unit-test coverage on `ops` and `evaluator`.