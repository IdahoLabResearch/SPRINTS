# AGENTS.md

# Coding Agents Playbook

This file defines roles, prompts, inputs/outputs, and acceptance criteria for autonomous or semi-autonomous coding agents contributing to this repo. Each agent operates within the constraints of **PyTorch numerics, OOP architecture, and deterministic behavior**.

---

## Global Guardrails

- **Deterministic numerics:** Use `float64`. Avoid fast-math and nondeterministic reductions. For interval ops, always call `inflate()` (outward rounding via `torch.nextafter`).
- **API stability:** Don’t change public signatures without updating tests and DESIGN.md.
- **Tests first:** Each change ships with unit tests and, where relevant, micro-benchmarks.
- **Docs:** Update docstrings and this file when behavior changes.

---

## Agent Roster

### 1) Spec Agent
**Goal:** Keep `DESIGN.md` and interfaces synchronized with code.

- **Input:** Proposed changes, architectural notes, new operators.
- **Output:** Updated `DESIGN.md`, interface diffs, migration notes.
- **Checklist:**  
  - [ ] Capture new classes/methods.  
  - [ ] Document invariants & shapes.  
  - [ ] Add/adjust milestones.

**Prompt starter:**  
> “Given the following interface change, update DESIGN.md sections (Architecture, Algorithms, Public API). Generate concise diff-ready text and a migration checklist.”

---

### 2) IntervalOps Agent
**Goal:** Implement and verify outward-rounded primitives.

- **Input:** Operator spec (e.g., `mul`, `div`, `exp`, `sin`).
- **Output:** Functions in `interval_ops.py`, plus unit tests.
- **Acceptance:**  
  - [ ] Property tests vs. high-precision reference (random boxes).  
  - [ ] Edge cases (zeros, sign flips, domain restrictions) covered.  
  - [ ] Deterministic results across repeated runs.

**Prompt starter:**  
> “Implement `IntervalOps.mul(a: Interval, b: Interval) → Interval` and tests: random boxes (1000), compare against reference intervals inflated by 1 ULP.”

---

### 3) Expression Agent
**Goal:** Expression DAG and evaluators for point & interval modes.

- **Input:** Operator set and serialization format.
- **Output:** `expression.py` with DAG, CSE, `eval_point`, `eval_interval`.
- **Acceptance:**  
  - [ ] Supports core ops {+, −, ×, ÷, exp, log, sqrt, sin, cos}.  
  - [ ] Unit tests on named problems (Branin) match known values.  
  - [ ] Vectorized evaluation over B boxes.

**Prompt starter:**  
> “Implement a factorable Expression DAG with topological eval. Provide `eval_point(x: [n])` and `eval_interval(box: Box)`. Include tests on Branin nodes.”

---

### 4) Evaluator Agent
**Goal:** Wire `Expression` with `IntervalOps` and add gradient for point mode.

- **Input:** `Expression` API.
- **Output:** `evaluator.py` with `IntervalEvaluator`.
- **Acceptance:**  
  - [ ] Interval evaluation consistent with IntervalOps tests.  
  - [ ] Point evaluation differentiable (autograd) for local UB steps (no autograd inside interval routines).

**Prompt starter:**  
> “Create `IntervalEvaluator` with `interval_f(node)` and `point_f(x)`. Ensure float64 and device propagation.”

---

### 5) Contractor Agent (v1)
**Goal:** Implement HC4 contractor and a `ContractorStack`.

- **Input:** Constraints \(g\le0, h=0\); Expression DAG.
- **Output:** `contractor.py`.
- **Acceptance:**  
  - [ ] Shrinks boxes or certifies emptiness.  
  - [ ] Termination after ≤3 passes when no change.  
  - [ ] Tests on toy constraints and HS071-like forms.

**Prompt starter:**  
> “Implement HC4 forward/backward contraction for scalar constraints. Provide tests that reduce box width by ≥ X% on standard cases.”

---

### 6) Bounder Agent
**Goal:** Implement `IntervalBounder` (v0) and `McCormickBounder` (v1).

- **Input:** Evaluator and Expression.
- **Output:** `bounder.py`.
- **Acceptance (Interval):**  
  - [ ] LB = interval lower endpoint; UB = midpoint eval (optionally + few gradient steps).  
  - [ ] Consistent with evaluator tests.
- **Acceptance (McCormick v1):**  
  - [ ] Propagate convex/concave relaxations; return valid global LB.  
  - [ ] Unit tests on bilinear/exp-composition cases.

**Prompt starter:**  
> “Add `McCormickBounder.lower(node)` using recursive envelope rules for +, ×, and monotone compositions. Include tests on bilinear and exp-of-affine.”

---

### 7) Brancher & NodeStore Agent
**Goal:** Branching policy and frontier management.

- **Input:** Node definition, policies.
- **Output:** `brancher.py`, `nodestore.py`.
- **Acceptance:**  
  - [ ] Largest-width split; stable tie-breaking.  
  - [ ] Best-first pop by LB; deterministic ordering.  
  - [ ] Batch `pop_batch(k)` API with reproducible selection.

**Prompt starter:**  
> “Implement `LargestWidthBrancher` and a best-first `NodeStore` backed by a heap. Add tests for ordering and idempotent pushes.”

---

### 8) Scheduler Agent
**Goal:** Vectorized GPU batch processing.

- **Input:** Nodes, Evaluator, Contractor, Bounder, IncumbentManager.
- **Output:** `scheduler.py`.
- **Acceptance:**  
  - [ ] Builds `Lo, Hi ∈ ℝ^{B×n}`; runs interval eval; computes LB/UB; prunes; compacts.  
  - [ ] Deterministic compaction; returns survivors and best UB.  
  - [ ] Microbenchmarks show speedup vs. single-node loop.

**Prompt starter:**  
> “Implement `process_batch(nodes)` for interval evaluation and pruning. Ensure determinism by stable sorting on (LB, depth, idx) before compaction.”

---

### 9) Solver Agent
**Goal:** Glue everything into `GlobalSolver`.

- **Input:** All components; tolerances; limits.
- **Output:** `solver.py`, `minimize` API.
- **Acceptance:**  
  - [ ] Terminates with certified gap on Branin and Six-Hump.  
  - [ ] Honors `eps_f`, `eps_x`, `max_nodes`, `time_limit_s`.  
  - [ ] Returns result dict and (optional) certificate path.

**Prompt starter:**  
> “Create `GlobalSolver.solve()` with main loop: pop→contract→bound→prune→branch. Add stats (nodes, time, gap). Pass tests on starter pack.”

---

### 10) Bench Agent
**Goal:** Reproducible benchmarking.

- **Input:** Named problems; GKLS seeds.
- **Output:** `/bench/problems.py`, `/bench/run_bench.py`.
- **Acceptance:**  
  - [ ] CSV output: nodes, time, bestUB, minLB, gap.  
  - [ ] Deterministic runs produce identical CSV rows (given seed).

**Prompt starter:**  
> “Write `run_bench.py` to execute a suite (Branin, Six-Hump, Hartmann6) at two tolerances. Save results CSV with metadata.”

---

### 11) Docs Agent
**Goal:** Keep README/API docs updated.

- **Input:** Public API changes, new features.
- **Output:** README sections, examples, code snippets.
- **Acceptance:**  
  - [ ] Working example solving Branin on GPU.  
  - [ ] API signatures match code.

---

### 12) Verifier Agent
**Goal:** Cross-check soundness.

- **Input:** Random test boxes, reference intervals.
- **Output:** Property tests; “certificate hash” reproducibility test.
- **Acceptance:**  
  - [ ] Fuzz random intervals; check our result encloses reference.  
  - [ ] Certificate JSONL normalized & hashed equals across runs.

**Prompt starter:**  
> “Generate 500 random boxes and compare interval results with a reference implementation (with 1-ULP inflation). Report any counterexamples.”

---

## Workflow Templates

### PR Checklist (all agents)
- [ ] Unit tests added/updated and pass locally.
- [ ] Determinism test (`pytest -k determinism`) passes twice.
- [ ] Public docs updated (`README`, `DESIGN.md`, `AGENTS.md` if needed).
- [ ] Bench smoke test (`bench/run_bench.py --quick`) shows no regressions.

### Commit Message Style
```
[component]: short summary

- What changed
- Why (design intent)
- Tests & benchmarks
- Notes on determinism / rounding
```

---

## Example Tasks Backlog

- [ ] M1: Implement `IntervalOps.div` with zero-crossing handling + tests.
- [ ] M1: Expression DAG with ops {+, −, ×, ÷, exp, log, sin, cos, sqrt}.
- [ ] M1: IntervalEvaluator + IntervalBounder + LargestWidthBrancher.
- [ ] M2: Scheduler batching + deterministic compaction.
- [ ] M3: HC4 contractor + stack with 3-pass fixed point.
- [ ] M4: McCormickBounder for bilinear & exp-of-affine; unit tests.
- [ ] M5: CertificateLogger JSONL; final proof summary & hash.

---

## Ready-to-Run Example (Branin)

```python
# Pseudocode for constructing the Expression DAG for Branin and calling minimize()
domain = Box(
    lo=torch.tensor([-5.0, 0.0], dtype=torch.float64),
    hi=torch.tensor([10.0, 15.0], dtype=torch.float64),
)

f = Expression.from_ops(
    inputs=["x0","x1"],
    ops=[
      # ... node specifications describing Branin ...
    ]
)

res = minimize(f_expr=f, domain=domain, device="cuda", eps_f=1e-6, eps_x=1e-6)
print(res["f"], res["gap"])
```