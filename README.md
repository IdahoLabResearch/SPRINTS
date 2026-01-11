# GPU Based Interval Arithmetic
A deterministic global optimizer for factorable functions on a bounded box. It uses interval analysis and (optionally) McCormick relaxations within a branch–contract–bound framework. PyTorch is used for all numerics and tensor orchestration; the design is modular and GPU-friendly.

---

## Problem Statement

We solve
\[
\min_{x\in X} f(x)\quad\text{s.t.}\quad g_i(x)\le 0,\; h_j(x)=0,
\]
where \(X=\prod_{k=1}^n [\ell_k,u_k]\) is a bounded box. Functions are **factorable** (composition of a finite set of elemental operations). We aim to produce:
- A candidate solution \(x^\star\) and value \(f^\star\).
- A **rigorous certificate** that \(f^\star - f_{\text{global}} \le \varepsilon_f\) (and optionally diameter ≤ \(\varepsilon_x\)).

## Development setup

```bash
pip install -r requirements.txt
```

## Tests

```bash
pytest
```
