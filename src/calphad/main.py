"""Entry point for the interval Gibbs-energy optimizer."""

import argparse
import os
import sys
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import sympy as sp
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from optimizer.optimization_loop import optimize
from utilities.utils import (
    build_constraint_bundle,
    build_constraint_dependency_mask,
    propagate_constraint_boxes,
    sympy_constraint_hessian_lambdas,
    sympy_constraint_jacobian_lambdas,
    sympy_grad_lambdas,
    sympy_hessian_lambdas,
)
if __package__ in (None, ""):
    from calphad.tdb import CalphadGibbsProblem
else:
    from .tdb import CalphadGibbsProblem

DEFAULT_TDB_PATH = "CrFe_Jacob.tdb"

COMPONENTS = ["CR", "FE", "VA"]
PHASES = ["FCC_A1", "BCC_A2","SIGMA"]
X_TARGET = {"CR": 0.4}

T = 800.0
P = 1.0
N_TOTAL = 1.0

CONSTRAINT_EPS = 5e-11
# Phase rule constraints are redundant: the sub-problem decomposition
# explicitly fixes absent-phase amounts to 0 in the domain, which makes
# the product constraint n_i * n_j * n_k = 0 trivially satisfied.
PHASE_RULE_MODE = "off"
COMPOSITION_HULL_MODE = "binary_attainable"
OBJECTIVE_RELAXATION_MODE = "on"
OPTIMIZER_RULE = "points"
EPSILON = 1e-2
MAX_CONSTRAINT_VIOLATION = 5e-11
SPLIT_POINTS = 6
BOUND_METHOD = "mccormick"
MC_BACKEND = "compiled"
INITIAL_SPLIT_STRATEGY = "uniform"
SPLIT_STRATEGY = "uniform"
MAX_ITERATIONS = 5000

# GPU saturation targets — computed at runtime from hardware capabilities.
# Set to None here; _compute_gpu_targets() fills them in configure_runtime().
TARGET_BOXES_PER_ITER = 5_000
TARGET_INITIAL_BOXES = 40_000
TARGET_SAMPLE_POINTS = 4_000_000
NPOINTS_PER_BOX = 100


def _compute_gpu_targets() -> dict[str, int]:
    """Auto-tune batch sizes from GPU hardware properties.

    The key insight: each McCormick factor operates on (B × num_anchors)
    float64 elements.  To saturate GPU memory bandwidth the per-kernel
    payload should be at least ~1 MB.  Bigger GPUs (more SMs, more VRAM)
    can profitably process larger batches.

    The heuristic scales linearly with the number of streaming
    multiprocessors (SMs) and caps the batch so temporary McCormick
    buffers stay below ~25 % of VRAM.
    """
    if not torch.cuda.is_available():
        # CPU fallback — small batches, no launch overhead to amortize.
        return {
            "TARGET_BOXES_PER_ITER": 10_000,
            "TARGET_INITIAL_BOXES": 2_000,
            "TARGET_SAMPLE_POINTS": 200_000,
            "NPOINTS_PER_BOX": 100,
        }

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    num_sms = props.multi_processor_count          # e.g. 80 (A100), 80 (4080S), 108 (H100)
    # Prefer the modern PyTorch attribute, but stay tolerant of alternate names.
    vram_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))

    # Scale boxes linearly with SM count.
    # Baseline: 80 SMs → 100K boxes.  An A100-80GB (108 SMs) → ~135K.
    boxes = max(10_000, int(num_sms * 1250))

    # Cap so McCormick temporaries stay within ~25% of VRAM.
    # Per box: ~200 factors × 2 anchors × 5 value tensors × 8 bytes ≈ 16 KB.
    max_boxes_vram = int(vram_bytes * 0.25 / 16_000)
    boxes = min(boxes, max_boxes_vram)

    initial = max(2_000, boxes // 3)
    samples = max(200_000, boxes * 40)

    return {
        "TARGET_BOXES_PER_ITER": boxes,
        "TARGET_INITIAL_BOXES": initial,
        "TARGET_SAMPLE_POINTS": samples,
        "NPOINTS_PER_BOX": 100,
    }


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a simple boolean runtime flag from the environment."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def configure_runtime():
    """Apply the solver's runtime configuration in one entrypoint-owned place."""
    global TARGET_BOXES_PER_ITER, TARGET_INITIAL_BOXES, TARGET_SAMPLE_POINTS, NPOINTS_PER_BOX

    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    torch.set_printoptions(precision=16)
    if torch.cuda.is_available():
        torch.set_default_device("cuda:0")
        torch.backends.cudnn.benchmark = True

    # Auto-tune batch sizes from hardware.
    gpu_targets = _compute_gpu_targets()
    TARGET_BOXES_PER_ITER = gpu_targets["TARGET_BOXES_PER_ITER"]
    TARGET_INITIAL_BOXES = gpu_targets["TARGET_INITIAL_BOXES"]
    TARGET_SAMPLE_POINTS = gpu_targets["TARGET_SAMPLE_POINTS"]
    NPOINTS_PER_BOX = gpu_targets["NPOINTS_PER_BOX"]

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[runtime] device={device_name}  "
          f"target_boxes/iter={TARGET_BOXES_PER_ITER:,}  "
          f"target_initial={TARGET_INITIAL_BOXES:,}  "
          f"target_samples={TARGET_SAMPLE_POINTS:,}")


def _fresh_calphad_stats() -> dict[str, float | int | str | None]:
    """Create a fresh telemetry container for one CALPHAD optimization run."""
    return {
        "phase_rule_pruned": 0,
        "pairwise_pruned": 0,
        "composition_hull_pruned": 0,
        "objective_relaxation_improved": 0,
        "objective_relaxation_fathomed": 0,
        "lower_bound_backend": None,
    }


def _build_calphad_runtime_template(problem, sp_symbols):
    """Compile reduced CALPHAD metadata into runtime box evaluators."""
    runtime = {
        "phase_names": tuple(problem.phases),
        "composition_hull_mode": COMPOSITION_HULL_MODE,
        "objective_relaxation_mode": OBJECTIVE_RELAXATION_MODE,
        "stats": None,
    }
    hull_metadata = getattr(problem, "composition_hull_metadata", None)
    if hull_metadata is not None:
        target_component = hull_metadata.target_component
        phase_amount_fns = {
            phase: problem._compile_scalar_from_sympy(
                expr,
                sp_symbols,
                normalize=False,
            )
            for phase, expr in problem.reduced_phase_amount_exprs.items()
        }
        phase_component_fns = {
            phase: problem._compile_scalar_from_sympy(
                problem.reduced_phase_component_exprs[phase][target_component],
                sp_symbols,
                normalize=False,
            )
            for phase in hull_metadata.phase_names
        }
        runtime["composition_hull"] = {
            "phase_names": hull_metadata.phase_names,
            "target_component": target_component,
            "target_value": hull_metadata.target_value,
            "total_amount": hull_metadata.total_amount,
            "phase_amount_fns": phase_amount_fns,
            "phase_component_fns": phase_component_fns,
        }
    if OBJECTIVE_RELAXATION_MODE != "off":
        phase_amount_fns = {
            phase: problem._compile_scalar_from_sympy(
                expr,
                sp_symbols,
                normalize=False,
            )
            for phase, expr in problem.reduced_phase_amount_exprs.items()
        }
        phase_gibbs_fns = {
            phase: problem._compile_scalar_from_sympy(
                expr,
                sp_symbols,
            )
            for phase, expr in problem.reduced_phase_gibbs_exprs.items()
        }
        runtime["objective_relaxation"] = {
            "phase_names": tuple(problem.phases),
            "total_amount": float(N_TOTAL),
            "phase_amount_fns": phase_amount_fns,
            "phase_gibbs_fns": phase_gibbs_fns,
        }
    return runtime


@lru_cache(maxsize=8)
def _build_cached_problem_artifacts(
    resolved_tdb_path: str,
    components: tuple[str, ...],
    phases: tuple[str, ...],
    x_target_items: tuple[tuple[str, float], ...],
    temperature: float,
    pressure: float,
    n_total: float,
    constraint_eps: float,
    phase_rule_mode: str,
    composition_hull_mode: str,
):
    """Cache repeated symbolic setup work for identical thermodynamic problems."""
    problem = CalphadGibbsProblem(
        resolved_tdb_path,
        list(components),
        list(phases),
        dependent_component=None,
    )
    x_target = dict(x_target_items)
    sp_function, sp_symbols, symbol_order = problem.gibbs_energy_sympy_fixedTP(
        temperature,
        pressure,
        x_target,
        n_total,
        phase_rule_mode=phase_rule_mode,
        composition_hull_mode=composition_hull_mode,
        objective_relaxation_mode=OBJECTIVE_RELAXATION_MODE,
    )
    interval_cost = problem._compile_scalar_from_sympy(
        sp_function,
        sp_symbols,
        normalize=False,
    )
    constraints, constraint_exprs, constraint_map = build_constraint_bundle(
        problem,
        sp_symbols,
        constraint_eps,
    )
    _, grad_fn = sympy_grad_lambdas(sp_function, sp_symbols)
    _, hessian_fn = sympy_hessian_lambdas(sp_function, sp_symbols)
    _, constraint_jacobian_fn = sympy_constraint_jacobian_lambdas(
        constraint_exprs,
        sp_symbols,
    )
    _, constraint_hessian_fn = sympy_constraint_hessian_lambdas(
        constraint_exprs,
        sp_symbols,
    )
    return {
        "problem": problem,
        "interval_cost": interval_cost,
        "sp_function": sp_function,
        "sp_symbols": sp_symbols,
        "symbol_order": symbol_order,
        "constraints": constraints,
        "constraint_exprs": constraint_exprs,
        "constraint_map": constraint_map,
        "grad_fn": grad_fn,
        "hessian_fn": hessian_fn,
        "constraint_jacobian_fn": constraint_jacobian_fn,
        "constraint_hessian_fn": constraint_hessian_fn,
        "calphad_runtime_template": _build_calphad_runtime_template(problem, sp_symbols),
    }


def resolve_tdb_path(tdb_path: str) -> Path:
    """Resolve relative TDB paths from this file so runtime overrides stay flexible."""
    path = Path(tdb_path).expanduser()
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def build_problem_setup(
    tdb_path: str,
):
    """Build the CALPHAD problem, reduced objective, and optimizer metadata.

    This entrypoint freezes the thermodynamic state, eliminates solvable
    equality constraints symbolically, compiles the remaining objective and
    deferred constraints, and returns the pieces needed by the branch-and-bound
    optimizer.
    """
    artifacts = _build_cached_problem_artifacts(
        str(resolve_tdb_path(tdb_path)),
        tuple(COMPONENTS),
        tuple(PHASES),
        tuple(sorted((name, float(value)) for name, value in X_TARGET.items())),
        float(T),
        float(P),
        float(N_TOTAL),
        float(CONSTRAINT_EPS),
        PHASE_RULE_MODE,
        COMPOSITION_HULL_MODE,
    )
    problem = artifacts["problem"]
    sp_symbols = artifacts["sp_symbols"]
    constraints = artifacts["constraints"]
    constraint_exprs = artifacts["constraint_exprs"]
    constraint_map = artifacts["constraint_map"]
    constraints.pruning_backend = "mccormick_only"
    artifacts["grad_fn"].pruning_backend = "mccormick_only"
    runtime_template = artifacts.get("calphad_runtime_template")
    calphad_runtime = None
    if runtime_template is not None:
        calphad_runtime = {
            key: value
            for key, value in runtime_template.items()
            if key != "stats"
        }
        calphad_runtime["stats"] = _fresh_calphad_stats()
        constraints.calphad_runtime = calphad_runtime
        artifacts["interval_cost"].calphad_runtime = calphad_runtime
    _domain_device = torch.device(torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu")
    domain = IntervalTensor(
        torch.zeros(len(sp_symbols), dtype=torch.get_default_dtype(), device=_domain_device),
        torch.ones(len(sp_symbols), dtype=torch.get_default_dtype(), device=_domain_device),
    )
    for name in ("affine_a", "affine_b"):
        value = getattr(constraints, name, None)
        if value is None:
            continue
        setattr(
            constraints,
            name,
            value.to(device=domain.lower.device, dtype=domain.lower.dtype),
        )

    constraint_dependency_mask = build_constraint_dependency_mask(
        constraint_map,
        dim=len(sp_symbols),
        num_constraints=len(constraint_exprs),
        device=domain.lower.device,
    )
    tightened_lower, tightened_upper, feasible = propagate_constraint_boxes(
        domain.lower,
        domain.upper,
        constraints,
    )
    if not bool(feasible.all().item()):
        raise RuntimeError("Initial reduced CALPHAD domain is infeasible after tightening.")
    domain = IntervalTensor(tightened_lower, tightened_upper)

    return {
        "problem": problem,
        "domain": domain,
        "interval_cost": artifacts["interval_cost"],
        "sp_function": artifacts["sp_function"],
        "sp_symbols": artifacts["sp_symbols"],
        "symbol_order": artifacts["symbol_order"],
        "constraints": constraints,
        "constraint_exprs": constraint_exprs,
        "constraint_map": constraint_map,
        "grad_fn": artifacts["grad_fn"],
        "hessian_fn": artifacts["hessian_fn"],
        "constraint_jacobian_fn": artifacts["constraint_jacobian_fn"],
        "constraint_hessian_fn": artifacts["constraint_hessian_fn"],
        "constraint_dependency_mask": constraint_dependency_mask,
        "calphad_runtime": calphad_runtime,
    }


def parse_args():
    """Parse runtime configuration for the optimization entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tdb-path",
        default=os.environ.get("TDB_PATH", DEFAULT_TDB_PATH),
        help=(
            "Path to the TDB file. Accepts absolute or relative paths. "
            f"Defaults to {DEFAULT_TDB_PATH!r} or the TDB_PATH environment variable."
        ),
    )
    parser.add_argument(
        "--bound-method",
        choices=("mccormick", "interval"),
        default=os.environ.get("BOUND_METHOD", BOUND_METHOD),
        help=(
            "Lower-bound method used inside branch-and-bound. "
            "Choose 'mccormick' for McCormickTensor relaxations or "
            "'interval' for IntervalTensor lower bounds."
        ),
    )
    parser.add_argument(
        "--optimizer-rule",
        choices=("points", "newton"),
        default=os.environ.get("OPTIMIZER_RULE", OPTIMIZER_RULE),
        help="Local incumbent selection rule used inside branch-and-bound.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=float(os.environ.get("EPSILON", EPSILON)),
        help="Tolerance used by the combined GUB-or-width convergence rule.",
    )
    parser.add_argument(
        "--initial-split-strategy",
        choices=("golden", "uniform"),
        default=os.environ.get("INITIAL_SPLIT_STRATEGY", INITIAL_SPLIT_STRATEGY),
        help="Box splitting strategy used only for the initial/root split.",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("golden", "uniform"),
        default=os.environ.get("SPLIT_STRATEGY", SPLIT_STRATEGY),
        help="Box splitting strategy used after the initial/root split.",
    )
    parser.add_argument(
        "--catch-feasible",
        action="store_true",
        default=_env_flag("CATCH_FEASIBLE", False),
        help=(
            "Capture every feasible point found by the incumbent point sampler and "
            "return that list alongside the incumbent solution."
        ),
    )
    return parser.parse_args()


def _get_phase_var_indices(
    symbol_order: list[str], phases: list[str]
) -> dict[str, list[int]]:
    """Return per-phase lists of indices into the reduced decision vector.

    Variable names follow the convention ``n(PHASE)`` for phase amounts and
    ``PHASE...SPECIES`` for site fractions (after pycalphad sanitization), so
    the phase name always appears as a substring.  Every index is assigned to
    the first matching phase.
    """
    phase_var_indices: dict[str, list[int]] = {ph: [] for ph in phases}
    for i, name in enumerate(symbol_order):
        for ph in phases:
            if ph in name:
                phase_var_indices[ph].append(i)
                break
    return phase_var_indices


def _get_phase_amount_indices(
    symbol_order: list[str],
    phases: list[str],
    phase_var_indices: dict[str, list[int]],
) -> dict[str, int | None]:
    """Return the decision-vector index of n(PHASE), or None if eliminated.

    The total-amount constraint ``sum(n_k) = N`` allows one phase amount to be
    expressed as a function of the others and eliminated from the free variable
    vector.  When that happens there is no direct index to pin.
    """
    result: dict[str, int | None] = {}
    for ph in phases:
        found = None
        for idx in phase_var_indices.get(ph, []):
            if symbol_order[idx] == f"n({ph})":
                found = idx
                break
        result[ph] = found
    return result


def _substitute_absent_phases(
    sp_function,
    sp_symbols,
    symbol_order,
    present_phases,
    absent_phases,
    phase_var_indices,
    phase_amount_indices,
):
    """Build a substitution dict and reduce the symbolic expression for a sub-problem.

    Absent-phase variables are set to 0 (both phase amounts and site fractions).
    For single-phase sub-problems the present phase amount is set to 1
    (since N_TOTAL = 1 and all other phases are absent).

    Returns
    -------
    reduced_expr : sp.Expr
        The Gibbs expression with substitutions applied (NOT simplified).
    reduced_symbols : list[sp.Symbol]
        The surviving free symbols, preserving the original order.
    reduced_to_full : list[int]
        ``reduced_to_full[i]`` is the index in the full symbol vector of the
        *i*-th reduced symbol.
    fixed_values : dict[int, float]
        ``fixed_values[full_idx]`` = constant value for each eliminated variable.
    sub_dict : dict[sp.Symbol, sp.Expr]
        The raw substitution dict (for reuse on constraint expressions).
    """
    sub_dict = {}
    fixed_values = {}

    # Absent phases: all variables -> 0
    for ph in absent_phases:
        for idx in phase_var_indices.get(ph, []):
            sym = sp_symbols[idx]
            sub_dict[sym] = sp.Integer(0)
            fixed_values[idx] = 0.0

    # Single-phase: present amount -> 1
    if len(present_phases) == 1:
        ph = present_phases[0]
        idx = phase_amount_indices.get(ph)
        if idx is not None:
            sym = sp_symbols[idx]
            sub_dict[sym] = sp.Integer(1)
            fixed_values[idx] = 1.0

    # Multi-phase amount elimination: if exactly 2 present phases have free
    # amount variables, the total-amount constraint (sum n_k = 1, with absent
    # phases at 0) means n_second = 1 - n_first.  This is a safe linear
    # substitution (no division by a variable) that removes one dimension.
    if len(present_phases) >= 2:
        present_amount_idxs = [
            (ph, phase_amount_indices[ph])
            for ph in present_phases
            if phase_amount_indices.get(ph) is not None
            and phase_amount_indices[ph] not in fixed_values
        ]
        if len(present_amount_idxs) == 2:
            # Eliminate the second amount as 1 - first.
            keep_ph, keep_idx = present_amount_idxs[0]
            elim_ph, elim_idx = present_amount_idxs[1]
            keep_sym = sp_symbols[keep_idx]
            elim_sym = sp_symbols[elim_idx]
            sub_dict[elim_sym] = sp.Integer(1) - keep_sym
            # Record as a derived value: elim_idx is computed as 1 - value at keep_idx.
            fixed_values[elim_idx] = ("derived", keep_idx)

    # Apply substitution — do NOT call .simplify() (it is slow and unnecessary).
    reduced_expr = sp_function.subs(sub_dict)

    # Build reduced symbol list preserving original order.
    fixed_indices = set(fixed_values.keys())
    reduced_symbols = []
    reduced_to_full = []
    for i, sym in enumerate(sp_symbols):
        if i not in fixed_indices:
            reduced_symbols.append(sym)
            reduced_to_full.append(i)

    return reduced_expr, reduced_symbols, reduced_to_full, fixed_values, sub_dict


def _reconstruct_full_point(
    reduced_point,
    reduced_to_full,
    fixed_values,
    full_dim,
    device=None,
    dtype=None,
):
    """Map a reduced-dimension solution point back to the full decision vector.

    Parameters
    ----------
    reduced_point : torch.Tensor
        1-D tensor of shape ``(reduced_dim,)``.
    reduced_to_full : list[int]
        Mapping from reduced dimension index to full dimension index.
    fixed_values : dict[int, float]
        Constant values for each eliminated dimension.
    full_dim : int
        Number of variables in the full (unreduced) problem.
    """
    if device is None:
        device = reduced_point.device
    if dtype is None:
        dtype = reduced_point.dtype
    full = torch.zeros(full_dim, device=device, dtype=dtype)
    for r_idx, f_idx in enumerate(reduced_to_full):
        full[f_idx] = reduced_point[r_idx]
    # Two passes: first set constants, then compute derived values (which
    # depend on the already-placed reduced variables).
    for f_idx, val in fixed_values.items():
        if isinstance(val, (int, float)):
            full[f_idx] = val
    for f_idx, val in fixed_values.items():
        if isinstance(val, tuple) and val[0] == "derived":
            # val = ("derived", source_full_idx) → value = 1 - full[source]
            full[f_idx] = 1.0 - full[val[1]]
        elif isinstance(val, tuple) and val[0] == "mb_derived":
            # val = ("mb_derived", sol_fn, remaining_full_indices)
            _, sol_fn, remaining_indices = val
            args = [full[i] for i in remaining_indices]
            full[f_idx] = sol_fn(*args)
    return full


def _get_phase_composition_indices(
    reduced_symbol_names: list[str],
    phase: str,
) -> list[int]:
    """Return reduced-dimension indices of site-fraction variables for a phase.

    For single-sublattice phases (FCC, BCC), returns one index.
    For multi-sublattice phases (SIGMA), returns multiple indices.
    """
    return [
        i for i, name in enumerate(reduced_symbol_names)
        if phase in name and not name.startswith("n(") and not name.startswith("n_")
    ]


def _build_pairwise_split_domains(
    sub_domain: "IntervalTensor",
    reduced_symbol_names: list[str],
    present_phases: list[str],
    target: float,
    dtype,
    device,
) -> list["IntervalTensor"] | None:
    """Split a two-phase domain into two cases based on the pairwise constraint.

    The pairwise structure constraint forces the two phases' compositions to
    be on opposite sides of the target value.  This function creates two
    restricted domains — one where phase1 is CR-rich and phase2 is CR-poor,
    and one where it's reversed — each with tighter bounds.

    Returns None if the split isn't applicable (e.g., single-phase, or
    can't identify composition variables).
    """
    if len(present_phases) != 2:
        return None

    phase1, phase2 = present_phases
    comp_idx_1 = _get_phase_composition_indices(reduced_symbol_names, phase1)
    comp_idx_2 = _get_phase_composition_indices(reduced_symbol_names, phase2)

    # Only split when BOTH phases have exactly one composition variable.
    # Multi-sublattice phases (SIGMA) have 3 site fractions — we can't
    # bound the weighted composition sum via a single box bound.
    if len(comp_idx_1) != 1 or len(comp_idx_2) != 1:
        return None

    domains = []
    for high_phase_idxs, low_phase_idxs in [(comp_idx_1, comp_idx_2), (comp_idx_2, comp_idx_1)]:
        lo = sub_domain.lower.clone()
        hi = sub_domain.upper.clone()

        # For the "high" phase (composition >= target):
        # If single site fraction, set lower bound to target.
        # If multiple (SIGMA), we can't directly bound the weighted sum,
        # but we know the MINIMUM composition is achieved when all site
        # fractions are at their lower bounds.  So this is informational
        # only for single-variable compositions.
        if len(high_phase_idxs) == 1:
            idx = high_phase_idxs[0]
            lo[idx] = max(float(lo[idx]), target)

        # For the "low" phase (composition <= target):
        if len(low_phase_idxs) == 1:
            idx = low_phase_idxs[0]
            hi[idx] = min(float(hi[idx]), target)

        # Check the domain is non-empty.
        if (lo <= hi + 1e-12).all():
            domains.append(IntervalTensor(lo, hi))

    return domains if domains else None


def _extract_bilinear_terms(
    constraint_exprs,
    constraint_source_names,
    reduced_symbols,
    target_value: float = 0.4,
    tol: float = 5e-11,
):
    """Extract bilinear product metadata from mass-balance constraint expressions.

    For a mass-balance constraint of the form
    ``sum_k coeff_k * x_{i_k} * x_{j_k} = target`` (expressed as two
    inequalities with tolerance), identify each bilinear term and return
    metadata for hyperbolic constraint propagation.

    Returns a list of ``(idx_a, idx_b, coeff, rhs_lo, rhs_hi)`` tuples where
    each bilinear product ``coeff * x[idx_a] * x[idx_b]`` is constrained to
    lie in ``[rhs_lo, rhs_hi]`` via the mass-balance equality.
    """
    # Find mass-balance constraint pairs (c_expr <= 0 and -c_expr <= 0).
    mb_indices = [
        i for i, name in enumerate(constraint_source_names)
        if "mass_balance" in name
    ]
    if len(mb_indices) < 2:
        return []

    # Use the first mass-balance expression: sum_k a_k*x_i*x_j - target - tol <= 0
    # The positive version gives the equality form.
    expr = constraint_exprs[mb_indices[0]]
    sym_set = {s: i for i, s in enumerate(reduced_symbols)}

    # Decompose into bilinear terms.  Each term in the sum is either:
    # - coeff * sym_a * sym_b  (bilinear product)
    # - coeff * sym_a          (linear term)
    # - constant               (the -target part)
    bilinear_terms = []
    for term in sp.Add.make_args(expr):
        # Look for products of exactly two symbols.
        free = term.free_symbols
        if len(free) != 2:
            continue
        syms = list(free)
        if syms[0] not in sym_set or syms[1] not in sym_set:
            continue
        # Extract the coefficient: term / (sym_a * sym_b).
        product = syms[0] * syms[1]
        coeff_expr = sp.simplify(term / product)
        if not coeff_expr.free_symbols:
            coeff = float(coeff_expr)
            if coeff <= 0:
                continue  # Only positive bilinear terms (n_k * y_k > 0 in CALPHAD)
            idx_a = sym_set[syms[0]]
            idx_b = sym_set[syms[1]]
            # Each bilinear term's contribution is in [0, coeff*1*1] for
            # non-negative variables.  The full constraint says the SUM
            # equals target (within tolerance), so each term is in
            # [0, target + tol] as a conservative bound.
            rhs_lo = 0.0
            rhs_hi = target_value + tol
            bilinear_terms.append((idx_a, idx_b, coeff, rhs_lo, rhs_hi))

    return bilinear_terms


def _build_sub_calphad_runtime(problem, sp_symbols, sub_dict, present_phases, absent_phases):
    """Build a per-sub-problem calphad_runtime dict with reduced-dimension evaluators.

    For absent phases, phase_amount and phase_gibbs evaluators return trivial
    constants (0 for amounts, 0 for Gibbs — the product n_k * G_k is 0 anyway).
    For present phases, the symbolic expressions are substituted via ``sub_dict``
    and compiled against the reduced ``sp_symbols``.

    The structure mirrors ``_build_calphad_runtime_template`` exactly.
    """
    runtime = {
        "phase_names": tuple(problem.phases),
        "composition_hull_mode": COMPOSITION_HULL_MODE,
        "objective_relaxation_mode": OBJECTIVE_RELAXATION_MODE,
        "stats": None,
    }

    def _make_constant_fn(value):
        """Return a callable that ignores its input and returns a constant.

        The runtime functions are called with ``x`` as a tuple of
        ``IntervalTensor`` or plain ``torch.Tensor`` objects (one per variable),
        following the ``_compile_scalar_from_sympy`` calling convention.
        """
        _val = float(value)
        def _fn(x):
            first = x[0]
            if isinstance(first, IntervalTensor):
                t = torch.full_like(first.lower, _val)
                return IntervalTensor(t, t)
            if isinstance(first, torch.Tensor):
                return torch.full_like(first, _val)
            return torch.tensor(_val)
        return _fn

    def _compile_sub_expr(expr):
        """Substitute and compile an expression against the reduced symbols."""
        sub_expr = expr.subs(sub_dict)
        return problem._compile_scalar_from_sympy(sub_expr, sp_symbols, normalize=False)

    # --- Composition hull ---
    hull_metadata = getattr(problem, "composition_hull_metadata", None)
    if hull_metadata is not None:
        target_component = hull_metadata.target_component
        phase_amount_fns = {}
        phase_component_fns = {}
        for phase in problem.phases:
            if phase in absent_phases:
                phase_amount_fns[phase] = _make_constant_fn(0.0)
            else:
                phase_amount_fns[phase] = _compile_sub_expr(
                    problem.reduced_phase_amount_exprs[phase]
                )
        for phase in hull_metadata.phase_names:
            if phase in absent_phases:
                phase_component_fns[phase] = _make_constant_fn(0.0)
            else:
                phase_component_fns[phase] = _compile_sub_expr(
                    problem.reduced_phase_component_exprs[phase][target_component]
                )
        runtime["composition_hull"] = {
            "phase_names": hull_metadata.phase_names,
            "target_component": target_component,
            "target_value": hull_metadata.target_value,
            "total_amount": hull_metadata.total_amount,
            "phase_amount_fns": phase_amount_fns,
            "phase_component_fns": phase_component_fns,
        }

    # --- Objective relaxation ---
    if OBJECTIVE_RELAXATION_MODE != "off":
        phase_amount_fns_relax = {}
        phase_gibbs_fns_relax = {}
        for phase in problem.phases:
            if phase in absent_phases:
                phase_amount_fns_relax[phase] = _make_constant_fn(0.0)
                phase_gibbs_fns_relax[phase] = _make_constant_fn(0.0)
            else:
                phase_amount_fns_relax[phase] = _compile_sub_expr(
                    problem.reduced_phase_amount_exprs[phase]
                )
                sub_gibbs = problem.reduced_phase_gibbs_exprs[phase].subs(sub_dict)
                phase_gibbs_fns_relax[phase] = problem._compile_scalar_from_sympy(
                    sub_gibbs, sp_symbols,
                )
        runtime["objective_relaxation"] = {
            "phase_names": tuple(problem.phases),
            "total_amount": float(N_TOTAL),
            "phase_amount_fns": phase_amount_fns_relax,
            "phase_gibbs_fns": phase_gibbs_fns_relax,
        }

    return runtime


def _build_sub_artifacts(
    problem,
    reduced_expr,
    reduced_symbols,
    constraint_exprs,
    constraint_map,
    constraints,
    sub_dict,
    present_phases,
    absent_phases,
    device,
    dtype,
):
    """Compile ALL per-sub-problem artifacts for the reduced-dimension problem.

    Returns a dict containing: interval_cost, grad_fn, hessian_fn,
    constraint_jacobian_fn, constraint_hessian_fn, constraint_map,
    constraint_dependency_mask, constraints, calphad_runtime,
    sp_function, sp_symbols.
    """
    # Compile reduced objective.
    interval_cost = problem._compile_scalar_from_sympy(
        reduced_expr, reduced_symbols, normalize=False,
    )

    # Gradient and Hessian of the reduced objective.
    _, grad_fn = sympy_grad_lambdas(reduced_expr, reduced_symbols)
    _, hessian_fn = sympy_hessian_lambdas(reduced_expr, reduced_symbols)

    # Constraint Jacobian and Hessian (against the reduced constraint exprs).
    if constraint_exprs:
        _, constraint_jacobian_fn = sympy_constraint_jacobian_lambdas(
            constraint_exprs, reduced_symbols,
        )
        _, constraint_hessian_fn = sympy_constraint_hessian_lambdas(
            constraint_exprs, reduced_symbols,
        )
    else:
        # No constraints — provide trivial callables.
        def constraint_jacobian_fn(*x):
            return None
        def constraint_hessian_fn(*x):
            return None

    # Constraint dependency mask in reduced dimensions.
    constraint_dependency_mask = build_constraint_dependency_mask(
        constraint_map,
        dim=len(reduced_symbols),
        num_constraints=len(constraint_exprs),
        device=device,
    )

    # Calphad runtime for the reduced sub-problem.
    calphad_runtime = _build_sub_calphad_runtime(
        problem, reduced_symbols, sub_dict, present_phases, absent_phases,
    )
    calphad_runtime["stats"] = _fresh_calphad_stats()

    # Wire calphad_runtime into constraints and interval_cost.
    constraints.calphad_runtime = calphad_runtime
    interval_cost.calphad_runtime = calphad_runtime

    # Set pruning backends.
    constraints.pruning_backend = "mccormick_only"
    grad_fn.pruning_backend = "mccormick_only"

    return {
        "sp_function": reduced_expr,
        "sp_symbols": reduced_symbols,
        "interval_cost": interval_cost,
        "grad_fn": grad_fn,
        "hessian_fn": hessian_fn,
        "constraint_jacobian_fn": constraint_jacobian_fn,
        "constraint_hessian_fn": constraint_hessian_fn,
        "constraint_map": constraint_map,
        "constraint_dependency_mask": constraint_dependency_mask,
        "constraints": constraints,
        "calphad_runtime": calphad_runtime,
    }


def _build_subdomain_with_absent_phases(
    domain: IntervalTensor,
    present_phases: list[str],
    absent_phases: list[str],
    phase_var_indices: dict[str, list[int]],
    phase_amount_indices: dict[str, int | None],
) -> IntervalTensor:
    """Return a copy of ``domain`` with all absent-phase variables fixed to 0.

    Additionally, for single-phase sub-problems the present phase amount is
    fixed to 1 (since N_TOTAL = 1 and all other phases are absent).  This
    lets the constraint propagation immediately tighten the site fractions via
    the mass-balance constraint, often reducing the problem to a single point.

    The Gibbs objective is ``G = sum_k n_k * G_k(y_k)``.  When ``n_k = 0``
    the ``y_k`` site fractions are irrelevant — pinning them to 0 removes
    those dimensions from the B&B search without affecting correctness.
    """
    lo = domain.lower.clone()
    hi = domain.upper.clone()
    for ph in absent_phases:
        for idx in phase_var_indices.get(ph, []):
            lo[idx] = 0.0
            hi[idx] = 0.0
    # Single-phase: with N_TOTAL = 1 and all other phases absent, the present
    # phase holds all the material, so n_present = 1.
    if len(present_phases) == 1:
        ph = present_phases[0]
        idx = phase_amount_indices.get(ph)
        if idx is not None:
            lo[idx] = 1.0
            hi[idx] = 1.0
    return IntervalTensor(lo, hi)


def _build_subproblem_constraints(
    base_constraints,
    present_phases: list[str],
    absent_phases: list[str],
    phase_amount_indices: dict[str, int | None],
    n_vars: int,
    device: torch.device,
    dtype: torch.dtype,
):
    """Return a constraint bundle patched for this specific sub-problem.

    For two-phase sub-problems where an absent phase amount was symbolically
    eliminated (e.g. n_SIGMA = 1 - n_FCC - n_BCC is not a free variable),
    pinning the absent phase's site fractions to 0 does not by itself enforce
    n_absent = 0.  This function adds the linear constraint

        sum(n_k  for k in present_phases) >= 1

    in the form  ``-sum(n_k) + 1 <= 0``, both to the affine propagation
    matrices (so constraint propagation tightens the domain immediately) and
    to the constraint callable (so feasibility checks are correct).

    For all other sub-problems the base bundle is returned unchanged.
    """
    # Collect free-variable indices for present phase amounts.
    present_amount_idxs: list[int] = [
        idx
        for ph in present_phases
        if (idx := phase_amount_indices.get(ph)) is not None
    ]

    # The extra constraint is only needed when at least one absent phase has
    # no free amount variable (it was eliminated) AND we have present amounts
    # that we can constrain.
    needs_extra = (
        present_amount_idxs
        and any(phase_amount_indices.get(ph) is None for ph in absent_phases)
    )
    if not needs_extra:
        return base_constraints

    # --- Affine patch ---
    # Constraint row: a[k] = -1 for each present amount index, b = 1
    # Interpretation: -sum(n_k) + 1 <= 0  →  sum(n_k) >= 1
    new_row = torch.zeros(1, n_vars, dtype=dtype, device=device)
    for idx in present_amount_idxs:
        new_row[0, idx] = -1.0
    new_bias = torch.ones(1, dtype=dtype, device=device)

    # --- Callable wrapper ---
    # x shape: (n_vars, n_points) in point-eval contexts; (n_vars,) for single points.
    _base = base_constraints
    _idxs = present_amount_idxs

    def _augmented_constraints(x):
        base_val = _base(x)
        # extra = 1 - sum(x[k]) for k in present amount indices
        extra_val = torch.ones(1, dtype=x.dtype, device=x.device)
        for k in _idxs:
            xk = x[k]
            extra_val = extra_val - (xk.reshape(1) if x.ndim == 1 else xk.unsqueeze(0))
        if x.ndim > 1:
            extra_val = extra_val.reshape(1, -1)
        return torch.cat([base_val, extra_val], dim=0)

    # Copy all attributes used by the optimizer from the base bundle.
    # constraint_callables carries the compiled per-constraint McCormick programs —
    # the extra affine row added here is linear and doesn't need one.
    for attr in (
        "constraint_exprs",
        "constraint_symbols",
        "constraint_source_names",
        "phase_rule_rows",
        "pairwise_rows",
        "other_constraint_rows",
        "raw_eval",
        "pruning_backend",
        "constraint_callables",
    ):
        val = getattr(base_constraints, attr, None)
        if val is not None:
            setattr(_augmented_constraints, attr, val)

    old_a = getattr(base_constraints, "affine_a", None)
    old_b = getattr(base_constraints, "affine_b", None)
    if old_a is not None and old_b is not None:
        _augmented_constraints.affine_a = torch.cat(
            [old_a.to(device=device, dtype=dtype), new_row], dim=0
        )
        _augmented_constraints.affine_b = torch.cat(
            [old_b.to(device=device, dtype=dtype), new_bias], dim=0
        )

    return _augmented_constraints


def _adaptive_params(free_dims: int) -> dict:
    """Compute per-sub-problem B&B parameters that saturate the GPU.

    The goal: every iteration should push at least ``TARGET_BOXES_PER_ITER``
    boxes through the McCormick / lower-bound pipeline.  With ``f`` free
    dimensions and ``s`` split points, each selected box produces
    ``(s+1)^f`` children.  We scale ``top_k``, ``initial_split_points``,
    and ``npoints`` so that low-dimensional problems still fill the GPU.
    """
    f = max(free_dims, 1)
    s = SPLIT_POINTS

    # Reduce the number of split dimensions so that children_per_box stays
    # within the target.  With high split_points (e.g. 12) and many free
    # dims (e.g. 5), splitting all dims produces (13^5 = 371K) children —
    # far too many.  Instead, split only enough dims to fill the target.
    # target ≈ top_k_min * (s+1)^split_dims  →  split_dims ≈ log(target/top_k_min) / log(s+1)
    _min_top_k = 50
    max_children = TARGET_BOXES_PER_ITER // _min_top_k
    split_dims = f
    while split_dims > 1 and (s + 1) ** split_dims > max_children:
        split_dims -= 1

    children_per_box = (s + 1) ** split_dims
    top_k = max(_min_top_k, TARGET_BOXES_PER_ITER // children_per_box)

    # initial_split_points: create ≈ TARGET_INITIAL_BOXES on the root split.
    # (isp+1)^f ≈ target  →  isp ≈ target^(1/f) - 1
    isp = max(1, round(TARGET_INITIAL_BOXES ** (1.0 / f)) - 1)

    # npoints: scale so that top_k * npoints ≈ TARGET_SAMPLE_POINTS
    npoints = max(1, TARGET_SAMPLE_POINTS // max(top_k, 1))
    # Per-box floor (sparse problems need enough samples) and ceiling
    # (avoid excessive per-box sampling when frontier is large).
    npoints = max(npoints, NPOINTS_PER_BOX)
    npoints = min(npoints, 5000)

    return {
        "top_k_boxes": top_k,
        "initial_split_points": isp,
        "npoints": npoints,
        "split_points": s,
        "split_dimensions": split_dims,
    }


def _run_optimize(setup, args, domain, initial_gub=float("inf"), constraints_override=None, artifacts_override=None, initial_incumbent=None):
    """Run one optimize() call with the given domain and return the result.

    ``constraints_override`` allows per-sub-problem constraint bundles (e.g.,
    augmented with the ``sum(n_k) >= 1`` row for two-phase sub-problems where
    one phase amount was eliminated from the free variable vector).

    ``artifacts_override``, when provided, supplies per-sub-problem compiled
    artifacts (interval_cost, grad_fn, hessian_fn, etc.) that operate on the
    reduced-dimension symbol vector.  This is the primary mechanism for the
    per-sub-problem symbolic substitution path.

    ``split_dimensions`` is set to the number of free (non-fixed) variables in
    the domain so that ``split_boxes_multidim`` never branches on zero-width
    dimensions (which would produce duplicate boxes and balloon the frontier).
    """
    src = artifacts_override if artifacts_override is not None else setup
    constraints = constraints_override if constraints_override is not None else src.get("constraints", setup["constraints"])
    # When artifacts_override is provided, prefer its constraints.
    if artifacts_override is not None and constraints_override is None:
        constraints = artifacts_override.get("constraints", setup["constraints"])
    # Count dimensions where the sub-domain has strictly positive width.
    # Fixed variables (lower == upper) contribute zero width and must not be
    # selected by topk; using the active count prevents exponential box bloat.
    free_dim_count = int((domain.upper - domain.lower).gt(0).sum().item())
    active_split_dims = max(1, free_dim_count)
    params = _adaptive_params(free_dim_count)
    return optimize(
        X=domain,
        sp_symbols=src.get("sp_symbols", setup["sp_symbols"]),
        sp_function=src.get("sp_function", setup["sp_function"]),
        interval_cost=src.get("interval_cost", setup["interval_cost"]),
        constraints=constraints,
        constraint_map=src.get("constraint_map", setup["constraint_map"]),
        grad_fn=src.get("grad_fn", setup["grad_fn"]),
        hessian_fn=src.get("hessian_fn", setup["hessian_fn"]),
        constraint_jacobian_fn=src.get("constraint_jacobian_fn", setup["constraint_jacobian_fn"]),
        constraint_hessian_fn=src.get("constraint_hessian_fn", setup["constraint_hessian_fn"]),
        constraint_dependency_mask=src.get("constraint_dependency_mask", setup["constraint_dependency_mask"]),
        optimizer_rule=args.optimizer_rule,
        epsilon=args.epsilon,
        max_constraint_violation=MAX_CONSTRAINT_VIOLATION,
        split_dimensions=params["split_dimensions"],
        split_points=params["split_points"],
        initial_split_points=params["initial_split_points"],
        initial_split_strategy=args.initial_split_strategy,
        split_strategy=args.split_strategy,
        top_k_boxes=params["top_k_boxes"],
        npoints=params["npoints"],
        bound_method=args.bound_method,
        mc_backend=MC_BACKEND,
        catch_feasible=args.catch_feasible,
        return_lower_bound=True,
        max_iterations=MAX_ITERATIONS,
        initial_gub=initial_gub,
        initial_incumbent=initial_incumbent,
    )


def main():
    """Execute the configured optimization run and print the final solution.

    The Gibbs phase rule for a binary at fixed T, P allows at most 2 phases to
    coexist.  The problem is therefore decomposed into 6 sub-problems that
    together tile the full feasible region:

      Single-phase (3): each sub-problem has exactly one phase present.  All
        variables of the other two phases are fixed to 0, giving the smallest
        possible search space (~2 free variables for FCC/BCC, a few more for
        SIGMA).  These are solved first to get a tight global upper bound (GUB)
        quickly.

      Two-phase (3): each sub-problem has exactly one phase absent.  Its phase
        amount AND all its site-fraction variables are fixed to 0, reducing the
        effective dimension relative to the unconstrained problem.

    Sub-problems are solved sequentially; the best incumbent GUB is shared so
    that later sub-problems benefit from aggressive early pruning.
    """
    configure_runtime()
    args = parse_args()
    total_start = time.perf_counter()
    setup_start = time.perf_counter()
    setup = build_problem_setup(args.tdb_path)
    setup_elapsed = time.perf_counter() - setup_start

    symbol_order = setup["symbol_order"]
    phase_var_indices = _get_phase_var_indices(symbol_order, PHASES)
    phase_amount_indices = _get_phase_amount_indices(symbol_order, PHASES, phase_var_indices)
    for ph, idxs in phase_var_indices.items():
        names = [symbol_order[i] for i in idxs]
        print(f"[phase vars] {ph}: {names}")
    for ph, idx in phase_amount_indices.items():
        status = f"index {idx}" if idx is not None else "eliminated"
        print(f"[phase amount] n({ph}): {status}")

    # Build the ordered sub-problem schedule using the Gibbs phase rule.
    # For a binary system at fixed T, P: at most C = len(non-VA components) phases
    # can coexist.  Sub-problems are enumerated from smallest to largest (fewest
    # present phases first) so that single-phase runs — the cheapest — produce a
    # tight GUB before the more expensive multi-phase searches begin.
    n_components = len([c for c in COMPONENTS if c != "VA"])
    max_coexisting = min(n_components, len(PHASES))
    all_subproblems: list[tuple[list[str], list[str]]] = []
    for n_present in range(1, max_coexisting + 1):
        for present_combo in combinations(PHASES, n_present):
            present_phases = list(present_combo)
            absent_phases = [ph for ph in PHASES if ph not in present_combo]
            all_subproblems.append((present_phases, absent_phases))
    num_subproblems = len(all_subproblems)

    device = setup["domain"].lower.device
    dtype = setup["domain"].lower.dtype
    best_result = None
    best_value = float("inf")
    best_feasible_points: list = []
    running_gub = float("inf")

    # Print the shared Gibbs energy objective once — it is the same symbolic
    # expression for all sub-problems (the domain and constraints vary, not G).
    print("\n" + "=" * 70)
    print("GIBBS ENERGY OBJECTIVE (shared across all sub-problems):")
    print("  symbols:", symbol_order)
    print("  G =", setup["sp_function"])
    print("=" * 70 + "\n")

    full_dim = len(symbol_order)
    sp_symbols_full = setup["sp_symbols"]
    sp_function_full = setup["sp_function"]
    problem = setup["problem"]

    optimize_start = time.perf_counter()
    for sp_idx, (present_phases, absent_phases) in enumerate(all_subproblems):
        label = "+".join(present_phases)

        # 1. Symbolic substitution: reduce the expression and symbols.
        reduced_expr, reduced_symbols, reduced_to_full, fixed_values, sub_dict = (
            _substitute_absent_phases(
                sp_function_full, sp_symbols_full, symbol_order,
                present_phases, absent_phases,
                phase_var_indices, phase_amount_indices,
            )
        )
        reduced_dim = len(reduced_symbols)
        reduced_symbol_names = [str(s) for s in reduced_symbols]
        eliminated = full_dim - reduced_dim
        params = _adaptive_params(reduced_dim)
        children_per_box = (params["split_points"] + 1) ** params["split_dimensions"]
        print(
            f"[sub-problem {sp_idx+1}/{num_subproblems}] "
            f"phases={label}  reduced_dim={reduced_dim}  eliminated={eliminated}  "
            f"split_dims={params['split_dimensions']}  "
            f"top_k={params['top_k_boxes']}  "
            f"isp={params['initial_split_points']}  "
            f"npoints={params['npoints']}  "
            f"children/box={children_per_box}"
        )

        # 2. Build reduced constraint bundle with substitution.
        sub_constraints, sub_constraint_exprs, sub_constraint_map = (
            build_constraint_bundle(
                problem, reduced_symbols, CONSTRAINT_EPS,
                substitution_dict=sub_dict,
            )
        )

        # 3. Handle the extra affine row for two-phase sub-problems where an
        #    absent phase amount was symbolically eliminated.
        #    Skip if we already eliminated a present-phase amount via the
        #    n_second = 1 - n_first substitution (the sum constraint is then
        #    automatically satisfied).
        _has_derived_amount = any(
            isinstance(v, tuple) and v[0] == "derived" for v in fixed_values.values()
        )
        present_amount_idxs_full = [
            idx for ph in present_phases
            if (idx := phase_amount_indices.get(ph)) is not None
        ]
        needs_extra_row = (
            not _has_derived_amount
            and present_amount_idxs_full
            and any(phase_amount_indices.get(ph) is None for ph in absent_phases)
        )
        if needs_extra_row:
            # Map full-dimension present-amount indices to reduced-dimension indices.
            full_to_reduced = {f_idx: r_idx for r_idx, f_idx in enumerate(reduced_to_full)}
            present_amount_idxs_reduced = [
                full_to_reduced[f_idx]
                for f_idx in present_amount_idxs_full
                if f_idx in full_to_reduced
            ]
            if present_amount_idxs_reduced:
                new_row = torch.zeros(1, reduced_dim, dtype=dtype, device=device)
                for r_idx in present_amount_idxs_reduced:
                    new_row[0, r_idx] = -1.0
                new_bias = torch.ones(1, dtype=dtype, device=device)
                old_a = getattr(sub_constraints, "affine_a", None)
                old_b = getattr(sub_constraints, "affine_b", None)
                if old_a is not None and old_b is not None:
                    sub_constraints.affine_a = torch.cat(
                        [old_a.to(device=device, dtype=dtype), new_row], dim=0
                    )
                    sub_constraints.affine_b = torch.cat(
                        [old_b.to(device=device, dtype=dtype), new_bias], dim=0
                    )

                # Wrap the callable so the extra constraint is also evaluated
                # by point-feasibility checks (not only by affine propagation).
                _base_fn = sub_constraints
                _extra_idxs = present_amount_idxs_reduced

                def _augmented_constraints(x, _base=_base_fn, _idxs=_extra_idxs):
                    base_val = _base(x)
                    extra = torch.ones(1, dtype=x.dtype, device=x.device)
                    for k in _idxs:
                        xk = x[k]
                        extra = extra - (xk.reshape(1) if x.ndim == 1 else xk.unsqueeze(0))
                    if x.ndim > 1:
                        extra = extra.reshape(1, -1)
                    return torch.cat([base_val, extra], dim=0)

                # Carry all attributes from the base bundle.
                for attr in dir(_base_fn):
                    if not attr.startswith("_"):
                        try:
                            setattr(_augmented_constraints, attr, getattr(_base_fn, attr))
                        except (AttributeError, TypeError):
                            pass
                sub_constraints = _augmented_constraints

        # 3b. Extract bilinear term metadata for hyperbolic propagation.
        bilinear_terms = _extract_bilinear_terms(
            sub_constraint_exprs,
            list(getattr(sub_constraints, "constraint_source_names", ())),
            reduced_symbols,
            target_value=float(X_TARGET.get("CR", 0.4)),
            tol=CONSTRAINT_EPS,
        )
        sub_constraints.bilinear_terms = bilinear_terms
        if bilinear_terms:
            print(f"  bilinear terms for hyperbolic propagation: {len(bilinear_terms)}")

        # 3c. Build projection metadata for constraint-aware sampling.
        # Mass-balance equality constraints (a·x = target) are stored as
        # affine inequality pairs.  Extract the normal vector and target
        # from the FIRST pair so that random samples can be projected onto
        # the hyperplane, dramatically increasing the feasible hit rate.
        _proj_rows = []
        aff_a = getattr(sub_constraints, "affine_a", None)
        aff_b = getattr(sub_constraints, "affine_b", None)
        if aff_a is not None and aff_b is not None and aff_a.shape[0] >= 2:
            # The first two affine rows are typically the mass-balance pair:
            #   row 0:  a·x - target <= 0   (i.e., a·x <= target)
            #   row 1: -a·x + target <= 0   (i.e., a·x >= target)
            # Detect pairs where row1 ≈ -row0.
            for r in range(0, aff_a.shape[0] - 1, 2):
                a0 = aff_a[r]
                a1 = aff_a[r + 1]
                b0 = aff_b[r]
                b1 = aff_b[r + 1]
                # Check if rows are an equality pair: a0 ≈ -a1 and b0 ≈ -b1
                if torch.allclose(a0, -a1, atol=1e-6) and torch.allclose(b0, -b1, atol=1e-6):
                    normal = a0.to(dtype=dtype, device=device)
                    target_val = -b0.to(dtype=dtype, device=device)  # a·x + b <= 0  →  a·x <= -b
                    _proj_rows.append((normal, target_val))
        sub_constraints.projection_rows = _proj_rows if _proj_rows else None

        # 4. Compile all per-sub-problem artifacts in reduced dimensions.
        sub_artifacts = _build_sub_artifacts(
            problem, reduced_expr, reduced_symbols,
            sub_constraint_exprs, sub_constraint_map, sub_constraints,
            sub_dict, present_phases, absent_phases, device, dtype,
        )

        # 5. Build reduced-dimension domain (all vars in [0, 1]).
        sub_domain = IntervalTensor(
            torch.zeros(reduced_dim, dtype=dtype, device=device),
            torch.ones(reduced_dim, dtype=dtype, device=device),
        )

        # If a SIGMA site fraction was eliminated via mass-balance substitution,
        # restrict the phase amount away from 1 (where the denominator vanishes).
        # The n_phase = 1 boundary is already covered by the single-phase sub-problem.
        _has_mb_derived = any(
            isinstance(v, tuple) and v[0] == "mb_derived" for v in fixed_values.values()
        )
        if _has_mb_derived:
            # Find the phase-amount variable in the reduced symbols and cap its upper bound.
            for i, name in enumerate(reduced_symbol_names):
                if name.startswith("n(") or name.startswith("n_"):
                    sub_domain = IntervalTensor(
                        sub_domain.lower,
                        torch.minimum(sub_domain.upper,
                                      torch.where(torch.arange(reduced_dim, device=device) == i,
                                                  torch.tensor(1.0 - 1e-8, dtype=dtype, device=device),
                                                  sub_domain.upper)),
                    )
                    break

        # Tighten via constraint propagation on the reduced domain.
        tightened_lower, tightened_upper, feasible = propagate_constraint_boxes(
            sub_domain.lower, sub_domain.upper, sub_constraints,
        )
        if bool(feasible.all().item()):
            sub_domain = IntervalTensor(tightened_lower, tightened_upper)
        else:
            print(f"  WARNING: reduced domain infeasible after tightening, using [0,1]^{reduced_dim}")

        # --- Diagnostic: domain bounds (reduced) ---
        print(f"  domain bounds ({reduced_dim} reduced vars, {eliminated} eliminated):")
        for i, name in enumerate(reduced_symbol_names):
            lo_val = sub_domain.lower[i].item()
            hi_val = sub_domain.upper[i].item()
            tag = " [FIXED]" if lo_val == hi_val else ""
            print(f"    [{i}] {name}: [{lo_val:.4g}, {hi_val:.4g}]{tag}")
        if fixed_values:
            print(f"  fixed (eliminated) variables:")
            for f_idx in sorted(fixed_values.keys()):
                val = fixed_values[f_idx]
                if isinstance(val, tuple) and val[0] == "derived":
                    src_name = symbol_order[val[1]]
                    print(f"    [{f_idx}] {symbol_order[f_idx]}: = 1 - {src_name}")
                elif isinstance(val, tuple) and val[0] == "mb_derived":
                    print(f"    [{f_idx}] {symbol_order[f_idx]}: = f(mass_balance)")
                else:
                    print(f"    [{f_idx}] {symbol_order[f_idx]}: {val}")

        # --- Diagnostic: non-affine constraint expressions ---
        exprs = getattr(sub_constraints, "constraint_exprs", None)
        if exprs:
            print(f"  constraint expressions ({len(exprs)} total, reduced):")
            for j, expr in enumerate(exprs):
                src = (
                    getattr(sub_constraints, "constraint_source_names", None) or []
                )
                name_tag = f"  [{src[j]}]" if j < len(src) else ""
                print(f"    c[{j}]{name_tag}: {expr} <= 0")
        else:
            print("  constraint expressions: none (all trivially satisfied)")

        # --- Diagnostic: affine constraint rows (A x + b <= 0) ---
        aff_a = getattr(sub_constraints, "affine_a", None)
        aff_b = getattr(sub_constraints, "affine_b", None)
        if aff_a is not None and aff_b is not None and aff_a.numel() > 0:
            print(f"  affine constraints ({aff_a.shape[0]} rows, A x + b <= 0):")
            print(f"    variables: {reduced_symbol_names}")
            for row_idx in range(aff_a.shape[0]):
                row = aff_a[row_idx].tolist()
                b_val = aff_b[row_idx].item()
                nonzero = {reduced_symbol_names[k]: f"{v:+.4g}" for k, v in enumerate(row) if v != 0.0}
                print(f"    row[{row_idx}]: {nonzero}  +  b={b_val:+.4g}  <= 0")
        else:
            print("  affine constraints: none")
        print()

        # 6. Solve the reduced sub-problem.
        # If constraint propagation collapsed the domain to a single point
        # (all widths ≈ 0), evaluate the objective directly and skip B&B.
        widths = sub_domain.upper - sub_domain.lower
        if (widths <= 1e-12).all():
            midpoint = (sub_domain.lower + sub_domain.upper) / 2
            sp_value = sub_artifacts["interval_cost"](midpoint)
            sp_lb = sp_value
            sp_point_reduced = midpoint
            sp_feasible = None
            if args.catch_feasible:
                sp_feasible = midpoint.unsqueeze(0)
            print(f"  domain is a single point — skipping B&B (objective={float(sp_value):.6g})")
        else:
            # Warm-start: project best known full-dim incumbent into this
            # sub-problem's reduced space for tighter initial McCormick cuts.
            projected_incumbent = None
            if best_result is not None:
                best_full_point = best_result[0]
                projected_incumbent = best_full_point[
                    torch.tensor(reduced_to_full, dtype=torch.long, device=device)
                ]

            # Pairwise domain splitting: for two-phase sub-problems, the
            # pairwise structure constraint forces compositions on opposite
            # sides of the target.  Split the domain into two half-boxes
            # and solve each — tighter initial bounds → faster convergence.
            # Pairwise domain splitting: only for sub-problems where BOTH
            # phases have single-variable compositions (e.g., FCC+BCC).  For
            # multi-sublattice phases (SIGMA), the split doesn't help because
            # the 3 site fractions dominate the McCormick looseness.
            target_comp = float(X_TARGET.get("CR", 0.4))
            split_domains = _build_pairwise_split_domains(
                sub_domain, reduced_symbol_names, present_phases,
                target_comp, dtype, device,
            )
            if split_domains and len(split_domains) == 2:
                print(f"  pairwise split: solving 2 sub-subcases")
                _best_sp_point = None
                _best_sp_value = float("inf")
                _best_sp_lb = float("inf")
                _best_sp_feasible = None
                for case_idx, case_domain in enumerate(split_domains):
                    # Tighten via constraint propagation.
                    t_lo, t_hi, t_feas = propagate_constraint_boxes(
                        case_domain.lower, case_domain.upper, sub_constraints,
                    )
                    if bool(t_feas.all().item()):
                        case_domain = IntervalTensor(t_lo, t_hi)
                    case_widths = case_domain.upper - case_domain.lower
                    if (case_widths <= 1e-12).all():
                        mid = (case_domain.lower + case_domain.upper) / 2
                        val = sub_artifacts["interval_cost"](mid)
                        print(f"    case {case_idx+1}: single point, obj={float(val):.6g}")
                        if float(val) < _best_sp_value:
                            _best_sp_value = float(val)
                            _best_sp_point = mid
                            _best_sp_lb = float(val)
                        continue
                    case_result = _run_optimize(
                        setup, args, case_domain,
                        initial_gub=running_gub,
                        artifacts_override=sub_artifacts,
                        initial_incumbent=projected_incumbent,
                    )
                    if args.catch_feasible:
                        c_pt, c_val, c_lb, c_feas = case_result
                    else:
                        c_pt, c_val, c_lb = case_result
                        c_feas = None
                    c_val_f = float(c_val)
                    print(f"    case {case_idx+1}: obj={c_val_f:.6g}  lb={float(c_lb):.6g}")
                    if c_val_f < _best_sp_value:
                        _best_sp_value = c_val_f
                        _best_sp_point = c_pt
                        _best_sp_lb = float(c_lb)
                        _best_sp_feasible = c_feas
                    running_gub = min(running_gub, c_val_f)
                sp_point_reduced = _best_sp_point
                sp_value = torch.tensor(_best_sp_value, dtype=dtype, device=device)
                sp_lb = torch.tensor(_best_sp_lb, dtype=dtype, device=device)
                sp_feasible = _best_sp_feasible
            else:
                result = _run_optimize(
                    setup, args, sub_domain,
                    initial_gub=running_gub,
                    artifacts_override=sub_artifacts,
                    initial_incumbent=projected_incumbent,
                )
                if args.catch_feasible:
                    sp_point_reduced, sp_value, sp_lb, sp_feasible = result
                else:
                    sp_point_reduced, sp_value, sp_lb = result
                    sp_feasible = None

        # 7. Map solution back to full dimensions.
        sp_point = _reconstruct_full_point(
            sp_point_reduced, reduced_to_full, fixed_values,
            full_dim, device=device, dtype=dtype,
        )

        sp_value_float = float(sp_value)
        print(f"[sub-problem {sp_idx+1}] objective={sp_value_float:.6g}  lb={float(sp_lb):.6g}")
        if sp_value_float < best_value:
            best_value = sp_value_float
            # Store full-dimension result tuple for final reporting.
            if args.catch_feasible:
                best_result = (sp_point, sp_value, sp_lb, sp_feasible)
            else:
                best_result = (sp_point, sp_value, sp_lb)
            running_gub = sp_value_float
        if sp_feasible is not None and sp_feasible.numel() > 0:
            # Map all feasible points back to full dimensions.
            full_feasible = torch.zeros(
                sp_feasible.shape[0], full_dim,
                device=device, dtype=dtype,
            )
            for r_idx, f_idx in enumerate(reduced_to_full):
                full_feasible[:, f_idx] = sp_feasible[:, r_idx]
            for f_idx, val in fixed_values.items():
                if isinstance(val, (int, float)):
                    full_feasible[:, f_idx] = val
            for f_idx, val in fixed_values.items():
                if isinstance(val, tuple) and val[0] == "derived":
                    full_feasible[:, f_idx] = 1.0 - full_feasible[:, val[1]]
                elif isinstance(val, tuple) and val[0] == "mb_derived":
                    _, sol_fn, remaining_indices = val
                    args = [full_feasible[:, i] for i in remaining_indices]
                    full_feasible[:, f_idx] = sol_fn(*args)
            best_feasible_points.append(full_feasible)

    optimize_elapsed = time.perf_counter() - optimize_start
    total_elapsed = time.perf_counter() - total_start

    # Unpack the best sub-problem result.
    if args.catch_feasible:
        point, value, current_lb, _ = best_result
        feasible_points = (
            torch.cat(best_feasible_points, dim=0)
            if best_feasible_points
            else torch.empty((0, setup["domain"].lower.numel()))
        )
    else:
        point, value, current_lb = best_result

    print("symbols:", setup["symbol_order"])
    print("point:", point)
    print("objective:", value)
    print("current_lb:", current_lb)
    if args.catch_feasible:
        print("feasible_points_found:", int(feasible_points.shape[0]))
        print("feasible points:", feasible_points)
    print(f"epsilon: {args.epsilon}")
    print(f"setup_time_s: {setup_elapsed:.6f}")
    print(f"optimize_time_s: {optimize_elapsed:.6f}")
    print(f"total_time_s: {total_elapsed:.6f}")


if __name__ == "__main__":
    main()
