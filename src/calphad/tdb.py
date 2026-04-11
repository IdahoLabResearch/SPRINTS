from __future__ import annotations

import sympy as sp

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple, Callable, Sequence, Optional, Any

from pycalphad import Database, Model, variables as v
from sympy.core.relational import Relational
from sympy.logic.boolalg import BooleanTrue, BooleanFalse
import torch
from utilities.utils import stack_symbolic_outputs

def _piecewise_torch(*pairs):
    """SymPy Piecewise adapter using torch.where semantics."""
    expr0, _cond0 = pairs[-1]
    out = expr0
    for expr_i, cond_i in reversed(pairs[:-1]):
        out = torch.where(cond_i, expr_i, out)
    return out


def _log_safe_torch(x, eps: float = 1e-20):
    """Finite-safe log dispatcher for torch, IntervalTensor, and McCormickTensor values."""
    if hasattr(x, "log_safe"):
        return x.log_safe(eps=eps)
    if isinstance(x, torch.Tensor):
        eps_t = torch.full_like(x, eps)
        return torch.log(torch.clamp(x, min=eps_t))
    return torch.log(torch.clamp(torch.as_tensor(x), min=eps))


TORCH_MODULES_FOR_LAMBDIFY = {
    # unary
    "Abs": torch.abs,
    "sin": torch.sin,
    "cos": torch.cos,
    "log": _log_safe_torch,
    "sqrt": torch.sqrt,
    "exp": torch.exp,
    "tanh": torch.tanh,
    "floor": torch.floor,

    # binary arithmetic
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "true_divide": torch.true_divide,
    "div": torch.div,
    "pow": torch.pow,
    "reciprocal": torch.reciprocal,

    # unary negation (SymPy usually emits `-x`, but include for completeness)
    "neg": torch.neg,

    # comparisons / logic
    "Gt": torch.gt,
    "Lt": torch.lt,
    "Ge": torch.ge,
    "Le": torch.le,
    "logical_and": torch.logical_and,

    # piecewise / selection
    "where": torch.where,
    "Piecewise": _piecewise_torch,
}
# ============================================================
# Constants
# ============================================================

R_GAS = 8.31446261815324  # J/mol/K


# ============================================================
# Helpers: parsing, sanitizing
# ============================================================

def _sanitize_name(name: str) -> str:
    """Normalize symbol names so SymPy and lambdified callables use stable keys."""
    return name.replace(" ", "")


def _sympy_from_symengine(expr_se) -> sp.Expr:
    """
    Convert SymEngine -> SymPy via string round-trip, then replace Y(...) function
    calls with plain Symbols named exactly "Y(PHASE,subL,SPECIES)" (no spaces).
    """
    expr = sp.sympify(str(expr_se), evaluate=False)

    repl: Dict[sp.Expr, sp.Symbol] = {}
    for fn in expr.atoms(sp.Function):
        func_name = getattr(fn.func, "__name__", None)
        if func_name == "Y":
            repl[fn] = sp.Symbol(_sanitize_name(str(fn)))

    if repl:
        expr = expr.xreplace(repl)

    return expr


# ============================================================
# Helpers: fast fixed-(T,P,R) collapse of T-range logic
# ============================================================

def _bool_eval_numeric(cond: sp.Expr) -> Optional[bool]:
    # Fast path: already boolean
    if cond is True or isinstance(cond, BooleanTrue):
        return True
    if cond is False or isinstance(cond, BooleanFalse):
        return False

    # Relational with numeric sides often works with bool(cond)
    if isinstance(cond, Relational):
        try:
            return bool(cond)
        except TypeError:
            return None

    # And/Or/Not: decide only if all args decidable (cheap)
    if isinstance(cond, sp.And):
        vals = [_bool_eval_numeric(a) for a in cond.args]
        if any(v is False for v in vals):
            return False
        if all(v is True for v in vals):
            return True
        return None

    if isinstance(cond, sp.Or):
        vals = [_bool_eval_numeric(a) for a in cond.args]
        if any(v is True for v in vals):
            return True
        if all(v is False for v in vals):
            return False
        return None

    if isinstance(cond, sp.Not):
        v = _bool_eval_numeric(cond.args[0])
        return None if v is None else (not v)

    # Last resort: if no symbols, try bool()
    if not getattr(cond, "free_symbols", set()):
        try:
            return bool(cond)
        except Exception:
            return None

    return None


def _collapse_piecewise_numeric_fast(expr: sp.Expr, max_passes: int = 100) -> sp.Expr:
    """
    Collapse Piecewise nodes when their conditions are decidable booleans.
    Does NOT call sp.simplify (so it stays fast).
    """
    cur = expr
    for _ in range(max_passes):
        changed = False

        def repl(e):
            nonlocal changed
            if not isinstance(e, sp.Piecewise):
                return e

            for expr_i, cond_i in e.args:
                b = _bool_eval_numeric(cond_i)
                if b is True:
                    changed = True
                    return expr_i
                if b is False:
                    continue
                # Undecidable -> keep the Piecewise (do not guess)
                return e

            # No True branch found -> keep it
            return e

        nxt = cur.replace(lambda e: isinstance(e, sp.Piecewise), repl)
        cur = nxt
        if not changed:
            break

    return cur


def _freeze_TPR_and_collapse(expr: sp.Expr, T_value: float, P_value: float, R_value: float) -> sp.Expr:
    """
    Substitute numeric T,P,R then collapse Piecewise logic from T-ranges.
    No global simplify.
    """
    expr2 = expr.subs({
        sp.Symbol("T"): float(T_value),
        sp.Symbol("P"): float(P_value),
        sp.Symbol("R"): float(R_value),
    })

    expr2 = _collapse_piecewise_numeric_fast(expr2)
    return expr2


# ============================================================
# Data containers
# ============================================================

@dataclass(frozen=True)
class PhaseExpressions:
    """Cached symbolic expressions extracted from a single pycalphad phase model."""
    phase_name: str
    y_vars: List[v.SiteFraction]                # SymEngine symbols
    GM_expr_se: Any                             # SymEngine expr
    moles_exprs_se: Dict[str, Any]              # comp -> SymEngine expr
    internal_cons_exprs_se: List[Any]           # SymEngine exprs


@dataclass(frozen=True)
class EliminationLimits:
    """Complexity limits for conservative symbolic elimination."""
    max_rhs_ops: int = 30
    max_rhs_symbols: int = 4
    mass_balance_max_rhs_ops: int = 20
    mass_balance_max_rhs_symbols: int = 3
    max_affine_system_size: int = 3
    allow_mass_balance_elimination: bool = False


@dataclass(frozen=True)
class CompositionHullMetadata:
    """Reduced binary composition-hull metadata used for hard pruning."""
    target_component: str
    target_value: float
    total_amount: float
    phase_names: Tuple[str, ...]


# ============================================================
# Main class
# ============================================================

class CalphadGibbsProblem:
    """
    Builds fixed-(T,P) Gibbs energy from a TDB via PyCalphad.
    Equality constraints are reduced conservatively: only cheap, structurally
    safe substitutions are applied symbolically, and the remaining equalities
    stay explicit for the optimizer to enforce.

    Key implementation choices:
      - Freeze T,P,R numerically and collapse Piecewise to the active branch
      - Prefer direct affine eliminations for internal normalizations
      - Defer large or coupled symbolic equalities to optimizer constraints
      - lambdify uses provided symbol ordering
    """

    def __init__(
        self,
        tdb_path: str,
        components: Sequence[str],
        phases: Sequence[str],
        dependent_component: Optional[str] = None,
    ) -> None:
        self.db = Database(tdb_path)
        self.components = list(components)
        self.phases = list(phases)

        self._augment_components_for_phases()

        self.nonvacant_components = [c.upper() for c in self.components if c.upper() != "VA"]

        if dependent_component is None:
            dependent_component = self.nonvacant_components[-1] if self.nonvacant_components else None
        self.dependent_component = dependent_component.upper() if dependent_component is not None else None

        self.independent_components = [
            c for c in self.nonvacant_components if c != self.dependent_component
        ]

        self.phase_exprs: Dict[str, PhaseExpressions] = {}
        self._build_phase_expressions()
        self.deferred_constraints: List[sp.Expr] = []
        self.deferred_constraint_names: List[str] = []
        self.deferred_constraint_senses: List[str] = []
        self._deferred_constraint_targets: List[str] = []
        self.elimination_report: List[Dict[str, str]] = []
        self.reduced_phase_amount_exprs: Dict[str, sp.Expr] = {}
        self.reduced_phase_component_exprs: Dict[str, Dict[str, sp.Expr]] = {}
        self.reduced_phase_gibbs_exprs: Dict[str, sp.Expr] = {}
        self.reduced_balance_equalities: List[sp.Expr] = []
        self.reduced_balance_equality_names: List[str] = []
        self.composition_hull_metadata: Optional[CompositionHullMetadata] = None

    # ------------------------------------------------------------
    # Components/phase setup
    # ------------------------------------------------------------

    def _augment_components_for_phases(self) -> None:
        """Ensure the component list includes species needed by the requested phases."""
        db_phases = self.db.phases
        comp_set = {c.upper() for c in self.components}

        for ph in self.phases:
            if ph not in db_phases:
                raise ValueError(f"Phase '{ph}' not found in database. Available: {list(db_phases.keys())}")

            phase_obj = db_phases[ph]
            for subl in phase_obj.constituents:
                subl_names = {spc.name.upper() for spc in subl}
                if len(subl_names.intersection(comp_set)) == 0:
                    for nm in sorted(subl_names):
                        if nm == "/-":
                            continue
                        if nm not in comp_set:
                            self.components.append(nm)
                            comp_set.add(nm)

        uses_va = any(
            any(spc.name.upper() == "VA" for subl in self.db.phases[ph].constituents for spc in subl)
            for ph in self.phases
            if ph in self.db.phases
        )
        if uses_va and "VA" not in comp_set:
            self.components.append("VA")

    def _build_phase_expressions(self) -> None:
        """Extract per-phase symbolic Gibbs, composition, and internal-constraint expressions."""
        for ph in self.phases:
            model = Model(self.db, self.components, ph)
            y_vars = list(model.site_fractions)

            moles_exprs: Dict[str, Any] = {}
            for comp in self.nonvacant_components:
                moles_exprs[comp] = model.moles(comp)

            internal_cons = list(model.get_internal_constraints())

            self.phase_exprs[ph] = PhaseExpressions(
                phase_name=ph,
                y_vars=y_vars,
                GM_expr_se=model.GM,
                moles_exprs_se=moles_exprs,
                internal_cons_exprs_se=internal_cons,
            )

    # ------------------------------------------------------------
    # Decision vector ordering
    # ------------------------------------------------------------

    def variable_order(self) -> List[str]:
        """Return the full decision-vector ordering before symbolic elimination."""
        order: List[str] = [f"n({ph})" for ph in self.phases]
        for ph in self.phases:
            pe = self.phase_exprs[ph]
            order.extend([_sanitize_name(str(yv)) for yv in pe.y_vars])
        return order

    def _decision_symbols(
        self,
    ) -> Tuple[Dict[str, sp.Symbol], Dict[str, List[sp.Symbol]], List[sp.Symbol], List[str]]:
        """
        Returns:
          n_syms: phase -> Symbol("n_PHASE")
          y_syms_by_phase: phase -> list[Symbol] for site fractions
          symbols: ordered list matching x indexing
          order_names: strings matching x indexing
        """
        n_syms: Dict[str, sp.Symbol] = {ph: sp.Symbol(f"n_{ph}") for ph in self.phases}
        y_syms_by_phase: Dict[str, List[sp.Symbol]] = {}

        order_names: List[str] = [f"n({ph})" for ph in self.phases]
        symbols: List[sp.Symbol] = [n_syms[ph] for ph in self.phases]

        for ph in self.phases:
            pe = self.phase_exprs[ph]
            y_syms = [sp.Symbol(_sanitize_name(str(yv))) for yv in pe.y_vars]
            y_syms_by_phase[ph] = y_syms
            order_names.extend([str(s) for s in y_syms])
            symbols.extend(y_syms)

        return n_syms, y_syms_by_phase, symbols, order_names

    def _lambdify_modules(self, modules=None):
        """Assemble the custom torch-aware module list passed to ``sympy.lambdify``."""
        if modules is None:
            return [TORCH_MODULES_FOR_LAMBDIFY, "torch"]
        if isinstance(modules, (list, tuple)):
            return list(modules)
        return [modules, "torch"]

    def _normalize_for_lambdify(self, expr: sp.Expr) -> sp.Expr:
        """Normalize expressions so lambdify keeps certified Gibbs operators explicit."""
        entropy_eps = sp.Float("1e-15")

        def _protected_entropy(symbol: sp.Symbol) -> sp.Expr:
            log_term = sp.log(symbol, evaluate=False)
            active = sp.Mul(symbol, log_term, evaluate=False)
            return sp.Piecewise((active, symbol > entropy_eps), (sp.Integer(0), True))

        def _rewrite_entropy_factors(node: sp.Expr) -> sp.Expr:
            if not isinstance(node, sp.Mul):
                return node

            factors = list(node.args)
            used = [False] * len(factors)
            rewritten: List[sp.Expr] = []

            for idx, factor in enumerate(factors):
                if used[idx]:
                    continue

                matched = False
                if factor.is_Symbol:
                    for jdx, other in enumerate(factors):
                        if idx == jdx or used[jdx]:
                            continue
                        if (
                            other.func == sp.log
                            and len(other.args) == 1
                            and other.args[0] == factor
                        ):
                            used[idx] = True
                            used[jdx] = True
                            rewritten.append(_protected_entropy(factor))
                            matched = True
                            break
                elif factor.func == sp.log and len(factor.args) == 1:
                    arg = factor.args[0]
                    for jdx, other in enumerate(factors):
                        if idx == jdx or used[jdx]:
                            continue
                        if other == arg and other.is_Symbol:
                            used[idx] = True
                            used[jdx] = True
                            rewritten.append(_protected_entropy(arg))
                            matched = True
                            break

                if matched:
                    continue

                used[idx] = True
                rewritten.append(factor)

            return sp.Mul(*rewritten, evaluate=False)

        expr = expr.replace(lambda e: isinstance(e, sp.Mul), _rewrite_entropy_factors)
        # Ensure Pow nodes are explicit
        return expr.replace(
            lambda e: isinstance(e, sp.Pow),
            lambda e: sp.Pow(e.base, e.exp, evaluate=False),
        )

    def _compile_scalar_from_sympy(
        self,
        expr: sp.Expr,
        symbols: List[sp.Symbol],
        modules=None,
        *,
        normalize: bool = True,
    ):
        """
        Compile scalar expression to f(x) using deterministic ordering driven by
        expr.free_symbols, aligned to `symbols` when possible.
        """
        if normalize:
            expr = self._normalize_for_lambdify(expr)
        free_syms = expr.free_symbols
        symbol_positions = {symbol: idx for idx, symbol in enumerate(symbols)}
        ordered_symbols = [s for s in symbols if s in free_syms]
        # Fallback: include any remaining free symbols deterministically.
        missing = sorted((s for s in free_syms if s not in set(ordered_symbols)), key=lambda s: str(s))
        ordered_symbols.extend(missing)
        ordered_positions: list[int | None] = [
            symbol_positions.get(symbol)
            for symbol in ordered_symbols
        ]

        f = sp.lambdify(ordered_symbols, expr, modules=self._lambdify_modules(modules))
        nvars = len(ordered_symbols)

        def wrapped(x):
            """Evaluate the compiled scalar expression on the project's vector layout."""
            args = []
            for fallback_idx, source_idx in enumerate(ordered_positions):
                if source_idx is None:
                    args.append(x[fallback_idx])
                else:
                    args.append(x[source_idx])
            return f(*args)

        return wrapped

    def _compile_vector_from_sympy(
        self,
        exprs: Sequence[sp.Expr],
        symbols: List[sp.Symbol],
        modules=None,
        *,
        normalize: bool = True,
    ):
        """Compile multiple scalar expressions into one stacked batched evaluator."""
        expr_list = list(exprs)
        if normalize:
            expr_list = [self._normalize_for_lambdify(expr) for expr in expr_list]
        free_syms = set().union(*(expr.free_symbols for expr in expr_list)) if expr_list else set()
        symbol_positions = {symbol: idx for idx, symbol in enumerate(symbols)}
        ordered_symbols = [s for s in symbols if s in free_syms]
        missing = sorted(
            (s for s in free_syms if s not in set(ordered_symbols)),
            key=lambda s: str(s),
        )
        ordered_symbols.extend(missing)
        ordered_positions: list[int | None] = [
            symbol_positions.get(symbol)
            for symbol in ordered_symbols
        ]

        f = sp.lambdify(
            ordered_symbols,
            tuple(expr_list),
            modules=self._lambdify_modules(modules),
        )

        def wrapped(x):
            """Evaluate the compiled vector expression on the project's vector layout."""
            args = []
            for fallback_idx, source_idx in enumerate(ordered_positions):
                if source_idx is None:
                    args.append(x[fallback_idx])
                else:
                    args.append(x[source_idx])
            return stack_symbolic_outputs(f(*args), x)

        return wrapped

    def _build_equality_constraints_sympy_fixedTP(
        self,
        T_value: float,
        P_value: float,
        X_target: Dict[str, float],
        N_total: float = 1.0,
        include_total_amount: bool = True,
    ) -> Tuple[List[sp.Expr], List[sp.Symbol], List[str], int]:
        """Build fixed-state equality residuals for balances and internal phase constraints."""
        X_target_u = {k.upper(): float(vv) for k, vv in X_target.items()}
        for c in X_target_u.keys():
            if c not in self.nonvacant_components:
                raise ValueError(
                    f"X_target contains '{c}', but nonvacant components are {self.nonvacant_components}"
                )

        n_syms, y_syms_by_phase, symbols, _order_names = self._decision_symbols()
        N_comp_expr: Dict[str, sp.Expr] = {c: sp.Integer(0) for c in self.nonvacant_components}
        internal_exprs: List[sp.Expr] = []
        internal_names: List[str] = []

        for ph in self.phases:
            pe = self.phase_exprs[ph]
            sub_map: Dict[sp.Expr, Any] = {}
            for yv, ys in zip(pe.y_vars, y_syms_by_phase[ph]):
                sub_map[sp.Symbol(_sanitize_name(str(yv)))] = ys

            for comp in self.nonvacant_components:
                moles_sym = _sympy_from_symengine(pe.moles_exprs_se[comp]).subs(sub_map)
                moles_sym = _freeze_TPR_and_collapse(moles_sym, T_value, P_value, R_GAS)
                N_comp_expr[comp] += n_syms[ph] * moles_sym

            for k, c_expr_se in enumerate(pe.internal_cons_exprs_se):
                c_sym = _sympy_from_symengine(c_expr_se).subs(sub_map)
                c_sym = _freeze_TPR_and_collapse(c_sym, T_value, P_value, R_GAS)
                internal_exprs.append(c_sym)
                internal_names.append(f"{ph}:internal_constraint:{k}")

        N_tot_expr = sum(N_comp_expr[c] for c in self.nonvacant_components)

        mb_exprs: List[sp.Expr] = []
        mb_names: List[str] = []
        if include_total_amount:
            mb_exprs.append(N_tot_expr - float(N_total))
            mb_names.append("system_amount:N")
        for comp, xval in X_target_u.items():
            mb_exprs.append(N_comp_expr[comp] - float(N_total) * xval)

            mb_names.append(f"mass_balance:N({comp})-N*X({comp})")

        eq_exprs = mb_exprs + internal_exprs
        eq_names = mb_names + internal_names

        unique_syms = sorted(set().union(*[eq.free_symbols for eq in eq_exprs]), key=str)
        symbols = unique_syms
        return eq_exprs, symbols, eq_names, len(mb_exprs)

    def _choose_elimination_targets(
        self,
        eq_exprs: List[sp.Expr],
        symbols: List[sp.Symbol],
        n_mass_balance_eq: int,
    ) -> Tuple[List[sp.Symbol], Dict[sp.Symbol, int]]:
        """Choose a deterministic set of symbols to eliminate from the equality system."""
        n_symbol_set = {sp.Symbol(f"n_{ph}") for ph in self.phases}
        if not eq_exprs or not symbols:
            return [], {}

        used_in_system: set[sp.Symbol] = set().union(*(eq.free_symbols for eq in eq_exprs))
        ordered_symbols = [s for s in symbols if s in used_in_system]

        if not ordered_symbols:
            return [], {}
        symbol_freq: Dict[sp.Symbol, int] = {s: 0 for s in ordered_symbols}
        for eq in eq_exprs:
            for s in eq.free_symbols:
                if s in symbol_freq:
                    symbol_freq[s] += 1

        candidate_lists: List[List[sp.Symbol]] = []
        for i, eq in enumerate(eq_exprs):
            candidates = [s for s in ordered_symbols if s in eq.free_symbols]

            if i < n_mass_balance_eq:
                preferred = [s for s in candidates if s in n_symbol_set]
                non_preferred = [s for s in candidates if s not in n_symbol_set]
            else:
                preferred = [s for s in candidates if s not in n_symbol_set]
                non_preferred = [s for s in candidates if s in n_symbol_set]

            preferred = sorted(preferred, key=lambda s: (symbol_freq[s], ordered_symbols.index(s)))
            non_preferred = sorted(non_preferred, key=lambda s: (symbol_freq[s], ordered_symbols.index(s)))
            candidate_lists.append(preferred + non_preferred)

        # Process equations with fewer options first for better overall cardinality.
        eq_order = sorted(range(len(eq_exprs)), key=lambda i: len(candidate_lists[i]))
        match_sym_to_eq: Dict[sp.Symbol, int] = {}

        def _try_match(eq_idx: int, seen: set[sp.Symbol]) -> bool:
            """Augment the equation-to-symbol matching used for elimination targets."""
            for s in candidate_lists[eq_idx]:
                if s in seen:
                    continue
                seen.add(s)
                owner = match_sym_to_eq.get(s)
                if owner is None or _try_match(owner, seen):
                    match_sym_to_eq[s] = eq_idx
                    return True
            return False

        for eq_idx in eq_order:
            _try_match(eq_idx, set())
        # Build targets in equation order so solve(eq_exprs, targets) stays deterministic.
        eq_to_sym: Dict[int, sp.Symbol] = {eq_idx: s for s, eq_idx in match_sym_to_eq.items()}
        targets = [eq_to_sym[i] for i in range(len(eq_exprs)) if i in eq_to_sym]
        target_to_eq_idx = {s: eq_idx for s, eq_idx in match_sym_to_eq.items()}
        return targets, target_to_eq_idx

    def _has_symbolic_denominator(
        self,
        expr: sp.Expr,
        symbol_set: set[sp.Symbol],
    ) -> bool:
        """
        Return True if expr has a non-constant denominator that still depends on
        optimization symbols. Such substitutions can introduce artificial poles.
        """
        den = sp.simplify(sp.denom(sp.together(sp.simplify(expr))))
        if den == 1:
            return False
        if den.is_number:
            return den == 0
        return not den.free_symbols.isdisjoint(symbol_set)

    def _resolve_elimination_limits(
        self,
        elimination_policy: str,
        elimination_limits: Optional[Any],
    ) -> EliminationLimits:
        """Normalize elimination settings to the conservative dataclass form."""
        if elimination_policy != "conservative":
            raise ValueError(
                f"Unsupported elimination_policy {elimination_policy!r}. "
                "Only 'conservative' is implemented."
            )
        if elimination_limits is None:
            return EliminationLimits()
        if isinstance(elimination_limits, EliminationLimits):
            return elimination_limits
        if isinstance(elimination_limits, dict):
            return EliminationLimits(**elimination_limits)
        raise TypeError(
            "elimination_limits must be None, an EliminationLimits instance, or a dict."
        )

    def _record_elimination_decision(
        self,
        eq_name: str,
        target: Optional[sp.Symbol],
        pass_name: str,
        status: str,
        reason: str,
    ) -> None:
        """Append a stable elimination diagnostic entry for debugging and tests."""
        self.elimination_report.append(
            {
                "eq_name": eq_name,
                "target": "" if target is None else _sanitize_name(str(target)),
                "pass_name": pass_name,
                "status": status,
                "reason": reason,
            }
        )

    def _is_internal_constraint_name(self, eq_name: str) -> bool:
        """Return True for per-phase internal normalization constraints."""
        return ":internal_constraint:" in eq_name

    def _is_total_amount_name(self, eq_name: str) -> bool:
        """Return True for the total-moles equality."""
        return eq_name == "system_amount:N"

    def _is_mass_balance_name(self, eq_name: str) -> bool:
        """Return True for component mass-balance equalities."""
        return eq_name.startswith("mass_balance:")

    def _reduced_constraint_expr(
        self,
        eq_expr: sp.Expr,
        sub_map: Dict[sp.Symbol, sp.Expr],
    ) -> sp.Expr:
        """Apply current substitutions to a constraint expression."""
        if sub_map:
            eq_expr = eq_expr.subs(sub_map, simultaneous=True)
        return sp.simplify(eq_expr)

    def _is_affine_in_symbols(
        self,
        expr: sp.Expr,
        symbols: Sequence[sp.Symbol],
    ) -> bool:
        """Return True when expr is affine in the provided symbols."""
        active_symbols = [s for s in symbols if s in expr.free_symbols]
        if not active_symbols:
            return True
        try:
            poly = sp.Poly(sp.expand(expr), *active_symbols, domain="EX")
        except sp.PolynomialError:
            return False
        return poly.total_degree() <= 1

    def _choose_internal_constraint_target(
        self,
        eq_expr: sp.Expr,
    ) -> Optional[sp.Symbol]:
        """Pick the deterministic site-fraction target for an internal sum-to-one constraint."""
        candidates = sorted(eq_expr.free_symbols, key=lambda s: _sanitize_name(str(s)))
        if not candidates:
            return None

        if self.dependent_component is not None:
            dependent_matches = [
                s for s in candidates
                if _sanitize_name(str(s)).endswith(self.dependent_component)
            ]
            if dependent_matches:
                return dependent_matches[0]

        return candidates[-1]

    def _solve_affine_target(
        self,
        eq_expr: sp.Expr,
        target: sp.Symbol,
        symbol_set: set[sp.Symbol],
    ) -> Tuple[Optional[sp.Expr], Optional[str]]:
        """Solve a single affine equality for a chosen target without global solve."""
        expr = sp.expand(sp.simplify(eq_expr))
        if target not in expr.free_symbols:
            return None, "deferred_non_affine_rhs"

        coeff = sp.simplify(expr.coeff(target))
        if coeff == 0 or coeff.free_symbols:
            return None, "deferred_non_affine_rhs"

        residual = sp.simplify(expr - coeff * target)
        if target in residual.free_symbols:
            return None, "deferred_non_affine_rhs"

        rhs = sp.simplify(-residual / coeff)
        if self._has_symbolic_denominator(rhs, symbol_set - {target}):
            return None, "deferred_symbolic_denominator"

        return rhs, None

    def _rhs_acceptance_reason(
        self,
        rhs: sp.Expr,
        symbols: Sequence[sp.Symbol],
        max_ops: int,
        max_symbols: int,
    ) -> Optional[str]:
        """Validate denominator, affine structure, and expression-size budgets."""
        symbol_set = set(symbols)
        if self._has_symbolic_denominator(rhs, symbol_set):
            return "deferred_symbolic_denominator"
        if not self._is_affine_in_symbols(rhs, symbols):
            return "deferred_non_affine_rhs"
        if sp.count_ops(rhs) > max_ops or len(rhs.free_symbols) > max_symbols:
            return "deferred_rhs_too_large"
        return None

    def _remaining_constraint_system(
        self,
        eq_exprs: List[sp.Expr],
        eq_names: List[str],
        used_eq_indices: set[int],
        sub_map: Dict[sp.Symbol, sp.Expr],
    ) -> Tuple[List[int], List[sp.Expr], List[str]]:
        """Return the non-eliminated constraints after applying current substitutions."""
        active_indices: List[int] = []
        active_exprs: List[sp.Expr] = []
        active_names: List[str] = []

        for idx, (eq_expr, eq_name) in enumerate(zip(eq_exprs, eq_names)):
            if idx in used_eq_indices:
                continue
            reduced = self._reduced_constraint_expr(eq_expr, sub_map)
            if reduced == 0:
                continue
            active_indices.append(idx)
            active_exprs.append(reduced)
            active_names.append(eq_name)

        return active_indices, active_exprs, active_names

    def _update_reduced_phase_metadata(
        self,
        *,
        sub_map: Dict[sp.Symbol, sp.Expr],
        T_value: float,
        P_value: float,
        objective_relaxation_mode: str,
    ) -> None:
        """Persist reduced per-phase amount, composition, and Gibbs expressions."""
        if not hasattr(self, "phase_exprs") or not getattr(self, "phase_exprs", None):
            self.reduced_phase_amount_exprs = {}
            self.reduced_phase_component_exprs = {}
            self.reduced_phase_gibbs_exprs = {}
            return
        n_syms, y_syms_by_phase, _symbols, _order_names = self._decision_symbols()
        self.reduced_phase_amount_exprs = {}
        self.reduced_phase_component_exprs = {}
        self.reduced_phase_gibbs_exprs = {}
        build_phase_gibbs = objective_relaxation_mode != "off"
        for ph in self.phases:
            expr = n_syms[ph]
            if sub_map:
                expr = expr.subs(sub_map, simultaneous=True)
            self.reduced_phase_amount_exprs[ph] = sp.simplify(expr)

            pe = self.phase_exprs[ph]
            site_fraction_subs: Dict[sp.Expr, Any] = {}
            for yv, ys in zip(pe.y_vars, y_syms_by_phase[ph]):
                site_fraction_subs[sp.Symbol(_sanitize_name(str(yv)))] = ys

            phase_component_exprs: Dict[str, sp.Expr] = {}
            for comp in self.nonvacant_components:
                comp_expr = _sympy_from_symengine(pe.moles_exprs_se[comp]).subs(site_fraction_subs)
                comp_expr = _freeze_TPR_and_collapse(comp_expr, T_value, P_value, R_GAS)
                if sub_map:
                    comp_expr = comp_expr.subs(sub_map, simultaneous=True)
                phase_component_exprs[comp] = sp.simplify(comp_expr)
            self.reduced_phase_component_exprs[ph] = phase_component_exprs

            if build_phase_gibbs:
                gm_expr = _sympy_from_symengine(pe.GM_expr_se).subs(site_fraction_subs)
                gm_expr = _freeze_TPR_and_collapse(gm_expr, T_value, P_value, R_GAS)
                if sub_map:
                    gm_expr = gm_expr.subs(sub_map, simultaneous=True)
                self.reduced_phase_gibbs_exprs[ph] = gm_expr

    def _update_composition_hull_metadata(
        self,
        *,
        X_target: Dict[str, float],
        N_total: float,
        composition_hull_mode: str,
    ) -> None:
        """Persist reduced binary hull metadata for attainable-composition pruning."""
        self.composition_hull_metadata = None
        if composition_hull_mode == "off":
            return
        if composition_hull_mode != "binary_attainable":
            raise ValueError(
                f"Unsupported composition_hull_mode {composition_hull_mode!r}. "
                "Expected 'binary_attainable' or 'off'."
            )
        nonvacant_components = getattr(self, "nonvacant_components", None)
        if nonvacant_components is None or len(nonvacant_components) != 2:
            return
        target_items = {name.upper(): float(value) for name, value in X_target.items()}
        if len(target_items) != 1:
            return
        target_component, target_value = next(iter(target_items.items()))
        if target_component not in nonvacant_components:
            return
        if not self.reduced_phase_amount_exprs or not self.reduced_phase_component_exprs:
            return
        self.composition_hull_metadata = CompositionHullMetadata(
            target_component=target_component,
            target_value=target_value,
            total_amount=float(N_total),
            phase_names=tuple(self.phases),
        )

    def _append_phase_rule_constraints(
        self,
        *,
        phase_rule_mode: str,
    ) -> None:
        """Append general fixed-(T,P) Gibbs phase-rule hard constraints."""
        if phase_rule_mode == "off":
            return
        if phase_rule_mode != "generic_hard":
            raise ValueError(
                f"Unsupported phase_rule_mode {phase_rule_mode!r}. "
                "Expected 'generic_hard' or 'off'."
            )
        if not self.reduced_phase_amount_exprs:
            return

        max_active_phases = len(self.nonvacant_components)
        subset_size = max_active_phases + 1
        if subset_size > len(self.phases):
            return

        for subset in combinations(self.phases, subset_size):
            expr = sp.Integer(1)
            for ph in subset:
                expr *= self.reduced_phase_amount_exprs[ph]
            self.deferred_constraints.append(sp.simplify(expr))
            self.deferred_constraint_names.append(
                f"phase_rule:generic_hard:{'+'.join(subset)}"
            )
            self.deferred_constraint_senses.append("eq")

    def _append_binary_pairwise_structure_cuts(
        self,
        *,
        X_target: Dict[str, float],
    ) -> None:
        """Append binary pairwise same-side composition cuts in reduced coordinates."""
        nonvacant_components = getattr(self, "nonvacant_components", None)
        if nonvacant_components is None or len(nonvacant_components) != 2:
            return
        target_items = {name.upper(): float(value) for name, value in X_target.items()}
        if len(target_items) != 1:
            return
        target_component, target_value = next(iter(target_items.items()))
        if not self.reduced_phase_amount_exprs or not self.reduced_phase_component_exprs:
            return
        if any(
            target_component not in self.reduced_phase_component_exprs.get(phase, {})
            for phase in self.phases
        ):
            return

        target_value_expr = sp.Float(target_value)
        for left_phase, right_phase in combinations(self.phases, 2):
            left_amount = self.reduced_phase_amount_exprs[left_phase]
            right_amount = self.reduced_phase_amount_exprs[right_phase]
            left_comp = self.reduced_phase_component_exprs[left_phase][target_component]
            right_comp = self.reduced_phase_component_exprs[right_phase][target_component]
            expr = sp.simplify(
                left_amount
                * right_amount
                * (left_comp - target_value_expr)
                * (right_comp - target_value_expr)
            )
            self.deferred_constraints.append(expr)
            self.deferred_constraint_names.append(
                "pairwise_structure:binary_same_side:"
                f"{target_component}:{left_phase}+{right_phase}"
            )
            self.deferred_constraint_senses.append("le")

    def _constraint_substitutions_fixedTP(
        self,
        T_value: float,
        P_value: float,
        X_target: Dict[str, float],
        N_total: float = 1.0,
        include_total_amount: bool = True,
        elimination_policy: str = "conservative",
        elimination_limits: Optional[Any] = None,
        phase_rule_mode: str = "generic_hard",
        composition_hull_mode: str = "binary_attainable",
        objective_relaxation_mode: str = "off",
    ) -> Tuple[Dict[sp.Symbol, sp.Expr], List[sp.Symbol], List[sp.Symbol], List[str]]:
        """Collect conservative symbolic substitutions for fixed-state equalities."""
        eq_exprs, symbols, eq_names, n_mb = self._build_equality_constraints_sympy_fixedTP(
            T_value,
            P_value,
            X_target,
            N_total=N_total,
            include_total_amount=include_total_amount,
        )
        limits = self._resolve_elimination_limits(elimination_policy, elimination_limits)
        self.elimination_report = []

        symbol_set = set(symbols)
        sub_map: Dict[sp.Symbol, sp.Expr] = {}
        used_eq_indices: set[int] = set()

        for eq_idx in range(n_mb, len(eq_exprs)):
            eq_name = eq_names[eq_idx]
            if not self._is_internal_constraint_name(eq_name):
                continue

            reduced_eq = self._reduced_constraint_expr(eq_exprs[eq_idx], sub_map)
            if reduced_eq == 0:
                used_eq_indices.add(eq_idx)
                continue

            target = self._choose_internal_constraint_target(reduced_eq)
            if target is None:
                self._record_elimination_decision(
                    eq_name,
                    None,
                    "internal_normalization",
                    "deferred",
                    "deferred_non_affine_rhs",
                )
                continue

            rhs, reason = self._solve_affine_target(reduced_eq, target, symbol_set)
            if reason is not None:
                self._record_elimination_decision(
                    eq_name,
                    target,
                    "internal_normalization",
                    "deferred",
                    reason,
                )
                continue

            sub_map[target] = rhs
            used_eq_indices.add(eq_idx)
            self._record_elimination_decision(
                eq_name,
                target,
                "internal_normalization",
                "accepted",
                "accepted_internal_affine",
            )

        total_amount_target = sp.Symbol(f"n_{self.phases[-1]}") if self.phases else None
        for eq_idx, eq_name in enumerate(eq_names):
            if not self._is_total_amount_name(eq_name):
                continue

            reduced_eq = self._reduced_constraint_expr(eq_exprs[eq_idx], sub_map)
            if reduced_eq == 0:
                used_eq_indices.add(eq_idx)
                break

            reason: Optional[str] = None
            if total_amount_target is None:
                reason = "deferred_solver_budget"
            else:
                rhs, reason = self._solve_affine_target(
                    reduced_eq,
                    total_amount_target,
                    symbol_set,
                )
                if reason is None:
                    remaining_symbols = [s for s in symbols if s != total_amount_target]
                    reason = self._rhs_acceptance_reason(
                        rhs,
                        remaining_symbols,
                        limits.max_rhs_ops,
                        limits.max_rhs_symbols,
                    )

            if reason is not None:
                self._record_elimination_decision(
                    eq_name,
                    total_amount_target,
                    "total_amount",
                    "deferred",
                    reason,
                )
                break

            sub_map[total_amount_target] = rhs
            used_eq_indices.add(eq_idx)
            self._record_elimination_decision(
                eq_name,
                total_amount_target,
                "total_amount",
                "accepted",
                "accepted_total_amount",
            )
            break

        active_indices, active_eq_exprs, active_names = self._remaining_constraint_system(
            eq_exprs,
            eq_names,
            used_eq_indices,
            sub_map,
        )

        if not limits.allow_mass_balance_elimination:
            for eq_name in active_names:
                if self._is_mass_balance_name(eq_name):
                    self._record_elimination_decision(
                        eq_name,
                        None,
                        "mass_balance_policy",
                        "deferred",
                        "deferred_mass_balance_policy",
                    )
        elif active_eq_exprs:
            fallback_pass = "small_affine_system"
            can_attempt = True
            n_mass_balance_active = sum(
                1 for name in active_names
                if self._is_mass_balance_name(name) or self._is_total_amount_name(name)
            )
            targets: List[sp.Symbol] = []
            target_to_active_eq_idx: Dict[sp.Symbol, int] = {}

            if len(active_eq_exprs) > limits.max_affine_system_size:
                can_attempt = False
            elif not all(
                self._is_affine_in_symbols(eq_expr, symbols)
                for eq_expr in active_eq_exprs
            ):
                can_attempt = False
            else:
                targets, target_to_active_eq_idx = self._choose_elimination_targets(
                    active_eq_exprs,
                    symbols,
                    n_mass_balance_active,
                )
                if not targets or len(targets) > limits.max_affine_system_size:
                    can_attempt = False

            if not can_attempt:
                for eq_name in active_names:
                    self._record_elimination_decision(
                        eq_name,
                        None,
                        fallback_pass,
                        "deferred",
                        "deferred_solver_budget",
                    )
            else:
                fallback_subs: Dict[sp.Symbol, sp.Expr] = {}
                fallback_reason: Optional[str] = None
                try:
                    matrix, vector = sp.linear_eq_to_matrix(active_eq_exprs, targets)
                    solutions = sp.linsolve((matrix, vector), targets)
                except (sp.PolynomialError, ValueError):
                    solutions = sp.EmptySet

                if not solutions or len(solutions) != 1:
                    fallback_reason = "deferred_solver_budget"
                else:
                    solution = next(iter(solutions))
                    extra_params = set()
                    for rhs in solution:
                        extra_params.update(rhs.free_symbols.difference(symbol_set))
                    if extra_params:
                        fallback_reason = "deferred_solver_budget"
                    else:
                        target_set = set(targets)
                        remaining_symbols = [s for s in symbols if s not in target_set]
                        for target, rhs in zip(targets, solution):
                            rhs = sp.simplify(rhs)
                            if target_set.intersection(rhs.free_symbols):
                                fallback_reason = "deferred_solver_budget"
                                break
                            reason = self._rhs_acceptance_reason(
                                rhs,
                                remaining_symbols,
                                limits.mass_balance_max_rhs_ops,
                                limits.mass_balance_max_rhs_symbols,
                            )
                            if reason is not None:
                                fallback_reason = reason
                                break
                            fallback_subs[target] = rhs

                if fallback_reason is not None:
                    for target, active_eq_idx in target_to_active_eq_idx.items():
                        eq_name = active_names[active_eq_idx]
                        self._record_elimination_decision(
                            eq_name,
                            target,
                            fallback_pass,
                            "deferred",
                            fallback_reason,
                        )
                else:
                    for target, rhs in fallback_subs.items():
                        sub_map[target] = rhs
                        active_eq_idx = target_to_active_eq_idx[target]
                        used_eq_indices.add(active_indices[active_eq_idx])
                        self._record_elimination_decision(
                            active_names[active_eq_idx],
                            target,
                            fallback_pass,
                            "accepted",
                            "accepted_small_affine_system",
                        )

        _active_indices, deferred_exprs, deferred_names = self._remaining_constraint_system(
            eq_exprs,
            eq_names,
            used_eq_indices,
            sub_map,
        )

        self.reduced_balance_equalities = list(deferred_exprs)
        self.reduced_balance_equality_names = list(deferred_names)
        self.deferred_constraints = list(deferred_exprs)
        self.deferred_constraint_names = list(deferred_names)
        self.deferred_constraint_senses = ["eq"] * len(deferred_exprs)
        # Backward compatibility with existing debug prints/call sites (names).
        self._deferred_constraint_targets = deferred_names
        # For eliminated phase amounts, preserve only the induced nonnegativity
        # constraint in reduced coordinates. For example, eliminating
        # n_BCC = 1 - n_FCC - n_LIQUID adds n_FCC + n_LIQUID - 1 <= 0.
        eliminated = [s for s in symbols if s in sub_map]
        for s in eliminated:
            if not str(s).startswith("n_"):
                continue
            rhs = sp.simplify(sub_map[s])
            self.deferred_constraints.append(sp.simplify(-rhs))
            self.deferred_constraint_names.append(
                f"eliminated_phase_amount:0<={_sanitize_name(str(s))}"
            )
            self.deferred_constraint_senses.append("le")
        self._update_reduced_phase_metadata(
            sub_map=sub_map,
            T_value=T_value,
            P_value=P_value,
            objective_relaxation_mode=objective_relaxation_mode,
        )
        self._update_composition_hull_metadata(
            X_target=X_target,
            N_total=N_total,
            composition_hull_mode=composition_hull_mode,
        )
        self._append_phase_rule_constraints(phase_rule_mode=phase_rule_mode)
        self._append_binary_pairwise_structure_cuts(X_target=X_target)
        return sub_map, symbols, eliminated, eq_names

    def _ordered_symbols_from_free(
        self,
        free_symbols: set[sp.Symbol],
        symbols: List[sp.Symbol],
        order_names: List[str],
        excluded: Optional[set[str]] = None,
    ) -> Tuple[List[sp.Symbol], List[str]]:
        """
        Build deterministic ordered symbols from expr.free_symbols using sanitized
        symbol-name matching against decision-variable order.
        """
        excluded = excluded or set()
        free_by_name: Dict[str, sp.Symbol] = {_sanitize_name(str(s)): s for s in free_symbols}

        ordered_symbols: List[sp.Symbol] = []
        ordered_names: List[str] = []
        used_names: set[str] = set()

        for s, nm in zip(symbols, order_names):
            key = _sanitize_name(str(s))
            if key in excluded or key in used_names:
                continue
            if key in free_by_name:
                ordered_symbols.append(free_by_name[key])
                ordered_names.append(nm)
                used_names.add(key)

        # Any remaining free symbols not present in decision ordering:
        remaining = sorted(
            [s for s in free_symbols if _sanitize_name(str(s)) not in used_names and _sanitize_name(str(s)) not in excluded],
            key=lambda ss: _sanitize_name(str(ss)),
        )
        for s in remaining:
            ordered_symbols.append(s)
            ordered_names.append(str(s))

        return ordered_symbols, ordered_names

    def gibbs_energy_sympy_fixedTP(
        self,
        T_value: float,
        P_value: float,
        X_target: Optional[Dict[str, float]] = None,
        N_total: float = 1.0,
        include_total_amount: bool = True,
        eliminate_constraints: bool = True,
        elimination_policy: str = "conservative",
        elimination_limits: Optional[Any] = None,
        phase_rule_mode: str = "generic_hard",
        composition_hull_mode: str = "binary_attainable",
        objective_relaxation_mode: str = "off",
    ) -> Tuple[sp.Expr, List[sp.Symbol], List[str]]:
        """Build the reduced symbolic Gibbs objective at fixed ``T`` and ``P``."""
        n_syms, y_syms_by_phase, symbols, order_names = self._decision_symbols()
        G_total = sp.Integer(0)

        for ph in self.phases:
            pe = self.phase_exprs[ph]
            GM_sym = _sympy_from_symengine(pe.GM_expr_se)
            # Substitute site fraction symbols (keep them symbolic)
            sub_map: Dict[sp.Expr, Any] = {}
            for yv, ys in zip(pe.y_vars, y_syms_by_phase[ph]):
                sub_map[sp.Symbol(_sanitize_name(str(yv)))] = ys
            GM_sym = GM_sym.subs(sub_map)

            # Freeze T,P,R and collapse Piecewise
            GM_sym = _freeze_TPR_and_collapse(GM_sym, T_value, P_value, R_GAS)

            G_total += n_syms[ph] * GM_sym

        if eliminate_constraints and X_target is not None:
            sub_map, _all_symbols, eliminated, _ = self._constraint_substitutions_fixedTP(
                T_value,
                P_value,
                X_target,
                N_total=N_total,
                include_total_amount=include_total_amount,
                elimination_policy=elimination_policy,
                elimination_limits=elimination_limits,
                phase_rule_mode=phase_rule_mode,
                composition_hull_mode=composition_hull_mode,
                objective_relaxation_mode=objective_relaxation_mode,
            )
            if sub_map:
                G_total = G_total.subs(sub_map, simultaneous=True)
                eliminated_names = {_sanitize_name(str(s)) for s in eliminated}
                remaining, remaining_names = self._ordered_symbols_from_free(
                    G_total.free_symbols,
                    symbols,
                    order_names,
                    excluded=eliminated_names,
                )
                return G_total, remaining, remaining_names
        remaining, remaining_names = self._ordered_symbols_from_free(
            G_total.free_symbols, symbols, order_names
        )
        return G_total, remaining, remaining_names

    def gibbs_energy_python_fixedTP(
        self,
        T_value: float,
        P_value: float,
        X_target: Optional[Dict[str, float]] = None,
        N_total: float = 1.0,
        include_total_amount: bool = True,
        eliminate_constraints: bool = True,
        elimination_policy: str = "conservative",
        elimination_limits: Optional[Any] = None,
        phase_rule_mode: str = "generic_hard",
        composition_hull_mode: str = "binary_attainable",
        objective_relaxation_mode: str = "off",
        modules=None,
    ) -> Tuple[Callable[[Any], Any], sp.Expr, List[str]]:
        """Compile the fixed-state Gibbs objective into a torch-callable function.

        Returns the callable objective, the reduced symbolic expression, and the
        reduced decision-vector ordering used by that callable.
        """
        G_sym, symbols, order_names = self.gibbs_energy_sympy_fixedTP(
            T_value,
            P_value,
            X_target=X_target,
            N_total=N_total,
            include_total_amount=include_total_amount,
            eliminate_constraints=eliminate_constraints,
            elimination_policy=elimination_policy,
            elimination_limits=elimination_limits,
            phase_rule_mode=phase_rule_mode,
            composition_hull_mode=composition_hull_mode,
            objective_relaxation_mode=objective_relaxation_mode,
        )
        G_fn = self._compile_scalar_from_sympy(G_sym, symbols, modules=modules)
        return G_fn, G_sym, order_names
