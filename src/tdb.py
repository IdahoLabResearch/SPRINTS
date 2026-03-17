from __future__ import annotations

import sympy as sp

from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable, Sequence, Optional, Any

from pycalphad import Database, Model, variables as v
from sympy.core.relational import Relational
from sympy.logic.boolalg import BooleanTrue, BooleanFalse
import torch

def _piecewise_torch(*pairs):
    """SymPy Piecewise adapter using torch.where semantics."""
    expr0, _cond0 = pairs[-1]
    out = expr0
    for expr_i, cond_i in reversed(pairs[:-1]):
        out = torch.where(cond_i, expr_i, out)
    return out

TORCH_MODULES_FOR_LAMBDIFY = {
    # unary
    "Abs": torch.abs,
    "sin": torch.sin,
    "cos": torch.cos,
    "log": torch.log,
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


# ============================================================
# Main class
# ============================================================

class CalphadGibbsProblem:
    """
    Builds fixed-(T,P) Gibbs energy from a TDB via PyCalphad.
    Equality constraints (mass balance + internal constraints) are solved
    symbolically and substituted into Gibbs to eliminate design variables.

    Key implementation changes vs prior version:
      - NO sp.simplify anywhere in build path (avoids hangs)
      - Freeze T,P,R numerically and collapse Piecewise to the active branch
      - lambdify uses provided symbol ordering
      - explicit constraint callables are removed from the optimization path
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

    def _compile_scalar_from_sympy(self, expr: sp.Expr, symbols: List[sp.Symbol], modules=None):
        """
        Compile scalar expression to f(x) using deterministic ordering driven by
        expr.free_symbols, aligned to `symbols` when possible.
        """
        expr = self._normalize_for_lambdify(expr)
        free_syms = expr.free_symbols
        ordered_symbols = [s for s in symbols if s in free_syms]
        # Fallback: include any remaining free symbols deterministically.
        missing = sorted((s for s in free_syms if s not in set(ordered_symbols)), key=lambda s: str(s))
        ordered_symbols.extend(missing)

        f = sp.lambdify(ordered_symbols, expr, modules=self._lambdify_modules(modules))
        nvars = len(ordered_symbols)

        def wrapped(x):
            """Evaluate the compiled scalar expression on the project's vector layout."""
            args = [x[i] for i in range(nvars)]
            return f(*args)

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

    def _collect_safe_linear_single_eq_subs(
        self,
        eq_exprs: List[sp.Expr],
        symbols: List[sp.Symbol],
        allowed_targets: Optional[set[sp.Symbol]] = None,
        excluded: Optional[set[sp.Symbol]] = None,
    ) -> Tuple[Dict[sp.Symbol, sp.Expr], Dict[sp.Symbol, int]]:
        """
        Collect safe substitutions from single affine equations eq=0.
        Useful fallback when multi-equation solve skips an otherwise valid
        elimination (e.g. n1 + n2 - 1 = 0 -> n1 = 1 - n2).
        """
        excluded = excluded or set()
        allowed_targets = allowed_targets or set(symbols)
        symbol_set = set(symbols)
        sub_map: Dict[sp.Symbol, sp.Expr] = {}
        source_eq_idx: Dict[sp.Symbol, int] = {}

        for eq_idx, eq in enumerate(eq_exprs):
            expr = sp.expand(sp.simplify(eq))
            if expr == 0:
                continue

            try:
                poly = sp.Poly(expr, *symbols, domain="EX")
            except sp.PolynomialError:
                continue
            if poly.total_degree() != 1:
                continue

            coeffs = {s: sp.simplify(expr.coeff(s)) for s in symbols if sp.simplify(expr.coeff(s)) != 0}
            if not coeffs:
                continue

            const_term = sp.simplify(expr - sum(coeffs[s] * s for s in coeffs))
            if any(sym in const_term.free_symbols for sym in coeffs):
                continue

            candidates = sorted(
                [s for s in coeffs.keys() if s in allowed_targets],
                key=lambda s: (0 if coeffs[s] in (1, -1) else 1, str(s)),
            )
            for target in candidates:
                if target in excluded or target in sub_map:
                    continue
                rhs = -const_term
                for s, c in coeffs.items():
                    if s != target:
                        rhs -= c * s
                rhs = sp.simplify(rhs / coeffs[target])
                if self._has_symbolic_denominator(rhs, symbol_set):
                    continue
                sub_map[target] = rhs
                source_eq_idx[target] = eq_idx
                break

        return sub_map, source_eq_idx

    def _constraint_substitutions_fixedTP(
        self,
        T_value: float,
        P_value: float,
        X_target: Dict[str, float],
        N_total: float = 1.0,
        include_total_amount: bool = True,
    ) -> Tuple[Dict[sp.Symbol, sp.Expr], List[sp.Symbol], List[sp.Symbol], List[str]]:
        """Solve and collect safe symbolic substitutions for fixed-state equalities."""
        eq_exprs, symbols, eq_names, n_mb = self._build_equality_constraints_sympy_fixedTP(
            T_value,
            P_value,
            X_target,
            N_total=N_total,
            include_total_amount=include_total_amount,
        )
        targets, target_to_eq_idx = self._choose_elimination_targets(eq_exprs, symbols, n_mb)
        if not targets:
            return {}, symbols, [], eq_names
        solutions = sp.solve(
            eq_exprs,
            targets,
            dict=True,
            simplify=True,
            rational=False,
        )
        if not solutions:
            raise ValueError("Unable to solve equality constraints for variable elimination.")

        symbol_set = set(symbols)
        sol0 = solutions[0]
        sub_map: Dict[sp.Symbol, sp.Expr] = {}
        deferred_symbols: List[sp.Symbol] = []
        used_eq_indices: set[int] = set()
        for s in targets:
            if s not in sol0:
                deferred_symbols.append(s)
                continue
            rhs = sp.simplify(sol0[s])
            if self._has_symbolic_denominator(rhs, symbol_set):
                deferred_symbols.append(s)
                continue
            sub_map[s] = rhs
            eq_idx = target_to_eq_idx.get(s)
            if eq_idx is not None and 0 <= eq_idx < len(eq_names):
                used_eq_indices.add(eq_idx)
        # Fallback: recover safe single-equation linear eliminations that can be
        # missed by coupled solve outputs (e.g. n_a + n_b = 1).
        deferred_set = set(deferred_symbols)
        linear_fallback, fallback_eq_idx = self._collect_safe_linear_single_eq_subs(
            eq_exprs=eq_exprs,
            symbols=symbols,
            allowed_targets=deferred_set,
            excluded=set(sub_map.keys()),
        )
        for s, rhs in linear_fallback.items():
            if s in sub_map:
                continue
            sub_map[s] = rhs
            eq_idx = fallback_eq_idx.get(s)
            if eq_idx is not None and 0 <= eq_idx < len(eq_names):
                used_eq_indices.add(eq_idx)
            if s in deferred_symbols:
                deferred_symbols.remove(s)

        eliminated = [s for s in targets if s in sub_map]
        deferred_indices = [i for i in range(len(eq_names)) if i not in used_eq_indices]
        deferred_names = [eq_names[i] for i in deferred_indices]
        deferred_exprs = [
            sp.simplify(eq_exprs[i].subs(sub_map, simultaneous=True))
            for i in deferred_indices
        ]

        self.deferred_constraints = deferred_exprs
        self.deferred_constraint_names = deferred_names
        self.deferred_constraint_senses = ["eq"] * len(deferred_exprs)
        # Backward compatibility with existing debug prints/call sites (names).
        self._deferred_constraint_targets = deferred_names
        # For eliminated phase amounts, preserve only the induced nonnegativity
        # constraint in reduced coordinates. For example, eliminating
        # n_BCC = 1 - n_FCC - n_LIQUID adds n_FCC + n_LIQUID - 1 <= 0.
        for s in eliminated:
            if not str(s).startswith("n_"):
                continue
            rhs = sp.simplify(sub_map[s])
            self.deferred_constraints.append(sp.simplify(-rhs))
            self.deferred_constraint_names.append(
                f"eliminated_phase_amount:0<={_sanitize_name(str(s))}"
            )
            self.deferred_constraint_senses.append("le")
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
            )
            if sub_map:
                G_total = G_total.subs(sub_map)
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
        )
        G_fn = self._compile_scalar_from_sympy(G_sym, symbols, modules=modules)
        return G_fn, G_sym, order_names
