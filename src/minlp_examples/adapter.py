"""Generic adapter for official MINLPLib Pyomo-exported benchmark files."""
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
from __future__ import annotations

import ast
import importlib.util
import math
import types
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import sympy as sp
import torch

from interval_analysis import IntervalTensor
from utilities.utils import create_tensor_tuple, stack_symbolic_outputs

PACKAGE_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PACKAGE_ROOT / "models"
SOLUTIONS_DIR = PACKAGE_ROOT / "solutions"


@dataclass(frozen=True)
class VariableSpec:
    name: str
    kind: str
    lower: float | None
    upper: float | None
    initialize: float | None


@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    sense: str
    lhs_expr: ast.AST
    rhs_expr: ast.AST


@dataclass(frozen=True)
class EqualitySubstitution:
    constraint_name: str
    variable_name: str
    expression: str


@dataclass(frozen=True)
class ParsedMinlplibModel:
    name: str
    source_path: Path
    variable_specs: tuple[VariableSpec, ...]
    objective_sense: str
    objective_expr: ast.AST
    constraints: tuple[ConstraintSpec, ...]

    @property
    def variable_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.variable_specs)

    @property
    def integer_indices(self) -> tuple[int, ...]:
        return tuple(
            idx
            for idx, spec in enumerate(self.variable_specs)
            if spec.kind in {"binary", "integer"}
        )

    @property
    def lower_bounds(self) -> tuple[float, ...]:
        values: list[float] = []
        for spec in self.variable_specs:
            if spec.lower is None or not math.isfinite(spec.lower):
                raise ValueError(
                    f"{self.name!r} has no finite lower bound for variable {spec.name!r}."
                )
            values.append(float(spec.lower))
        return tuple(values)

    @property
    def upper_bounds(self) -> tuple[float, ...]:
        values: list[float] = []
        for spec in self.variable_specs:
            if spec.upper is None or not math.isfinite(spec.upper):
                raise ValueError(
                    f"{self.name!r} has no finite upper bound for variable {spec.name!r}."
                )
            values.append(float(spec.upper))
        return tuple(values)

    @property
    def equality_constraint_count(self) -> int:
        return sum(1 for spec in self.constraints if spec.sense == "eq")


@dataclass(frozen=True)
class LoadedMinlplibProblem:
    name: str
    parsed_model: ParsedMinlplibModel
    instance_url: str
    pyomo_url: str
    solution_url: str
    problem_type: str
    objective_operands: tuple[str, ...]
    variable_names: tuple[str, ...]
    full_variable_names: tuple[str, ...]
    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    integer_indices: tuple[int, ...]
    interval_cost: Callable
    constraints: Callable | None
    constraint_names: tuple[str, ...]
    full_constraint_count: int
    equality_constraint_count: int
    eliminated_variable_names: tuple[str, ...]
    equality_substitutions: tuple[EqualitySubstitution, ...]
    known_solution_values: tuple[float, ...] | None
    known_full_solution_values: tuple[float, ...] | None
    known_official_objective: float | None
    known_minimization_objective: float | None
    reconstruct_full_point: Callable[[object], object]
    pyomo_model_builder: Callable[[], object]


@dataclass(frozen=True)
class ReducedModelArtifacts:
    variable_specs: tuple[VariableSpec, ...]
    objective_code: types.CodeType
    constraint_codes: tuple[types.CodeType, ...]
    constraint_names: tuple[str, ...]
    eliminated_variable_names: tuple[str, ...]
    equality_substitutions: tuple[EqualitySubstitution, ...]
    reconstruct_codes: tuple[tuple[str, types.CodeType], ...]


def _sqrt(value):
    if isinstance(value, IntervalTensor):
        return value.sqrt()
    return torch.sqrt(value)


def _exp(value):
    if isinstance(value, IntervalTensor):
        return value.exp()
    return torch.exp(value)


def _log(value):
    if isinstance(value, IntervalTensor):
        return value.log()
    return torch.log(value)


def _log10(value):
    return _log(value) / math.log(10.0)


def _sin(value):
    if isinstance(value, IntervalTensor):
        return value.sin()
    return torch.sin(value)


def _cos(value):
    if isinstance(value, IntervalTensor):
        return value.cos()
    return torch.cos(value)


def _tanh(value):
    if isinstance(value, IntervalTensor):
        return value.tanh()
    return torch.tanh(value)


SAFE_EVAL_GLOBALS: dict[str, object] = {
    "__builtins__": {},
    "Abs": abs,
    "abs": abs,
    "cos": _cos,
    "exp": _exp,
    "log": _log,
    "log10": _log10,
    "pi": math.pi,
    "sin": _sin,
    "sqrt": _sqrt,
    "tanh": _tanh,
    "torch": torch,
}

SYMPY_PARSE_GLOBALS: dict[str, object] = {
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "cos": sp.cos,
    "exp": sp.exp,
    "log": sp.log,
    "log10": lambda value: sp.log(value, 10),
    "pi": sp.pi,
    "sin": sp.sin,
    "sqrt": sp.sqrt,
    "tanh": sp.tanh,
}


def _literal_or_none(node: ast.AST | None) -> float | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if node.value is None:
            return None
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _literal_or_none(node.operand)
        return None if value is None else -value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        value = _literal_or_none(node.operand)
        return None if value is None else value
    raise ValueError(f"Unsupported literal expression: {ast.dump(node)}")


def _extract_call_keyword(call: ast.Call, name: str) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _extract_var_kind(call: ast.Call) -> str:
    within = _extract_call_keyword(call, "within")
    if within is None:
        return "continuous"
    if isinstance(within, ast.Name):
        if within.id == "Binary":
            return "binary"
        if within.id == "Integers":
            return "integer"
        if within.id == "Reals":
            return "continuous"
    raise ValueError(f"Unsupported variable domain: {ast.dump(within)}")


def _extract_var_bounds(call: ast.Call) -> tuple[float | None, float | None]:
    bounds = _extract_call_keyword(call, "bounds")
    if bounds is None:
        return None, None
    if not isinstance(bounds, ast.Tuple) or len(bounds.elts) != 2:
        raise ValueError(f"Unsupported bounds expression: {ast.dump(bounds)}")
    return _literal_or_none(bounds.elts[0]), _literal_or_none(bounds.elts[1])


def _extract_objective_sense(call: ast.Call) -> str:
    sense = _extract_call_keyword(call, "sense")
    if sense is None:
        return "minimize"
    if isinstance(sense, ast.Name) and sense.id in {"minimize", "maximize"}:
        return sense.id
    raise ValueError(f"Unsupported objective sense: {ast.dump(sense)}")


class _PyomoExprTransformer(ast.NodeTransformer):
    """Rewrite ``m.x1`` references into plain local variable names."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "m":
            return ast.copy_location(ast.Name(id=node.attr, ctx=ast.Load()), node)
        return node


def _rewrite_expression_ast(node: ast.AST) -> ast.AST:
    cloned = ast.parse(ast.unparse(node), mode="eval").body
    rewritten = _PyomoExprTransformer().visit(cloned)
    ast.fix_missing_locations(rewritten)
    return rewritten


def _compile_expression(node: ast.AST, *, filename: str) -> types.CodeType:
    expression = ast.Expression(body=_rewrite_expression_ast(node))
    ast.fix_missing_locations(expression)
    return compile(expression, filename=filename, mode="eval")


def _extract_constraint_specs(
    *,
    name: str,
    expr_node: ast.AST,
) -> tuple[ConstraintSpec, ...]:
    if not isinstance(expr_node, ast.Compare):
        raise ValueError(f"Constraint {name!r} does not use a comparison expression.")
    if len(expr_node.ops) != 1 or len(expr_node.comparators) != 1:
        raise ValueError(f"Constraint {name!r} is chained; this adapter expects one comparator.")

    lhs_expr = _rewrite_expression_ast(expr_node.left)
    rhs_expr = _rewrite_expression_ast(expr_node.comparators[0])
    operator = expr_node.ops[0]
    if isinstance(operator, ast.Eq):
        return (ConstraintSpec(name=name, sense="eq", lhs_expr=lhs_expr, rhs_expr=rhs_expr),)
    if isinstance(operator, (ast.Lt, ast.LtE)):
        return (ConstraintSpec(name=name, sense="le", lhs_expr=lhs_expr, rhs_expr=rhs_expr),)
    if isinstance(operator, (ast.Gt, ast.GtE)):
        return (ConstraintSpec(name=name, sense="ge", lhs_expr=lhs_expr, rhs_expr=rhs_expr),)
    raise ValueError(f"Unsupported constraint operator for {name!r}: {ast.dump(operator)}")


@lru_cache(maxsize=None)
def parse_minlplib_pyomo_source(source_path: str | Path) -> ParsedMinlplibModel:
    path = Path(source_path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    variables: list[VariableSpec] = []
    objective_sense: str | None = None
    objective_expr: ast.AST | None = None
    constraints: list[ConstraintSpec] = []

    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Attribute):
            continue
        if not isinstance(target.value, ast.Name) or target.value.id != "m":
            continue
        target_name = target.attr
        if not isinstance(node.value, ast.Call):
            continue
        if isinstance(node.value.func, ast.Name):
            call_name = node.value.func.id
        else:
            continue

        if call_name == "Var":
            kind = _extract_var_kind(node.value)
            lower, upper = _extract_var_bounds(node.value)
            initialize = _literal_or_none(_extract_call_keyword(node.value, "initialize"))
            variables.append(
                VariableSpec(
                    name=target_name,
                    kind=kind,
                    lower=lower,
                    upper=upper,
                    initialize=initialize,
                )
            )
            continue

        if call_name == "Objective":
            objective_sense = _extract_objective_sense(node.value)
            objective_node = _extract_call_keyword(node.value, "expr")
            if objective_node is None:
                raise ValueError(f"Objective in {path.name!r} is missing an expr= keyword.")
            objective_expr = _rewrite_expression_ast(objective_node)
            continue

        if call_name == "Constraint":
            constraint_expr = _extract_call_keyword(node.value, "expr")
            if constraint_expr is None:
                raise ValueError(f"Constraint {target_name!r} is missing an expr= keyword.")
            constraints.extend(
                _extract_constraint_specs(
                    name=target_name,
                    expr_node=constraint_expr,
                )
            )

    if objective_sense is None or objective_expr is None:
        raise ValueError(f"Did not find an objective in {path}.")
    if not variables:
        raise ValueError(f"Did not find scalar variable declarations in {path}.")

    return ParsedMinlplibModel(
        name=path.stem,
        source_path=path,
        variable_specs=tuple(variables),
        objective_sense=objective_sense,
        objective_expr=objective_expr,
        constraints=tuple(constraints),
    )


def _eval_compiled_expression(
    code: types.CodeType,
    *,
    variable_names: tuple[str, ...],
    x,
):
    local_env = {name: value for name, value in zip(variable_names, x)}
    return eval(code, SAFE_EVAL_GLOBALS, local_env)


def _ast_to_sympy(node: ast.AST, *, variable_names: tuple[str, ...]) -> sp.Expr:
    local_env = {name: sp.Symbol(name) for name in variable_names}
    local_env.update(SYMPY_PARSE_GLOBALS)
    return sp.sympify(ast.unparse(node), locals=local_env, evaluate=False)


def _sympy_to_ast(expr: sp.Expr) -> ast.AST:
    source = sp.sstr(sp.simplify(expr), full_prec=True)
    return ast.parse(source, mode="eval").body


def _reduce_sympy_expr(expr: sp.Expr, substitutions: OrderedDict[sp.Symbol, sp.Expr]) -> sp.Expr:
    if substitutions:
        expr = expr.subs(dict(substitutions))
    return sp.simplify(expr)


def _expression_overlaps_zero(
    expr: sp.Expr,
    *,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
) -> bool:
    simplified = sp.simplify(expr)
    if simplified.is_number:
        return bool(simplified == 0)

    symbol_names = [
        name for name in variable_order if sp.Symbol(name) in simplified.free_symbols
    ]
    if not symbol_names:
        try:
            return bool(sp.simplify(simplified) == 0)
        except Exception:
            return True

    lower = torch.tensor(
        [[bounds_by_name[name][0] for name in symbol_names]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[bounds_by_name[name][1] for name in symbol_names]],
        dtype=torch.float64,
    )
    try:
        interval_value = _eval_compiled_expression(
            _compile_expression(_sympy_to_ast(simplified), filename="<interval_expr>"),
            variable_names=tuple(symbol_names),
            x=create_tensor_tuple(lower, upper),
        )
    except Exception:
        return True

    if isinstance(interval_value, IntervalTensor):
        overlaps = (interval_value.lower <= 0) & (interval_value.upper >= 0)
        return bool(torch.any(overlaps).item())
    if isinstance(interval_value, torch.Tensor):
        overlaps = (interval_value <= 0) & (interval_value >= 0)
        return bool(torch.any(overlaps).item())
    return float(interval_value) == 0.0


def _denominator_overlaps_zero(
    expr: sp.Expr,
    *,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
) -> bool:
    denominator = sp.simplify(sp.denom(sp.together(sp.simplify(expr))))
    if denominator == 1:
        return False
    return _expression_overlaps_zero(
        denominator,
        variable_order=variable_order,
        bounds_by_name=bounds_by_name,
    )


def _expression_evaluates_over_bounds(
    expr: sp.Expr,
    *,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
) -> bool:
    symbol_names = [
        name for name in variable_order if sp.Symbol(name) in expr.free_symbols
    ]
    if not symbol_names:
        try:
            sp.N(expr)
            return True
        except Exception:
            return False

    lower = torch.tensor(
        [[bounds_by_name[name][0] for name in symbol_names]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[bounds_by_name[name][1] for name in symbol_names]],
        dtype=torch.float64,
    )
    try:
        _eval_compiled_expression(
            _compile_expression(_sympy_to_ast(expr), filename="<bounds_expr>"),
            variable_names=tuple(symbol_names),
            x=create_tensor_tuple(lower, upper),
        )
    except Exception:
        return False
    return True


def _expression_is_nonpositive_over_bounds(
    expr: sp.Expr,
    *,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
    tolerance: float = 1e-12,
) -> bool:
    simplified = sp.simplify(expr)
    if simplified.is_number:
        return bool(float(simplified) <= tolerance)

    symbol_names = [
        name for name in variable_order if sp.Symbol(name) in simplified.free_symbols
    ]
    if not symbol_names:
        try:
            return bool(float(sp.N(simplified)) <= tolerance)
        except Exception:
            return False

    lower = torch.tensor(
        [[bounds_by_name[name][0] for name in symbol_names]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[bounds_by_name[name][1] for name in symbol_names]],
        dtype=torch.float64,
    )
    try:
        interval_value = _eval_compiled_expression(
            _compile_expression(_sympy_to_ast(simplified), filename="<nonpositive_expr>"),
            variable_names=tuple(symbol_names),
            x=create_tensor_tuple(lower, upper),
        )
    except Exception:
        return False

    if isinstance(interval_value, IntervalTensor):
        return bool(torch.all(interval_value.upper <= tolerance).item())
    if isinstance(interval_value, torch.Tensor):
        return bool(torch.all(interval_value <= tolerance).item())
    return float(interval_value) <= tolerance


def _substitutions_are_interval_safe(
    substitutions: OrderedDict[sp.Symbol, sp.Expr],
    *,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
    variable_specs_by_name: dict[str, VariableSpec],
    require_bound_safe_continuous_substitutions: bool = False,
) -> bool:
    eliminated_names = {symbol.name for symbol in substitutions}
    remaining_order = [name for name in variable_order if name not in eliminated_names]
    for target, rhs in substitutions.items():
        if not _expression_evaluates_over_bounds(
            rhs,
            variable_order=remaining_order,
            bounds_by_name=bounds_by_name,
        ):
            return False
        if _denominator_overlaps_zero(
            rhs,
            variable_order=remaining_order,
            bounds_by_name=bounds_by_name,
        ):
            return False
        if require_bound_safe_continuous_substitutions:
            variable_spec = variable_specs_by_name[target.name]
            depends_on_continuous_variables = any(
                variable_specs_by_name[symbol.name].kind == "continuous"
                for symbol in rhs.free_symbols
            )
            if variable_spec.kind == "continuous" and depends_on_continuous_variables:
                if variable_spec.lower is not None and math.isfinite(variable_spec.lower):
                    lower_residual = sp.simplify(sp.Float(variable_spec.lower) - rhs)
                    if not _expression_is_nonpositive_over_bounds(
                        lower_residual,
                        variable_order=remaining_order,
                        bounds_by_name=bounds_by_name,
                    ):
                        return False
                if variable_spec.upper is not None and math.isfinite(variable_spec.upper):
                    upper_residual = sp.simplify(rhs - sp.Float(variable_spec.upper))
                    if not _expression_is_nonpositive_over_bounds(
                        upper_residual,
                        variable_order=remaining_order,
                        bounds_by_name=bounds_by_name,
                    ):
                        return False
    return True


def _solve_affine_target(
    eq_expr: sp.Expr,
    *,
    target: sp.Symbol,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
) -> tuple[sp.Expr | None, str | None]:
    expr = sp.expand(sp.simplify(eq_expr))
    if target not in expr.free_symbols:
        return None, "deferred_non_affine_rhs"

    coeff = sp.simplify(expr.coeff(target))
    if coeff == 0 or target in coeff.free_symbols:
        return None, "deferred_non_affine_rhs"

    residual = sp.simplify(expr - coeff * target)
    if target in residual.free_symbols:
        return None, "deferred_non_affine_rhs"

    remaining_order = [name for name in variable_order if name != target.name]
    if _expression_overlaps_zero(
        coeff,
        variable_order=remaining_order,
        bounds_by_name=bounds_by_name,
    ):
        return None, "deferred_zero_overlapping_divisor"

    rhs = sp.simplify(-residual / coeff)
    if _denominator_overlaps_zero(
        rhs,
        variable_order=remaining_order,
        bounds_by_name=bounds_by_name,
    ):
        return None, "deferred_zero_overlapping_denominator"

    return rhs, None


def _solve_nonlinear_target(
    eq_expr: sp.Expr,
    *,
    target: sp.Symbol,
    variable_order: Sequence[str],
    bounds_by_name: dict[str, tuple[float, float]],
) -> tuple[sp.Expr | None, str | None]:
    if target not in eq_expr.free_symbols:
        return None, "deferred_non_affine_rhs"

    remaining_symbols = set(eq_expr.free_symbols) - {target}
    lower_bound, upper_bound = bounds_by_name[target.name]
    try:
        candidate_solutions = sp.solve(eq_expr, target, dict=False, simplify=True)
    except Exception:
        return None, "deferred_symbolic_solve_failed"

    if not candidate_solutions:
        return None, "deferred_symbolic_solve_failed"

    accepted_rhs: list[sp.Expr] = []
    for candidate in candidate_solutions:
        if isinstance(candidate, dict):
            candidate = candidate.get(target)
        if candidate is None:
            continue
        if isinstance(candidate, sp.Equality):
            if candidate.lhs == target:
                candidate = candidate.rhs
            elif candidate.rhs == target:
                candidate = candidate.lhs
            else:
                continue

        candidate = sp.simplify(candidate)
        if target in candidate.free_symbols:
            continue
        if not candidate.free_symbols.issubset(remaining_symbols):
            continue
        if candidate.has(sp.I, sp.zoo, sp.oo, -sp.oo, sp.nan):
            continue
        if candidate.has(sp.Piecewise):
            continue

        remaining_order = [name for name in variable_order if name != target.name]
        if not _expression_evaluates_over_bounds(
            candidate,
            variable_order=remaining_order,
            bounds_by_name=bounds_by_name,
        ):
            continue
        if _denominator_overlaps_zero(
            candidate,
            variable_order=remaining_order,
            bounds_by_name=bounds_by_name,
        ):
            continue

        lower_residual = sp.simplify(sp.Float(lower_bound) - candidate)
        upper_residual = sp.simplify(candidate - sp.Float(upper_bound))
        if not _expression_is_nonpositive_over_bounds(
            lower_residual,
            variable_order=remaining_order,
            bounds_by_name=bounds_by_name,
        ):
            continue
        if not _expression_is_nonpositive_over_bounds(
            upper_residual,
            variable_order=remaining_order,
            bounds_by_name=bounds_by_name,
        ):
            continue

        accepted_rhs.append(candidate)

    if len(accepted_rhs) != 1:
        return None, "deferred_ambiguous_nonlinear_rhs"

    return accepted_rhs[0], None


def _is_integer_valued_affine_expr(
    expr: sp.Expr,
    *,
    variable_specs_by_name: dict[str, VariableSpec],
) -> bool:
    free_symbols = tuple(sorted(expr.free_symbols, key=lambda symbol: symbol.name))
    if any(variable_specs_by_name[symbol.name].kind not in {"binary", "integer"} for symbol in free_symbols):
        return False

    try:
        expanded = sp.expand(expr)
        if free_symbols:
            poly = sp.Poly(expanded, *free_symbols, domain="QQ")
            if poly.total_degree() > 1:
                return False
            coefficients = poly.coeffs()
        else:
            coefficients = [sp.nsimplify(expanded)]
    except (sp.PolynomialError, TypeError, ValueError):
        return False

    return all(bool(sp.nsimplify(coefficient).is_integer) for coefficient in coefficients)


def _nonlinear_substitution_is_conservative_safe(
    expr: sp.Expr,
    *,
    variable_specs_by_name: dict[str, VariableSpec],
) -> bool:
    """Allow nonlinear elimination only when it depends on discrete variables.

    Solving continuous equalities into nonlinear expressions of other continuous
    variables can introduce sharp radicals/log branches that make interval
    bounds much looser than the original constrained form. We keep the
    nonlinear substitution path for expressions driven entirely by binary or
    integer variables, which still gives us useful reductions on discrete-only
    equalities without overaggressively rewriting models like ``ex1252``.
    """

    for symbol in expr.free_symbols:
        if variable_specs_by_name[symbol.name].kind not in {"binary", "integer"}:
            return False
    return True


def _build_reduced_model(
    parsed: ParsedMinlplibModel,
    *,
    require_bound_safe_continuous_substitutions: bool = False,
) -> ReducedModelArtifacts:
    variable_names = parsed.variable_names
    variable_specs_by_name = {spec.name: spec for spec in parsed.variable_specs}
    bounds_by_name = {
        name: (lower, upper)
        for name, lower, upper in zip(variable_names, parsed.lower_bounds, parsed.upper_bounds)
    }
    objective_sympy = _ast_to_sympy(parsed.objective_expr, variable_names=variable_names)
    constraint_sympy: list[tuple[ConstraintSpec, sp.Expr, sp.Expr]] = []
    for spec in parsed.constraints:
        lhs_sympy = _ast_to_sympy(spec.lhs_expr, variable_names=variable_names)
        rhs_sympy = _ast_to_sympy(spec.rhs_expr, variable_names=variable_names)
        constraint_sympy.append((spec, lhs_sympy, rhs_sympy))

    substitutions: OrderedDict[sp.Symbol, sp.Expr] = OrderedDict()
    substitution_steps: list[tuple[str, sp.Symbol]] = []
    eliminated_names: set[str] = set()

    for spec, lhs_sympy, rhs_sympy in constraint_sympy:
        if spec.sense != "eq":
            continue

        reduced_eq = _reduce_sympy_expr(lhs_sympy - rhs_sympy, substitutions)
        if reduced_eq == 0:
            continue

        for variable_spec in reversed(parsed.variable_specs):
            if variable_spec.name in eliminated_names:
                continue

            target = sp.Symbol(variable_spec.name)
            if target not in reduced_eq.free_symbols:
                continue

            used_nonlinear_solve = False
            rhs, _reason = _solve_affine_target(
                reduced_eq,
                target=target,
                variable_order=variable_names,
                bounds_by_name=bounds_by_name,
            )
            if rhs is None and variable_spec.kind == "continuous":
                used_nonlinear_solve = True
                rhs, _reason = _solve_nonlinear_target(
                    reduced_eq,
                    target=target,
                    variable_order=variable_names,
                    bounds_by_name=bounds_by_name,
                )
            if rhs is None:
                continue
            if used_nonlinear_solve and not _nonlinear_substitution_is_conservative_safe(
                rhs,
                variable_specs_by_name=variable_specs_by_name,
            ):
                continue

            candidate_substitutions: OrderedDict[sp.Symbol, sp.Expr] = OrderedDict()
            one_step = {target: rhs}
            for existing_target, existing_rhs in substitutions.items():
                candidate_substitutions[existing_target] = sp.simplify(
                    existing_rhs.subs(one_step)
                )
            candidate_substitutions[target] = sp.simplify(rhs)

            candidate_rhs = candidate_substitutions[target]
            if variable_spec.kind in {"binary", "integer"} and not _is_integer_valued_affine_expr(
                candidate_rhs,
                variable_specs_by_name=variable_specs_by_name,
            ):
                continue

            if not _substitutions_are_interval_safe(
                candidate_substitutions,
                variable_order=variable_names,
                bounds_by_name=bounds_by_name,
                variable_specs_by_name=variable_specs_by_name,
                require_bound_safe_continuous_substitutions=require_bound_safe_continuous_substitutions,
            ):
                continue

            substitutions = candidate_substitutions
            eliminated_names.add(variable_spec.name)
            substitution_steps.append((spec.name, target))
            break

    reduced_variable_specs = tuple(
        spec for spec in parsed.variable_specs if spec.name not in eliminated_names
    )
    reduced_objective = _reduce_sympy_expr(objective_sympy, substitutions)
    objective_code = _compile_expression(
        _sympy_to_ast(reduced_objective),
        filename=f"{parsed.source_path}:objective",
    )

    constraint_names: list[str] = []
    constraint_codes: list[types.CodeType] = []
    for spec, lhs_sympy, rhs_sympy in constraint_sympy:
        reduced_lhs = _reduce_sympy_expr(lhs_sympy, substitutions)
        reduced_rhs = _reduce_sympy_expr(rhs_sympy, substitutions)
        if spec.sense == "eq":
            normalized_residuals = (
                (f"{spec.name}_le", sp.simplify(reduced_lhs - reduced_rhs)),
                (f"{spec.name}_ge", sp.simplify(reduced_rhs - reduced_lhs)),
            )
        elif spec.sense == "le":
            normalized_residuals = ((spec.name, sp.simplify(reduced_lhs - reduced_rhs)),)
        elif spec.sense == "ge":
            normalized_residuals = ((spec.name, sp.simplify(reduced_rhs - reduced_lhs)),)
        else:
            raise ValueError(f"Unsupported constraint sense {spec.sense!r}.")

        for constraint_name, residual in normalized_residuals:
            if residual == 0:
                continue
            constraint_names.append(constraint_name)
            constraint_codes.append(
                _compile_expression(
                    _sympy_to_ast(residual),
                    filename=f"{parsed.source_path}:{constraint_name}",
                )
            )

    reconstruct_codes: list[tuple[str, types.CodeType]] = []
    equality_substitutions: list[EqualitySubstitution] = []
    substitution_lookup: dict[str, sp.Expr] = {}
    for constraint_name, target in substitution_steps:
        final_rhs = sp.simplify(substitutions[target])
        substitution_lookup[target.name] = final_rhs
        reconstruct_codes.append(
            (
                target.name,
                _compile_expression(
                    _sympy_to_ast(final_rhs),
                    filename=f"{parsed.source_path}:{target.name}:substitution",
                ),
            )
        )
        equality_substitutions.append(
            EqualitySubstitution(
                constraint_name=constraint_name,
                variable_name=target.name,
                expression=sp.sstr(final_rhs, full_prec=True),
            )
        )

    for spec in parsed.variable_specs:
        if spec.name not in eliminated_names:
            continue

        rhs = substitution_lookup[spec.name]
        if spec.lower is not None and math.isfinite(spec.lower):
            lower_residual = sp.simplify(sp.Float(spec.lower) - rhs)
            if lower_residual != 0:
                constraint_names.append(f"{spec.name}_lower_bound")
                constraint_codes.append(
                    _compile_expression(
                        _sympy_to_ast(lower_residual),
                        filename=f"{parsed.source_path}:{spec.name}:lower_bound",
                    )
                )
        if spec.upper is not None and math.isfinite(spec.upper):
            upper_residual = sp.simplify(rhs - sp.Float(spec.upper))
            if upper_residual != 0:
                constraint_names.append(f"{spec.name}_upper_bound")
                constraint_codes.append(
                    _compile_expression(
                        _sympy_to_ast(upper_residual),
                        filename=f"{parsed.source_path}:{spec.name}:upper_bound",
                    )
                )

    return ReducedModelArtifacts(
        variable_specs=reduced_variable_specs,
        objective_code=objective_code,
        constraint_codes=tuple(constraint_codes),
        constraint_names=tuple(constraint_names),
        eliminated_variable_names=tuple(item.variable_name for item in equality_substitutions),
        equality_substitutions=tuple(equality_substitutions),
        reconstruct_codes=tuple(reconstruct_codes),
    )


def _make_objective(
    *,
    variable_names: tuple[str, ...],
    objective_code: types.CodeType,
    objective_sense: str,
) -> Callable:
    objective_scale = 1.0 if objective_sense == "minimize" else -1.0

    def objective(x):
        if isinstance(x, torch.Tensor):
            values = tuple(x[idx] for idx in range(len(variable_names)))
        else:
            values = tuple(x)
        return objective_scale * _eval_compiled_expression(
            objective_code,
            variable_names=variable_names,
            x=values,
        )

    return objective


def _make_constraints(
    *,
    variable_names: tuple[str, ...],
    constraint_codes: tuple[types.CodeType, ...],
) -> Callable | None:
    if not constraint_codes:
        return None

    def constraints(x):
        if isinstance(x, torch.Tensor):
            values = tuple(x[idx] for idx in range(len(variable_names)))
        else:
            values = tuple(x)
        outputs = tuple(
            _eval_compiled_expression(code, variable_names=variable_names, x=values)
            for code in constraint_codes
        )
        return stack_symbolic_outputs(outputs, x)

    return constraints


def _make_reconstruct_full_point(
    *,
    full_variable_names: tuple[str, ...],
    reduced_variable_names: tuple[str, ...],
    reconstruct_codes: tuple[tuple[str, types.CodeType], ...],
) -> Callable[[object], object]:
    reconstruct_lookup = dict(reconstruct_codes)
    reduced_index = {name: idx for idx, name in enumerate(reduced_variable_names)}

    def reconstruct(x):
        if isinstance(x, torch.Tensor):
            reduced_values = tuple(x[idx] for idx in range(len(reduced_variable_names)))
            full_values = []
            for name in full_variable_names:
                if name in reduced_index:
                    full_values.append(reduced_values[reduced_index[name]])
                else:
                    full_values.append(
                        _eval_compiled_expression(
                            reconstruct_lookup[name],
                            variable_names=reduced_variable_names,
                            x=reduced_values,
                        )
                    )
            return torch.stack(full_values)

        reduced_values = tuple(x)
        full_values = []
        for name in full_variable_names:
            if name in reduced_index:
                full_values.append(reduced_values[reduced_index[name]])
            else:
                full_values.append(
                    _eval_compiled_expression(
                        reconstruct_lookup[name],
                        variable_names=reduced_variable_names,
                        x=reduced_values,
                    )
                )
        return tuple(full_values)

    return reconstruct


def _parse_solution_file(
    parsed: ParsedMinlplibModel,
    solution_path: str | Path,
) -> tuple[tuple[float, ...] | None, float | None]:
    path = Path(solution_path)
    if not path.exists():
        return None, None

    solution_values: dict[str, float] = {}
    for raw_line in path.read_text(encoding="ascii").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        pieces = stripped.split()
        if len(pieces) != 2:
            continue
        solution_values[pieces[0]] = float(pieces[1])

    variable_vector: list[float] = []
    for spec in parsed.variable_specs:
        variable_vector.append(solution_values.get(spec.name, 0.0))

    known_official_objective = solution_values.get("objvar")
    return tuple(variable_vector), known_official_objective


def build_reference_pyomo_model(source_path: str | Path):
    path = Path(source_path)
    module_name = f"minlp_examples_{path.stem}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Pyomo module from {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = getattr(module, "model", None)
    if model is None:
        raise AttributeError(f"Expected a `model` object in {path}.")
    return model


def load_minlplib_problem(
    *,
    name: str,
    problem_type: str,
    objective_operands: tuple[str, ...],
    substitution_strategy: str = "default",
) -> LoadedMinlplibProblem:
    source_path = MODELS_DIR / f"{name}.py"
    solution_path = SOLUTIONS_DIR / f"{name}.p1.sol"
    parsed = parse_minlplib_pyomo_source(source_path)
    reduced = _build_reduced_model(
        parsed,
        require_bound_safe_continuous_substitutions=(
            substitution_strategy == "continuous_bound_safe"
        ),
    )

    reduced_variable_names = tuple(spec.name for spec in reduced.variable_specs)
    interval_cost = _make_objective(
        variable_names=reduced_variable_names,
        objective_code=reduced.objective_code,
        objective_sense=parsed.objective_sense,
    )
    constraints = _make_constraints(
        variable_names=reduced_variable_names,
        constraint_codes=reduced.constraint_codes,
    )
    reconstruct_full_point = _make_reconstruct_full_point(
        full_variable_names=parsed.variable_names,
        reduced_variable_names=reduced_variable_names,
        reconstruct_codes=reduced.reconstruct_codes,
    )

    known_full_solution_values, known_official_objective = _parse_solution_file(parsed, solution_path)
    known_solution_values = None
    if known_full_solution_values is not None:
        full_solution_lookup = dict(zip(parsed.variable_names, known_full_solution_values))
        known_solution_values = tuple(
            full_solution_lookup[spec.name] for spec in reduced.variable_specs
        )

    known_minimization_objective = None
    if known_solution_values is not None:
        reference_point = torch.tensor(known_solution_values, dtype=torch.float64)
        reference_value = interval_cost(reference_point)
        known_minimization_objective = float(reference_value.item())
        if known_official_objective is None:
            known_official_objective = (
                known_minimization_objective
                if parsed.objective_sense == "minimize"
                else -known_minimization_objective
            )
    elif known_official_objective is not None:
        known_minimization_objective = (
            known_official_objective
            if parsed.objective_sense == "minimize"
            else -known_official_objective
        )

    return LoadedMinlplibProblem(
        name=name,
        parsed_model=parsed,
        instance_url=f"https://www.minlplib.org/{name}.html",
        pyomo_url=f"https://www.minlplib.org/py/{name}.py",
        solution_url=f"https://www.minlplib.org/sol/{name}.p1.sol",
        problem_type=problem_type,
        objective_operands=objective_operands,
        variable_names=reduced_variable_names,
        full_variable_names=parsed.variable_names,
        lower_bounds=tuple(float(spec.lower) for spec in reduced.variable_specs),
        upper_bounds=tuple(float(spec.upper) for spec in reduced.variable_specs),
        integer_indices=tuple(
            idx
            for idx, spec in enumerate(reduced.variable_specs)
            if spec.kind in {"binary", "integer"}
        ),
        interval_cost=interval_cost,
        constraints=constraints,
        constraint_names=reduced.constraint_names,
        full_constraint_count=len(parsed.constraints),
        equality_constraint_count=parsed.equality_constraint_count,
        eliminated_variable_names=reduced.eliminated_variable_names,
        equality_substitutions=reduced.equality_substitutions,
        known_solution_values=known_solution_values,
        known_full_solution_values=known_full_solution_values,
        known_official_objective=known_official_objective,
        known_minimization_objective=known_minimization_objective,
        reconstruct_full_point=reconstruct_full_point,
        pyomo_model_builder=lambda: build_reference_pyomo_model(source_path),
    )


def build_problem_setup(problem: LoadedMinlplibProblem):
    dtype = torch.get_default_dtype()
    domain = IntervalTensor(
        torch.tensor(problem.lower_bounds, dtype=dtype),
        torch.tensor(problem.upper_bounds, dtype=dtype),
    )
    known_solution = None
    if problem.known_solution_values is not None:
        known_solution = torch.tensor(problem.known_solution_values, dtype=dtype)

    return {
        "domain": domain,
        "interval_cost": problem.interval_cost,
        "constraints": problem.constraints,
        "integer_indices": problem.integer_indices,
        "known_solution": known_solution,
        "known_objective": problem.known_minimization_objective,
        "known_official_objective": problem.known_official_objective,
        "instance_url": problem.instance_url,
        "pyomo_url": problem.pyomo_url,
        "problem_type": problem.problem_type,
        "objective_operands": problem.objective_operands,
        "full_variable_names": problem.full_variable_names,
        "constraint_names": problem.constraint_names,
        "eliminated_variable_names": problem.eliminated_variable_names,
        "equality_substitutions": problem.equality_substitutions,
        "reconstruct_full_point": problem.reconstruct_full_point,
        "pyomo_model_builder": problem.pyomo_model_builder,
    }
