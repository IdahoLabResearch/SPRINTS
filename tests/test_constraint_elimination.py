import os
from pathlib import Path

import pytest
import sympy as sp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import calphad.tdb as tdb
from calphad import main as main_module
from calphad.tdb import CalphadGibbsProblem, EliminationLimits
from utilities.utils import build_constraint_bundle, build_lower_bound_fn


TDB_PATH = Path(__file__).resolve().parents[1] / "src" / "calphad" / "CrFe_Jacob.tdb"
SIGMA_X_TARGET = {"CR": 0.2}


def _make_problem() -> CalphadGibbsProblem:
    return CalphadGibbsProblem(
        str(TDB_PATH),
        ["CR", "FE", "VA"],
        ["FCC_A1", "BCC_A2", "SIGMA"],
    )


class SyntheticAffineProblem(CalphadGibbsProblem):
    def __init__(self) -> None:
        self.phases = ["P0", "P1"]
        self.dependent_component = "Y"
        self.deferred_constraints = []
        self.deferred_constraint_names = []
        self.deferred_constraint_senses = []
        self._deferred_constraint_targets = []
        self.elimination_report = []

    def _build_equality_constraints_sympy_fixedTP(
        self,
        T_value: float,
        P_value: float,
        X_target,
        N_total: float = 1.0,
        include_total_amount: bool = True,
    ):
        del T_value, P_value, X_target, N_total, include_total_amount
        x, y = sp.symbols("x y")
        eq_exprs = [x + y - 1, 2 * x - y]
        eq_names = [
            "mass_balance:test_0",
            "mass_balance:test_1",
        ]
        return eq_exprs, [x, y], eq_names, len(eq_exprs)


def test_sigma_internal_normalization_eliminates_expected_site_fractions():
    problem = _make_problem()
    sub_map, symbols, eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    eliminated_names = {_sanitize(str(symbol)) for symbol in eliminated}
    expected = {
        "FCC_A10FE",
        "FCC_A11VA",
        "BCC_A20FE",
        "BCC_A21VA",
        "SIGMA0FE",
        "SIGMA1FE",
        "SIGMA2FE",
    }

    assert expected.issubset(eliminated_names)
    for target, rhs in sub_map.items():
        assert not problem._has_symbolic_denominator(rhs, set(symbols))


def test_total_amount_eliminates_sigma_phase_amount_and_adds_nonnegativity_constraint():
    problem = _make_problem()
    sub_map, _symbols, eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    n_sigma = sp.Symbol("n_SIGMA")
    n_fcc = sp.Symbol("n_FCC_A1")
    n_bcc = sp.Symbol("n_BCC_A2")

    assert n_sigma in eliminated
    assert sp.simplify(sub_map[n_sigma] - (1 - n_fcc - n_bcc)) == 0

    constraint_idx = problem.deferred_constraint_names.index(
        "eliminated_phase_amount:0<=n_SIGMA"
    )
    assert problem.deferred_constraint_senses[constraint_idx] == "le"
    assert sp.simplify(
        problem.deferred_constraints[constraint_idx] - (n_fcc + n_bcc - 1)
    ) == 0


def test_sigma_mass_balance_is_left_deferred_under_conservative_policy():
    problem = _make_problem()
    sub_map, _symbols, eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    assert sp.Symbol("n_FCC_A1") not in sub_map
    assert "mass_balance:N(CR)-N*X(CR)" in problem.deferred_constraint_names
    assert "mass_balance:N(CR)-N*X(CR)" in {
        entry["eq_name"]
        for entry in problem.elimination_report
        if entry["reason"] == "deferred_mass_balance_policy"
    }
    assert sp.Symbol("n_SIGMA") in eliminated


def test_constraint_substitutions_do_not_call_sympy_solve(monkeypatch):
    def _fail(*_args, **_kwargs):
        raise AssertionError("sp.solve should not be used in conservative elimination.")

    monkeypatch.setattr(tdb.sp, "solve", _fail)

    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )


def test_small_affine_fallback_uses_linsolve_for_tiny_linear_system():
    problem = SyntheticAffineProblem()
    limits = EliminationLimits(allow_mass_balance_elimination=True)
    sub_map, _symbols, eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        0.0,
        0.0,
        {},
        include_total_amount=False,
        elimination_limits=limits,
    )

    x, y = sp.symbols("x y")

    assert {x, y} == set(eliminated)
    assert sp.simplify(sub_map[x] - sp.Rational(1, 3)) == 0
    assert sp.simplify(sub_map[y] - sp.Rational(2, 3)) == 0
    assert any(
        entry["reason"] == "accepted_small_affine_system"
        for entry in problem.elimination_report
    )


def test_build_constraint_bundle_compiles_deferred_sigma_constraints():
    problem = _make_problem()
    sub_map, symbols, _eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    reduced_symbols = [symbol for symbol in symbols if symbol not in sub_map]
    constraints, constraint_exprs, constraint_map = build_constraint_bundle(
        problem,
        reduced_symbols,
        constraint_eps=5e-11,
    )

    assert callable(constraints)
    assert len(constraint_exprs) == 5
    assert len(constraint_map) == len(reduced_symbols)


def test_sigma_phase_rule_constraint_is_appended_in_general_form():
    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
        phase_rule_mode="generic_hard",
    )

    phase_rule_idx = problem.deferred_constraint_names.index(
        "phase_rule:generic_hard:FCC_A1+BCC_A2+SIGMA"
    )
    n_fcc = sp.Symbol("n_FCC_A1")
    n_bcc = sp.Symbol("n_BCC_A2")
    assert problem.deferred_constraint_senses[phase_rule_idx] == "eq"
    assert sp.simplify(
        problem.deferred_constraints[phase_rule_idx]
        - n_fcc * n_bcc * (1 - n_fcc - n_bcc)
    ) == 0


def test_sigma_phase_rule_mode_off_leaves_phase_rule_constraints_disabled():
    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
        phase_rule_mode="off",
    )

    assert not any(
        name.startswith("phase_rule:")
        for name in problem.deferred_constraint_names
    )


def test_calphad_main_uses_legacy_mccormick_without_interval_first_pruning():
    setup = main_module.build_problem_setup(str(TDB_PATH))
    lower_bound_fn = build_lower_bound_fn(
        setup["interval_cost"],
        bound_method="mccormick",
        mc_backend=main_module.MC_BACKEND,
    )

    assert main_module.BOUND_METHOD == "mccormick"
    assert main_module.MC_BACKEND == "legacy"
    assert getattr(lower_bound_fn, "mc_backend", None) == "legacy"
    assert setup["constraints"].pruning_backend == "mccormick_only"


def test_elimination_report_records_expected_reason_codes():
    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    reasons = {entry["reason"] for entry in problem.elimination_report}
    assert "accepted_internal_affine" in reasons
    assert "accepted_total_amount" in reasons
    assert "deferred_mass_balance_policy" in reasons

    for entry in problem.elimination_report:
        assert set(entry) == {"eq_name", "target", "pass_name", "status", "reason"}


def _sanitize(name: str) -> str:
    return name.replace(" ", "")
