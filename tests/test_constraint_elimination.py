import os
from pathlib import Path
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
import pytest
import sympy as sp
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import calphad.tdb as tdb
from calphad import main as main_module
from calphad.tdb import CalphadGibbsProblem, EliminationLimits
from utilities.utils import build_constraint_bundle, build_lower_bound_fn, rule_out_domains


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
    assert len(constraint_exprs) == 8
    assert len(constraint_map) == len(reduced_symbols)
    assert len(constraints.phase_rule_rows) == 2
    assert len(constraints.pairwise_rows) == 3


def test_sigma_reduced_phase_component_metadata_is_recorded():
    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    assert set(problem.reduced_phase_component_exprs) == {"FCC_A1", "BCC_A2", "SIGMA"}
    assert sp.simplify(
        problem.reduced_phase_component_exprs["FCC_A1"]["CR"] - sp.Symbol("FCC_A10CR")
    ) == 0
    assert sp.simplify(
        problem.reduced_phase_component_exprs["BCC_A2"]["CR"] - sp.Symbol("BCC_A20CR")
    ) == 0
    sigma_cr = problem.reduced_phase_component_exprs["SIGMA"]["CR"]
    assert sp.Symbol("SIGMA0FE") not in sigma_cr.free_symbols
    assert sp.Symbol("SIGMA1FE") not in sigma_cr.free_symbols
    assert sp.Symbol("SIGMA2FE") not in sigma_cr.free_symbols


def test_sigma_composition_hull_metadata_is_recorded():
    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )

    metadata = problem.composition_hull_metadata
    assert metadata is not None
    assert metadata.target_component == "CR"
    assert metadata.target_value == pytest.approx(0.2)
    assert metadata.total_amount == pytest.approx(1.0)
    assert metadata.phase_names == ("FCC_A1", "BCC_A2", "SIGMA")


def test_compile_scalar_from_sympy_preserves_original_symbol_positions():
    problem = _make_problem()
    n_fcc, x_bcc, x_fcc = sp.symbols("n_FCC_A1 BCC_A20CR FCC_A10CR")
    compiled = problem._compile_scalar_from_sympy(x_bcc, [n_fcc, x_bcc, x_fcc], normalize=False)
    box = (
        torch.tensor([0.25], dtype=torch.float64),
        torch.tensor([0.2], dtype=torch.float64),
        torch.tensor([0.8], dtype=torch.float64),
    )

    value = compiled(box)
    assert float(value.item()) == pytest.approx(0.2)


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


def test_sigma_pairwise_structure_constraint_is_appended_in_reduced_coordinates():
    problem = _make_problem()
    problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
        phase_rule_mode="generic_hard",
    )

    pairwise_idx = problem.deferred_constraint_names.index(
        "pairwise_structure:binary_same_side:CR:FCC_A1+BCC_A2"
    )
    n_fcc = problem.reduced_phase_amount_exprs["FCC_A1"]
    n_bcc = problem.reduced_phase_amount_exprs["BCC_A2"]
    x_fcc = problem.reduced_phase_component_exprs["FCC_A1"]["CR"]
    x_bcc = problem.reduced_phase_component_exprs["BCC_A2"]["CR"]
    expected = sp.simplify(n_fcc * n_bcc * (x_fcc - 0.2) * (x_bcc - 0.2))

    assert problem.deferred_constraint_senses[pairwise_idx] == "le"
    assert sp.simplify(problem.deferred_constraints[pairwise_idx] - expected) == 0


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


def test_calphad_main_runtime_defaults_match_module_configuration():
    setup = main_module.build_problem_setup(str(TDB_PATH))
    runtime = setup["calphad_runtime"]

    assert setup["constraints"].pruning_backend == "mccormick_only"
    assert setup["constraints"].calphad_runtime is runtime
    assert setup["interval_cost"].calphad_runtime is runtime
    assert runtime["composition_hull_mode"] == main_module.COMPOSITION_HULL_MODE
    assert runtime["objective_relaxation_mode"] == main_module.OBJECTIVE_RELAXATION_MODE

    if main_module.BOUND_METHOD == "mccormick":
        lower_bound_fn = build_lower_bound_fn(
            setup["interval_cost"],
            bound_method="mccormick",
            mc_backend=main_module.MC_BACKEND,
        )
        assert getattr(lower_bound_fn, "mc_backend", None) == main_module.MC_BACKEND

    if main_module.OBJECTIVE_RELAXATION_MODE == "off":
        assert "objective_relaxation" not in runtime
    else:
        relaxation = runtime["objective_relaxation"]
        assert relaxation["phase_names"] == tuple(setup["problem"].phases)
        assert relaxation["total_amount"] == pytest.approx(float(main_module.N_TOTAL))
        assert set(relaxation["phase_amount_fns"]) == set(setup["problem"].phases)
        assert set(relaxation["phase_gibbs_fns"]) == set(setup["problem"].phases)


def test_sigma_phase_rule_box_is_pruned_by_rule_out_domains():
    problem = _make_problem()
    sub_map, symbols, _eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )
    reduced_symbols = [symbol for symbol in symbols if symbol not in sub_map]
    constraints, _constraint_exprs, _constraint_map = build_constraint_bundle(
        problem,
        reduced_symbols,
        constraint_eps=5e-11,
    )
    runtime = {
        "composition_hull_mode": "binary_attainable",
        "objective_relaxation_mode": "off",
        "composition_hull": {
            "phase_names": problem.composition_hull_metadata.phase_names,
            "target_component": problem.composition_hull_metadata.target_component,
            "target_value": problem.composition_hull_metadata.target_value,
            "total_amount": problem.composition_hull_metadata.total_amount,
            "phase_amount_fns": {
                phase: problem._compile_scalar_from_sympy(expr, reduced_symbols, normalize=False)
                for phase, expr in problem.reduced_phase_amount_exprs.items()
            },
            "phase_component_fns": {
                phase: problem._compile_scalar_from_sympy(
                    problem.reduced_phase_component_exprs[phase]["CR"],
                    reduced_symbols,
                    normalize=False,
                )
                for phase in problem.composition_hull_metadata.phase_names
            },
        },
        "stats": {
            "phase_rule_pruned": 0,
            "pairwise_pruned": 0,
            "composition_hull_pruned": 0,
            "objective_relaxation_improved": 0,
            "objective_relaxation_fathomed": 0,
            "lower_bound_backend": None,
        },
    }
    constraints.calphad_runtime = runtime

    symbol_names = [str(symbol) for symbol in reduced_symbols]
    lower = torch.zeros((1, len(symbol_names)), dtype=torch.float64)
    upper = torch.ones((1, len(symbol_names)), dtype=torch.float64)

    idx_fcc = symbol_names.index("n_FCC_A1")
    idx_bcc = symbol_names.index("n_BCC_A2")
    lower[0, idx_fcc] = 0.2
    upper[0, idx_fcc] = 0.3
    lower[0, idx_bcc] = 0.2
    upper[0, idx_bcc] = 0.3

    kept_lower, kept_upper = rule_out_domains(
        lower,
        upper,
        constraints=constraints,
        grad_fn=None,
        mins=None,
        maxes=None,
        constraint_dependency_mask=None,
        use_mccormick=False,
    )

    assert kept_lower.shape[0] == 0
    assert kept_upper.shape[0] == 0


def test_sigma_attainable_composition_prunes_box_that_pairwise_cannot_delete():
    problem = _make_problem()
    sub_map, symbols, _eliminated, _eq_names = problem._constraint_substitutions_fixedTP(
        800.0,
        1.0,
        SIGMA_X_TARGET,
    )
    reduced_symbols = [symbol for symbol in symbols if symbol not in sub_map]
    constraints, _constraint_exprs, _constraint_map = build_constraint_bundle(
        problem,
        reduced_symbols,
        constraint_eps=5e-11,
    )
    runtime = {
        "composition_hull_mode": "binary_attainable",
        "objective_relaxation_mode": "off",
        "composition_hull": {
            "phase_names": problem.composition_hull_metadata.phase_names,
            "target_component": problem.composition_hull_metadata.target_component,
            "target_value": problem.composition_hull_metadata.target_value,
            "total_amount": problem.composition_hull_metadata.total_amount,
            "phase_amount_fns": {
                phase: problem._compile_scalar_from_sympy(expr, reduced_symbols, normalize=False)
                for phase, expr in problem.reduced_phase_amount_exprs.items()
            },
            "phase_component_fns": {
                phase: problem._compile_scalar_from_sympy(
                    problem.reduced_phase_component_exprs[phase]["CR"],
                    reduced_symbols,
                    normalize=False,
                )
                for phase in problem.composition_hull_metadata.phase_names
            },
        },
        "stats": {
            "phase_rule_pruned": 0,
            "pairwise_pruned": 0,
            "composition_hull_pruned": 0,
            "objective_relaxation_improved": 0,
            "objective_relaxation_fathomed": 0,
            "lower_bound_backend": None,
        },
    }
    constraints.calphad_runtime = runtime

    symbol_names = [str(symbol) for symbol in reduced_symbols]
    lower = torch.zeros((1, len(symbol_names)), dtype=torch.float64)
    upper = torch.ones((1, len(symbol_names)), dtype=torch.float64)

    idx = {name: pos for pos, name in enumerate(symbol_names)}
    lower[0, idx["n_FCC_A1"]] = 0.10
    upper[0, idx["n_FCC_A1"]] = 0.20
    lower[0, idx["n_BCC_A2"]] = 0.85
    upper[0, idx["n_BCC_A2"]] = 0.90
    lower[0, idx["FCC_A10CR"]] = 0.05
    upper[0, idx["FCC_A10CR"]] = 0.10
    lower[0, idx["BCC_A20CR"]] = 0.26
    upper[0, idx["BCC_A20CR"]] = 0.30
    lower[0, idx["SIGMA0CR"]] = 0.30
    upper[0, idx["SIGMA0CR"]] = 0.40
    lower[0, idx["SIGMA1CR"]] = 0.30
    upper[0, idx["SIGMA1CR"]] = 0.40
    lower[0, idx["SIGMA2CR"]] = 0.30
    upper[0, idx["SIGMA2CR"]] = 0.40

    kept_lower, kept_upper = rule_out_domains(
        lower,
        upper,
        constraints=constraints,
        grad_fn=None,
        mins=None,
        maxes=None,
        constraint_dependency_mask=None,
        use_mccormick=False,
    )

    assert kept_lower.shape[0] == 0
    assert kept_upper.shape[0] == 0


def test_phasewise_objective_relaxation_tightens_binary_lower_bounds():
    def _cost(x):
        return x[0] * x[2] + x[1] * x[3]

    runtime = {
        "objective_relaxation": {
            "phase_names": ("P0", "P1"),
            "total_amount": 1.0,
            "phase_amount_fns": {
                "P0": lambda x: x[0],
                "P1": lambda x: x[1],
            },
            "phase_gibbs_fns": {
                "P0": lambda x: x[2],
                "P1": lambda x: x[3],
            },
        },
        "stats": {
            "phase_rule_pruned": 0,
            "pairwise_pruned": 0,
            "composition_hull_pruned": 0,
            "objective_relaxation_improved": 0,
            "objective_relaxation_fathomed": 0,
            "lower_bound_backend": None,
        },
    }
    _cost.calphad_runtime = runtime

    lower_bound_fn = build_lower_bound_fn(
        _cost,
        bound_method="mccormick",
        mc_backend="legacy",
        mc_stats={},
    )
    lower = torch.tensor([[0.2, 0.2, 1.0, 3.0]], dtype=torch.float64)
    upper = torch.tensor([[0.8, 0.8, 2.0, 4.0]], dtype=torch.float64)
    bounds = lower_bound_fn(lower, upper)

    assert bounds.shape == (1,)
    assert bounds.item() == pytest.approx(1.4, rel=1e-9, abs=1e-9)
    assert bool(lower_bound_fn.last_relaxation_improved[0].item())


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
