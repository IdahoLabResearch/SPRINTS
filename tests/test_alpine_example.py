import os
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pytest
import torch

try:
    from examples.alpine import (
        ALPINE02_2D_SERIAL_RUNS,
        TABLE2_SERIAL_RUNS,
        STYBLINSKI_TANG_MINIMIZER,
        STYBLINSKI_TANG_MINIMUM_PER_DIMENSION,
        build_problem_setup,
        solve_alpine,
    )
except ModuleNotFoundError:  # pragma: no cover - optional legacy example
    ALPINE02_2D_SERIAL_RUNS = None
    TABLE2_SERIAL_RUNS = None
    STYBLINSKI_TANG_MINIMIZER = None
    STYBLINSKI_TANG_MINIMUM_PER_DIMENSION = None
    build_problem_setup = None
    solve_alpine = None

pytestmark = pytest.mark.skipif(
    build_problem_setup is None,
    reason="examples.alpine is not present in the current examples tree",
)

torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize(
    ("case", "expected_bounds", "expected_constraint_count"),
    [
        ("unconstrained", (3.0, 9.0), 0),
        ("nonlinear_inequality", (3.0, 9.0), 1),
        ("linear_inequality", (3.0, 9.0), 1),
        ("objective_floor", (3.0, 9.0), 1),
        ("combined_inequalities", (4.0, 8.0), 3),
    ],
)
def test_alpine_non_equality_cases_keep_full_dimension_and_expected_constraints(
    case,
    expected_bounds,
    expected_constraint_count,
):
    problem = build_problem_setup(case=case, dimension=3)

    assert problem["dimension"] == 3
    assert problem["solver_dimension"] == 3
    assert problem["equality_eliminated"] is False
    assert problem["variable_names"] == ("x1", "x2", "x3")
    assert torch.allclose(
        problem["domain"].lower,
        torch.full((3,), expected_bounds[0], dtype=torch.float64),
    )
    assert torch.allclose(
        problem["domain"].upper,
        torch.full((3,), expected_bounds[1], dtype=torch.float64),
    )

    constraints = problem["constraints"]
    if expected_constraint_count == 0:
        assert constraints is None
        assert problem["constraint_dependency_mask"] is None
        return

    values = constraints(torch.full((3,), 6.0, dtype=torch.float64))
    assert values.shape == (expected_constraint_count,)
    assert problem["constraint_dependency_mask"].shape == (3, expected_constraint_count)


def test_linear_equality_eliminates_one_variable_and_reconstructs_full_state():
    problem = build_problem_setup(case="linear_equality", dimension=2)

    assert problem["equality_eliminated"] is True
    assert problem["solver_dimension"] == 1
    assert problem["variable_names"] == ("x1",)
    assert problem["full_variable_names"] == ("x1", "x2")
    assert problem["constraints"] is None
    assert problem["constraint_dependency_mask"] is None
    assert torch.allclose(problem["domain"].lower, torch.tensor([3.0], dtype=torch.float64))
    assert torch.allclose(problem["domain"].upper, torch.tensor([9.0], dtype=torch.float64))

    reduced_point = torch.tensor([7.5], dtype=torch.float64)
    full_point = problem["reconstruct_full_point"](reduced_point)
    assert torch.allclose(full_point, torch.tensor([7.5, 4.5], dtype=torch.float64))

    full_constraints = problem["full_constraints"](full_point)
    assert torch.allclose(
        full_constraints,
        torch.zeros((2,), dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


def test_nonlinear_equality_eliminates_one_variable_and_uses_branch_reconstruction():
    problem = build_problem_setup(
        case="nonlinear_equality",
        dimension=2,
        equality_branch=1,
    )

    assert problem["equality_eliminated"] is True
    assert problem["solver_dimension"] == 1
    assert problem["constraints"] is None
    assert problem["equality_branch"] == 1
    assert torch.allclose(problem["domain"].lower, torch.tensor([4.0], dtype=torch.float64))
    assert torch.allclose(problem["domain"].upper, torch.tensor([8.0], dtype=torch.float64))

    reduced_point = torch.tensor([7.0], dtype=torch.float64)
    full_point = problem["reconstruct_full_point"](reduced_point)
    expected_second = 6.0 + torch.sqrt(torch.tensor(3.0, dtype=torch.float64))
    assert torch.allclose(
        full_point,
        torch.tensor([7.0, expected_second.item()], dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )

    full_constraints = problem["full_constraints"](full_point)
    assert torch.allclose(
        full_constraints,
        torch.zeros((2,), dtype=torch.float64),
        atol=1e-10,
        rtol=0.0,
    )


def test_higher_dim_linear_equality_keeps_only_induced_dependent_bound_constraints():
    problem = build_problem_setup(case="linear_equality", dimension=4)

    assert problem["equality_eliminated"] is True
    assert problem["solver_dimension"] == 3
    assert problem["constraints"] is not None
    assert problem["constraint_dependency_mask"].shape == (3, 2)

    reduced_point = torch.full((3,), 6.0, dtype=torch.float64)
    reduced_constraints = problem["constraints"](reduced_point)
    assert torch.allclose(
        reduced_constraints,
        torch.tensor([-3.0, -3.0], dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )

    full_point = problem["reconstruct_full_point"](reduced_point)
    full_constraints = problem["full_constraints"](full_point)
    assert torch.allclose(
        full_constraints,
        torch.zeros((2,), dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


def test_solve_alpine_equality_cases_report_elimination_metadata():
    point, value, lower_bound, info = solve_alpine(
        case="linear_equality",
        dimension=2,
        bound_method="interval",
        npoints=32,
        top_k_boxes=16,
        max_iterations=2,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
    )

    assert isinstance(point, (int, torch.Tensor))
    assert torch.isfinite(value)
    assert torch.isfinite(lower_bound)
    assert info["constraint_case"] == "linear_equality"
    assert info["equality_eliminated"] is True
    assert info["solver_dimension"] == 1


def test_styblinski_tang_build_problem_setup_uses_table2_domain_and_reference_point():
    problem = build_problem_setup(
        problem_family="styblinski_tang",
        dimension=6,
    )

    assert problem["problem_family"] == "styblinski_tang"
    assert problem["constraint_case"] == "unconstrained"
    assert problem["constraints"] is None
    assert problem["equality_eliminated"] is False
    assert torch.allclose(
        problem["domain"].lower,
        torch.full((6,), -5.0, dtype=torch.float64),
    )
    assert torch.allclose(
        problem["domain"].upper,
        torch.full((6,), 5.0, dtype=torch.float64),
    )
    assert torch.allclose(
        problem["reference_point"],
        torch.full((6,), STYBLINSKI_TANG_MINIMIZER, dtype=torch.float64),
    )
    assert problem["known_objective"] == pytest.approx(
        STYBLINSKI_TANG_MINIMUM_PER_DIMENSION * 6,
        rel=0.0,
        abs=1e-12,
    )


def test_styblinski_tang_solve_smoke_reports_problem_family_metadata():
    point, value, lower_bound, info = solve_alpine(
        problem_family="styblinski_tang",
        dimension=6,
        bound_method="interval",
        npoints=32,
        top_k_boxes=16,
        max_iterations=2,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
    )

    assert isinstance(point, (int, torch.Tensor))
    assert torch.isfinite(value)
    assert torch.isfinite(lower_bound)
    assert info["problem_family"] == "styblinski_tang"
    assert info["constraint_case"] == "unconstrained"
    assert info["solver_dimension"] == 6


def test_serial_run_lists_cover_requested_ordered_benchmarks():
    assert [spec["case"] for spec in ALPINE02_2D_SERIAL_RUNS] == [
        "unconstrained",
        "nonlinear_inequality",
        "nonlinear_equality",
        "linear_inequality",
        "linear_equality",
        "objective_floor",
        "combined_inequalities",
    ]
    assert [
        (spec["problem_family"], spec["dimension"])
        for spec in TABLE2_SERIAL_RUNS
    ] == [
        ("alpine02", 6),
        ("styblinski_tang", 6),
        ("alpine02", 7),
        ("styblinski_tang", 7),
    ]
