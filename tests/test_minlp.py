import ast
import inspect
import math
import os
import textwrap
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pytest
import torch
from pyomo.environ import value as pyomo_value

import optimizer.MINLP as minlp_module
from optimizer.MINLP import optimize
try:
    from examples.chimera_mgw_c8_507_onc8_01 import (
        BEST_PRIMAL_OBJECTIVE as CHIMERA_01_BEST_PRIMAL_OBJECTIVE,
        build_problem_setup as build_chimera_01_problem_setup,
    )
except ModuleNotFoundError:
    CHIMERA_01_BEST_PRIMAL_OBJECTIVE = None
    build_chimera_01_problem_setup = None

try:
    from examples.chimera_mgw_c8_507_onc8_02 import (
        BEST_PRIMAL_OBJECTIVE as CHIMERA_02_BEST_PRIMAL_OBJECTIVE,
        build_problem_setup as build_chimera_02_problem_setup,
    )
except ModuleNotFoundError:
    CHIMERA_02_BEST_PRIMAL_OBJECTIVE = None
    build_chimera_02_problem_setup = None
from examples.flay02m import (
    KNOWN_BEST_OBJECTIVE as FLAY02M_KNOWN_BEST_OBJECTIVE,
    build_problem_setup as build_flay02m_problem_setup,
    flay02m_reconstruct_full_point,
)
from examples.integer import (
    KNOWN_GLOBAL_OBJECTIVE as INTEGER_KNOWN_GLOBAL_OBJECTIVE,
    build_problem_setup as build_integer_problem_setup,
    parse_args as parse_integer_args,
)
from examples.integer2 import (
    KNOWN_GLOBAL_OBJECTIVE as INTEGER2_KNOWN_GLOBAL_OBJECTIVE,
    build_problem_setup as build_integer2_problem_setup,
    parse_args as parse_integer2_args,
)
try:
    from examples.alpine import build_problem_setup as build_alpine_problem_setup, solve_alpine
except ModuleNotFoundError:
    build_alpine_problem_setup = None
    solve_alpine = None
from interval_analysis import IntervalTensor
try:
    from examples.kriging_peaks_full030 import (
        build_problem_setup as build_kriging_peaks_full030_problem_setup,
    )
except ModuleNotFoundError:
    build_kriging_peaks_full030_problem_setup = None
from examples.moon_landing import build_problem_setup as build_moon_landing_problem_setup
from examples.nvs20 import (
    KNOWN_GLOBAL_OBJECTIVE,
    build_problem_setup,
    parse_args as parse_nvs20_args,
    solve_nvs20,
)
from examples.windfac import (
    KNOWN_BEST_OBJECTIVE as WINDFAC_KNOWN_BEST_OBJECTIVE,
    build_problem_setup as build_windfac_problem_setup,
    windfac_reconstruct_full_point,
)
from utilities.utils import compute_interval_lower_bounds

torch.set_default_dtype(torch.float64)


def _reference_uniform_split_once(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    split_points: int,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    child_count = max(int(split_points), 1) + 1
    dim = lower.shape[1]
    keep_lower: list[list[float]] = []
    keep_upper: list[list[float]] = []
    child_lower: list[list[float]] = []
    child_upper: list[list[float]] = []
    integer_flags = integer_mask.tolist()

    for box_lower_tensor, box_upper_tensor in zip(lower, upper):
        box_lower = [float(value) for value in box_lower_tensor.tolist()]
        box_upper = [float(value) for value in box_upper_tensor.tolist()]
        widths = [hi - lo for lo, hi in zip(box_lower, box_upper)]
        branchable = [
            (is_integer and width >= 1.0) or ((not is_integer) and width > float(epsilon))
            for width, is_integer in zip(widths, integer_flags)
        ]
        if not any(branchable):
            keep_lower.append(box_lower)
            keep_upper.append(box_upper)
            continue

        split_dim = max(
            range(dim),
            key=lambda idx: widths[idx] if branchable[idx] else float("-inf"),
        )
        lo = box_lower[split_dim]
        hi = box_upper[split_dim]
        if integer_flags[split_dim]:
            integer_count = max(hi - lo + 1.0, 0.0)
            segment_bounds = [
                (
                    lo + math.floor(integer_count * code / child_count),
                    lo + math.floor(integer_count * (code + 1.0) / child_count) - 1.0,
                )
                for code in range(child_count)
            ]
        else:
            segment_width = (hi - lo) / child_count
            segment_bounds = [
                (
                    lo + segment_width * code,
                    lo + segment_width * (code + 1.0),
                )
                for code in range(child_count)
            ]

        for seg_lo, seg_hi in segment_bounds:
            next_lower = list(box_lower)
            next_upper = list(box_upper)
            next_lower[split_dim] = seg_lo
            next_upper[split_dim] = seg_hi
            child_lower.append(next_lower)
            child_upper.append(next_upper)

    def _as_tensor(rows: list[list[float]]) -> torch.Tensor:
        if not rows:
            return torch.empty((0, dim), dtype=lower.dtype, device=lower.device)
        return torch.tensor(rows, dtype=lower.dtype, device=lower.device)

    return (
        _as_tensor(keep_lower + child_lower),
        _as_tensor(keep_upper + child_upper),
    )


def _reference_uniform_split_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    integer_mask: torch.Tensor,
    n: int,
    split_points: int,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    child_lower = lower
    child_upper = upper
    for _ in range(max(int(n), 0)):
        next_lower, next_upper = _reference_uniform_split_once(
            child_lower,
            child_upper,
            integer_mask=integer_mask,
            split_points=split_points,
            epsilon=epsilon,
        )
        if next_lower.shape == child_lower.shape and next_upper.shape == child_upper.shape:
            break
        child_lower, child_upper = next_lower, next_upper
    return child_lower, child_upper


@pytest.mark.parametrize("bound_method", ["interval", "mccormick"])
def test_minlp_optimize_supports_interval_and_mccormick_for_pure_integer_problem(
    bound_method,
):
    def objective(x):
        return (x[0] - 2.0) ** 2

    domain = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([5.0], dtype=torch.float64),
    )

    point, value, lower_bound, info = optimize(
        domain,
        objective,
        constraints=None,
        integer_indices=[0],
        bound_method=bound_method,
        epsilon=1e-6,
        split_dimensions=1,
        initial_split_dimensions=1,
        top_k_boxes=16,
        npoints=32,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
        max_iterations=40,
    )

    assert not isinstance(point, int)
    assert point.shape == (1,)
    assert point[0].item() == pytest.approx(2.0, abs=1e-12)
    assert value.item() == pytest.approx(0.0, abs=1e-12)
    assert lower_bound.item() <= value.item() + 1e-10
    assert info["bound_method"] == bound_method
    assert info["log_every"] == 0
    assert info["frontier_variable_spans"].shape == (1,)
    assert info["max_box_width"].item() >= 0.0
    if bound_method == "mccormick":
        assert info["mc_backend"] == "auto"
        assert info["mc_stats"] is not None
        assert info["mc_stats"]["compiled_attempts"] >= 1

def test_minlp_uniform_split_points_create_multiple_mixed_children():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[5.0, 3.0]], dtype=torch.float64)
    integer_mask = torch.tensor([True, False], dtype=torch.bool)

    child_lower, child_upper = minlp_module._split_boxes_mixed(
        lower,
        upper,
        integer_mask=integer_mask,
        n=1,
        split_points=2,
        continuous_tolerance=1e-9,
    )
    child_lower, child_upper = minlp_module._filter_box_batch(
        child_lower,
        child_upper,
        integer_mask=integer_mask,
        constraints=None,
        max_constraint_violation=0.0,
    )

    assert child_lower.shape == (3, 2)
    assert child_upper.shape == (3, 2)
    assert torch.equal(child_lower[:, 0], torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64))
    assert torch.equal(child_upper[:, 0], torch.tensor([1.0, 3.0, 5.0], dtype=torch.float64))


def test_split_once_mixed_uniform_split_points_matches_reference_for_batched_boxes():
    lower = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [2.0, 1.0],
            [4.0, 0.0],
        ],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [
            [5.0, 3.0],
            [2.0, 8.0],
            [7.0, 5.0],
            [4.0, 0.25],
        ],
        dtype=torch.float64,
    )
    integer_mask = torch.tensor([True, False], dtype=torch.bool)
    epsilon = 0.5

    child_lower, child_upper = minlp_module._split_once_mixed(
        lower,
        upper,
        integer_mask=integer_mask,
        split_points=2,
        continuous_tolerance=epsilon,
    )
    ref_lower, ref_upper = _reference_uniform_split_once(
        lower,
        upper,
        integer_mask=integer_mask,
        split_points=2,
        epsilon=epsilon,
    )

    assert torch.allclose(child_lower, ref_lower)
    assert torch.allclose(child_upper, ref_upper)


def test_split_boxes_mixed_uniform_split_points_match_reference_across_rounds():
    lower = torch.tensor(
        [
            [0.0, 0.0],
            [5.0, 2.0],
        ],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [
            [26.0, 18.0],
            [23.0, 14.0],
        ],
        dtype=torch.float64,
    )
    integer_mask = torch.tensor([True, False], dtype=torch.bool)
    epsilon = 1e-9

    child_lower, child_upper = minlp_module._split_boxes_mixed(
        lower,
        upper,
        integer_mask=integer_mask,
        n=2,
        split_points=2,
        continuous_tolerance=epsilon,
    )
    ref_lower, ref_upper = _reference_uniform_split_boxes(
        lower,
        upper,
        integer_mask=integer_mask,
        n=2,
        split_points=2,
        epsilon=epsilon,
    )

    assert torch.allclose(child_lower, ref_lower)
    assert torch.allclose(child_upper, ref_upper)


def test_uniform_split_implementation_has_no_explicit_python_loops():
    functions = (
        minlp_module._split_integer_uniform_segments,
        minlp_module._split_continuous_uniform_segments,
        minlp_module._split_once_mixed,
    )

    for function in functions:
        source = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(source)
        assert not any(
            isinstance(node, (ast.For, ast.While, ast.AsyncFor))
            for node in ast.walk(tree)
        ), function.__name__


def test_minlp_termination_checker_uses_terminal_frontier_for_scalar_boxes():
    checker = minlp_module._build_termination_checker(
        dim=2,
        integer_mask=torch.zeros((2,), dtype=torch.bool),
        box_width_tolerance=0.1,
        relative_gap_tolerance=1e-12,
        frontier_span_tolerance=0.05,
        max_iterations=10,
    )

    lower = torch.tensor(
        [[0.00, 0.00], [0.02, 0.01]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[0.08, 0.07], [0.09, 0.08]],
        dtype=torch.float64,
    )

    stop, reason, certified, metrics = checker(
        lower,
        upper,
        torch.tensor(float("inf"), dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        0,
    )

    assert stop
    assert reason == "terminal_frontier"
    assert not certified
    assert metrics["max_box_width"].item() <= 0.1 + 1e-12


def test_minlp_termination_checker_supports_frontier_variable_span_tolerance():
    checker = minlp_module._build_termination_checker(
        dim=2,
        integer_mask=torch.zeros((2,), dtype=torch.bool),
        box_width_tolerance=0.05,
        relative_gap_tolerance=1e-12,
        frontier_span_tolerance=0.12,
        max_iterations=10,
    )

    lower = torch.tensor(
        [[0.00, 0.01], [0.02, 0.03]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[0.08, 0.10], [0.10, 0.11]],
        dtype=torch.float64,
    )

    stop, reason, certified, metrics = checker(
        lower,
        upper,
        torch.tensor(float("inf"), dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        0,
    )

    assert stop
    assert reason == "frontier_variable_span_tolerance"
    assert not certified
    assert torch.all(metrics["frontier_variable_spans"] <= 0.12 + 1e-12)


def test_minlp_mccormick_bounds_are_at_least_interval_bounds_on_polynomial_boxes():
    def objective(x):
        return (x[0] - 1.0) ** 2 + x[0] * x[1] + (x[1] ** 4) + 0.5 * x[1]

    lower = torch.tensor(
        [[0.0, 0.0], [1.0, 0.5], [0.25, 0.75]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[2.0, 1.0], [3.0, 2.0], [1.25, 1.5]],
        dtype=torch.float64,
    )

    interval_lower_bound_fn = minlp_module._build_minlp_lower_bound_fn(
        objective,
        bound_method="interval",
    )
    mc_lower_bound_fn = minlp_module._build_minlp_lower_bound_fn(
        objective,
        bound_method="mccormick",
    )

    interval_bounds = interval_lower_bound_fn(lower, upper)
    mc_bounds = mc_lower_bound_fn(lower, upper)

    assert torch.isfinite(interval_bounds).all()
    assert torch.isfinite(mc_bounds).all()
    assert torch.all(mc_bounds >= interval_bounds)


def test_minlp_mccormick_per_box_interval_fallback_recovers_from_batch_failure():
    lower = torch.tensor(
        [[0.0, 0.0], [1.0, 1.0]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[1.0, 1.0], [2.0, 2.0]],
        dtype=torch.float64,
    )
    interval_bounds = torch.tensor([1.0, 2.0], dtype=torch.float64)

    def interval_lower_bound_fn(box_lower, box_upper):
        del box_lower, box_upper
        return interval_bounds

    def mc_lower_bound_fn(box_lower, box_upper):
        del box_upper
        if len(box_lower) == 2:
            raise RuntimeError("batch McCormick path unavailable")
        if box_lower[0, 0].item() < 0.5:
            return torch.tensor([5.0], dtype=torch.float64)
        raise RuntimeError("single-box McCormick path unavailable")

    recovered = minlp_module._compute_mccormick_lower_bounds_with_fallback(
        lower,
        upper,
        interval_lower_bound_fn=interval_lower_bound_fn,
        mc_lower_bound_fn=mc_lower_bound_fn,
    )

    assert torch.equal(
        recovered,
        torch.tensor([5.0, 2.0], dtype=torch.float64),
    )


@pytest.mark.parametrize("bound_method", ["interval", "mccormick"])
def test_nvs20_smoke_supports_both_bound_methods(bound_method):
    problem = build_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)

    assert known_value.item() == pytest.approx(KNOWN_GLOBAL_OBJECTIVE, rel=0.0, abs=1e-10)
    assert torch.max(known_constraints).item() <= 1e-10

    point, value, lower_bound, info = solve_nvs20(
        bound_method=bound_method,
        initial_split_dimensions=1,
        split_dimensions=1,
        top_k_boxes=8,
        npoints=8,
        max_iterations=1,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
    )

    assert info["bound_method"] == bound_method
    assert info["log_every"] == 0
    assert info["split_points"] == 1
    assert info["termination_reason"] in {
        "iteration_cap",
        "relative_gap_tolerance",
        "frontier_variable_span_tolerance",
        "frontier_exhausted",
        "terminal_frontier",
    }
    assert bool(torch.isfinite(lower_bound).item()) or bool(torch.isinf(lower_bound).item())
    if not isinstance(point, int):
        assert torch.allclose(
            point[list(problem["integer_indices"])],
            torch.round(point[list(problem["integer_indices"])]),
        )
        assert torch.max(problem["constraints"](point)).item() <= 1e-8
        assert lower_bound.item() <= value.item() + 1e-8


def test_affine_default_example_clis_accept_affine_bound_method():
    assert parse_nvs20_args(["--bound-method", "affine"]).bound_method == "affine"
    assert parse_integer_args(["--bound-method", "affine"]).bound_method == "affine"
    assert parse_integer2_args(["--bound-method", "affine"]).bound_method == "affine"


def test_flay02m_reduced_model_preserves_known_solution():
    problem = build_flay02m_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)
    known_full = problem["known_full_solution"]
    reconstructed = flay02m_reconstruct_full_point(known_point)

    assert known_point.shape == (13,)
    assert known_full.shape == (14,)
    assert known_value.item() == pytest.approx(FLAY02M_KNOWN_BEST_OBJECTIVE, rel=0.0, abs=1e-8)
    assert torch.max(known_constraints).item() <= 1e-10
    assert torch.allclose(reconstructed, known_full)
    assert reconstructed[10:14].sum().item() == pytest.approx(1.0, abs=1e-12)


def test_windfac_reduced_model_preserves_known_solution():
    problem = build_windfac_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)
    known_full = problem["known_full_solution"]
    reconstructed = windfac_reconstruct_full_point(known_point)

    assert known_point.shape == (1,)
    assert known_full.shape == (14,)
    assert known_value.item() == pytest.approx(WINDFAC_KNOWN_BEST_OBJECTIVE, rel=0.0, abs=1e-8)
    assert torch.max(known_constraints).item() <= 1e-10
    assert torch.allclose(reconstructed, known_full)


def test_integer_problem_setup_exposes_expected_integer_metadata():
    problem = build_integer_problem_setup()

    assert problem["domain"].lower.shape == (197,)
    assert problem["domain"].upper.shape == (197,)
    assert len(problem["integer_indices"]) == 197
    assert problem["known_objective"] == pytest.approx(INTEGER_KNOWN_GLOBAL_OBJECTIVE, rel=0.0, abs=1e-12)
    assert torch.all(problem["domain"].lower == 0.0)
    assert torch.all(problem["domain"].upper == 1.0)


def test_integer2_reference_point_matches_known_objective():
    problem = build_integer2_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)

    assert known_point.shape == (20,)
    assert known_value.item() == pytest.approx(INTEGER2_KNOWN_GLOBAL_OBJECTIVE, rel=0.0, abs=1e-12)
    assert torch.max(known_constraints).item() <= 1e-10


def test_moon_landing_reference_point_matches_published_interval_and_interval_bounds_work():
    problem = build_moon_landing_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)

    lower = problem["domain"].lower.unsqueeze(0)
    upper = problem["domain"].upper.unsqueeze(0)
    lower_bounds = compute_interval_lower_bounds(
        lower,
        upper,
        problem["interval_cost"],
    )

    published_lower, published_upper = problem["known_objective_interval"]
    assert known_point.shape == (13,)
    assert published_lower <= known_value.item() <= published_upper
    assert torch.max(known_constraints).item() <= 1e-5
    assert lower_bounds.shape == (1,)
    assert torch.isfinite(lower_bounds).all()
    assert lower_bounds.item() <= known_value.item()


@pytest.mark.skipif(
    build_kriging_peaks_full030_problem_setup is None,
    reason="kriging_peaks_full030 example is not present in the current curated examples tree",
)
def test_kriging_peaks_full030_reference_point_matches_published_objective():
    problem = build_kriging_peaks_full030_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    known_constraints = problem["constraints"](known_point)

    lower = problem["domain"].lower.unsqueeze(0)
    upper = problem["domain"].upper.unsqueeze(0)
    lower_bounds = compute_interval_lower_bounds(
        lower,
        upper,
        problem["interval_cost"],
    )

    assert known_point.shape == (66,)
    assert known_value.item() == pytest.approx(problem["known_objective"], rel=0.0, abs=1e-12)
    assert torch.max(torch.abs(known_constraints)).item() <= 1e-10
    assert lower_bounds.shape == (1,)
    assert torch.isfinite(lower_bounds).all()
    assert lower_bounds.item() <= known_value.item()


@pytest.mark.skipif(
    build_alpine_problem_setup is None,
    reason="alpine example is not present in the current curated examples tree",
)
def test_alpine_unconstrained_reference_solution_matches_known_objective():
    problem = build_alpine_problem_setup(
        num_variables=6,
        constraint_case="unconstrained",
    )
    known_point = problem["reference_point"]
    known_value = problem["interval_cost"](known_point)

    assert known_point.shape == (6,)
    assert problem["constraints"] is None
    assert torch.isfinite(known_value)


@pytest.mark.parametrize(
    ("constraint_case", "num_variables", "expected_bounds"),
    [
        ("sphere_leq", 2, (3.0, 9.0)),
        ("sphere_eq", 2, (4.0, 8.0)),
        ("sum_geq", 2, (3.0, 9.0)),
        ("sum_eq", 2, (3.0, 9.0)),
        ("alpine_geq", 2, (3.0, 9.0)),
        ("combined", 2, (4.0, 8.0)),
    ],
)
@pytest.mark.skipif(
    build_alpine_problem_setup is None,
    reason="alpine example is not present in the current curated examples tree",
)
def test_alpine_constraint_cases_expose_feasible_reference_points(
    constraint_case,
    num_variables,
    expected_bounds,
):
    problem = build_alpine_problem_setup(
        num_variables=num_variables,
        constraint_case=constraint_case,
    )
    reference_point = problem["reference_full_point"]

    assert reference_point is not None
    assert torch.allclose(
        problem["domain"].lower,
        torch.full((problem["solver_dimension"],), expected_bounds[0], dtype=torch.float64),
    )
    assert torch.allclose(
        problem["domain"].upper,
        torch.full((problem["solver_dimension"],), expected_bounds[1], dtype=torch.float64),
    )
    constraint_values = problem["full_constraints"](reference_point)
    assert torch.max(constraint_values).item() <= 1e-10


@pytest.mark.parametrize(
    ("constraint_case", "num_variables"),
    [
        ("unconstrained", 6),
        ("sphere_leq", 2),
        ("combined", 2),
    ],
)
@pytest.mark.skipif(
    build_alpine_problem_setup is None or solve_alpine is None,
    reason="alpine example is not present in the current curated examples tree",
)
def test_alpine_smoke_uses_minlp_loop_without_crashing(constraint_case, num_variables):
    point, value, lower_bound, info = solve_alpine(
        num_variables=num_variables,
        constraint_case=constraint_case,
        npoints=8,
        split_dimensions=1,
        initial_split_dimensions=1,
        max_iterations=1,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
    )

    assert info["bound_method"] == "interval"
    assert info["log_every"] == 0
    assert info["constraint_case"] in {
        "unconstrained",
        "nonlinear_inequality",
        "combined_inequalities",
    }
    assert info["termination_reason"] in {
        "iteration_cap",
        "relative_gap_tolerance",
        "frontier_variable_span_tolerance",
        "frontier_exhausted",
        "terminal_frontier",
    }
    assert bool(torch.isfinite(lower_bound).item()) or bool(torch.isinf(lower_bound).item())
    if not isinstance(point, int):
        constraints = build_alpine_problem_setup(
            num_variables=num_variables,
            constraint_case=constraint_case,
        )["full_constraints"]
        if constraints is not None:
            full_point = build_alpine_problem_setup(
                num_variables=num_variables,
                constraint_case=constraint_case,
            )["reconstruct_full_point"](point)
            assert torch.max(constraints(full_point)).item() <= 1e-5
        assert lower_bound.item() <= value.item() + 1e-8


@pytest.mark.skipif(
    build_chimera_01_problem_setup is None,
    reason="chimera examples are not present in the current curated examples tree",
)
def test_chimera_mgw_c8_507_onc8_01_reference_solution_matches_best_primal_and_pyomo():
    problem = build_chimera_01_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    pyomo_model = problem["pyomo_model_builder"]()

    for idx, entry in enumerate(known_point.tolist()):
        pyomo_model.b[idx].set_value(float(entry))

    assert known_point.shape == (508,)
    assert torch.all((known_point == 0.0) | (known_point == 1.0))
    assert problem["constraints"] is None
    assert known_value.item() == pytest.approx(-CHIMERA_01_BEST_PRIMAL_OBJECTIVE, rel=0.0, abs=1e-12)
    assert pyomo_value(pyomo_model.obj) == pytest.approx(CHIMERA_01_BEST_PRIMAL_OBJECTIVE, rel=0.0, abs=1e-12)


@pytest.mark.skipif(
    build_chimera_02_problem_setup is None,
    reason="chimera examples are not present in the current curated examples tree",
)
def test_chimera_mgw_c8_507_onc8_02_reference_solution_matches_best_primal_and_pyomo():
    problem = build_chimera_02_problem_setup()
    known_point = problem["known_solution"]
    known_value = problem["interval_cost"](known_point)
    pyomo_model = problem["pyomo_model_builder"]()

    for idx, entry in enumerate(known_point.tolist()):
        pyomo_model.b[idx].set_value(float(entry))

    assert known_point.shape == (508,)
    assert torch.all((known_point == 0.0) | (known_point == 1.0))
    assert problem["constraints"] is None
    assert known_value.item() == pytest.approx(-CHIMERA_02_BEST_PRIMAL_OBJECTIVE, rel=0.0, abs=1e-12)
    assert pyomo_value(pyomo_model.obj) == pytest.approx(CHIMERA_02_BEST_PRIMAL_OBJECTIVE, rel=0.0, abs=1e-12)
