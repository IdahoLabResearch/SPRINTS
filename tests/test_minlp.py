import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pytest
import torch

import MINLP as minlp_module
from MINLP import optimize
from interval_analysis import IntervalTensor
from nvs20 import KNOWN_GLOBAL_OBJECTIVE, build_problem_setup, solve_nvs20

torch.set_default_dtype(torch.float64)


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


def test_minlp_uniform_split_points_create_multiple_mixed_children():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[5.0, 3.0]], dtype=torch.float64)
    integer_mask = torch.tensor([True, False], dtype=torch.bool)

    child_lower, child_upper = minlp_module._split_boxes_mixed(
        lower,
        upper,
        integer_mask=integer_mask,
        n=1,
        strategy="uniform",
        split_points=2,
        epsilon=1e-9,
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


def test_minlp_golden_split_points_must_equal_one():
    domain = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([5.0], dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="split_points must be 1 when split strategy is 'golden'"):
        optimize(
            domain,
            lambda x: (x[0] - 2.0) ** 2,
            constraints=None,
            split_strategy="golden",
            split_points=2,
            max_iterations=1,
        )


def test_minlp_termination_checker_supports_box_width_tolerance():
    checker = minlp_module._build_termination_checker(
        dim=2,
        integer_mask=torch.zeros((2,), dtype=torch.bool),
        branching_tolerance=1e-3,
        relative_gap_tolerance=1e-12,
        box_width_tolerance=0.1,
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
    assert reason == "box_width_tolerance"
    assert not certified
    assert metrics["max_box_width"].item() <= 0.1 + 1e-12


def test_minlp_termination_checker_supports_frontier_variable_span_tolerance():
    checker = minlp_module._build_termination_checker(
        dim=2,
        integer_mask=torch.zeros((2,), dtype=torch.bool),
        branching_tolerance=1e-3,
        relative_gap_tolerance=1e-12,
        box_width_tolerance=0.05,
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
    assert info["split_strategy"] == "golden"
    assert info["split_points"] == 1
    assert info["termination_reason"] in {
        "iteration_cap",
        "relative_gap_tolerance",
        "box_width_tolerance",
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
