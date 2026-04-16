import pytest
import torch

from interval_analysis import IntervalTensor
import optimizer.MINLP as minlp_module
import utilities.utils as utils_module


torch.set_default_dtype(torch.float64)


def test_normalize_integer_mask_accepts_boolean_sequence():
    mask = minlp_module._normalize_integer_mask(
        [True, False, True],
        dim=3,
        device=torch.device("cpu"),
    )

    assert torch.equal(mask, torch.tensor([True, False, True]))


def test_normalize_integer_mask_rejects_bad_boolean_tensor_length():
    with pytest.raises(ValueError, match="Boolean integer mask must have length 3"):
        minlp_module._normalize_integer_mask(
            torch.tensor([True, False]),
            dim=3,
            device=torch.device("cpu"),
        )


def test_normalize_integer_mask_rejects_out_of_bounds_indices():
    with pytest.raises(ValueError, match="integer_indices must lie in"):
        minlp_module._normalize_integer_mask(
            [0, 3],
            dim=3,
            device=torch.device("cpu"),
        )


def test_constraint_lower_matrix_normalizes_interval_tuple_and_scalar_entries():
    interval_value = IntervalTensor(
        torch.tensor([0.0, 2.0]),
        torch.tensor([1.0, 3.0]),
    )
    lowered = minlp_module._constraint_lower_matrix(
        (interval_value, 4.0),
        num_boxes=2,
    )

    assert lowered.shape == (2, 2)
    assert torch.allclose(lowered[0], torch.tensor([0.0, 2.0]))
    assert torch.allclose(lowered[1], torch.tensor([4.0, 4.0]))


def test_constraint_lower_matrix_transposes_box_major_tensors():
    raw = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    lowered = minlp_module._constraint_lower_matrix(raw, num_boxes=2)

    assert lowered.shape == (2, 2)
    assert torch.allclose(lowered, raw)


def test_constraint_lower_matrix_rejects_unsupported_values():
    with pytest.raises(TypeError, match="Unsupported constraint output type"):
        minlp_module._constraint_lower_matrix(object(), num_boxes=1)


def test_filter_by_interval_constraints_returns_original_boxes_on_type_error():
    lower = torch.tensor([[0.0], [1.0]])
    upper = torch.tensor([[0.5], [1.5]])

    def constraints(_x):
        raise TypeError("interval evaluation unsupported")

    kept_lower, kept_upper, keep_mask = minlp_module._filter_by_interval_constraints(
        lower,
        upper,
        constraints=constraints,
        max_constraint_violation=0.0,
        return_keep_mask=True,
    )

    assert torch.equal(kept_lower, lower)
    assert torch.equal(kept_upper, upper)
    assert torch.equal(keep_mask, torch.tensor([True, True]))


def test_filter_by_interval_constraints_prunes_infeasible_boxes():
    lower = torch.tensor([[0.0], [1.0]])
    upper = torch.tensor([[0.5], [1.5]])

    def constraints(_x):
        return IntervalTensor(
            torch.tensor([[0.0, 2.0]]),
            torch.tensor([[0.0, 2.0]]),
        )

    kept_lower, kept_upper, keep_mask = minlp_module._filter_by_interval_constraints(
        lower,
        upper,
        constraints=constraints,
        max_constraint_violation=0.5,
        return_keep_mask=True,
    )

    assert torch.equal(kept_lower, lower[:1])
    assert torch.equal(kept_upper, upper[:1])
    assert torch.equal(keep_mask, torch.tensor([True, False]))


def test_expand_small_integer_boxes_enumerates_singletons():
    lower = torch.tensor([[0.0, 10.0]])
    upper = torch.tensor([[2.0, 12.0]])
    integer_mask = torch.tensor([True, False])

    expanded_lower, expanded_upper = minlp_module._expand_small_integer_boxes(
        lower,
        upper,
        integer_mask=integer_mask,
        max_enumeration_width=2,
    )

    assert expanded_lower.shape == (3, 2)
    assert torch.allclose(expanded_lower[:, 0], torch.tensor([0.0, 1.0, 2.0]))
    assert torch.allclose(expanded_upper[:, 0], torch.tensor([0.0, 1.0, 2.0]))
    assert torch.allclose(expanded_lower[:, 1], torch.tensor([10.0, 10.0, 10.0]))
    assert torch.allclose(expanded_upper[:, 1], torch.tensor([12.0, 12.0, 12.0]))


def test_filter_box_batch_requires_pruner_keep_mask_when_requested():
    lower = torch.tensor([[0.0], [1.0]])
    upper = torch.tensor([[0.5], [1.5]])

    def domain_pruner(lower_arg, upper_arg):
        return lower_arg, upper_arg

    with pytest.raises(RuntimeError, match="requires a domain pruner that returns keep_mask"):
        minlp_module._filter_box_batch(
            lower,
            upper,
            integer_mask=torch.tensor([False]),
            constraints=None,
            domain_pruner=domain_pruner,
            max_constraint_violation=0.0,
            return_keep_mask=True,
        )


def test_resolve_constraint_dependency_mask_uses_affine_rows():
    class Constraints:
        affine_a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        affine_covers_all_constraints = True

    mask = minlp_module._resolve_constraint_dependency_mask(
        Constraints(),
        dim=2,
        device=torch.device("cpu"),
    )

    assert torch.equal(mask, torch.tensor([[True, False], [False, True]]))


def test_continuous_cut_and_resolve_split_points_validate_strategy():
    with pytest.raises(ValueError, match="Unsupported split strategy"):
        minlp_module._continuous_cut(
            torch.tensor([0.0]),
            torch.tensor([1.0]),
            strategy="bad",
        )

    with pytest.raises(ValueError, match="must be 1 when split strategy is 'golden'"):
        minlp_module._resolve_split_points(
            strategy="golden",
            split_points=2,
            argument_name="split_points",
        )


def test_gradient_smear_scores_handles_tuple_gradients():
    lower = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    upper = torch.tensor([[2.0, 4.0], [3.0, 6.0]])

    def grad_fn(*_args):
        return (
            torch.tensor([1.0, -3.0]),
            torch.tensor([2.0, 1.0]),
        )

    scores = minlp_module._gradient_smear_scores(
        lower,
        upper,
        grad_fn=grad_fn,
    )

    expected = torch.tensor([[2.0, 8.0], [6.0, 4.0]])
    assert torch.allclose(scores, expected)


def test_compute_mccormick_lower_bounds_with_fallback_uses_single_box_recovery():
    lower = torch.tensor([[0.0], [1.0]])
    upper = torch.tensor([[1.0], [2.0]])

    def interval_lower_bound_fn(lower_arg, upper_arg):
        del lower_arg, upper_arg
        return torch.tensor([1.0, 2.0])

    def mc_lower_bound_fn(lower_arg, upper_arg):
        if lower_arg.shape[0] == 2:
            del upper_arg
            return torch.tensor([float("nan"), 5.0])
        del upper_arg
        return torch.tensor([3.0])

    bounds = minlp_module._compute_mccormick_lower_bounds_with_fallback(
        lower,
        upper,
        interval_lower_bound_fn=interval_lower_bound_fn,
        mc_lower_bound_fn=mc_lower_bound_fn,
    )

    assert torch.allclose(bounds, torch.tensor([3.0, 5.0]))


def test_build_constraint_dependency_mask_handles_empty_and_invalid_dim():
    empty = utils_module.build_constraint_dependency_mask({}, dim=2, num_constraints=3)
    assert empty.shape == (2, 3)
    assert not empty.any()

    with pytest.raises(ValueError, match="dim must be non-negative"):
        utils_module.build_constraint_dependency_mask({}, dim=-1)


def test_stack_constraint_values_and_point_is_feasible_handle_scalars_and_none():
    x = torch.tensor([[1.0], [2.0]])

    none_values = utils_module.stack_constraint_values(None, x)
    assert none_values.shape == (0, 1)

    def scalar_constraints(_x):
        return [0.0, -1.0]

    values = utils_module.stack_constraint_values(scalar_constraints, x)
    assert torch.allclose(values, torch.tensor([[0.0], [-1.0]]))
    assert utils_module.point_is_feasible(
        x,
        scalar_constraints,
        max_constraint_violation=0.0,
    )


def test_feasibility_via_points_requires_upper_when_not_given_interval_tensor():
    with pytest.raises(ValueError, match="upper must be provided"):
        utils_module.feasibility_via_points(
            torch.tensor([[0.0, 0.0]]),
            None,
            constraints=None,
            interval_cost=lambda values: values[0],
            npoints=1,
        )


def test_feasibility_via_points_checks_nonlinear_constraints_when_affine_metadata_is_partial():
    lower = torch.tensor([[0.1]], dtype=torch.float64)
    upper = torch.tensor([[0.2]], dtype=torch.float64)

    def mixed_constraints(x):
        values = x[0]
        return torch.stack((values - 0.5, 0.3 - values), dim=0)

    mixed_constraints.affine_a = torch.tensor([[1.0]], dtype=torch.float64)
    mixed_constraints.affine_b = torch.tensor([-0.5], dtype=torch.float64)
    mixed_constraints.constraint_exprs = ("affine", "nonlinear")

    point = utils_module.feasibility_via_points(
        lower,
        upper,
        constraints=mixed_constraints,
        interval_cost=lambda values: values[0],
        npoints=4,
    )

    assert point == -1


def test_feasibility_via_points_checks_all_constraints_when_partial_affine_metadata_has_no_exprs():
    lower = torch.tensor([[0.1]], dtype=torch.float64)
    upper = torch.tensor([[0.2]], dtype=torch.float64)

    def mixed_constraints(x):
        values = x[0]
        return torch.stack((values - 0.5, 0.3 - values), dim=0)

    mixed_constraints.affine_a = torch.tensor([[1.0]], dtype=torch.float64)
    mixed_constraints.affine_b = torch.tensor([-0.5], dtype=torch.float64)
    mixed_constraints.affine_covers_all_constraints = False

    point = utils_module.feasibility_via_points(
        lower,
        upper,
        constraints=mixed_constraints,
        interval_cost=lambda values: values[0],
        npoints=4,
    )

    assert point == -1


def test_optimize_affine_reports_lower_bound_certificate():
    X = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )

    def objective(x):
        return x[0] * (1.0 - x[0]) + 1.0

    point, value, lower_bound, info = minlp_module.optimize(
        X,
        objective,
        bound_method="affine",
        top_k_boxes=1,
        npoints=4,
        max_iterations=0,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
        require_affine_no_interval_fallback=True,
    )

    del point, value, lower_bound
    certificate = info["lower_bound_certificate"]
    trace = info["affine_lower_bound_trace"]

    assert certificate is not None
    assert certificate["bound_method"] == "affine"
    assert certificate["certificate_label"] == "affine_only_no_standard_interval_fallback"
    assert certificate["runtime_verification_passed"]
    assert certificate["standard_interval_fallback_detected"] is False
    assert trace is not None
    assert trace["fallback_free"]
    assert trace["evaluation_count"] >= 1
    assert trace["final_result_affine_count"] == trace["evaluation_count"]


def test_optimize_affine_raises_when_interval_fallback_is_required():
    X = IntervalTensor(
        torch.tensor([-1.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )

    def objective(x):
        return abs(x[0])

    with pytest.raises(
        RuntimeError,
        match="Affine lower-bound evaluation fell back to standard interval logic: abs:domain_crosses_zero=\\d+",
    ):
        minlp_module.optimize(
            X,
            objective,
            bound_method="affine",
            top_k_boxes=1,
            npoints=4,
            max_iterations=0,
            log_every=0,
            require_affine_no_interval_fallback=True,
        )


def test_point_feasibility_mask_batch_preserves_constraint_major_square_outputs():
    points = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

    def square_constraints(_x):
        return torch.tensor(
            [[-1.0, 1.0], [-1.0, -1.0]],
            dtype=torch.float64,
        )

    mask = utils_module._point_feasibility_mask_batch(
        points,
        square_constraints,
        max_constraint_violation=0.0,
    )

    assert torch.equal(mask, torch.tensor([True, False]))


def test_optimize_rejects_infeasible_local_candidate_before_updating_incumbent(monkeypatch):
    X = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )

    def objective(x):
        return x[0]

    def constraints(x):
        return x[0] - 0.25

    def fake_local_candidate(*args, **kwargs):
        del args, kwargs
        return torch.tensor([1.0], dtype=torch.float64)

    monkeypatch.setattr(minlp_module, "_select_local_min_candidate", fake_local_candidate)

    point, value, lower_bound, info = minlp_module.optimize(
        X,
        objective,
        constraints=constraints,
        bound_method="interval",
        top_k_boxes=1,
        npoints=1,
        initial_split_dimensions=0,
        split_dimensions=1,
        split_points=1,
        max_iterations=1,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
    )

    assert not torch.allclose(point, torch.tensor([1.0], dtype=torch.float64))
    assert torch.max(utils_module.stack_constraint_values(constraints, point)).item() <= 0.0
    assert lower_bound.item() <= value.item() + 1e-12
    assert info["incumbent_found"]


def test_termination_checker_uses_terminal_frontier_for_scalar_boxes():
    lower = torch.tensor([[0.0], [2.0e-16]], dtype=torch.float64)
    upper = torch.tensor([[1.0e-16], [3.0e-16]], dtype=torch.float64)
    checker = minlp_module._build_termination_checker(
        dim=1,
        integer_mask=torch.tensor([False]),
        box_width_tolerance=1.0e-16,
        relative_gap_tolerance=1.0e-12,
        frontier_span_tolerance=1.0e-20,
        max_iterations=5,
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
    assert metrics["max_box_width"].item() <= 1.0e-16


def test_optimize_reports_frontier_hull_interval_when_frontier_span_collapses():
    X = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([5.0e-9], dtype=torch.float64),
    )

    def objective(x):
        return x[0] * (1.0 - x[0]) + 1.0

    point, value, lower_bound, info = minlp_module.optimize(
        X,
        objective,
        bound_method="interval",
        frontier_span_tolerance=1.0e-8,
        box_width_tolerance=1.0e-16,
        top_k_boxes=1,
        npoints=1,
        max_iterations=5,
        log_every=0,
        return_lower_bound=True,
        return_info=True,
    )

    assert point == -1
    assert info["termination_reason"] == "frontier_variable_span_tolerance"
    assert info["reported_value_kind"] == "frontier_hull_interval"
    assert info["reported_objective_interval_upper"] is not None
    assert value.item() == pytest.approx(info["reported_objective_interval_upper"].item())
    assert lower_bound.item() == pytest.approx(info["reported_objective_interval_lower"].item())
