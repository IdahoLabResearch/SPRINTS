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
