import torch

from interval_analysis.interval_tensor import IntervalTensor
from utils import feasibility_via_points, get_convergence_checker, rule_out_domains


torch.set_default_dtype(torch.float64)


def test_feasibility_via_points_matches_vectorized_sampling():
    lower = torch.tensor([[0.0, 0.0], [0.2, 0.1]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0], [0.8, 0.9]], dtype=torch.float64)

    def interval_cost(values):
        return values[0] + 0.5 * values[1]

    torch.manual_seed(0)
    sampled = feasibility_via_points(
        lower,
        upper,
        constraints=None,
        interval_cost=interval_cost,
        npoints=16,
    )

    torch.manual_seed(0)
    total_samples = lower.shape[0] * 16
    domain_idx = torch.div(
        torch.arange(total_samples, dtype=torch.long),
        16,
        rounding_mode="floor",
    )
    random_points = torch.rand((total_samples, lower.shape[1]), dtype=lower.dtype)
    points = lower[domain_idx] + random_points * (upper - lower)[domain_idx]
    costs = interval_cost(points.T)
    expected = points[costs.argmin()]

    assert torch.allclose(sampled, expected)


def test_rule_out_domains_skips_gradient_work_when_constraints_prune_everything():
    lower = torch.tensor([[0.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
    upper = torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=torch.float64)
    mins = torch.zeros(2, dtype=torch.float64)
    maxes = torch.ones(2, dtype=torch.float64)

    def constraints(_values):
        infeasible = torch.ones((1, lower.shape[0]), dtype=torch.float64)
        return IntervalTensor(infeasible, infeasible)

    def grad_fn(*_args):
        raise AssertionError("Gradient pruning should be skipped when no boxes survive constraints.")

    kept_lower, kept_upper = rule_out_domains(
        lower,
        upper,
        constraints=constraints,
        grad_fn=grad_fn,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=torch.ones((2, 1), dtype=torch.bool),
    )

    assert kept_lower.shape == (0, 2)
    assert kept_upper.shape == (0, 2)


def test_width_convergence_uses_global_variable_span_across_active_boxes():
    checker = get_convergence_checker("width", epsilon=0.1)
    lower = torch.tensor([[0.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
    upper = torch.tensor([[0.05, 0.08], [0.58, 0.59]], dtype=torch.float64)

    assert not checker(
        torch.tensor(float("inf"), dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        lower,
        upper,
    )

    lower = torch.tensor([[0.10, 0.20], [0.12, 0.22]], dtype=torch.float64)
    upper = torch.tensor([[0.15, 0.28], [0.18, 0.27]], dtype=torch.float64)
    assert checker(
        torch.tensor(float("inf"), dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        lower,
        upper,
    )


def test_diameter_alias_matches_width_convergence():
    width_checker = get_convergence_checker("width", epsilon=0.1)
    diameter_checker = get_convergence_checker("diameter", epsilon=0.1)
    lower = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    upper = torch.tensor([[0.15, 0.28]], dtype=torch.float64)

    width_result = width_checker(
        torch.tensor(float("inf"), dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        lower,
        upper,
    )
    diameter_result = diameter_checker(
        torch.tensor(float("inf"), dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        lower,
        upper,
    )

    assert width_result == diameter_result
