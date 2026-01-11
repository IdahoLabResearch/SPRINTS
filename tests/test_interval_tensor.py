import torch

from ..src.IntervalTensor import IntervalTensor


def test_division_with_zero_crossing_returns_infinite_interval():
    numerator = IntervalTensor(torch.tensor([1.0]), torch.tensor([2.0]))
    denominator = IntervalTensor(torch.tensor([-1.0]), torch.tensor([1.0]))

    result = numerator / denominator

    assert torch.isinf(result.lower).all()
    assert torch.isinf(result.upper).all()
    assert (result.lower < 0).all()
    assert (result.upper > 0).all()


def test_division_positive_interval():
    numerator = IntervalTensor(torch.tensor([1.0]), torch.tensor([2.0]))
    denominator = IntervalTensor(torch.tensor([2.0]), torch.tensor([4.0]))

    result = numerator / denominator

    assert (result.lower <= 0.25).all()
    assert (result.upper >= 1.0).all()


def test_division_negative_interval():
    numerator = IntervalTensor(torch.tensor([1.0]), torch.tensor([2.0]))
    denominator = IntervalTensor(torch.tensor([-4.0]), torch.tensor([-2.0]))

    result = numerator / denominator

    assert (result.lower <= -1.0).all()
    assert (result.upper >= -0.25).all()


def test_scalar_division_by_zero_expands_interval():
    numerator = IntervalTensor(torch.tensor([1.0]), torch.tensor([2.0]))

    result = numerator / 0.0

    assert torch.isinf(result.lower).all()
    assert torch.isinf(result.upper).all()
    assert (result.lower < 0).all()
    assert (result.upper > 0).all()
