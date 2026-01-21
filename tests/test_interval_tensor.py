import math
from decimal import Decimal, getcontext

import torch

from interval_tensor import IntervalTensor


# High precision so Decimal arithmetic on exact float values is reliable.
getcontext().prec = 120


def D(x: float) -> Decimal:
    """Exact Decimal value of a Python float (including +/-inf)."""
    return Decimal.from_float(float(x))


def assert_contains_scalar(interval: IntervalTensor, value: Decimal):
    """Assert that a scalar Decimal value lies within a scalar IntervalTensor."""
    lo = D(float(interval.lower.item()))
    hi = D(float(interval.upper.item()))
    assert lo <= value <= hi, f"Expected {value} in [{lo}, {hi}]"


def sample_in(interval: IntervalTensor) -> float:
    """Sample a random scalar float from within a scalar interval."""
    r = torch.rand((), dtype=torch.float64, device=interval.lower.device)
    return float((interval.lower + (interval.upper - interval.lower) * r).item())


def check_random_containment_binary(
    op_it, op_dec, a_it: IntervalTensor, b_it: IntervalTensor, *, n_samples: int = 50
):
    """Monte Carlo containment check: for random a in A, b in B, ensure op(a,b) is in op(A,B)."""
    res = op_it(a_it, b_it)
    for _ in range(n_samples):
        a = sample_in(a_it)
        b = sample_in(b_it)
        exact = op_dec(D(a), D(b))
        assert_contains_scalar(res, exact)


def test_add_point_rounding_contains_large_plus_one():
    # 1e16 + 1 is not representable in float64 (rounds back to 1e16), so we need outward rounding.
    a = IntervalTensor(
        torch.tensor(1e16, dtype=torch.float64), torch.tensor(1e16, dtype=torch.float64)
    )
    res = a + 1
    exact = Decimal("10000000000000001")
    assert_contains_scalar(res, exact)


def test_mul_point_contains_exact_decimal_product():
    a = IntervalTensor(
        torch.tensor(1e16, dtype=torch.float64), torch.tensor(1e16, dtype=torch.float64)
    )
    b = 1.1
    res = a * b
    exact = D(1e16) * D(b)
    assert_contains_scalar(res, exact)


def test_abs_crossing_zero_has_zero_lower_bound():
    x = IntervalTensor(
        torch.tensor(-2.0, dtype=torch.float64), torch.tensor(3.0, dtype=torch.float64)
    )
    y = abs(x)
    assert float(y.lower.item()) == 0.0
    assert float(y.upper.item()) >= 3.0


def test_division_spanning_zero_is_unbounded():
    num = IntervalTensor(
        torch.tensor(1.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)
    )
    den = IntervalTensor(
        torch.tensor(-1.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    )
    res = num / den
    assert torch.isinf(res.lower).all() and (res.lower < 0).all()
    assert torch.isinf(res.upper).all() and (res.upper > 0).all()


def test_division_touches_zero_left_is_one_sided_unbounded():
    # 1 / [0, 2] = [1/2, +inf]
    num = IntervalTensor(
        torch.tensor(1.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    )
    den = IntervalTensor(
        torch.tensor(0.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)
    )
    res = num / den
    assert torch.isinf(res.upper).all() and (res.upper > 0).all()
    assert_contains_scalar(res, D(0.5))


def test_reverse_ops_work():
    x = IntervalTensor(
        torch.tensor(1.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)
    )
    res = 2 - x
    # Exact results are in [0, 1]. Note: outward rounding may step slightly below 0.
    assert float(res.lower.item()) <= 0.0
    assert float(res.upper.item()) >= 1.0


def test_random_containment_add_sub_mul():
    torch.manual_seed(0)

    def mk_interval(lo: float, hi: float) -> IntervalTensor:
        return IntervalTensor(
            torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64)
        )

    for _ in range(25):
        # Wider range including large magnitudes to exercise rounding.
        a0 = float((torch.rand(()) * 2 - 1).item()) * 1e6
        a1 = a0 + float(torch.rand(()).item()) * 1e6
        b0 = float((torch.rand(()) * 2 - 1).item()) * 1e6
        b1 = b0 + float(torch.rand(()).item()) * 1e6

        A = mk_interval(min(a0, a1), max(a0, a1))
        B = mk_interval(min(b0, b1), max(b0, b1))

        check_random_containment_binary(
            lambda x, y: x + y, lambda x, y: x + y, A, B, n_samples=40
        )
        check_random_containment_binary(
            lambda x, y: x - y, lambda x, y: x - y, A, B, n_samples=40
        )
        check_random_containment_binary(
            lambda x, y: x * y, lambda x, y: x * y, A, B, n_samples=40
        )


def test_random_containment_division_when_denominator_away_from_zero():
    torch.manual_seed(1)

    def mk_interval(lo: float, hi: float) -> IntervalTensor:
        return IntervalTensor(
            torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64)
        )

    for _ in range(25):
        # Numerator: moderate.
        a0 = float((torch.rand(()) * 2 - 1).item()) * 1000.0
        a1 = a0 + float(torch.rand(()).item()) * 1000.0
        A = mk_interval(min(a0, a1), max(a0, a1))

        # Denominator: keep it strictly away from 0.
        sign = -1.0 if torch.rand(()).item() < 0.5 else 1.0
        base = sign * (
            0.5 + float(torch.rand(()).item()) * 10.0
        )  # at least 0.5 away from 0
        width = float(torch.rand(()).item()) * 10.0
        b0 = base
        b1 = base + sign * width
        B = mk_interval(min(b0, b1), max(b0, b1))

        check_random_containment_binary(
            lambda x, y: x / y, lambda x, y: x / y, A, B, n_samples=40
        )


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
def test_cost_functions():
        '''
        This function tests a variety of linear, nonlinear, and bilinear cost functions
        The true global minima are known.
        '''
        X = IntervalTensor(torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 2.0]))
        Y = IntervalTensor(torch.tensor([-1.5, -2.0]), torch.tensor([0.5, 0.5]))
        Z = IntervalTensor(torch.tensor([torch.pi,1.]),torch.tensor([3*torch.pi/2,2.]))
        W = IntervalTensor(torch.tensor([0,1.]),torch.tensor([3*torch.pi/2,2.]))
        T = IntervalTensor(torch.tensor([-torch.pi,1.]),torch.tensor([3*torch.pi,2.]))
        def linear_cost(x,y,z,w,t):
        #The true global minimum is at [-2.5, 2]
            return x + y + z + w + t
        def quadratic_cost_one(x,y,z,w,t):
            # Global minimum should be at [pi**2, 4]
            return x**2 + y**2 + z**2 + w**2 + t**2
        def quadratic_cost_two(x,y,z,w,t):
            # Global minimum should be at [0, 16]
            return (x + y + z + w + t)**2
        def inverse_cost_one(x,y,z,w,t):
            # Global minimum should be at [ 1/ (1.5 + 6pi)**2, 1/(8.5)**2]
            return (x + y + z + w + t)**-2
        def inverse_cost_two(x,y,z,w,t):
            # Global minimum should be at [-inf, -inf]
            return x**-1 + y**-1 + z**-1 + w**-1 + t**-1
        def trig_cost(x,y,z,w,t):
            # Global minimum should be at [-inf, -.4399]
            return (x.__sin__() + y.__cos__() + z.__sin__()/z.__cos__())/(w + t)**2
        def bilinear_cost_one(x,y,z,w,t):
            # Global Minimum should be at [-81pi**3/8, -32]
            return x*y*z*w*t
        def bilinear_cost_two(x,y,z,w,t):
            # Global Minimum should be at [0,0]
            return x**2*y**2*z**2*w**2*t**2
        functions = [linear_cost,quadratic_cost_one,quadratic_cost_two,inverse_cost_one,inverse_cost_two,trig_cost,bilinear_cost_one,bilinear_cost_two]
        bounds = [torch.tensor([-2.5,2],dtype = torch.float64),torch.tensor([torch.pi**2,4],dtype = torch.float64),torch.tensor([0,16],dtype = torch.float64),torch.tensor([1/(1.5+6*torch.pi)**2,1/(8.5)**2],dtype = torch.float64),torch.tensor([float("-inf"),float("-inf")],dtype = torch.float64),torch.tensor([float("-inf"),torch.tensor(-.4399)],dtype = torch.float64),torch.tensor([-81*torch.pi**3/8,-32],dtype = torch.float64),torch.tensor([0,0],dtype = torch.float64)]
        for func,bound in zip(functions,bounds):
            #print(bound)
            res_cost = func(X,Y,Z,W,T)
            #print(res_cost.lower[0] - bound[0])
            okay = (res_cost.lower <= bound) & (bound <= res_cost.upper)
            print(okay)
            assert(torch.all(okay) | torch.allclose(res_cost.lower[0], bound[0]))