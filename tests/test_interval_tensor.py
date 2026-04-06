import contextlib
import io
import math
from decimal import Decimal, getcontext
from pathlib import Path

import calphad.main as main_module
import interval_analysis.interval_tensor as interval_tensor_module
import pytest
import torch
from interval_analysis.interval_tensor import IntervalBool, IntervalTensor
from mccormick.mccormick import (
    McCormickTensor,
    compile_mccormick_program,
    create_mc_tuple,
    evaluate_compiled_mccormick_cuts,
)
import mccormick.mccormick as mccormick_module
import optimizer.optimization_loop as optimization_loop_module
from optimizer.optimization_loop import optimize
import sympy as sp
import utilities.utils as utils_module
from utilities.utils import (
    build_constraint_dependency_mask,
    build_lower_bound_fn,
    compute_mc_lower_bounds,
    compute_interval_lower_bounds,
    feasibility_via_points,
    propagate_constraint_boxes,
    rule_out_domains,
    stack_symbolic_outputs,
    split_boxes_multidim,
    split_boxes_multidim_golden,
    tighten_linear_boxes_via_lp,
    sympy_grad_lambdas,
)
torch.set_default_dtype(torch.float64)
# High precision so Decimal arithmetic on exact float values is reliable.
getcontext().prec = 120


def test_torch_function_registry_aliases_remain_compatible():
    assert (
        interval_tensor_module._TORCH_FUNCTION_IMPLEMENTATIONS
        is interval_tensor_module._TORCH_DISPATCH
    )
    assert (
        mccormick_module._TORCH_FUNCTION_IMPLEMENTATIONS_MC
        is mccormick_module._TORCH_DISPATCH_MC
    )
    assert interval_tensor_module.implements is interval_tensor_module.register_torch_function_impl
    assert mccormick_module.implements_mc is mccormick_module.register_mc_torch_function_impl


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


def test_stack_symbolic_outputs_mixed_interval_and_scalar_is_stacked():
    x = (
        IntervalTensor(
            torch.tensor([0.0, 1.0], dtype=torch.float64),
            torch.tensor([2.0, 3.0], dtype=torch.float64),
        ),
    )
    interval_value = IntervalTensor(
        torch.tensor([10.0, 20.0], dtype=torch.float64),
        torch.tensor([11.0, 21.0], dtype=torch.float64),
    )

    out = stack_symbolic_outputs((interval_value, 5.0, -2.0), x)

    assert isinstance(out, IntervalTensor)
    expected = torch.tensor([[10.0, 20.0], [5.0, 5.0], [-2.0, -2.0]], dtype=torch.float64)
    assert torch.equal(out.lower, expected)
    assert torch.equal(out.upper[0], torch.tensor([11.0, 21.0], dtype=torch.float64))
    assert torch.equal(out.upper[1:], expected[1:])


def test_stack_symbolic_outputs_pure_scalars_with_interval_input():
    x = (
        IntervalTensor(
            torch.tensor([1.0, 3.0], dtype=torch.float64),
            torch.tensor([2.0, 4.0], dtype=torch.float64),
        ),
    )

    out = stack_symbolic_outputs([1.5, -3.0], x)

    assert isinstance(out, IntervalTensor)
    expected = torch.tensor([[1.5, 1.5], [-3.0, -3.0]], dtype=torch.float64)
    assert torch.equal(out.lower, expected)
    assert torch.equal(out.upper, expected)


def test_stack_symbolic_outputs_single_scalar_with_tensor_input():
    x = (torch.tensor([2.0, 4.0], dtype=torch.float64),)

    out = stack_symbolic_outputs(7.0, x)

    assert isinstance(out, torch.Tensor)
    expected = torch.tensor([[7.0, 7.0]], dtype=torch.float64)
    assert torch.equal(out, expected)


def test_stack_symbolic_outputs_preserves_already_stacked_interval_output():
    x = (
        IntervalTensor(
            torch.tensor([0.0, 0.5], dtype=torch.float64),
            torch.tensor([1.0, 1.5], dtype=torch.float64),
        ),
    )
    already_stacked = IntervalTensor(
        torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64),
        torch.tensor([[0.5, 0.6], [0.7, 0.8]], dtype=torch.float64),
    )

    out = stack_symbolic_outputs(already_stacked, x)

    assert torch.equal(out.lower, already_stacked.lower)
    assert torch.equal(out.upper, already_stacked.upper)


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
torch.set_default_dtype(torch.float64)
def test_abs():
    # mixed-sign intervals
    X = IntervalTensor(torch.tensor([-2.0, -1.0]),
                       torch.tensor([-1.0,  2.0]))
    Y = torch.abs(X)

    # unbounded intervals
    Z = IntervalTensor(torch.tensor([float("-inf"), -3.0]),
                       torch.tensor([float("inf"),   5.0]))
    W = torch.abs(Z)
    # TODO: fill in expected bounds
    assert(torch.allclose(Y.lower, torch.tensor([1.,0.])))
    assert(torch.allclose(Y.upper, torch.tensor([2.,2.])))
    assert(torch.allclose(W.lower, torch.tensor([0.,0.])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),5.])))


def test_sin():
    # Upper Bound Crosses pi/2
    X = IntervalTensor(torch.tensor([-4.0, -1.0]),
                       torch.tensor([-2.0,  2.0]))
    X1 = torch.sin(X)

    # interval spans more than 2π → should hit -1 and 1
    Y = IntervalTensor(torch.tensor([-2 * torch.pi, -3.0]),
                       torch.tensor([ 3.0,           2*torch.pi]))
    Y1 = torch.sin(Y)

    # unbounded input
    Z = IntervalTensor(torch.tensor([float("-inf"), 1.]),
                       torch.tensor([float("inf"),   1.5]))
    Z1 = torch.sin(Z)


    assert(torch.allclose(X1.lower, torch.sin(torch.tensor([-2.,-1.]))))
    assert(torch.allclose(X1.upper, torch.sin(torch.tensor([-4.,torch.pi/2]))))
    assert(torch.allclose(Y1.lower, torch.tensor([-1.,-1.])))
    assert(torch.allclose(Y1.upper, torch.tensor([1.,1.])))
    assert(torch.allclose(Z1.lower, torch.tensor([-1.,0.8414709568])))
    assert(torch.allclose(Z1.upper, torch.tensor([1.,0.9974949956])))


def test_cos():
    # finite intervals, upper bound crosses 0
    X = IntervalTensor(torch.tensor([-4.0, -1.0]),
                       torch.tensor([-3.0,  2.0]))
    X1 = torch.cos(X)

    # interval spans more than 2π
    Y = IntervalTensor(torch.tensor([-2 * torch.pi, -2.0]),
                       torch.tensor([ 3.0,          2*torch.pi]))
    Y1 = torch.cos(Y)

    # unbounded input and regular interval
    Z = IntervalTensor(torch.tensor([float("-inf"), 99.]),
                       torch.tensor([float("inf"),   100.0]))
    Z1 = torch.cos(Z)

    assert(torch.allclose(X1.lower, torch.cos(torch.tensor([-torch.pi,-2.]))))
    assert(torch.allclose(X1.upper, torch.cos(torch.tensor([-4.,0.]))))
    assert(torch.allclose(Y1.lower, torch.tensor([-1.,-1.])))
    assert(torch.allclose(Y1.upper, torch.tensor([1.,1.])))
    assert(torch.allclose(Z1.lower, torch.tensor([-1.,0.0398208797])))
    assert(torch.allclose(Z1.upper, torch.tensor([1.,0.8623188734])))


def test_tanh():
    # finite
    X = IntervalTensor(torch.tensor([-2.0, -1.0]),
                       torch.tensor([ 1.0,  2.0]))
    Y = torch.tanh(X)

    # includes -inf / +inf
    Z = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    W = torch.tanh(Z)

    # TODO: fill in expected bounds
    assert(torch.allclose(Y.lower, torch.tensor([-0.9640275835990906,-0.7615941762924194])))
    assert(torch.allclose(Y.upper, torch.tensor([0.7615941762924194,0.9640275835990906])))
    assert(torch.allclose(W.lower, torch.tensor([-1.,-0.7615941763])))
    assert(torch.allclose(W.upper, torch.tensor([1.,1.])))


def test_log():
    # valid domain
    X = IntervalTensor(torch.tensor([0.0, 1.0]),
                       torch.tensor([0.1, 1.1]))
    Y = torch.log(X)

    # crosses / includes invalid domain
    Z = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    W = torch.log(Z)

    assert(torch.allclose(Y.lower, torch.tensor([float("-inf"),0])))
    assert(torch.allclose(Y.upper, torch.tensor([-2.3025851249694824,0.0953102037310600])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf"),float("-inf")])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),4.6051702499389648])))


def test_interval_log_matches_torch_log_and_tracks_entropy_source():
    x = IntervalTensor(
        torch.tensor([0.0, 0.2], dtype=torch.float64),
        torch.tensor([0.5, 0.8], dtype=torch.float64),
    )

    direct = x.log()
    dispatched = torch.log(x)

    assert torch.equal(direct.lower, dispatched.lower)
    assert torch.equal(direct.upper, dispatched.upper)
    assert direct.entropy_source is x
    assert dispatched.entropy_source is x


def test_sqrt():
    # valid domain
    X = IntervalTensor(torch.tensor([0.0, 1.0]),
                       torch.tensor([0.1, 1.1]))
    Y = torch.sqrt(X)

    # includes invalid domain
    Z = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    W = torch.sqrt(Z)
    # TODO: fill in expected bounds / domain behavior
    assert(torch.allclose(Y.lower, torch.tensor([0.,1.])))
    assert(torch.allclose(Y.upper, torch.tensor([0.3162277638912201,1.0488088130950928])))
    assert(torch.allclose(W.lower, torch.tensor([0.,0.])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),10.])))


def test_add():
    # finite
    X = IntervalTensor(torch.tensor([0.0, 1.0]),
                       torch.tensor([0.1, 1.1]))
    Y = IntervalTensor(torch.tensor([-2.0, -1.0]),
                       torch.tensor([ 3.0,  2.0]))
    Z = torch.add(X, Y)

    # unbounded
    A = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    B = IntervalTensor(torch.tensor([-5.0, float("-inf")]),
                       torch.tensor([ 7.0, float("inf")]))
    C = torch.add(A, B)

    # TODO: fill in expected bounds
    assert(torch.allclose(Z.lower, torch.tensor([-2.,0.])))
    assert(torch.allclose(Z.upper, torch.tensor([3.1,3.1])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),float("-inf")])))
    assert(torch.allclose(C.upper, torch.tensor([float("inf"),float("inf")])))
import torch

def test_sub():
    # basic finite intervals
    X = IntervalTensor(torch.tensor([0.0, -2.0]), torch.tensor([1.0, 3.0]))
    Y = IntervalTensor(torch.tensor([-1.0, 0.5]), torch.tensor([2.0, 2.5]))
    Z = torch.sub(X, Y)  # or X - Y
    # edge: subtracting huge / unbounded intervals
    A = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    B = IntervalTensor(torch.tensor([-5.0, float("-inf")]),
                       torch.tensor([ 7.0, float("inf")]))
    C = torch.sub(A, B)
    # edge: "point" intervals and broadcasting-ish shapes
    P = IntervalTensor(torch.tensor([2.0,2.0]), 
                       torch.tensor([3.0,4.]))
    Q = IntervalTensor(torch.tensor([-1.0, 3.0]), 
                       torch.tensor([4.0, 5.0]))
    R = torch.sub(P,Q,alpha = 2.)
    threw = False
    try:
        torch.sub(P, Q,alpha = float("-inf"))
    except ValueError:
        threw = True
    assert(threw)
    threw = False
    try:
        torch.sub(P, Q,alpha = float("inf"))
    except ValueError:
        threw = True
    assert(threw)

    # TODO: fill in expected bounds
    assert(torch.allclose(Z.lower, torch.tensor([-2.,-4.5])))
    assert(torch.allclose(Z.upper, torch.tensor([2.,2.5])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),float("-inf")])))
    assert(torch.allclose(C.upper, torch.tensor([float("inf"),float("inf")])))
    assert(torch.allclose(R.lower, torch.tensor([-6.,-8.])))
    assert(torch.allclose(R.upper, torch.tensor([5.,-2.])))


def test_mul():
    # finite: all sign combinations to force min/max from different corners
    X = IntervalTensor(torch.tensor([-2.0,  1.0, -1.0,  0.0]),
                       torch.tensor([-1.0,  2.0,  3.0,  1.0]))  # includes a point interval at 0
    Y = IntervalTensor(torch.tensor([-3.0, -2.0,  2.0, -5.0]),
                       torch.tensor([-1.0, -1.0,  4.0,  5.0]))
    Z = torch.mul(X, Y)  # or X * Y

    # edge: multiplying by unbounded intervals
    A = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    B = IntervalTensor(torch.tensor([-2.0,  0.0]),
                       torch.tensor([ 3.0,  1.0]))  # includes point 0 to test 0 * inf handling
    C = torch.mul(A, B)

    # edge: very small interval around zero (numerical stability)
    E = IntervalTensor(torch.tensor([-1e-12]), 
                       torch.tensor([1e-12]))
    F = IntervalTensor(torch.tensor([1e-12]), 
                       torch.tensor([1e12]))
    G = torch.mul(E, F)

    threw = False
    try:
        torch.mul(G,other = float("-inf"))
    except ValueError:
        threw = True
    assert(threw)
    threw = False
    try:
        torch.mul(X,other = float("inf"))
    except ValueError:
        threw = True
    assert(threw)

    # TODO: fill in expected bounds
    assert(torch.allclose(Z.lower, torch.tensor([1.,-4.,-4.,-5.])))
    assert(torch.allclose(Z.upper, torch.tensor([6.,-1.,12.,5.])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),-1.])))
    assert(torch.allclose(C.upper, torch.tensor([float("inf"),100.])))
    assert(torch.allclose(G.lower, torch.tensor([-1.])))
    assert(torch.allclose(G.upper, torch.tensor([1.])))


def test_torch_mul_accepts_tensor_other_without_ambiguous_bool():
    x = IntervalTensor(
        torch.tensor([1.0, -2.0], dtype=torch.float64),
        torch.tensor([2.0, 3.0], dtype=torch.float64),
    )
    other = torch.tensor([4.0, -5.0], dtype=torch.float64)

    out = torch.mul(x, other)

    assert torch.all(out.lower <= torch.tensor([4.0, -15.0], dtype=torch.float64))
    assert torch.all(out.upper >= torch.tensor([8.0, 10.0], dtype=torch.float64))


def test_torch_sub_accepts_scalar_tensor_alpha():
    x = IntervalTensor(
        torch.tensor([1.0, -2.0], dtype=torch.float64),
        torch.tensor([2.0, 3.0], dtype=torch.float64),
    )
    y = IntervalTensor(
        torch.tensor([0.5, -1.0], dtype=torch.float64),
        torch.tensor([1.0, 2.0], dtype=torch.float64),
    )

    out = torch.sub(x, y, alpha=torch.tensor(2.0))

    assert torch.all(out.lower <= torch.tensor([-1.0, -6.0], dtype=torch.float64))
    assert torch.all(out.upper >= torch.tensor([1.0, 5.0], dtype=torch.float64))


def test_true_divide():
    # finite: denominators that do NOT cross zero
    X = IntervalTensor(torch.tensor([-2.0,  1.0]),
                       torch.tensor([ 2.0,  3.0]))
    Y = IntervalTensor(torch.tensor([ 1.0, -3.0]),
                       torch.tensor([ 2.0, -1.0]))  # positive and negative-only denominators
    Z = torch.true_divide(X, Y)  # or X / Y

    # edge: denominator crosses zero -> should become unbounded or raise, depending on your design
    A = IntervalTensor(torch.tensor([0.,  2.0]),
                       torch.tensor([ 1.0,  3.0]))
    B = IntervalTensor(torch.tensor([-0.5, 0.]),
                       torch.tensor([ 0.,  1.0]))  # crosses zero in first entry
    C = torch.true_divide(A, B)

    # edge: unbounded numerator / finite denom
    U = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    V = IntervalTensor(torch.tensor([2.0]), torch.tensor([3.0]))
    W = torch.true_divide(U, V)

    # edge: finite numerator / unbounded denom (should collapse toward 0 maybe, depending on interval rules)
    P = IntervalTensor(torch.tensor([-5.0]), torch.tensor([5.0]))
    Q = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    R = torch.true_divide(P, Q)
    #print(C.lower,C.upper) #There is actually an issue that we need to look into, what happens when both intervals contain a 0
    # What happens is the max is attempted to be found, but it's a nan so it gets sent to +infty
    # So it's unclear if it's actually an issue or not.
    # TODO: fill in expected bounds / behaviors
    assert(torch.allclose(Z.lower, torch.tensor([-2.,-3.])))
    assert(torch.allclose(Z.upper, torch.tensor([2.,-1/3.])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),2.0])))
    #assert(torch.allclose(C.upper, torch.tensor([0.,float("inf")])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf")])))
    assert(torch.allclose(R.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(R.upper, torch.tensor([float("inf")])))


def test_div():
    #TO DO : We need to allow for inputting int types into the interval tensor class.
    # finite: denominators that do NOT cross zero
    X = IntervalTensor(torch.tensor([-2.0,  1.0]),
                       torch.tensor([ 2.0,  3.0]))
    Y = IntervalTensor(torch.tensor([ 1.0, -3.0]),
                       torch.tensor([ 2.0, -1.0]))  # positive and negative-only denominators
    Z = torch.true_divide(X, Y)  # or X / Y

    # edge: denominator crosses zero -> should become unbounded or raise, depending on your design
    A = IntervalTensor(torch.tensor([0.,  2.0]),
                       torch.tensor([ 1.0,  3.0]))
    B = IntervalTensor(torch.tensor([-0.5, 0.]),
                       torch.tensor([ 0.,  1.0]))  # crosses zero in first entry
    C = torch.true_divide(A, B)

    # edge: unbounded numerator / finite denom
    U = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    V = IntervalTensor(torch.tensor([2.0]), torch.tensor([3.0]))
    W = torch.true_divide(U, V)

    # edge: finite numerator / unbounded denom (should collapse toward 0 maybe, depending on interval rules)
    P = IntervalTensor(torch.tensor([-5.0]), torch.tensor([5.0]))
    Q = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    R = torch.true_divide(P, Q)
   # print(R.lower,R.upper)
    # TODO: fill in expected bounds / behaviors
    assert(torch.allclose(Z.lower, torch.tensor([-2.,-3.])))
    assert(torch.allclose(Z.upper, torch.tensor([2.,-1/3.])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),2.0])))
    #assert(torch.allclose(C.upper, torch.tensor([0.,float("inf")])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf")])))
    assert(torch.allclose(R.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(R.upper, torch.tensor([float("inf")])))


def test_neg():
    # basic
    X = IntervalTensor(torch.tensor([-2.0, 0.0,  1.0]),
                       torch.tensor([-1.0, 1.0,  3.0]))
    Y = torch.neg(X)  # or -X

    # unbounded
    Z = IntervalTensor(torch.tensor([float("-inf"), -5.0]),
                       torch.tensor([float("inf"),  7.0]))
    W = torch.neg(Z)

    # TODO: fill in expected bounds
    assert(torch.allclose(Y.lower, torch.tensor([1.,-1.,-3.])))
    assert(torch.allclose(Y.upper, torch.tensor([2.,0.,-1.])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf"),-7.])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),5.])))


def test_exp():
    # exp is monotone increasing; easy min/max but test nasty ranges
    X = IntervalTensor(torch.tensor([-2.0, 0.0,  1.0]),
                       torch.tensor([-1.0, 5.0,  3.0]))
    Y = torch.exp(X)

    # edge: includes -inf / +inf
    Z = IntervalTensor(torch.tensor([float("-inf"), -10.0]),
                       torch.tensor([float("inf"),  10.0]))
    W = torch.exp(Z)

    # edge: very large positive upper bound (overflow to inf in float)
    A = IntervalTensor(torch.tensor([80.0,]),
                       torch.tensor([800.0]))
    B = torch.exp(A)
    # edge: very large negative bounds (underflow toward 0)
    C = IntervalTensor(torch.tensor([-100.0]),
                       torch.tensor([0.]))
    D = torch.exp(C)

    # TODO: fill in expected bounds / inf behavior
    assert(torch.allclose(Y.lower, torch.tensor([0.1353352814912796,1.,2.7182817459106445])))
    assert(torch.allclose(Y.upper, torch.tensor([0.3678794503211975,148.4131622314453125,20.0855369567871094])))
    assert(torch.allclose(W.lower, torch.tensor([0.,4.5399930968414992e-5])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),22026.4648437500000000])))
    assert(torch.allclose(B.lower, torch.tensor([5.5406224846767594e34])))
    assert(torch.allclose(B.upper, torch.tensor([float("inf")])))
    assert(torch.allclose(D.lower, torch.tensor([0.])))
    assert(torch.allclose(D.upper, torch.tensor([1.])))
def test_cost_functions():
        '''
        This function tests a variety of linear, nonlinear, and bilinear cost functions
        The true global minima are known.
        '''
        X = IntervalTensor(torch.tensor([-2.0, 1.0]), torch.tensor([1.0, 2.0]))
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
            return (torch.sin(x) + torch.cos(y) + torch.sin(z)/torch.cos(z))/(w + t)**2
        def bilinear_cost_one(x,y,z,w,t):
            # Global Minimum should be at [-81pi**3/8, -32]
            return x*y*z*w*t
        def bilinear_cost_two(x,y,z,w,t):
            # Global Minimum should be at [0,0]
            return x**2*y**2*z**2*w**2*t**2
        
        functions = [linear_cost,quadratic_cost_one,quadratic_cost_two,inverse_cost_one,inverse_cost_two,trig_cost,bilinear_cost_one,bilinear_cost_two]
        bounds = [torch.tensor([-2.5,2],dtype = torch.float64),torch.tensor([torch.pi**2,4],dtype = torch.float64),torch.tensor([0,16],dtype = torch.float64),torch.tensor([1/(1.5+6*torch.pi)**2,1/(8.5)**2],dtype = torch.float64),torch.tensor([float("-inf"),float("-inf")],dtype = torch.float64),torch.tensor([float("-inf"),torch.tensor(-.4399)],dtype = torch.float64),torch.tensor([-81*torch.pi**3/8,-32],dtype = torch.float64),torch.tensor([0,0],dtype = torch.float64)]
        for func,bound in zip(functions,bounds):
            res_cost = func(X,Y,Z,W,T)
            okay = (res_cost.lower <= bound) & (bound <= res_cost.upper)
            assert(torch.all(okay))
def test_add():
    X = IntervalTensor(torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 2.0]))
    Y = torch.tensor([1.]) + X
    Z = X + torch.tensor([1.])
    assert(torch.allclose(Y.lower,torch.tensor([0.,2.])))
    assert(torch.allclose(Y.upper,torch.tensor([2.,3.])))
    assert(torch.allclose(Z.lower,torch.tensor([0.,2.])))
    assert(torch.allclose(Z.upper,torch.tensor([2.,3.])))


def test_negative_integer_power_orders_reciprocal_bounds_correctly():
    x = IntervalTensor(
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([4.0], dtype=torch.float64),
    )

    out = x ** -1

    assert torch.all(out.lower <= torch.tensor([0.25], dtype=torch.float64))
    assert torch.all(out.upper >= torch.tensor([0.5], dtype=torch.float64))
    assert torch.all(out.lower <= out.upper)


def test_comparisons_return_interval_bool_and_work_with_where():
    x = IntervalTensor(
        torch.tensor([-1.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    y = IntervalTensor(
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64),
    )

    definite = torch.lt(x, y)
    uncertain = torch.gt(x, 0.0)
    out = torch.where(uncertain, x, -2.0)

    assert isinstance(definite, IntervalBool)
    assert definite.lower.dtype == torch.bool
    assert definite.upper.dtype == torch.bool
    assert torch.equal(definite.lower, torch.tensor([True]))
    assert torch.equal(definite.upper, torch.tensor([True]))

    assert isinstance(uncertain, IntervalBool)
    assert torch.equal(uncertain.lower, torch.tensor([False]))
    assert torch.equal(uncertain.upper, torch.tensor([True]))
    assert torch.all(out.lower <= torch.tensor([-1.0], dtype=torch.float64))
    assert torch.all(out.upper >= torch.tensor([1.0], dtype=torch.float64))


def test_stack_raises_clear_error():
    x = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )

    with pytest.raises(NotImplementedError):
        x.stack()


def test_packed():
    X = IntervalTensor(torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 2.0]))
    Y = X.packed()
    res = torch.tensor([[-1.,1.],[1.,2.]])
    assert(torch.allclose(Y,res))
import math
import importlib
import pytest
import torch

# -------------------------
# Try to import the real IntervalTensor.
# If unavailable, define a minimal fallback with the ops we need.
# -------------------------

IntervalTensor = None

def _try_import_intervaltensor():
    global IntervalTensor
    try:
        mod = importlib.import_module("interval_analysis")
        if hasattr(mod, "IntervalTensor"):
            IntervalTensor = getattr(mod, "IntervalTensor")
            return
    except Exception:
        pass

_try_import_intervaltensor()

if IntervalTensor is None:
    class IntervalTensor:
        """
        Minimal interval arithmetic fallback for tests.

        Supports:
          - lower, upper tensors
          - +, -, * with IntervalTensor and scalars/tensors
          - torch functions: exp, log, sin, cos, reciprocal via torch.<fn>(IntervalTensor)
        """
        def __init__(self, lower: torch.Tensor, upper: torch.Tensor):
            self.lower = lower
            self.upper = upper

        def __repr__(self):
            return f"IntervalTensor(lower={self.lower}, upper={self.upper})"

        def _coerce(self, other):
            if isinstance(other, IntervalTensor):
                return other.lower, other.upper
            t = other if isinstance(other, torch.Tensor) else torch.tensor(other, device=self.lower.device, dtype=self.lower.dtype)
            return t, t

        def __add__(self, other):
            lo2, hi2 = self._coerce(other)
            return IntervalTensor(self.lower + lo2, self.upper + hi2)

        def __radd__(self, other):
            return self.__add__(other)

        def __sub__(self, other):
            lo2, hi2 = self._coerce(other)
            return IntervalTensor(self.lower - hi2, self.upper - lo2)

        def __rsub__(self, other):
            lo2, hi2 = self._coerce(other)
            # other - [lo,hi] = [other-hi, other-lo]
            return IntervalTensor(lo2 - self.upper, hi2 - self.lower)

        def __mul__(self, other):
            lo2, hi2 = self._coerce(other)
            a = self.lower * lo2
            b = self.lower * hi2
            c = self.upper * lo2
            d = self.upper * hi2
            lo = torch.minimum(torch.minimum(a, b), torch.minimum(c, d))
            hi = torch.maximum(torch.maximum(a, b), torch.maximum(c, d))
            return IntervalTensor(lo, hi)

        def __rmul__(self, other):
            return self.__mul__(other)

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            if func is torch.exp:
                x = args[0]
                return IntervalTensor(torch.exp(x.lower), torch.exp(x.upper))
            if func is torch.log:
                x = args[0]
                # conservative: log invalid => -inf/inf
                lo = torch.where(x.lower > 0, torch.log(x.lower), torch.full_like(x.lower, -torch.inf))
                hi = torch.where(x.upper > 0, torch.log(x.upper), torch.full_like(x.upper, torch.inf))
                return IntervalTensor(lo, hi)
            if func is torch.sin:
                # Conservative fallback: sin range could be [-1,1] unless interval is tiny.
                x = args[0]
                width = x.upper - x.lower
                full = width >= (2 * math.pi)
                lo = torch.where(full, torch.full_like(x.lower, -1.0), torch.minimum(torch.sin(x.lower), torch.sin(x.upper)))
                hi = torch.where(full, torch.full_like(x.upper, 1.0), torch.maximum(torch.sin(x.lower), torch.sin(x.upper)))
                # NOTE: this is not fully tight; fine for testing McCormick plumbing.
                return IntervalTensor(lo, hi)
            if func is torch.cos:
                x = args[0]
                width = x.upper - x.lower
                full = width >= (2 * math.pi)
                lo = torch.where(full, torch.full_like(x.lower, -1.0), torch.minimum(torch.cos(x.lower), torch.cos(x.upper)))
                hi = torch.where(full, torch.full_like(x.upper, 1.0), torch.maximum(torch.cos(x.lower), torch.cos(x.upper)))
                return IntervalTensor(lo, hi)
            if func is torch.reciprocal:
                x = args[0]
                spans0 = (x.lower <= 0) & (x.upper >= 0)
                lo = torch.where(spans0, torch.full_like(x.lower, -torch.inf), 1.0 / x.upper)
                hi = torch.where(spans0, torch.full_like(x.upper, torch.inf), 1.0 / x.lower)
                # if both negative, swap ordering:
                lo2 = torch.minimum(lo, hi)
                hi2 = torch.maximum(lo, hi)
                return IntervalTensor(lo2, hi2)

            return NotImplemented


# -------------------------
# Import your McCormickTensor / create_mc_tuple
# Adjust this import path to match your project.
# -------------------------
# Example: from your_module import McCormickTensor, create_mc_tuple

# For a common pattern: if the code is in "mccormick.py"
#from mccormick import McCormickTensor, create_mc_tuple


# -------------------------
# Helpers
# -------------------------

def _rand_box(batch: int, n: int, *, lo=-2.0, hi=2.0, device="cpu", dtype=torch.float64):
    a = (hi - lo) * torch.rand(batch, n, device=device, dtype=dtype) + lo
    b = (hi - lo) * torch.rand(batch, n, device=device, dtype=dtype) + lo
    lower = torch.minimum(a, b)
    upper = torch.maximum(a, b)
    return lower, upper

def _rand_x0_in_box(lower, upper):
    t = torch.rand_like(lower)
    return lower + t * (upper - lower)

def _eval_affine(a, b, x):
    # a: (...,n), b:(...), x:(...,n)
    return (a * x).sum(dim=-1) + b

def _assert_sandwich_at_x0(mc: McCormickTensor, f_x0: torch.Tensor, atol=1e-10, rtol=1e-7):
    assert torch.all(mc.cv <= mc.cc + atol)
    assert torch.all(mc.cv <= f_x0 + atol + rtol * f_x0.abs())
    assert torch.all(f_x0 <= mc.cc + atol + rtol * f_x0.abs())

def _maybe_cpu_cuda_param():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


# -------------------------
# Tests
# -------------------------

@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_constant_constructor(device):
    like = torch.zeros((), device=device, dtype=torch.float64)
    mc = McCormickTensor.constant(3.5, n=4, like=like)
    assert mc.x.shape == torch.Size([])
    assert mc.gcv.shape == torch.Size([4])
    assert torch.allclose(mc.lower, torch.tensor(3.5, device=device, dtype=torch.float64))
    assert torch.allclose(mc.upper, torch.tensor(3.5, device=device, dtype=torch.float64))
    assert torch.allclose(mc.cv, mc.cc)
    assert torch.allclose(mc.gcv, torch.zeros(4, device=device, dtype=torch.float64))
    assert torch.allclose(mc.gcc, torch.zeros(4, device=device, dtype=torch.float64))

@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_variable_constructor_shapes(device):
    batch, n = 5, 3
    lower, upper = _rand_box(batch, n, device=device)
    x0 = _rand_x0_in_box(lower, upper)

    xs = create_mc_tuple(lower, upper, x0)
    assert len(xs) == n
    for i, xi in enumerate(xs):
        assert xi.x.shape == (batch,)
        assert xi.gcv.shape == (batch, n)
        # basis vector at index i
        e = torch.zeros(batch, n, device=device, dtype=xi.x.dtype)
        e[:, i] = 1.0
        assert torch.allclose(xi.gcv, e)
        assert torch.allclose(xi.gcc, e)
        # bounds match
        assert torch.allclose(xi.lower, lower[:, i])
        assert torch.allclose(xi.upper, upper[:, i])

@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_add_sub_mul_basic_sandwich(device):
    torch.set_default_dtype(torch.float64)
    batch, n = 8, 3
    lower, upper = _rand_box(batch, n, lo=-1.5, hi=2.0, device=device)
    x0 = _rand_x0_in_box(lower, upper)

    x1, x2, x3 = create_mc_tuple(lower, upper, x0)

    expr = (x1 + 2.0) * (x2 - 0.5) - x3
    f_x0 = (x0[:, 0] + 2.0) * (x0[:, 1] - 0.5) - x0[:, 2]

    _assert_sandwich_at_x0(expr, f_x0)
    #_assert_global_cuts_conservative(expr, x0_vec=x0, x_lo=lower, x_hi=upper)

@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_torch_dispatch_exp_log(device):
    torch.set_default_dtype(torch.float64)
    batch, n = 10, 2

    # Ensure positive for log input
    lower, upper = _rand_box(batch, n, lo=0.2, hi=2.0, device=device)
    x0 = _rand_x0_in_box(lower, upper)

    x1, x2 = create_mc_tuple(lower, upper, x0)

    expr = torch.exp(x1) + torch.log(x2)
    f_x0 = torch.exp(x0[:, 0]) + torch.log(x0[:, 1])

    _assert_sandwich_at_x0(expr, f_x0)
    #_assert_global_cuts_conservative(expr, x0_vec=x0, x_lo=lower, x_hi=upper)

@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_torch_dispatch_div_reciprocal_non_spanning_zero(device):
    torch.set_default_dtype(torch.float64)
    batch, n = 7, 2

    # Denominator strictly positive
    lower, upper = _rand_box(batch, n, lo=0.5, hi=3.0, device=device)
    x0 = _rand_x0_in_box(lower, upper)

    x1, x2 = create_mc_tuple(lower, upper, x0)

    expr = x1 / x2
    f_x0 = x0[:, 0] / x0[:, 1]

    _assert_sandwich_at_x0(expr, f_x0)
    #_assert_global_cuts_conservative(expr, x0_vec=x0, x_lo=lower, x_hi=upper)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_scalar_division_after_log_keeps_certified_lower_cut(device):
    lower = torch.tensor([[0.2]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.5]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.7]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    expr = torch.log(x1) / 3.0
    (a_cv, b_cv), _ = expr.cut_coeffs()

    samples = torch.linspace(0.2, 1.5, steps=17, device=device, dtype=torch.float64).unsqueeze(-1)
    cut_values = _eval_affine(a_cv.expand(len(samples), -1), b_cv.expand(len(samples)), samples)
    true_values = torch.log(samples[:, 0]) / 3.0

    assert torch.all(cut_values <= true_values + 1e-10)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_cut_coeffs_rejects_mismatched_anchor(device):
    lower = torch.tensor([[0.2]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.5]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.7]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    expr = torch.log(x1)

    with pytest.raises(ValueError):
        expr.cut_coeffs(torch.tensor([[0.9]], device=device, dtype=torch.float64))


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_where_uncertain_guard_uses_conservative_constant_cut(device):
    lower = torch.tensor([[-1.0, -1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.25, -0.25]], device=device, dtype=torch.float64)

    x1, x2 = create_mc_tuple(lower, upper, x0)
    expr = torch.where(torch.gt(x1, 0), x1, x2)
    (a_cv, b_cv), _ = expr.cut_coeffs(x0)

    assert torch.allclose(a_cv, torch.zeros_like(a_cv))
    assert torch.allclose(b_cv, expr.lower)

    samples = torch.tensor(
        [
            [-0.5, -0.75],
            [-0.25, 0.40],
            [0.10, -0.90],
            [0.90, 0.20],
        ],
        device=device,
        dtype=torch.float64,
    )
    cut_values = _eval_affine(a_cv.expand(len(samples), -1), b_cv.expand(len(samples)), samples)
    true_values = torch.where(samples[:, 0] > 0, samples[:, 0], samples[:, 1])
    assert torch.all(cut_values <= true_values + 1e-12)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_compute_mc_lower_bounds_piecewise_where_stays_below_sampled_values(device):
    lower = torch.tensor([[-1.0, -1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], device=device, dtype=torch.float64)

    def interval_cost(values):
        return torch.where(torch.gt(values[0], 0), values[0], values[1])

    bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    )

    samples = torch.tensor(
        [
            [-0.9, -0.8],
            [-0.1, 0.7],
            [0.2, -0.6],
            [0.8, 0.1],
            [0.0, -0.3],
        ],
        device=device,
        dtype=torch.float64,
    )
    true_values = torch.where(samples[:, 0] > 0, samples[:, 0], samples[:, 1])
    assert torch.all(bounds[0] <= true_values + 1e-12)


def test_compute_mc_lower_bounds_is_deterministic():
    lower = torch.tensor([[0.0, 0.0], [0.1, 0.2]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0], [0.8, 0.9]], dtype=torch.float64)

    def interval_cost(values):
        return torch.sin(values[0]) * values[1] + values[0]

    first_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    )
    second_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    )

    assert torch.allclose(first_bounds, second_bounds)


def test_compiled_mc_lower_bounds_match_legacy_on_supported_objective():
    lower = torch.tensor([[0.0, 0.0], [0.1, 0.2]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 0.5], [0.8, 0.9]], dtype=torch.float64)

    def interval_cost(values):
        return (values[0] - 1.0) ** 2 + values[0] * values[1] + torch.exp(values[1])

    program = compile_mccormick_program(interval_cost, dim=2)

    assert program.supported
    legacy_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
        mc_backend="legacy",
    )
    compiled_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
        mc_artifacts=program,
        mc_backend="compiled",
    )

    assert torch.allclose(compiled_bounds, legacy_bounds)


def test_compiled_mc_auto_backend_falls_back_to_legacy_for_where_objective():
    lower = torch.tensor([[-1.0, -1.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def interval_cost(values):
        return torch.where(torch.gt(values[0], 0), values[0], values[1])

    program = compile_mccormick_program(interval_cost, dim=2)

    assert not program.supported
    auto_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
        mc_backend="auto",
    )
    legacy_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
        mc_backend="legacy",
    )

    assert torch.allclose(auto_bounds, legacy_bounds)


def test_compiled_mc_integer_term_collapse_stays_certified_on_mixed_box():
    lower = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    upper = torch.tensor([[2.0, 3.0]], dtype=torch.float64)

    def interval_cost(values):
        return values[0] * values[1] + (values[0] - 0.5) ** 2

    program = compile_mccormick_program(
        interval_cost,
        dim=2,
        continuous_indices=(0,),
    )
    bundle = evaluate_compiled_mccormick_cuts(
        program,
        lower,
        upper,
    )

    assert bundle.cut_a.shape == (1, 1, 1)
    xs = torch.linspace(0.0, 2.0, steps=33, dtype=torch.float64)
    cut_values = bundle.cut_a[0, 0, 0] * xs + bundle.cut_b[0, 0]
    for integer_value in (1.0, 2.0, 3.0):
        true_values = xs * integer_value + (xs - 0.5) ** 2
        assert torch.all(cut_values <= true_values + 1e-12)


def test_piecewise_symbolic_objective_uses_scalar_mc_path_without_interval_fallback(monkeypatch):
    lower = torch.tensor([[-1.0, -1.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def interval_cost(values):
        return torch.where(torch.gt(values[0], 0), values[0], values[1])

    def fail_interval_lower_bounds(*_args, **_kwargs):
        raise AssertionError("Piecewise objective should not fall back to interval bounds.")

    monkeypatch.setattr(
        utils_module,
        "compute_interval_lower_bounds",
        fail_interval_lower_bounds,
    )

    bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    )

    assert bounds.shape == torch.Size([1])
    assert torch.isfinite(bounds).all()


def test_build_lower_bound_fn_piecewise_mccormick_uses_mc_path(monkeypatch):
    lower = torch.tensor([[-1.0, -1.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def interval_cost(values):
        return torch.where(torch.gt(values[0], 0), values[0], values[1])

    def fail_interval_lower_bounds(*_args, **_kwargs):
        raise AssertionError("Piecewise objective should not fall back to interval bounds.")

    def sentinel_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    ):
        return torch.full((len(lower),), 7.0, dtype=lower.dtype, device=lower.device)

    monkeypatch.setattr(
        utils_module,
        "compute_interval_lower_bounds",
        fail_interval_lower_bounds,
    )
    monkeypatch.setattr(
        utils_module,
        "compute_mc_lower_bounds",
        sentinel_mc_lower_bounds,
    )

    lower_bound_fn = build_lower_bound_fn(
        interval_cost,
        bound_method="mccormick",
    )

    assert torch.allclose(
        lower_bound_fn(lower, upper),
        torch.full((1,), 7.0, dtype=torch.float64),
    )


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_where_definite_branch_preserves_active_affine_state(device):
    lower = torch.tensor([[0.1, -1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.4, -0.2]], device=device, dtype=torch.float64)

    x1, x2 = create_mc_tuple(lower, upper, x0)
    expr = torch.where(torch.gt(x1, 0), x1, x2)

    assert torch.allclose(expr.cv, x1.cv)
    assert torch.allclose(expr.cc, x1.cc)
    assert torch.allclose(expr.gcv, x1.gcv)
    assert torch.allclose(expr.gcc, x1.gcc)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_log_safe_has_no_nan_when_domain_crosses_zero(device):
    lower = torch.tensor([[-1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[2.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.5]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = torch.log(x1)

    for tensor in (out.lower, out.upper, out.x, out.cv, out.cc, out.gcv, out.gcc):
        assert not torch.isnan(tensor).any()


def test_interval_entropy_product_uses_tighter_closed_form_bounds():
    x = IntervalTensor(
        torch.tensor([1e-20], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    out = x * torch.log(x)

    assert not torch.isnan(out.lower).any()
    assert not torch.isnan(out.upper).any()
    assert float(out.lower.item()) <= (-1.0 / math.e)
    assert float(out.upper.item()) >= 0.0
    assert float(out.lower.item()) > -100.0


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_entropy_product_uses_tighter_closed_form_bounds(device):
    lower = torch.tensor([[1e-20]], device=device, dtype=torch.float64)
    upper = torch.tensor([[0.5]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.25]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = x1 * torch.log(x1)

    assert not torch.isnan(out.lower).any()
    assert not torch.isnan(out.upper).any()
    assert float(out.lower.item()) <= (-1.0 / math.e)
    assert float(out.upper.item()) >= 0.0
    assert float(out.lower.item()) > -100.0


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_entropy_product_has_informative_gradients_on_positive_box(device):
    lower = torch.tensor([[0.2]], device=device, dtype=torch.float64)
    upper = torch.tensor([[0.8]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.4]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = x1 * torch.log(x1)

    assert torch.any(out.gcv != 0)
    assert torch.any(out.gcc != 0)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_reciprocal_safe_has_no_nan_at_zero_anchor(device):
    lower = torch.tensor([[-1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.0]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = torch.reciprocal(x1)

    for tensor in (out.lower, out.upper, out.x, out.cv, out.cc, out.gcv, out.gcc):
        assert not torch.isnan(tensor).any()


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_sqrt_safe_has_no_nan_for_negative_anchor(device):
    lower = torch.tensor([[-2.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[3.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[-0.25]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = torch.sqrt(x1)

    for tensor in (out.lower, out.upper, out.x, out.cv, out.cc, out.gcv, out.gcc):
        assert not torch.isnan(tensor).any()


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_mccormick_indeterminate_product_has_no_nan(device):
    lower = torch.tensor([[-1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.0]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = x1 * torch.reciprocal(x1)

    for tensor in (out.lower, out.upper, out.x, out.cv, out.cc, out.gcv, out.gcc):
        assert not torch.isnan(tensor).any()


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_reciprocal_spans_zero_fallback_has_zero_grads(device):
    torch.set_default_dtype(torch.float64)
    batch, n = 4, 1

    # Force spanning 0 for the only variable
    lower = torch.tensor([[-1.0], [-0.1], [-2.0], [-0.5]], device=device, dtype=torch.float64)
    upper = torch.tensor([[ 1.0], [ 0.2], [ 3.0], [ 0.7]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.5], [0.1], [1.0], [0.2]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    r = torch.reciprocal(x1)

    # fallback says: gradients zero
    assert torch.allclose(r.gcv, torch.zeros_like(r.gcv))
    assert torch.allclose(r.gcc, torch.zeros_like(r.gcc))
    # cv/cc come from interval bounds (possibly inf)
    assert torch.all(r.cv == r.lower)
    assert torch.all(r.cc == r.upper)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_integer_square_mixed_sign_box_has_nonnegative_lower_bound(device):
    lower = torch.tensor([[-1.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[2.0]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.5]], device=device, dtype=torch.float64)

    (x1,) = create_mc_tuple(lower, upper, x0)
    out = x1 ** 2

    assert torch.all(out.lower >= 0)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_sqrt_tanh_abs_emit_informative_gradients_on_safe_boxes(device):
    lower = torch.tensor([[0.2], [0.1], [-2.0]], device=device, dtype=torch.float64)
    upper = torch.tensor([[1.5], [1.0], [-0.5]], device=device, dtype=torch.float64)
    x0 = torch.tensor([[0.7], [0.4], [-1.0]], device=device, dtype=torch.float64)

    (sqrt_x,) = create_mc_tuple(lower[:1], upper[:1], x0[:1])
    (tanh_x,) = create_mc_tuple(lower[1:2], upper[1:2], x0[1:2])
    (abs_x,) = create_mc_tuple(lower[2:], upper[2:], x0[2:])

    sqrt_out = torch.sqrt(sqrt_x)
    tanh_out = torch.tanh(tanh_x)
    abs_out = torch.abs(abs_x)

    assert torch.any(sqrt_out.gcv != 0)
    assert torch.any(sqrt_out.gcc != 0)
    assert torch.any(tanh_out.gcv != 0) or torch.any(tanh_out.gcc != 0)
    assert torch.any(abs_out.gcv != 0) or torch.any(abs_out.gcc != 0)


@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_sin_cos_safe_default(device):
    torch.set_default_dtype(torch.float64)
    batch, n = 5, 2
    lower, upper = _rand_box(batch, n, lo=-3.0, hi=3.0, device=device)
    x0 = _rand_x0_in_box(lower, upper)

    x1, x2 = create_mc_tuple(lower, upper, x0)
    expr = torch.sin(x1) + torch.cos(x2)
    f_x0 = torch.sin(x0[:, 0]) + torch.cos(x0[:, 1])

    # Your sin/cos implementation uses interval bounds and zero gradients for safety.
    _assert_sandwich_at_x0(expr, f_x0)
    # Since gradients are zeroed by design, cut-based bounds are just constants;
    # still should be conservative vs interval bounds.
    #_assert_global_cuts_conservative(expr, x0_vec=x0, x_lo=lower, x_hi=upper)

@pytest.mark.parametrize("device", _maybe_cpu_cuda_param())
def test_bilinear_cuts_valid_on_corners(device):
    """
    Stronger check for multiplication:
    The affine cuts extracted at x0 must satisfy:
      under(x) <= x*y <= over(x)
    at all box corners (for the 2D case).
    """
    torch.set_default_dtype(torch.float64)
    batch = 6
    n = 2
    lower, upper = _rand_box(batch, n, lo=-2.0, hi=2.0, device=device)
    x0 = _rand_x0_in_box(lower, upper)

    x1, x2 = create_mc_tuple(lower, upper, x0)
    prod = x1 * x2

    (a_cv, b_cv), (a_cc, b_cc) = prod.cut_coeffs(x0)

    # Evaluate at 4 corners
    corners = [
        torch.stack([lower[:, 0], lower[:, 1]], dim=-1),
        torch.stack([lower[:, 0], upper[:, 1]], dim=-1),
        torch.stack([upper[:, 0], lower[:, 1]], dim=-1),
        torch.stack([upper[:, 0], upper[:, 1]], dim=-1),
    ]
    for X in corners:
        under = _eval_affine(a_cv, b_cv, X)
        over = _eval_affine(a_cc, b_cc, X)
        true = X[:, 0] * X[:, 1]
        assert torch.all(under <= true + 1e-10)
        assert torch.all(true <= over + 1e-10)
def test_optim_loop_simple():
    def constraints(x):

        c1 = 2*x[0] + 2*x[1] + x[9] + x[10] - 10

        c2 = 2*x[0] + 2*x[2] + x[9] + x[10] - 10

        c3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

        c4 = -8*x[0] + x[9]

        c5 = -8*x[1] + x[10]

        c6 = -8*x[2] + x[11]

        c7 = -2*x[3] - x[4] + x[9]

        c8 = -2*x[5] - x[6] + x[10]

        c9 = -2*x[7] - x[8] + x[11]

        return [c1,c2,c3,c4,c5,c6,c7,c8,c9]
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

    x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    simple_func = (
            (5*(x1+x2+x3+x4) - 5*(x1**2 + x2**2 + x3**2 + x4**2) - (x5 + x13 + x6 + x7 + x8 + x9 + x10 + x11 + x12)))
    def simple_cost(x):
        return (5*(x[0]+x[1]+x[2]+x[3]) - 5*(x[0]**2+x[1]**2+x[2]**2+x[3]**2) - (x[4] + x[5] + x[6] + x[7] + x[8] + x[9] + x[10] + x[11] + x[12]))
    var_to_constraints = {
    0: [0, 1, 3],        # x0 in c1,c2,c4
    1: [0, 2, 4],        # x1 in c1,c3,c5
    2: [1, 2, 5],        # x2 in c2,c3,c6
    3: [6],              # x3 in c7
    4: [6],              # x4 in c7
    5: [7],              # x5 in c8
    6: [7],              # x6 in c8
    7: [8],              # x7 in c9
    8: [8],              # x8 in c9
    9: [0, 1, 3, 6],     # x9 in c1,c2,c4,c7
    10:[0, 1, 2, 4, 7],  # x10 in c1,c2,c3,c5,c8
    11:[2, 5, 8],        # x11 in c3,c6,c9
    12: [],              # x12 in no constraints
    }
    X = IntervalTensor(torch.tensor([.2,.2,.2,.2,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,7,7,7,1]))
    _, grad_fn = sympy_grad_lambdas(simple_func, x)
    constraint_dependency_mask = build_constraint_dependency_mask(
        var_to_constraints,
        dim=len(x),
    )
    _,lower = optimize(X = X,sp_symbols = x,sp_function = simple_func,interval_cost = simple_cost,constraints = constraints,constraint_map=var_to_constraints,optimizer_rule="points",epsilon = 1e-4,grad_fn=grad_fn,constraint_dependency_mask=constraint_dependency_mask,split_strategy="uniform")
    assert(torch.allclose(lower, torch.tensor([-15.],dtype = torch.float64),rtol = 1e-3))
def test_optim_loop_quadratic():
    def constraints(x):

        c1 = 2*x[0] + 2*x[1] + x[9] + x[10] - 10

        c2 = 2*x[0] + 2*x[2] + x[9] + x[10] - 10

        c3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

        c4 = -8*x[0] + x[9]

        c5 = -8*x[1] + x[10]

        c6 = -8*x[2] + x[11]

        c7 = -2*x[3] - x[4] + x[9]

        c8 = -2*x[5] - x[6] + x[10]

        c9 = -2*x[7] - x[8] + x[11]

        return [c1,c2,c3,c4,c5,c6,c7,c8,c9]
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

    x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    def quadri_cost(x):
        return (5*(x[0]*x[1]*x[2]*x[3]) - 5*(x[0]**2*x[1]**2*x[2]**2*x[3]**2) - (x[4] * x[5] * x[6] * x[7] * x[8] * x[9] * x[10] * x[11] * x[12]))
    quadri_func = (
            (5*(x1*x2*x3*x4) - 5*(x1**2*x2**2*x3**2*x4**2) - (x5*x13*x6*x7 * x8* x9 * x10 * x11 * x12))
        )
    var_to_constraints = {
    0: [0, 1, 3],        # x0 in c1,c2,c4
    1: [0, 2, 4],        # x1 in c1,c3,c5
    2: [1, 2, 5],        # x2 in c2,c3,c6
    3: [6],              # x3 in c7
    4: [6],              # x4 in c7
    5: [7],              # x5 in c8
    6: [7],              # x6 in c8
    7: [8],              # x7 in c9
    8: [8],              # x8 in c9
    9: [0, 1, 3, 6],     # x9 in c1,c2,c4,c7
    10:[0, 1, 2, 4, 7],  # x10 in c1,c2,c3,c5,c8
    11:[2, 5, 8],        # x11 in c3,c6,c9
    12: [],              # x12 in no constraints
        }
    X = IntervalTensor(torch.tensor([.2,.2,.2,.2,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,10,10,10,1]))
    _, grad_fn = sympy_grad_lambdas(quadri_func, x)
    constraint_dependency_mask = build_constraint_dependency_mask(
        var_to_constraints,
        dim=len(x),
    )
    _,lower = optimize(X = X,sp_symbols = x,sp_function = quadri_func,interval_cost = quadri_cost,constraints = constraints,constraint_map = var_to_constraints,optimizer_rule="points",epsilon = 1e-4,grad_fn=grad_fn,constraint_dependency_mask=constraint_dependency_mask,split_strategy="uniform")
    assert(torch.allclose(lower,torch.tensor([-27.]),1e-2))


def test_optim_loop_accepts_newton_rule_for_simple_quadratic():
    symbol = sp.symbols("x", real=True)
    domain = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([5.0], dtype=torch.float64),
    )

    point, value = optimize(
        X=domain,
        sp_symbols=(symbol,),
        sp_function=(symbol - 2) ** 2,
        interval_cost=lambda x: (x[0] - 2.0) ** 2,
        constraints=None,
        constraint_map={0: []},
        optimizer_rule="newton",
        epsilon=1e-6,
        split_dimensions=1,
        split_points=1,
        initial_split_points=1,
        initial_split_strategy="uniform",
        split_strategy="uniform",
        top_k_boxes=8,
        npoints=16,
        bound_method="interval",
    )

    assert point[0].item() == pytest.approx(2.0, abs=1e-6)
    assert value.item() == pytest.approx(0.0, abs=1e-8)


def test_rule_out_domains_combines_constraint_and_derivative_pruning():
    x, y = sp.symbols("x y", real=True)
    _, grad_fn = sympy_grad_lambdas(x**2 + y**2, (x, y))

    def constraints(values):
        constraint_value = values[0] + values[1] - 0.2
        if isinstance(constraint_value, McCormickTensor):
            return (constraint_value,)
        if isinstance(constraint_value, IntervalTensor):
            return IntervalTensor(
                constraint_value.lower.unsqueeze(0),
                constraint_value.upper.unsqueeze(0),
            )
        return constraint_value.unsqueeze(0)

    constraints.raw_eval = lambda *values: (values[0] + values[1] - 0.2,)

    lower = torch.tensor(
        [
            [0.05, 0.05],
            [0.05, 0.05],
            [0.30, 0.30],
            [0.00, 0.00],
        ],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [
            [0.10, 0.09],
            [0.20, 0.20],
            [0.40, 0.40],
            [0.02, 0.02],
        ],
        dtype=torch.float64,
    )
    mins = torch.zeros(2, dtype=torch.float64)
    maxes = torch.ones(2, dtype=torch.float64)
    dependency_mask = build_constraint_dependency_mask(
        {0: [0], 1: [0]},
        dim=2,
        num_constraints=1,
    )

    kept_lower, kept_upper = rule_out_domains(
        lower,
        upper,
        constraints=constraints,
        grad_fn=grad_fn,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=dependency_mask,
    )

    expected_lower = torch.stack((lower[1], lower[3]))
    expected_upper = torch.stack((upper[1], upper[3]))
    assert torch.allclose(kept_lower, expected_lower)
    assert torch.allclose(kept_upper, expected_upper)


def test_rule_out_domains_uses_mccormick_constraint_bounds_for_dependency_pruning():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0]], dtype=torch.float64)

    def constraints(values):
        return stack_symbolic_outputs((values[0] - values[0] + 0.1,), values)

    constraints.raw_eval = lambda x: (x - x + 0.1,)

    kept_lower, kept_upper = rule_out_domains(
        lower,
        upper,
        constraints=constraints,
    )

    assert kept_lower.shape == (0, 1)
    assert kept_upper.shape == (0, 1)


def test_rule_out_domains_uses_mccormick_gradient_bounds_for_dependency_pruning():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0]], dtype=torch.float64)
    mins = torch.zeros(1, dtype=torch.float64)
    maxes = torch.ones(1, dtype=torch.float64)

    def grad_fn(*values):
        return stack_symbolic_outputs((values[0] - values[0] + 0.1,), values)

    grad_fn.raw_eval = lambda x: (x - x + 0.1,)

    kept_lower, kept_upper = rule_out_domains(
        lower,
        upper,
        grad_fn=grad_fn,
        mins=mins,
        maxes=maxes,
    )

    assert kept_lower.shape == (0, 1)
    assert kept_upper.shape == (0, 1)


def test_compute_mc_lower_bounds_is_certified_on_box_corners():
    lower = torch.tensor([[0.0, 0.0], [0.2, 0.1]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 2.0], [0.8, 0.9]], dtype=torch.float64)

    def interval_cost(x):
        return x[0] * x[1] + x[0]

    lower_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
    )
    corners = [
        torch.stack((lower[:, 0], lower[:, 1]), dim=1),
        torch.stack((lower[:, 0], upper[:, 1]), dim=1),
        torch.stack((upper[:, 0], lower[:, 1]), dim=1),
        torch.stack((upper[:, 0], upper[:, 1]), dim=1),
    ]
    for corner in corners:
        corner_values = interval_cost((corner[:, 0], corner[:, 1]))
        assert torch.all(lower_bounds <= corner_values + 1e-12)


def test_child_boxes_recompute_mc_bounds_independently():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def interval_cost(x):
        return x[0] * x[1] + x[0]

    child_lower, child_upper = split_boxes_multidim(
        lower,
        upper,
        n=2,
        split_points=1,
    )

    child_lb = compute_mc_lower_bounds(
        child_lower,
        child_upper,
        interval_cost,
    )
    repeated_lb = compute_mc_lower_bounds(
        child_lower,
        child_upper,
        interval_cost,
    )

    assert torch.allclose(child_lb, repeated_lb)


def test_split_boxes_multidim_golden_one_dim_returns_two_golden_children():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0]], dtype=torch.float64)
    tau = (math.sqrt(5.0) - 1.0) / 2.0

    child_lower, child_upper = split_boxes_multidim_golden(
        lower,
        upper,
        n=1,
        split_points=1,
    )

    expected_lower = torch.tensor([[0.0], [tau]], dtype=torch.float64)
    expected_upper = torch.tensor([[tau], [1.0]], dtype=torch.float64)
    assert torch.allclose(child_lower, expected_lower)
    assert torch.allclose(child_upper, expected_upper)


def test_split_boxes_multidim_golden_multidim_returns_2_pow_k_children():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 2.0]], dtype=torch.float64)

    child_lower, child_upper = split_boxes_multidim_golden(
        lower,
        upper,
        n=2,
        split_points=1,
    )

    assert child_lower.shape == (4, 2)
    assert child_upper.shape == (4, 2)


def test_split_boxes_multidim_golden_preserves_unsplit_dimensions():
    lower = torch.tensor([[0.0, 0.1, 0.2]], dtype=torch.float64)
    upper = torch.tensor([[0.5, 1.1, 0.6]], dtype=torch.float64)

    child_lower, child_upper = split_boxes_multidim_golden(
        lower,
        upper,
        n=1,
        split_points=1,
    )

    assert torch.allclose(child_lower[:, 0], torch.tensor([0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(child_upper[:, 0], torch.tensor([0.5, 0.5], dtype=torch.float64))
    assert torch.allclose(child_lower[:, 2], torch.tensor([0.2, 0.2], dtype=torch.float64))
    assert torch.allclose(child_upper[:, 2], torch.tensor([0.6, 0.6], dtype=torch.float64))


def test_split_boxes_multidim_golden_uses_widest_dimensions():
    lower = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[0.2, 1.0, 0.4]], dtype=torch.float64)

    child_lower, child_upper = split_boxes_multidim_golden(
        lower,
        upper,
        n=1,
        split_points=1,
    )

    assert torch.allclose(child_lower[:, 0], torch.tensor([0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(child_upper[:, 0], torch.tensor([0.2, 0.2], dtype=torch.float64))
    assert torch.allclose(child_lower[:, 2], torch.tensor([0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(child_upper[:, 2], torch.tensor([0.4, 0.4], dtype=torch.float64))
    assert not torch.allclose(child_upper[:, 1], torch.tensor([1.0, 1.0], dtype=torch.float64))


def test_split_boxes_multidim_golden_requires_split_points_eq_1():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0]], dtype=torch.float64)

    with pytest.raises(ValueError):
        split_boxes_multidim_golden(
            lower,
            upper,
            n=1,
            split_points=2,
        )


def test_tighten_linear_boxes_via_lp_shrinks_feasible_boxes():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    tightened_lower, tightened_upper, feasible = tighten_linear_boxes_via_lp(
        lower,
        upper,
        linear_a_ub=torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        linear_b_ub=torch.tensor([0.5], dtype=torch.float64),
        linear_a_eq=torch.empty((0, 2), dtype=torch.float64),
        linear_b_eq=torch.empty((0,), dtype=torch.float64),
        max_iters=1000,
        feas_tol=1e-8,
        bound_tol=1e-7,
        objective_chunk_size=2,
    )

    assert bool(feasible.item())
    assert torch.allclose(tightened_lower, lower)
    assert torch.allclose(
        tightened_upper,
        torch.tensor([[0.5, 0.5]], dtype=torch.float64),
        atol=1e-4,
        rtol=1e-4,
    )


def test_tighten_linear_boxes_via_lp_detects_infeasible_boxes():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0]], dtype=torch.float64)

    _tightened_lower, _tightened_upper, feasible = tighten_linear_boxes_via_lp(
        lower,
        upper,
        linear_a_ub=torch.tensor([[1.0], [-1.0]], dtype=torch.float64),
        linear_b_ub=torch.tensor([0.2, -0.8], dtype=torch.float64),
        linear_a_eq=torch.empty((0, 1), dtype=torch.float64),
        linear_b_eq=torch.empty((0,), dtype=torch.float64),
        max_iters=1500,
        feas_tol=1e-8,
        bound_tol=1e-7,
        objective_chunk_size=2,
    )

    assert not bool(feasible.item())


def test_tighten_linear_boxes_via_lp_handles_equalities():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    tightened_lower, tightened_upper, feasible = tighten_linear_boxes_via_lp(
        lower,
        upper,
        linear_a_ub=torch.empty((0, 2), dtype=torch.float64),
        linear_b_ub=torch.empty((0,), dtype=torch.float64),
        linear_a_eq=torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        linear_b_eq=torch.tensor([0.5], dtype=torch.float64),
        max_iters=1000,
        feas_tol=1e-8,
        bound_tol=1e-7,
        objective_chunk_size=2,
    )

    assert bool(feasible.item())
    assert torch.allclose(tightened_lower, lower)
    assert torch.allclose(
        tightened_upper,
        torch.tensor([[0.5, 0.5]], dtype=torch.float64),
        atol=1e-4,
        rtol=1e-4,
    )


def test_tighten_linear_boxes_via_lp_no_linear_constraints_is_noop():
    lower = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    upper = torch.tensor([[0.7, 0.9]], dtype=torch.float64)

    tightened_lower, tightened_upper, feasible = tighten_linear_boxes_via_lp(
        lower,
        upper,
        linear_a_ub=None,
        linear_b_ub=None,
        linear_a_eq=None,
        linear_b_eq=None,
    )

    assert bool(feasible.item())
    assert torch.allclose(tightened_lower, lower)
    assert torch.allclose(tightened_upper, upper)


def test_tighten_linear_boxes_via_lp_only_accepts_converged_bounds():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    tightened_lower, tightened_upper, feasible = tighten_linear_boxes_via_lp(
        lower,
        upper,
        linear_a_ub=torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        linear_b_ub=torch.tensor([0.5], dtype=torch.float64),
        linear_a_eq=torch.empty((0, 2), dtype=torch.float64),
        linear_b_eq=torch.empty((0,), dtype=torch.float64),
        max_iters=1,
        feas_tol=1e-20,
        bound_tol=1e-20,
        objective_chunk_size=2,
    )

    assert bool(feasible.item())
    assert torch.allclose(tightened_lower, lower)
    assert torch.allclose(tightened_upper, upper)


def test_propagate_constraint_boxes_prefers_linear_lp_tightening_metadata():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0]], dtype=torch.float64)

    def constraints(_x):
        return torch.zeros((1,), dtype=torch.float64)

    constraints.linear_a_ub = torch.tensor([[1.0]], dtype=torch.float64)
    constraints.linear_b_ub = torch.tensor([0.2], dtype=torch.float64)
    constraints.linear_a_eq = torch.empty((0, 1), dtype=torch.float64)
    constraints.linear_b_eq = torch.empty((0,), dtype=torch.float64)
    constraints.affine_a = torch.tensor([[1.0]], dtype=torch.float64)
    constraints.affine_b = torch.tensor([-0.2], dtype=torch.float64)

    tightened_lower, tightened_upper, feasible = propagate_constraint_boxes(
        lower,
        upper,
        constraints,
        max_iter=1000,
    )

    assert bool(feasible.item())
    assert torch.allclose(tightened_lower, lower)
    assert torch.allclose(
        tightened_upper,
        torch.tensor([[0.2]], dtype=torch.float64),
        atol=1e-4,
        rtol=1e-4,
    )

def test_affine_constraint_tightening_shrinks_boxes_soundly():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def constraints(x):
        value = x[0] + x[1] - 0.5
        if isinstance(value, IntervalTensor):
            return IntervalTensor(value.lower.unsqueeze(0), value.upper.unsqueeze(0))
        return value.unsqueeze(0)

    constraints.affine_a = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    constraints.affine_b = torch.tensor([-0.5], dtype=torch.float64)

    tightened_lower, tightened_upper, feasible = propagate_constraint_boxes(
        lower,
        upper,
        constraints,
        max_iter=2,
    )

    assert bool(feasible.item())
    assert torch.allclose(tightened_lower, lower)
    assert torch.allclose(
        tightened_upper,
        torch.tensor([[0.5, 0.5]], dtype=torch.float64),
    )

    feasible_point = torch.tensor([0.2, 0.25], dtype=torch.float64)
    assert torch.all(feasible_point >= tightened_lower[0])
    assert torch.all(feasible_point <= tightened_upper[0])


def test_propagate_constraint_boxes_respects_requested_pass_count():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def constraints(x):
        value0 = x[0] - x[1]
        value1 = x[1] - 0.5
        if isinstance(value0, IntervalTensor):
            return IntervalTensor(
                torch.stack((value0.lower, value1.lower)),
                torch.stack((value0.upper, value1.upper)),
            )
        return torch.stack((value0, value1))

    constraints.affine_a = torch.tensor(
        [[1.0, -1.0], [0.0, 1.0]],
        dtype=torch.float64,
    )
    constraints.affine_b = torch.tensor([0.0, -0.5], dtype=torch.float64)

    lower_one, upper_one, feasible_one = propagate_constraint_boxes(
        lower,
        upper,
        constraints,
        max_iter=1,
    )
    lower_two, upper_two, feasible_two = propagate_constraint_boxes(
        lower,
        upper,
        constraints,
        max_iter=2,
    )

    assert bool(feasible_one.item())
    assert bool(feasible_two.item())
    assert torch.allclose(lower_one, lower)
    assert torch.allclose(upper_one, torch.tensor([[1.0, 0.5]], dtype=torch.float64))
    assert torch.allclose(lower_two, lower)
    assert torch.allclose(upper_two, torch.tensor([[0.5, 0.5]], dtype=torch.float64))


def test_child_boxes_recompute_mc_bounds_deterministically():
    lower = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    upper = torch.tensor([[1.0, 1.0]], dtype=torch.float64)

    def interval_cost(values):
        return torch.sin(values[0]) * values[1] + values[0]

    child_lower, child_upper = split_boxes_multidim(
        lower,
        upper,
        n=2,
        split_points=1,
    )
    local_lb = compute_mc_lower_bounds(
        child_lower,
        child_upper,
        interval_cost,
    )
    repeated_lb = compute_mc_lower_bounds(
        child_lower,
        child_upper,
        interval_cost,
    )

    assert torch.allclose(local_lb, repeated_lb)


def test_propagate_constraint_boxes_internal_chunking_matches_full_batch(monkeypatch):
    lower = torch.tensor(
        [[0.0, 0.0], [0.1, 0.2], [0.3, 0.1]],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [[1.0, 1.0], [0.9, 0.9], [0.7, 0.8]],
        dtype=torch.float64,
    )

    def constraints(x):
        value = x[0] + x[1] - 0.8
        if isinstance(value, IntervalTensor):
            return IntervalTensor(value.lower.unsqueeze(0), value.upper.unsqueeze(0))
        return value.unsqueeze(0)

    constraints.affine_a = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    constraints.affine_b = torch.tensor([-0.8], dtype=torch.float64)

    full_lower, full_upper, full_feasible = propagate_constraint_boxes(
        lower,
        upper,
        constraints,
        max_iter=2,
    )
    monkeypatch.setattr(utils_module, "_default_constraint_chunk_size", lambda *_args: 1)
    chunk_lower, chunk_upper, chunk_feasible = propagate_constraint_boxes(
        lower,
        upper,
        constraints,
        max_iter=2,
    )

    assert torch.allclose(full_lower, chunk_lower)
    assert torch.allclose(full_upper, chunk_upper)
    assert torch.equal(full_feasible, chunk_feasible)


def test_feasibility_via_points_can_capture_all_feasible_samples():
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[0.25]], dtype=torch.float64)

    def interval_cost(values):
        return values[0]

    def constraints(x):
        return x[0].unsqueeze(0) - 0.3

    best_point, feasible_points = feasibility_via_points(
        lower,
        upper,
        constraints,
        interval_cost,
        npoints=64,
        max_constraint_violation=0.0,
        catch_feasible=True,
    )

    assert not isinstance(best_point, int)
    assert feasible_points.ndim == 2
    assert feasible_points.shape[1] == 1
    assert feasible_points.shape[0] > 0
    assert torch.all(feasible_points[:, 0] <= 0.25 + 1e-12)
    assert torch.all(feasible_points[:, 0] >= 0.0 - 1e-12)


def test_optimize_returns_captured_feasible_points_when_requested(monkeypatch):
    x0 = sp.symbols("x0", real=True)
    X = IntervalTensor(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    captured = torch.tensor([[0.25], [0.75]], dtype=torch.float64)

    monkeypatch.setattr(
        optimization_loop_module,
        "select_local_min_candidate",
        lambda **_kwargs: (
            torch.tensor([0.25], dtype=torch.float64),
            captured,
        ),
    )
    monkeypatch.setattr(
        optimization_loop_module,
        "get_convergence_checker",
        lambda _epsilon: (
            lambda _gub, _lb, _lower, _upper: True
        ),
    )
    monkeypatch.setattr(
        optimization_loop_module,
        "build_domain_pruner",
        lambda **_kwargs: (lambda lower, upper: (lower, upper)),
    )

    point, value, current_lb, feasible_points = optimize(
        X=X,
        sp_symbols=(x0,),
        sp_function=x0,
        interval_cost=lambda values: values[0],
        constraints=None,
        constraint_map={0: []},
        optimizer_rule="points",
        epsilon=1.0,
        max_constraint_violation=0.0,
        split_dimensions=1,
        split_points=1,
        top_k_boxes=1,
        npoints=1,
        bound_method="interval",
        grad_fn=None,
        constraint_dependency_mask=build_constraint_dependency_mask(
            {0: []},
            dim=1,
            num_constraints=0,
        ),
        catch_feasible=True,
        return_lower_bound=True,
    )

    assert torch.allclose(point, torch.tensor([0.25], dtype=torch.float64))
    assert torch.allclose(value, torch.tensor(0.25, dtype=torch.float64))
    assert torch.equal(feasible_points, captured)
    assert torch.isfinite(current_lb)


def test_mccormick_lower_bound_trace_stays_finite():
    x0, x1 = sp.symbols("x0 x1", real=True)
    symbols = (x0, x1)

    sp_function = -(x0 * (1 - x0) * x1 * (1 - x1))

    def interval_cost(values):
        return -(values[0] * (1 - values[0]) * values[1] * (1 - values[1]))

    X = IntervalTensor(
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    _, grad_fn = sympy_grad_lambdas(sp_function, symbols)
    constraint_dependency_mask = build_constraint_dependency_mask(
        {0: [], 1: []},
        dim=2,
        num_constraints=0,
    )

    point, value = optimize(
        X=X,
        sp_symbols=symbols,
        sp_function=sp_function,
        interval_cost=interval_cost,
        constraints=None,
        constraint_map={0: [], 1: []},
        optimizer_rule="points",
        epsilon=1e-12,
        max_constraint_violation=0.0,
        split_dimensions=1,
        split_points=1,
        top_k_boxes=1,
        npoints=1,
        bound_method="mccormick",
        grad_fn=grad_fn,
        constraint_dependency_mask=constraint_dependency_mask,
        split_strategy="uniform",
    )

    assert point.shape[0] == 2
    assert torch.all(torch.isfinite(point))
    assert torch.isfinite(value)


def test_interval_bound_mode_still_optimizes_without_mc_state():
    x0, x1 = sp.symbols("x0 x1", real=True)
    symbols = (x0, x1)
    sp_function = x0 + x1

    def interval_cost(values):
        return values[0] + values[1]

    X = IntervalTensor(
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    _, grad_fn = sympy_grad_lambdas(sp_function, symbols)
    constraint_dependency_mask = build_constraint_dependency_mask(
        {0: [], 1: []},
        dim=2,
        num_constraints=0,
    )

    point, value = optimize(
        X=X,
        sp_symbols=symbols,
        sp_function=sp_function,
        interval_cost=interval_cost,
        constraints=None,
        constraint_map={0: [], 1: []},
        optimizer_rule="points",
        epsilon=0.05,
        max_constraint_violation=0.0,
        split_dimensions=1,
        split_points=1,
        top_k_boxes=1,
        npoints=64,
        bound_method="interval",
        grad_fn=grad_fn,
        constraint_dependency_mask=constraint_dependency_mask,
        split_strategy="uniform",
    )

    assert point.shape[0] == 2
    assert torch.isfinite(value)


def test_optimize_honors_initial_split_points(monkeypatch):
    recorded_split_points = []
    original_split = optimization_loop_module.split_boxes_multidim

    def tracking_split(lower, upper, n, split_points=1):
        recorded_split_points.append(int(split_points))
        return original_split(lower, upper, n, split_points=split_points)

    monkeypatch.setattr(optimization_loop_module, "split_boxes_multidim", tracking_split)

    x0, x1 = sp.symbols("x0 x1", real=True)
    symbols = (x0, x1)

    def interval_cost(values):
        return values[0] + values[1]

    X = IntervalTensor(
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    _, grad_fn = sympy_grad_lambdas(x0 + x1, symbols)
    dependency_mask = build_constraint_dependency_mask(
        {0: [], 1: []},
        dim=2,
        num_constraints=0,
    )

    optimize(
        X=X,
        sp_symbols=symbols,
        sp_function=x0 + x1,
        interval_cost=interval_cost,
        constraints=None,
        constraint_map={0: [], 1: []},
        optimizer_rule="points",
        epsilon=0.5,
        split_dimensions=1,
        split_points=1,
        initial_split_points=3,
        top_k_boxes=1,
        npoints=8,
        bound_method="interval",
        grad_fn=grad_fn,
        constraint_dependency_mask=dependency_mask,
        split_strategy="uniform",
    )

    assert recorded_split_points[0] == 3


def test_optimize_uses_uniform_initial_split_and_golden_loop_split(monkeypatch):
    uniform_calls = []
    golden_calls = []
    original_uniform = optimization_loop_module.split_boxes_multidim
    original_golden = optimization_loop_module.split_boxes_multidim_golden

    def tracking_uniform(lower, upper, n, split_points=1):
        uniform_calls.append((int(n), int(split_points)))
        return original_uniform(lower, upper, n, split_points=split_points)

    def tracking_golden(lower, upper, n, split_points=1):
        golden_calls.append((int(n), int(split_points)))
        return original_golden(lower, upper, n, split_points=split_points)

    monkeypatch.setattr(
        optimization_loop_module,
        "split_boxes_multidim",
        tracking_uniform,
    )
    monkeypatch.setattr(
        optimization_loop_module,
        "split_boxes_multidim_golden",
        tracking_golden,
    )

    x0, x1 = sp.symbols("x0 x1", real=True)
    symbols = (x0, x1)

    def interval_cost(values):
        return values[0] + values[1]

    X = IntervalTensor(
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    _, grad_fn = sympy_grad_lambdas(x0 + x1, symbols)
    dependency_mask = build_constraint_dependency_mask(
        {0: [], 1: []},
        dim=2,
        num_constraints=0,
    )

    optimize(
        X=X,
        sp_symbols=symbols,
        sp_function=x0 + x1,
        interval_cost=interval_cost,
        constraints=None,
        constraint_map={0: [], 1: []},
        optimizer_rule="points",
        epsilon=0.5,
        split_dimensions=1,
        split_points=1,
        initial_split_points=1,
        initial_split_strategy="uniform",
        split_strategy="golden",
        top_k_boxes=1,
        npoints=8,
        bound_method="interval",
        grad_fn=grad_fn,
        constraint_dependency_mask=dependency_mask,
    )

    assert uniform_calls
    assert golden_calls
    assert uniform_calls[0] == (1, 1)
    assert golden_calls[0] == (1, 1)


def test_build_problem_setup_uses_shared_constraint_tightening(monkeypatch):
    recorded = {"called": False}

    def tracking_screen(lower, upper, constraints, **kwargs):
        recorded["called"] = True
        feasible = torch.ones((lower.shape[0],), dtype=torch.bool, device=lower.device)
        return lower.clone(), upper.clone(), feasible

    monkeypatch.setattr(main_module, "propagate_constraint_boxes", tracking_screen)

    tdb_path = Path(__file__).resolve().parents[1] / "src" / "calphad" / "CrFe_Jacob.tdb"
    setup = main_module.build_problem_setup(str(tdb_path))

    assert recorded["called"]
    widths = setup["domain"].upper - setup["domain"].lower
    assert torch.all(widths <= 1.0 + 1e-12)
