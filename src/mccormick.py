import torch
import math
from typing import Any, Dict, Callable, Tuple, Union
from interval_analysis import *
# ---- assumes your IntervalTensor is already defined in scope ----
# from your_interval_module import IntervalTensor

_TORCH_DISPATCH_MC: Dict[Callable[..., Any], Callable[..., Any]] = {}

def implements_mc(torch_func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register a McCormickTensor implementation for a torch function."""
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _TORCH_DISPATCH_MC[torch_func] = fn
        return fn
    return decorator


def _require_mc(x: Any) -> "McCormickTensor":
    if not isinstance(x, McCormickTensor):
        raise TypeError("Expected McCormickTensor")
    return x


def _as_tensor_like(x, like: torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=like.dtype, device=like.device)
    return torch.tensor(x, dtype=like.dtype, device=like.device)


def _affine_min_over_box(a: torch.Tensor, b: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """
    min_{x in [lo,hi]} a^T x + b (vectorized over batch dims)
    a: (..., n)
    b: (...)
    lo,hi: (..., n) or (n,)
    """
    # choose lo where a>=0 else hi
    xstar = torch.where(a >= 0, lo, hi)
    return (a * xstar).sum(dim=-1) + b


def _affine_max_over_box(a: torch.Tensor, b: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """
    max_{x in [lo,hi]} a^T x + b
    """
    xstar = torch.where(a >= 0, hi, lo)
    return (a * xstar).sum(dim=-1) + b


class McCormickTensor:
    """
    McCormick relaxation object that *piggybacks* on your IntervalTensor for bounds.

    Fields
    ------
    iv  : IntervalTensor (bounds for this node), computed using your interval arithmetic.
    x   : value at expansion point x0 (same shape as iv.lower)
    cv  : convex underestimator value at x0
    cc  : concave overestimator value at x0
    gcv : subgradient of cv wrt original decision vector, shape (..., n)
    gcc : subgradient of cc wrt original decision vector, shape (..., n)

    Notes
    -----
    - No interval arithmetic is implemented here; we call IntervalTensor ops for bounds.
    - This is scalar-per-component, but supports batching (e.g., many boxes at once).
    """

    def __init__(
        self,
        iv: "IntervalTensor",
        x: torch.Tensor,
        cv: torch.Tensor,
        cc: torch.Tensor,
        gcv: torch.Tensor,
        gcc: torch.Tensor,
    ):
        self.iv = iv
        self.x = x
        self.cv = cv
        self.cc = cc
        self.gcv = gcv
        self.gcc = gcc

    @property
    def lower(self) -> torch.Tensor:
        return self.iv.lower

    @property
    def upper(self) -> torch.Tensor:
        return self.iv.upper

    @property
    def n(self) -> int:
        return int(self.gcv.shape[-1])

    def __repr__(self) -> str:
        return f"McCormickTensor(x={self.x}, iv={self.iv}, cv={self.cv}, cc={self.cc})"

    # -------------------------
    # constructors
    # -------------------------
    @staticmethod
    def constant(c: Union[float, int, torch.Tensor], *, n: int, like: torch.Tensor) -> "McCormickTensor":
        c_t = _as_tensor_like(c, like)
        iv = IntervalTensor(c_t, c_t)
        z = torch.zeros((*c_t.shape, n), dtype=c_t.dtype, device=c_t.device)
        return McCormickTensor(iv=iv, x=c_t, cv=c_t, cc=c_t, gcv=z, gcc=z)

    @staticmethod
    def variable(iv: "IntervalTensor", x0: torch.Tensor, index: int, n: int) -> "McCormickTensor":
        """
        Leaf variable with bounds iv=[l,u] and expansion point value x0 (same shape as iv.lower).
        """
        x0 = x0.to(dtype=iv.lower.dtype, device=iv.lower.device)
        # basis vector in last dim
        g = torch.zeros((*x0.shape, n), dtype=x0.dtype, device=x0.device)
        g[..., index] = 1.0
        return McCormickTensor(iv=iv, x=x0, cv=x0, cc=x0, gcv=g.clone(), gcc=g.clone())

    # -------------------------
    # torch dispatch
    # -------------------------
    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., Any],
        types: Tuple[type, ...],
        args: Tuple[Any, ...] = (),
        kwargs: Dict[str, Any] = None,
    ):
        if kwargs is None:
            kwargs = {}
        if "out" in kwargs and kwargs["out"] is not None:
            return NotImplemented
        impl = _TORCH_DISPATCH_MC.get(func)
        if impl is None:
            return NotImplemented
        return impl(*args, **kwargs)

    # -------------------------
    # dunder ops
    # -------------------------
    def __add__(self, other):
        if isinstance(other, McCormickTensor):
            iv = self.iv + other.iv
            return McCormickTensor(
                iv=iv,
                x=self.x + other.x,
                cv=self.cv + other.cv,
                cc=self.cc + other.cc,
                gcv=self.gcv + other.gcv,
                gcc=self.gcc + other.gcc,
            )
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            iv = self.iv + t
            return McCormickTensor(
                iv=iv,
                x=self.x + t,
                cv=self.cv + t,
                cc=self.cc + t,
                gcv=self.gcv,
                gcc=self.gcc,
            )
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        iv = -1 * self.iv
        return McCormickTensor(
            iv=iv,
            x=-self.x,
            cv=-self.cc,
            cc=-self.cv,
            gcv=-self.gcc,
            gcc=-self.gcv,
        )

    def __sub__(self, other):
        if isinstance(other, McCormickTensor):
            iv = self.iv - other.iv
            return McCormickTensor(
                iv=iv,
                x=self.x - other.x,
                cv=self.cv - other.cc,
                cc=self.cc - other.cv,
                gcv=self.gcv - other.gcc,
                gcc=self.gcc - other.gcv,
            )
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            iv = self.iv - t
            return McCormickTensor(
                iv=iv,
                x=self.x - t,
                cv=self.cv - t,
                cc=self.cc - t,
                gcv=self.gcv,
                gcc=self.gcc,
            )
        return NotImplemented

    def __rsub__(self, other):
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            iv = t - self.iv
            return McCormickTensor(
                iv=iv,
                x=t - self.x,
                cv=t - self.cc,
                cc=t - self.cv,
                gcv=-self.gcc,
                gcc=-self.gcv,
            )
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, McCormickTensor):
            # bounds from your interval arithmetic
            iv = self.iv * other.iv
            xL, xU = self.lower, self.upper
            yL, yU = other.lower, other.upper

            # McCormick bilinear envelopes evaluated at (self.x, other.x)
            u1 = xL * other.x + yL * self.x - xL * yL
            u2 = xU * other.x + yU * self.x - xU * yU

            o1 = xU * other.x + yL * self.x - xU * yL
            o2 = xL * other.x + yU * self.x - xL * yU

            # choose active pieces (subgradient of max/min piece)
            use_u1 = (u1 >= u2)
            cv = torch.where(use_u1, u1, u2)
            gcv = torch.where(use_u1.unsqueeze(-1), yL.unsqueeze(-1) * self.gcv + xL.unsqueeze(-1) * other.gcv,
                              yU.unsqueeze(-1) * self.gcv + xU.unsqueeze(-1) * other.gcv)

            use_o1 = (o1 <= o2)
            cc = torch.where(use_o1, o1, o2)
            gcc = torch.where(use_o1.unsqueeze(-1), yL.unsqueeze(-1) * self.gcc + xU.unsqueeze(-1) * other.gcc,
                              yU.unsqueeze(-1) * self.gcc + xL.unsqueeze(-1) * other.gcc)

            return McCormickTensor(
                iv=iv,
                x=self.x * other.x,
                cv=cv,
                cc=cc,
                gcv=gcv,
                gcc=gcc,
            )

        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            iv = self.iv * t
            # multiplication by constant preserves convex/concave forms
            if torch.all(t >= 0):
                return McCormickTensor(iv=iv, x=self.x * t, cv=self.cv * t, cc=self.cc * t, gcv=self.gcv * t, gcc=self.gcc * t)
            else:
                # sign flip swaps under/over
                return McCormickTensor(iv=iv, x=self.x * t, cv=self.cc * t, cc=self.cv * t, gcv=self.gcc * t, gcc=self.gcv * t)

        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)
    def cut_coeffs(self, x0_vec: torch.Tensor):
        """
        Return explicit affine cuts (a,b) for under/over estimators.

        Under cut:  f(x) >= a_cv^T x + b_cv
        Over  cut:  f(x) <= a_cc^T x + b_cc

        x0_vec: (n,) or (batch,n)
        """
        if x0_vec.ndim == 1:
            x0_vec = x0_vec.unsqueeze(0)

        a_cv = self.gcv
        a_cc = self.gcc

        b_cv = self.cv - (a_cv * x0_vec).sum(dim=-1)
        b_cc = self.cc - (a_cc * x0_vec).sum(dim=-1)
        return (a_cv, b_cv), (a_cc, b_cc)

    @staticmethod
    def _affine_min_over_box(a: torch.Tensor, b: torch.Tensor,
                             x_lo: torch.Tensor, x_hi: torch.Tensor) -> torch.Tensor:
        """
        min_{x in [x_lo,x_hi]} a^T x + b
        a: (batch,n) or (...,n)
        b: (batch,) or (...)
        x_lo/x_hi: (batch,n) or (n,)
        """
        if x_lo.ndim == 1:
            x_lo = x_lo.unsqueeze(0)
            x_hi = x_hi.unsqueeze(0)
        # pick lower if coeff positive, else upper
        x_star = torch.where(a >= 0, x_lo, x_hi)
        return (a * x_star).sum(dim=-1) + b

    @staticmethod
    def _affine_max_over_box(a: torch.Tensor, b: torch.Tensor,
                             x_lo: torch.Tensor, x_hi: torch.Tensor) -> torch.Tensor:
        """
        max_{x in [x_lo,x_hi]} a^T x + b
        """
        if x_lo.ndim == 1:
            x_lo = x_lo.unsqueeze(0)
            x_hi = x_hi.unsqueeze(0)
        x_star = torch.where(a >= 0, x_hi, x_lo)
        return (a * x_star).sum(dim=-1) + b

    def bound_over_box(self, x0_vec: torch.Tensor, x_lo: torch.Tensor, x_hi: torch.Tensor):
        """
        GLOBAL bounds over the decision-variable box [x_lo, x_hi] using the stored affine cuts:

          LB = min_{x in box} (a_cv^T x + b_cv)
          UB = max_{x in box} (a_cc^T x + b_cc)

        x0_vec: (n,) or (batch,n)
        x_lo/x_hi: (n,) or (batch,n)   <-- THESE are the box bounds, not f.iv bounds.
        """
        if x0_vec.ndim == 1:
            x0_vec = x0_vec.unsqueeze(0)

        (a_cv, b_cv), (a_cc, b_cc) = self.cut_coeffs(x0_vec)

        LB = self._affine_min_over_box(a_cv, b_cv, x_lo, x_hi)
        UB = self._affine_max_over_box(a_cc, b_cc, x_lo, x_hi)
        return LB, UB
    def __truediv__(self, other):
        if isinstance(other, McCormickTensor):
            return self * torch.reciprocal(other)  # dispatched below
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            return self * (1.0 / t)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            return McCormickTensor.constant(t, n=self.n, like=self.x) * torch.reciprocal(self)
        return NotImplemented

    def __pow__(self, p):
        # integer powers: use repeated multiplication (simple + correct for now)
        if isinstance(p, int):
            if p == 0:
                return McCormickTensor.constant(1.0, n=self.n, like=self.x)
            if p < 0:
                return torch.reciprocal(self ** (-p))
            out = self
            for _ in range(p - 1):
                out = out * self
            return out
        # non-integer: use exp(p*log(x)) (requires bounds positive)
        if isinstance(p, (float, int)):
            return torch.exp(torch.log(self) * float(p))
        return NotImplemented


# -------------------------
# torch function implementations
# -------------------------

@implements_mc(torch.reciprocal)
def _torch_reciprocal(x: Any, *args, **kwargs):
    x = _require_mc(x)
    iv = torch.reciprocal(x.iv)  # IntervalTensor handles 0-crossing conservatively
    lo, hi = iv.lower, iv.upper

    # Use secant/tangent based on convexity of 1/t on interval:
    # t>0 => convex decreasing
    # t<0 => concave decreasing
    # If it spans 0, interval lib returns unbounded; this is hard for McCormick -> we’ll be conservative.
    spans0 = (x.lower <= 0) & (x.upper >= 0)
    if torch.any(spans0):
        # conservative fallback: constants with zero gradients
        z = torch.zeros_like(x.gcv)
        # cv = lo (under), cc = hi (over) in value space at x0
        return McCormickTensor(iv=iv, x=torch.reciprocal(x.x), cv=lo, cc=hi, gcv=z, gcc=z)

    f0 = 1.0 / x.x
    fp0 = -1.0 / (x.x * x.x)

    # secant slope on [lo_in, hi_in] in x-domain
    lo_in, hi_in = x.lower, x.upper
    f_lo = 1.0 / lo_in
    f_hi = 1.0 / hi_in
    m = (f_hi - f_lo) / (hi_in - lo_in)

    pos = (lo_in > 0)
    # If convex: tangent under, secant over
    cv = torch.where(pos, f0, f_lo + m * (x.x - lo_in))
    cc = torch.where(pos, f_lo + m * (x.x - lo_in), f0)

    gcv = torch.where(pos.unsqueeze(-1), fp0.unsqueeze(-1) * x.gcv, m.unsqueeze(-1) * x.gcv)
    gcc = torch.where(pos.unsqueeze(-1), m.unsqueeze(-1) * x.gcc, fp0.unsqueeze(-1) * x.gcc)

    return McCormickTensor(iv=iv, x=f0, cv=cv, cc=cc, gcv=gcv, gcc=gcc)


@implements_mc(torch.exp)
def _torch_exp(x: Any, *args, **kwargs):
    x = _require_mc(x)
    iv = torch.exp(x.iv)  # interval bounds from your library
    lo, hi = x.lower, x.upper

    f0 = torch.exp(x.x)
    fp0 = f0  # derivative

    # exp is convex increasing:
    # under = tangent at x0, over = secant on [lo,hi]
    f_lo = torch.exp(lo)
    f_hi = torch.exp(hi)
    m = (f_hi - f_lo) / (hi - lo)

    cv = f0
    cc = f_lo + m * (x.x - lo)

    gcv = fp0.unsqueeze(-1) * x.gcv
    gcc = m.unsqueeze(-1) * x.gcc

    return McCormickTensor(iv=iv, x=f0, cv=cv, cc=cc, gcv=gcv, gcc=gcc)


@implements_mc(torch.log)
def _torch_log(x: Any, *args, **kwargs):
    x = _require_mc(x)
    iv = torch.log(x.iv)  # your interval lib handles <=0 conservatively
    lo, hi = x.lower, x.upper
    if torch.any(lo <= 0):
        # conservative fallback if invalid: constants with zero gradients
        z = torch.zeros_like(x.gcv)
        return McCormickTensor(iv=iv, x=torch.log(x.x), cv=iv.lower, cc=iv.upper, gcv=z, gcc=z)

    f0 = torch.log(x.x)
    fp0 = 1.0 / x.x

    # log is concave increasing:
    # under = secant, over = tangent
    f_lo = torch.log(lo)
    f_hi = torch.log(hi)
    m = (f_hi - f_lo) / (hi - lo)

    cv = f_lo + m * (x.x - lo)
    cc = f0

    gcv = m.unsqueeze(-1) * x.gcv
    gcc = fp0.unsqueeze(-1) * x.gcc

    return McCormickTensor(iv=iv, x=f0, cv=cv, cc=cc, gcv=gcv, gcc=gcc)


@implements_mc(torch.sin)
def _torch_sin(x: Any, *args, **kwargs):
    x = _require_mc(x)
    iv = torch.sin(x.iv)  # interval bounds from your lib
    lo, hi = x.lower, x.upper

    f0 = torch.sin(x.x)
    fp0 = torch.cos(x.x)

    # sin is not globally convex/concave.
    # Simple, safe (user-friendly) default:
    #   cv = interval lower, cc = interval upper, zero grads
    # This guarantees validity over the whole box; tighten later by branching.
    z = torch.zeros_like(x.gcv)
    return McCormickTensor(iv=iv, x=f0, cv=iv.lower, cc=iv.upper, gcv=z, gcc=z)


@implements_mc(torch.cos)
def _torch_cos(x: Any, *args, **kwargs):
    x = _require_mc(x)
    iv = torch.cos(x.iv)
    f0 = torch.cos(x.x)
    # safe default as with sin
    z = torch.zeros_like(x.gcv)
    return McCormickTensor(iv=iv, x=f0, cv=iv.lower, cc=iv.upper, gcv=z, gcc=z)


@implements_mc(torch.add)
def _torch_add(input: Any, other: Any, *, alpha: Any = 1, **kwargs):
    a = input if isinstance(input, McCormickTensor) else None
    b = other
    if alpha != 1:
        b = other * alpha
    if a is None:
        return _require_mc(other) + (input * alpha)
    return a + b


@implements_mc(torch.sub)
def _torch_sub(input: Any, other: Any, *, alpha: Any = 1, **kwargs):
    a = input if isinstance(input, McCormickTensor) else None
    b = other
    if alpha != 1:
        b = other * alpha
    if a is None:
        return (input) - (_require_mc(other) * alpha)
    return a - b


@implements_mc(torch.mul)
def _torch_mul(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return input * other
    return _require_mc(other) * input


@implements_mc(torch.true_divide)
def _torch_true_divide(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return input / other
    return input / _require_mc(other)


@implements_mc(torch.div)
def _torch_div(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return input / other
    return input / _require_mc(other)


@implements_mc(torch.neg)
def _torch_neg(input: Any, **kwargs):
    return -_require_mc(input)


@implements_mc(torch.pow)
def _torch_pow(x: Any, other: Any, *args, **kwargs):
    return _require_mc(x) ** other


# -------------------------
# convenience creator like your create_tensor_tuple
# -------------------------
def create_mc_tuple(lower: torch.Tensor, upper: torch.Tensor, x0: torch.Tensor) -> Tuple[McCormickTensor, ...]:
    """
    Create a tuple of McCormickTensor leaf variables, one per dimension.

    lower, upper: shape (batch, n) or (n,)
    x0:          shape (batch, n) or (n,)
    """
    if lower.ndim == 1:
        lower = lower.unsqueeze(0)
        upper = upper.unsqueeze(0)
        x0 = x0.unsqueeze(0)

    batch, n = lower.shape
    out = []
    for i in range(n):
        iv = IntervalTensor(lower[:, i], upper[:, i])
        out.append(McCormickTensor.variable(iv=iv, x0=x0[:, i], index=i, n=n))
    return tuple(out)

if __name__ == "__main__":
    dtype = torch.float64

    # bounds for one box (batch=1)
    lower = torch.zeros(1, 13)
    upper = torch.tensor([[1.,1,1,1,1,1,1,1,1,3,3,3,1]])

    # expansion point (batch=1)
    x0 = 0.5 * (lower + upper)
    print(lower,upper)
    X = create_mc_tuple(lower, upper, x0)

    f = (5*(X[0] + X[1] + X[2] + X[3])
         - 5*(X[0]**2 + X[1]**2 + X[2]**2 + X[3]**2)
         - (X[4] + X[5] + X[6] + X[7] + X[8] + X[9] + X[10] + X[11] + X[12]))

    print("Interval from YOUR library (carried in f.iv):")
    print("  f in [", float(f.iv.lower.item()), ",", float(f.iv.upper.item()), "]")
    print("Value at x0:", float(f.x.item()))
    print("cv(x0):", float(f.cv.item()))
    print("cc(x0):", float(f.cc.item()))
    print("gcv:", f.gcv.squeeze(0).tolist())
    print("gcc:", f.gcc.squeeze(0).tolist())
    LB, UB = f.bound_over_box(x0, lower, upper)
    print("GLOBAL McCormick cut bounds over box:", float(LB.item()), float(UB.item()))
    print("cv(x0):", float(f.cv.item()), "cc(x0):", float(f.cc.item()), "f(x0):", float(f.x.item()))

    print("Case 2 ")
    dtype = torch.float64

    # ---- box bounds for 4 vars (batch=1) ----
    # x0 must stay > 0 for log, and x3 must stay away from 0 for reciprocal
    x_lo = torch.tensor([[0.2, -0.5, 0.0, 0.3]], dtype=dtype)
    x_hi = torch.tensor([[1.5,  1.0, 2.0, 1.2]], dtype=dtype)

    # expansion point (midpoint)
    x0 = 0.5 * (x_lo + x_hi)

    # create McCormick variables (these carry IntervalTensor bounds internally via your interval lib)
    X = create_mc_tuple(x_lo, x_hi, x0)
    x0m, x1m, x2m, x3m = X

    # ---- 4D test function using exp, log, power, reciprocal, and products ----
    # f(x) = exp(x0*x1) + log(x0) + (x2 + 0.3)^3 - 2/x3 + 0.1*(x1^2) - x0*x2
    f = (
        torch.exp(x0m * x1m)
        + 15*torch.log(x0m**2 + x1m)
        + (x2m + 0.3) ** 3
        - 7.0*x3m*x1m**3*x2m**2
        + 0.1 * (x1m ** 2)
        - (x0m * x2m)
    )

    # ---- print point values at x0 ----
    print("=== 4D nonlinear example ===")
    print("x0:", x0.squeeze(0).tolist())
    print("f interval from IntervalTensor:", float(f.iv.lower.item()), float(f.iv.upper.item()))
    print("f(x0) true:", float(f.x.item()))
    print("cv(x0):", float(f.cv.item()))
    print("cc(x0):", float(f.cc.item()))
    print()

    # ---- compute GLOBAL bounds over the BOX using the affine McCormick cuts ----
    LB, UB = f.bound_over_box(x0_vec=x0, x_lo=x_lo, x_hi=x_hi)

    print("Global bounds from the current McCormick affine cuts:")
    print("  LB =", float(LB.item()))
    print("  UB =", float(UB.item()))
    print()

    # ---- (optional) show the actual affine cuts a^T x + b ----
    (a_cv, b_cv), (a_cc, b_cc) = f.cut_coeffs(x0_vec=x0)
    print("Under cut:  a_cv^T x + b_cv <= f(x)  (global on the box)")
    print("  a_cv:", a_cv.squeeze(0).tolist())
    print("  b_cv:", float(b_cv.item()))
    print()
    print("Over  cut:  f(x) <= a_cc^T x + b_cc  (global on the box)")
    print("  a_cc:", a_cc.squeeze(0).tolist())
    print("  b_cc:", float(b_cc.item()))