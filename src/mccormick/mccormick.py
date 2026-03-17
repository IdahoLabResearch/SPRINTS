import warnings
warnings.simplefilter("ignore")

import math
import torch
from typing import Any, Dict, Callable, Tuple, Union

_TORCH_DISPATCH_MC: Dict[Callable[..., Any], Callable[..., Any]] = {}


class McCormickTensor:
    """Pure McCormick relaxation tensor with explicit interval bounds."""

    def __init__(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        x: torch.Tensor,
        cv: torch.Tensor,
        cc: torch.Tensor,
        gcv: torch.Tensor,
        gcc: torch.Tensor,
        entropy_source: "McCormickTensor | None" = None,
        x_input: torch.Tensor | None = None,
    ):
        lower = _nan_to_infs(lower, for_lower=True)
        upper = _nan_to_infs(upper, for_lower=False)
        ref = _finite_reference(lower, upper)

        self.lower = lower
        self.upper = upper
        self.x = _replace_nan_with_reference(x, ref)
        self.cv = _replace_nan_with_reference(cv, lower)
        self.cc = _replace_nan_with_reference(cc, upper)
        self.gcv = _replace_nan_with_reference(gcv, torch.zeros_like(gcv))
        self.gcc = _replace_nan_with_reference(gcc, torch.zeros_like(gcc))
        self.entropy_source = entropy_source
        self.x_input = None if x_input is None else x_input.to(dtype=self.x.dtype, device=self.x.device)

    @property
    def n(self) -> int:
        return int(self.gcv.shape[-1])

    def __repr__(self) -> str:
        return f"McCormickTensor(x={self.x}, lower={self.lower}, upper={self.upper}, cv={self.cv}, cc={self.cc})"

    # -------------------------
    # constructors
    # -------------------------
    @staticmethod
    def constant(c: Union[float, int, torch.Tensor], *, n: int, like: torch.Tensor) -> "McCormickTensor":
        c_t = _as_tensor_like(c, like)
        z = torch.zeros((*c_t.shape, n), dtype=c_t.dtype, device=c_t.device)
        return McCormickTensor(lower=c_t, upper=c_t, x=c_t, cv=c_t, cc=c_t, gcv=z, gcc=z)

    @staticmethod
    def variable(lower: torch.Tensor, upper: torch.Tensor, x0: torch.Tensor, index: int, n: int, x_input: torch.Tensor | None = None) -> "McCormickTensor":
        lower = lower.to(dtype=x0.dtype, device=x0.device)
        upper = upper.to(dtype=x0.dtype, device=x0.device)
        x0 = x0.to(dtype=x0.dtype, device=x0.device)
        g = torch.zeros((*x0.shape, n), dtype=x0.dtype, device=x0.device)
        g[..., index] = 1.0
        return McCormickTensor(lower=lower, upper=upper, x=x0, cv=x0, cc=x0, gcv=g.clone(), gcc=g.clone(), x_input=x_input)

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
        if not any(issubclass(t, McCormickTensor) for t in types):
            return NotImplemented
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
            lo = self.lower + other.lower
            hi = self.upper + other.upper
            return McCormickTensor(
                lower=lo,
                upper=hi,
                x=self.x + other.x,
                cv=self.cv + other.cv,
                cc=self.cc + other.cc,
                gcv=self.gcv + other.gcv,
                gcc=self.gcc + other.gcc,
                x_input=_merge_x_input(self.x_input, other.x_input),
            )
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            lo = self.lower + t
            hi = self.upper + t
            return McCormickTensor(
                lower=lo,
                upper=hi,
                x=self.x + t,
                cv=self.cv + t,
                cc=self.cc + t,
                gcv=self.gcv,
                gcc=self.gcc,
                x_input=self.x_input,
            )
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return McCormickTensor(
            lower=-self.upper,
            upper=-self.lower,
            x=-self.x,
            cv=-self.cc,
            cc=-self.cv,
            gcv=-self.gcc,
            gcc=-self.gcv,
            x_input=self.x_input,
        )

    def __sub__(self, other):
        if isinstance(other, McCormickTensor):
            lo = self.lower - other.upper
            hi = self.upper - other.lower
            return McCormickTensor(
                lower=lo,
                upper=hi,
                x=self.x - other.x,
                cv=self.cv - other.cc,
                cc=self.cc - other.cv,
                gcv=self.gcv - other.gcc,
                gcc=self.gcc - other.gcv,
                x_input=_merge_x_input(self.x_input, other.x_input),
            )
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            lo = self.lower - t
            hi = self.upper - t
            return McCormickTensor(
                lower=lo,
                upper=hi,
                x=self.x - t,
                cv=self.cv - t,
                cc=self.cc - t,
                gcv=self.gcv,
                gcc=self.gcc,
                x_input=self.x_input,
            )
        return NotImplemented

    def __rsub__(self, other):
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            lo = t - self.upper
            hi = t - self.lower
            return McCormickTensor(
                lower=lo,
                upper=hi,
                x=t - self.x,
                cv=t - self.cc,
                cc=t - self.cv,
                gcv=-self.gcc,
                gcc=-self.gcv,
                x_input=self.x_input,
            )
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, McCormickTensor):
            entropy_source = None
            if other.entropy_source is self:
                entropy_source = self
            elif self.entropy_source is other:
                entropy_source = other

            if entropy_source is not None:
                lo, hi = _entropy_piecewise_bounds(
                    entropy_source.lower, entropy_source.upper
                )
                x_val = _entropy_piecewise_value(entropy_source.x)
                z = torch.zeros_like(self.gcv)
                safe = entropy_source.lower > torch.full_like(entropy_source.lower, 1e-15)
                safe_anchor = torch.clamp(entropy_source.x, min=1e-15)
                f0 = safe_anchor * torch.log(safe_anchor)
                fp0 = torch.log(safe_anchor) + 1.0
                safe_lo = torch.clamp(entropy_source.lower, min=1e-15)
                safe_hi = torch.clamp(entropy_source.upper, min=1e-15)
                f_lo = safe_lo * torch.log(safe_lo)
                f_hi = safe_hi * torch.log(safe_hi)
                denom = entropy_source.upper - entropy_source.lower
                m = torch.where(denom == 0, fp0, (f_hi - f_lo) / denom)
                base_cc = f_lo + m * (entropy_source.x - entropy_source.lower)
                base_gcc = m.unsqueeze(-1) * entropy_source.gcc
                cv = torch.where(safe, f0, lo)
                cc = torch.where(safe, base_cc, hi)
                gcv = torch.where(safe.unsqueeze(-1), fp0.unsqueeze(-1) * entropy_source.gcv, z)
                gcc = torch.where(safe.unsqueeze(-1), base_gcc, z)
                return McCormickTensor(
                    lower=lo,
                    upper=hi,
                    x=x_val,
                    cv=cv,
                    cc=cc,
                    gcv=gcv,
                    gcc=gcc,
                    x_input=entropy_source.x_input,
                )

            ll = self.lower * other.lower
            lu = self.lower * other.upper
            ul = self.upper * other.lower
            uu = self.upper * other.upper
            lo = torch.min(torch.stack([ll, lu, ul, uu], dim=0), dim=0).values
            hi = torch.max(torch.stack([ll, lu, ul, uu], dim=0), dim=0).values

            xL, xU = self.lower, self.upper
            yL, yU = other.lower, other.upper
            u1 = xL * other.x + yL * self.x - xL * yL
            u2 = xU * other.x + yU * self.x - xU * yU
            o1 = xU * other.x + yL * self.x - xU * yL
            o2 = xL * other.x + yU * self.x - xL * yU

            use_u1 = (u1 >= u2)
            cv = torch.where(use_u1, u1, u2)
            gcv = torch.where(
                use_u1.unsqueeze(-1),
                yL.unsqueeze(-1) * self.gcv + xL.unsqueeze(-1) * other.gcv,
                yU.unsqueeze(-1) * self.gcv + xU.unsqueeze(-1) * other.gcv,
            )

            use_o1 = (o1 <= o2)
            cc = torch.where(use_o1, o1, o2)
            gcc = torch.where(
                use_o1.unsqueeze(-1),
                yL.unsqueeze(-1) * self.gcc + xU.unsqueeze(-1) * other.gcc,
                yU.unsqueeze(-1) * self.gcc + xL.unsqueeze(-1) * other.gcc,
            )

            return McCormickTensor(
                lower=lo,
                upper=hi,
                x=self.x * other.x,
                cv=cv,
                cc=cc,
                gcv=gcv,
                gcc=gcc,
                x_input=_merge_x_input(self.x_input, other.x_input),
            )

        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            p1 = self.lower * t
            p2 = self.upper * t
            lo = torch.minimum(p1, p2)
            hi = torch.maximum(p1, p2)
            nonneg = t >= 0
            cv = torch.where(nonneg, self.cv * t, self.cc * t)
            cc = torch.where(nonneg, self.cc * t, self.cv * t)
            gcv = torch.where(nonneg.unsqueeze(-1), self.gcv * t.unsqueeze(-1), self.gcc * t.unsqueeze(-1))
            gcc = torch.where(nonneg.unsqueeze(-1), self.gcc * t.unsqueeze(-1), self.gcv * t.unsqueeze(-1))
            return McCormickTensor(lower=lo, upper=hi, x=self.x * t, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=self.x_input)

        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, McCormickTensor):
            return self * torch.reciprocal(other)
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            return self * (1.0 / t)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, (int, float, torch.Tensor)):
            t = _as_tensor_like(other, self.x)
            return torch.reciprocal(self) * t
        return NotImplemented

    def __pow__(self, p):
        if isinstance(p, int):
            if p == 0:
                return McCormickTensor.constant(1.0, n=self.n, like=self.x)
            if p < 0:
                return torch.reciprocal(_mc_int_power(self, -p))
            return _mc_int_power(self, p)
        if isinstance(p, (float, int)):
            return torch.exp(torch.log(self) * float(p))
        return NotImplemented

    def __abs__(self):
        abs_l = torch.abs(self.lower)
        abs_u = torch.abs(self.upper)
        crosses_zero = (self.lower <= 0) & (self.upper >= 0)
        lo = torch.where(crosses_zero, torch.zeros_like(self.lower), torch.minimum(abs_l, abs_u))
        hi = torch.maximum(abs_l, abs_u)
        positive = self.lower >= 0
        negative = self.upper <= 0
        secant_slope = torch.where(
            self.upper == self.lower,
            torch.zeros_like(self.x),
            (abs_u - abs_l) / (self.upper - self.lower),
        )
        secant_intercept = abs_l - secant_slope * self.lower
        z = torch.zeros_like(self.gcv)
        x_val = torch.abs(self.x)
        cv = torch.where(positive, self.cv, torch.where(negative, -self.cc, torch.zeros_like(self.x)))
        cc = torch.where(
            positive,
            self.cc,
            torch.where(negative, -self.cv, secant_slope * self.x + secant_intercept),
        )
        gcv = torch.where(
            positive.unsqueeze(-1),
            self.gcv,
            torch.where(negative.unsqueeze(-1), -self.gcc, z),
        )
        gcc = torch.where(
            positive.unsqueeze(-1),
            self.gcc,
            torch.where(negative.unsqueeze(-1), -self.gcv, secant_slope.unsqueeze(-1) * self.gcc),
        )
        return McCormickTensor(
            lower=lo,
            upper=hi,
            x=x_val,
            cv=cv,
            cc=cc,
            gcv=gcv,
            gcc=gcc,
            x_input=self.x_input,
        )

    def floor(self):
        lo = torch.floor(self.lower)
        hi = torch.floor(self.upper)
        z = torch.zeros_like(self.gcv)
        return McCormickTensor(lower=lo, upper=hi, x=torch.floor(self.x), cv=lo, cc=hi, gcv=z, gcc=z, x_input=self.x_input)

    def tanh(self):
        lo = torch.tanh(self.lower)
        hi = torch.tanh(self.upper)
        z = torch.zeros_like(self.gcv)
        x_val = torch.tanh(self.x)
        positive = self.lower >= 0
        negative = self.upper <= 0
        deriv_x = 1.0 - x_val * x_val

        secant_slope = torch.where(
            self.upper == self.lower,
            deriv_x,
            (hi - lo) / (self.upper - self.lower),
        )
        secant_cv = lo + secant_slope * (self.x - self.lower)
        secant_cc = secant_cv
        tangent = x_val
        tangent_grad_cv = deriv_x.unsqueeze(-1) * self.gcv
        tangent_grad_cc = deriv_x.unsqueeze(-1) * self.gcc

        cv = torch.where(positive, secant_cv, torch.where(negative, tangent, lo))
        cc = torch.where(positive, tangent, torch.where(negative, secant_cc, hi))
        gcv = torch.where(
            positive.unsqueeze(-1),
            secant_slope.unsqueeze(-1) * self.gcv,
            torch.where(negative.unsqueeze(-1), tangent_grad_cv, z),
        )
        gcc = torch.where(
            positive.unsqueeze(-1),
            tangent_grad_cc,
            torch.where(negative.unsqueeze(-1), secant_slope.unsqueeze(-1) * self.gcc, z),
        )
        return McCormickTensor(lower=lo, upper=hi, x=x_val, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=self.x_input)

    def sqrt(self):
        lo_in, hi_in = self.lower, self.upper
        safe = lo_in >= 0
        cross = (lo_in < 0) & (hi_in >= 0)
        neg = hi_in < 0
        safe_lo = torch.where(safe, lo_in, torch.zeros_like(lo_in))
        safe_hi = torch.where(safe | cross, hi_in, torch.zeros_like(hi_in))
        sqrt_lo = torch.sqrt(safe_lo)
        sqrt_hi = torch.sqrt(safe_hi)
        lo = torch.where(neg, torch.full_like(lo_in, float("-inf")), torch.where(cross, torch.zeros_like(lo_in), sqrt_lo))
        hi = torch.where(neg, torch.full_like(hi_in, float("inf")), sqrt_hi)

        z = torch.zeros_like(self.gcv)
        safe_x = torch.clamp(self.x, min=0.0)
        x_val = torch.sqrt(safe_x)
        secant_slope = torch.where(
            self.upper == self.lower,
            torch.where(self.upper > 0, 0.5 / torch.sqrt(torch.clamp(self.upper, min=1e-45)), torch.zeros_like(self.upper)),
            (sqrt_hi - sqrt_lo) / torch.clamp(self.upper - self.lower, min=torch.finfo(self.x.dtype).tiny),
        )
        secant_cv = sqrt_lo + secant_slope * (self.x - self.lower)
        tangent_anchor = torch.where(safe_x > 0, safe_x, torch.clamp(self.upper, min=1e-45))
        tangent_slope = 0.5 / torch.sqrt(torch.clamp(tangent_anchor, min=1e-45))
        tangent_cc = torch.sqrt(tangent_anchor) + tangent_slope * (self.x - tangent_anchor)
        cv = torch.where(safe, secant_cv, lo)
        cc = torch.where(safe, tangent_cc, hi)
        gcv = torch.where(safe.unsqueeze(-1), secant_slope.unsqueeze(-1) * self.gcv, z)
        gcc = torch.where(safe.unsqueeze(-1), tangent_slope.unsqueeze(-1) * self.gcc, z)
        return McCormickTensor(lower=lo, upper=hi, x=x_val, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=self.x_input)

    def log_safe(self, eps: float = 1e-15) -> "McCormickTensor":
        """Finite-safe log enclosure with provenance for entropy-term tightening."""
        lo_in, hi_in = self.lower, self.upper
        eps_t = torch.full_like(lo_in, eps)
        log_eps = torch.log(eps_t)

        safe = lo_in > eps_t
        all_bad = hi_in <= eps_t
        crosses = (~safe) & (~all_bad)
        safe_lo = torch.where(safe, lo_in, torch.ones_like(lo_in))
        safe_hi = torch.where(safe | crosses, hi_in, eps_t)
        lo = torch.where(safe, torch.log(safe_lo), log_eps)
        hi = torch.where(all_bad, log_eps, torch.log(safe_hi))

        safe_x = torch.clamp(self.x, min=eps)
        f0 = torch.log(safe_x)
        fp0 = 1.0 / safe_x
        f_lo = torch.log(safe_lo)
        f_hi = torch.log(safe_hi)
        denom = hi_in - lo_in
        m = torch.where(denom == 0, fp0, (f_hi - f_lo) / denom)

        unsafe = lo_in <= eps_t
        base_cv = f_lo + m * (self.x - lo_in)
        base_cc = f0
        base_gcv = m.unsqueeze(-1) * self.gcv
        base_gcc = fp0.unsqueeze(-1) * self.gcc
        z = torch.zeros_like(self.gcv)
        cv = torch.where(unsafe, lo, base_cv)
        cc = torch.where(unsafe, hi, base_cc)
        gcv = torch.where(unsafe.unsqueeze(-1), z, base_gcv)
        gcc = torch.where(unsafe.unsqueeze(-1), z, base_gcc)

        return McCormickTensor(
            lower=lo,
            upper=hi,
            x=f0,
            cv=cv,
            cc=cc,
            gcv=gcv,
            gcc=gcc,
            entropy_source=self,
            x_input=self.x_input,
        )

    def lt(self, other):
        o = _as_mc_like(other, like=self)
        lo = (self.upper < o.lower).to(self.x.dtype)
        hi = (self.lower < o.upper).to(self.x.dtype)
        xv = (self.x < o.x).to(self.x.dtype)
        z = torch.zeros_like(self.gcv)
        return McCormickTensor(lower=lo, upper=hi, x=xv, cv=lo, cc=hi, gcv=z, gcc=z, x_input=_merge_x_input(self.x_input, o.x_input))

    def gt(self, other):
        o = _as_mc_like(other, like=self)
        lo = (self.lower > o.upper).to(self.x.dtype)
        hi = (self.upper > o.lower).to(self.x.dtype)
        xv = (self.x > o.x).to(self.x.dtype)
        z = torch.zeros_like(self.gcv)
        return McCormickTensor(lower=lo, upper=hi, x=xv, cv=lo, cc=hi, gcv=z, gcc=z, x_input=_merge_x_input(self.x_input, o.x_input))

    def le(self, other):
        o = _as_mc_like(other, like=self)
        lo = (self.upper <= o.lower).to(self.x.dtype)
        hi = (self.lower <= o.upper).to(self.x.dtype)
        xv = (self.x <= o.x).to(self.x.dtype)
        z = torch.zeros_like(self.gcv)
        return McCormickTensor(lower=lo, upper=hi, x=xv, cv=lo, cc=hi, gcv=z, gcc=z, x_input=_merge_x_input(self.x_input, o.x_input))

    def ge(self, other):
        o = _as_mc_like(other, like=self)
        lo = (self.lower >= o.upper).to(self.x.dtype)
        hi = (self.upper >= o.lower).to(self.x.dtype)
        xv = (self.x >= o.x).to(self.x.dtype)
        z = torch.zeros_like(self.gcv)
        return McCormickTensor(lower=lo, upper=hi, x=xv, cv=lo, cc=hi, gcv=z, gcc=z, x_input=_merge_x_input(self.x_input, o.x_input))

    def logical_and(self, other):
        o = _as_mc_like(other, like=self)
        lo = torch.logical_and(self.lower.bool(), o.lower.bool()).to(self.x.dtype)
        hi = torch.logical_and(self.upper.bool(), o.upper.bool()).to(self.x.dtype)
        xv = torch.logical_and(self.x.bool(), o.x.bool()).to(self.x.dtype)
        z = torch.zeros_like(self.gcv)
        return McCormickTensor(lower=lo, upper=hi, x=xv, cv=lo, cc=hi, gcv=z, gcc=z, x_input=_merge_x_input(self.x_input, o.x_input))

    def where(self, condition, other):
        other_mc = _as_mc_like(other, like=self)
        cond_lo, cond_hi, cond_x = _condition_masks(condition, like=self.x)

        definitely_true = cond_lo
        definitely_false = ~cond_hi
        uncertain = ~(definitely_true | definitely_false)

        lo_branch = torch.minimum(self.lower, other_mc.lower)
        hi_branch = torch.maximum(self.upper, other_mc.upper)
        lo = torch.where(definitely_true, self.lower, torch.where(definitely_false, other_mc.lower, lo_branch))
        hi = torch.where(definitely_true, self.upper, torch.where(definitely_false, other_mc.upper, hi_branch))

        x = torch.where(cond_x, self.x, other_mc.x)
        z = torch.zeros_like(self.gcv)
        cv = torch.where(
            definitely_true,
            self.cv,
            torch.where(definitely_false, other_mc.cv, lo_branch),
        )
        cc = torch.where(
            definitely_true,
            self.cc,
            torch.where(definitely_false, other_mc.cc, hi_branch),
        )
        gcv = torch.where(
            definitely_true.unsqueeze(-1),
            self.gcv,
            torch.where(
                definitely_false.unsqueeze(-1),
                other_mc.gcv,
                z,
            ),
        )
        gcc = torch.where(
            definitely_true.unsqueeze(-1),
            self.gcc,
            torch.where(
                definitely_false.unsqueeze(-1),
                other_mc.gcc,
                z,
            ),
        )
        gcv = torch.where(uncertain.unsqueeze(-1), z, gcv)
        gcc = torch.where(uncertain.unsqueeze(-1), z, gcc)
        return McCormickTensor(lower=lo, upper=hi, x=x, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=_merge_x_input(self.x_input, other_mc.x_input))

    def cut_coeffs(self, x0_vec: torch.Tensor | None = None):
        anchor = _resolve_cut_anchor(self, x0_vec)

        a_cv = self.gcv
        a_cc = self.gcc

        b_cv = self.cv - (a_cv * anchor).sum(dim=-1)
        b_cc = self.cc - (a_cc * anchor).sum(dim=-1)
        return (a_cv, b_cv), (a_cc, b_cc)

    @staticmethod
    def _affine_min_over_box(a: torch.Tensor, b: torch.Tensor, x_lo: torch.Tensor, x_hi: torch.Tensor) -> torch.Tensor:
        if x_lo.ndim == 1:
            x_lo = x_lo.unsqueeze(0)
            x_hi = x_hi.unsqueeze(0)
        x_star = torch.where(a >= 0, x_lo, x_hi)
        return (a * x_star).sum(dim=-1) + b

    @staticmethod
    def _affine_max_over_box(a: torch.Tensor, b: torch.Tensor, x_lo: torch.Tensor, x_hi: torch.Tensor) -> torch.Tensor:
        if x_lo.ndim == 1:
            x_lo = x_lo.unsqueeze(0)
            x_hi = x_hi.unsqueeze(0)
        x_star = torch.where(a >= 0, x_hi, x_lo)
        return (a * x_star).sum(dim=-1) + b

    def bound_over_box(self, x0_vec: torch.Tensor, x_lo: torch.Tensor, x_hi: torch.Tensor):
        if x0_vec.ndim == 1:
            x0_vec = x0_vec.unsqueeze(0)
        if x_lo.ndim == 1:
            x_lo = x_lo.unsqueeze(0)
            x_hi = x_hi.unsqueeze(0)

        (a_cv, b_cv), (a_cc, b_cc) = self.cut_coeffs(x0_vec)
        lb = self._affine_min_over_box(a_cv, b_cv, x_lo, x_hi)
        ub = self._affine_max_over_box(a_cc, b_cc, x_lo, x_hi)
        return lb, ub

    def _replace_bounds(self, lower: torch.Tensor, upper: torch.Tensor, x: torch.Tensor) -> "McCormickTensor":
        return McCormickTensor(lower=lower, upper=upper, x=x, cv=x, cc=x, gcv=self.gcv, gcc=self.gcc, x_input=self.x_input)



def implements_mc(torch_func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _TORCH_DISPATCH_MC[torch_func] = fn
        return fn
    return decorator


@implements_mc(torch.reciprocal)
def _torch_reciprocal(x: Any, *args, **kwargs):
    x = _require_mc(x)
    lo, hi = _reciprocal_bounds(x.lower, x.upper)
    spans0 = (x.lower <= 0) & (x.upper >= 0)
    safe_x = _clamp_away_from_zero(x.x)
    f0 = 1.0 / safe_x
    fp0 = -1.0 / (safe_x * safe_x)

    lo_in, hi_in = x.lower, x.upper
    safe_lo = torch.where(spans0, torch.ones_like(lo_in), lo_in)
    safe_hi = torch.where(spans0, torch.ones_like(hi_in), hi_in)
    f_lo = 1.0 / safe_lo
    f_hi = 1.0 / safe_hi
    denom = hi_in - lo_in
    m = torch.where(denom == 0, fp0, (f_hi - f_lo) / denom)

    pos = lo_in > 0
    unsafe = spans0
    base_cv = torch.where(pos, f0, f_lo + m * (x.x - lo_in))
    base_cc = torch.where(pos, f_lo + m * (x.x - lo_in), f0)
    base_gcv = torch.where(pos.unsqueeze(-1), fp0.unsqueeze(-1) * x.gcv, m.unsqueeze(-1) * x.gcv)
    base_gcc = torch.where(pos.unsqueeze(-1), m.unsqueeze(-1) * x.gcc, fp0.unsqueeze(-1) * x.gcc)
    z = torch.zeros_like(x.gcv)
    cv = torch.where(unsafe, lo, base_cv)
    cc = torch.where(unsafe, hi, base_cc)
    gcv = torch.where(unsafe.unsqueeze(-1), z, base_gcv)
    gcc = torch.where(unsafe.unsqueeze(-1), z, base_gcc)

    return McCormickTensor(lower=lo, upper=hi, x=f0, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=x.x_input)


@implements_mc(torch.exp)
def _torch_exp(x: Any, *args, **kwargs):
    x = _require_mc(x)
    lo = torch.exp(x.lower)
    hi = torch.exp(x.upper)

    f0 = torch.exp(x.x)
    fp0 = f0
    f_lo = torch.exp(x.lower)
    f_hi = torch.exp(x.upper)
    denom = x.upper - x.lower
    m = torch.where(denom == 0, fp0, (f_hi - f_lo) / denom)

    cv = f0
    cc = f_lo + m * (x.x - x.lower)
    gcv = fp0.unsqueeze(-1) * x.gcv
    gcc = m.unsqueeze(-1) * x.gcc

    return McCormickTensor(lower=lo, upper=hi, x=f0, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=x.x_input)


@implements_mc(torch.log)
def _torch_log(x: Any, *args, **kwargs):
    return _require_mc(x).log_safe(eps=1e-20)


@implements_mc(torch.sin)
def _torch_sin(x: Any, *args, **kwargs):
    x = _require_mc(x)
    lo, hi = _sin_bounds(x.lower, x.upper)
    f0 = torch.sin(x.x)
    z = torch.zeros_like(x.gcv)
    return McCormickTensor(lower=lo, upper=hi, x=f0, cv=lo, cc=hi, gcv=z, gcc=z, x_input=x.x_input)


@implements_mc(torch.cos)
def _torch_cos(x: Any, *args, **kwargs):
    x = _require_mc(x)
    lo, hi = _cos_bounds(x.lower, x.upper)
    f0 = torch.cos(x.x)
    z = torch.zeros_like(x.gcv)
    return McCormickTensor(lower=lo, upper=hi, x=f0, cv=lo, cc=hi, gcv=z, gcc=z, x_input=x.x_input)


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
        return input - (_require_mc(other) * alpha)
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


@implements_mc(torch.abs)
def _torch_abs(input: Any, **kwargs):
    return abs(_require_mc(input))


@implements_mc(torch.floor)
def _torch_floor(input: Any, **kwargs):
    return _require_mc(input).floor()


@implements_mc(torch.tanh)
def _torch_tanh(input: Any, **kwargs):
    return _require_mc(input).tanh()


@implements_mc(torch.sqrt)
def _torch_sqrt(input: Any, **kwargs):
    return _require_mc(input).sqrt()


@implements_mc(torch.gt)
def _torch_gt(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).gt(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).lt(input)
    return NotImplemented


@implements_mc(torch.lt)
def _torch_lt(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).lt(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).gt(input)
    return NotImplemented


@implements_mc(torch.le)
def _torch_le(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).le(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).ge(input)
    return NotImplemented


@implements_mc(torch.ge)
def _torch_ge(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).ge(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).le(input)
    return NotImplemented


@implements_mc(torch.logical_and)
def _torch_logical_and(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).logical_and(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).logical_and(input)
    return NotImplemented


@implements_mc(torch.where)
def _torch_where(condition: Any, input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).where(condition, other)
    if isinstance(other, McCormickTensor):
        return _as_mc_like(input, like=_require_mc(other)).where(condition, other)
    if isinstance(condition, McCormickTensor) and isinstance(input, (int, float, torch.Tensor)):
        inp = _as_tensor_like(input, condition.x)
        oth = _as_tensor_like(other, condition.x)
        l1 = torch.where(condition.lower.bool(), inp, oth)
        u1 = torch.where(condition.upper.bool(), inp, oth)
        lower = torch.minimum(l1, u1)
        upper = torch.maximum(l1, u1)
        x = torch.where(condition.x.bool(), inp, oth)
        z = torch.zeros((*x.shape, condition.n), dtype=x.dtype, device=x.device)
        return McCormickTensor(lower=lower, upper=upper, x=x, cv=lower, cc=upper, gcv=z, gcc=z)
    return NotImplemented


_TORCH_DISPATCH_MC = {
    torch.abs: _torch_abs,
    torch.sin: _torch_sin,
    torch.cos: _torch_cos,
    torch.log: _torch_log,
    torch.sqrt: _torch_sqrt,
    torch.add: _torch_add,
    torch.sub: _torch_sub,
    torch.mul: _torch_mul,
    torch.true_divide: _torch_true_divide,
    torch.div: _torch_div,
    torch.neg: _torch_neg,
    torch.exp: _torch_exp,
    torch.tanh: _torch_tanh,
    torch.floor: _torch_floor,
    torch.pow: _torch_pow,
    torch.reciprocal: _torch_reciprocal,
    torch.gt: _torch_gt,
    torch.lt: _torch_lt,
    torch.where: _torch_where,
    torch.logical_and: _torch_logical_and,
    torch.le: _torch_le,
    torch.ge: _torch_ge,
}


def _require_mc(x: Any) -> McCormickTensor:
    if not isinstance(x, McCormickTensor):
        raise TypeError("Expected McCormickTensor")
    return x


def _as_tensor_like(x, like: torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=like.dtype, device=like.device)
    return torch.tensor(x, dtype=like.dtype, device=like.device)


def _as_mc_like(x: Any, *, like: McCormickTensor) -> McCormickTensor:
    if isinstance(x, McCormickTensor):
        return x
    return McCormickTensor.constant(x, n=like.n, like=like.x)


def _condition_masks(condition: Any, *, like: torch.Tensor):
    if isinstance(condition, McCormickTensor):
        return condition.lower.bool(), condition.upper.bool(), condition.x.bool()
    cond = condition.bool() if isinstance(condition, torch.Tensor) else torch.as_tensor(condition, device=like.device).bool()
    return cond, cond, cond


def _nan_to_infs(x: torch.Tensor, *, for_lower: bool) -> torch.Tensor:
    """Replace NaNs with conservative signed infinities."""
    if not torch.isnan(x).any():
        return x
    inf = float("-inf") if for_lower else float("inf")
    return torch.where(torch.isnan(x), torch.full_like(x, inf), x)


def _replace_nan_with_reference(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Replace NaNs in a tensor with a safe reference tensor of the same shape."""
    if not torch.isnan(x).any():
        return x
    return torch.where(torch.isnan(x), ref, x)


def _finite_reference(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Build a finite fallback value from interval bounds for NaN anchor repair."""
    zeros = torch.zeros_like(lower)
    finite_lower = torch.isfinite(lower)
    finite_upper = torch.isfinite(upper)
    midpoint = 0.5 * (
        torch.where(finite_lower, lower, zeros) + torch.where(finite_upper, upper, zeros)
    )
    return torch.where(
        finite_lower & finite_upper,
        midpoint,
        torch.where(finite_lower, lower, torch.where(finite_upper, upper, zeros)),
    )


def _merge_x_input(left: torch.Tensor | None, right: torch.Tensor | None) -> torch.Tensor | None:
    if left is None:
        return right
    if right is None:
        return left
    if left.shape != right.shape:
        raise ValueError(
            f"Mismatched McCormick anchor shapes {tuple(left.shape)} and {tuple(right.shape)}."
        )
    if not torch.allclose(left, right, atol=0.0, rtol=0.0):
        raise ValueError("Attempted to combine McCormick tensors with different input anchors.")
    return left


def _resolve_cut_anchor(value: "McCormickTensor", x0_vec: torch.Tensor | None) -> torch.Tensor:
    if value.x_input is not None:
        anchor = value.x_input
        if x0_vec is not None:
            if x0_vec.ndim == 1:
                x0_vec = x0_vec.unsqueeze(0)
            if anchor.shape != x0_vec.shape or not torch.allclose(anchor, x0_vec, atol=0.0, rtol=0.0):
                raise ValueError("cut_coeffs received an anchor that does not match the stored McCormick input anchor.")
        return anchor
    if x0_vec is not None:
        return x0_vec.unsqueeze(0) if x0_vec.ndim == 1 else x0_vec
    return torch.zeros_like(value.gcv)


def _clamp_away_from_zero(x: torch.Tensor, eps: float = 1e-45) -> torch.Tensor:
    """Move zeros to a tiny finite magnitude so reciprocal-based anchors stay finite."""
    eps_t = torch.full_like(x, eps)
    sign = torch.where(x < 0, -torch.ones_like(x), torch.ones_like(x))
    return torch.where(torch.abs(x) < eps_t, sign * eps_t, x)


def _entropy_piecewise_value(x: torch.Tensor, eps: float = 1e-15) -> torch.Tensor:
    """Evaluate Piecewise((x*log(x), x>eps), (0, True)) at a point tensor."""
    eps_t = torch.full_like(x, eps)
    safe_x = torch.clamp(x, min=eps)
    value = safe_x * torch.log(safe_x)
    return torch.where(x > eps_t, value, torch.zeros_like(x))


def _entropy_piecewise_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    eps: float = 1e-15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tight hull for Piecewise((x*log(x), x>eps), (0, True))."""
    eps_t = torch.full_like(lower, eps)
    one_over_e = torch.full_like(lower, 1.0 / math.e)
    zeros = torch.zeros_like(lower)
    neg_one_over_e = torch.full_like(lower, -1.0 / math.e)

    has_active = upper > eps_t
    active_lo = torch.maximum(lower, eps_t)
    active_hi = torch.where(has_active, upper, eps_t)

    f_lo = active_lo * torch.log(active_lo)
    f_hi = active_hi * torch.log(active_hi)

    active_min = torch.minimum(f_lo, f_hi)
    active_max = torch.maximum(f_lo, f_hi)
    hits_entropy_min = has_active & (active_lo <= one_over_e) & (active_hi >= one_over_e)
    active_min = torch.where(hits_entropy_min, neg_one_over_e, active_min)

    includes_zero_branch = lower <= eps_t
    out_lo = torch.where(
        has_active,
        torch.minimum(active_min, torch.where(includes_zero_branch, zeros, active_min)),
        zeros,
    )
    out_hi = torch.where(
        has_active,
        torch.maximum(active_max, torch.where(includes_zero_branch, zeros, active_max)),
        zeros,
    )
    return out_lo, out_hi


def _reciprocal_bounds(lower: torch.Tensor, upper: torch.Tensor):
    neg_inf = torch.full_like(lower, float("-inf"))
    pos_inf = torch.full_like(upper, float("inf"))

    spans_zero = (lower < 0) & (upper > 0)
    touches_left = (lower == 0) & (upper > 0)
    touches_right = (lower < 0) & (upper == 0)
    exactly_zero = (lower == 0) & (upper == 0)
    safe = ~(spans_zero | touches_left | touches_right | exactly_zero)

    safe_lower = torch.where(safe, lower, torch.ones_like(lower))
    safe_upper = torch.where(safe, upper, torch.ones_like(upper))
    rl = 1.0 / safe_lower
    ru = 1.0 / safe_upper
    safe_lo = torch.minimum(rl, ru)
    safe_hi = torch.maximum(rl, ru)

    left_upper = torch.where(touches_left, upper, torch.ones_like(upper))
    left_lo = 1.0 / left_upper

    right_lower = torch.where(touches_right, lower, -torch.ones_like(lower))
    right_hi = 1.0 / right_lower

    bad = spans_zero | exactly_zero
    out_lower = torch.where(
        bad,
        neg_inf,
        torch.where(touches_right, neg_inf, torch.where(touches_left, left_lo, safe_lo)),
    )
    out_upper = torch.where(
        bad,
        pos_inf,
        torch.where(touches_left, pos_inf, torch.where(touches_right, right_hi, safe_hi)),
    )

    return out_lower, out_upper


def _contains_shifted_period_points(lo: torch.Tensor, hi: torch.Tensor, *, shift: float, period: float) -> torch.Tensor:
    p = torch.full_like(lo, period)
    s = torch.full_like(lo, shift)
    k_min = torch.ceil((lo - s) / p)
    k_max = torch.floor((hi - s) / p)
    return k_min <= k_max


def _sin_bounds(lo: torch.Tensor, hi: torch.Tensor):
    nonfinite = (~torch.isfinite(lo)) | (~torch.isfinite(hi))
    period = 2.0 * math.pi
    full_cycle = (hi - lo) >= period

    s_lo = torch.sin(lo)
    s_hi = torch.sin(hi)
    out_lo = torch.minimum(s_lo, s_hi)
    out_hi = torch.maximum(s_lo, s_hi)

    out_lo = torch.where(full_cycle | nonfinite, torch.full_like(out_lo, -1.0), out_lo)
    out_hi = torch.where(full_cycle | nonfinite, torch.full_like(out_hi, 1.0), out_hi)

    mask = ~(full_cycle | nonfinite)
    has_max = _contains_shifted_period_points(lo, hi, shift=math.pi / 2.0, period=period)
    has_min = _contains_shifted_period_points(lo, hi, shift=3.0 * math.pi / 2.0, period=period)
    out_hi = torch.where(mask & has_max, torch.full_like(out_hi, 1.0), out_hi)
    out_lo = torch.where(mask & has_min, torch.full_like(out_lo, -1.0), out_lo)

    return torch.clamp(out_lo, -1.0, 1.0), torch.clamp(out_hi, -1.0, 1.0)


def _cos_bounds(lo: torch.Tensor, hi: torch.Tensor):
    nonfinite = (~torch.isfinite(lo)) | (~torch.isfinite(hi))
    period = 2.0 * math.pi
    full_cycle = (hi - lo) >= period

    c_lo = torch.cos(lo)
    c_hi = torch.cos(hi)
    out_lo = torch.minimum(c_lo, c_hi)
    out_hi = torch.maximum(c_lo, c_hi)

    out_lo = torch.where(full_cycle | nonfinite, torch.full_like(out_lo, -1.0), out_lo)
    out_hi = torch.where(full_cycle | nonfinite, torch.full_like(out_hi, 1.0), out_hi)

    mask = ~(full_cycle | nonfinite)
    has_max = _contains_shifted_period_points(lo, hi, shift=0.0, period=period)
    has_min = _contains_shifted_period_points(lo, hi, shift=math.pi, period=period)
    out_hi = torch.where(mask & has_max, torch.full_like(out_hi, 1.0), out_hi)
    out_lo = torch.where(mask & has_min, torch.full_like(out_lo, -1.0), out_lo)

    return torch.clamp(out_lo, -1.0, 1.0), torch.clamp(out_hi, -1.0, 1.0)


def _mc_int_power(x: McCormickTensor, p: int) -> McCormickTensor:
    if p == 1:
        return x

    lo_in, hi_in = x.lower, x.upper
    x_val = torch.pow(x.x, p)
    z = torch.zeros_like(x.gcv)

    lo_end = torch.pow(lo_in, p)
    hi_end = torch.pow(hi_in, p)
    if p % 2 == 0:
        lower = torch.where(
            (lo_in <= 0) & (hi_in >= 0),
            torch.zeros_like(lo_in),
            torch.minimum(lo_end, hi_end),
        )
        upper = torch.maximum(lo_end.abs(), hi_end.abs())
        deriv_lo = p * torch.pow(lo_in, p - 1)
        deriv_hi = p * torch.pow(hi_in, p - 1)
        tang_lo = lo_end + deriv_lo * (x.x - lo_in)
        tang_hi = hi_end + deriv_hi * (x.x - hi_in)
        use_hi = tang_hi > tang_lo
        cv = torch.where(use_hi, tang_hi, tang_lo)
        gcv = torch.where(
            use_hi.unsqueeze(-1),
            deriv_hi.unsqueeze(-1) * x.gcv,
            deriv_lo.unsqueeze(-1) * x.gcv,
        )
        secant_slope = torch.where(
            hi_in == lo_in,
            p * torch.pow(x.x, p - 1),
            (hi_end - lo_end) / (hi_in - lo_in),
        )
        cc = lo_end + secant_slope * (x.x - lo_in)
        gcc = secant_slope.unsqueeze(-1) * x.gcc
        return McCormickTensor(lower=lower, upper=upper, x=x_val, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=x.x_input)

    positive = lo_in >= 0
    negative = hi_in <= 0
    lower = torch.minimum(lo_end, hi_end)
    upper = torch.maximum(lo_end, hi_end)
    deriv_lo = p * torch.pow(lo_in, p - 1)
    deriv_hi = p * torch.pow(hi_in, p - 1)
    tang_lo = lo_end + deriv_lo * (x.x - lo_in)
    tang_hi = hi_end + deriv_hi * (x.x - hi_in)
    use_hi = tang_hi > tang_lo
    secant_slope = torch.where(
        hi_in == lo_in,
        p * torch.pow(x.x, p - 1),
        (hi_end - lo_end) / (hi_in - lo_in),
    )
    secant = lo_end + secant_slope * (x.x - lo_in)

    cv = torch.where(
        positive,
        torch.where(use_hi, tang_hi, tang_lo),
        torch.where(negative, secant, lower),
    )
    cc = torch.where(
        positive,
        secant,
        torch.where(negative, torch.where(use_hi, tang_hi, tang_lo), upper),
    )
    gcv = torch.where(
        positive.unsqueeze(-1),
        torch.where(
            use_hi.unsqueeze(-1),
            deriv_hi.unsqueeze(-1) * x.gcv,
            deriv_lo.unsqueeze(-1) * x.gcv,
        ),
        torch.where(negative.unsqueeze(-1), secant_slope.unsqueeze(-1) * x.gcv, z),
    )
    gcc = torch.where(
        positive.unsqueeze(-1),
        secant_slope.unsqueeze(-1) * x.gcc,
        torch.where(
            negative.unsqueeze(-1),
            torch.where(
                use_hi.unsqueeze(-1),
                deriv_hi.unsqueeze(-1) * x.gcc,
                deriv_lo.unsqueeze(-1) * x.gcc,
            ),
            z,
        ),
    )
    return McCormickTensor(lower=lower, upper=upper, x=x_val, cv=cv, cc=cc, gcv=gcv, gcc=gcc, x_input=x.x_input)


# -------------------------
# convenience creator
# -------------------------
def create_mc_tuple(lower: torch.Tensor, upper: torch.Tensor, x0: torch.Tensor) -> Tuple[McCormickTensor, ...]:
    if lower.ndim == 1:
        lower = lower.unsqueeze(0)
        upper = upper.unsqueeze(0)
        x0 = x0.unsqueeze(0)

    if lower.shape != upper.shape or lower.shape != x0.shape:
        raise ValueError(
            "lower, upper, and x0 must have matching shapes in create_mc_tuple"
        )

    n = lower.shape[-1]
    return tuple(
        McCormickTensor.variable(
            lower=lower[..., i],
            upper=upper[..., i],
            x0=x0[..., i],
            index=i,
            n=n,
            x_input=x0,
        )
        for i in range(n)
    )
