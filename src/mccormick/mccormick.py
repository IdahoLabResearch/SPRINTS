#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
import warnings
warnings.simplefilter("ignore")

import math
import torch
from dataclasses import dataclass
from typing import Any, Dict, Callable, Tuple, Union, Sequence

_TORCH_FUNCTION_IMPLEMENTATIONS_MC: Dict[Callable[..., Any], Callable[..., Any]] = {}
_COMPILED_MC_CACHE: Dict[tuple[int, int, tuple[int, ...]], "CompiledMcCormickProgram"] = {}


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
        impl = _TORCH_FUNCTION_IMPLEMENTATIONS_MC.get(func)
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



def register_mc_torch_function_impl(torch_func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _TORCH_FUNCTION_IMPLEMENTATIONS_MC[torch_func] = fn
        return fn
    return decorator


# Backward-compatible aliases for older internal names.
_TORCH_DISPATCH_MC = _TORCH_FUNCTION_IMPLEMENTATIONS_MC
implements_mc = register_mc_torch_function_impl


@register_mc_torch_function_impl(torch.reciprocal)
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


@register_mc_torch_function_impl(torch.exp)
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


@register_mc_torch_function_impl(torch.log)
def _torch_log(x: Any, *args, **kwargs):
    return _require_mc(x).log_safe(eps=1e-20)


@register_mc_torch_function_impl(torch.sin)
def _torch_sin(x: Any, *args, **kwargs):
    x = _require_mc(x)
    lo, hi = _sin_bounds(x.lower, x.upper)
    f0 = torch.sin(x.x)
    z = torch.zeros_like(x.gcv)
    return McCormickTensor(lower=lo, upper=hi, x=f0, cv=lo, cc=hi, gcv=z, gcc=z, x_input=x.x_input)


@register_mc_torch_function_impl(torch.cos)
def _torch_cos(x: Any, *args, **kwargs):
    x = _require_mc(x)
    lo, hi = _cos_bounds(x.lower, x.upper)
    f0 = torch.cos(x.x)
    z = torch.zeros_like(x.gcv)
    return McCormickTensor(lower=lo, upper=hi, x=f0, cv=lo, cc=hi, gcv=z, gcc=z, x_input=x.x_input)


@register_mc_torch_function_impl(torch.add)
def _torch_add(input: Any, other: Any, *, alpha: Any = 1, **kwargs):
    a = input if isinstance(input, McCormickTensor) else None
    b = other
    if alpha != 1:
        b = other * alpha
    if a is None:
        return _require_mc(other) + (input * alpha)
    return a + b


@register_mc_torch_function_impl(torch.sub)
def _torch_sub(input: Any, other: Any, *, alpha: Any = 1, **kwargs):
    a = input if isinstance(input, McCormickTensor) else None
    b = other
    if alpha != 1:
        b = other * alpha
    if a is None:
        return input - (_require_mc(other) * alpha)
    return a - b


@register_mc_torch_function_impl(torch.mul)
def _torch_mul(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return input * other
    return _require_mc(other) * input


@register_mc_torch_function_impl(torch.true_divide)
def _torch_true_divide(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return input / other
    return input / _require_mc(other)


@register_mc_torch_function_impl(torch.div)
def _torch_div(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return input / other
    return input / _require_mc(other)


@register_mc_torch_function_impl(torch.neg)
def _torch_neg(input: Any, **kwargs):
    return -_require_mc(input)


@register_mc_torch_function_impl(torch.pow)
def _torch_pow(x: Any, other: Any, *args, **kwargs):
    return _require_mc(x) ** other


@register_mc_torch_function_impl(torch.abs)
def _torch_abs(input: Any, **kwargs):
    return abs(_require_mc(input))


@register_mc_torch_function_impl(torch.floor)
def _torch_floor(input: Any, **kwargs):
    return _require_mc(input).floor()


@register_mc_torch_function_impl(torch.tanh)
def _torch_tanh(input: Any, **kwargs):
    return _require_mc(input).tanh()


@register_mc_torch_function_impl(torch.sqrt)
def _torch_sqrt(input: Any, **kwargs):
    return _require_mc(input).sqrt()


@register_mc_torch_function_impl(torch.gt)
def _torch_gt(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).gt(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).lt(input)
    return NotImplemented


@register_mc_torch_function_impl(torch.lt)
def _torch_lt(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).lt(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).gt(input)
    return NotImplemented


@register_mc_torch_function_impl(torch.le)
def _torch_le(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).le(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).ge(input)
    return NotImplemented


@register_mc_torch_function_impl(torch.ge)
def _torch_ge(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).ge(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).le(input)
    return NotImplemented


@register_mc_torch_function_impl(torch.logical_and)
def _torch_logical_and(input: Any, other: Any, **kwargs):
    if isinstance(input, McCormickTensor):
        return _require_mc(input).logical_and(other)
    if isinstance(other, McCormickTensor):
        return _require_mc(other).logical_and(input)
    return NotImplemented


@register_mc_torch_function_impl(torch.where)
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


_TORCH_FUNCTION_IMPLEMENTATIONS_MC = {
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

_TORCH_DISPATCH_MC = _TORCH_FUNCTION_IMPLEMENTATIONS_MC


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
    inf = float("-inf") if for_lower else float("inf")
    return torch.where(torch.isnan(x), torch.full_like(x, inf), x)


def _replace_nan_with_reference(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Replace NaNs in a tensor with a safe reference tensor of the same shape."""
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


@dataclass(frozen=True)
class McCormickCutBundle:
    """Batched affine underestimators emitted by the compiled backend."""

    cut_a: torch.Tensor
    cut_b: torch.Tensor
    candidate_lower: torch.Tensor
    interval_lower: torch.Tensor
    anchor: torch.Tensor
    backend: str = "compiled"


@dataclass(frozen=True)
class CompiledMcCormickProgram:
    """Flat topologically ordered McCormick operator program."""

    dim: int
    continuous_indices: tuple[int, ...]
    ops: tuple[str, ...]
    left_indices: tuple[int, ...]
    right_indices: tuple[int, ...]
    aux_values: tuple[Any, ...]
    output_index: int
    supported: bool = True
    unsupported_reason: str | None = None

    @property
    def factor_count(self) -> int:
        return len(self.ops)


class _TraceCompileError(RuntimeError):
    """Raised when the lightweight McCormick tracer sees an unsupported op."""


def _normalize_continuous_indices(
    continuous_indices: Sequence[int] | torch.Tensor | None,
    *,
    dim: int,
) -> tuple[int, ...]:
    if continuous_indices is None:
        return tuple(range(dim))

    if isinstance(continuous_indices, torch.Tensor):
        tensor = continuous_indices.reshape(-1)
        if tensor.dtype == torch.bool:
            if tensor.numel() != dim:
                raise ValueError(
                    f"Boolean continuous mask must have length {dim}, got {tensor.numel()}."
                )
            return tuple(torch.nonzero(tensor, as_tuple=False).flatten().tolist())
        raw = tensor.to(dtype=torch.long).tolist()
    else:
        raw = list(continuous_indices)
        if len(raw) == dim and all(isinstance(value, bool) for value in raw):
            return tuple(index for index, flag in enumerate(raw) if flag)

    if len(raw) == 0:
        return ()
    normalized = tuple(sorted({int(index) for index in raw}))
    if normalized[0] < 0 or normalized[-1] >= dim:
        raise ValueError(
            f"continuous_indices must lie in [0, {dim - 1}] for dim={dim}, got {normalized}"
        )
    return normalized



def _as_scalar_float(value: Any) -> float:
    if isinstance(value, bool):
        raise _TraceCompileError("Boolean constants are not supported by the compiled McCormick tracer.")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 or value.numel() == 1:
            return float(value.reshape(()).item())
    raise _TraceCompileError(
        f"Only scalar numeric constants are supported by the compiled McCormick tracer, got {type(value)!r}."
    )


def _midpoint_anchor(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    return (lower + upper) / 2.0


def _canonicalize_anchor_tensor(
    anchor: torch.Tensor | None,
    *,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    if lower.ndim != 2 or upper.ndim != 2:
        raise ValueError(
            f"lower and upper must be rank-2 box batches, got {tuple(lower.shape)} and {tuple(upper.shape)}."
        )
    if lower.shape != upper.shape:
        raise ValueError(
            f"lower and upper must have identical shapes, got {tuple(lower.shape)} and {tuple(upper.shape)}."
        )

    if anchor is None:
        return _midpoint_anchor(lower, upper).unsqueeze(1)

    anchor = anchor.to(dtype=lower.dtype, device=lower.device)
    if anchor.ndim == 1:
        if anchor.numel() != lower.shape[1]:
            raise ValueError(
                f"Rank-1 anchor must have length {lower.shape[1]}, got {anchor.numel()}."
            )
        return anchor.reshape(1, 1, -1).expand(lower.shape[0], 1, -1)
    if anchor.ndim == 2:
        if anchor.shape != lower.shape:
            raise ValueError(
                f"Rank-2 anchor must have shape {tuple(lower.shape)}, got {tuple(anchor.shape)}."
            )
        return anchor.unsqueeze(1)
    if anchor.ndim == 3:
        if anchor.shape[0] != lower.shape[0] or anchor.shape[-1] != lower.shape[1]:
            raise ValueError(
                "Rank-3 anchor must have shape (num_boxes, num_anchors, dim)."
            )
        return anchor
    raise ValueError(
        f"anchor must have rank 1, 2, or 3, got shape {tuple(anchor.shape)}."
    )


@dataclass(frozen=True)
class _RecordedFactor:
    """Trace-time symbolic handle used to compile one flat operator program."""

    builder: "_TraceBuilder"
    factor_index: int

    def __add__(self, other: Any):
        return self.builder.record_binary("add", self, other)

    def __radd__(self, other: Any):
        return self.builder.record_binary("add", other, self)

    def __sub__(self, other: Any):
        return self.builder.record_binary("sub", self, other)

    def __rsub__(self, other: Any):
        return self.builder.record_binary("sub", other, self)

    def __mul__(self, other: Any):
        return self.builder.record_binary("mul", self, other)

    def __rmul__(self, other: Any):
        return self.builder.record_binary("mul", other, self)

    def __truediv__(self, other: Any):
        reciprocal = self.builder.record_unary("reciprocal", other)
        return self.builder.record_binary("mul", self, reciprocal)

    def __rtruediv__(self, other: Any):
        reciprocal = self.builder.record_unary("reciprocal", self)
        return self.builder.record_binary("mul", other, reciprocal)

    def __neg__(self):
        return self.builder.record_unary("neg", self)

    def __pow__(self, exponent: Any):
        if isinstance(exponent, int):
            if exponent == 0:
                return self.builder.record_constant(1.0)
            if exponent == 1:
                return self
            if exponent < 0:
                positive = self.builder.record_power(self, -exponent)
                return self.builder.record_unary("reciprocal", positive)
            return self.builder.record_power(self, exponent)
        if isinstance(exponent, float) and float(exponent).is_integer():
            return self.__pow__(int(exponent))
        raise _TraceCompileError(
            f"Unsupported power exponent {exponent!r}; the compiled backend only supports integer powers."
        )

    def __abs__(self):
        raise _TraceCompileError("abs is not supported by the compiled McCormick backend yet.")

    def __lt__(self, other: Any):
        return self.builder.record_binary("lt", self, other)

    def __le__(self, other: Any):
        return self.builder.record_binary("le", self, other)

    def __gt__(self, other: Any):
        return self.builder.record_binary("gt", self, other)

    def __ge__(self, other: Any):
        return self.builder.record_binary("ge", self, other)

    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., Any],
        types: Tuple[type, ...],
        args: Tuple[Any, ...] = (),
        kwargs: Dict[str, Any] | None = None,
    ):
        if kwargs is None:
            kwargs = {}
        if not any(issubclass(t, _RecordedFactor) for t in types):
            return NotImplemented
        impl = _TORCH_DISPATCH_TRACE.get(func)
        if impl is None:
            raise _TraceCompileError(
                f"Unsupported torch op {getattr(func, '__name__', repr(func))} in compiled McCormick trace."
            )
        return impl(*args, **kwargs)


class _TraceBuilder:
    """Build a flat operator table from one traced scalar objective."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.ops: list[str] = []
        self.left_indices: list[int] = []
        self.right_indices: list[int] = []
        self.aux_values: list[Any] = []
        self.input_factors = tuple(self._append("input", aux=index) for index in range(dim))

    def _append(
        self,
        op: str,
        *,
        left: int = -1,
        right: int = -1,
        aux: Any = None,
    ) -> _RecordedFactor:
        self.ops.append(op)
        self.left_indices.append(int(left))
        self.right_indices.append(int(right))
        self.aux_values.append(aux)
        return _RecordedFactor(self, len(self.ops) - 1)

    def _coerce_operand(self, value: Any) -> _RecordedFactor:
        if isinstance(value, _RecordedFactor):
            if value.builder is not self:
                raise _TraceCompileError("Cannot mix compiled-trace factors from different builders.")
            return value
        return self.record_constant(value)

    def record_constant(self, value: Any) -> _RecordedFactor:
        return self._append("const", aux=_as_scalar_float(value))

    def record_unary(self, op: str, operand: Any) -> _RecordedFactor:
        child = self._coerce_operand(operand)
        return self._append(op, left=child.factor_index)

    def record_binary(self, op: str, left: Any, right: Any) -> _RecordedFactor:
        left_factor = self._coerce_operand(left)
        right_factor = self._coerce_operand(right)

        # Detect entropy product pattern: x * log(safe(x)).  In CALPHAD, the
        # entropy is Piecewise((x*log(x), x>eps), (0, True)), which traces as
        # mul(input_x, log(where(gt(input_x, eps), input_x, const_1))).
        # We match: mul(A, log(B)) where B is either A directly, or
        # where(cond, A, const) — i.e., log's input traces back to A through
        # an optional Piecewise guard.
        if op == "mul":
            l_idx = left_factor.factor_index
            r_idx = right_factor.factor_index
            l_op = self.ops[l_idx] if l_idx < len(self.ops) else None
            r_op = self.ops[r_idx] if r_idx < len(self.ops) else None

            def _trace_entropy_source(log_idx, other_idx):
                """Check if factor log_idx is log(f(other_idx)) where f is identity or where-guard."""
                if self.ops[log_idx] != "log":
                    return False
                log_input = self.left_indices[log_idx]
                # Direct: log(other_idx)
                if log_input == other_idx:
                    return True
                # Through where: log(where(cond, other_idx, const))
                if self.ops[log_input] == "where":
                    true_branch = self.right_indices[log_input]
                    if true_branch == other_idx:
                        return True
                return False

            if _trace_entropy_source(r_idx, l_idx):
                return self._append("entropy_mul", left=l_idx, right=r_idx)
            if _trace_entropy_source(l_idx, r_idx):
                return self._append("entropy_mul", left=r_idx, right=l_idx)

        return self._append(
            op,
            left=left_factor.factor_index,
            right=right_factor.factor_index,
        )

    def record_ternary(self, op: str, first: Any, second: Any, third: Any) -> _RecordedFactor:
        first_factor = self._coerce_operand(first)
        second_factor = self._coerce_operand(second)
        third_factor = self._coerce_operand(third)
        return self._append(
            op,
            left=first_factor.factor_index,
            right=second_factor.factor_index,
            aux=third_factor.factor_index,
        )

    def record_power(self, base: Any, exponent: int) -> _RecordedFactor:
        child = self._coerce_operand(base)
        return self._append("int_pow", left=child.factor_index, aux=int(exponent))

    def build_program(
        self,
        output: _RecordedFactor,
        *,
        continuous_indices: tuple[int, ...],
    ) -> CompiledMcCormickProgram:
        if output.builder is not self:
            raise _TraceCompileError("Compiled McCormick output came from a different builder.")
        return CompiledMcCormickProgram(
            dim=self.dim,
            continuous_indices=continuous_indices,
            ops=tuple(self.ops),
            left_indices=tuple(self.left_indices),
            right_indices=tuple(self.right_indices),
            aux_values=tuple(self.aux_values),
            output_index=output.factor_index,
        )


def _trace_add(input: Any, other: Any, *, alpha: Any = 1, **kwargs):
    del kwargs
    if alpha != 1:
        other = other * alpha
    if isinstance(input, _RecordedFactor):
        return input + other
    if isinstance(other, _RecordedFactor):
        return other + input
    raise _TraceCompileError("torch.add did not receive a traced McCormick operand.")


def _trace_sub(input: Any, other: Any, *, alpha: Any = 1, **kwargs):
    del kwargs
    if alpha != 1:
        other = other * alpha
    if isinstance(input, _RecordedFactor):
        return input - other
    if isinstance(other, _RecordedFactor):
        return other.__rsub__(input)
    raise _TraceCompileError("torch.sub did not receive a traced McCormick operand.")


def _trace_mul(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input * other
    if isinstance(other, _RecordedFactor):
        return other * input
    raise _TraceCompileError("torch.mul did not receive a traced McCormick operand.")


def _trace_true_divide(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input / other
    if isinstance(other, _RecordedFactor):
        return other.__rtruediv__(input)
    raise _TraceCompileError("torch.div did not receive a traced McCormick operand.")


def _trace_neg(input: Any, **kwargs):
    del kwargs
    if not isinstance(input, _RecordedFactor):
        raise _TraceCompileError("torch.neg did not receive a traced McCormick operand.")
    return -input


def _trace_exp(input: Any, **kwargs):
    del kwargs
    if not isinstance(input, _RecordedFactor):
        raise _TraceCompileError("torch.exp did not receive a traced McCormick operand.")
    return input.builder.record_unary("exp", input)


def _trace_log(input: Any, **kwargs):
    del kwargs
    if not isinstance(input, _RecordedFactor):
        raise _TraceCompileError("torch.log did not receive a traced McCormick operand.")
    return input.builder.record_unary("log", input)


def _trace_reciprocal(input: Any, **kwargs):
    del kwargs
    if not isinstance(input, _RecordedFactor):
        raise _TraceCompileError("torch.reciprocal did not receive a traced McCormick operand.")
    return input.builder.record_unary("reciprocal", input)


def _trace_pow(input: Any, other: Any, *args, **kwargs):
    del args, kwargs
    if not isinstance(input, _RecordedFactor):
        raise _TraceCompileError("torch.pow only supports a traced base operand in the compiled backend.")
    return input ** other


def _trace_gt(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input > other
    if isinstance(other, _RecordedFactor):
        return other < input
    raise _TraceCompileError("torch.gt did not receive a traced McCormick operand.")


def _trace_lt(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input < other
    if isinstance(other, _RecordedFactor):
        return other > input
    raise _TraceCompileError("torch.lt did not receive a traced McCormick operand.")


def _trace_ge(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input >= other
    if isinstance(other, _RecordedFactor):
        return other <= input
    raise _TraceCompileError("torch.ge did not receive a traced McCormick operand.")


def _trace_le(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input <= other
    if isinstance(other, _RecordedFactor):
        return other >= input
    raise _TraceCompileError("torch.le did not receive a traced McCormick operand.")


def _trace_logical_and(input: Any, other: Any, **kwargs):
    del kwargs
    if isinstance(input, _RecordedFactor):
        return input.builder.record_binary("logical_and", input, other)
    if isinstance(other, _RecordedFactor):
        return other.builder.record_binary("logical_and", input, other)
    raise _TraceCompileError("torch.logical_and did not receive a traced McCormick operand.")


def _trace_where(condition: Any, input: Any, other: Any, **kwargs):
    del kwargs
    if not isinstance(condition, _RecordedFactor):
        raise _TraceCompileError("torch.where requires a traced condition in the compiled backend.")
    return condition.builder.record_ternary("where", condition, input, other)


_TORCH_DISPATCH_TRACE: Dict[Callable[..., Any], Callable[..., Any]] = {
    torch.add: _trace_add,
    torch.sub: _trace_sub,
    torch.mul: _trace_mul,
    torch.div: _trace_true_divide,
    torch.true_divide: _trace_true_divide,
    torch.neg: _trace_neg,
    torch.exp: _trace_exp,
    torch.log: _trace_log,
    torch.reciprocal: _trace_reciprocal,
    torch.pow: _trace_pow,
    torch.gt: _trace_gt,
    torch.lt: _trace_lt,
    torch.ge: _trace_ge,
    torch.le: _trace_le,
    torch.logical_and: _trace_logical_and,
    torch.where: _trace_where,
}


def compile_mccormick_program(
    fn: Callable,
    *,
    dim: int,
    continuous_indices: Sequence[int] | torch.Tensor | None = None,
    use_cache: bool = True,
) -> CompiledMcCormickProgram:
    """Trace one scalar objective into a compiled flat McCormick program."""
    normalized_continuous = _normalize_continuous_indices(
        continuous_indices,
        dim=dim,
    )
    cache_key = (id(fn), int(dim), normalized_continuous)
    if use_cache and cache_key in _COMPILED_MC_CACHE:
        return _COMPILED_MC_CACHE[cache_key]

    builder = _TraceBuilder(dim)
    traced_inputs = builder.input_factors
    try:
        output = fn(traced_inputs)
        if not isinstance(output, _RecordedFactor):
            raise _TraceCompileError(
                f"Compiled McCormick tracing expects a scalar factor output, got {type(output)!r}."
            )
        program = builder.build_program(
            output,
            continuous_indices=normalized_continuous,
        )
    except _TraceCompileError as exc:
        program = CompiledMcCormickProgram(
            dim=int(dim),
            continuous_indices=normalized_continuous,
            ops=(),
            left_indices=(),
            right_indices=(),
            aux_values=(),
            output_index=-1,
            supported=False,
            unsupported_reason=str(exc),
        )
    except Exception as exc:  # pragma: no cover - conservative fallback guard
        program = CompiledMcCormickProgram(
            dim=int(dim),
            continuous_indices=normalized_continuous,
            ops=(),
            left_indices=(),
            right_indices=(),
            aux_values=(),
            output_index=-1,
            supported=False,
            unsupported_reason=f"{type(exc).__name__}: {exc}",
        )
    if use_cache:
        _COMPILED_MC_CACHE[cache_key] = program
    return program


def _compute_live_gradient_factors(
    ops: list[str],
    left_indices: list[int],
    right_indices: list[int],
    aux_values: list[float],
    output_index: int,
) -> tuple[set[int], set[int]]:
    """Backward pass: find which factor indices need gcv/gcc storage.

    Only factor indices on the computational path to ``gcv[output_index]``
    require gradient storage.  For the convex gradient (gcv), all factors on
    the direct path are needed.  For the concave gradient (gcc), only factors
    that feed into a ``sub`` (right operand) or ``neg`` (left operand) on the
    gcv-live path are needed, and recursively.
    """
    gcv_live: set[int] = {output_index}
    gcc_live: set[int] = set()

    for i in reversed(range(len(ops))):
        op = ops[i]
        li = left_indices[i]
        ri = right_indices[i]
        gcv_i = i in gcv_live
        gcc_i = i in gcc_live

        if not (gcv_i or gcc_i):
            continue
        if op in ("input", "const"):
            continue
        if op in ("lt", "gt", "le", "ge", "logical_and"):
            # gradient is always zero regardless of operands
            continue

        if op == "add":
            if gcv_i:
                gcv_live.add(li)
                gcv_live.add(ri)
            if gcc_i:
                gcc_live.add(li)
                gcc_live.add(ri)

        elif op == "sub":
            if gcv_i:
                gcv_live.add(li)
                gcc_live.add(ri)   # gcv uses right's gcc
            if gcc_i:
                gcc_live.add(li)
                gcv_live.add(ri)   # gcc uses right's gcv

        elif op == "neg":
            if gcv_i:
                gcc_live.add(li)   # gcv = -left_gcc
            if gcc_i:
                gcv_live.add(li)   # gcc = -left_gcv

        elif op == "mul":
            if gcv_i:
                gcv_live.add(li)
                gcv_live.add(ri)
            if gcc_i:
                gcc_live.add(li)
                gcc_live.add(ri)

        elif op == "where":
            false_idx = int(aux_values[i])
            # condition (left) has no gradient contribution
            if gcv_i:
                gcv_live.add(ri)            # true branch gcv
                gcv_live.add(false_idx)     # false branch gcv
            if gcc_i:
                gcc_live.add(ri)            # true branch gcc
                gcc_live.add(false_idx)     # false branch gcc

        else:
            # All remaining unary ops: gcv uses left_gcv, gcc uses left_gcc
            if gcv_i:
                gcv_live.add(li)
            if gcc_i:
                gcc_live.add(li)

    return gcv_live, gcc_live

def _evaluate_compiled_forward(
    program: CompiledMcCormickProgram,
    lower: torch.Tensor,
    upper: torch.Tensor,
    anchor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one batched McCormick forward pass over a compiled flat program.

    Returns ``(lower_values, upper_values, x_values, cv_values, cc_values,
    gcv_output)`` where ``gcv_output`` has shape ``(num_boxes, num_anchors,
    dim)`` and contains the convex-relaxation gradient for the output factor
    only.  Only gradient tensors for live factors (those on the path from the
    output to the inputs via the op DAG) are allocated, saving up to ~280 MB
    for large box batches.
    """
    if not program.supported:
        raise NotImplementedError(
            program.unsupported_reason or "Compiled McCormick program is unsupported."
        )
    if lower.ndim != 2 or upper.ndim != 2:
        raise ValueError(
            f"lower and upper must have rank 2, got {tuple(lower.shape)} and {tuple(upper.shape)}."
        )
    if lower.shape != upper.shape:
        raise ValueError(
            f"lower and upper must have identical shapes, got {tuple(lower.shape)} and {tuple(upper.shape)}."
        )
    if lower.shape[1] != program.dim:
        raise ValueError(
            f"Expected box dimension {program.dim}, got {lower.shape[1]}."
        )

    anchor = _canonicalize_anchor_tensor(anchor, lower=lower, upper=upper)
    num_boxes, num_anchors, dim = anchor.shape
    factor_count = program.factor_count

    # --- compute live gradient sets (backward analysis) ---
    gcv_live, gcc_live = _compute_live_gradient_factors(
        program.ops,
        program.left_indices,
        program.right_indices,
        program.aux_values,
        program.output_index,
    )

    lower_values = torch.empty(
        (num_boxes, num_anchors, factor_count),
        dtype=lower.dtype,
        device=lower.device,
    )
    upper_values = torch.empty_like(lower_values)
    x_values = torch.empty_like(lower_values)
    cv_values = torch.empty_like(lower_values)
    cc_values = torch.empty_like(lower_values)

    # Sparse gradient storage: only allocate slices for live factors.
    # Factors not in gcv_live / gcc_live always have zero gradient contribution.
    _gcv_zero = torch.zeros((num_boxes, num_anchors, dim), dtype=lower.dtype, device=lower.device)
    _gcc_zero = torch.zeros_like(_gcv_zero)
    gcv_store: dict[int, torch.Tensor] = {}
    gcc_store: dict[int, torch.Tensor] = {}

    ones = torch.ones((num_boxes, num_anchors), dtype=lower.dtype, device=lower.device)

    for factor_index, op in enumerate(program.ops):
        left_index = program.left_indices[factor_index]
        right_index = program.right_indices[factor_index]
        aux_value = program.aux_values[factor_index]
        need_gcv = factor_index in gcv_live
        need_gcc = factor_index in gcc_live

        if op == "input":
            variable_index = int(aux_value)
            lo = lower[:, variable_index].unsqueeze(1).expand(num_boxes, num_anchors)
            hi = upper[:, variable_index].unsqueeze(1).expand(num_boxes, num_anchors)
            x_val = anchor[:, :, variable_index]

            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi
            x_values[:, :, factor_index] = x_val
            cv_values[:, :, factor_index] = x_val
            cc_values[:, :, factor_index] = x_val
            if need_gcv:
                t = torch.zeros_like(_gcv_zero)
                t[:, :, variable_index] = 1.0
                gcv_store[factor_index] = t
            if need_gcc:
                t = torch.zeros_like(_gcc_zero)
                t[:, :, variable_index] = 1.0
                gcc_store[factor_index] = t
            continue

        if op == "const":
            const = torch.full_like(ones, float(aux_value))
            lower_values[:, :, factor_index] = const
            upper_values[:, :, factor_index] = const
            x_values[:, :, factor_index] = const
            cv_values[:, :, factor_index] = const
            cc_values[:, :, factor_index] = const
            # gradient is zero (leaf constant) — nothing to store
            continue

        left_lower = lower_values[:, :, left_index]
        left_upper = upper_values[:, :, left_index]
        left_x = x_values[:, :, left_index]
        left_cv = cv_values[:, :, left_index]
        left_cc = cc_values[:, :, left_index]
        left_gcv = gcv_store.get(left_index, _gcv_zero)
        left_gcc = gcc_store.get(left_index, _gcc_zero)

        if right_index >= 0:
            right_lower = lower_values[:, :, right_index]
            right_upper = upper_values[:, :, right_index]
            right_x = x_values[:, :, right_index]
            right_cv = cv_values[:, :, right_index]
            right_cc = cc_values[:, :, right_index]
            right_gcv = gcv_store.get(right_index, _gcv_zero)
            right_gcc = gcc_store.get(right_index, _gcc_zero)

        if op == "add":
            lower_values[:, :, factor_index] = left_lower + right_lower
            upper_values[:, :, factor_index] = left_upper + right_upper
            x_values[:, :, factor_index] = left_x + right_x
            cv_values[:, :, factor_index] = left_cv + right_cv
            cc_values[:, :, factor_index] = left_cc + right_cc
            if need_gcv:
                gcv_store[factor_index] = left_gcv + right_gcv
            if need_gcc:
                gcc_store[factor_index] = left_gcc + right_gcc
            continue

        if op == "sub":
            lower_values[:, :, factor_index] = left_lower - right_upper
            upper_values[:, :, factor_index] = left_upper - right_lower
            x_values[:, :, factor_index] = left_x - right_x
            cv_values[:, :, factor_index] = left_cv - right_cc
            cc_values[:, :, factor_index] = left_cc - right_cv
            if need_gcv:
                gcv_store[factor_index] = left_gcv - right_gcc
            if need_gcc:
                gcc_store[factor_index] = left_gcc - right_gcv
            continue

        if op == "neg":
            lower_values[:, :, factor_index] = -left_upper
            upper_values[:, :, factor_index] = -left_lower
            x_values[:, :, factor_index] = -left_x
            cv_values[:, :, factor_index] = -left_cc
            cc_values[:, :, factor_index] = -left_cv
            if need_gcv:
                gcv_store[factor_index] = -left_gcc
            if need_gcc:
                gcc_store[factor_index] = -left_gcv
            continue

        if op == "entropy_mul":
            # Tight McCormick envelope for the convex entropy product x*log(x).
            # left_index points to the input variable x; the log(x) factor is
            # not used directly — we compute everything from x's bounds.
            src_lower = lower_values[:, :, left_index]
            src_upper = upper_values[:, :, left_index]
            src_x = x_values[:, :, left_index]
            src_gcv = gcv_store.get(left_index, _gcv_zero)
            src_gcc = gcc_store.get(left_index, _gcc_zero)

            # Tight interval bounds via _entropy_piecewise_bounds logic.
            _eps = 1e-15
            _eps_t = torch.full_like(src_lower, _eps)
            _one_over_e = torch.full_like(src_lower, 1.0 / math.e)
            _neg_one_over_e = torch.full_like(src_lower, -1.0 / math.e)
            _zeros = torch.zeros_like(src_lower)

            has_active = src_upper > _eps_t
            act_lo = torch.maximum(src_lower, _eps_t)
            act_hi = torch.where(has_active, src_upper, _eps_t)
            f_lo = act_lo * torch.log(act_lo)
            f_hi = act_hi * torch.log(act_hi)
            act_min = torch.minimum(f_lo, f_hi)
            act_max = torch.maximum(f_lo, f_hi)
            hits_min = has_active & (act_lo <= _one_over_e) & (act_hi >= _one_over_e)
            act_min = torch.where(hits_min, _neg_one_over_e, act_min)
            inc_zero = src_lower <= _eps_t
            lo = torch.where(has_active, torch.minimum(act_min, torch.where(inc_zero, _zeros, act_min)), _zeros)
            hi = torch.where(has_active, torch.maximum(act_max, torch.where(inc_zero, _zeros, act_max)), _zeros)

            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi

            # x*log(x) is CONVEX on (0, inf): cv = f(x_anchor), cc = secant.
            safe = src_lower > _eps_t
            safe_anchor = torch.clamp(src_x, min=_eps)
            f0 = safe_anchor * torch.log(safe_anchor)
            fp0 = torch.log(safe_anchor) + 1.0
            safe_lo_c = torch.clamp(src_lower, min=_eps)
            safe_hi_c = torch.clamp(src_upper, min=_eps)
            f_lo_c = safe_lo_c * torch.log(safe_lo_c)
            f_hi_c = safe_hi_c * torch.log(safe_hi_c)
            denom = src_upper - src_lower
            m = torch.where(denom == 0, fp0, (f_hi_c - f_lo_c) / denom)
            base_cc = f_lo_c + m * (src_x - src_lower)

            cv_values[:, :, factor_index] = torch.where(safe, f0, lo)
            cc_values[:, :, factor_index] = torch.where(safe, base_cc, hi)
            x_values[:, :, factor_index] = torch.where(safe, f0, _zeros)

            if need_gcv:
                gcv_store[factor_index] = torch.where(
                    safe.unsqueeze(-1),
                    fp0.unsqueeze(-1) * src_gcv,
                    torch.zeros_like(src_gcv),
                )
            if need_gcc:
                gcc_store[factor_index] = torch.where(
                    safe.unsqueeze(-1),
                    m.unsqueeze(-1) * src_gcc,
                    torch.zeros_like(src_gcc),
                )
            continue

        if op == "mul":
            # IEEE 754: 0 * ±inf = NaN, but in interval arithmetic the correct
            # result is 0 (a zero bound dominates).  Replace those NaNs with 0
            # before taking the interval min/max and before the McCormick secant
            # formula, which can also produce inf-inf = NaN.
            _z = torch.zeros_like(left_lower)
            ll = torch.where(torch.isnan(left_lower * right_lower), _z, left_lower * right_lower)
            lu = torch.where(torch.isnan(left_lower * right_upper), _z, left_lower * right_upper)
            ul = torch.where(torch.isnan(left_upper * right_lower), _z, left_upper * right_lower)
            uu = torch.where(torch.isnan(left_upper * right_upper), _z, left_upper * right_upper)
            lower_values[:, :, factor_index] = torch.min(
                torch.stack((ll, lu, ul, uu), dim=0),
                dim=0,
            ).values
            upper_values[:, :, factor_index] = torch.max(
                torch.stack((ll, lu, ul, uu), dim=0),
                dim=0,
            ).values

            u1 = left_lower * right_x + right_lower * left_x - ll
            u2 = left_upper * right_x + right_upper * left_x - uu
            o1 = left_upper * right_x + right_lower * left_x - ul
            o2 = left_lower * right_x + right_upper * left_x - lu

            # Guard: inf-inf can still arise when x_values are infinite.
            # Fall back to the interval bound (a valid but loose estimator).
            iv_lo = lower_values[:, :, factor_index]
            iv_hi = upper_values[:, :, factor_index]
            use_u1 = u1 >= u2
            use_o1 = o1 <= o2
            cv_raw = torch.where(use_u1, u1, u2)
            cc_raw = torch.where(use_o1, o1, o2)
            cv_values[:, :, factor_index] = torch.where(torch.isnan(cv_raw), iv_lo, cv_raw)
            cc_values[:, :, factor_index] = torch.where(torch.isnan(cc_raw), iv_hi, cc_raw)
            if need_gcv:
                gcv_store[factor_index] = torch.where(
                    use_u1.unsqueeze(-1),
                    right_lower.unsqueeze(-1) * left_gcv + left_lower.unsqueeze(-1) * right_gcv,
                    right_upper.unsqueeze(-1) * left_gcv + left_upper.unsqueeze(-1) * right_gcv,
                )
            if need_gcc:
                gcc_store[factor_index] = torch.where(
                    use_o1.unsqueeze(-1),
                    right_lower.unsqueeze(-1) * left_gcc + left_upper.unsqueeze(-1) * right_gcc,
                    right_upper.unsqueeze(-1) * left_gcc + left_lower.unsqueeze(-1) * right_gcc,
                )
            x_values[:, :, factor_index] = left_x * right_x
            continue

        if op in {"lt", "gt", "le", "ge"}:
            if op == "lt":
                lo = (left_upper < right_lower).to(lower.dtype)
                hi = (left_lower < right_upper).to(lower.dtype)
                x_val = (left_x < right_x).to(lower.dtype)
            elif op == "gt":
                lo = (left_lower > right_upper).to(lower.dtype)
                hi = (left_upper > right_lower).to(lower.dtype)
                x_val = (left_x > right_x).to(lower.dtype)
            elif op == "le":
                lo = (left_upper <= right_lower).to(lower.dtype)
                hi = (left_lower <= right_upper).to(lower.dtype)
                x_val = (left_x <= right_x).to(lower.dtype)
            else:
                lo = (left_lower >= right_upper).to(lower.dtype)
                hi = (left_upper >= right_lower).to(lower.dtype)
                x_val = (left_x >= right_x).to(lower.dtype)

            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi
            x_values[:, :, factor_index] = x_val
            cv_values[:, :, factor_index] = lo
            cc_values[:, :, factor_index] = hi
            # gradient is always zero for comparison ops — no store needed
            continue

        if op == "logical_and":
            lo = torch.logical_and(left_lower.bool(), right_lower.bool()).to(lower.dtype)
            hi = torch.logical_and(left_upper.bool(), right_upper.bool()).to(lower.dtype)
            x_val = torch.logical_and(left_x.bool(), right_x.bool()).to(lower.dtype)
            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi
            x_values[:, :, factor_index] = x_val
            cv_values[:, :, factor_index] = lo
            cc_values[:, :, factor_index] = hi
            # gradient is always zero — no store needed
            continue

        if op == "where":
            false_index = int(aux_value)
            cond_lower = left_lower.bool()
            cond_upper = left_upper.bool()
            cond_x = left_x.bool()
            true_lower = right_lower
            true_upper = right_upper
            true_x = right_x
            true_cv = right_cv
            true_cc = right_cc
            true_gcv = gcv_store.get(right_index, _gcv_zero)
            true_gcc = gcc_store.get(right_index, _gcc_zero)
            false_lower = lower_values[:, :, false_index]
            false_upper = upper_values[:, :, false_index]
            false_x = x_values[:, :, false_index]
            false_cv = cv_values[:, :, false_index]
            false_cc = cc_values[:, :, false_index]
            false_gcv = gcv_store.get(false_index, _gcv_zero)
            false_gcc = gcc_store.get(false_index, _gcc_zero)

            definitely_true = cond_lower
            definitely_false = ~cond_upper
            uncertain = ~(definitely_true | definitely_false)
            lo_branch = torch.minimum(true_lower, false_lower)
            hi_branch = torch.maximum(true_upper, false_upper)
            zeros = torch.zeros_like(true_gcv)

            lower_values[:, :, factor_index] = torch.where(
                definitely_true,
                true_lower,
                torch.where(definitely_false, false_lower, lo_branch),
            )
            upper_values[:, :, factor_index] = torch.where(
                definitely_true,
                true_upper,
                torch.where(definitely_false, false_upper, hi_branch),
            )
            x_values[:, :, factor_index] = torch.where(cond_x, true_x, false_x)
            cv_values[:, :, factor_index] = torch.where(
                definitely_true,
                true_cv,
                torch.where(definitely_false, false_cv, lo_branch),
            )
            cc_values[:, :, factor_index] = torch.where(
                definitely_true,
                true_cc,
                torch.where(definitely_false, false_cc, hi_branch),
            )
            if need_gcv:
                gcv_val = torch.where(
                    definitely_true.unsqueeze(-1),
                    true_gcv,
                    torch.where(
                        definitely_false.unsqueeze(-1),
                        false_gcv,
                        zeros,
                    ),
                )
                gcv_store[factor_index] = gcv_val
            if need_gcc:
                gcc_val = torch.where(
                    definitely_true.unsqueeze(-1),
                    true_gcc,
                    torch.where(
                        definitely_false.unsqueeze(-1),
                        false_gcc,
                        zeros,
                    ),
                )
                gcc_store[factor_index] = gcc_val
            continue

        if op == "reciprocal":
            lo, hi = _reciprocal_bounds(left_lower, left_upper)
            spans_zero = (left_lower <= 0) & (left_upper >= 0)
            safe_x = _clamp_away_from_zero(left_x)
            f0 = 1.0 / safe_x
            fp0 = -1.0 / (safe_x * safe_x)
            safe_lo = torch.where(spans_zero, ones, left_lower)
            safe_hi = torch.where(spans_zero, ones, left_upper)
            f_lo = 1.0 / safe_lo
            f_hi = 1.0 / safe_hi
            denom = left_upper - left_lower
            slope = torch.where(denom == 0, fp0, (f_hi - f_lo) / denom)

            positive = left_lower > 0
            unsafe = spans_zero
            base_cv = torch.where(positive, f0, f_lo + slope * (left_x - left_lower))
            base_cc = torch.where(positive, f_lo + slope * (left_x - left_lower), f0)
            zeros = torch.zeros_like(left_gcv)

            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi
            x_values[:, :, factor_index] = f0
            cv_values[:, :, factor_index] = torch.where(unsafe, lo, base_cv)
            cc_values[:, :, factor_index] = torch.where(unsafe, hi, base_cc)
            if need_gcv:
                base_gcv = torch.where(
                    positive.unsqueeze(-1),
                    fp0.unsqueeze(-1) * left_gcv,
                    slope.unsqueeze(-1) * left_gcv,
                )
                gcv_store[factor_index] = torch.where(unsafe.unsqueeze(-1), zeros, base_gcv)
            if need_gcc:
                base_gcc = torch.where(
                    positive.unsqueeze(-1),
                    slope.unsqueeze(-1) * left_gcc,
                    fp0.unsqueeze(-1) * left_gcc,
                )
                gcc_store[factor_index] = torch.where(unsafe.unsqueeze(-1), zeros, base_gcc)
            continue

        if op == "exp":
            lo = torch.exp(left_lower)
            hi = torch.exp(left_upper)
            f0 = torch.exp(left_x)
            denom = left_upper - left_lower
            slope = torch.where(denom == 0, f0, (hi - lo) / denom)

            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi
            x_values[:, :, factor_index] = f0
            cv_values[:, :, factor_index] = f0
            cc_values[:, :, factor_index] = lo + slope * (left_x - left_lower)
            if need_gcv:
                gcv_store[factor_index] = f0.unsqueeze(-1) * left_gcv
            if need_gcc:
                gcc_store[factor_index] = slope.unsqueeze(-1) * left_gcc
            continue

        if op == "log":
            eps = 1e-20
            eps_t = torch.full_like(left_lower, eps)
            log_eps = torch.log(eps_t)

            safe = left_lower > eps_t
            all_bad = left_upper <= eps_t
            crosses = (~safe) & (~all_bad)
            safe_lo = torch.where(safe, left_lower, ones)
            safe_hi = torch.where(safe | crosses, left_upper, eps_t)
            lo = torch.where(safe, torch.log(safe_lo), log_eps)
            hi = torch.where(all_bad, log_eps, torch.log(safe_hi))

            safe_x = torch.clamp(left_x, min=eps)
            f0 = torch.log(safe_x)
            fp0 = 1.0 / safe_x
            f_lo = torch.log(safe_lo)
            f_hi = torch.log(safe_hi)
            denom = left_upper - left_lower
            slope = torch.where(denom == 0, fp0, (f_hi - f_lo) / denom)
            unsafe = left_lower <= eps_t
            zeros = torch.zeros_like(left_gcv)

            lower_values[:, :, factor_index] = lo
            upper_values[:, :, factor_index] = hi
            x_values[:, :, factor_index] = f0
            cv_values[:, :, factor_index] = torch.where(
                unsafe,
                lo,
                f_lo + slope * (left_x - left_lower),
            )
            cc_values[:, :, factor_index] = torch.where(unsafe, hi, f0)
            if need_gcv:
                gcv_store[factor_index] = torch.where(
                    unsafe.unsqueeze(-1),
                    zeros,
                    slope.unsqueeze(-1) * left_gcv,
                )
            if need_gcc:
                gcc_store[factor_index] = torch.where(
                    unsafe.unsqueeze(-1),
                    zeros,
                    fp0.unsqueeze(-1) * left_gcc,
                )
            continue

        if op == "int_pow":
            exponent = int(aux_value)
            if exponent < 1:
                raise ValueError(f"int_pow expects a positive exponent, got {exponent}.")

            lo_end = torch.pow(left_lower, exponent)
            hi_end = torch.pow(left_upper, exponent)
            x_val = torch.pow(left_x, exponent)
            zeros = torch.zeros_like(left_gcv)

            if exponent % 2 == 0:
                lower_out = torch.where(
                    (left_lower <= 0) & (left_upper >= 0),
                    torch.zeros_like(left_lower),
                    torch.minimum(lo_end, hi_end),
                )
                upper_out = torch.maximum(lo_end.abs(), hi_end.abs())
                deriv_lo = exponent * torch.pow(left_lower, exponent - 1)
                deriv_hi = exponent * torch.pow(left_upper, exponent - 1)
                tang_lo = lo_end + deriv_lo * (left_x - left_lower)
                tang_hi = hi_end + deriv_hi * (left_x - left_upper)
                use_hi = tang_hi > tang_lo
                secant_slope = torch.where(
                    left_upper == left_lower,
                    exponent * torch.pow(left_x, exponent - 1),
                    (hi_end - lo_end) / (left_upper - left_lower),
                )

                lower_values[:, :, factor_index] = lower_out
                upper_values[:, :, factor_index] = upper_out
                x_values[:, :, factor_index] = x_val
                cv_values[:, :, factor_index] = torch.where(use_hi, tang_hi, tang_lo)
                cc_values[:, :, factor_index] = lo_end + secant_slope * (left_x - left_lower)
                if need_gcv:
                    gcv_store[factor_index] = torch.where(
                        use_hi.unsqueeze(-1),
                        deriv_hi.unsqueeze(-1) * left_gcv,
                        deriv_lo.unsqueeze(-1) * left_gcv,
                    )
                if need_gcc:
                    gcc_store[factor_index] = secant_slope.unsqueeze(-1) * left_gcc
                continue

            positive = left_lower >= 0
            negative = left_upper <= 0
            deriv_lo = exponent * torch.pow(left_lower, exponent - 1)
            deriv_hi = exponent * torch.pow(left_upper, exponent - 1)
            tang_lo = lo_end + deriv_lo * (left_x - left_lower)
            tang_hi = hi_end + deriv_hi * (left_x - left_upper)
            use_hi = tang_hi > tang_lo
            secant_slope = torch.where(
                left_upper == left_lower,
                exponent * torch.pow(left_x, exponent - 1),
                (hi_end - lo_end) / (left_upper - left_lower),
            )
            secant = lo_end + secant_slope * (left_x - left_lower)

            lower_values[:, :, factor_index] = torch.minimum(lo_end, hi_end)
            upper_values[:, :, factor_index] = torch.maximum(lo_end, hi_end)
            x_values[:, :, factor_index] = x_val
            cv_values[:, :, factor_index] = torch.where(
                positive,
                torch.where(use_hi, tang_hi, tang_lo),
                torch.where(negative, secant, lower_values[:, :, factor_index]),
            )
            cc_values[:, :, factor_index] = torch.where(
                positive,
                secant,
                torch.where(
                    negative,
                    torch.where(use_hi, tang_hi, tang_lo),
                    upper_values[:, :, factor_index],
                ),
            )
            if need_gcv:
                gcv_store[factor_index] = torch.where(
                    positive.unsqueeze(-1),
                    torch.where(
                        use_hi.unsqueeze(-1),
                        deriv_hi.unsqueeze(-1) * left_gcv,
                        deriv_lo.unsqueeze(-1) * left_gcv,
                    ),
                    torch.where(
                        negative.unsqueeze(-1),
                        secant_slope.unsqueeze(-1) * left_gcv,
                        zeros,
                    ),
                )
            if need_gcc:
                gcc_store[factor_index] = torch.where(
                    positive.unsqueeze(-1),
                    secant_slope.unsqueeze(-1) * left_gcc,
                    torch.where(
                        negative.unsqueeze(-1),
                        torch.where(
                            use_hi.unsqueeze(-1),
                            deriv_hi.unsqueeze(-1) * left_gcc,
                            deriv_lo.unsqueeze(-1) * left_gcc,
                        ),
                        zeros,
                    ),
                )
            continue

        raise NotImplementedError(f"Unsupported compiled McCormick op {op!r}.")

    return (
        lower_values,
        upper_values,
        x_values,
        cv_values,
        cc_values,
        gcv_store.get(program.output_index, _gcv_zero),
    )


def _collapse_integer_cut_terms(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    continuous_indices: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimize affine integer terms into the intercept, leaving continuous cuts."""
    dim = cut_a.shape[-1]
    continuous = tuple(int(index) for index in continuous_indices)
    integer = tuple(i for i in range(dim) if i not in set(continuous))

    if len(integer) == 0:
        return cut_a[..., continuous], cut_b
    if len(continuous) == 0:
        continuous_cut = cut_a[..., :0]
    else:
        continuous_cut = cut_a[..., continuous]

    integer_cut = cut_a[..., integer]
    integer_lower = lower[:, integer].unsqueeze(1)
    integer_upper = upper[:, integer].unsqueeze(1)
    minimizing_integer_point = torch.where(
        integer_cut >= 0,
        integer_lower,
        integer_upper,
    )
    collapsed_intercept = cut_b + (integer_cut * minimizing_integer_point).sum(dim=-1)
    return continuous_cut, collapsed_intercept


def evaluate_compiled_mccormick_cuts(
    program: CompiledMcCormickProgram,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    anchor: torch.Tensor | None = None,
) -> McCormickCutBundle:
    """Evaluate one compiled objective and emit batched affine underestimators."""
    anchor_tensor = _canonicalize_anchor_tensor(anchor, lower=lower, upper=upper)
    (
        lower_values,
        _upper_values,
        _x_values,
        cv_values,
        _cc_values,
        full_cut_a,
    ) = _evaluate_compiled_forward(program, lower, upper, anchor_tensor)

    output_index = program.output_index
    full_cut_b = cv_values[:, :, output_index] - (
        full_cut_a * anchor_tensor
    ).sum(dim=-1)
    cut_a, cut_b = _collapse_integer_cut_terms(
        full_cut_a,
        full_cut_b,
        lower,
        upper,
        continuous_indices=program.continuous_indices,
    )

    continuous_indices = tuple(int(index) for index in program.continuous_indices)
    candidate_lower = _affine_lower_bound_batch(cut_a, cut_b, lower, upper, continuous_indices)

    interval_lower = lower_values[:, 0, output_index]
    return McCormickCutBundle(
        cut_a=cut_a,
        cut_b=cut_b,
        candidate_lower=candidate_lower,
        interval_lower=interval_lower,
        anchor=anchor_tensor,
    )


def _affine_lower_bound_batch(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    continuous_indices: tuple[int, ...],
) -> torch.Tensor:
    """Compute affine lower bound over a box for compiled McCormick cuts."""
    if len(continuous_indices) == 0:
        return cut_b
    lo = lower[:, continuous_indices].unsqueeze(1)   # (B, 1, k)
    hi = upper[:, continuous_indices].unsqueeze(1)   # (B, 1, k)
    # Pick the minimising corner of the affine map over the box
    minimising = torch.where(cut_a >= 0, lo, hi)
    return cut_b + (cut_a * minimising).sum(dim=-1)


# torch.compile is intentionally not applied here — it requires a working
# Triton installation on CUDA and provides only marginal gain on this
# small kernel relative to the McCormick forward pass.  The plain function
# is correct and portable across CPU and GPU.
