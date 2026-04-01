import torch

import math


from typing import Any, Dict, Callable,Tuple

_TORCH_DISPATCH: Dict[Callable[..., Any], Callable[..., Any]] = {}

def implements(torch_func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register an IntervalTensor implementation for a torch function."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _TORCH_DISPATCH[torch_func] = fn
        return fn

    return decorator


class IntervalBool:
    """Boolean interval carrying definite and possible truth values."""

    def __init__(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        *,
        piecewise_mask: torch.Tensor | bool | None = None,
    ):
        if not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor):
            raise TypeError("Lower and upper boolean bounds must be PyTorch Tensors.")
        if lower.shape != upper.shape:
            raise ValueError("Lower and upper boolean bounds must have the same shape.")

        lower = lower.to(dtype=torch.bool)
        upper = upper.to(dtype=torch.bool)
        if torch.any(lower & ~upper):
            raise ValueError("Boolean lower bounds cannot be true where upper bounds are false.")

        self.lower = lower
        self.upper = upper
        if piecewise_mask is None:
            self.piecewise_mask = torch.zeros_like(lower, dtype=torch.bool)
        elif isinstance(piecewise_mask, torch.Tensor):
            pm = piecewise_mask.to(device=lower.device, dtype=torch.bool)
            if pm.shape != lower.shape:
                raise ValueError("piecewise_mask must have same shape as boolean bounds.")
            self.piecewise_mask = pm
        else:
            self.piecewise_mask = torch.full_like(
                lower, bool(piecewise_mask), dtype=torch.bool
            )

    def __repr__(self) -> str:
        return f"IntervalBool(lower={self.lower}, upper={self.upper})"

    def __bool__(self):
        raise TypeError(
            "IntervalBool truth value is ambiguous; inspect lower/upper or use torch.where."
        )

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

        if not any(issubclass(t, cls) for t in types):
            return NotImplemented
        if "out" in kwargs and kwargs["out"] is not None:
            return NotImplemented

        impl = _TORCH_DISPATCH.get(func)
        if impl is None:
            return NotImplemented
        return impl(*args, **kwargs)

    def logical_and(self, other) -> "IntervalBool":
        other_lo, other_hi = _condition_bounds(other, self.lower)
        other_mask = (
            other.piecewise_mask
            if isinstance(other, IntervalBool)
            else torch.zeros_like(self.piecewise_mask)
        )
        return IntervalBool(
            torch.logical_and(self.lower, other_lo),
            torch.logical_and(self.upper, other_hi),
            piecewise_mask=self.piecewise_mask | other_mask,
        )

class IntervalTensor:
    """Interval-valued tensor with outward-rounded arithmetic.

    In interval arithmetic, each operation must return bounds that *contain* the
    mathematically exact (real) result.

    PyTorch floating-point ops are rounded-to-nearest, so naive formulas can
    produce bounds that accidentally exclude the true result. This class uses
    `torch.nextafter` to implement *outward rounding*:

      - lower bounds are nudged toward -inf (round-down surrogate)
      - upper bounds are nudged toward +inf (round-up surrogate)

    Notes
    -----
    * All bounds are stored as float64 for tighter ulp spacing.
    * This is a conservative approach. True directed rounding modes are not
      generally exposed per-op in PyTorch, so `nextafter` is a practical proxy.
    """

    def __init__(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        *,
        piecewise_mask: torch.Tensor | bool | None = None,
        entropy_source: "IntervalTensor | None" = None,
    ):
        if not isinstance(lower, torch.Tensor) or not isinstance(upper, torch.Tensor):
            raise TypeError("Lower and upper bounds must be PyTorch Tensors.")
        if lower.shape != upper.shape:
            raise ValueError("Lower and upper bound tensors must have the same shape.")

        # Store in float64 to reduce rounding error and ensure nextafter exists.
        if lower.dtype != torch.float64:
            lower = lower.to(dtype=torch.float64)
        if upper.dtype != torch.float64:
            upper = upper.to(dtype=torch.float64)

        if torch.any(lower > upper):
            raise ValueError("Lower bounds must be <= upper bounds.")

        self.lower = lower
        self.upper = upper
        if piecewise_mask is None:
            self.piecewise_mask = torch.zeros_like(lower, dtype=torch.bool)
        elif isinstance(piecewise_mask, torch.Tensor):
            pm = piecewise_mask.to(device=lower.device, dtype=torch.bool)

            if pm.shape != lower.shape:
                raise ValueError("piecewise_mask must have same shape as bounds.")
            self.piecewise_mask = pm
        else:
            self.piecewise_mask = torch.full_like(
                lower, bool(piecewise_mask), dtype=torch.bool
            )
        self.entropy_source = entropy_source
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

        if not any(issubclass(t, cls) for t in types):
            return NotImplemented

        # Refuse `out=` for now to avoid view/in-place aliasing surprises.
        if "out" in kwargs and kwargs["out"] is not None:
            return NotImplemented

        impl = _TORCH_DISPATCH.get(func)
        if impl is None:
            return NotImplemented
        return impl(*args, **kwargs)
    
    @classmethod
    def from_packed(cls, packed: torch.Tensor, *, dim: int = -1) -> "IntervalTensor":
        """Create an IntervalTensor from a packed tensor.

        Parameters
        ----------
        packed:
            Tensor containing both bounds.
        dim:
            Which dimension indexes bounds (must have size 2). Default -1.

        Returns
        -------
        IntervalTensor
            New interval with the bounds dimension removed.
        """
        if not isinstance(packed, torch.Tensor):
            raise TypeError("packed must be a torch.Tensor")
        if packed.ndim == 0:
            raise ValueError("packed must have at least 1 dimension")

        dim = dim if dim >= 0 else packed.ndim + dim
        if dim < 0 or dim >= packed.ndim:
            raise ValueError("dim out of range")
        if packed.shape[dim] != 2:
            raise ValueError(f"packed.shape[{dim}] must be 2 (got {packed.shape[dim]})")

        p = torch.movedim(packed, dim, -1)
        lo = p[..., 0].contiguous()
        hi = p[..., 1].contiguous()
        return cls(lo, hi)

    def packed(self, *, dim: int = -1) -> torch.Tensor:
        """Return a packed tensor containing both bounds (copies data)."""
        return torch.stack([self.lower, self.upper], dim=dim)
    # -------------------------
    # Outward rounding helpers
    # -------------------------
    
    @staticmethod
    def _down(x: torch.Tensor) -> torch.Tensor:
        """One-ulp step toward -inf (proxy for round-down)."""
        return torch.nextafter(x, torch.full_like(x, float("-inf")))

    @staticmethod
    def _up(x: torch.Tensor) -> torch.Tensor:
        """One-ulp step toward +inf (proxy for round-up)."""
        return torch.nextafter(x, torch.full_like(x, float("inf")))

    @classmethod
    def _inflate(
        cls, lower: torch.Tensor, upper: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Outward-round both bounds.

        Kept for readability in simple ops (add/sub). Prefer `_down/_up` when you
        need to outward-round *candidates* before a min/max reduction.
        """
        return cls._down(lower), cls._up(upper)

    @staticmethod
    def _as_tensor_like(x, like: torch.Tensor) -> torch.Tensor:
        """Convert Python number / tensor to a tensor on the same device/dtype as `like`."""
        if isinstance(x, torch.Tensor):
            return x.to(dtype=like.dtype, device=like.device)
        return torch.tensor(x, dtype=like.dtype, device=like.device)

    @staticmethod
    def _nan_to_infs(x: torch.Tensor, for_lower: bool) -> torch.Tensor:
        """Replace NaNs with signed infinities to keep results conservative.

        NaNs can appear from indeterminate forms like 0 * inf when the inputs
        already contain infinities (e.g., via reciprocal intervals).
        """

        if not torch.isnan(x).any():
            return x
        inf = float("-inf") if for_lower else float("inf")
        return torch.where(torch.isnan(x), torch.full_like(x, inf), x)

    def _merge_piecewise_mask(self, other: Any = None) -> torch.Tensor:
        pm = self.piecewise_mask
        if isinstance(other, IntervalTensor):
            pm = pm | other.piecewise_mask
        return pm

    # -------------------------
    # Core interval operations
    # -------------------------
    @classmethod
    def _reciprocal_interval(
        cls, lower: torch.Tensor, upper: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute an outward-rounded reciprocal interval for [lower, upper].

        If the interval strictly spans 0 (lower < 0 < upper) the true reciprocal
        is not a single interval (it's a union), so we conservatively return
        [-inf, +inf]. If the interval touches 0 on one side, we return a one-sided
        unbounded interval (more precise than [-inf, inf]).
        """
        # Shape/dtype/device are inherited from inputs.
        neg_inf = torch.full_like(lower, float("-inf"))
        pos_inf = torch.full_like(upper, float("inf"))

        # Cases:
        # 1) strictly spans zero: lower < 0 < upper  -> [-inf, +inf]
        spans_zero = (lower < 0) & (upper > 0)
        # 2) touches zero on left: lower == 0 < upper -> [1/upper, +inf]
        touches_left = (lower == 0) & (upper > 0)
        # 3) touches zero on right: lower < 0 == upper -> [-inf, 1/lower]
        touches_right = (lower < 0) & (upper == 0)
        # 4) exactly zero: lower == 0 == upper -> [-inf, +inf]
        exactly_zero = (lower == 0) & (upper == 0)
        # 5) no zero in interval (safe reciprocal)
        safe = ~(spans_zero | touches_left | touches_right | exactly_zero)

        safe_lower = torch.where(safe, lower, torch.ones_like(lower))
        safe_upper = torch.where(safe, upper, torch.ones_like(upper))
        rl = torch.reciprocal(safe_lower)
        ru = torch.reciprocal(safe_upper)
        safe_lo = cls._down(torch.minimum(rl, ru))
        safe_hi = cls._up(torch.maximum(rl, ru))

        left_upper = torch.where(touches_left, upper, torch.ones_like(upper))
        left_lo = cls._down(torch.reciprocal(left_upper))

        right_lower = torch.where(touches_right, lower, -torch.ones_like(lower))
        right_hi = cls._up(torch.reciprocal(right_lower))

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

    def __repr__(self) -> str:
        return f"IntervalTensor(lower={self.lower}, upper={self.upper})"

    # -------------------------
    # Arithmetic dunder methods
    # -------------------------
    def __add__(self, other):
        if isinstance(other, IntervalTensor):
            lo = self._down(self.lower + other.lower)
            hi = self._up(self.upper + other.upper)
            return IntervalTensor(lo, hi, piecewise_mask=self._merge_piecewise_mask(other))

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            lo = self._down(self.lower + t)
            hi = self._up(self.upper + t)
            return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)

        return NotImplemented
    def __neg__(self):
        return IntervalTensor(
            -self.upper,
            -self.lower,
            piecewise_mask=self.piecewise_mask,
        )
    def __radd__(self, other):

        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, IntervalTensor):
            lo = self._down(self.lower - other.upper)
            hi = self._up(self.upper - other.lower)
            return IntervalTensor(lo, hi, piecewise_mask=self._merge_piecewise_mask(other))

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            lo = self._down(self.lower - t)
            hi = self._up(self.upper - t)
            return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)

        return NotImplemented

    def __rsub__(self, other):

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            lo = self._down(t - self.upper)
            hi = self._up(t - self.lower)
            return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)
        return NotImplemented

    def __mul__(self, other):

        if isinstance(other, IntervalTensor):
            entropy_source = None
            if other.entropy_source is self:
                entropy_source = self
            elif self.entropy_source is other:
                entropy_source = other

            if entropy_source is not None:
                lo, hi = IntervalTensor._entropy_piecewise_bounds(
                    entropy_source.lower, entropy_source.upper
                )
                out_piecewise = self._merge_piecewise_mask(other) | torch.ones_like(
                    lo, dtype=torch.bool
                )
                return IntervalTensor(lo, hi, piecewise_mask=out_piecewise)

            ll = self.lower * other.lower
            lu = self.lower * other.upper
            ul = self.upper * other.lower
            uu = self.upper * other.upper

            # Make indeterminate forms conservative.
            ll_lo = self._nan_to_infs(self._down(ll), for_lower=True)
            lu_lo = self._nan_to_infs(self._down(lu), for_lower=True)
            ul_lo = self._nan_to_infs(self._down(ul), for_lower=True)
            uu_lo = self._nan_to_infs(self._down(uu), for_lower=True)

            ll_hi = self._nan_to_infs(self._up(ll), for_lower=False)
            lu_hi = self._nan_to_infs(self._up(lu), for_lower=False)
            ul_hi = self._nan_to_infs(self._up(ul), for_lower=False)
            uu_hi = self._nan_to_infs(self._up(uu), for_lower=False)

            cands_lo = torch.stack([ll_lo, lu_lo, ul_lo, uu_lo], dim=0)
            cands_hi = torch.stack([ll_hi, lu_hi, ul_hi, uu_hi], dim=0)
            lo = torch.min(cands_lo, dim=0).values
            hi = torch.max(cands_hi, dim=0).values

            return IntervalTensor(lo, hi, piecewise_mask=self._merge_piecewise_mask(other))

        if isinstance(other, (int, float, torch.Tensor)):

            t = self._as_tensor_like(other, self.lower)
            p1 = self.lower * t
            p2 = self.upper * t
            p1_lo = self._nan_to_infs(self._down(p1), for_lower=True)
            p2_lo = self._nan_to_infs(self._down(p2), for_lower=True)
            p1_hi = self._nan_to_infs(self._up(p1), for_lower=False)
            p2_hi = self._nan_to_infs(self._up(p2), for_lower=False)
            lo = torch.minimum(p1_lo, p2_lo)
            hi = torch.maximum(p1_hi, p2_hi)
            return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)

        return NotImplemented

    def __rmul__(self, other):
        # commutative
        return self.__mul__(other)

    def _divide_by_interval_with_zero_split(self, den: "IntervalTensor") -> "IntervalTensor":
        """
        Punctured interval division for denominators crossing zero.

        For denominator [c, d] with c < 0 < d, divide over the union:
          [c, -eps] U [eps, d]
        then take the hull of both branch results. This excludes zero while
        allowing arbitrarily small |denominator| at machine scale.
        """

        lo_den = den.lower
        hi_den = den.upper

        crosses_zero = (lo_den < 0) & (hi_den > 0)
        if not torch.any(crosses_zero):
            rlo, rhi = self._reciprocal_interval(lo_den, hi_den)
            return self * IntervalTensor(
                rlo, rhi, piecewise_mask=self._merge_piecewise_mask(den)
            )

        # Baseline reciprocal for non-crossing entries and pathological tiny crossings.
        rlo_std, rhi_std = self._reciprocal_interval(lo_den, hi_den)
        std = self * IntervalTensor(
            rlo_std, rhi_std, piecewise_mask=self._merge_piecewise_mask(den)
        )
        out_lo = std.lower.clone()
        out_hi = std.upper.clone()

        one = torch.ones_like(lo_den)
        #scale = torch.maximum(torch.maximum(torch.abs(lo_den), torch.abs(hi_den)), one)
        eps = 1e-24

        neg_hi = -eps
        pos_lo = eps

        neg_valid = lo_den <= neg_hi
        pos_valid = pos_lo <= hi_den

        # Negative branch: denominator in [c, -eps]
        n_lo = torch.where(neg_valid, lo_den, -one)
        n_hi = torch.where(neg_valid, neg_hi, -one)
        rlo_n, rhi_n = self._reciprocal_interval(n_lo, n_hi)
        neg_div = self * IntervalTensor(
            rlo_n, rhi_n, piecewise_mask=self._merge_piecewise_mask(den)
        )

        # Positive branch: denominator in [eps, d]
        p_lo = torch.where(pos_valid, pos_lo, one)
        p_hi = torch.where(pos_valid, hi_den, one)
        rlo_p, rhi_p = self._reciprocal_interval(p_lo, p_hi)
        pos_div = self * IntervalTensor(
            rlo_p, rhi_p, piecewise_mask=self._merge_piecewise_mask(den)
        )

        both = crosses_zero & neg_valid & pos_valid
        out_lo = torch.where(both, torch.minimum(neg_div.lower, pos_div.lower), out_lo)
        out_hi = torch.where(both, torch.maximum(neg_div.upper, pos_div.upper), out_hi)

        only_neg = crosses_zero & neg_valid & (~pos_valid)
        out_lo = torch.where(only_neg, neg_div.lower, out_lo)
        out_hi = torch.where(only_neg, neg_div.upper, out_hi)

        only_pos = crosses_zero & (~neg_valid) & pos_valid
        out_lo = torch.where(only_pos, pos_div.lower, out_lo)
        out_hi = torch.where(only_pos, pos_div.upper, out_hi)

        return IntervalTensor(out_lo, out_hi, piecewise_mask=self._merge_piecewise_mask(den))

    def __truediv__(self, other):

        if isinstance(other, IntervalTensor):
            split_mask = (other.lower < 0) & (other.upper > 0)
            if torch.any(split_mask):
                return self._divide_by_interval_with_zero_split(other)
            rlo, rhi = self._reciprocal_interval(other.lower, other.upper)
            return self * IntervalTensor(
                rlo,
                rhi,
                piecewise_mask=self._merge_piecewise_mask(other),
            )

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            if t.shape != self.lower.shape:
                t = torch.broadcast_to(t, self.lower.shape)
            rlo, rhi = self._reciprocal_interval(t, t)
            return self * IntervalTensor(rlo, rhi, piecewise_mask=self.piecewise_mask)
        return NotImplemented
    def __floordiv__(self,other):

        if isinstance(other, IntervalTensor):
            return torch.floor(self / other)

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            if t.shape != self.lower.shape:
                t = torch.broadcast_to(t, self.lower.shape)
            rlo, rhi = self._reciprocal_interval(t, t)
            return torch.floor(self * IntervalTensor(rlo, rhi, piecewise_mask=self.piecewise_mask))
        return NotImplemented

    def __rtruediv__(self, other):

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            return IntervalTensor(t, t) / self
        return NotImplemented
    
    def __pow__(self, other):

        """
        Interval exponentiation [lower, upper] ** other for scalar exponent 'other'.

        Supports:
          - Integer exponents (positive/negative), with correct even/odd handling.
          - Non-integer exponents only when interval is entirely nonnegative (lower >= 0).

        Returns an IntervalTensor with tensor bounds.
        """

        if isinstance(other, IntervalTensor):
            return NotImplemented

        lo = self.lower
        hi = self.upper

        def _round_out_bounds(
            lo_b: torch.Tensor, hi_b: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Outward-round finite bounds and keep infinities conservative."""
            lo_r = torch.where(torch.isfinite(lo_b), self._down(lo_b), lo_b)
            hi_r = torch.where(torch.isfinite(hi_b), self._up(hi_b), hi_b)
            lo_r = self._nan_to_infs(lo_r, for_lower=True)
            hi_r = self._nan_to_infs(hi_r, for_lower=False)
            return lo_r, hi_r

        # Basic interval relations (all tensor-shaped)
        crosses_zero = (lo < 0) & (hi > 0)
        touches_left = (lo == 0) & (hi > 0)   # [0, +]
        touches_right = (lo < 0) & (hi == 0)  # [-, 0]

        # -------------------------
        # Helper: integer power k>=0
        # -------------------------
        def int_pow_nonneg(k: int):
            if k == 0:
                one = torch.ones_like(lo)
                return one, one

            # Fast endpoint powers
            lo_k = torch.pow(lo, k)
            hi_k = torch.pow(hi, k)

            if k % 2 == 1:
                # odd integer: monotone increasing on R
                return lo_k, hi_k

            all_nonneg = lo >= 0
            all_nonpos = hi <= 0

            rlo = torch.empty_like(lo)
            rhi = torch.empty_like(hi)

            # all >= 0
            rlo = torch.where(all_nonneg, lo_k, rlo)
            rhi = torch.where(all_nonneg, hi_k, rhi)

            # all <= 0
            rlo = torch.where(all_nonpos, hi_k, rlo)
            rhi = torch.where(all_nonpos, lo_k, rhi)

            # crosses 0
            max_end = torch.maximum(torch.pow(lo.abs(), k), torch.pow(hi.abs(), k))
            rlo = torch.where(crosses_zero, torch.zeros_like(lo), rlo)
            rhi = torch.where(crosses_zero, max_end, rhi)

            return rlo, rhi

        # =========================
        # Integer exponent case
        # =========================
        is_int = isinstance(other, int) or (isinstance(other, float) and float(other).is_integer())
        if is_int:
            k = int(other)

            if k >= 0:
                rlo, rhi = int_pow_nonneg(k)
                rlo, rhi = _round_out_bounds(rlo, rhi)
                return IntervalTensor(rlo, rhi, piecewise_mask=self.piecewise_mask)

            # k < 0
            kk = -k  # positive integer

            # Handle zero-touch/cross explicitly (gives infinities)
            is_odd = (kk % 2 == 1)

            neg_inf = torch.full_like(lo, float("-inf"))
            pos_inf = torch.full_like(hi, float("inf"))

            base_lo, base_hi = int_pow_nonneg(kk)
            rlo = self._down(1 / base_hi)
            rhi = self._up(1 / base_lo)

            if is_odd:
                rlo = torch.where(touches_left, self._down(torch.pow(hi, k)), rlo)
                rhi = torch.where(touches_left, pos_inf, rhi)
                rlo = torch.where(touches_right, neg_inf, rlo)
                rhi = torch.where(touches_right, self._up(torch.pow(lo, k)), rhi)
                rlo = torch.where(crosses_zero, neg_inf, rlo)
                rhi = torch.where(crosses_zero, pos_inf, rhi)
            else:
                rlo = torch.where(touches_left, self._down(torch.pow(hi, k)), rlo)
                rhi = torch.where(touches_left, pos_inf, rhi)
                rlo = torch.where(touches_right, self._down(torch.pow(lo, k)), rlo)
                rhi = torch.where(touches_right, pos_inf, rhi)
                far = torch.maximum(lo.abs(), hi.abs())
                min_val = self._down(torch.pow(far, -kk))
                rlo = torch.where(crosses_zero, min_val, rlo)
                rhi = torch.where(crosses_zero, pos_inf, rhi)

            rlo, rhi = _round_out_bounds(rlo, rhi)

            return IntervalTensor(rlo, rhi, piecewise_mask=self.piecewise_mask)

        # =========================
        # Non-integer exponent case (real power)
        # Only valid for nonnegative intervals in reals.
        # =========================
        # If interval goes negative, torch.pow will produce NaNs for real exponent.

        if torch.any(lo < 0):

            return NotImplemented

        if other >= 0:
            rlo = torch.pow(lo, other)
            rhi = torch.pow(hi, other)
            rlo, rhi = _round_out_bounds(rlo, rhi)
            return IntervalTensor(rlo, rhi, piecewise_mask=self.piecewise_mask)

        # p < 0: need to avoid zero
        # [0,hi] => [hi^p, +inf]
        # (since x^p = 1/x^{-p})
        rlo = torch.pow(hi, other)
        rhi = torch.full_like(hi, float("inf"))
        # If strictly positive, we can do tight inversion
        strictly_pos = lo > 0
        tight_lo = torch.pow(hi, other)
        tight_hi = torch.pow(lo, other)
        rlo = torch.where(strictly_pos, tight_lo, rlo)
        rhi = torch.where(strictly_pos, tight_hi, rhi)
        rlo, rhi = _round_out_bounds(rlo, rhi)
        return IntervalTensor(rlo, rhi, piecewise_mask=self.piecewise_mask)

    @staticmethod
    def _contains_shifted_period_points(lo: torch.Tensor, hi: torch.Tensor, *, shift: float, period: float) -> torch.Tensor:
        """Return mask where [lo,hi] contains a point of the form shift + k*period."""
        # For finite bounds, existence <=> ceil((lo - shift)/period) <= floor((hi - shift)/period)
        p = torch.full_like(lo, period)
        s = torch.full_like(lo, shift)
        k_min = torch.ceil((lo - s) / p)
        k_max = torch.floor((hi - s) / p)
        return k_min <= k_max
    def stack(self) -> torch.Tensor:
        raise NotImplementedError(
            "IntervalTensor.stack() is not implemented; use packed() instead."
        )
    def sin(self) -> "IntervalTensor":
        lo = self.lower
        hi = self.upper

        # Non-finite => conservative full range.
        nonfinite = (~torch.isfinite(lo)) | (~torch.isfinite(hi))

        period = 2.0 * math.pi
        full_cycle = (hi - lo) >= period

        s_lo = torch.sin(lo)
        s_hi = torch.sin(hi)
        out_lo = self._down(torch.minimum(s_lo, s_hi))
        out_hi = self._up(torch.maximum(s_lo, s_hi))

        # If interval spans an entire cycle, range is [-1, 1].
        if torch.any(full_cycle | nonfinite):
            out_lo = torch.where(full_cycle | nonfinite, torch.full_like(out_lo, -1.0), out_lo)
            out_hi = torch.where(full_cycle | nonfinite, torch.full_like(out_hi, 1.0), out_hi)

        # Otherwise check for extrema crossings.
        mask = ~(full_cycle | nonfinite)
        if torch.any(mask):
            # max at pi/2 + 2pi*k
            has_max = self._contains_shifted_period_points(lo, hi, shift=math.pi / 2.0, period=period)
            # min at 3pi/2 + 2pi*k
            has_min = self._contains_shifted_period_points(lo, hi, shift=3.0 * math.pi / 2.0, period=period)

            out_hi = torch.where(mask & has_max, torch.full_like(out_hi, 1.0), out_hi)
            out_lo = torch.where(mask & has_min, torch.full_like(out_lo, -1.0), out_lo)

        # Clamp to range to avoid nextafter overshooting.
        out_lo = torch.clamp(out_lo, min=-1.0, max=1.0)
        out_hi = torch.clamp(out_hi, min=-1.0, max=1.0)
        return IntervalTensor(
            out_lo,
            out_hi,
            piecewise_mask=self.piecewise_mask,
            entropy_source=self,
        )

    def cos(self) -> "IntervalTensor":
        lo = self.lower
        hi = self.upper

        nonfinite = (~torch.isfinite(lo)) | (~torch.isfinite(hi))

        period = 2.0 * math.pi
        full_cycle = (hi - lo) >= period

        c_lo = torch.cos(lo)
        c_hi = torch.cos(hi)
        out_lo = self._down(torch.minimum(c_lo, c_hi))
        out_hi = self._up(torch.maximum(c_lo, c_hi))

        if torch.any(full_cycle | nonfinite):
            out_lo = torch.where(full_cycle | nonfinite, torch.full_like(out_lo, -1.0), out_lo)
            out_hi = torch.where(full_cycle | nonfinite, torch.full_like(out_hi, 1.0), out_hi)

        mask = ~(full_cycle | nonfinite)
        if torch.any(mask):
            # max at 0 + 2pi*k
            has_max = self._contains_shifted_period_points(lo, hi, shift=0.0, period=period)
            # min at pi + 2pi*k
            has_min = self._contains_shifted_period_points(lo, hi, shift=math.pi, period=period)

            out_hi = torch.where(mask & has_max, torch.full_like(out_hi, 1.0), out_hi)
            out_lo = torch.where(mask & has_min, torch.full_like(out_lo, -1.0), out_lo)

        out_lo = torch.clamp(out_lo, min=-1.0, max=1.0)
        out_hi = torch.clamp(out_hi, min=-1.0, max=1.0)
        return IntervalTensor(out_lo, out_hi, piecewise_mask=self.piecewise_mask)
    def pow(self,other) -> "IntervalTensor":
        # Keep torch.pow(self, other) behavior identical to self ** other.
        return self.__pow__(other)
    def floor(self) -> "IntervalTensor":
        lo = torch.floor(self.lower)
        hi = torch.floor(self.upper)
        return IntervalTensor(lo,hi, piecewise_mask=self.piecewise_mask)
    def exp(self) -> "IntervalTensor":
        lo = self._down(torch.exp(self.lower))
        hi = self._up(torch.exp(self.upper))
        return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)

    def tanh(self) -> "IntervalTensor":
        lo = self._down(torch.tanh(self.lower))
        hi = self._up(torch.tanh(self.upper))
        return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)

    def log(self) -> "IntervalTensor":
        lo_in = self.lower
        hi_in = self.upper

        neg_inf = torch.full_like(lo_in, float("-inf"))
        pos_inf = torch.full_like(hi_in, float("inf"))

        all_nonpos = hi_in <= 0
        crosses_zero = (lo_in <= 0) & (hi_in > 0)
        safe = lo_in > 0

        safe_lo = torch.where(safe, lo_in, torch.ones_like(lo_in))
        safe_hi = torch.where(safe | crosses_zero, hi_in, torch.ones_like(hi_in))
        log_lo = self._down(torch.log(safe_lo))
        log_hi = self._up(torch.log(safe_hi))
        out_lo = torch.where(safe, log_lo, neg_inf)
        out_hi = torch.where(all_nonpos, pos_inf, log_hi)

        return IntervalTensor(
            out_lo,
            out_hi,
            piecewise_mask=self.piecewise_mask,
            entropy_source=self,
        )
    def lt(self,other) -> "IntervalBool":
        if isinstance(other, IntervalTensor):
            # Definitely true iff max(self) < min(other); possibly true iff min(self) < max(other).
            lower = self.upper < other.lower
            upper = self.lower < other.upper
            piecewise_mask = self._merge_piecewise_mask(other)
        else:
            t = self._as_tensor_like(other, self.lower)
            lower = self.upper < t
            upper = self.lower < t
            piecewise_mask = self.piecewise_mask
        return IntervalBool(lower, upper, piecewise_mask=piecewise_mask)
    def gt(self,other) -> "IntervalBool":
        if isinstance(other, IntervalTensor):
            # Definitely true iff min(self) > max(other); possibly true iff max(self) > min(other).
            lower = self.lower > other.upper
            upper = self.upper > other.lower
            piecewise_mask = self._merge_piecewise_mask(other)
        else:
            t = self._as_tensor_like(other, self.lower)
            lower = self.lower > t
            upper = self.upper > t
            piecewise_mask = self.piecewise_mask
        return IntervalBool(lower, upper, piecewise_mask=piecewise_mask)
    def where(self,condition,other) -> "IntervalTensor":
        if isinstance(other, IntervalTensor):
            other_iv = other
        else:
            t = self._as_tensor_like(other, self.lower)
            if t.ndim == 0:
                other_value = torch.full_like(self.lower, t.item())
            else:
                other_value = torch.broadcast_to(t, self.lower.shape)
            other_iv = IntervalTensor(
                other_value,
                other_value,
                piecewise_mask=self.piecewise_mask,
            )

        cond_lo, cond_hi = _condition_bounds(condition, self.lower)

        definitely_true = cond_lo
        definitely_false = ~cond_hi
        uncertain = ~(definitely_true | definitely_false)

        # For uncertain guard regions, keep the branch with the larger finite lower bound.
        # This avoids propagating -inf from inactive/illegal sub-branches in protected Piecewise terms.
        self_lo = self.lower
        other_lo = other_iv.lower
        self_lo_finite = torch.isfinite(self_lo)
        other_lo_finite = torch.isfinite(other_lo)
        pick_self = self_lo_finite & (~other_lo_finite | (self_lo >= other_lo))
        pick_other = other_lo_finite & (~self_lo_finite | (other_lo > self_lo))
        branch_lo = torch.where(pick_self, self_lo, torch.where(pick_other, other_lo, torch.maximum(self_lo, other_lo)))
        branch_hi = torch.maximum(self.upper, other_iv.upper)

        lower = torch.where(definitely_true, self.lower, torch.where(definitely_false, other_iv.lower, branch_lo))
        upper = torch.where(definitely_true, self.upper, torch.where(definitely_false, other_iv.upper, branch_hi))
        lower = torch.where(uncertain, branch_lo, lower)
        upper = torch.where(uncertain, branch_hi, upper)

        out_piecewise = self._merge_piecewise_mask(other_iv) | torch.ones_like(lower, dtype=torch.bool)
        return IntervalTensor(lower, upper, piecewise_mask=out_piecewise)
    def le(self,other) -> "IntervalBool":
        if isinstance(other, IntervalTensor):
            lower = self.upper <= other.lower
            upper = self.lower <= other.upper
            piecewise_mask = self._merge_piecewise_mask(other)
        else:
            t = self._as_tensor_like(other, self.lower)
            lower = self.upper <= t
            upper = self.lower <= t
            piecewise_mask = self.piecewise_mask
        return IntervalBool(lower, upper, piecewise_mask=piecewise_mask)
    def ge(self,other) -> "IntervalBool":

        if isinstance(other, IntervalTensor):
            lower = self.lower >= other.upper
            upper = self.upper >= other.lower
            piecewise_mask = self._merge_piecewise_mask(other)
        else:
            t = self._as_tensor_like(other, self.lower)
            lower = self.lower >= t
            upper = self.upper >= t
            piecewise_mask = self.piecewise_mask
        return IntervalBool(lower, upper, piecewise_mask=piecewise_mask)
    def log_safe(self, eps: float = 1e-15, *, finite: bool = True) -> "IntervalTensor":

        """
        Log on an interval, guaranteed no NaNs.

        Parameters
        ----------
        eps:
            Small positive threshold. Values <= eps are treated as non-positive for log safety.
        finite:
            If True, clamp invalid/crossing regions to log(eps) (finite outputs).
            If False, use -inf/+inf where appropriate (validated enclosure style).

        Returns
        -------
        IntervalTensor
            Interval enclosure for log(x) under chosen policy.
        """
        lo_in = self.lower
        hi_in = self.upper

        eps_t = torch.full_like(lo_in, float(eps))
        log_eps = torch.log(eps_t)

        # Regions
        safe = lo_in > eps_t               # entirely > eps
        all_bad = hi_in <= eps_t           # entirely <= eps (no valid log)
        crosses = (~safe) & (~all_bad)     # lo <= eps < hi

        safe_lo = torch.where(safe, lo_in, torch.ones_like(lo_in))
        safe_hi = torch.where(safe | crosses, hi_in, eps_t)
        safe_log_lo = self._down(torch.log(safe_lo))
        safe_log_hi = self._up(torch.log(safe_hi))
        bad_lo = self._down(log_eps) if finite else torch.full_like(lo_in, float("-inf"))
        bad_hi = self._up(log_eps) if finite else torch.full_like(hi_in, float("inf"))
        cross_lo = self._down(log_eps) if finite else torch.full_like(lo_in, float("-inf"))
        out_lo = torch.where(safe, safe_log_lo, torch.where(crosses, cross_lo, bad_lo))
        out_hi = torch.where(all_bad, bad_hi, safe_log_hi)

        return IntervalTensor(out_lo, out_hi, piecewise_mask=self.piecewise_mask)
    def sqrt(self) -> "IntervalTensor":
        lo_in = self.lower
        hi_in = self.upper

        neg_inf = torch.full_like(lo_in, float("-inf"))
        pos_inf = torch.full_like(hi_in, float("inf"))

        all_neg = hi_in < 0
        crosses_zero = (lo_in < 0) & (hi_in >= 0)
        safe = lo_in >= 0

        safe_lo = torch.where(safe, lo_in, torch.zeros_like(lo_in))
        safe_hi = torch.where(safe | crosses_zero, hi_in, torch.zeros_like(hi_in))
        sqrt_lo = self._down(torch.sqrt(safe_lo))
        sqrt_hi = self._up(torch.sqrt(safe_hi))
        out_lo = torch.where(all_neg, neg_inf, torch.where(crosses_zero, torch.zeros_like(lo_in), sqrt_lo))
        out_hi = torch.where(all_neg, pos_inf, sqrt_hi)

        return IntervalTensor(out_lo, out_hi, piecewise_mask=self.piecewise_mask)
    def logical_and(self,other) -> "IntervalBool":
        a_lo = self.lower.bool()
        a_hi = self.upper.bool()
        if isinstance(other, IntervalBool):
            b_lo = other.lower
            b_hi = other.upper
            piecewise_mask = self.piecewise_mask | other.piecewise_mask
        elif isinstance(other,IntervalTensor):
            b_lo = other.lower.bool()
            b_hi = other.upper.bool()
            piecewise_mask = self._merge_piecewise_mask(other)
        else:
            b = other.bool() if isinstance(other, torch.Tensor) else torch.as_tensor(other, device=self.lower.device).bool()
            b_lo = b
            b_hi = b
            piecewise_mask = self.piecewise_mask
        lower = torch.logical_and(a_lo, b_lo)
        upper = torch.logical_and(a_hi, b_hi)
        return IntervalBool(lower, upper, piecewise_mask=piecewise_mask)
    @implements(torch.sin)
    def _torch_sin(x: Any, *args, **kwargs):
        return _require_interval(x).sin()
    @implements(torch.floor)
    def _torch_floor(x: Any, *args, **kwargs):
        return _require_interval(x).floor()
    @implements(torch.pow)
    def _torch_pow(x: Any, other, *args, **kwargs):
        return _require_interval(x).pow(other)

    @implements(torch.cos)
    def _torch_cos(x: Any, *args, **kwargs):
        return _require_interval(x).cos()


    @implements(torch.exp)
    def _torch_exp(x: Any, *args, **kwargs):
        return _require_interval(x).exp()


    @implements(torch.log)
    def _torch_log(x: Any, *args, **kwargs):
        return _require_interval(x).log_safe(eps = 1e-15)


    @implements(torch.sqrt)
    def _torch_sqrt(x: Any, *args, **kwargs):
        return _require_interval(x).sqrt()


    @implements(torch.tanh)
    def _torch_tanh(x: Any, *args, **kwargs):
        return _require_interval(x).tanh()


    @implements(torch.add)
    def _torch_add(input: Any, other: Any, *, alpha: Any = 1, **kwargs):

        a = _require_interval(input) if isinstance(input, IntervalTensor) else None
        if isinstance(alpha, torch.Tensor):
            if alpha.numel() != 1:
                raise ValueError("alpha must be a scalar")
            alpha = alpha.item()
        b = other
        if alpha != 1:
            b = other * alpha
        if a is None:
            # other must be IntervalTensor in this case
            return _require_interval(other) + (input * alpha)
        return a + b

    @implements(torch.sub)
    def _torch_sub(input: Any, other: Any, *, alpha: Any = 1, **kwargs):

        a = _require_interval(input) if isinstance(input, IntervalTensor) else None
        if isinstance(alpha, torch.Tensor):
            if alpha.numel() != 1:
                raise ValueError("alpha must be a scalar")
            alpha = alpha.item()
        b = other
        if isinstance(alpha, (int, float)) and math.isinf(alpha):
            raise ValueError
        if alpha != 1:
            b = other * alpha
        if a is None:
            return (input) - (_require_interval(other) * alpha)
        return a - b


    @implements(torch.mul)
    def _torch_mul(input: Any, other: Any, **kwargs):
        if isinstance(other, (int, float)) and math.isinf(other):
            raise ValueError
        if isinstance(other, torch.Tensor) and other.numel() == 1 and math.isinf(float(other.item())):
            raise ValueError
        if isinstance(input, IntervalTensor):
            return input * other
        return _require_interval(other) * input
    @implements(torch.reciprocal)
    def _torch_reciprocal(input: Any, **kwargs):

        if isinstance(input, IntervalTensor):
            return 1 / input

        return torch.true_divide(input,1)

    @implements(torch.true_divide)
    def _torch_true_divide(input: Any, other: Any, **kwargs):

        if isinstance(input, IntervalTensor):
            return input / other
        return input / _require_interval(other)


    @implements(torch.div)
    def _torch_div(input: Any, other: Any, **kwargs):

        # Treat torch.div as true division for float64 intervals.
        if isinstance(input, IntervalTensor):
            return input / other
        return input / _require_interval(other)


    @implements(torch.neg)
    def _torch_neg(input: Any, **kwargs):
        return -_require_interval(input)
    @implements(torch.abs)
    def _torch_abs(input: Any, **kwargs):
        return abs(_require_interval(input))
    @implements(torch.gt)
    def _torch_gt(input:Any,other: Any, **kwargs):
        if isinstance(input,IntervalTensor):
            return _require_interval(input).gt(other)
        if isinstance(other, IntervalTensor):
            return _require_interval(other).lt(input)
        return NotImplemented
    @implements(torch.lt)
    def _torch_lt(input:Any,other: Any, **kwargs):

        if isinstance(input,IntervalTensor):
            return _require_interval(input).lt(other)
        if isinstance(other, IntervalTensor):
            return _require_interval(other).gt(input)
        return NotImplemented
    @implements(torch.where)
    def _torch_where(condition: Any, input: Any, other: Any, **kwargs):

        if isinstance(input, IntervalTensor):
            return _require_interval(input).where(condition,other)
        if isinstance(other, IntervalTensor):
            other_iv = _require_interval(other)
            t = other_iv._as_tensor_like(input, other_iv.lower)
            input_iv = IntervalTensor(t, t, piecewise_mask=torch.ones_like(t, dtype=torch.bool))
            return input_iv.where(condition, other_iv)
        if isinstance(condition, (IntervalTensor, IntervalBool)) and isinstance(input, float):
            cond_lo, cond_hi = _condition_bounds(
                condition,
                other if isinstance(other, torch.Tensor) else torch.as_tensor(input),
            )
            l1 = torch.where(cond_lo, input, other)
            u1 = torch.where(cond_hi, input, other)
            lower = torch.where(l1 < u1, l1, u1)
            upper = torch.where(l1 >= u1, l1, u1)

            return IntervalTensor(lower,upper, piecewise_mask=torch.ones_like(lower, dtype=torch.bool))
        return NotImplemented
    @implements(torch.logical_and)
    def _torch_logical_and(input:Any,other:Any, **kwargs):

        if isinstance(input, IntervalBool):
            return input.logical_and(other)
        if isinstance(other, IntervalBool):
            return other.logical_and(input)
        if isinstance(input,IntervalTensor):
            return _require_interval(input).logical_and(other)
        if isinstance(other, IntervalTensor):
            return _require_interval(other).logical_and(input)
        return NotImplemented
    @implements(torch.le)
    def _torch_le(input:Any,other:Any):
        if isinstance(input,IntervalTensor):
            return _require_interval(input).le(other)
        if isinstance(other, IntervalTensor):
            return _require_interval(other).ge(input)
        return NotImplemented
    @implements(torch.ge)
    def _torch_ge(input:Any,other:Any):
        if isinstance(input,IntervalTensor):
            return _require_interval(input).ge(other)
        if isinstance(other, IntervalTensor):
            return _require_interval(other).le(input)
        return NotImplemented


    @staticmethod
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
        return IntervalTensor._down(out_lo), IntervalTensor._up(out_hi)

    def __abs__(self):
        # |[l,u]| is always nonnegative. If the interval crosses 0, the true lower
        # bound is exactly 0, so we keep it at 0 (instead of stepping below 0).
        crosses_zero = (self.lower <= 0) & (self.upper >= 0)

        abs_l = torch.abs(self.lower)
        abs_u = torch.abs(self.upper)

        lo_safe = torch.minimum(abs_l, abs_u)
        lo = torch.where(
            crosses_zero, torch.zeros_like(self.lower), self._down(lo_safe)
        )
        hi = self._up(torch.maximum(abs_l, abs_u))
        return IntervalTensor(lo, hi, piecewise_mask=self.piecewise_mask)

    # -------------------------
    # Convenience properties
    # -------------------------
    @property
    def width(self) -> torch.Tensor:
        return self.upper - self.lower

    @property
    def midpoint(self) -> torch.Tensor:
        return (self.lower + self.upper) / 2.0

    def split_box_midpoint(self):
        """
        Vectorized split of an n-dimensional box into 2^n subdomains
        using midpoint rule.

        Parameters
        ----------
        bounds : torch.Tensor
            Shape (n, 2)

        Returns
        -------
        subdomains : torch.Tensor
            Shape (2^n, n, 2)
        """
        return self.split_box_uniform(npoints=1)
    def split_box_uniform(self, npoints: int = 1):
        """
        Split each dimension at `npoints` uniformly spaced interior points.

        Parameters
        ----------
        npoints : int
            Number of interior split points per dimension.
            `npoints=1` reproduces midpoint splitting.

        Returns
        -------
        sub_lower : torch.Tensor
            Shape ((npoints+1)^d, d) where d is dimensionality.
        sub_upper : torch.Tensor
            Shape ((npoints+1)^d, d) where d is dimensionality.
        """
        if int(npoints) < 1:
            raise ValueError(f"npoints must be >= 1, got {npoints}")

        bounds = self.packed()
        d = bounds.size(0)
        device = bounds.device
        dtype = bounds.dtype

        lower = bounds[:, 0]
        upper = bounds[:, 1]

        segments = int(npoints) + 1
        fractions = torch.linspace(0.0, 1.0, steps=segments + 1, device=device, dtype=dtype)
        # edges[j, i] is the j-th edge on dimension i.
        edges = lower.unsqueeze(0) + fractions.unsqueeze(1) * (upper - lower).unsqueeze(0)

        idx_per_dim = [torch.arange(segments, device=device) for _ in range(d)]
        child_idx = torch.cartesian_prod(*idx_per_dim)  # (segments^d, d)

        edges_t = edges.transpose(0, 1)  # (d, segments+1)
        child_idx_t = child_idx.transpose(0, 1)  # (d, segments^d)

        sub_lower = edges_t.gather(1, child_idx_t).transpose(0, 1)
        sub_upper = edges_t.gather(1, child_idx_t + 1).transpose(0, 1)
        return sub_lower, sub_upper
    def union_interval(self):


        L_union = self.lower.amin(dim=0)  # per-column min over N rows
        U_union = self.upper.amax(dim=0)  # per-column max over N rows
        return IntervalTensor(L_union,U_union)
    def split_box_multidim(self, n: int):
        bounds = self.packed()          # shape (d, 2)
        lower = bounds[:, 0]
        upper = bounds[:, 1]

        d = lower.shape[0]
        if n < 1:
            # no split -> one child identical to original
            return lower.unsqueeze(0), upper.unsqueeze(0)
        if n > d:
            n = d

        widths = upper - lower
        split_dims = torch.topk(widths, k=n).indices  # (n,)
        mids = 0.5 * (lower[split_dims] + upper[split_dims])  # (n,)

        num_children = 1 << n  # 2^n

        # Base bounds for all children
        sub_lower = lower.repeat(num_children, 1)
        sub_upper = upper.repeat(num_children, 1)

        # Vectorized bit-patterns: bits[child, i] in {0,1} for i-th split dim
        device = lower.device
        child_ids = torch.arange(num_children, device=device)  # (2^n,)
        bits = ((child_ids[:, None] >> torch.arange(n, device=device)[None, :]) & 1).to(torch.bool)  # (2^n, n)

        # Broadcast mids to (2^n, n)
        mids_bc = mids.unsqueeze(0).expand(num_children, n)

        cols = split_dims  # (n,)
        sub_upper[:, cols] = torch.where(bits, sub_upper[:, cols], mids_bc)
        sub_lower[:, cols] = torch.where(bits, mids_bc, sub_lower[:, cols])

        return sub_lower, sub_upper

    def split_box_onedim(self):
        bounds = self.packed()          # shape (n, 2)
        lower = bounds[:, 0]
        upper = bounds[:, 1]

        # Compute widths and find largest coordinate
        widths = upper - lower
        split_dim = torch.argmax(widths)

        # Midpoint
        mid = 0.5 * (lower[split_dim] + upper[split_dim])

        # Allocate outputs
        sub_lower = lower.repeat(2, 1)
        sub_upper = upper.repeat(2, 1)

        # First child: [lower, mid]
        sub_upper[0, split_dim] = mid

        # Second child: [mid, upper]
        sub_lower[1, split_dim] = mid

        return sub_lower, sub_upper
    def split_all_onedim(self):
        """
        Split each axis-aligned box [lower_i, upper_i] into two boxes along its
        largest-width dimension.

        Args:
            lower: (N, D) tensor of lower bounds
            upper: (N, D) tensor of upper bounds

        Returns:
            new_lower: (2N, D)
            new_upper: (2N, D)
        """
        if self.lower.ndim != 2 or self.upper.ndim != 2:
            raise ValueError(f"lower and upper must be 2D; got {self.lower.shape=} {self.upper.shape=}")
        if self.lower.shape != self.upper.shape:
            raise ValueError(f"lower and upper must have same shape; got {self.lower.shape=} {self.upper.shape=}")

        N, D = self.lower.shape

        widths = self.upper - self.lower                        # (N, D)
        split_dim = torch.argmax(widths, dim=1)       # (N,)

        # Midpoints per box along chosen dim
        idx = torch.arange(N, device=self.lower.device)
        mid = 0.5 * (self.lower[idx, split_dim] + self.upper[idx, split_dim])  # (N,)

        # Repeat each box twice (child0, child1)
        new_lower = self.lower.repeat_interleave(2, dim=0).clone()  # (2N, D)
        new_upper = self.upper.repeat_interleave(2, dim=0).clone()  # (2N, D)

        # Child 0: [lower, mid] -> set upper at split_dim to mid
        child0 = 2 * idx
        new_upper[child0, split_dim] = mid

        # Child 1: [mid, upper] -> set lower at split_dim to mid
        child1 = 2 * idx + 1
        new_lower[child1, split_dim] = mid

        return new_lower, new_upper

    def split_box_point(self, point: torch.Tensor):
        """
        Vectorized split of an n-dimensional box into 2^n subdomains
        using a user-provided split point.

        Parameters
        ----------
        point : torch.Tensor
            Shape (n,), split location for each dimension

        Returns
        -------
        subdomains : torch.Tensor
            Shape (2^n, n, 2)
        """
        bounds = self.packed()
        n = bounds.size(0)
        device = bounds.device
        dtype = bounds.dtype

        point = point.to(device=device, dtype=dtype)

        lower = bounds[:, 0]
        upper = bounds[:, 1]

        # Optional safety check (uncomment if desired)
        # assert torch.all(point >= lower) and torch.all(point <= upper)

        # All 2^n binary choices
        choices = torch.arange(2**n, device=device)
        mask = ((choices[:, None] >> torch.arange(n, device=device)) & 1).bool()
        # mask shape: (2^n, n)

        # Lower bounds
        sub_lower = torch.where(mask, point, lower)
        # Upper bounds
        sub_upper = torch.where(mask, upper, point)

        # Stack into (2^n, n, 2)
        #subdomains = torch.stack((sub_lower, sub_upper), dim=-1)

        return sub_lower,sub_upper


def _condition_bounds(
    condition: Any,
    like: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(condition, IntervalBool):
        return condition.lower, condition.upper
    if isinstance(condition, IntervalTensor):
        return condition.lower.bool(), condition.upper.bool()

    cond = (
        condition.bool()
        if isinstance(condition, torch.Tensor)
        else torch.as_tensor(condition, device=like.device).bool()
    )
    cond = cond.to(device=like.device, dtype=torch.bool)
    if cond.ndim == 0:
        cond = torch.full_like(like, bool(cond.item()), dtype=torch.bool)
    else:
        cond = torch.broadcast_to(cond, like.shape)
    return cond, cond


def _require_interval(x: Any) -> IntervalTensor:
    if not isinstance(x, IntervalTensor):
        raise TypeError("Expected IntervalTensor")
    return x


    
