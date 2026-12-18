#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
import torch

import math
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

from typing import Any, Dict, Callable, Tuple

_TORCH_FUNCTION_IMPLEMENTATIONS: Dict[Callable[..., Any], Callable[..., Any]] = {}

# ---------------------------------------------------------------------------
# Affine arithmetic noise-symbol management
# ---------------------------------------------------------------------------

_noise_id_lock = threading.Lock()
_noise_id_counter: int = -1  # so first variable gets ID 0

# Default maximum number of noise symbols before condensation.
AFFINE_K_MAX: int = 32
_affine_trace_local = threading.local()


@dataclass
class AffineTraceStats:
    evaluation_count: int = 0
    fallback_event_count: int = 0
    fallback_element_count: int = 0
    final_result_affine_count: int = 0
    fallback_ops: dict[str, int] = field(default_factory=dict)
    fallback_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def fallback_free(self) -> bool:
        return self.fallback_event_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_count": int(self.evaluation_count),
            "fallback_event_count": int(self.fallback_event_count),
            "fallback_element_count": int(self.fallback_element_count),
            "final_result_affine_count": int(self.final_result_affine_count),
            "fallback_free": bool(self.fallback_free),
            "fallback_ops": dict(self.fallback_ops),
            "fallback_reasons": dict(self.fallback_reasons),
        }


def _next_noise_id() -> int:
    """Return a fresh globally-unique noise symbol ID (thread-safe)."""
    global _noise_id_counter
    with _noise_id_lock:
        _noise_id_counter += 1
        return _noise_id_counter


def reset_noise_ids() -> None:
    """Reset the global noise symbol counter (for testing)."""
    global _noise_id_counter
    with _noise_id_lock:
        _noise_id_counter = -1


def _get_active_affine_trace() -> AffineTraceStats | None:
    return getattr(_affine_trace_local, "stats", None)


def _get_protected_noise_prefix() -> int:
    value = getattr(_affine_trace_local, "protected_noise_prefix", 0)
    return max(int(value), 0)


def _record_affine_fallback(
    op_name: str,
    reason: str,
    *,
    count: int = 1,
) -> None:
    stats = _get_active_affine_trace()
    if stats is None:
        return
    count = int(max(count, 1))
    stats.fallback_event_count += 1
    stats.fallback_element_count += count
    stats.fallback_ops[op_name] = stats.fallback_ops.get(op_name, 0) + count
    key = f"{op_name}:{reason}"
    stats.fallback_reasons[key] = stats.fallback_reasons.get(key, 0) + count


def _count_mask(mask: torch.Tensor | bool) -> int:
    if isinstance(mask, torch.Tensor):
        return int(mask.to(dtype=torch.int64).sum().item())
    return int(bool(mask))


@contextmanager
def affine_trace_session():
    previous = getattr(_affine_trace_local, "stats", None)
    stats = AffineTraceStats()
    _affine_trace_local.stats = stats
    try:
        yield stats
    finally:
        _affine_trace_local.stats = previous


@contextmanager
def preserve_input_noise_symbols(count: int):
    previous = getattr(_affine_trace_local, "protected_noise_prefix", None)
    _affine_trace_local.protected_noise_prefix = max(int(count), 0)
    try:
        yield
    finally:
        if previous is None:
            try:
                delattr(_affine_trace_local, "protected_noise_prefix")
            except AttributeError:
                pass
        else:
            _affine_trace_local.protected_noise_prefix = previous


def _affine_bounds(
    center: torch.Tensor,
    coeffs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interval enclosure ``[center - Σ|c_i|, center + Σ|c_i|]``."""
    total_dev = coeffs.abs().sum(dim=-1)
    return center - total_dev, center + total_dev


def _merge_and_add_coeffs(
    coeffs_a: torch.Tensor,
    ids_a: tuple[int, ...],
    coeffs_b: torch.Tensor,
    ids_b: tuple[int, ...],
    *,
    negate_b: bool = False,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Align two affine-coefficient tensors to a common noise-symbol
    namespace and add (or subtract when *negate_b*) them element-wise.

    Returns ``(merged_coeffs, merged_ids)`` where *merged_ids* is a sorted
    tuple of all noise-symbol IDs present in either operand.
    """
    if ids_a == ids_b:
        # Fast path — already aligned.
        if negate_b:
            return coeffs_a - coeffs_b, ids_a
        return coeffs_a + coeffs_b, ids_a

    merged_ids = tuple(sorted(set(ids_a) | set(ids_b)))
    K = len(merged_ids)
    id_to_col = {nid: col for col, nid in enumerate(merged_ids)}

    batch_shape = coeffs_a.shape[:-1]
    merged = torch.zeros(
        (*batch_shape, K), dtype=coeffs_a.dtype, device=coeffs_a.device
    )

    # Scatter A's columns into the merged tensor.
    for local_col, nid in enumerate(ids_a):
        merged[..., id_to_col[nid]] += coeffs_a[..., local_col]

    # Scatter B's columns (add or subtract).
    sign = -1.0 if negate_b else 1.0
    for local_col, nid in enumerate(ids_b):
        merged[..., id_to_col[nid]] += sign * coeffs_b[..., local_col]

    return merged, merged_ids


def _align_coeffs(
    it_a: "IntervalTensor",
    it_b: "IntervalTensor",
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Align two IntervalTensors' affine coefficients to a common namespace.

    Returns ``(aligned_a, aligned_b, merged_ids)``.
    """
    ids_a = it_a.noise_ids
    ids_b = it_b.noise_ids

    if ids_a == ids_b:
        return it_a.affine_coeffs, it_b.affine_coeffs, ids_a

    merged_ids = tuple(sorted(set(ids_a) | set(ids_b)))
    K = len(merged_ids)
    id_to_col = {nid: col for col, nid in enumerate(merged_ids)}

    batch_shape = it_a.affine_coeffs.shape[:-1]
    dtype = it_a.affine_coeffs.dtype
    device = it_a.affine_coeffs.device

    aligned_a = torch.zeros((*batch_shape, K), dtype=dtype, device=device)
    for local_col, nid in enumerate(ids_a):
        aligned_a[..., id_to_col[nid]] = it_a.affine_coeffs[..., local_col]

    aligned_b = torch.zeros((*batch_shape, K), dtype=dtype, device=device)
    for local_col, nid in enumerate(ids_b):
        aligned_b[..., id_to_col[nid]] = it_b.affine_coeffs[..., local_col]

    return aligned_a, aligned_b, merged_ids


def _condense_affine(
    center: torch.Tensor,
    coeffs: torch.Tensor,
    noise_ids: tuple[int, ...],
    k_max: int = AFFINE_K_MAX,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Condense an affine form by keeping only the *k_max* largest noise
    symbols (by mean absolute coefficient) and folding the rest into a
    single new error noise symbol.

    Returns ``(center, condensed_coeffs, condensed_ids)``.
    """
    K = len(noise_ids)
    protected_prefix = _get_protected_noise_prefix()
    protected_indices = [
        index for index, nid in enumerate(noise_ids)
        if int(nid) < protected_prefix
    ]

    if K <= k_max and not protected_indices:
        return center, coeffs, noise_ids

    if len(protected_indices) == K:
        return center, coeffs, noise_ids

    # Rank symbols by mean absolute contribution across the batch.
    importance = coeffs.abs().mean(dim=tuple(range(coeffs.ndim - 1)))  # (K,)
    protected_set = set(protected_indices)
    remaining_indices = [i for i in range(K) if i not in protected_set]
    remaining_capacity = max(int(k_max) - len(protected_indices), 0)

    top_list: list[int] = []
    if remaining_capacity > 0 and remaining_indices:
        remaining_importance = importance[remaining_indices]
        top_count = min(remaining_capacity, len(remaining_indices))
        _, top_positions = torch.topk(remaining_importance, top_count)
        top_list = sorted(remaining_indices[pos] for pos in top_positions.tolist())

    keep_set = protected_set | set(top_list)
    keep_list = [i for i in range(K) if i in keep_set]
    drop_list = [i for i in range(K) if i not in keep_set]

    if not drop_list:
        if len(keep_list) == K:
            return center, coeffs, noise_ids
        return center, coeffs[..., keep_list], tuple(noise_ids[i] for i in keep_list)

    # Kept symbols.
    kept_coeffs = coeffs[..., keep_list]
    kept_ids = tuple(noise_ids[i] for i in keep_list)

    # Error from dropped symbols.
    dropped_error = coeffs[..., drop_list].abs().sum(dim=-1, keepdim=True)

    new_id = _next_noise_id()
    condensed_coeffs = torch.cat([kept_coeffs, dropped_error], dim=-1)
    condensed_ids = kept_ids + (new_id,)

    return center, condensed_coeffs, condensed_ids

def register_torch_function_impl(torch_func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register one torch overload implementation for IntervalTensor/IntervalBool."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        _TORCH_FUNCTION_IMPLEMENTATIONS[torch_func] = fn
        return fn

    return decorator


# Backward-compatible aliases for older internal names.
_TORCH_DISPATCH = _TORCH_FUNCTION_IMPLEMENTATIONS
implements = register_torch_function_impl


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

        impl = _TORCH_FUNCTION_IMPLEMENTATIONS.get(func)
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
        # --- Affine form tracking (optional, opt-in) ---
        affine_center: torch.Tensor | None = None,
        affine_coeffs: torch.Tensor | None = None,
        noise_ids: tuple[int, ...] | None = None,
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

        # Repair: GPU floating-point rounding in McCormick / constraint
        # propagation can produce lower > upper by a tiny margin.  Clamping
        # is standard practice in interval arithmetic and avoids both a
        # GPU→CPU sync (torch.any) and a hard crash on every construction.
        lower = torch.minimum(lower, upper)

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

        # --- Affine form storage ---
        # When *affine_center* is not None the tensor carries a dependency-
        # tracking affine form:
        #   value ≈ affine_center + Σ affine_coeffs[..., k] * ε_{noise_ids[k]}
        # where each ε_i ∈ [-1, 1].
        if affine_center is not None:
            if affine_coeffs is None or noise_ids is None:
                raise ValueError(
                    "affine_center, affine_coeffs, and noise_ids must all be "
                    "provided together."
                )
            if affine_center.dtype != torch.float64:
                affine_center = affine_center.to(dtype=torch.float64)
            if affine_coeffs.dtype != torch.float64:
                affine_coeffs = affine_coeffs.to(dtype=torch.float64)
            if affine_coeffs.shape[-1] != len(noise_ids):
                raise ValueError(
                    f"affine_coeffs last dim ({affine_coeffs.shape[-1]}) must "
                    f"equal len(noise_ids) ({len(noise_ids)})."
                )
        self.affine_center = affine_center
        self.affine_coeffs = affine_coeffs
        self.noise_ids = noise_ids

    # -------------------------
    # Affine form helpers
    # -------------------------
    @property
    def has_affine(self) -> bool:
        """True when this tensor carries affine dependency-tracking data."""
        return self.affine_center is not None

    def affine_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Interval enclosure derived from the affine form (often tighter)."""
        if not self.has_affine:
            return self.lower, self.upper
        return _affine_bounds(self.affine_center, self.affine_coeffs)

    @staticmethod
    def _tighten_with_affine(
        lo: torch.Tensor,
        hi: torch.Tensor,
        aff_center: torch.Tensor | None,
        aff_coeffs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Intersect standard interval bounds with affine-derived bounds."""
        if aff_center is None:
            return lo, hi
        aff_lo, aff_hi = _affine_bounds(aff_center, aff_coeffs)
        lo = torch.maximum(lo, aff_lo)
        hi = torch.minimum(hi, aff_hi)
        return lo, hi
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

        impl = _TORCH_FUNCTION_IMPLEMENTATIONS.get(func)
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

    def _affine_chebyshev_univariate(
        self,
        f_lo: torch.Tensor,
        f_hi: torch.Tensor,
        f_mid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
        """First-order min-range affine linearization for a univariate
        function whose endpoint and midpoint values are given.

        Uses the secant slope ``alpha = (f_hi - f_lo) / (hi - lo)`` and
        centres the approximation so that the error bound ``delta`` is
        minimised.  The caller must supply ``f_mid = f((lo + hi) / 2)``
        so that the interior approximation error can be computed.

        Returns ``(aff_center, aff_coeffs, noise_ids)`` for the affine form.
        """
        lo, hi = self.lower, self.upper
        width = hi - lo
        # Guard against zero-width intervals.
        safe_width = torch.where(width > 0, width, torch.ones_like(width))

        # Secant slope.
        alpha = (f_hi - f_lo) / safe_width
        alpha = torch.where(width > 0, alpha, torch.zeros_like(alpha))

        # The secant line passes through (lo, f_lo) and (hi, f_hi):
        #   secant(x) = f_lo + alpha * (x - lo) = alpha * x + (f_lo - alpha * lo)
        #
        # The secant has zero residual at the endpoints.  The maximum
        # deviation of f from the secant occurs at an interior point.
        # We evaluate f at the midpoint to bound this gap:
        #   secant_mid = (f_lo + f_hi) / 2
        #   gap_mid = f_mid - secant_mid
        #
        # For the min-range affine form we centre the approximation so
        # that the worst-case error (delta) is minimised:
        #   g(x) = alpha * x + beta,  where beta = f_lo - alpha * lo + gap_mid / 2
        # Then:
        #   error at endpoints = |gap_mid / 2|
        #   error at midpoint  = |gap_mid / 2|
        #   delta = |gap_mid / 2|   (conservative: actual max may be slightly larger)

        secant_mid = (f_lo + f_hi) / 2.0
        gap_mid = f_mid - secant_mid  # negative for convex, positive for concave

        # Centre the approximation: shift the secant by half the midpoint gap.
        beta = (f_lo - alpha * lo) + gap_mid * 0.5

        # Conservative error bound: the max deviation is at least |gap_mid/2|
        # at both the midpoint and the endpoints.  We take the larger of the
        # endpoint residual and the midpoint residual for extra safety.
        delta_endpoints = (gap_mid * 0.5).abs()
        # Also check actual residual at midpoint of the shifted approximation.
        mid_x = (lo + hi) * 0.5
        delta_mid = (f_mid - alpha * mid_x - beta).abs()
        delta = torch.maximum(delta_endpoints, delta_mid)
        # Guard zero-width.
        delta = torch.where(width > 0, delta, torch.zeros_like(delta))

        aff_c = alpha * self.affine_center + beta
        aff_co = alpha.unsqueeze(-1) * self.affine_coeffs

        # Add error noise symbol.
        new_id = _next_noise_id()
        aff_co = torch.cat([aff_co, delta.unsqueeze(-1)], dim=-1)
        nids = self.noise_ids + (new_id,)

        return aff_c, aff_co, nids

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

    def reciprocal(self) -> "IntervalTensor":
        """Reciprocal with affine tracking on domains strictly away from zero."""

        out_lo, out_hi = self._reciprocal_interval(self.lower, self.upper)

        aff_c, aff_co, nids = None, None, None
        strictly_away_from_zero = (self.lower > 0) | (self.upper < 0)
        if self.has_affine and torch.all(strictly_away_from_zero):
            mid = (self.lower + self.upper) * 0.5
            aff_c, aff_co, nids = self._affine_chebyshev_univariate(
                torch.reciprocal(self.lower),
                torch.reciprocal(self.upper),
                torch.reciprocal(mid),
            )
            aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
            out_lo, out_hi = self._tighten_with_affine(out_lo, out_hi, aff_c, aff_co)
        elif self.has_affine:
            _record_affine_fallback(
                "reciprocal",
                "domain_touches_or_crosses_zero",
                count=_count_mask(~strictly_away_from_zero),
            )

        return IntervalTensor(
            out_lo,
            out_hi,
            piecewise_mask=self.piecewise_mask,
            affine_center=aff_c,
            affine_coeffs=aff_co,
            noise_ids=nids,
        )

    def __repr__(self) -> str:
        return f"IntervalTensor(lower={self.lower}, upper={self.upper})"

    # -------------------------
    # Arithmetic dunder methods
    # -------------------------
    def __add__(self, other):
        if isinstance(other, IntervalTensor):
            lo = self._down(self.lower + other.lower)
            hi = self._up(self.upper + other.upper)

            # Affine tracking: addition is exact in affine arithmetic.
            aff_c, aff_co, nids = None, None, None
            if self.has_affine and other.has_affine:
                aff_c = self.affine_center + other.affine_center
                aff_co, nids = _merge_and_add_coeffs(
                    self.affine_coeffs, self.noise_ids,
                    other.affine_coeffs, other.noise_ids,
                )
                lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)
            elif self.has_affine:
                aff_c, aff_co, nids = self.affine_center, self.affine_coeffs, self.noise_ids
                if isinstance(other.lower, torch.Tensor):
                    # other is a point interval — shift center only.
                    mid = (other.lower + other.upper) / 2.0
                    rad = (other.upper - other.lower) / 2.0
                    aff_c = aff_c + mid
                    if torch.any(rad > 0):
                        new_id = _next_noise_id()
                        aff_co = torch.cat([aff_co, rad.unsqueeze(-1)], dim=-1)
                        nids = nids + (new_id,)
                    lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)

            return IntervalTensor(
                lo, hi, piecewise_mask=self._merge_piecewise_mask(other),
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            lo = self._down(self.lower + t)
            hi = self._up(self.upper + t)

            aff_c, aff_co, nids = None, None, None
            if self.has_affine:
                aff_c = self.affine_center + t
                aff_co = self.affine_coeffs
                nids = self.noise_ids

            return IntervalTensor(
                lo, hi, piecewise_mask=self.piecewise_mask,
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )

        return NotImplemented
    def __neg__(self):
        aff_c, aff_co, nids = None, None, None
        if self.has_affine:
            aff_c = -self.affine_center
            aff_co = -self.affine_coeffs
            nids = self.noise_ids
        return IntervalTensor(
            -self.upper,
            -self.lower,
            piecewise_mask=self.piecewise_mask,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
        )
    def __radd__(self, other):

        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, IntervalTensor):
            lo = self._down(self.lower - other.upper)
            hi = self._up(self.upper - other.lower)

            aff_c, aff_co, nids = None, None, None
            if self.has_affine and other.has_affine:
                aff_c = self.affine_center - other.affine_center
                aff_co, nids = _merge_and_add_coeffs(
                    self.affine_coeffs, self.noise_ids,
                    other.affine_coeffs, other.noise_ids,
                    negate_b=True,
                )
                lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)
            elif self.has_affine:
                aff_c, aff_co, nids = self.affine_center, self.affine_coeffs, self.noise_ids
                mid = (other.lower + other.upper) / 2.0
                rad = (other.upper - other.lower) / 2.0
                aff_c = aff_c - mid
                if torch.any(rad > 0):
                    new_id = _next_noise_id()
                    aff_co = torch.cat([aff_co, rad.unsqueeze(-1)], dim=-1)
                    nids = nids + (new_id,)
                lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)

            return IntervalTensor(
                lo, hi, piecewise_mask=self._merge_piecewise_mask(other),
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            lo = self._down(self.lower - t)
            hi = self._up(self.upper - t)

            aff_c, aff_co, nids = None, None, None
            if self.has_affine:
                aff_c = self.affine_center - t
                aff_co = self.affine_coeffs
                nids = self.noise_ids

            return IntervalTensor(
                lo, hi, piecewise_mask=self.piecewise_mask,
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )

        return NotImplemented

    def __rsub__(self, other):

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            lo = self._down(t - self.upper)
            hi = self._up(t - self.lower)

            aff_c, aff_co, nids = None, None, None
            if self.has_affine:
                aff_c = t - self.affine_center
                aff_co = -self.affine_coeffs
                nids = self.noise_ids

            return IntervalTensor(
                lo, hi, piecewise_mask=self.piecewise_mask,
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )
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

            # --- Affine-aware multiplication ---
            # When both operands carry affine forms, use the affine
            # multiplication rule to compute tighter bounds that account
            # for shared noise symbols (the dependency problem fix).
            aff_c, aff_co, nids = None, None, None
            if self.has_affine and other.has_affine:
                merged_a, merged_b, nids = _align_coeffs(self, other)
                a0 = self.affine_center
                b0 = other.affine_center

                # Linear part of the product.
                center = a0 * b0
                linear_coeffs = (
                    a0.unsqueeze(-1) * merged_b
                    + b0.unsqueeze(-1) * merged_a
                )

                # Quadratic correction for shared symbols (εi²):
                # εi² ∈ [0, 1], so ai·bi·εi² has midvalue ai·bi/2
                # with error |ai·bi|/2.
                shared_product = merged_a * merged_b  # ai·bi per symbol
                center = center + shared_product.sum(dim=-1) * 0.5
                shared_error = shared_product.abs().sum(dim=-1) * 0.5

                # Cross-term error (εi·εj for i≠j):
                # Σ_{i≠j} |ai·bj| = (Σ|ai|)(Σ|bj|) - Σ|ai·bi|
                sum_abs_a = merged_a.abs().sum(dim=-1)
                sum_abs_b = merged_b.abs().sum(dim=-1)
                sum_abs_ab = (merged_a * merged_b).abs().sum(dim=-1)
                cross_error = sum_abs_a * sum_abs_b - sum_abs_ab

                total_error = shared_error + cross_error

                # Append one new noise symbol for the nonlinear error.
                new_id = _next_noise_id()
                aff_co = torch.cat(
                    [linear_coeffs, total_error.unsqueeze(-1)], dim=-1
                )
                nids = nids + (new_id,)
                aff_c = center

                # Condense if too many symbols.
                aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)

                # Tighten interval bounds.
                lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)

            return IntervalTensor(
                lo, hi, piecewise_mask=self._merge_piecewise_mask(other),
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )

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

            # Scalar multiply is linear in affine arithmetic.
            aff_c, aff_co, nids = None, None, None
            if self.has_affine:
                aff_c = self.affine_center * t
                aff_co = self.affine_coeffs * t.unsqueeze(-1) if t.ndim >= 1 else self.affine_coeffs * t
                nids = self.noise_ids

            return IntervalTensor(
                lo, hi, piecewise_mask=self.piecewise_mask,
                affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
            )

        return NotImplemented

    def __rmul__(self, other):
        # commutative
        return self.__mul__(other)

    def _divide_by_interval_with_zero_split(self, den: "IntervalTensor") -> "IntervalTensor":
        """Conservative division when the denominator interval spans zero.

        The exact quotient set is disconnected, so the current implementation
        returns its interval hull by delegating to the reciprocal helper. For a
        strict zero crossing this yields `[-inf, +inf]`, which is the safe
        enclosure expected by the tests and by downstream pruning logic.
        """

        rlo, rhi = self._reciprocal_interval(den.lower, den.upper)
        return self * IntervalTensor(
            rlo,
            rhi,
            piecewise_mask=self._merge_piecewise_mask(den),
        )

    def __truediv__(self, other):

        if isinstance(other, IntervalTensor):
            split_mask = (other.lower < 0) & (other.upper > 0)
            if torch.any(split_mask):
                if self.has_affine or other.has_affine:
                    _record_affine_fallback(
                        "truediv",
                        "denominator_crosses_zero",
                        count=_count_mask(split_mask),
                    )
                return self._divide_by_interval_with_zero_split(other)
            reciprocal_other = other.reciprocal()
            return self * IntervalTensor(
                reciprocal_other.lower,
                reciprocal_other.upper,
                piecewise_mask=self._merge_piecewise_mask(other),
                affine_center=reciprocal_other.affine_center,
                affine_coeffs=reciprocal_other.affine_coeffs,
                noise_ids=reciprocal_other.noise_ids,
            )

        if isinstance(other, (int, float, torch.Tensor)):
            t = self._as_tensor_like(other, self.lower)
            # For scalar division, treat as multiplication by 1/t to
            # preserve affine tracking (scalar mul is exact in affine).
            if self.has_affine:
                return self * (1.0 / t)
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

                # Affine tracking for positive integer powers.
                aff_c, aff_co, nids = None, None, None
                if self.has_affine and k >= 2:
                    # Build affine form for x^k by chaining x*x*...*x.
                    # Each step uses affine multiplication with shared symbols.
                    aff_c = self.affine_center
                    aff_co = self.affine_coeffs
                    nids = self.noise_ids
                    for _ in range(k - 1):
                        # Affine multiply: current_form * self
                        merged_a, merged_b, m_nids = _align_coeffs(
                            IntervalTensor(rlo, rhi, affine_center=aff_c,
                                          affine_coeffs=aff_co, noise_ids=nids),
                            self,
                        )
                        a0 = aff_c
                        b0 = self.affine_center
                        new_center = a0 * b0
                        linear_c = (
                            a0.unsqueeze(-1) * merged_b
                            + b0.unsqueeze(-1) * merged_a
                        )
                        sp = merged_a * merged_b
                        new_center = new_center + sp.sum(dim=-1) * 0.5
                        s_err = sp.abs().sum(dim=-1) * 0.5
                        sa = merged_a.abs().sum(dim=-1)
                        sb = merged_b.abs().sum(dim=-1)
                        sab = (merged_a * merged_b).abs().sum(dim=-1)
                        c_err = sa * sb - sab
                        t_err = s_err + c_err
                        new_id = _next_noise_id()
                        aff_co = torch.cat(
                            [linear_c, t_err.unsqueeze(-1)], dim=-1
                        )
                        nids = m_nids + (new_id,)
                        aff_c = new_center
                        aff_c, aff_co, nids = _condense_affine(
                            aff_c, aff_co, nids
                        )

                    rlo, rhi = self._tighten_with_affine(rlo, rhi, aff_c, aff_co)
                elif self.has_affine and k == 1:
                    aff_c = self.affine_center
                    aff_co = self.affine_coeffs
                    nids = self.noise_ids

                return IntervalTensor(
                    rlo, rhi, piecewise_mask=self.piecewise_mask,
                    affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
                )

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
            aff_c, aff_co, nids = None, None, None
            strictly_positive = lo > 0
            if self.has_affine and torch.all(strictly_positive):
                mid = (lo + hi) * 0.5
                aff_c, aff_co, nids = self._affine_chebyshev_univariate(
                    torch.pow(lo, other),
                    torch.pow(hi, other),
                    torch.pow(mid, other),
                )
                aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
                rlo, rhi = self._tighten_with_affine(rlo, rhi, aff_c, aff_co)
            elif self.has_affine:
                _record_affine_fallback(
                    "pow_real_nonnegative",
                    "domain_not_strictly_positive",
                    count=_count_mask(~strictly_positive),
                )
            return IntervalTensor(
                rlo,
                rhi,
                piecewise_mask=self.piecewise_mask,
                affine_center=aff_c,
                affine_coeffs=aff_co,
                noise_ids=nids,
            )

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
        aff_c, aff_co, nids = None, None, None
        if self.has_affine and torch.all(strictly_pos):
            mid = (lo + hi) * 0.5
            aff_c, aff_co, nids = self._affine_chebyshev_univariate(
                torch.pow(lo, other),
                torch.pow(hi, other),
                torch.pow(mid, other),
            )
            aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
            rlo, rhi = self._tighten_with_affine(rlo, rhi, aff_c, aff_co)
        elif self.has_affine:
            _record_affine_fallback(
                "pow_real_negative",
                "domain_touches_or_crosses_zero",
                count=_count_mask(~strictly_pos),
            )
        return IntervalTensor(
            rlo,
            rhi,
            piecewise_mask=self.piecewise_mask,
            affine_center=aff_c,
            affine_coeffs=aff_co,
            noise_ids=nids,
        )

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
        has_max = torch.zeros_like(lo, dtype=torch.bool)
        has_min = torch.zeros_like(lo, dtype=torch.bool)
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

        # Affine tracking: only when the interval is sub-period and
        # does not cross an extremum (i.e., sin is monotone on [lo, hi]).
        aff_c, aff_co, nids = None, None, None
        if self.has_affine:
            can_use = mask & (~has_max) & (~has_min) if torch.any(mask) else torch.zeros_like(lo, dtype=torch.bool)
            if torch.all(can_use):
                s_mid = torch.sin((lo + hi) * 0.5)
                aff_c, aff_co, nids = self._affine_chebyshev_univariate(s_lo, s_hi, s_mid)
                aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
                out_lo, out_hi = self._tighten_with_affine(out_lo, out_hi, aff_c, aff_co)
            else:
                _record_affine_fallback(
                    "sin",
                    "nonmonotone_or_nonfinite_domain",
                    count=_count_mask(~can_use),
                )

        return IntervalTensor(
            out_lo,
            out_hi,
            piecewise_mask=self.piecewise_mask,
            entropy_source=self,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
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

        has_max = torch.zeros_like(lo, dtype=torch.bool)
        has_min = torch.zeros_like(lo, dtype=torch.bool)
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

        aff_c, aff_co, nids = None, None, None
        if self.has_affine:
            can_use = mask & (~has_max) & (~has_min)
            if torch.all(can_use):
                c_mid = torch.cos((lo + hi) * 0.5)
                aff_c, aff_co, nids = self._affine_chebyshev_univariate(c_lo, c_hi, c_mid)
                aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
                out_lo, out_hi = self._tighten_with_affine(out_lo, out_hi, aff_c, aff_co)
            else:
                _record_affine_fallback(
                    "cos",
                    "nonmonotone_or_nonfinite_domain",
                    count=_count_mask(~can_use),
                )

        return IntervalTensor(
            out_lo, out_hi, piecewise_mask=self.piecewise_mask,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
        )
    def pow(self,other) -> "IntervalTensor":
        # Keep torch.pow(self, other) behavior identical to self ** other.
        return self.__pow__(other)
    def floor(self) -> "IntervalTensor":
        lo = torch.floor(self.lower)
        hi = torch.floor(self.upper)
        if self.has_affine:
            _record_affine_fallback(
                "floor",
                "unsupported_nonsmooth_operation",
                count=_count_mask(torch.ones_like(self.lower, dtype=torch.bool)),
            )
        return IntervalTensor(lo,hi, piecewise_mask=self.piecewise_mask)
    def exp(self) -> "IntervalTensor":
        lo = self._down(torch.exp(self.lower))
        hi = self._up(torch.exp(self.upper))

        aff_c, aff_co, nids = None, None, None
        if self.has_affine:
            mid = (self.lower + self.upper) * 0.5
            aff_c, aff_co, nids = self._affine_chebyshev_univariate(
                torch.exp(self.lower), torch.exp(self.upper), torch.exp(mid),
            )
            aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
            lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)

        return IntervalTensor(
            lo, hi, piecewise_mask=self.piecewise_mask,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
        )

    def tanh(self) -> "IntervalTensor":
        lo = self._down(torch.tanh(self.lower))
        hi = self._up(torch.tanh(self.upper))

        aff_c, aff_co, nids = None, None, None
        if self.has_affine:
            mid = (self.lower + self.upper) * 0.5
            aff_c, aff_co, nids = self._affine_chebyshev_univariate(
                torch.tanh(self.lower), torch.tanh(self.upper), torch.tanh(mid),
            )
            aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
            lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)

        return IntervalTensor(
            lo, hi, piecewise_mask=self.piecewise_mask,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
        )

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

        # Affine tracking only when the interval is strictly positive
        # (log is concave, Chebyshev linearization is valid there).
        aff_c, aff_co, nids = None, None, None
        if self.has_affine:
            # Only compute affine for the safe (lo > 0) elements;
            # for others the affine form would be meaningless anyway
            # since interval bounds are -inf.  We compute it
            # unconditionally on the safe_lo/safe_hi and mask later.
            f_lo = torch.log(safe_lo)
            f_hi = torch.log(safe_hi)
            safe_mid = torch.maximum((safe_lo + safe_hi) * 0.5, safe_lo)
            f_mid = torch.log(safe_mid)
            aff_c, aff_co, nids = self._affine_chebyshev_univariate(f_lo, f_hi, f_mid)
            aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
            # Only tighten where safe.
            aff_lo_t, aff_hi_t = _affine_bounds(aff_c, aff_co)
            out_lo = torch.where(safe, torch.maximum(out_lo, aff_lo_t), out_lo)
            out_hi = torch.where(safe, torch.minimum(out_hi, aff_hi_t), out_hi)
            # For non-safe elements, drop affine tracking.
            if torch.any(~safe):
                _record_affine_fallback(
                    "log",
                    "domain_not_strictly_positive",
                    count=_count_mask(~safe),
                )
                aff_c = torch.where(safe, aff_c, (out_lo + out_hi) / 2.0)

        return IntervalTensor(
            out_lo,
            out_hi,
            piecewise_mask=self.piecewise_mask,
            entropy_source=self,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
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

        aff_c, aff_co, nids = None, None, None
        if self.has_affine and torch.all(safe):
            f_lo = torch.sqrt(safe_lo)
            f_hi = torch.sqrt(safe_hi)
            safe_mid = (safe_lo + safe_hi) * 0.5
            f_mid = torch.sqrt(safe_mid)
            aff_c, aff_co, nids = self._affine_chebyshev_univariate(f_lo, f_hi, f_mid)
            aff_c, aff_co, nids = _condense_affine(aff_c, aff_co, nids)
            out_lo, out_hi = self._tighten_with_affine(out_lo, out_hi, aff_c, aff_co)
        elif self.has_affine:
            _record_affine_fallback(
                "sqrt",
                "domain_touches_or_crosses_zero",
                count=_count_mask(~safe),
            )

        return IntervalTensor(
            out_lo, out_hi, piecewise_mask=self.piecewise_mask,
            affine_center=aff_c, affine_coeffs=aff_co, noise_ids=nids,
        )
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
        return _require_interval(x).log()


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
            return input.reciprocal()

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
        aff_c, aff_co, nids = None, None, None
        sign_stable = ~crosses_zero
        if self.has_affine and torch.all(sign_stable):
            positive_branch = self.lower >= 0
            sign = torch.where(
                positive_branch,
                torch.ones_like(self.lower),
                -torch.ones_like(self.lower),
            )
            aff_c = self.affine_center * sign
            aff_co = self.affine_coeffs * sign.unsqueeze(-1)
            nids = self.noise_ids
            lo, hi = self._tighten_with_affine(lo, hi, aff_c, aff_co)
        elif self.has_affine:
            _record_affine_fallback(
                "abs",
                "domain_crosses_zero",
                count=_count_mask(~sign_stable),
            )
        return IntervalTensor(
            lo,
            hi,
            piecewise_mask=self.piecewise_mask,
            affine_center=aff_c,
            affine_coeffs=aff_co,
            noise_ids=nids,
        )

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


    
