"""Benchmark helpers for comparing certified lower-bound constructions."""

import torch

from utils import (
    compute_interval_lower_bounds,
    compute_mc_lower_bounds,
    compute_mc_lower_bounds_single_cut,
    feasibility_via_points,
)


def benchmark_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost,
    *,
    constraints=None,
    max_constraint_violation: float = 0.0,
    num_cut_points: int = 3,
    mc_bundle_size: int = 8,
    sp_function=None,
    sp_symbols=None,
    npoints: int = 4096,
    point_chunk_size: int | None = None,
):
    """Compare interval, legacy McCormick, bundle McCormick, and hybrid bounds."""
    interval_bounds = compute_interval_lower_bounds(lower, upper, interval_cost)
    legacy_bounds, _, _ = compute_mc_lower_bounds_single_cut(
        lower,
        upper,
        interval_cost,
        num_cut_points=num_cut_points,
    )
    bundle_bounds = compute_mc_lower_bounds(
        lower,
        upper,
        interval_cost,
        num_cut_points=num_cut_points,
        mc_bundle_size=mc_bundle_size,
    )

    hybrid_bounds = None
    if sp_function is not None and sp_symbols is not None:
        hybrid_bounds = compute_mc_lower_bounds(
            lower,
            upper,
            interval_cost,
            num_cut_points=num_cut_points,
            mc_bundle_size=mc_bundle_size,
            sp_function=sp_function,
            sp_symbols=sp_symbols,
        )

    incumbent_point = feasibility_via_points(
        lower,
        upper,
        constraints,
        interval_cost,
        npoints=npoints,
        max_constraint_violation=max_constraint_violation,
        point_chunk_size=point_chunk_size,
    )
    incumbent_value = None
    if not isinstance(incumbent_point, int):
        incumbent_value = interval_cost(incumbent_point)

    def _summarize(bounds: torch.Tensor):
        summary = {
            "bounds": bounds,
            "improved_vs_legacy_fraction": float((bounds > legacy_bounds).double().mean().item()),
        }
        if incumbent_value is not None:
            gap = incumbent_value - bounds
            summary["relaxation_gap"] = gap
            summary["active_box_count"] = int(torch.sum(bounds <= incumbent_value).item())
        else:
            summary["relaxation_gap"] = None
            summary["active_box_count"] = None
        return summary

    results = {
        "interval": _summarize(interval_bounds),
        "legacy_mccormick": {
            "bounds": legacy_bounds,
            "improved_vs_legacy_fraction": 0.0,
            "relaxation_gap": None if incumbent_value is None else incumbent_value - legacy_bounds,
            "active_box_count": None
            if incumbent_value is None
            else int(torch.sum(legacy_bounds <= incumbent_value).item()),
        },
        "bundle_mccormick": _summarize(bundle_bounds),
        "incumbent_point": incumbent_point,
        "incumbent_value": incumbent_value,
    }
    if hybrid_bounds is not None:
        results["hybrid_mccormick"] = _summarize(hybrid_bounds)
    return results
