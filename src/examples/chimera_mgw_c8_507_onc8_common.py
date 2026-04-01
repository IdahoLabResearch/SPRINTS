"""Shared helpers for the MINLPLib Chimera max-cut benchmarks."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import torch
import pyomo
from pyomo.environ import Binary, ConcreteModel, Objective, RangeSet, Var, maximize, value

from interval_analysis import IntervalTensor
from utilities.utils import stack_symbolic_outputs

_DATA_PATH = Path(__file__).with_name("chimera_mgw_c8_507_onc8_data.json")

with _DATA_PATH.open("r", encoding="utf-8") as handle:
    _DATA = json.load(handle)

NUM_VARIABLES = int(_DATA["num_variables"])
NUM_EDGES = int(_DATA["num_edges"])
VARIABLE_NAMES = tuple(f"b{i}" for i in range(1, NUM_VARIABLES + 1))
INTEGER_INDICES = tuple(range(NUM_VARIABLES))
LOWER_BOUNDS = tuple(0.0 for _ in range(NUM_VARIABLES))
UPPER_BOUNDS = tuple(1.0 for _ in range(NUM_VARIABLES))


def instance_data(instance_suffix: str) -> dict:
    try:
        return _DATA["instances"][instance_suffix]
    except KeyError as exc:
        raise ValueError(f"Unsupported Chimera instance suffix: {instance_suffix!r}") from exc


def _decode_bytes(encoded: str) -> bytes:
    return zlib.decompress(base64.b85decode(encoded.encode("ascii")))


@lru_cache(maxsize=1)
def _decoded_edge_lists() -> tuple[tuple[int, ...], tuple[int, ...]]:
    raw = _decode_bytes(_DATA["edges_b85"])
    values = struct.unpack("<" + "H" * (len(raw) // 2), raw)
    sources = tuple(int(value) for value in values[0::2])
    targets = tuple(int(value) for value in values[1::2])
    return sources, targets


@lru_cache(maxsize=None)
def _decoded_sign_mask(encoded_signs: str) -> tuple[bool, ...]:
    raw = _decode_bytes(encoded_signs)
    packed = int.from_bytes(raw, "little")
    return tuple(bool((packed >> edge_idx) & 1) for edge_idx in range(NUM_EDGES))


@lru_cache(maxsize=None)
def _signed_edge_lists(encoded_signs: str) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    sources, targets = _decoded_edge_lists()
    mask = _decoded_sign_mask(encoded_signs)
    positive_edges = tuple((src, dst) for src, dst, is_positive in zip(sources, targets, mask) if is_positive)
    negative_edges = tuple((src, dst) for src, dst, is_positive in zip(sources, targets, mask) if not is_positive)
    return positive_edges, negative_edges


@lru_cache(maxsize=None)
def _signed_edge_tensors(encoded_signs: str, device_name: str) -> tuple[torch.Tensor, ...]:
    device = torch.device(device_name)
    sources, targets = _decoded_edge_lists()
    source_tensor = torch.tensor(sources, dtype=torch.long, device=device)
    target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
    positive_mask = torch.tensor(_decoded_sign_mask(encoded_signs), dtype=torch.bool, device=device)
    negative_mask = ~positive_mask
    return (
        source_tensor[positive_mask],
        target_tensor[positive_mask],
        source_tensor[negative_mask],
        target_tensor[negative_mask],
    )


def build_binary_solution(
    one_indices: Sequence[int],
    *,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    solution = torch.zeros(NUM_VARIABLES, dtype=dtype, device=device)
    if len(one_indices) > 0:
        solution[list(one_indices)] = 1.0
    return solution


def _take_interval_rows(values: IntervalTensor, row_indices: torch.Tensor) -> IntervalTensor:
    return IntervalTensor(
        values.lower.index_select(0, row_indices),
        values.upper.index_select(0, row_indices),
    )


def _sum_interval_terms(values: IntervalTensor) -> IntervalTensor:
    return IntervalTensor(values.lower.sum(dim=0), values.upper.sum(dim=0))


def chimera_minimization_objective(x, *, encoded_signs: str):
    """Return the negated official MAX-CUT objective for minimization."""
    if isinstance(x, torch.Tensor):
        return chimera_minimization_objective_tensor(x, encoded_signs=encoded_signs)
    if isinstance(x, IntervalTensor):
        return chimera_minimization_objective_interval(x, encoded_signs=encoded_signs)

    packed = stack_symbolic_outputs(x, x)
    if isinstance(packed, torch.Tensor):
        return chimera_minimization_objective_tensor(packed, encoded_signs=encoded_signs)
    if isinstance(packed, IntervalTensor):
        return chimera_minimization_objective_interval(packed, encoded_signs=encoded_signs)
    raise TypeError(f"Unsupported input type for Chimera objective: {type(x)!r}")


def chimera_minimization_objective_tensor(
    x: torch.Tensor,
    *,
    encoded_signs: str,
) -> torch.Tensor:
    positive_sources, positive_targets, negative_sources, negative_targets = _signed_edge_tensors(
        encoded_signs,
        str(x.device),
    )
    if x.ndim == 1:
        positive_terms = x.index_select(0, positive_sources) * (1.0 - x.index_select(0, positive_targets))
        negative_terms = x.index_select(0, negative_sources) * (1.0 - x.index_select(0, negative_targets))
        return negative_terms.sum() - positive_terms.sum()
    if x.ndim == 2:
        positive_terms = x.index_select(0, positive_sources) * (1.0 - x.index_select(0, positive_targets))
        negative_terms = x.index_select(0, negative_sources) * (1.0 - x.index_select(0, negative_targets))
        return negative_terms.sum(dim=0) - positive_terms.sum(dim=0)
    raise ValueError(
        f"`chimera_minimization_objective_tensor` expects shape (dim,) or (dim, batch), got {tuple(x.shape)}."
    )


def chimera_minimization_objective_interval(
    x: IntervalTensor,
    *,
    encoded_signs: str,
) -> IntervalTensor:
    positive_sources, positive_targets, negative_sources, negative_targets = _signed_edge_tensors(
        encoded_signs,
        str(x.lower.device),
    )
    positive_terms = _take_interval_rows(x, positive_sources) * (1.0 - _take_interval_rows(x, positive_targets))
    negative_terms = _take_interval_rows(x, negative_sources) * (1.0 - _take_interval_rows(x, negative_targets))
    return _sum_interval_terms(negative_terms) - _sum_interval_terms(positive_terms)


def build_reference_pyomo_model(
    *,
    model_name: str,
    encoded_signs: str,
) -> ConcreteModel:
    positive_edges, negative_edges = _signed_edge_lists(encoded_signs)
    model = ConcreteModel(name=model_name)
    model.vertex_index = RangeSet(0, NUM_VARIABLES - 1)
    model.b = Var(model.vertex_index, within=Binary, bounds=(0, 1), initialize=0)
    positive_expr = sum(model.b[src] * (1 - model.b[dst]) for src, dst in positive_edges)
    negative_expr = sum(model.b[src] * (1 - model.b[dst]) for src, dst in negative_edges)
    model.obj = Objective(expr=positive_expr - negative_expr, sense=maximize)
    return model


def assign_solution_to_pyomo_model(
    model: ConcreteModel,
    solution: Sequence[float] | torch.Tensor,
) -> None:
    values_seq = solution.detach().cpu().tolist() if isinstance(solution, torch.Tensor) else list(solution)
    if len(values_seq) != NUM_VARIABLES:
        raise ValueError(f"Expected {NUM_VARIABLES} values, got {len(values_seq)}")
    for idx, value_scalar in enumerate(values_seq):
        model.b[idx].set_value(float(value_scalar))


def evaluate_reference_pyomo_objective(
    *,
    encoded_signs: str,
    solution: Sequence[float] | torch.Tensor,
    model_name: str,
) -> float:
    model = build_reference_pyomo_model(model_name=model_name, encoded_signs=encoded_signs)
    assign_solution_to_pyomo_model(model, solution)
    return float(value(model.obj))
