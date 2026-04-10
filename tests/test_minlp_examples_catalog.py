import pytest
import torch

from minlp_examples.catalog import BENCHMARK_SPECS, load_curated_benchmarks


torch.set_default_dtype(torch.float64)


def test_minlp_examples_catalog_contains_43_curated_benchmarks():
    loaded = load_curated_benchmarks()

    assert len(BENCHMARK_SPECS) == 43
    assert len(loaded) == 43
    assert tuple(benchmark.name for benchmark in loaded) == tuple(
        spec.name for spec in BENCHMARK_SPECS
    )


def test_minlp_examples_official_solution_files_match_curated_models():
    for benchmark in load_curated_benchmarks():
        assert benchmark.known_solution_values is not None
        point = torch.tensor(benchmark.known_solution_values, dtype=torch.float64)
        value = benchmark.interval_cost(point)

        assert benchmark.known_minimization_objective is not None
        assert value.item() == pytest.approx(
            benchmark.known_minimization_objective,
            rel=0.0,
            abs=1e-9,
        )

        if benchmark.constraints is None:
            continue

        constraint_values = benchmark.constraints(point)
        tolerance = 2e-4 if benchmark.name.startswith("g") else 1e-8
        assert torch.max(constraint_values).item() <= tolerance


def test_minlp_examples_equality_substitutions_reconstruct_reference_points():
    expected = {
        "batchdes": ("x17", "x18", "x19"),
        "ex1221": ("x1", "x2"),
        "ex1224": ("x1", "x2"),
        "ex1225": ("x1", "x2"),
        "ex1226": ("x2",),
        "ex7_2_2": ("x1", "x2", "x3", "x4"),
    }

    for benchmark in load_curated_benchmarks():
        actual = tuple(item.variable_name for item in benchmark.equality_substitutions)
        assert actual == expected.get(benchmark.name, tuple())

        if not actual:
            assert benchmark.known_solution_values is not None
            assert benchmark.known_full_solution_values is not None
            assert len(benchmark.known_solution_values) == len(benchmark.known_full_solution_values)
            continue

        assert benchmark.known_solution_values is not None
        assert benchmark.known_full_solution_values is not None
        reduced_point = torch.tensor(benchmark.known_solution_values, dtype=torch.float64)
        reconstructed = benchmark.reconstruct_full_point(reduced_point)
        full_point = torch.tensor(benchmark.known_full_solution_values, dtype=torch.float64)
        assert torch.max(torch.abs(reconstructed - full_point)).item() <= 1e-8
