import pytest
import torch

from minlp_examples.catalog import BENCHMARK_SPECS, benchmark_by_name, load_curated_benchmarks


torch.set_default_dtype(torch.float64)


def test_minlp_examples_catalog_is_self_consistent():
    loaded = load_curated_benchmarks()

    assert len(BENCHMARK_SPECS) > 0
    assert len(loaded) == len(BENCHMARK_SPECS)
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
        "batchdes": ("x17", "x18", "x19", "b7", "b8", "b9"),
        "ex1221": ("x1", "x2"),
        "ex1223": ("x4", "x5", "x6", "x7"),
        "ex1224": ("x1", "x2"),
        "ex1225": ("x1", "x2"),
        "ex1226": ("x2",),
        "ex1252": (
            "x16",
            "x17",
            "x18",
            "x25",
            "x26",
            "x27",
            "x34",
            "x35",
            "x36",
        ),
        "ex1252a": tuple(),
        "flay03m": ("b24", "b25", "b26"),
        "flay04m": ("b37", "b38", "b39", "b40", "b41", "b42"),
        "gear3": ("x1", "x2", "x3", "x4"),
        "nvs02": ("x6", "x7", "x8"),
        "sep1": (
            "x7",
            "x8",
            "x9",
            "x10",
            "x11",
            "x12",
            "x13",
            "x14",
            "x15",
            "x16",
            "x17",
            "x18",
            "x19",
            "x20",
            "x21",
            "x22",
            "x23",
            "x24",
            "x1",
            "x2",
            "x3",
            "x4",
        ),
        "supplychain": ("x3", "x6", "x9", "x12", "x15", "x18"),
        "tspn05": ("b14", "b17", "b19", "b20", "b18"),
        "tspn08": ("b23", "b29", "b34", "b38", "b41", "b43", "b44", "b42"),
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


def test_ex1252_avoids_nonlinear_continuous_substitutions():
    for name in ("ex1252", "ex1252a"):
        benchmark = benchmark_by_name(name)
        substituted_variables = tuple(
            item.variable_name for item in benchmark.equality_substitutions
        )
        expressions = tuple(item.expression for item in benchmark.equality_substitutions)

        assert "x1" not in substituted_variables
        assert "x7" not in substituted_variables
        assert "x10" not in substituted_variables
        assert "x11" not in substituted_variables
        assert "x12" not in substituted_variables
        assert all("sqrt(" not in expression for expression in expressions)
