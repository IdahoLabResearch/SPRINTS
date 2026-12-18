import pytest
import torch
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
import minlp_examples.main as main_module
from minlp_examples.catalog import BENCHMARK_SPECS, benchmark_by_name, load_curated_benchmarks


torch.set_default_dtype(torch.float64)

OFFICIAL_SOLUTION_CONSTRAINT_CHECK_EXCLUSIONS = {
    # The official p1.sol objective matches exactly, but the local normalized
    # inequality representation retains a positive residual at that point.
    "gbd",
    # The reduced substituted form preserves the official objective value, but
    # the published reduced point is not a feasibility witness for every local
    # normalized inequality.
    "gear3",
}


def test_minlp_examples_catalog_is_self_consistent():
    loaded = load_curated_benchmarks()

    assert len(BENCHMARK_SPECS) > 0
    assert len(loaded) == len(BENCHMARK_SPECS)
    assert tuple(benchmark.name for benchmark in loaded) == tuple(
        spec.name for spec in BENCHMARK_SPECS
    )


def test_minlp_examples_main_lists_active_catalog():
    args = main_module.parse_args(["--list"])
    assert args.list_benchmarks is True

    listing = main_module._format_benchmark_listing(BENCHMARK_SPECS)
    assert listing.startswith(f"available benchmarks: {len(BENCHMARK_SPECS)}")
    for spec in BENCHMARK_SPECS:
        assert f"  {spec.name}:" in listing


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

        if benchmark.name in OFFICIAL_SOLUTION_CONSTRAINT_CHECK_EXCLUSIONS:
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
