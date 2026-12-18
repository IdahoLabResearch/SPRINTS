"""Catalog of curated discrete MINLPLib examples."""
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from minlp_examples.adapter import LoadedMinlplibProblem, load_minlplib_problem


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    source_family: str
    problem_type: str
    objective_operands: tuple[str, ...]
    constraint_profile: str
    note: str
    substitution_strategy: str = "default"


MINLPLIB_BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = (
    #BenchmarkSpec("batch_nc", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "medium-size batch-plant design benchmark with binary structure"),
    BenchmarkSpec("batchdes", "minlplib", "MBNLP", ("exp",), "equalities + inequalities", "batch-design benchmark with binary structure and reduced equalities"),
    #BenchmarkSpec("du-opt", "minlplib", "MIQP", tuple(), "inequalities", "medium-size mixed-integer quadratic benchmark"),
    #BenchmarkSpec("du-opt5", "minlplib", "MIQP", tuple(), "inequalities", "20-variable mixed-integer quadratic benchmark"),
    BenchmarkSpec("ex1221", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "small mixed-binary benchmark"),
    BenchmarkSpec("ex1222", "minlplib", "MBNLP", ("exp",), "equalities + inequalities", "compact mixed-binary benchmark with exponential terms"),
    BenchmarkSpec("ex1223", "minlplib", "MBNLP", ("log", "sqr"), "equalities + inequalities", "mixed-binary log benchmark with quadratic couplings"),
    BenchmarkSpec("ex1223b", "minlplib", "MBNLP", ("log", "sqr"), "equalities + inequalities", "reduced mixed-binary nonlinear benchmark"),
    BenchmarkSpec("ex1224", "minlplib", "MBNLP", ("log",), "equalities + inequalities", "mixed-binary log-linked benchmark with compact bounds"),
    BenchmarkSpec("ex1225", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "binary expansion benchmark with nonlinear side constraints"),
    BenchmarkSpec("ex1226", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "small mixed-binary benchmark"),
    BenchmarkSpec("ex1263a", "minlplib", "MIQCP", tuple(), "inequalities", "24-variable mixed-integer quadratically constrained benchmark"),
    BenchmarkSpec("ex1264a", "minlplib", "MIQCP", tuple(), "inequalities", "24-variable mixed-integer quadratically constrained benchmark"),
    #BenchmarkSpec("ex1265a", "minlplib", "MIQCP", tuple(), "inequalities", "35-variable trim-loss style benchmark with binary and integer decisions"),
    #BenchmarkSpec("ex1266a", "minlplib", "MIQCP", tuple(), "inequalities", "48-variable mixed-integer quadratically constrained benchmark"),
    #BenchmarkSpec("flay03m", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "medium-size facility-layout benchmark"),
    #BenchmarkSpec("flay04m", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "larger facility-layout benchmark"),
    BenchmarkSpec("gbd", "minlplib", "MBQP", tuple(), "inequalities", "classical generalized-Benders-style mixed-binary quadratic benchmark"),
    BenchmarkSpec("gear", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer gear-train design benchmark"),
    BenchmarkSpec("gear3", "minlplib", "MINLP", tuple(), "inequalities", "gear-train design variant with integer gears and continuous auxiliaries"),
    BenchmarkSpec("hmittelman", "minlplib", "BNLP", tuple(), "inequalities", "pure binary polynomial benchmark"),
    BenchmarkSpec("nvs01", "minlplib", "MINLP", ("mul", "sqrt", "sqr", "div"), "equalities + inequalities", "small mixed-integer benchmark with square-root and division terms"),
    BenchmarkSpec("nvs02", "minlplib", "MIQCQP", tuple(), "inequalities", "mixed-integer quadratically constrained benchmark"),
    BenchmarkSpec("nvs04", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer polynomial benchmark"),
    BenchmarkSpec("nvs06", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer signomial benchmark"),
    BenchmarkSpec("nvs16", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer polynomial benchmark"),
    BenchmarkSpec("nvs21", "minlplib", "MINLP", tuple(), "equalities + inequalities", "small mixed-integer polynomial benchmark"),
    BenchmarkSpec("prob10", "minlplib", "MINLP", ("sin", "sqr"), "inequalities", "compact mixed-integer trigonometric benchmark"),
    BenchmarkSpec("st_e13", "minlplib", "MBQCP", tuple(), "inequalities", "two-variable mixed-binary quadratically constrained example"),
    BenchmarkSpec("st_e27", "minlplib", "MBQP", tuple(), "inequalities", "small mixed-binary quadratic program with coupled linear constraints"),
    BenchmarkSpec("st_e36", "minlplib", "MINLP", ("mul", "exp"), "inequalities", "two-variable mixed-integer exponential benchmark"),
    BenchmarkSpec("st_e38", "minlplib", "MINLP", tuple(), "inequalities", "small mixed-integer polynomial benchmark with coupled constraints"),
    BenchmarkSpec("st_test8", "minlplib", "IQP", tuple(), "inequalities", "24-variable pure-integer quadratic benchmark"),
    BenchmarkSpec("st_testgr3", "minlplib", "IQP", tuple(), "inequalities", "20-variable pure-integer quadratic benchmark"),
    #BenchmarkSpec("supplychain", "minlplib", "MBQCP", tuple(), "equalities + inequalities", "stochastic supply-chain design benchmark with mixed-binary structure"),
    BenchmarkSpec("synthes1", "minlplib", "MBNLP", ("log",), "inequalities", "process-synthesis benchmark with binary structure and logarithmic terms"),
    BenchmarkSpec("tln2", "minlplib", "MIQCP", tuple(), "equalities + inequalities", "trim-loss minimization benchmark with mixed-integer quadratic constraints"),
    #BenchmarkSpec("tln4", "minlplib", "MIQCP", tuple(), "inequalities", "24-variable trim-loss minimization benchmark"),
    #BenchmarkSpec("tln5", "minlplib", "MIQCP", tuple(), "inequalities", "35-variable trim-loss minimization benchmark"),
    #BenchmarkSpec("tln6", "minlplib", "MIQCP", tuple(), "inequalities", "48-variable trim-loss minimization benchmark"),
    #BenchmarkSpec("tloss", "minlplib", "MIQCP", tuple(), "inequalities", "48-variable trim-loss benchmark with mixed-integer structure"),
    #BenchmarkSpec("tspn05", "minlplib", "MBNLP", ("mul", "sqrt", "sqr"), "equalities + inequalities", "traveling-salesman-with-neighborhoods benchmark with 20 variables"),
    #BenchmarkSpec("tspn08", "minlplib", "MBNLP", ("mul", "sqrt", "sqr"), "equalities + inequalities", "larger traveling-salesman-with-neighborhoods benchmark"),
    BenchmarkSpec("sep1", "minlplib", "MBQCP", tuple(), "equalities + inequalities", "medium-size separation benchmark with mixed-binary quadratic constraints"),
)

BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = MINLPLIB_BENCHMARK_SPECS
_BENCHMARK_SPEC_BY_NAME = {spec.name: spec for spec in BENCHMARK_SPECS}


def benchmark_spec_by_name(name: str) -> BenchmarkSpec:
    try:
        return _BENCHMARK_SPEC_BY_NAME[name]
    except KeyError as exc:
        raise KeyError(f"Unknown benchmark {name!r}.") from exc


@lru_cache(maxsize=None)
def _load_benchmark(name: str) -> LoadedMinlplibProblem:
    spec = benchmark_spec_by_name(name)
    return load_minlplib_problem(
        name=spec.name,
        problem_type=spec.problem_type,
        objective_operands=spec.objective_operands,
        substitution_strategy=spec.substitution_strategy,
    )


@lru_cache(maxsize=1)
def load_curated_benchmarks() -> tuple[LoadedMinlplibProblem, ...]:
    return tuple(_load_benchmark(spec.name) for spec in MINLPLIB_BENCHMARK_SPECS)


def benchmark_by_name(name: str) -> LoadedMinlplibProblem:
    return _load_benchmark(name)
