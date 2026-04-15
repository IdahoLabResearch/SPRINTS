"""Catalog of curated discrete MINLPLib examples."""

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


MINLPLIB_BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec("batchdes", "minlplib", "MBNLP", ("exp",), "equalities + inequalities", "batch-design benchmark with binary structure and reduced equalities"),
    #BenchmarkSpec("du-opt", "minlplib", "MIQP", tuple(), "inequalities", "medium-size mixed-integer quadratic benchmark"),
    BenchmarkSpec("ex1221", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "small mixed-binary benchmark"),
    BenchmarkSpec("ex1222", "minlplib", "MBNLP", ("exp",), "equalities + inequalities", "compact mixed-binary benchmark with exponential terms"),
    BenchmarkSpec("ex1223", "minlplib", "MBNLP", ("log", "sqr"), "equalities + inequalities", "mixed-binary log benchmark with quadratic couplings"),
    BenchmarkSpec("ex1223b", "minlplib", "MBNLP", ("log", "sqr"), "equalities + inequalities", "reduced mixed-binary nonlinear benchmark"),
    BenchmarkSpec("ex1224", "minlplib", "MBNLP", ("log",), "equalities + inequalities", "mixed-binary log-linked benchmark with compact bounds"),
    BenchmarkSpec("ex1225", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "binary expansion benchmark with nonlinear side constraints"),
    BenchmarkSpec("ex1226", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "small mixed-binary benchmark"),
    #BenchmarkSpec("ex1252", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "pump-configuration benchmark in the medium-size range"),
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
    #BenchmarkSpec("supplychain", "minlplib", "MBQCP", tuple(), "equalities + inequalities", "stochastic supply-chain design benchmark with mixed-binary structure"),
    BenchmarkSpec("synthes1", "minlplib", "MBNLP", ("log",), "inequalities", "process-synthesis benchmark with binary structure and logarithmic terms"),
    BenchmarkSpec("tln2", "minlplib", "MIQCP", tuple(), "equalities + inequalities", "trim-loss minimization benchmark with mixed-integer quadratic constraints"),
    #BenchmarkSpec("tspn05", "minlplib", "MBNLP", ("mul", "sqrt", "sqr"), "equalities + inequalities", "traveling-salesman-with-neighborhoods benchmark with 20 variables"),
    #BenchmarkSpec("tspn08", "minlplib", "MBNLP", ("mul", "sqrt", "sqr"), "equalities + inequalities", "larger traveling-salesman-with-neighborhoods benchmark"),
    BenchmarkSpec("sep1", "minlplib", "MBQCP", tuple(), "equalities + inequalities", "medium-size separation benchmark with mixed-binary quadratic constraints"),
)

BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = MINLPLIB_BENCHMARK_SPECS


@lru_cache(maxsize=1)
def load_curated_benchmarks() -> tuple[LoadedMinlplibProblem, ...]:
    return tuple(
        load_minlplib_problem(
            name=spec.name,
            problem_type=spec.problem_type,
            objective_operands=spec.objective_operands,
        )
        for spec in MINLPLIB_BENCHMARK_SPECS
    )


def benchmark_by_name(name: str) -> LoadedMinlplibProblem:
    for benchmark in load_curated_benchmarks():
        if benchmark.name == name:
            return benchmark
    raise KeyError(f"Unknown benchmark {name!r}.")
