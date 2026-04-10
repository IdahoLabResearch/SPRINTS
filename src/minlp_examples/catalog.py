"""Catalog of curated MINLPLib and CEC 2006 examples."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from minlp_examples.adapter import LoadedMinlplibProblem, load_minlplib_problem
from minlp_examples.cec2006 import load_cec2006_benchmarks, load_cec2006_problem


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    source_family: str
    problem_type: str
    objective_operands: tuple[str, ...]
    constraint_profile: str
    note: str


MINLPLIB_BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec("st_e41", "minlplib", "NLP", ("power", "mul", "sqr"), "inequalities", "bounded continuous benchmark with coupled nonlinear inequalities"),
    BenchmarkSpec("ex1224", "minlplib", "MBNLP", ("mul",), "equalities + inequalities", "mixed-binary log-linked benchmark with compact bounds"),
    BenchmarkSpec("batchdes", "minlplib", "MBNLP", ("exp",), "equalities + inequalities", "batch-design benchmark with binary structure and reduced equalities"),
    BenchmarkSpec("ex1221", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "small mixed-binary benchmark"),
    BenchmarkSpec("ex1223b", "minlplib", "MBNLP", ("log", "sqr"), "equalities + inequalities", "small mixed-binary nonlinear benchmark"),
    BenchmarkSpec("ex1225", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "binary expansion benchmark with fractional powers"),
    BenchmarkSpec("ex1226", "minlplib", "MBNLP", tuple(), "equalities + inequalities", "small mixed-binary benchmark"),
    BenchmarkSpec("nvs01", "minlplib", "MINLP", ("mul", "sqrt", "sqr", "div"), "equalities + inequalities", "small mixed-integer benchmark"),
    BenchmarkSpec("nvs04", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer polynomial benchmark"),
    BenchmarkSpec("nvs06", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer signomial benchmark"),
    BenchmarkSpec("nvs16", "minlplib", "INLP", tuple(), "unconstrained", "pure-integer polynomial benchmark"),
    BenchmarkSpec("nvs21", "minlplib", "MINLP", tuple(), "equalities + inequalities", "small mixed-integer polynomial benchmark"),
    BenchmarkSpec("hmittelman", "minlplib", "BNLP", tuple(), "inequalities", "pure binary polynomial benchmark"),
    BenchmarkSpec("ex4_1_1", "minlplib", "NLP", tuple(), "unconstrained", "one-dimensional polynomial benchmark"),
    BenchmarkSpec("ex4_1_2", "minlplib", "NLP", tuple(), "unconstrained", "one-dimensional polynomial benchmark"),
    BenchmarkSpec("ex4_1_3", "minlplib", "NLP", tuple(), "unconstrained", "one-dimensional polynomial benchmark"),
    BenchmarkSpec("ex7_2_2", "minlplib", "NLP", tuple(), "equalities + inequalities", "small constrained continuous benchmark"),
    BenchmarkSpec("ex7_2_3", "minlplib", "NLP", tuple(), "equalities + inequalities", "small constrained continuous benchmark"),
    BenchmarkSpec("ex7_2_4", "minlplib", "NLP", tuple(), "equalities + inequalities", "small constrained signomial benchmark"),
)

CEC2006_BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = tuple(
    BenchmarkSpec(
        f"g{i:02d}",
        "cec2006",
        "NLP",
        tuple(),
        "mixed equalities/inequalities" if i in {3, 5, 11, 13, 14, 15, 17, 20, 21, 22, 23} else ("equalities" if i in {3, 11, 13, 14, 15, 17} else ("inequalities" if i not in {19, 20, 21, 22, 23} else "equalities + inequalities")),
        "CEC 2006 constrained benchmark from the special session test suite",
    )
    for i in range(1, 25)
)

BENCHMARK_SPECS: tuple[BenchmarkSpec, ...] = MINLPLIB_BENCHMARK_SPECS + CEC2006_BENCHMARK_SPECS


@lru_cache(maxsize=1)
def load_curated_benchmarks() -> tuple[LoadedMinlplibProblem, ...]:
    minlplib = tuple(
        load_minlplib_problem(
            name=spec.name,
            problem_type=spec.problem_type,
            objective_operands=spec.objective_operands,
        )
        for spec in MINLPLIB_BENCHMARK_SPECS
    )
    return minlplib + load_cec2006_benchmarks()


def benchmark_by_name(name: str) -> LoadedMinlplibProblem:
    if name.startswith("g") and len(name) == 3 and name[1:].isdigit():
        return load_cec2006_problem(name)
    for benchmark in load_curated_benchmarks():
        if benchmark.name == name:
            return benchmark
    raise KeyError(f"Unknown benchmark {name!r}.")
