# Curated Discrete MINLPLib Selection
#Copyright 2026, Battelle Energy Alliance, LLC, ALL RIGHTS RESERVED
This file documents the active adapter-backed MINLPLib catalog on the current branch.

The source of truth is the uncommented `BenchmarkSpec(...)` list in [`catalog.py`](catalog.py). If this file and `catalog.py` ever disagree, `catalog.py` wins.

## Selection Criteria

- Official MINLPLib `py` export available.
- Scalar-variable Pyomo export accepted by the local adapter.
- Finite variable bounds present after loading.
- Expression operators supported by the current interval backend.
- Local `load_minlplib_problem(...)` check completed successfully.

## Active Curated Set

The current curated set contains 30 bounded discrete or mixed-discrete MINLPLib instances:

- Pure integer and binary:
  `gear`, `hmittelman`, `nvs04`, `nvs06`, `nvs16`, `st_test8`, `st_testgr3`
- Mixed-binary NLP and QP:
  `batchdes`, `ex1221`, `ex1222`, `ex1223`, `ex1223b`, `ex1224`, `ex1225`, `ex1226`, `gbd`, `sep1`, `st_e13`, `st_e27`, `synthes1`
- Mixed-integer nonlinear and quadratic:
  `ex1263a`, `ex1264a`, `gear3`, `nvs01`, `nvs02`, `nvs21`, `prob10`, `st_e36`, `st_e38`, `tln2`

## How To Use

Run one benchmark:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark gear
```

Run several benchmarks with shared solver settings:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark batchdes nvs04 st_test8 --bound-method affine
```

Print benchmark metadata without solving:

```bash
PYTHONPATH=src python -m minlp_examples.main --benchmark gear --skip-optimize
```

List the currently active benchmark names:

```bash
PYTHONPATH=src python -m minlp_examples.main --list
```

## Currently Inactive Candidates

These models remain in comments or repository history but are not part of the active curated catalog on this branch:

- `batch_nc`
- `du-opt`
- `du-opt5`
- `ex1265a`
- `ex1266a`
- `flay03m`
- `flay04m`
- `supplychain`
- `tln4`
- `tln5`
- `tln6`
- `tloss`
- `tspn05`
- `tspn08`

## Representative Source Links

- `batchdes`: <https://www.minlplib.org/batchdes.html>
- `ex1221`: <https://www.minlplib.org/ex1221.html>
- `ex1222`: <https://www.minlplib.org/ex1222.html>
- `ex1223`: <https://www.minlplib.org/ex1223.html>
- `ex1223b`: <https://www.minlplib.org/ex1223b.html>
- `ex1224`: <https://www.minlplib.org/ex1224.html>
- `ex1225`: <https://www.minlplib.org/ex1225.html>
- `ex1226`: <https://www.minlplib.org/ex1226.html>
- `ex1263a`: <https://www.minlplib.org/ex1263a.html>
- `ex1264a`: <https://www.minlplib.org/ex1264a.html>
- `gbd`: <https://www.minlplib.org/gbd.html>
- `gear`: <https://www.minlplib.org/gear.html>
- `gear3`: <https://www.minlplib.org/gear3.html>
- `hmittelman`: <https://www.minlplib.org/hmittelman.html>
- `nvs01`: <https://www.minlplib.org/nvs01.html>
- `nvs02`: <https://www.minlplib.org/nvs02.html>
- `nvs04`: <https://www.minlplib.org/nvs04.html>
- `nvs06`: <https://www.minlplib.org/nvs06.html>
- `nvs16`: <https://www.minlplib.org/nvs16.html>
- `nvs21`: <https://www.minlplib.org/nvs21.html>
- `prob10`: <https://www.minlplib.org/prob10.html>
- `sep1`: <https://www.minlplib.org/sep1.html>
- `st_e13`: <https://www.minlplib.org/st_e13.html>
- `st_e27`: <https://www.minlplib.org/st_e27.html>
- `st_e36`: <https://www.minlplib.org/st_e36.html>
- `st_e38`: <https://www.minlplib.org/st_e38.html>
- `st_test8`: <https://www.minlplib.org/st_test8.html>
- `st_testgr3`: <https://www.minlplib.org/st_testgr3.html>
- `synthes1`: <https://www.minlplib.org/synthes1.html>
- `tln2`: <https://www.minlplib.org/tln2.html>

## Notes

- Some official `p1.sol` points are exact objective witnesses but not strict feasibility witnesses for every local normalized inequality in the reduced representation. The catalog tests document those exclusions explicitly.
- Additional medium-size models were screened during earlier curation passes, but the active set is intentionally narrower than the historical superset so the shipped workflow matches what is maintained and tested now.
