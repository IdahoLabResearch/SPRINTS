# Curated Discrete MINLPLib Selection

This suite keeps the benchmark set focused on problems that are a good fit for the current GPU interval lower-bounding pipeline.

Selection criteria:

- Official MINLPLib `py` export available.
- Scalar-variable Pyomo export accepted by the local adapter.
- Finite variable bounds present after loading.
- Expression operators supported by the interval backend.
- Local `load_minlplib_problem(...)` check completed successfully.

The current curated set contains 47 discrete or mixed-discrete MINLPLib instances:

- Pure integer and binary:
  `gear`, `hmittelman`, `nvs04`, `nvs06`, `nvs16`, `st_test8`, `st_testgr3`
- Mixed-binary NLP / QP:
  `batchdes`, `batch_nc`, `ex1221`, `ex1222`, `ex1223`, `ex1223b`, `ex1224`, `ex1225`, `ex1226`, `ex1252`, `ex1252a`, `flay03m`, `flay04m`, `gbd`, `sep1`, `st_e13`, `st_e27`, `supplychain`, `synthes1`, `tspn05`, `tspn08`
- Mixed-integer nonlinear / quadratic:
  `du-opt`, `du-opt5`, `ex1263a`, `ex1264a`, `ex1265a`, `ex1266a`, `gear3`, `nvs01`, `nvs02`, `nvs21`, `prob10`, `st_e36`, `st_e38`, `tln2`, `tln4`, `tln5`, `tln6`, `tloss`, `tltr`

The new 20-50 variable additions that passed the current adapter and interval-root checks are:

- `batch_nc`
- `du-opt5`
- `ex1252a`
- `ex1263a`
- `ex1264a`
- `ex1265a`
- `ex1266a`
- `st_test8`
- `st_testgr3`
- `tln4`
- `tln5`
- `tln6`
- `tloss`
- `tltr`

These are also the additions most likely to benefit from affine-tracked interval bounds, because they are dominated by quadratic, polynomial, or repeated-variable algebra rather than purely transcendental structure.

Representative source links:

- `batchdes`: <https://www.minlplib.org/batchdes.html>
- `batch_nc`: <https://www.minlplib.org/batch_nc.html>
- `du-opt`: <https://www.minlplib.org/du-opt.html>
- `du-opt5`: <https://www.minlplib.org/du-opt5.html>
- `ex1221`: <https://www.minlplib.org/ex1221.html>
- `ex1222`: <https://www.minlplib.org/ex1222.html>
- `ex1223`: <https://www.minlplib.org/ex1223.html>
- `ex1223b`: <https://www.minlplib.org/ex1223b.html>
- `ex1224`: <https://www.minlplib.org/ex1224.html>
- `ex1225`: <https://www.minlplib.org/ex1225.html>
- `ex1226`: <https://www.minlplib.org/ex1226.html>
- `ex1252`: <https://www.minlplib.org/ex1252.html>
- `ex1252a`: <https://www.minlplib.org/ex1252a.html>
- `ex1263a`: <https://www.minlplib.org/ex1263a.html>
- `ex1264a`: <https://www.minlplib.org/ex1264a.html>
- `ex1265a`: <https://www.minlplib.org/ex1265a.html>
- `ex1266a`: <https://www.minlplib.org/ex1266a.html>
- `flay03m`: <https://www.minlplib.org/flay03m.html>
- `flay04m`: <https://www.minlplib.org/flay04m.html>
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
- `st_e13`: <https://www.minlplib.org/st_e13.html>
- `st_e27`: <https://www.minlplib.org/st_e27.html>
- `st_e36`: <https://www.minlplib.org/st_e36.html>
- `st_e38`: <https://www.minlplib.org/st_e38.html>
- `st_test8`: <https://www.minlplib.org/st_test8.html>
- `st_testgr3`: <https://www.minlplib.org/st_testgr3.html>
- `supplychain`: <https://www.minlplib.org/supplychain.html>
- `synthes1`: <https://www.minlplib.org/synthes1.html>
- `tspn05`: <https://www.minlplib.org/tspn05.html>
- `tspn08`: <https://www.minlplib.org/tspn08.html>
- `sep1`: <https://www.minlplib.org/sep1.html>
- `tln2`: <https://www.minlplib.org/tln2.html>
- `tln4`: <https://www.minlplib.org/tln4.html>
- `tln5`: <https://www.minlplib.org/tln5.html>
- `tln6`: <https://www.minlplib.org/tln6.html>
- `tloss`: <https://www.minlplib.org/tloss.html>
- `tltr`: <https://www.minlplib.org/tltr.html>

Examples screened out during curation mostly failed for one of two reasons:

- the official export leaves one or more variables unbounded, which the current interval domain builder rejects;
- the exported nonlinear structure causes adapter issues in the current symbolic reduction path.

Additional medium-size models were screened in a second pass. The ones retained were chosen to broaden the suite without overloading it with `cvxnonsep*` variants.
