# Native performance

These measurements use the public [C harness](../../native/bench.c) on an Intel Core Ultra 9 275HX laptop under Windows, MSVC 19.44 x64, `/O2 /fp:strict`. They describe single-threaded calls in an already-running process. Times exclude disk access, allocation, Python interop, input generation, neural inference and the pre-flight correctness checks. The [test script](../../tools/benchmark.py) validates the trial count, shapes, memory formulas, numeric checks and summaries.

## Shared host

Another job was training on the GPU during this pass. CPU power, cooling, core scheduling and background traffic were not isolated. The actual inputs for the two implementations are paired. The dense comparator is faster at 16 items. There is no timing extrapolation above 256 items for that implementation.

| Items | Legal slates | Policy, ms | Dense, ms | Median paired dense / policy | Draw, µs | Policy workspace |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 3,360 | 0.017 | 0.008 | 0.45× | 0.10 | 3.125 KiB |
| 32 | 29,760 | 0.121 | 0.231 | 1.87× | 0.17 | 6.25 KiB |
| 64 | 249,984 | 0.554 | 1.379 | 2.50× | 0.31 | 12.5 KiB |
| 80 | 492,960 | 0.907 | 2.582 | 2.87× | 0.38 | 15.625 KiB |
| 128 | 2,048,256 | 2.381 | 9.539 | 3.90× | 0.64 | 25 KiB |
| 256 | 16,581,120 | 9.644 | 98.839 | 10.20× | 1.35 | 50 KiB |
| 512 | 133,432,320 | 46.996 | — | — | 3.28 | 100 KiB |
| 1,024 | 1,070,598,144 | 182.809 | — | — | 5.89 | 200 KiB |
| 2,048 | 8,577,355,776 | 769.411 | — | — | 13.82 | 400 KiB |

[All 558 timings](shared/trials.csv) · [62 summaries including ranges, pullbacks and pair distances](shared/summary.csv). The displayed table fixes budget 3. The CSVs also cover budgets 0.25 and 31 at 80 and 256 items. The maximum absolute marginal difference between the two C algorithms was less than `4.1e-13` over the shared comparisons.

## Measurement design

* Each cell uses nine different deterministic score matrices. The trial and catalog size determine a 32-bit linear congruential stream. Scores are uniform on `[-1,1)`. The comparator uses exactly the same score buffer. Scores are synthetic and the uniform floor is 0.05.
* Tasks rotate within each trial. A batch grows until the timed interval reaches 12 ms or more, using the performance counter on Windows and the monotonic clock on POSIX. Divide the final batch time by its call count. Summaries take the median across trials. Divide dense by policy **within** each trial before taking the ratio median. Independent timing medians need not divide to this value.
* **Policy** includes preparation, sorting, threshold solving and all three exposure rows. **Pullback** applies one cotangent given a solved plan. **Draw** includes generation of three uniforms and the conditional sampler using a prepared exposure. **Distance** integrates a squared contrast with two already-solved plans. These reuse conventions reflect the C API. Python methods that rebuild a plan have different costs.
* **Dense** is compiled C with the same flags. It fills a preallocated value array for all legal triples, compacts surviving scores after each cut, and re-enumerates to integrate the marginals. It uses simple raw moments for speed with bounded, nonsingular synthetic inputs. It skips the general implementation's tie handling. Other dense algorithms may have different time and storage costs.
* **Workspace** counts the caller-owned numeric work arrays. The tested ABI uses `200 n` bytes for one plan, `480 n` for two plans and a tree, and `8 n(n-1)(n-2)` for the dense value array. Excluded are the inputs, outputs, small structs, stack temporaries, executable and allocator overhead. At 256 items the solver and dense comparator use 51,200 and 132,648,960 bytes respectively. Process memory will be higher.

## Reproduce

Run from the repository root with an optimizing compiler. The direct Windows commands used in the experiment are below. Choose a fresh output directory to keep prior timings.

```powershell
cl /nologo /std:c11 /O2 /W4 /WX /fp:strict /utf-8 native\slatetide.c native\bench.c /Fe:bench.exe
.\bench.exe --check
python -S -m tools.benchmark --binary .\bench.exe --output build\measurements
```

The [CMake build](../../native) provides the equivalent `st-bench` target. To verify the committed CSVs without running the timing loop, use `python -S -m tools.benchmark`.
