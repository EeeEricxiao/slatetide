# Reproduce SlateTide

All commands start at the repository root in an isolated environment. The [source distribution](https://github.com/EeeEricxiao/slatetide/releases/latest) also contains the study, examples, test suite, native code and web sources. The Git checkout additionally contains CI and the bundled page. The **wheel alone** installs the library and CLI.

| Question | Required inputs |
| --- | --- |
| Do the reported numbers follow from the aggregate evidence? | Source tree, NumPy and installed SlateTide |
| Are the synthetic counterexamples and sensitivity formulas consistent? | Same, no data download |
| Do the scores follow from the original impressions? | Three pinned CSV files and the frozen artifacts |
| Can I verify the main estimates without the native solver? | The CSV files, source tree and NumPy only |
| Can I repeat model selection? | Add PyTorch, CPU is sufficient |
| Does the browser execute the same policy? | Add Node 24, Zig 0.14.1 and optionally Playwright |

## Setup

Use standard 64-bit CPython. Source builds need Python headers and a C11 compiler. The extension uses the limited API from CPython 3.11, without compiling against NumPy headers. [Prebuilt wheels](https://github.com/EeeEricxiao/slatetide/releases/latest) can replace `pip install .` in the commands below. Run `python -m pip install path/to/file.whl` for your platform.

```sh
python -m venv .venv
# POSIX
. .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead.
python -m pip install "numpy==2.4.6" "pytest==9.2.0" .
slatetide --version
```

The reference replay used CPython 3.12.14, NumPy 2.4.6 and MSVC 19.44 on Windows x64. For Python 3.11 use NumPy 1.26.4 and pytest 8.4.2. We also exercised the same Windows wheel with CPython 3.14 and NumPy 2.5.5. Do not use a free-threaded interpreter with these stable ABI wheels.

The original fitting environment used CPU operations in PyTorch 2.11.0+cu128. For a CPU-only replication on Linux or Windows, start in the Python 3.12 environment above and install the CPU wheel. The training code fixes PyTorch threads to one and enables deterministic algorithms. Set the numerical libraries to one thread before starting Python.

```sh
python -m pip install "torch==2.11.0+cpu" --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
```

## 1. No raw records

```sh
python -m pytest -q
python -m experiments.report --check
python -m experiments.simulation --check
python -S -m tools.figures --check
python -S -m tools.benchmark
python examples/allocate.py
python examples/replay.py
```

PyTorch tests skip when the optional dependency is absent. `experiments.report` loads the aggregated five-minute arrays under [results](results), verifies the frozen weights, draws paired time blocks and checks **348** campaign-policy entries, **513** contrast rows, **10** sensitivity rows and **12** linkage rows. The primary estimate should read `-0.76211083`. Use `--output runs/estimates` without `--check` to regenerate a separate copy. The simulation compares enumerated targets to sampling under three dependence regimes.

`tools.figures` is deterministic and needs only the standard library. It reads the published estimates and diagnostics. `tools.benchmark` checks stored timings and summaries without rerunning the performance experiment. See the [dedicated instructions](benchmark/README.md) to measure your own machine.

## 2. From raw impressions

[Data provenance](DATA.md) · [File manifest](source.json) · [Exact time and model protocol](design.md)

```sh
python -m experiments.fetch data
python -m experiments.fetch data --check
python -m experiments.evaluate data runs/frozen
python -m experiments.report --input runs/frozen --check
```

Only `fetch` with no `--check` can download these files. It fetches the Random arm at a fixed Hugging Face revision. The three files total **1,179,151,093 bytes**. The downloader resumes partial transfers and checks the published lengths and SHA-256 digests in the repository manifest. For an offline copy supply `data/all.csv`, `data/men.csv` and `data/women.csv` with the same bytes. Use a new path for each evaluation. The default model lock lives under `study/`.

The evaluator rebuilds the first-seen category numbering from the pinned training period. It verifies dates, row order, actions, observed propensities and the model hashes. The development cache is unnecessary for frozen-weight replay. The source CSVs and cache stay local.

### Independent path

```sh
python -m experiments.oracle data
```

This can run in an environment with NumPy alone. [oracle.py](../experiments/oracle.py) imports none of the other project modules. It has a separate parser, scorer, explicit triple enumeration, policy solver, Gibbs search and analysis for the primary comparison and 50 ms candidate set. It checks the numbers against the committed summaries. The full check evaluates 203,248,704 context-page combinations. Start with `--campaigns men --skip-gibbs` for a smaller smoke test. Use `--output runs/oracle.json` in an existing directory to save an independent report. [Reference errors](oracle.json)

## 3. Repeat selection on the development split

```sh
python -m experiments.data data runs/cache
python -m experiments.train runs/cache runs/refit
python -m tools.compare --fit runs/refit --results runs/frozen --output runs/compare.json
```

The development parser stops before reading the test outcomes. Training rechecks the cache identifiers and evaluates the [frozen grid](development.md). Training outputs are written under `runs/refit/weights/` with their own `selection.json`. Never substitute a newly trained model when verifying the original held-out tables.

`tools.compare` checks the refit against [selection.json](selection.json) and separately compares the **frozen-weight** replay to the published evidence. It checks numerical differences in arrays before rounding the report. The [reference replay](replay.json) after the [numerical repairs](numerics.md) retains all selected settings. A different PyTorch or BLAS implementation may give different optimization trajectories. Inspect any discrepancy before interpreting the results.

To analyze a new fit on its own terms, keep a separate lock and report directory.

```sh
python -m experiments.evaluate data runs/alternative --lock runs/refit
python -m experiments.report --input runs/alternative --lock runs/refit --output runs/alternative-tables
```

This reuses the same test period. Choosing new settings in response to these results spends it.

## 4. Numerical and browser checks

The [native guide](../native/README.md) covers CMake, MSVC and plain C11 builds. The following tests use the installed package.

```sh
python -m tools.stress --cases 30000
python -m tools.credit --cases 30000
```

The first command runs 30,000 cases **per size**, 180,000 in all. The second integrates all legal page ratios in 30,000 three-context problems with an extra [exposure constraint](allocation.md). Omit the options for shorter checks. [Stress results](stress.json) · [Credit results](credit.json)

With a Git checkout, `python -m tools.site` reads the existing HTML, verifies the embedded Wasm digest and compares the whole file against a fresh bundle from the current web sources, fitted parameters, study tables and license notices. No Node installation is needed for this check.

To rebuild from C, install Node 24 on PATH. The Python build helper invokes the Clang frontend and the Wasm linker from a Zig distribution. It can alternatively take `--zig /path/to/zig`.

```sh
python -m pip install ziglang==0.14.1 playwright==1.66.1
python -m tools.wasm build/kernel.wasm
python -m tools.match build/kernel.wasm
python -m tools.site --wasm build/kernel.wasm --file build/slatetide.html
python -m playwright install chromium
python -m tools.browser --browser chromium --file build/slatetide.html --serve
```

Linux installations that lack browser dependencies may require Playwright's `--with-deps` option. Omit `--serve` for an offline file URL. Use `--browser firefox` or `--browser webkit` after installing the matching Playwright binaries. `--out build/screens` writes gallery captures, including the English and Chinese README views. Font rendering and screenshots depend on the system. The browser test intercepts requests, checks CSV exports against the Python solver and exercises the controls at multiple widths.

[tools.match](../tools/match.py) compares a fresh binary and the JavaScript predictors with native Python reference outputs. It checks all sampled slates for equality. The [reference build](wasm.json) was 19,526 bytes. Rebuilding with a different compiler can change the binary. The bundler refuses unverified bytes. For an intentional compiler update, inspect the comparison before recording a new report with `--output study/wasm.json` and rebuilding the page.

## 5. Packages

Build from a clean Git checkout. The release checks compare both the file contents and packaging metadata. You can run the audit and exercise the installed package from an unpacked source tree.

```sh
python -m pip install build==1.6.1 setuptools==84.2.1 wheel==0.48.0 abi3audit==0.0.26 twine==7.0.0
python -m build --no-isolation
python -S -m tools.check_source dist --copy-to build/verified
python -m abi3audit --strict --summary dist/*.whl
python -m twine check --strict dist/*
python -m pip install --no-index --no-deps --force-reinstall --find-links dist slatetide
cd build/verified
python -m pytest -q
```

Use explicit file names in shells that do not expand wildcards. `tools.check_source` checks that every tracked implementation, example, test and study file matches the source archive byte for byte and that the wheel contains exactly the expected library, extension, notices and metadata. In a fresh virtual environment install NumPy and pytest before the offline install. In the Git checkout see [the workflow](https://github.com/EeeEricxiao/slatetide/blob/main/.github/workflows/ci.yml) for manylinux packaging, native sanitizers and the platform matrix.

## 6. Reuse

The code and original examples use [MIT](../LICENSE). Keep the separate attribution for the fitted parameters and empirical artifacts from the Open Bandit Dataset. [NOTICE](../NOTICE.md) · [Dataset details](DATA.md)
