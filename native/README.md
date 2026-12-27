# The C11 interface

[`slatetide.c`](slatetide.c) and [`slatetide.h`](slatetide.h) form the entire native library. It allocates no heap storage and uses no process-wide state. The CPython and WebAssembly bridges are separate translation units. The C++ example uses the same C ABI.

## Build

From the repository root, a C compiler and its math library suffice.

```sh
cc -std=c11 -O3 -fno-fast-math -ffp-contract=off \
    native/slatetide.c native/example.c -lm -o demo
./demo
```

With MSVC, use an x64 developer shell.

```powershell
cl /std:c11 /O2 /fp:strict /utf-8 /W4 native\slatetide.c native\example.c /Fe:demo.exe
.\demo.exe
```

The [example](example.c) uses the same scores and quantiles as the browser. Its first line is `Slate [0, 2, 5], joint probability 0.06606856`. The marginal probabilities at those three positions are approximately 0.423, 0.433 and 0.474. Multiplying them does not give the joint probability.

CMake 3.21+ can build a static library, check it and install a relocatable package. With a multi-configuration generator, add `--config Release` to both build and install, and `-C Release` to CTest.

```sh
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$PWD/build/stage"
cmake -S examples/cpp -B build/client -DCMAKE_PREFIX_PATH="$PWD/build/stage"
cmake --build build/client
ctest --test-dir build/client --output-on-failure
```

Within an existing CMake project, use `add_subdirectory(path/to/native)` or `find_package(SlateTide 0.1 CONFIG REQUIRED)`. Link `SlateTide::slatetide`. The [standalone C++ client](../examples/cpp/main.cpp) reuses a plan across six budgets.

On the Windows test host the Visual Studio distribution of CMake 3.31.6-msvc6 exited during compiler identification. The same source, compiler and workspace passed with standalone CMake 4.5.1 and Ninja 1.13.2. The direct compiler commands need neither generator.

## Ownership and shapes

Use three slots and `3 <= n <= 32768`. The upper bound is an input limit. A dense quadratic pass may still be expensive. All slot/item arrays use offset `slot * n + item`. Supply valid, disjoint, correctly sized buffers. The API trusts their storage, checks the numerical values and returns `ST_OK` on success. Discard the output of failed operations. `st_error(code)` returns a static diagnostic string.

| Step | Operation | Storage and lifetime |
| --- | --- | --- |
| Prepare | `st_prepare(&plan,n,score,work)` | Read `3*n` finite doubles. The plan borrows `n` writable `st_column` entries. Keep their address stable. The scores may be released after preparation. |
| Optimize | `st_solve(&plan,budget,floor,&p)` | The output `st_policy` is a small value object. Use it only with the plan that generated it. Repreparing the plan invalidates earlier policies. |
| Integrate | `st_exposure(&plan,&p,m)` | Write `3*n` placement probabilities. Each row sums to one. Column sums are appearance probabilities. |
| Draw | `st_sample(&plan,&p,m,u,items)` | Use the corresponding exposure, three independent doubles in `[0,1)` and three output integers. Reuse `m` between draws. |
| Query | `st_ratio(&plan,&p,i,j,k)` | Zero for invalid triples. Divide by `plan.cardinality` for probability. The ratio uses a uniform law on distinct ordered triples. |
| Differentiate | `st_pullback(&plan,&p,h,grad)` | Supply `3*n` finite doubles as a cotangent on marginals. Write `3*n` score gradients. Budget and floor are held fixed. |
| Compare | `st_dist2(&a,&pa,&b,&pb,tree,&d)` | Use the same item order and catalog size. Supply `2*n` writable `st_node` entries. `d` is the mean squared ratio contrast under uniform logging. |

No destructor is needed. Serialize operations on a plan when any of them writes scratch space. Different plans with disjoint work areas are independent. For concurrent read-only draws, each caller needs its own quantiles and output. Do not compile with fast math. The [method note](../study/method.md) derives the conditional sampler, Jacobian and distance calculation. [Numerical tests](../study/numerics.md) cover ties and support transitions.

## Harnesses

* `st-check` exercises 720 pairs of policies, including two-way distance checks, repeated queries, invalid ranges and corner draws. Run it with sanitizers on supported systems.
* `st-bench --check` compares the general solver with an independent, compacting dense implementation. Without arguments it emits per-trial CSV for the [performance report](../study/benchmark).
* The main WebAssembly bridge is compiled by `python -m tools.wasm`. It preallocates two independent plans with 1,024-item capacity each. [The JavaScript wrapper](../web/kernel.mjs) returns snapshots and checks buffer lengths.
