# Implementation branch

This branch adds a first end-to-end implementation of the Homework 1 gradient pipeline.
It preserves the supplied MAT reader and stores the edge probabilities in the same CSC order as W.

## Build
```bash
make seq pthreads openmp opencilk
# or make -j4 all
```
The OpenCilk compiler defaults to `/opt/opencilk-3.0.0/bin/clang`.

## Run
```bash
./build/tsne-seq data/k49_norm_10NN
./build/tsne-pthreads data/k49_norm_10NN --threads 4
./build/tsne-openmp data/k49_norm_10NN --threads 4
CILK_NWORKERS=4 ./build/tsne-opencilk data/k49_norm_10NN --threads 4
```
Use `--exact` for the direct O(n^2) repulsion comparison (only practical for the smallest graph).

## Outputs
Per-node beta, attractive force, repulsive force and gradient are written to
`results/<graph>-<backend>-<mode>.csv`; `results/timings.csv` stores phase timings.

## Validation status

Core tests have passed for all four backends (make test):
- probability entries sum to 1 and are symmetric on the test graph;
- at theta=0, Barnes-Hut repulsion matches direct summation.

The executable also compares each run against the supplied *-ref.mat arrays.
The checked-in benchmark logs record the following Barnes-Hut errors at
theta=0.5 (relative force errors use the maximum absolute reference value):

| Graph | max absolute beta error | relative attraction error | relative repulsion error | relative Z error |
|---|---:|---:|---:|---:|
| k49_norm_10NN | 1.220703e-4 | 1.243909e-5 | 7.360477e-3 | 5.126394e-3 |
| com-Amazon | 0 | 1.720405e-15 | 8.126326e-3 | 4.830266e-3 |
| coPapersDBLP | 0 | 2.428634e-15 | 5.872217e-3 | 3.616832e-3 |

The repulsion and normalization errors are below the assignment's approximate
1e-2 expectation. The k49 beta error is close to the expected 1e-4 scale and
reflects the specified per-row entropy tolerance. The logs show the same
reference errors for each backend because the computed arrays agree to
floating-point roundoff across the parallel implementations.

## Benchmark analysis

Run .venv/bin/python scripts/analyze_results.py after installing
requirements-analysis.txt. The script reads results/timings.csv,
the prediction CSV, and all results/repulsion_crossover*.csv inputs. It
writes reproducible CSV summaries and figures under results/analysis/.
Performance summaries retain only theta=0.5; the theta=0 run is a
correctness check and is excluded from timing comparisons.

The crossover experiment samples deterministic subsets of the supplied k49
Y0 coordinates. It measures the repulsion kernels including Barnes-Hut
tree construction and center calculation, with theta=0.5 and leaf size 8.
The observed break-even is around 384 points: exact summation is clearly faster
at 320, the methods are effectively tied at 384, and Barnes-Hut is modestly
faster at 448 and above. This is an empirical result for this machine,
implementation, coordinate sample, and configuration, not a universal cutoff.

## Leaf-size selection

A sequential sweep on the full k49 embedding compared target leaf occupancies
4, 8, 16, 32 and 64 (three runs per setting, theta=0.5). The median total
Barnes-Hut times were 120.273, 108.467, 109.186, 147.240 and 150.034 ms,
respectively. Target 8 was fastest; 16 was effectively tied (+0.7%).
Targets 32 and 64 increased walk cost despite slightly reducing tree-build
cost. Raw measurements are in results/leaf_size_sweep.csv.

## Final submission files

The final report and five-slide presentation are provided as downloadable exports
in the accompanying ChatGPT response. Save the PDF and PPTX into
`deliverables/` in the local checkout before considering the repository to
contain the complete binary submission package. The timed speaker notes and
package README are committed in that directory.

The report and presentation use the committed analysis summaries, benchmark
logs, crossover measurements and leaf-size sweep. The original pre-run
coPapersDBLP estimates are retained and their deviations from measurement are
discussed explicitly. See `deliverables/README.md` for the handoff notes.
