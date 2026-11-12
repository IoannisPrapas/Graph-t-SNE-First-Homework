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
This is development code, not yet verified against the assignment's MAT reference
arrays on the target WSL machine. Run the tests and then validate each graph before
using any result in the report. Never report invented timing or accuracy values.
