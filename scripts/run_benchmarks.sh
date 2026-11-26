#!/usr/bin/env bash
set -euo pipefail
THREADS="${THREADS:-1 2 4}"
GRAPHS=(data/k49_norm_10NN data/com-Amazon data/coPapersDBLP)
make -j4 all
for graph in "${GRAPHS[@]}"; do
  for p in $THREADS; do
    ./build/tsne-seq "$graph" --threads 1
    ./build/tsne-pthreads "$graph" --threads "$p"
    ./build/tsne-openmp "$graph" --threads "$p"
    CILK_NWORKERS="$p" ./build/tsne-opencilk "$graph" --threads "$p"
  done
done
