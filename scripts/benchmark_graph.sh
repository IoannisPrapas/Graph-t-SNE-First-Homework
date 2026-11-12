#!/usr/bin/env bash
# Reproducible repeated benchmark for one graph.
# Usage: bash scripts/benchmark_graph.sh data/com-Amazon
# Optional: THREADS="1 2 4 8" REPS=3
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash $0 data/<graph-name>" >&2
  exit 2
fi

graph="$1"
if [[ ! -f "${graph}.mat" ]]; then
  echo "Graph file not found: ${graph}.mat" >&2
  exit 2
fi

THREADS="${THREADS:-1 2 4 8}"
REPS="${REPS:-3}"
mkdir -p results/benchmark_logs
log="results/benchmark_logs/$(basename "$graph")_$(date +%Y%m%d_%H%M%S).log"

make -j4 all

run_one() {
  local backend="$1" threads="$2" repetition="$3" binary
  binary="./build/tsne-${backend}"
  echo "=== graph=$(basename "$graph") backend=$backend threads=$threads repetition=$repetition ===" | tee -a "$log"
  if [[ "$backend" == "opencilk" ]]; then
    CILK_NWORKERS="$threads" "$binary" "$graph" --threads "$threads" 2>&1 | tee -a "$log"
  else
    "$binary" "$graph" --threads "$threads" 2>&1 | tee -a "$log"
  fi
}

echo "Benchmark log: $log"
echo "Compiler/build flags are recorded by the Makefile; record CPU model and RAM separately." | tee -a "$log"

# Sequential baseline: repeat it to reduce timing noise.
for ((r=1; r<=REPS; r++)); do
  run_one seq 1 "$r"
done

# Parallel backends at each requested worker count.
for backend in pthreads openmp opencilk; do
  for threads in $THREADS; do
    for ((r=1; r<=REPS; r++)); do
      run_one "$backend" "$threads" "$r"
    done
  done
done

echo "Finished. Raw per-run phase timings were appended to results/timings.csv."
echo "Full stdout log: $log"
