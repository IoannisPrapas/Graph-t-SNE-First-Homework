# Graph t-SNE Homework 1 — Final deliverables

This directory contains the submission-ready report and presentation exports.

## Files
- `Graph_tSNE_Homework1_Report.pdf` — four-page A4 experimental report.
- `Graph_tSNE_Homework1_Presentation.pptx` — five-slide presentation for a four-minute talk.
- `Presentation_4min_Speaker_Notes.txt` — timed speaking outline.
- `assets/parallel_speedup.png` — corrected 8-thread OpenCilk speedup chart embedded in the report and deck.
- `assets/repulsion_crossover.png` and `assets/leaf_phase_breakdown.png` — supporting figures.

## Reproducibility and caveats
The report values were cross-checked against `results/timings.csv`, `results/analysis/speedups.csv`, the reference-validation logs, the pooled crossover summary, and `results/leaf_size_sweep.csv` on branch `implementation/sequential-core`.

The k49 8-thread OpenCilk speedup is **5.14×** (not 5.22×); com-Amazon is 6.30× and coPapersDBLP is 5.40×. The report and presentation use these corrected values.

The pre-run coPapersDBLP predictions are compared with measurements: actual totals were 27.8–57.4% below predicted totals when the difference is normalized by the prediction. The report also describes the theta-filtering analysis bug and its correction.

The reference comparison reports the small k49 beta maximum absolute error (1.220703e−4) transparently.

The original benchmarks ran in local WSL2 under Ubuntu 24.04.5 LTS. The
processor is an Intel Core i7-13700H with 14 physical cores (6 P-cores and 8
E-cores) and 20 hardware threads. Linux exposed 20 logical CPUs using 10 Linux
core IDs, with 2 logical CPUs per ID. The WSL2 guest reported 7.6 GiB memory
and 2.0 GiB swap; no cgroup CPU quota or memory cap was detected. These are
guest-visible resources and do not establish unrestricted physical-host
resources. Builds used GCC 13.3.0 or the OpenCilk 3.0.0 toolchain with Clang
19.1.7, and matio 1.5.26. Common Makefile flags are
`-std=gnu11 -Wall -Wextra -Wpedantic -O3` (`-O3` is the default); backend flags are `-DBACKEND_SEQ`,
`-DBACKEND_PTHREADS -pthread`, `-DBACKEND_OPENMP -fopenmp`, and
`-DBACKEND_OPENCILK -fopencilk`.

ChatGPT assisted with repository and benchmark-analysis review and report
documentation. Its initial analysis included a θ = 0 exactness row in the
θ = 0.5 timing set. Checking the measured rows showed 231 total rows but only
230 at θ = 0.5; I caught the mismatch and corrected the analysis filter.

Recreate analysis tables and plots from the repository root with:

```bash
python3 -m pip install -r requirements-analysis.txt
python3 scripts/analyze_results.py
```
