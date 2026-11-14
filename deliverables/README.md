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

The reference comparison reports the small k49 beta maximum absolute error (1.220703e−4) transparently. Hardware specifications were not asserted because processor, memory, compiler version and build flags were not verified in the repository materials inspected.

Recreate analysis tables and plots from the repository root with:

```bash
python3 -m pip install -r requirements-analysis.txt
python3 scripts/analyze_results.py
```
