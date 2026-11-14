# Final deliverables

The final presentation package is organized under `deliverables/`:

- `README.md` — package notes and validation status.
- `Presentation_4min_Speaker_Notes.txt` — timed speaking outline.
- `assets/` — charts used in the report and slide deck when copied from the export package.

The final PDF report and PowerPoint deck are provided as downloadable files in the accompanying ChatGPT response. Save both files into this directory before treating the repository as containing the complete binary submission package:

- `Graph_tSNE_Homework1_Report.pdf`
- `Graph_tSNE_Homework1_Presentation.pptx`

The report and deck use the committed analysis summaries, benchmark logs, crossover measurements and leaf-size sweep. The pre-run coPapersDBLP predictions are preserved as recorded before the benchmark and their errors are discussed explicitly.

## Reproduce the analysis

From the repository root:

```bash
python3 -m pip install -r requirements-analysis.txt
python3 scripts/analyze_results.py
```

This regenerates the analysis CSV summaries and plots under `results/analysis/`. The PDF and PowerPoint exports were rendered and visually checked: the report is four A4 pages, and the five-slide deck passes the slide overflow check.
