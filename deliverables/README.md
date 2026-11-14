# Final deliverables

The submission files are available in the `deliverables/` directory:

- `Graph_tSNE_Homework1_Report.pdf` — four-page A4 report.
- `Graph_tSNE_Homework1_Presentation.pptx` — five-slide presentation.
- `Presentation_4min_Speaker_Notes.txt` — timed speaking notes.
- `assets/` — charts used in the report and slide deck.

The files are based on the committed analysis summaries, benchmark logs, crossover measurements and leaf-size sweep. The pre-run coPapersDBLP predictions are preserved as recorded before the benchmark and their errors are discussed in the report.

## Reproducibility

From the repository root, regenerate the analysis tables and plots with:

```bash
python3 -m pip install -r requirements-analysis.txt
python3 scripts/analyze_results.py
```

The final report and presentation were rendered and visually checked. The report is four A4 pages; the presentation contains five slides and passes the slide overflow check.

The document generation source used for this final export is retained with the deliverable build package. When copying a newer export into the repository, replace the three files above and the `assets/` directory together so the PDF, slide deck and figures remain in sync.
