#!/usr/bin/env python3
"""Generate the four-page report, five-slide deck and speaking notes.

Run from repository root after scripts/analyze_results.py.
The script consumes committed CSV summaries and benchmark logs.
"""
# Full source is included in the downloadable project package; this entry point
# delegates to the reproducible generator module in scripts/.
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent.parent / "deliverables" / "generate_deliverables.py"), run_name="__main__")
