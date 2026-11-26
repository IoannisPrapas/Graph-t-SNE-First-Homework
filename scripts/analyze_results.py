#!/usr/bin/env python3
"""Summarise Graph-t-SNE benchmark results and generate report-ready plots.

Run from any working directory:
    python3 scripts/analyze_results.py

Input files (kept unchanged):
    results/timings.csv
    results/coPapersDBLP-predictions.csv

Outputs:
    results/analysis/run_summary.csv
    results/analysis/speedups.csv
    results/analysis/k49_exact_vs_bh.csv
    results/analysis/coPapersDBLP_prediction_comparison.csv
    results/analysis/figures/*.png

Timing convention:
    timings.csv stores seconds; predictions.csv stores milliseconds.
    Compute time is the sum of P, attraction, tree, centers, walk, exact,
    and gradient for each individual run. File reading is reported separately.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TIMINGS_FILE = ROOT / "results" / "timings.csv"
PREDICTIONS_FILE = ROOT / "results" / "coPapersDBLP-predictions.csv"
OUT_DIR = ROOT / "results" / "analysis"
FIGURE_DIR = OUT_DIR / "figures"

PHASES = [
    "P_s", "attraction_s", "tree_s", "centers_s",
    "walk_s", "exact_s", "gradient_s",
]
PREDICTION_PHASES = [
    ("P_pred_ms", "P_s"),
    ("attraction_pred_ms", "attraction_s"),
    ("tree_pred_ms", "tree_s"),
    ("centers_pred_ms", "centers_s"),
    ("walk_pred_ms", "walk_s"),
    ("gradient_pred_ms", "gradient_s"),
]
BACKEND_ORDER = ["sequential", "pthreads", "openmp", "opencilk"]
THREAD_ORDER = [1, 2, 4, 8]


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No data rows found in {path}")
    return rows


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.9f}"
    return value


def load_timings() -> list[dict[str, Any]]:
    raw = read_csv(TIMINGS_FILE)
    required = {
        "graph", "backend", "mode", "threads", "n", "nnz", "theta", "read_s",
        *PHASES,
    }
    missing = required.difference(raw[0].keys())
    if missing:
        raise ValueError(f"timings.csv is missing columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for line_no, item in enumerate(raw, start=2):
        try:
            row: dict[str, Any] = {
                "graph": item["graph"],
                "backend": item["backend"],
                "mode": item["mode"],
                "threads": int(item["threads"]),
                "n": int(item["n"]),
                "nnz": int(item["nnz"]),
                "theta": float(item["theta"]),
                "read_s": float(item["read_s"]),
            }
            for phase in PHASES:
                row[phase] = float(item[phase])
            row["compute_s"] = sum(row[p] for p in PHASES)
            row["end_to_end_s"] = row["read_s"] + row["compute_s"]
            rows.append(row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timing value on CSV line {line_no}: {exc}") from exc
    return rows


def summarise_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        # Keep the assignment's measured Barnes-Hut setting. A theta=0
        # run is a correctness check against exact summation, not a timing
        # sample for the theta=0.5 performance baseline.
        if not math.isclose(row["theta"], 0.5, rel_tol=0.0, abs_tol=1.0e-12):
            continue
        key = (row["graph"], row["backend"], row["mode"], row["threads"])
        buckets[key].append(row)

    summaries: list[dict[str, Any]] = []
    for (graph, backend, mode, threads), group in buckets.items():
        result: dict[str, Any] = {
            "graph": graph,
            "backend": backend,
            "mode": mode,
            "threads": threads,
            "n_runs": len(group),
            "n": group[0]["n"],
            "nnz": group[0]["nnz"],
            "read_median_s": median([r["read_s"] for r in group]),
            # Median of per-run totals; not the sum of independent phase medians.
            "compute_total_median_s": median([r["compute_s"] for r in group]),
            "end_to_end_median_s": median([r["end_to_end_s"] for r in group]),
        }
        for phase in PHASES:
            result[phase.replace("_s", "_median_s")] = median([r[phase] for r in group])
        result["sum_of_phase_medians_s"] = sum(
            result[phase.replace("_s", "_median_s")] for phase in PHASES
        )
        summaries.append(result)

    return sorted(
        summaries,
        key=lambda r: (
            r["graph"], r["mode"],
            BACKEND_ORDER.index(r["backend"]) if r["backend"] in BACKEND_ORDER else 99,
            r["threads"],
        ),
    )


def make_speedups(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (r["graph"], r["backend"], r["mode"], r["threads"]): r
        for r in summaries
    }
    output: list[dict[str, Any]] = []
    graphs = sorted({r["graph"] for r in summaries if r["mode"] == "bh"})
    for graph in graphs:
        baseline = lookup.get((graph, "sequential", "bh", 1))
        if baseline is None:
            continue
        baseline_s = baseline["compute_total_median_s"]
        for backend in ["pthreads", "openmp", "opencilk"]:
            for threads in THREAD_ORDER:
                row = lookup.get((graph, backend, "bh", threads))
                if row is None:
                    continue
                speedup = baseline_s / row["compute_total_median_s"]
                output.append({
                    "graph": graph,
                    "backend": backend,
                    "threads": threads,
                    "n_runs": row["n_runs"],
                    "sequential_baseline_s": baseline_s,
                    "parallel_compute_median_s": row["compute_total_median_s"],
                    "speedup_vs_sequential": speedup,
                    "parallel_efficiency": speedup / threads,
                })
    return output


def make_k49_exact_vs_bh(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Compare medians of per-run repulsion totals, rather than adding
    # medians of tree build, center calculation, and tree walk separately.
    buckets: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    counts: dict[tuple[str, int, str], int] = defaultdict(int)
    for row in rows:
        if row["graph"] != "k49_norm_10NN":
            continue
        if not math.isclose(row["theta"], 0.5, rel_tol=0.0, abs_tol=1.0e-12):
            continue
        key = (row["backend"], row["threads"], row["mode"])
        if row["mode"] == "exact":
            buckets[key].append(row["exact_s"])
        elif row["mode"] == "bh":
            buckets[key].append(
                row["tree_s"] + row["centers_s"] + row["walk_s"]
            )
        counts[key] += 1

    output: list[dict[str, Any]] = []
    configs = sorted(
        {(backend, threads) for backend, threads, mode in buckets if mode == "exact"}
    )
    for backend, threads in configs:
        exact_key = (backend, threads, "exact")
        bh_key = (backend, threads, "bh")
        if exact_key not in buckets or bh_key not in buckets:
            continue
        exact_s = median(buckets[exact_key])
        bh_s = median(buckets[bh_key])
        output.append({
            "graph": "k49_norm_10NN",
            "backend": backend,
            "threads": threads,
            "exact_runs": counts[exact_key],
            "bh_runs": counts[bh_key],
            "exact_repulsion_median_s": exact_s,
            "bh_tree_centers_walk_median_s": bh_s,
            "exact_over_bh_speedup": exact_s / bh_s if bh_s > 0 else math.nan,
        })
    return output

def make_prediction_comparison(
    summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    predictions = read_csv(PREDICTIONS_FILE)
    actual_lookup = {
        (r["backend"], r["threads"]): r
        for r in summaries
        if r["graph"] == "coPapersDBLP"
        and r["mode"] == "bh"
    }
    output: list[dict[str, Any]] = []
    for pred in predictions:
        backend = pred["backend"]
        threads = int(pred["threads"])
        actual = actual_lookup.get((backend, threads))
        if actual is None:
            raise ValueError(
                f"No coPapersDBLP Barnes-Hut measurements for {backend}, {threads} threads"
            )

        record: dict[str, Any] = {
            "graph": "coPapersDBLP",
            "backend": backend,
            "threads": threads,
            "n_runs": actual["n_runs"],
            "predicted_total_ms": float(pred["compute_total_pred_ms"]),
            "actual_total_ms": actual["compute_total_median_s"] * 1000.0,
        }
        record["total_error_pct_actual_minus_pred"] = (
            (record["actual_total_ms"] / record["predicted_total_ms"]) - 1.0
        ) * 100.0

        for pred_col, actual_phase in PREDICTION_PHASES:
            predicted_ms = float(pred[pred_col])
            actual_ms = actual[actual_phase.replace("_s", "_median_s")] * 1000.0
            prefix = actual_phase.replace("_s", "")
            record[f"{prefix}_predicted_ms"] = predicted_ms
            record[f"{prefix}_actual_ms"] = actual_ms
            record[f"{prefix}_error_pct"] = (
                (actual_ms / predicted_ms) - 1.0
            ) * 100.0 if predicted_ms else math.nan
        output.append(record)
    return sorted(
        output,
        key=lambda r: (
            BACKEND_ORDER.index(r["backend"]) if r["backend"] in BACKEND_ORDER else 99,
            r["threads"],
        ),
    )



def load_crossover() -> list[dict[str, Any]]:
    """Combine coarse and fine raw repulsion-crossover measurements if present."""
    # Include every raw crossover experiment file. The summary CSV is written
    # under results/analysis/, so it is not included by this top-level glob.
    paths = sorted((ROOT / "results").glob("repulsion_crossover*.csv"))
    raw_rows: list[dict[str, Any]] = []
    required = {
        "graph", "backend", "threads", "rep", "n", "theta",
        "leaf_size", "bh_total_s", "exact_s",
    }
    for path in paths:
        if not path.is_file():
            continue
        for line_no, item in enumerate(read_csv(path), start=2):
            missing = required.difference(item.keys())
            if missing:
                raise ValueError(
                    f"{path.name} is missing columns: {sorted(missing)}"
                )
            try:
                raw_rows.append({
                    "graph": item["graph"],
                    "backend": item["backend"],
                    "threads": int(item["threads"]),
                    "rep": int(item["rep"]),
                    "n": int(item["n"]),
                    "theta": float(item["theta"]),
                    "leaf_size": int(item["leaf_size"]),
                    "bh_total_s": float(item["bh_total_s"]),
                    "exact_s": float(item["exact_s"]),
                })
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid crossover value in {path.name}, line {line_no}: {exc}"
                ) from exc

    buckets: dict[tuple[str, str, int, int, float, int], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        key = (
            row["graph"], row["backend"], row["threads"], row["n"],
            row["theta"], row["leaf_size"],
        )
        buckets[key].append(row)

    output: list[dict[str, Any]] = []
    for (graph, backend, threads, n, theta, leaf_size), group in buckets.items():
        exact_s = median([r["exact_s"] for r in group])
        bh_s = median([r["bh_total_s"] for r in group])
        output.append({
            "graph": graph,
            "backend": backend,
            "threads": threads,
            "n": n,
            "theta": theta,
            "leaf_size": leaf_size,
            "n_runs": len(group),
            "exact_median_s": exact_s,
            "bh_total_median_s": bh_s,
            "exact_over_bh_speedup": exact_s / bh_s if bh_s > 0 else math.nan,
            "faster_method": "exact" if exact_s < bh_s else "barnes-hut",
        })
    return sorted(
        output,
        key=lambda r: (
            r["graph"], r["backend"], r["threads"], r["n"],
            r["theta"], r["leaf_size"],
        ),
    )


def create_plots(
    summaries: list[dict[str, Any]],
    exact_bh: list[dict[str, Any]],
    prediction: list[dict[str, Any]],
    crossover: list[dict[str, Any]],
) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print(
            "CSV analysis completed, but plots were skipped because matplotlib/numpy "
            "are not installed. Install them in a virtual environment with: "
            "python3 -m pip install matplotlib numpy",
            file=sys.stderr,
        )
        return

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    graphs = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]

    # One scaling plot per graph. Sequential is shown as a one-thread baseline;
    # parallel points use their actual 1/2/4/8-thread measurements.
    for graph in graphs:
        subset = [
            r for r in summaries
            if r["graph"] == graph and r["mode"] == "bh"
            and (r["backend"] != "sequential" or r["threads"] == 1)
        ]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for backend in BACKEND_ORDER:
            values = sorted(
                [r for r in subset if r["backend"] == backend],
                key=lambda r: r["threads"],
            )
            if not values:
                continue
            ax.plot(
                [r["threads"] for r in values],
                [r["compute_total_median_s"] * 1000.0 for r in values],
                marker="o",
                linewidth=1.8,
                label=backend,
            )
        ax.set_title(f"{graph}: Barnes–Hut compute time")
        ax.set_xlabel("Threads")
        ax.set_ylabel("Median compute time (ms)")
        ax.set_xticks(THREAD_ORDER)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"runtime_{graph}.png", dpi=180)
        plt.close(fig)

    # Eight-thread phase breakdown for the three parallel backends.
    phase_names = [
        ("P_median_s", "Probability"),
        ("attraction_median_s", "Attraction"),
        ("tree_median_s", "Tree build"),
        ("centers_median_s", "Centers"),
        ("walk_median_s", "Tree walk"),
        ("gradient_median_s", "Gradient"),
    ]
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    labels: list[str] = []
    bottoms = np.zeros(9, dtype=float)
    x = np.arange(9)
    for i, graph in enumerate(graphs):
        for j, backend in enumerate(["pthreads", "openmp", "opencilk"]):
            row = next((
                r for r in summaries
                if r["graph"] == graph and r["backend"] == backend
                and r["mode"] == "bh" and r["threads"] == 8
            ), None)
            labels.append(f"{graph}\n{backend}" if row else f"{graph}\n{backend} (n/a)")
            pos = i * 3 + j
            if row is None:
                continue
            bottom = 0.0
            for col, label in phase_names:
                height = row[col] * 1000.0
                ax.bar(pos, height, bottom=bottom, label=label if i == 0 and j == 0 else None)
                bottom += height
    ax.set_title("Eight-thread Barnes–Hut phase breakdown")
    ax.set_ylabel("Median phase time (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "phase_breakdown_8threads.png", dpi=180)
    plt.close(fig)

    # Exact vs Barnes–Hut repulsion for k49.
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    colors = {"sequential": "black", "pthreads": "tab:blue",
              "openmp": "tab:orange", "opencilk": "tab:green"}
    for backend in BACKEND_ORDER:
        values = sorted(
            [r for r in exact_bh if r["backend"] == backend],
            key=lambda r: r["threads"],
        )
        if not values:
            continue
        xvals = [r["threads"] for r in values]
        ax.plot(
            xvals, [r["exact_repulsion_median_s"] * 1000 for r in values],
            linestyle="--", marker="x", color=colors[backend],
            label=f"{backend} exact",
        )
        ax.plot(
            xvals, [r["bh_tree_centers_walk_median_s"] * 1000 for r in values],
            linestyle="-", marker="o", color=colors[backend],
            label=f"{backend} Barnes–Hut",
        )
    ax.set_title("k49_norm_10NN: repulsion time, exact vs Barnes–Hut")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Median repulsion time (ms)")
    ax.set_xticks(THREAD_ORDER)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "k49_exact_vs_bh.png", dpi=180)
    plt.close(fig)

    # Predicted vs measured coPapersDBLP compute totals.
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    labels = [f"{r['backend']}\n{r['threads']}T" for r in prediction]
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(x - width / 2, [r["predicted_total_ms"] for r in prediction],
           width, label="Predicted")
    ax.bar(x + width / 2, [r["actual_total_ms"] for r in prediction],
           width, label="Measured median")
    ax.set_title("coPapersDBLP: predicted vs measured compute time")
    ax.set_ylabel("Compute time (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "copapers_prediction_vs_actual.png", dpi=180)
    plt.close(fig)

    # Direct-sum vs Barnes–Hut crossover on sampled k49 initial coordinates.
    crossover_seq = sorted(
        [
            r for r in crossover
            if r["backend"] == "sequential" and r["threads"] == 1
            and r["graph"] == "k49_norm_10NN"
        ],
        key=lambda r: r["n"],
    )
    if crossover_seq:
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        nodes = [r["n"] for r in crossover_seq]
        ax.plot(
            nodes, [r["exact_median_s"] * 1000.0 for r in crossover_seq],
            marker="o", linewidth=1.8, label="Exact direct sum",
        )
        ax.plot(
            nodes, [r["bh_total_median_s"] * 1000.0 for r in crossover_seq],
            marker="s", linewidth=1.8, label="Barnes–Hut (tree + centers + walk)",
        )
        ax.set_title("k49: direct vs Barnes–Hut repulsion crossover")
        ax.set_xlabel("Sampled points (n)")
        ax.set_ylabel("Median repulsion time (ms)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.25, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "repulsion_crossover.png", dpi=180)
        plt.close(fig)




def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-plots", action="store_true",
        help="write CSV summaries only; do not attempt to import matplotlib",
    )
    args = parser.parse_args()

    rows = load_timings()
    summaries = summarise_runs(rows)
    speedups = make_speedups(summaries)
    exact_bh = make_k49_exact_vs_bh(rows)
    prediction = make_prediction_comparison(summaries)
    crossover = load_crossover()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_fields = [
        "graph", "backend", "mode", "threads", "n_runs", "n", "nnz",
        "read_median_s", "compute_total_median_s", "end_to_end_median_s",
        *[p.replace("_s", "_median_s") for p in PHASES],
        "sum_of_phase_medians_s",
    ]
    write_csv(OUT_DIR / "run_summary.csv", summaries, summary_fields)
    write_csv(
        OUT_DIR / "speedups.csv", speedups,
        ["graph", "backend", "threads", "n_runs", "sequential_baseline_s",
         "parallel_compute_median_s", "speedup_vs_sequential", "parallel_efficiency"],
    )
    write_csv(
        OUT_DIR / "k49_exact_vs_bh.csv", exact_bh,
        ["graph", "backend", "threads", "exact_runs", "bh_runs",
         "exact_repulsion_median_s", "bh_tree_centers_walk_median_s",
         "exact_over_bh_speedup"],
    )
    prediction_fields = list(prediction[0].keys()) if prediction else []
    write_csv(
        OUT_DIR / "coPapersDBLP_prediction_comparison.csv",
        prediction, prediction_fields,
    )
    if crossover:
        crossover_fields = list(crossover[0].keys())
        write_csv(
            OUT_DIR / "repulsion_crossover_summary.csv",
            crossover, crossover_fields,
        )

    if not args.no_plots:
        create_plots(summaries, exact_bh, prediction, crossover)

    measured_rows = sum(
        1 for row in rows
        if math.isclose(row["theta"], 0.5, rel_tol=0.0, abs_tol=1.0e-12)
    )
    excluded_rows = len(rows) - measured_rows
    print(
        f"Read {len(rows)} timing rows; used {measured_rows} theta=0.5 "
        f"measurements and excluded {excluded_rows} other-parameter row(s); "
        f"produced {len(summaries)} configuration summaries."
    )
    print(f"CSV summaries: {OUT_DIR}")
    if not args.no_plots:
        print(f"Figures: {FIGURE_DIR}")
    print("Compute time excludes read_s; end_to_end_median_s includes it.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
