#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

CSV_RE = re.compile(r"BENCH_CSV,([^\n\r]+)")
FIT_RE = re.compile(r"BENCH_FIT_CSV,([^\n\r]+)")

SRC_LABEL = {
    "tinympc": "TinyMPC (MCU)",
    "fpga_float": "FPGA float",
    "fpga_fixed": "FPGA fixed",
}
SRC_COLOR = {
    "tinympc": "#1f77b4",
    "fpga_float": "#ff7f0e",
    "fpga_fixed": "#2ca02c",
}


@dataclass
class Point:
    H: int
    it: int
    avg_us: float


@dataclass
class Fit:
    H: int
    t0_us: float
    k_iter_us: float


def parse_log(path: Path) -> List[Point]:
    pts: List[Point] = []
    text = path.read_text()
    for m in CSV_RE.finditer(text):
        row = next(csv.reader([m.group(1)]))
        if len(row) != 11:
            continue
        pts.append(Point(H=int(row[0]), it=int(row[1]), avg_us=float(row[3])))
    pts.sort(key=lambda p: (p.H, p.it))
    return pts


def parse_fits(path: Path) -> Dict[int, Fit]:
    text = path.read_text()
    out: Dict[int, Fit] = {}
    for m in FIT_RE.finditer(text):
        row = next(csv.reader([m.group(1)]))
        if len(row) != 4:
            continue
        H = int(row[0])
        out[H] = Fit(H=H, t0_us=float(row[1]), k_iter_us=float(row[2]))
    return out


def by_hi(pts: List[Point]) -> Dict[Tuple[int, int], Point]:
    return {(p.H, p.it): p for p in pts}


def grouped_h(pts: List[Point]) -> Dict[int, List[Point]]:
    out: Dict[int, List[Point]] = {}
    for p in pts:
        out.setdefault(p.H, []).append(p)
    for H in out:
        out[H].sort(key=lambda p: p.it)
    return out


def save(fig: plt.Figure, outdir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(outdir / name, dpi=180)
    plt.close(fig)


def max_feasible_iter_by_h(pts: List[Point], budget_us: float) -> Dict[int, int]:
    g = grouped_h(pts)
    out: Dict[int, int] = {}
    for H, hs in g.items():
        feas = [p.it for p in hs if p.avg_us <= budget_us]
        out[H] = max(feas) if feas else 0
    return out


def per_iter_from_k10(points: List[Point]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for p in points:
        if p.it == 10:
            out[p.H] = p.avg_us / 10.0
    return out


def tiny_measured_kmax_by_h(points: List[Point], budget_us: float) -> Dict[int, int]:
    return max_feasible_iter_by_h(points, budget_us)


def fpga_model_kmax_by_h(per_iter: Dict[int, float], budget_us: float) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for H, piter in per_iter.items():
        out[H] = max(0, int(math.floor(budget_us / piter)))
    return out


def plot_runtime_vs_h_k10(data: Dict[str, List[Point]], outdir: Path) -> None:
    horizons = sorted({p.H for pts in data.values() for p in pts})
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for src in ["tinympc", "fpga_float", "fpga_fixed"]:
        table = by_hi(data[src])
        ys = [table[(H, 10)].avg_us for H in horizons]
        ax.plot(horizons, ys, marker="o", linewidth=2.2, color=SRC_COLOR[src], label=SRC_LABEL[src])
    ax.set_title("Runtime scaling at fixed ADMM iterations (k=10)")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Average solve time [us]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, outdir, "01_runtime_vs_h_k10.png")


def plot_500hz_headroom_model(data: Dict[str, List[Point]], outdir: Path) -> Dict[str, Dict[int, int]]:
    budget_us = 2000.0
    comm_overhead_us = 100.0
    horizons = sorted({p.H for pts in data.values() for p in pts})
    tiny_m = tiny_measured_kmax_by_h(data["tinympc"], budget_us)
    flt_m = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_float"]), max(0.0, budget_us - comm_overhead_us))
    fix_m = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_fixed"]), max(0.0, budget_us - comm_overhead_us))

    tiny_vals = [tiny_m.get(H, 0) for H in horizons]
    tiny_plot = [np.nan if v == 0 else v for v in tiny_vals]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(horizons, tiny_plot, marker="o", linewidth=2.2, color=SRC_COLOR["tinympc"], label="TinyMPC measured")
    ax.plot(horizons, [flt_m.get(H, 0) for H in horizons], marker="o", linewidth=2.2, color=SRC_COLOR["fpga_float"], label="FPGA float model")
    ax.plot(horizons, [fix_m.get(H, 0) for H in horizons], marker="o", linewidth=2.2, color=SRC_COLOR["fpga_fixed"], label="FPGA fixed model")
    ax.set_title("500 Hz feasibility with 100 us SPI overhead")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Max feasible ADMM iterations")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, outdir, "02_500hz_headroom_model.png")
    return {"tinympc": tiny_m, "fpga_float": flt_m, "fpga_fixed": fix_m}


def plot_max_iter_vs_h_by_rate_model(data: Dict[str, List[Point]], outdir: Path) -> None:
    horizons = sorted({p.H for pts in data.values() for p in pts})
    rates_hz = [100, 250, 500]
    budgets = {r: 1e6 / r for r in rates_hz}
    comm_overhead_us = 100.0

    fig, axes = plt.subplots(1, len(rates_hz), figsize=(16.2, 5.3), sharey=True)
    for i, r in enumerate(rates_hz):
        b = budgets[r]
        tiny_m = tiny_measured_kmax_by_h(data["tinympc"], b)
        flt_m = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_float"]), max(0.0, b - comm_overhead_us))
        fix_m = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_fixed"]), max(0.0, b - comm_overhead_us))

        ax = axes[i]
        tiny_vals = [tiny_m.get(H, 0) for H in horizons]
        tiny_plot = [np.nan if v == 0 else v for v in tiny_vals]
        ax.plot(horizons, tiny_plot, marker="o", linewidth=2.0, color=SRC_COLOR["tinympc"], label="TinyMPC measured")
        ax.plot(horizons, [flt_m.get(H, 0) for H in horizons], marker="o", linewidth=2.0, color=SRC_COLOR["fpga_float"], label="FPGA float model")
        ax.plot(horizons, [fix_m.get(H, 0) for H in horizons], marker="o", linewidth=2.0, color=SRC_COLOR["fpga_fixed"], label="FPGA fixed model")
        ax.set_title(
            f"{r} Hz (budget {b:.0f} us)\nFPGA compute {b-comm_overhead_us:.0f} us",
            fontsize=10,
        )
        ax.set_xlabel("Horizon H")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Max feasible ADMM iterations")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.97),
    )
    fig.subplots_adjust(top=0.84, wspace=0.04)
    fig.savefig(outdir / "03_max_iter_vs_h_by_rate_model.png", dpi=180)
    plt.close(fig)


def plot_kmax_vs_rate_at_h(data: Dict[str, List[Point]], outdir: Path, h_sel: int = 20) -> None:
    rates_hz = [100, 250, 500]
    budgets = {r: 1e6 / r for r in rates_hz}
    comm_overhead_us = 100.0

    tiny_vals: List[int] = []
    flt_vals: List[int] = []
    fix_vals: List[int] = []

    for r in rates_hz:
        b = budgets[r]
        tiny_m = tiny_measured_kmax_by_h(data["tinympc"], b)
        flt_m = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_float"]), max(0.0, b - comm_overhead_us))
        fix_m = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_fixed"]), max(0.0, b - comm_overhead_us))

        tiny_vals.append(tiny_m.get(h_sel, 0))
        flt_vals.append(flt_m.get(h_sel, 0))
        fix_vals.append(fix_m.get(h_sel, 0))

    x = np.arange(len(rates_hz), dtype=float)
    w = 0.24

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    b1 = ax.bar(x - w, tiny_vals, width=w, color=SRC_COLOR["tinympc"], label="TinyMPC measured")
    b2 = ax.bar(x, flt_vals, width=w, color=SRC_COLOR["fpga_float"], label="FPGA float model")
    b3 = ax.bar(x + w, fix_vals, width=w, color=SRC_COLOR["fpga_fixed"], label="FPGA fixed model")

    for bars in [b1, b2, b3]:
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x, [str(r) for r in rates_hz])
    ax.set_xlabel("Control rate [Hz]")
    ax.set_ylabel("Max feasible ADMM iterations")
    ax.set_title(f"Feasible iterations at fixed horizon for specific control frequency (H={h_sel})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    save(fig, outdir, "05_kmax_vs_rate_h20.png")


def plot_speedup_vs_h_k10(data: Dict[str, List[Point]], outdir: Path) -> None:
    t = by_hi(data["tinympc"])
    flt = by_hi(data["fpga_float"])
    fix = by_hi(data["fpga_fixed"])
    horizons = sorted({h for h, it in t.keys() if it == 10})

    sp_flt = [t[(H, 10)].avg_us / flt[(H, 10)].avg_us for H in horizons]
    sp_fix = [t[(H, 10)].avg_us / fix[(H, 10)].avg_us for H in horizons]

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.plot(horizons, sp_flt, marker="o", linewidth=2.2, color=SRC_COLOR["fpga_float"], label="TinyMPC / FPGA float")
    ax.plot(horizons, sp_fix, marker="o", linewidth=2.2, color=SRC_COLOR["fpga_fixed"], label="TinyMPC / FPGA fixed")
    ax.set_title("Speedup at k=10 versus horizon")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Speedup")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, outdir, "04_speedup_vs_h_k10.png")


def plot_median_normalized_costs(data: Dict[str, List[Point]], outdir: Path) -> None:
    sources = ["tinympc", "fpga_float", "fpga_fixed"]
    labels = ["TinyMPC", "FPGA float", "FPGA fixed"]
    vals = [float(np.median([p.avg_us / (p.it * p.H) for p in data[s]])) for s in sources]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(np.arange(len(vals)), vals, color=[SRC_COLOR[s] for s in sources], width=0.62)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(np.arange(len(vals)), labels)
    ax.set_ylabel(r"Median time per ADMM iteration per horizon step [$\mu s/(\mathrm{iter}\cdot\mathrm{step})$]")
    ax.set_title("Median time per ADMM iteration per horizon step")
    ax.grid(True, axis="y", alpha=0.3)
    save(fig, outdir, "06_median_normalized_costs.png")


def write_summary(data: Dict[str, List[Point]], outdir: Path, kmax_500: Dict[str, Dict[int, int]]) -> None:
    lines = ["Thesis Results Summary", ""]
    for src in ["tinympc", "fpga_float", "fpga_fixed"]:
        vals = [p.avg_us / (p.it * p.H) for p in data[src]]
        med = float(np.median(vals)) if vals else float("nan")
        lines.append(f"{SRC_LABEL[src]} median time per ADMM iteration per horizon step: {med:.6f} us/(iter*step)")

    lines.append("")
    lines.append("500 Hz max iterations by horizon:")
    for src in ["tinympc", "fpga_float", "fpga_fixed"]:
        lines.append(f"  {src}: {kmax_500[src]}")

    outdir.joinpath("summary.txt").write_text("\n".join(lines) + "\n")


def write_table_data(data: Dict[str, List[Point]], outdir: Path) -> None:
    budget = 2000.0
    comm_overhead_us = 100.0
    horizons = sorted({p.H for pts in data.values() for p in pts})
    tiny = tiny_measured_kmax_by_h(data["tinympc"], budget)
    flt = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_float"]), max(0.0, budget - comm_overhead_us))
    fix = fpga_model_kmax_by_h(per_iter_from_k10(data["fpga_fixed"]), max(0.0, budget - comm_overhead_us))

    lines = ["H,tiny_measured,fpga_float_model,fpga_fixed_model"]
    for H in horizons:
        lines.append(f"{H},{tiny.get(H,0)},{flt.get(H,0)},{fix.get(H,0)}")
    outdir.joinpath("500hz_kmax_table.csv").write_text("\n".join(lines) + "\n")


def main() -> int:
    root = Path(__file__).resolve().parent
    outdir = root / "thesis_results_plots"
    outdir.mkdir(parents=True, exist_ok=True)

    data = {
        "tinympc": parse_log(root / "res.csv"),
        "fpga_float": parse_log(root / "fpga_float_res_projected_iters.csv"),
        "fpga_fixed": parse_log(root / "fpga_res_projected_iters.csv"),
    }

    plot_runtime_vs_h_k10(data, outdir)
    kmax_500 = plot_500hz_headroom_model(data, outdir)
    plot_max_iter_vs_h_by_rate_model(data, outdir)
    plot_kmax_vs_rate_at_h(data, outdir, h_sel=20)
    plot_speedup_vs_h_k10(data, outdir)
    plot_median_normalized_costs(data, outdir)
    write_summary(data, outdir, kmax_500)
    write_table_data(data, outdir)
    print(f"Wrote thesis plots to: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
