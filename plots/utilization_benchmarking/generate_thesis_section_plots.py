#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "thesis_section_plots"

FLOAT_CSV = ROOT / "float" / "fpga_resource_sweep.csv"
FIXED_CSV = ROOT / "fixed" / "fpga_resource_sweep.csv"
TINY_LOG = ROOT.parent / "res.csv"

# Source: STM32F405/407 datasheet (DocID022152 Rev 8), Table 20:
# Run mode at 168 MHz, external clock, all peripherals enabled, TA=25C:
# typ IDD = 87 mA at VDD=3.3 V.
STM32_POWER_W_EST = 3.3 * 0.087
K_FOCUS = 10

SRC_COLORS = {
    "tiny": "#1f77b4",
    "float": "#ff7f0e",
    "fixed": "#2ca02c",
}


def to_number(text: str):
    t = text.strip()
    if t == "":
        return t
    try:
        if any(ch in t for ch in ".eE"):
            return float(t)
        return int(t)
    except ValueError:
        return t


def load_fpga_csv(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # One file contains a duplicated header line. Skip non-numeric rows.
            try:
                int(float(row["horizon"]))
                int(float(row["admm_iters"]))
            except (ValueError, TypeError, KeyError):
                continue
            out = {k: to_number(v) for k, v in row.items()}
            rows.append(out)
    return rows


def load_tinympc_runtime_k10(path: Path) -> dict[int, float]:
    text = path.read_text()
    out: dict[int, float] = {}
    for m in re.finditer(r"BENCH_CSV,([^\n\r]+)", text):
        row = next(csv.reader([m.group(1)]))
        if len(row) != 11:
            continue
        h = int(row[0])
        k = int(row[1])
        avg_us = float(row[3])
        if k == K_FOCUS:
            out[h] = avg_us
    return out


def rows_by_k(rows: list[dict[str, object]], k: int) -> list[dict[str, object]]:
    sel = [r for r in rows if int(r["admm_iters"]) == k]
    sel.sort(key=lambda r: int(r["horizon"]))
    return sel


def max_by_h(rows: list[dict[str, object]], field: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for r in rows:
        h = int(r["horizon"])
        v = float(r[field])
        if h not in out or v > out[h]:
            out[h] = v
    return out


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUTDIR / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def padded_limits(values: list[float], pad_frac: float = 0.05) -> tuple[float, float]:
    lo = min(values)
    hi = max(values)
    span = hi - lo
    pad = span * pad_frac if span > 0 else max(abs(hi) * pad_frac, 1.0)
    return lo - pad, hi + pad


def add_spillover_legend(ax: plt.Axes) -> None:
    handles = [
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#1f77b4", label="BRAM"),
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#ff7f0e", label="LUT"),
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#2ca02c", label="DSP"),
        plt.Line2D([], [], linestyle="--", linewidth=1.2, color="#b22222", label="100% limit"),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(0.25, 0.25),
        borderaxespad=0.0,
    )


def plot_resource_k10(
    float_k10: list[dict[str, object]], fixed_k10: list[dict[str, object]]
) -> None:
    h = [int(r["horizon"]) for r in fixed_k10]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharex=True)
    specs = [
        ("bram_tile_util_pct", "BRAM utilization [%]"),
        ("slice_luts_util_pct", "LUT utilization [%]"),
        ("dsps_util_pct", "DSP utilization [%]"),
    ]
    for ax, (field, ylabel) in zip(axes, specs):
        y_float = [float(r[field]) for r in float_k10]
        y_fixed = [float(r[field]) for r in fixed_k10]
        ax.plot(h, y_float, marker="o", linewidth=2.1, color=SRC_COLORS["float"], label="FPGA float")
        ax.plot(h, y_fixed, marker="o", linewidth=2.1, color=SRC_COLORS["fixed"], label="FPGA fixed")
        ax.set_xlabel("Horizon H")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[0].legend(frameon=False)
    save(fig, "01_resource_utilization_k10.png")


def plot_resource_headroom(float_rows: list[dict[str, object]], fixed_rows: list[dict[str, object]]) -> None:
    max_bram_float = max_by_h(float_rows, "bram_tile_util_pct")
    max_bram_fixed = max_by_h(fixed_rows, "bram_tile_util_pct")
    max_lut_float = max_by_h(float_rows, "slice_luts_util_pct")
    max_lut_fixed = max_by_h(fixed_rows, "slice_luts_util_pct")

    horizons = sorted(max_bram_float.keys())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharex=True)

    ax = axes[0]
    ax.plot(horizons, [max_bram_float[h] for h in horizons], marker="o", linewidth=2.1, color=SRC_COLORS["float"], label="FPGA float")
    ax.plot(horizons, [max_bram_fixed[h] for h in horizons], marker="o", linewidth=2.1, color=SRC_COLORS["fixed"], label="FPGA fixed")
    ax.axhline(100.0, color="#b22222", linestyle="--", linewidth=1.3, label="100% limit")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Worst-case BRAM utilization [%]")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(horizons, [max_lut_float[h] for h in horizons], marker="o", linewidth=2.1, color=SRC_COLORS["float"], label="FPGA float")
    ax.plot(horizons, [max_lut_fixed[h] for h in horizons], marker="o", linewidth=2.1, color=SRC_COLORS["fixed"], label="FPGA fixed")
    ax.axhline(100.0, color="#b22222", linestyle="--", linewidth=1.3, label="100% limit")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Worst-case LUT utilization [%]")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Worst-case utilization over the full k sweep", y=1.04)
    save(fig, "02_resource_headroom_worstcase.png")


def plot_spillover_vs_h_maxk(float_rows: list[dict[str, object]], fixed_rows: list[dict[str, object]]) -> None:
    plot_spillover_vs_h_maxk_stage(
        float_rows,
        fixed_rows,
        stage="all",
        name="02_resource_spillover_h_maxk.png",
    )


def plot_spillover_vs_h_maxk_stage(
    float_rows: list[dict[str, object]],
    fixed_rows: list[dict[str, object]],
    stage: str,
    name: str,
) -> None:
    def max_series(rows: list[dict[str, object]], field: str) -> dict[int, float]:
        return max_by_h(rows, field)

    h = sorted({int(r["horizon"]) for r in float_rows})
    all_vals: list[float] = []
    for rows in [float_rows, fixed_rows]:
        for field in ["bram_tile_util_pct", "slice_luts_util_pct", "dsps_util_pct"]:
            all_vals.extend(max_series(rows, field).values())

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True, sharex=True)
    for ax, rows, title in [
        (axes[0], float_rows, "FPGA float"),
        (axes[1], fixed_rows, "FPGA fixed"),
    ]:
        bram_m = max_series(rows, "bram_tile_util_pct")
        lut_m = max_series(rows, "slice_luts_util_pct")
        dsp_m = max_series(rows, "dsps_util_pct")

        if stage == "all":
            ax.plot(h, [bram_m[x] for x in h], marker="o", linewidth=2.1, color="#1f77b4", label="BRAM")
            ax.plot(h, [lut_m[x] for x in h], marker="o", linewidth=2.1, color="#ff7f0e", label="LUT")
            ax.plot(h, [dsp_m[x] for x in h], marker="o", linewidth=2.1, color="#2ca02c", label="DSP")
        ax.axhline(100.0, color="#b22222", linestyle="--", linewidth=1.2, label="100% limit")
        ax.set_title(title)
        ax.set_xlabel("Horizon H")
        ax.set_xlim(*padded_limits(h))
        ax.set_ylim(0.0, padded_limits(all_vals)[1])
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Utilization [%]")
    add_spillover_legend(axes[0])
    save(fig, name)


def plot_spillover_presentation_builds(float_rows: list[dict[str, object]], fixed_rows: list[dict[str, object]]) -> None:
    plot_spillover_vs_h_maxk_stage(
        float_rows,
        fixed_rows,
        stage="empty",
        name="02_resource_spillover_h_maxk_empty.png",
    )
    plot_spillover_vs_h_maxk_stage(
        float_rows,
        fixed_rows,
        stage="all",
        name="02_resource_spillover_h_maxk_all.png",
    )


def plot_spillover_fixed_bram_lut(fixed_rows: list[dict[str, object]]) -> None:
    plot_spillover_fixed_bram_lut_stage(
        fixed_rows,
        stage="all",
        name="02_resource_spillover_fixed_bram_lut.png",
    )


def plot_spillover_fixed_bram_lut_stage(
    fixed_rows: list[dict[str, object]],
    stage: str,
    name: str,
) -> None:
    h = sorted({int(r["horizon"]) for r in fixed_rows})
    bram_m = max_by_h(fixed_rows, "bram_tile_util_pct")
    lut_m = max_by_h(fixed_rows, "slice_luts_util_pct")
    all_vals = list(bram_m.values()) + list(lut_m.values())

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    if stage == "all":
        ax.plot(h, [bram_m[x] for x in h], marker="o", linewidth=2.1, color="#1f77b4", label="BRAM")
        ax.plot(h, [lut_m[x] for x in h], marker="o", linewidth=2.1, color="#ff7f0e", label="LUT")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Utilization [%]")
    ax.set_xlim(*padded_limits(h))
    ax.set_ylim(0.0, padded_limits(all_vals)[1])
    ax.grid(True, alpha=0.3)
    handles = [
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#1f77b4", label="BRAM"),
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#ff7f0e", label="LUT"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    save(fig, name)


def plot_spillover_fixed_bram_lut_presentation_builds(fixed_rows: list[dict[str, object]]) -> None:
    plot_spillover_fixed_bram_lut_stage(
        fixed_rows,
        stage="empty",
        name="02_resource_spillover_fixed_bram_lut_empty.png",
    )
    plot_spillover_fixed_bram_lut_stage(
        fixed_rows,
        stage="all",
        name="02_resource_spillover_fixed_bram_lut_all.png",
    )


def plot_spillover_fixed_bram_only(fixed_rows: list[dict[str, object]]) -> None:
    h = sorted({int(r["horizon"]) for r in fixed_rows})
    bram_m = max_by_h(fixed_rows, "bram_tile_util_pct")
    lut_m = max_by_h(fixed_rows, "slice_luts_util_pct")
    all_vals = list(bram_m.values()) + list(lut_m.values())

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(h, [bram_m[x] for x in h], marker="o", linewidth=2.1, color="#1f77b4", label="BRAM")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel("Utilization [%]")
    ax.set_xlim(*padded_limits(h))
    ax.set_ylim(0.0, padded_limits(all_vals)[1])
    ax.grid(True, alpha=0.3)
    handles = [
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#1f77b4", label="BRAM"),
        plt.Line2D([], [], marker="o", linewidth=2.1, color="#ff7f0e", label="LUT"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    save(fig, "02_resource_spillover_fixed_bram_only.png")


def build_energy_table(
    tiny_k10: dict[int, float],
    float_k10: list[dict[str, object]],
    fixed_k10: list[dict[str, object]],
) -> list[dict[str, float]]:
    float_by_h = {int(r["horizon"]): r for r in float_k10}
    fixed_by_h = {int(r["horizon"]): r for r in fixed_k10}
    horizons = sorted(set(tiny_k10.keys()) & set(float_by_h.keys()) & set(fixed_by_h.keys()))

    out: list[dict[str, float]] = []
    for h in horizons:
        tiny_t = tiny_k10[h]
        fl = float_by_h[h]
        fx = fixed_by_h[h]

        tiny_e_uj = STM32_POWER_W_EST * tiny_t
        fl_t = float(fl["est_solve_us_cfg_clk"])
        fl_e_uj = float(fl["energy_per_solve_cfg_uj"])
        fx_t = float(fx["est_solve_us_cfg_clk"])
        fx_e_uj = float(fx["energy_per_solve_cfg_uj"])

        tiny_edp = tiny_e_uj * tiny_t
        fl_edp = fl_e_uj * fl_t
        fx_edp = fx_e_uj * fx_t

        out.append(
            {
                "horizon": h,
                "tiny_runtime_us": tiny_t,
                "float_runtime_us": fl_t,
                "fixed_runtime_us": fx_t,
                "tiny_energy_uj": tiny_e_uj,
                "float_energy_uj": fl_e_uj,
                "fixed_energy_uj": fx_e_uj,
                "tiny_edp_uj_us": tiny_edp,
                "float_edp_uj_us": fl_edp,
                "fixed_edp_uj_us": fx_edp,
                "tiny_over_float_energy": tiny_e_uj / fl_e_uj,
                "tiny_over_fixed_energy": tiny_e_uj / fx_e_uj,
                "float_over_fixed_energy": fl_e_uj / fx_e_uj,
                "tiny_over_float_edp": tiny_edp / fl_edp,
                "tiny_over_fixed_edp": tiny_edp / fx_edp,
                "float_over_fixed_edp": fl_edp / fx_edp,
            }
        )
    return out


def plot_energy_curves(table: list[dict[str, float]]) -> None:
    plot_energy_curves_stage(table, stage="all", name="03_energy_vs_h_k10.png")


def plot_energy_curves_stage(table: list[dict[str, float]], stage: str, name: str) -> None:
    h = [int(r["horizon"]) for r in table]
    tiny_e = [float(r["tiny_energy_uj"]) for r in table]
    fl_e = [float(r["float_energy_uj"]) for r in table]
    fx_e = [float(r["fixed_energy_uj"]) for r in table]
    all_vals = tiny_e + fl_e + fx_e

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    if stage in {"tinympc", "all"}:
        ax.plot(h, tiny_e, marker="o", linewidth=2.2, color=SRC_COLORS["tiny"], label=f"TinyMPC (MCU)")
    if stage == "all":
        ax.plot(h, fl_e, marker="o", linewidth=2.2, color=SRC_COLORS["float"], label="FPGA float")
        ax.plot(h, fx_e, marker="o", linewidth=2.2, color=SRC_COLORS["fixed"], label="FPGA fixed")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel(f"Energy per solve at k={K_FOCUS} [uJ]")
    ax.set_xlim(*padded_limits(h))
    ax.set_ylim(0.0, padded_limits(all_vals)[1])
    ax.grid(True, alpha=0.3)
    handles = [
        plt.Line2D([], [], marker="o", linewidth=2.2, color=SRC_COLORS["tiny"], label=f"TinyMPC (MCU)"),
        plt.Line2D([], [], marker="o", linewidth=2.2, color=SRC_COLORS["float"], label="FPGA float"),
        plt.Line2D([], [], marker="o", linewidth=2.2, color=SRC_COLORS["fixed"], label="FPGA fixed"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    ax.set_title("Energy per solve comparison")
    save(fig, name)


def plot_edp_curves(table: list[dict[str, float]]) -> None:
    plot_edp_curves_stage(table, stage="all", name="04_edp_vs_h_k10.png")


def plot_edp_curves_stage(table: list[dict[str, float]], stage: str, name: str) -> None:
    h = [int(r["horizon"]) for r in table]
    tiny_edp = [float(r["tiny_edp_uj_us"]) for r in table]
    fl_edp = [float(r["float_edp_uj_us"]) for r in table]
    fx_edp = [float(r["fixed_edp_uj_us"]) for r in table]
    all_vals = tiny_edp + fl_edp + fx_edp

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    if stage in {"tinympc", "all"}:
        ax.plot(h, tiny_edp, marker="o", linewidth=2.2, color=SRC_COLORS["tiny"], label="TinyMPC (MCU)")
    if stage == "all":
        ax.plot(h, fl_edp, marker="o", linewidth=2.2, color=SRC_COLORS["float"], label="FPGA float")
        ax.plot(h, fx_edp, marker="o", linewidth=2.2, color=SRC_COLORS["fixed"], label="FPGA fixed")
    ax.set_yscale("log")
    ax.set_xlabel("Horizon H")
    ax.set_ylabel(f"EDP at k={K_FOCUS} [uJ*us] (log scale)")
    ax.set_xlim(*padded_limits(h))
    ax.set_ylim(min(all_vals) * 0.9, max(all_vals) * 1.1)
    ax.grid(True, alpha=0.3, which="both")
    handles = [
        plt.Line2D([], [], marker="o", linewidth=2.2, color=SRC_COLORS["tiny"], label="TinyMPC estimate"),
        plt.Line2D([], [], marker="o", linewidth=2.2, color=SRC_COLORS["float"], label="FPGA float"),
        plt.Line2D([], [], marker="o", linewidth=2.2, color=SRC_COLORS["fixed"], label="FPGA fixed"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    ax.set_title("Energy-delay product comparison")
    save(fig, name)


def plot_energy_edp_presentation_builds(table: list[dict[str, float]]) -> None:
    for stage in ["empty", "tinympc", "all"]:
        plot_energy_curves_stage(table, stage=stage, name=f"03_energy_vs_h_k10_{stage}.png")
        plot_edp_curves_stage(table, stage=stage, name=f"04_edp_vs_h_k10_{stage}.png")


def plot_improvement_ratios(table: list[dict[str, float]]) -> None:
    h = [int(r["horizon"]) for r in table]

    en_tiny_over_float = [float(r["tiny_over_float_energy"]) for r in table]
    en_tiny_over_fixed = [float(r["tiny_over_fixed_energy"]) for r in table]
    edp_tiny_over_float = [float(r["tiny_over_float_edp"]) for r in table]
    edp_tiny_over_fixed = [float(r["tiny_over_fixed_edp"]) for r in table]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharex=True)
    width = 3.0

    # Energy ratios
    ax = axes[0]
    x_left = [x - width / 2 for x in h]
    x_right = [x + width / 2 for x in h]
    b1 = ax.bar(x_left, en_tiny_over_float, width=width, color=SRC_COLORS["float"], alpha=0.9, label="TinyMPC / FPGA float")
    b2 = ax.bar(x_right, en_tiny_over_fixed, width=width, color=SRC_COLORS["fixed"], alpha=0.9, label="TinyMPC / FPGA fixed")
    for bars in [b1, b2]:
        for rect in bars:
            y = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, y + 0.4, f"{y:.1f}x", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Energy improvement factor [x]")
    ax.set_xlabel("Horizon H")
    ax.set_title("Energy gain vs TinyMPC")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    # EDP ratios
    ax = axes[1]
    b1 = ax.bar(x_left, edp_tiny_over_float, width=width, color=SRC_COLORS["float"], alpha=0.9, label="TinyMPC / FPGA float")
    b2 = ax.bar(x_right, edp_tiny_over_fixed, width=width, color=SRC_COLORS["fixed"], alpha=0.9, label="TinyMPC / FPGA fixed")
    for bars in [b1, b2]:
        for rect in bars:
            y = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, y + 2.0, f"{y:.1f}x", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("EDP improvement factor [x]")
    ax.set_xlabel("Horizon H")
    ax.set_title("EDP gain vs TinyMPC")
    ax.grid(True, axis="y", alpha=0.3)

    save(fig, "05_improvement_factors_k10.png")


def write_energy_table(table: list[dict[str, float]]) -> None:
    out_csv = OUTDIR / "energy_edp_k10.csv"
    fields = list(table[0].keys())
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in table:
            w.writerow(row)


def write_summary(
    table: list[dict[str, float]],
    float_rows: list[dict[str, object]],
    fixed_rows: list[dict[str, object]],
) -> None:
    max_bram_float = max_by_h(float_rows, "bram_tile_util_pct")
    max_bram_fixed = max_by_h(fixed_rows, "bram_tile_util_pct")

    med_tiny_energy = statistics.median([r["tiny_energy_uj"] for r in table])
    med_float_energy = statistics.median([r["float_energy_uj"] for r in table])
    med_fixed_energy = statistics.median([r["fixed_energy_uj"] for r in table])
    med_tiny_edp = statistics.median([r["tiny_edp_uj_us"] for r in table])
    med_float_edp = statistics.median([r["float_edp_uj_us"] for r in table])
    med_fixed_edp = statistics.median([r["fixed_edp_uj_us"] for r in table])

    lines = [
        "Utilization + Energy Summary (k=10 focus)",
        "",
        f"STM32 TinyMPC power estimate: {STM32_POWER_W_EST:.4f} W",
        f"Median energy per solve [uJ]: tiny={med_tiny_energy:.3f}, float={med_float_energy:.3f}, fixed={med_fixed_energy:.3f}",
        f"Median EDP [uJ*us]: tiny={med_tiny_edp:.3f}, float={med_float_edp:.3f}, fixed={med_fixed_edp:.3f}",
        f"Median energy ratio tiny/fixed: {statistics.median([r['tiny_over_fixed_energy'] for r in table]):.3f}x",
        f"Median energy ratio tiny/float: {statistics.median([r['tiny_over_float_energy'] for r in table]):.3f}x",
        f"Median energy ratio float/fixed: {statistics.median([r['float_over_fixed_energy'] for r in table]):.3f}x",
        f"Median EDP ratio tiny/fixed: {statistics.median([r['tiny_over_fixed_edp'] for r in table]):.3f}x",
        f"Median EDP ratio tiny/float: {statistics.median([r['tiny_over_float_edp'] for r in table]):.3f}x",
        f"Median EDP ratio float/fixed: {statistics.median([r['float_over_fixed_edp'] for r in table]):.3f}x",
        "",
        f"Worst-case BRAM usage at H=70: float={max_bram_float[70]:.2f}%, fixed={max_bram_fixed[70]:.2f}%",
        f"Worst-case BRAM usage at H=80: float={max_bram_float[80]:.2f}%, fixed={max_bram_fixed[80]:.2f}%",
    ]
    (OUTDIR / "summary.txt").write_text("\n".join(lines) + "\n")


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    float_rows = load_fpga_csv(FLOAT_CSV)
    fixed_rows = load_fpga_csv(FIXED_CSV)
    tiny_k10 = load_tinympc_runtime_k10(TINY_LOG)

    float_k10 = rows_by_k(float_rows, K_FOCUS)
    fixed_k10 = rows_by_k(fixed_rows, K_FOCUS)

    # plot_resource_k10(float_k10, fixed_k10)
    plot_spillover_vs_h_maxk(float_rows, fixed_rows)
    plot_spillover_presentation_builds(float_rows, fixed_rows)
    plot_spillover_fixed_bram_lut(fixed_rows)
    plot_spillover_fixed_bram_lut_presentation_builds(fixed_rows)
    plot_spillover_fixed_bram_only(fixed_rows)

    energy_table = build_energy_table(tiny_k10, float_k10, fixed_k10)
    plot_energy_curves(energy_table)
    plot_edp_curves(energy_table)
    plot_energy_edp_presentation_builds(energy_table)
    # plot_improvement_ratios(energy_table)
    # write_energy_table(energy_table)
    # write_summary(energy_table, float_rows, fixed_rows)

    print(f"Wrote results to: {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
