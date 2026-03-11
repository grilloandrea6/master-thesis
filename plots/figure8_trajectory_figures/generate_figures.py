#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"

PAIR_1_A = DATA_DIR / "fpga_patched_trajectory.csv"
PAIR_1_B = DATA_DIR / "tinympc_500hz_patched_correct_2.csv"
PAIR_2_A = DATA_DIR / "tinympc_trajectory.csv"
PAIR_2_B = DATA_DIR / "fpga_traj_1.csv"
REFERENCE_CSV = DATA_DIR / "trajectory_refs.csv"

PAIR_1_PNG = FIGURES_DIR / "fpga_patched_vs_tinympc_patched_xy_overlay_aligned.png"
PAIR_2_PNG = FIGURES_DIR / "tinympc_vs_fpga_traj_1_xy_overlay_aligned.png"

ALIGN_SPACE_COLS = ["x", "y", "z"]
MAX_LAG_S = 2.0
MIN_POINTS = 3

# Manual row slicing for cleaner single-pass figures.
# Use Python slice semantics: start inclusive, end exclusive, None keeps the full range.
PAIR_1_REF_ROW_START = None
PAIR_1_REF_ROW_END = None
PAIR_1_A_ROW_START = 500 # fpga patched
PAIR_1_A_ROW_END = 1300
PAIR_1_B_ROW_START = 350 #tinympc patched
PAIR_1_B_ROW_END = 1070

PAIR_2_REF_ROW_START = None
PAIR_2_REF_ROW_END = None
PAIR_2_A_ROW_START = 500
PAIR_2_A_ROW_END = 880
PAIR_2_B_ROW_START = 450
PAIR_2_B_ROW_END = 830

# Manual alignment parameters applied before plotting.
PAIR_1_A_LAG_S = 0.757180
PAIR_1_A_DX = -0.383558
PAIR_1_A_DY = 0.598284
PAIR_1_A_DZ = -0.289005

PAIR_1_B_LAG_S = 0.971674
PAIR_1_B_DX = -0.439716
PAIR_1_B_DY = 0.580961
PAIR_1_B_DZ = -0.313049

PAIR_2_A_LAG_S = 2.003394
PAIR_2_A_DX = -0.046583
PAIR_2_A_DY = 0.008566
PAIR_2_A_DZ = -0.180410

PAIR_2_B_LAG_S = 1.999940
PAIR_2_B_DX = -0.470030
PAIR_2_B_DY = 0.519892
PAIR_2_B_DZ = -0.297075

# Shared XY plot window for both figures.
PLOT_X_MIN = -0.65
PLOT_X_MAX = 0.65
PLOT_Y_MIN = -0.65
PLOT_Y_MAX = 0.65



def _as_float(value: str) -> float:
    return float(value.strip())


def _safe_dt_from_time(t: np.ndarray) -> float | None:
    if t.size < 2:
        return None
    dt = np.diff(t)
    dt = dt[dt > 0.0]
    if dt.size == 0:
        return None
    return float(np.median(dt))


def load_hw_log(path: Path) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)

    if not rows:
        return {"name": path.stem, "path": path, "n": 0, "t": np.array([], dtype=np.float64), "data": {}}

    t_ms = np.array([_as_float(row["time_ms"]) for row in rows], dtype=np.float64)
    t = (t_ms - t_ms[0]) / 1000.0
    data = {
        "x": np.array([_as_float(row["state_x"]) for row in rows], dtype=np.float64),
        "y": np.array([_as_float(row["state_y"]) for row in rows], dtype=np.float64),
        "z": np.array([_as_float(row["state_z"]) for row in rows], dtype=np.float64),
    }
    return {"name": path.stem, "path": path, "n": len(rows), "t": t, "data": data}


def _qtorp_to_rpy(rp0: np.ndarray, rp1: np.ndarray, rp2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rp_norm2 = rp0 * rp0 + rp1 * rp1 + rp2 * rp2
    qw = 1.0 / np.sqrt(1.0 + rp_norm2)
    qx = rp0 * qw
    qy = rp1 * qw
    qz = rp2 * qw

    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch_arg = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(pitch_arg)
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def load_generated_reference(path: Path) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)

    if not rows:
        return {"name": path.stem, "path": path, "n": 0, "t": np.array([], dtype=np.float64), "data": {}}

    t = np.array([_as_float(row["t"]) for row in rows], dtype=np.float64)
    x = np.array([_as_float(row["x0"]) for row in rows], dtype=np.float64)
    y = np.array([_as_float(row["x1"]) for row in rows], dtype=np.float64)
    z = np.array([_as_float(row["x2"]) for row in rows], dtype=np.float64)
    rp0 = np.array([_as_float(row["x3"]) for row in rows], dtype=np.float64)
    rp1 = np.array([_as_float(row["x4"]) for row in rows], dtype=np.float64)
    rp2 = np.array([_as_float(row["x5"]) for row in rows], dtype=np.float64)
    roll, pitch, yaw = _qtorp_to_rpy(rp0, rp1, rp2)
    data = {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}
    return {"name": path.stem, "path": path, "n": len(rows), "t": t, "data": data}


def _aligned_grid(ta: np.ndarray, tb_shifted: np.ndarray, dt: float, min_points: int) -> np.ndarray | None:
    t0 = max(float(ta[0]), float(tb_shifted[0]))
    t1 = min(float(ta[-1]), float(tb_shifted[-1]))
    if not (t1 > t0):
        return None
    n = int(math.floor((t1 - t0) / dt)) + 1
    if n < min_points:
        return None
    return np.linspace(t0, t0 + dt * (n - 1), n)


def _interp_vec(ds: dict[str, Any], cols: list[str], t_grid: np.ndarray, t_shift: float = 0.0) -> np.ndarray:
    arr = np.zeros((t_grid.size, len(cols)), dtype=np.float64)
    t_src = ds["t"] + t_shift
    for j, col in enumerate(cols):
        arr[:, j] = np.interp(t_grid, t_src, ds["data"][col])
    return arr


def fit_lag_and_translation(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    max_lag_s: float,
    min_points: int,
) -> tuple[float, np.ndarray]:
    da = _safe_dt_from_time(a["t"])
    db = _safe_dt_from_time(b["t"])
    if da is None or db is None:
        return 0.0, np.zeros(3, dtype=np.float64)

    dt = min(da, db)
    if dt <= 0:
        return 0.0, np.zeros(3, dtype=np.float64)

    n_steps = int(round(max_lag_s / dt))
    lags = np.arange(-n_steps, n_steps + 1, dtype=np.int64) * dt

    best_lag = 0.0
    best_offset = np.zeros(3, dtype=np.float64)
    best_score = float("inf")

    for lag in lags:
        t_grid = _aligned_grid(a["t"], b["t"] + lag, dt, min_points)
        if t_grid is None:
            continue
        a_xyz = _interp_vec(a, ALIGN_SPACE_COLS, t_grid, 0.0)
        b_xyz = _interp_vec(b, ALIGN_SPACE_COLS, t_grid, lag)
        offset = np.mean(a_xyz - b_xyz, axis=0)
        err = a_xyz - (b_xyz + offset[None, :])
        score = float(np.sqrt(np.mean(err * err)))
        if score < best_score:
            best_score = score
            best_lag = float(lag)
            best_offset = offset

    return best_lag, best_offset


def apply_alignment(ds: dict[str, Any], lag_s: float, xyz_offset: np.ndarray) -> dict[str, Any]:
    data = {k: np.array(v, copy=True) for k, v in ds["data"].items()}
    if "x" in data:
        data["x"] = data["x"] + xyz_offset[0]
    if "y" in data:
        data["y"] = data["y"] + xyz_offset[1]
    if "z" in data:
        data["z"] = data["z"] + xyz_offset[2]
    return {
        "name": ds["name"],
        "path": ds["path"],
        "n": ds["n"],
        "t": ds["t"] + lag_s,
        "data": data,
    }


def slice_dataset(ds: dict[str, Any], row_start: int | None, row_end: int | None) -> dict[str, Any]:
    if ds["n"] < 1:
        return ds
    sliced_t = ds["t"][row_start:row_end]
    if sliced_t.size == 0:
        return ds
    trimmed_data = {k: v[row_start:row_end] for k, v in ds["data"].items()}
    trimmed_t = sliced_t - sliced_t[0]
    return {
        "name": ds["name"],
        "path": ds["path"],
        "n": int(trimmed_t.size),
        "t": trimmed_t,
        "data": trimmed_data,
    }


def plot_xy_overlay_aligned(
    path: Path,
    reference: dict[str, Any],
    others: list[dict[str, Any]],
    row_ranges: list[tuple[int | None, int | None]],
    ref_row_range: tuple[int | None, int | None],
    alignments: list[tuple[float, float, float, float]],
) -> None:
    reference_trimmed = slice_dataset(reference, ref_row_range[0], ref_row_range[1])
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    ax.plot(
        reference_trimmed["data"]["x"],
        reference_trimmed["data"]["y"],
        color="#ff7f0e",
        lw=2.0,
        ls="--",
        label="Trajectory Reference",
    )

    for ds, row_range, alignment in zip(others, row_ranges, alignments):
        lag_s, dx, dy, dz = alignment
        xyz_offset = np.array([dx, dy, dz], dtype=np.float64)
        print(
            f"{path.name}: {ds['name']} alignment "
            f"lag_s={lag_s:.6f} "
            f"dx={xyz_offset[0]:.6f} dy={xyz_offset[1]:.6f} dz={xyz_offset[2]:.6f}"
        )
        aligned = apply_alignment(ds, lag_s, xyz_offset)
        trimmed = slice_dataset(aligned, row_range[0], row_range[1])
        x_aligned = trimmed["data"]["x"]
        y_aligned = trimmed["data"]["y"]
        if "tinympc" in ds["name"].lower():
            color = "#2ca02c"
            linestyle = "-"
            label = "TinyMPC Mocap Data"
        else:
            color = "#1f77b4"
            linestyle = "-"
            label = "FPGA Mocap Data"
        ax.plot(
            x_aligned,
            y_aligned,
            color=color,
            lw=2.0,
            ls=linestyle,
            label=label,
        )

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True)
    ax.set_xlim(PLOT_X_MIN, PLOT_X_MAX)
    ax.set_ylim(PLOT_Y_MIN, PLOT_Y_MAX)
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(exist_ok=True)
    reference = load_generated_reference(REFERENCE_CSV)
    pair_1_a = load_hw_log(PAIR_1_A)
    pair_1_b = load_hw_log(PAIR_1_B)
    pair_2_a = load_hw_log(PAIR_2_A)
    pair_2_b = load_hw_log(PAIR_2_B)

    plot_xy_overlay_aligned(
        PAIR_1_PNG,
        reference,
        [pair_1_a, pair_1_b],
        [
            (PAIR_1_A_ROW_START, PAIR_1_A_ROW_END),
            (PAIR_1_B_ROW_START, PAIR_1_B_ROW_END),
        ],
        (PAIR_1_REF_ROW_START, PAIR_1_REF_ROW_END),
        [
            (PAIR_1_A_LAG_S, PAIR_1_A_DX, PAIR_1_A_DY, PAIR_1_A_DZ),
            (PAIR_1_B_LAG_S, PAIR_1_B_DX, PAIR_1_B_DY, PAIR_1_B_DZ),
        ],
    )
    plot_xy_overlay_aligned(
        PAIR_2_PNG,
        reference,
        [pair_2_a, pair_2_b],
        [
            (PAIR_2_A_ROW_START, PAIR_2_A_ROW_END),
            (PAIR_2_B_ROW_START, PAIR_2_B_ROW_END),
        ],
        (PAIR_2_REF_ROW_START, PAIR_2_REF_ROW_END),
        [
            (PAIR_2_A_LAG_S, PAIR_2_A_DX, PAIR_2_A_DY, PAIR_2_A_DZ),
            (PAIR_2_B_LAG_S, PAIR_2_B_DX, PAIR_2_B_DY, PAIR_2_B_DZ),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
