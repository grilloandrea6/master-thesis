#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"

SIM_TRAJECTORY_CSV = DATA_DIR / "simulation_trajectory.csv"
SIM_TRAJECTORY_REFS_CSV = DATA_DIR / "simulation_trajectory_refs.csv"
SIM_DATA_H = DATA_DIR / "simulation_data.h"
REAL_LOG_CSV = DATA_DIR / "real_mocap_log.csv"
NOMINAL_CSV = DATA_DIR / "nominal_trajectory_refs.csv"
BACKGROUND_JPG = DATA_DIR / "top_view_background.jpg"

SIM_XY_PNG = FIGURES_DIR / "simulation_xy.png"
SIM_TIME_PNG = FIGURES_DIR / "simulation_position_time.png"
REAL_OVERLAY_PNG = FIGURES_DIR / "real_deployment_overlay.png"
TRAJ_START_STEP = 0
REAL_OVERLAY_PADDING = -0.2

# Constraint settings consistent with the trajectory bundle.
TRAJ_SHAPE = "star_hold"
AMP_X = 2.0
AMP_Y = 2.0
STAR_INNER_RATIO = 0.25
XY_MIN = -1.0
XY_MAX = 1.0

# Manual alignment for the real-deployment background overlay.
IMAGE_PADDING_RATIO = 0.13
IMAGE_SCALE = 1.00
IMAGE_DX = 0.00
IMAGE_DY = 0.0
IMAGE_ROTATION_DEG = 1.5
IMAGE_ALPHA = 1.0
BLACK_TRANSPARENCY_THRESHOLD = 0.10


def effective_xy_bounds() -> tuple[float, float]:
    xy_bound_shift = 0.0
    if TRAJ_SHAPE == "star_hold":
        diagonal_angle = np.arctan2(AMP_X, AMP_Y)
        xy_bound_shift = AMP_X * STAR_INNER_RATIO * np.cos(diagonal_angle)
    return XY_MIN - xy_bound_shift, XY_MAX - xy_bound_shift


def square_extent(points: np.ndarray, padding_ratio: float) -> list[float]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    halfspan = 0.5 * max(maxs[0] - mins[0], maxs[1] - mins[1])
    halfspan *= 1.0 + padding_ratio
    return [
        float(center[0] - halfspan),
        float(center[0] + halfspan),
        float(center[1] - halfspan),
        float(center[1] + halfspan),
    ]


def tuned_image_extent(base_extent: list[float]) -> list[float]:
    x0, x1, y0, y1 = base_extent
    cx = 0.5 * (x0 + x1) + IMAGE_DX
    cy = 0.5 * (y0 + y1) + IMAGE_DY
    hx = 0.5 * (x1 - x0) * IMAGE_SCALE
    hy = 0.5 * (y1 - y0) * IMAGE_SCALE
    return [cx - hx, cx + hx, cy - hy, cy + hy]


def load_background_rgba(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGBA")
    rgba = np.asarray(image, dtype=np.float32) / 255.0
    rgb = rgba[..., :3]
    black_mask = np.linalg.norm(rgb, axis=2) < BLACK_TRANSPARENCY_THRESHOLD
    rgba[..., 3] = np.where(black_mask, 0.0, rgba[..., 3] * IMAGE_ALPHA)
    return rgba


def load_nominal_xy(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    t_values: list[float] = []
    xy: list[tuple[float, float]] = []
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            t_values.append(float(row["t"]))
            xy.append((float(row["x0"]), float(row["x1"])))

    return np.asarray(t_values, dtype=np.float64), np.asarray(xy, dtype=np.float64)


def trim_leading_zero_xy(t_nom: np.ndarray, xy_nom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nonzero = np.flatnonzero(np.linalg.norm(xy_nom, axis=1) > 1e-9)
    if nonzero.size == 0:
        return t_nom.copy(), xy_nom.copy()
    start = int(nonzero[0])
    return t_nom[start:] - t_nom[start], xy_nom[start:]


def load_simulation_xy(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    t_values: list[float] = []
    xy: list[tuple[float, float]] = []
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            t_values.append(float(row["t"]))
            xy.append((float(row["x0"]), float(row["x1"])))
    return np.asarray(t_values, dtype=np.float64), np.asarray(xy, dtype=np.float64)


def parse_define_value(header_path: Path, name: str) -> str:
    needle = f"#define {name} "
    with header_path.open() as handle:
        for line in handle:
            if line.startswith(needle):
                return line[len(needle) :].strip()
    raise RuntimeError(f"Missing {name} in {header_path}")


def load_simulation_config(header_path: Path) -> tuple[float, float, int]:
    xy_min_eff = float(parse_define_value(header_path, "XY_MIN"))
    xy_max_eff = float(parse_define_value(header_path, "XY_MAX"))
    traj_warmstart_pad = int(parse_define_value(header_path, "TRAJ_WARMSTART_PAD"))
    return xy_min_eff, xy_max_eff, traj_warmstart_pad


def build_aligned_reference_for_sim(
    sim_t: np.ndarray, nom_t: np.ndarray, nom_xy: np.ndarray, traj_warmstart_pad: int
) -> tuple[np.ndarray, np.ndarray]:
    sim_dt = float(sim_t[1] - sim_t[0])
    nom_dt = float(nom_t[1] - nom_t[0])
    traj_tick_div = max(1, int(round(nom_dt / sim_dt)))

    aligned_xy = np.zeros((sim_t.shape[0], 2), dtype=np.float64)
    active_mask = np.zeros(sim_t.shape[0], dtype=bool)
    for i in range(sim_t.shape[0]):
        i_eff = max(0, i - 1)
        if i_eff < TRAJ_START_STEP:
            continue
        traj_sample = (i_eff - TRAJ_START_STEP) // traj_tick_div
        ref_idx = traj_sample - traj_warmstart_pad
        if 0 <= ref_idx < nom_xy.shape[0]:
            aligned_xy[i, :] = nom_xy[ref_idx, :]
            active_mask[i] = True
    return aligned_xy, active_mask


def load_real_zeroed_mocap(csv_path: Path) -> np.ndarray:
    mocap_xy: list[tuple[float, float]] = []
    setpoint_xy: list[tuple[float, float]] = []
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mocap_xy.append((float(row["mocap_x"]), float(row["mocap_y"])))
            setpoint_xy.append((float(row["setpoint_x"]), float(row["setpoint_y"])))

    mocap = np.asarray(mocap_xy, dtype=np.float64)
    offset = np.median(np.asarray(setpoint_xy, dtype=np.float64), axis=0)
    return mocap - offset


def plot_simulation_xy(
    sim_t: np.ndarray,
    sim_xy: np.ndarray,
    aligned_nom_xy: np.ndarray,
    xy_min_eff: float,
    xy_max_eff: float,
) -> None:
    del sim_t
    all_points = np.vstack(
        [
            sim_xy,
            aligned_nom_xy,
            np.array(
                [
                    [xy_min_eff, xy_min_eff],
                    [xy_min_eff, xy_max_eff],
                    [xy_max_eff, xy_min_eff],
                    [xy_max_eff, xy_max_eff],
                ],
                dtype=np.float64,
            ),
        ]
    )
    extent = square_extent(all_points, 0.12)

    fig, ax = plt.subplots(figsize=(6.6, 6.6), constrained_layout=True)
    ax.plot(
        [xy_min_eff, xy_max_eff, xy_max_eff, xy_min_eff, xy_min_eff],
        [xy_min_eff, xy_min_eff, xy_max_eff, xy_max_eff, xy_min_eff],
        color="#111111",
        linewidth=1.8,
        linestyle="--",
        label="Constraints",
    )
    ax.plot(
        aligned_nom_xy[:, 0],
        aligned_nom_xy[:, 1],
        color="#ff7f0e",
        linewidth=2.0,
        linestyle="--",
        label="Nominal",
    )
    ax.plot(
        sim_xy[:, 0],
        sim_xy[:, 1],
        color="#1f77b4",
        linewidth=2.0,
        label="Simulation",
    )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", framealpha=0.95)
    fig.savefig(SIM_XY_PNG, dpi=220)
    plt.close(fig)


def plot_simulation_position_time(
    sim_t: np.ndarray,
    sim_xy: np.ndarray,
    aligned_nom_xy: np.ndarray,
    xy_min_eff: float,
    xy_max_eff: float,
) -> None:
    y_min = min(float(np.min(sim_xy)), float(np.min(aligned_nom_xy)), xy_min_eff)
    y_max = max(float(np.max(sim_xy)), float(np.max(aligned_nom_xy)), xy_max_eff)
    y_pad = 0.08 * max(1e-9, y_max - y_min)

    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    ax.plot(sim_t, sim_xy[:, 0], color="#1f77b4", linewidth=2.0, label="Simulation x(t)")
    ax.plot(sim_t, sim_xy[:, 1], color="#ff7f0e", linewidth=2.0, label="Simulation y(t)")
    ax.plot(
        sim_t,
        aligned_nom_xy[:, 0],
        color="#ff7f0e",
        linewidth=1.6,
        linestyle="--",
        label="Nominal x(t)",
    )
    ax.plot(
        sim_t,
        aligned_nom_xy[:, 1],
        color="#ff7f0e",
        linewidth=1.6,
        linestyle=":",
        label="Nominal y(t)",
    )
    ax.axhline(xy_min_eff, color="#111111", linewidth=1.4, linestyle="--", label="Constraint min/max")
    ax.axhline(xy_max_eff, color="#111111", linewidth=1.4, linestyle="--")
    ax.set_xlim(float(sim_t[0]), float(sim_t[-1]))
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position [m]")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", ncol=2, framealpha=0.95)
    fig.savefig(SIM_TIME_PNG, dpi=220)
    plt.close(fig)


def plot_real_overlay(real_xy: np.ndarray, nom_xy: np.ndarray) -> None:
    xy_min_eff, xy_max_eff = effective_xy_bounds()
    image = load_background_rgba(BACKGROUND_JPG)
    image_extent = tuned_image_extent(square_extent(real_xy, IMAGE_PADDING_RATIO))
    image_cx = 0.5 * (image_extent[0] + image_extent[1])
    image_cy = 0.5 * (image_extent[2] + image_extent[3])

    overlay_points = np.vstack(
        [
            real_xy,
            nom_xy,
            np.array(
                [
                    [xy_min_eff, xy_min_eff],
                    [xy_min_eff, xy_max_eff],
                    [xy_max_eff, xy_min_eff],
                    [xy_max_eff, xy_max_eff],
                ],
                dtype=np.float64,
            ),
        ]
    )
    extent = square_extent(overlay_points, REAL_OVERLAY_PADDING)

    fig, ax = plt.subplots(figsize=(6.6, 6.6), constrained_layout=True)
    transform = Affine2D().rotate_deg_around(image_cx, image_cy, IMAGE_ROTATION_DEG) + ax.transData
    ax.imshow(
        image,
        extent=image_extent,
        origin="upper",
        interpolation="bilinear",
        transform=transform,
        zorder=0,
    )
    ax.plot(
        [xy_min_eff, xy_max_eff, xy_max_eff, xy_min_eff, xy_min_eff],
        [xy_min_eff, xy_min_eff, xy_max_eff, xy_max_eff, xy_min_eff],
        color="#111111",
        linewidth=1.8,
        linestyle="--",
        label="Constraints",
        zorder=3,
    )
    ax.plot(
        nom_xy[:, 0],
        nom_xy[:, 1],
        color="#ff7f0e",
        linewidth=2.0,
        linestyle="--",
        label="Nominal",
        zorder=4,
    )
    ax.plot(real_xy[:, 0], real_xy[:, 1], color="#1f77b4", linewidth=2.1, label="MoCap data", zorder=5)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, alpha=0.20)
    ax.legend(loc="upper right", framealpha=0.95)
    fig.savefig(REAL_OVERLAY_PNG, dpi=220)
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(exist_ok=True)
    sim_t, sim_xy = load_simulation_xy(SIM_TRAJECTORY_CSV)
    sim_ref_t, sim_ref_xy = load_nominal_xy(SIM_TRAJECTORY_REFS_CSV)
    sim_xy_min_eff, sim_xy_max_eff, sim_traj_warmstart_pad = load_simulation_config(SIM_DATA_H)
    real_nom_t, real_nom_xy = load_nominal_xy(NOMINAL_CSV)
    _, nom_xy_trimmed = trim_leading_zero_xy(real_nom_t, real_nom_xy)
    real_xy = load_real_zeroed_mocap(REAL_LOG_CSV)
    aligned_nom_xy, _ = build_aligned_reference_for_sim(
        sim_t, sim_ref_t, sim_ref_xy, sim_traj_warmstart_pad
    )

    plot_simulation_xy(sim_t, sim_xy, aligned_nom_xy, sim_xy_min_eff, sim_xy_max_eff)
    plot_simulation_position_time(sim_t, sim_xy, aligned_nom_xy, sim_xy_min_eff, sim_xy_max_eff)
    plot_real_overlay(real_xy, nom_xy_trimmed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
