#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Reproduce manuscript Figures 2-7 from deposited source-data tables."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


COLORS = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "green_light": "#B7E3C8",
    "orange": "#E69F00",
    "amber": "#C17D11",
    "vermillion": "#D55E00",
    "ink": "#202936",
    "muted": "#667085",
    "grid": "#D9DEE7",
}


def default_dataset_root() -> Path:
    script = Path(__file__).resolve()
    packaged = script.parent.parent
    if (packaged / "metadata").is_dir() and (packaged / "derived").is_dir():
        return packaged
    return script.parents[1] / "analysis_outputs" / "submission_dataset_10hz"


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.labelcolor": COLORS["ink"],
            "axes.edgecolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "lines.linewidth": 1.2,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[str]:
    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = output_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def plot_figure2(root: Path, output_dir: Path) -> list[str]:
    derived = root / "derived"
    joint_a = pd.read_csv(
        derived / "source_data_figure2_condition_a_joint_native.csv.gz"
    )
    joint_b = pd.read_csv(
        derived / "source_data_figure2_condition_b_joint_native.csv.gz"
    )
    chassis_b = pd.read_csv(
        derived / "source_data_figure2_condition_b_chassis_native.csv.gz"
    )
    current_summary = pd.read_csv(
        derived / "source_data_figure2_current_60s_summary.csv"
    )

    fig = plt.figure(figsize=(7.25, 5.35))
    outer = fig.add_gridspec(2, 2, height_ratios=(1.12, 0.88), hspace=0.38, wspace=0.30)
    group_a = outer[0, 0].subgridspec(2, 1, height_ratios=(0.58, 0.42), hspace=0.08)
    group_b = outer[0, 1].subgridspec(2, 1, height_ratios=(0.58, 0.42), hspace=0.08)
    ax_a_pos = fig.add_subplot(group_a[0])
    ax_a_proxy = fig.add_subplot(group_a[1], sharex=ax_a_pos)
    ax_b_pos = fig.add_subplot(group_b[0])
    ax_b_proxy = fig.add_subplot(group_b[1], sharex=ax_b_pos)
    ax_c = fig.add_subplot(outer[1, 0])
    ax_d = fig.add_subplot(outer[1, 1])

    ax_a_pos.plot(joint_a["elapsed_s"], joint_a["position_arm_l_joint4_rad"], color=COLORS["blue"], label="left arm J4")
    ax_a_pos.plot(joint_a["elapsed_s"], joint_a["position_arm_r_joint4_rad"], color=COLORS["orange"], label="right arm J4")
    ax_a_pos.set_title("Condition A | native motor window", loc="left", fontweight="bold")
    ax_a_pos.set_ylabel("Position\n(rad)")
    ax_a_pos.legend(ncol=2, loc="upper right", columnspacing=0.9)

    ax_b_pos.plot(joint_b["elapsed_s"], joint_b["position_body_joint2_rad"], color=COLORS["green"], label="body J2")
    ax_b_pos.plot(joint_b["elapsed_s"], joint_b["position_arm_l_joint4_rad"], color=COLORS["blue"], label="left arm J4")
    ax_b_pos.plot(joint_b["elapsed_s"], joint_b["position_arm_r_joint4_rad"], color=COLORS["orange"], label="right arm J4")
    ax_b_pos.set_title("Condition B | native motor window", loc="left", fontweight="bold")
    ax_b_pos.set_ylabel("Position\n(rad)")
    ax_b_pos.legend(ncol=3, loc="upper right", columnspacing=0.7, fontsize=5.9)

    ax_a_proxy.plot(
        joint_a["elapsed_s"],
        joint_a["sum_abs_motor_current_raw"],
        color=COLORS["blue"],
        lw=0.85,
    )
    ax_a_proxy.set_ylabel("22-joint proxy\n(raw units)")
    ax_a_proxy.set_xlabel("Elapsed time in deterministic window (s)")

    ax_b_proxy.plot(
        joint_b["elapsed_s"],
        joint_b["sum_abs_motor_current_raw"],
        color=COLORS["blue"],
        lw=0.85,
        label="22-joint proxy",
    )
    chassis_axis = ax_b_proxy.twinx()
    chassis_axis.plot(
        chassis_b["elapsed_s"],
        chassis_b["sum_abs_motor_current_raw"],
        color=COLORS["vermillion"],
        lw=0.75,
        alpha=0.82,
        label="8-channel chassis proxy",
    )
    ax_b_proxy.set_ylabel("22-joint proxy\n(raw units)")
    ax_b_proxy.set_xlabel("Elapsed time in deterministic window (s)")
    chassis_axis.set_ylabel("Chassis proxy\n(raw units)", color=COLORS["vermillion"])
    chassis_axis.tick_params(axis="y", colors=COLORS["vermillion"])
    handles = ax_b_proxy.lines + chassis_axis.lines
    ax_b_proxy.legend(handles, [line.get_label() for line in handles], ncol=2, loc="upper right", fontsize=5.8)

    for ax, condition in ((ax_c, "A"), (ax_d, "B")):
        summary = current_summary.loc[current_summary["condition"].eq(condition)]
        elapsed_h = summary["elapsed_h"].to_numpy(dtype=float)
        ax.fill_between(
            elapsed_h,
            summary["total_p10_A"].to_numpy(dtype=float),
            summary["total_p90_A"].to_numpy(dtype=float),
            color=COLORS["sky"],
            alpha=0.25,
            linewidth=0,
            label="total 10-90%",
        )
        ax.plot(
            elapsed_h,
            summary["total_median_A"],
            color=COLORS["ink"],
            lw=1.15,
            label="total median",
        )
        ax.plot(
            elapsed_h,
            summary["pack0_median_A"],
            color=COLORS["blue"],
            lw=0.85,
            label="pack 0 median",
        )
        ax.plot(
            elapsed_h,
            summary["pack1_median_A"],
            color=COLORS["orange"],
            lw=0.85,
            label="pack 1 median",
        )
        ax.set_ylim(2.0, 15.5)
        ax.set_ylabel("BMS current (A)")
        ax.set_xlabel("Elapsed clean-operation time (h)")
        ax.set_title(
            f"Condition {condition} | clean-analysis-window BMS demand",
            loc="left",
            fontweight="bold",
        )
    ax_c.legend(ncol=2, loc="upper right", fontsize=5.8, columnspacing=0.8)

    for ax in (ax_a_pos, ax_a_proxy, ax_b_pos, ax_b_proxy, ax_c, ax_d):
        ax.grid(color=COLORS["grid"], lw=0.45)
    ax_a_pos.tick_params(labelbottom=False)
    ax_b_pos.tick_params(labelbottom=False)
    panel_label(ax_a_pos, "a")
    panel_label(ax_b_pos, "b")
    panel_label(ax_c, "c")
    panel_label(ax_d, "d")
    fig.subplots_adjust(left=0.105, right=0.915, bottom=0.095, top=0.96)
    return save_figure(fig, output_dir, "fig2_multirate_motor_overview")


def plot_figure3(root: Path, output_dir: Path) -> list[str]:
    metadata = root / "metadata"
    timing = pd.read_csv(metadata / "native_motor_stream_summary.csv")
    retention = pd.read_csv(metadata / "native_to_10hz_information_retention.csv")

    labels = {
        "condition_a_joint": "A joints",
        "condition_b_joint": "B joints",
        "condition_b_chassis": "B chassis",
    }
    timing["label"] = timing["stream_id"].map(labels)
    retention["label"] = retention["stream_id"].map(labels)
    order = ["A joints", "B joints", "B chassis"]
    timing["label"] = pd.Categorical(timing["label"], order, ordered=True)
    retention["label"] = pd.Categorical(retention["label"], order, ordered=True)
    timing = timing.sort_values("label")
    retention = retention.sort_values("label")

    fig = plt.figure(figsize=(7.25, 4.45))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.92))
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    y = np.arange(len(timing))
    median = timing["positive_interval_median_ms"].to_numpy(dtype=float)
    low = median - timing["positive_interval_p01_ms"].to_numpy(dtype=float)
    high = timing["positive_interval_p99_ms"].to_numpy(dtype=float) - median
    ax_a.errorbar(
        median,
        y,
        xerr=np.vstack((low, high)),
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["sky"],
        capsize=3,
        lw=1.2,
    )
    ax_a.set_yticks(y, timing["label"].astype(str))
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Positive message interval (ms)")
    ax_a.set_title("Full-record message-header cadence", loc="left", fontweight="bold")
    for yy, row in enumerate(timing.itertuples(index=False)):
        ax_a.text(float(row.positive_interval_p99_ms) + 0.25, yy, f"{row.mean_controller_message_rate_hz:.1f} Hz", va="center", fontsize=6.5)
    ax_a.grid(axis="x", color=COLORS["grid"], lw=0.45)

    x = np.arange(len(timing))
    width = 0.35
    ax_b.bar(
        x - width / 2,
        100.0 * timing["motor_current_array_transition_fraction"],
        width,
        color=COLORS["blue"],
        label="motor-current array",
    )
    ax_b.bar(
        x + width / 2,
        100.0 * timing["position_array_transition_fraction"],
        width,
        color=COLORS["orange"],
        label="position array",
    )
    ax_b.set_xticks(x, timing["label"].astype(str), rotation=12)
    ax_b.set_ylabel("Adjacent rows with a value change (%)")
    ax_b.set_ylim(0, 105)
    ax_b.set_title(
        "Numerical updates at native cadence",
        loc="left",
        fontweight="bold",
        pad=18,
    )
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=6.1,
        frameon=False,
    )
    ax_b.grid(axis="y", color=COLORS["grid"], lw=0.45)

    metrics = (
        ("aggregate_peak_loss_pct", "summed proxy", COLORS["green"]),
        ("channel_peak_loss_median_pct", "median across channels", COLORS["sky"]),
        ("channel_peak_loss_max_pct", "maximum-loss channel", COLORS["vermillion"]),
    )
    width = 0.24
    for index, (column, label, color) in enumerate(metrics):
        ax_c.bar(
            x + (index - 1) * width,
            retention[column],
            width,
            color=color,
            label=label,
        )
    ax_c.set_xticks(x, retention["label"].astype(str), rotation=12)
    ax_c.set_ylabel("Peak loss after 10 Hz selection (%)")
    ax_c.set_ylim(0, 32)
    ax_c.set_title("Native information omitted at 10 Hz", loc="left", fontweight="bold")
    ax_c.legend(ncol=3, loc="upper center", fontsize=5.8, frameon=False)
    ax_c.grid(axis="y", color=COLORS["grid"], lw=0.45)

    for label, ax in zip("abc", (ax_a, ax_b, ax_c)):
        panel_label(ax, label)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.11, top=0.91, wspace=0.38, hspace=0.52)
    return save_figure(fig, output_dir, "fig3_motor_sampling_validation")


def plot_figure4(root: Path, output_dir: Path) -> list[str]:
    motion = pd.read_csv(root / "derived" / "condition_a_dual_arm_motion_cycle_curve.csv")
    repeatability = pd.read_csv(root / "derived" / "condition_a_dual_arm_motion_cycle_repeatability.csv")
    joint_ranges = pd.read_csv(root / "derived" / "condition_a_joint_cycle_ranges.csv")
    fig = plt.figure(figsize=(7.25, 6.35))
    grid = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.58)
    axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(2)]
    ax_a, ax_b, ax_c, ax_d = axes
    phase = motion["phase"].to_numpy(dtype=float) * 100.0

    for prefix, label, color in (
        ("pos_arm_l_joint4_rad", "Left arm joint 4", COLORS["blue"]),
        ("pos_arm_r_joint4_rad", "Right arm joint 4", COLORS["amber"]),
    ):
        ax_a.fill_between(
            phase,
            motion[f"{prefix}_p10"].to_numpy(dtype=float),
            motion[f"{prefix}_p90"].to_numpy(dtype=float),
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        ax_a.plot(phase, motion[f"{prefix}_median"], color=color, lw=1.6, label=label)
    ax_a.axhline(0, color=COLORS["muted"], lw=0.6, ls="--")
    ax_a.set_xlabel("Normalized motion-cycle phase (%)")
    ax_a.set_ylabel("Joint position (rad)")
    ax_a.grid(color=COLORS["grid"], lw=0.5)
    ax_a.legend(fontsize=6.6, loc="upper right", frameon=False)
    ax_a.set_title("Counter-phase arm motion", color=COLORS["ink"])

    prefix = "joint_abs_motor_current_sum_raw"
    ax_b.fill_between(
        phase,
        motion[f"{prefix}_p10"].to_numpy(dtype=float),
        motion[f"{prefix}_p90"].to_numpy(dtype=float),
        color=COLORS["sky"],
        alpha=0.35,
        linewidth=0,
    )
    ax_b.plot(phase, motion[f"{prefix}_median"], color=COLORS["blue"], lw=1.7)
    ax_b.set_xlabel("Normalized motion-cycle phase (%)")
    ax_b.set_ylabel("Summed motor-current proxy (raw units)")
    ax_b.grid(color=COLORS["grid"], lw=0.5)
    ax_b.set_title(f"Motor-current proxy ({int(motion['cycle_count'].iloc[0]):,} cycles)", color=COLORS["ink"])

    channel_labels = joint_ranges["location_label"].tolist()
    phase_columns = [f"position_rad_{index:02d}_median" for index in range(22)]
    position_matrix = motion[phase_columns].to_numpy(dtype=float).T
    centered = position_matrix - np.nanmean(position_matrix, axis=1, keepdims=True)
    scale = np.nanmax(np.abs(centered), axis=1, keepdims=True)
    normalized = np.divide(
        centered,
        scale,
        out=np.zeros_like(centered),
        where=scale > 1e-8,
    )
    active = joint_ranges["repeated_motion_active"].eq(1).to_numpy(dtype=bool)
    normalized[~active] = 0.0
    image = ax_c.imshow(
        normalized,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
        extent=[0, 100, len(channel_labels) - 0.5, -0.5],
    )
    displayed_labels = [
        f"{label} [active]" if is_active else label
        for label, is_active in zip(channel_labels, active)
    ]
    ax_c.set_yticks(range(len(channel_labels)), displayed_labels)
    ax_c.tick_params(axis="y", labelsize=5.7)
    ax_c.set_xlabel("Normalized motion-cycle phase (%)")
    ax_c.set_title("Median positions of all 22 joints", color=COLORS["ink"])
    ax_c.text(
        0.01,
        0.02,
        "White rows: median excursion <= 0.05 rad",
        transform=ax_c.transAxes,
        fontsize=5.8,
        color=COLORS["muted"],
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.0},
    )
    colorbar = fig.colorbar(image, ax=ax_c, fraction=0.045, pad=0.02)
    colorbar.ax.set_title("Normalized\nposition", fontsize=6.3, pad=4)

    cv_metrics = pd.Series(
        {
            "Left excursion": 100.0 * repeatability["left_joint4_range_rad"].std(ddof=1) / repeatability["left_joint4_range_rad"].mean(),
            "Right excursion": 100.0 * repeatability["right_joint4_range_rad"].std(ddof=1) / repeatability["right_joint4_range_rad"].mean(),
            "Cycle duration": 100.0 * repeatability["duration_s"].std(ddof=1) / repeatability["duration_s"].mean(),
            "Mean current proxy": 100.0 * repeatability["mean_joint_abs_motor_current_raw"].std(ddof=1) / repeatability["mean_joint_abs_motor_current_raw"].mean(),
            "Current exposure": 100.0 * repeatability["motor_current_exposure_raw_s"].std(ddof=1) / repeatability["motor_current_exposure_raw_s"].mean(),
        }
    )
    y = np.arange(len(cv_metrics))[::-1]
    bar_colors = [COLORS["sky"], COLORS["orange"], COLORS["green_light"], COLORS["blue"], COLORS["amber"]]
    ax_d.barh(y, cv_metrics.values, color=bar_colors, height=0.58)
    ax_d.scatter(
        cv_metrics.values,
        y,
        s=13,
        color=bar_colors,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    ax_d.set_yticks(y, cv_metrics.index)
    ax_d.set_xlabel("Coefficient of variation (%)")
    ax_d.tick_params(axis="y", labelsize=6.5)
    ax_d.grid(axis="x", color=COLORS["grid"], lw=0.5)
    for yy, value in zip(y, cv_metrics.values):
        ax_d.text(value + 0.15, yy, f"{value:.2f}%", va="center", fontsize=6.4, color=COLORS["ink"])
    ax_d.set_xlim(0, max(10.0, float(cv_metrics.max()) * 1.22))
    ax_d.set_title("Cycle-to-cycle repeatability", color=COLORS["ink"])

    for label, ax in zip("abcd", axes):
        panel_label(ax, label)
    return save_figure(fig, output_dir, "fig4_motion_repeatability")


def plot_figure5(root: Path, output_dir: Path) -> list[str]:
    derived = root / "derived"
    trace = pd.read_csv(derived / "source_data_figure5a_representative_trace.csv.gz")
    catalogue = pd.read_csv(derived / "condition_b_macrocycle_catalog.csv")
    phase_curve = pd.read_csv(derived / "condition_b_macrocycle_phase_curve.csv")
    summary = json.loads((derived / "condition_b_repetition_summary.json").read_text(encoding="utf-8"))
    accepted = catalogue.loc[pd.to_numeric(catalogue["accepted_macrocycle"], errors="coerce").fillna(0).eq(1)].copy()

    fig = plt.figure(figsize=(7.25, 5.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.88, 1.12])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    ax_a.plot(
        trace["elapsed_s"],
        trace["body_J2_position_rad"],
        color=COLORS["green"],
        label="body J2 (anchor)",
    )
    ax_a.plot(trace["elapsed_s"], trace["left_arm_J4_position_rad"], color=COLORS["blue"], label="left arm J4", alpha=0.9)
    ax_a.plot(trace["elapsed_s"], trace["right_arm_J4_position_rad"], color=COLORS["orange"], label="right arm J4", alpha=0.9)
    boundaries = trace.loc[trace["detected_boundary"].eq(1)].sort_values(
        "boundary_order_0_to_3"
    )
    for index, boundary in enumerate(boundaries.itertuples(index=False)):
        ax_a.axvline(
            float(boundary.elapsed_s),
            color=COLORS["ink"],
            lw=0.75,
            ls=(0, (3, 2)),
            alpha=0.72,
            label="detected boundary" if index == 0 else None,
        )
    ax_a.set_xlabel("Elapsed time (s)")
    ax_a.set_ylabel("Joint position (rad)")
    trace_span = float(trace["elapsed_s"].max() - trace["elapsed_s"].min())
    boundary_margin = 0.015 * trace_span
    ax_a.set_xlim(
        float(trace["elapsed_s"].min()) - boundary_margin,
        float(trace["elapsed_s"].max()) + boundary_margin,
    )
    ax_a.set_title("Deterministic mid-record boundaries", loc="left", fontweight="bold")
    ax_a.grid(color=COLORS["grid"], lw=0.45)
    ax_a.legend(
        frameon=False,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.50, 0.48),
        handlelength=1.5,
    )

    durations = accepted["duration_s"].to_numpy(dtype=float)
    bins = np.arange(math.floor(durations.min()) - 0.5, math.ceil(durations.max()) + 1.5, 1.0)
    ax_b.hist(durations, bins=bins, color=COLORS["sky"], edgecolor="white", lw=0.5)
    median_period = float(summary["macrocycle_period_median_s"])
    ax_b.axvline(median_period, color=COLORS["vermillion"], lw=1.3, label=f"median {median_period:.0f} s")
    ax_b.set_xlabel("Telemetry-derived periodic-macrocycle duration (s)")
    ax_b.set_ylabel("Period count")
    ax_b.set_title("Boundary-to-boundary period", loc="left", fontweight="bold")
    ax_b.grid(axis="y", color=COLORS["grid"], lw=0.45)
    ax_b.legend(frameon=False)

    channel_specs = []
    for joint_id in range(1, 6):
        channel_specs.append((f"joint_{joint_id:02d}_body_joint{joint_id}_position_median_rad", f"body J{joint_id}"))
    for joint_id in range(1, 4):
        channel_specs.append((f"joint_{10 + joint_id:02d}_head_joint{joint_id}_position_median_rad", f"head J{joint_id}"))
    for joint_id in range(1, 8):
        channel_specs.append((f"joint_{20 + joint_id:02d}_arm_l_joint{joint_id}_position_median_rad", f"left arm J{joint_id}"))
    for joint_id in range(1, 8):
        channel_specs.append((f"joint_{60 + joint_id:02d}_arm_r_joint{joint_id}_position_median_rad", f"right arm J{joint_id}"))
    matrix = phase_curve[[column for column, _ in channel_specs]].to_numpy(dtype=float).T
    centered = matrix - np.nanmean(matrix, axis=1, keepdims=True)
    scale = np.nanmax(np.abs(centered), axis=1, keepdims=True)
    normalized = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-6)
    image = ax_c.imshow(
        normalized,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
        extent=[0, 100, len(channel_specs) - 0.5, -0.5],
    )
    ax_c.set_yticks(range(len(channel_specs)), [label for _, label in channel_specs])
    ax_c.set_xlabel("Telemetry-derived periodic-macrocycle phase (%)")
    ax_c.set_title("Median phase-resolved joint positions", loc="left", fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax_c, fraction=0.045, pad=0.02)
    colorbar.ax.set_title("Normalized\nposition", fontsize=6.5, pad=4)

    current = accepted["mean_total_current_A"].dropna().to_numpy(dtype=float)
    peak = accepted["max_total_current_A"].dropna().to_numpy(dtype=float)
    charge = accepted["charge_throughput_Ah"].dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(20260718)
    for position, values, color in ((1, current, COLORS["blue"]), (2, peak, COLORS["orange"])):
        jitter = rng.uniform(-0.10, 0.10, size=len(values))
        ax_d.scatter(
            np.full(len(values), position, dtype=float) + jitter,
            values,
            s=7,
            color=color,
            alpha=0.22,
            edgecolors="none",
            rasterized=True,
            zorder=1,
        )
    box = ax_d.boxplot(
        [current, peak],
        positions=[1, 2],
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        zorder=2,
    )
    for patch, color in zip(box["boxes"], [COLORS["blue"], COLORS["orange"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for line in box["medians"]:
        line.set_color(COLORS["ink"])
        line.set_linewidth(1.2)
    ax_d.set_xticks([1, 2], ["period mean", "period maximum"])
    ax_d.set_ylabel("Total BMS-reported current (A)")
    ax_d.set_title("Periodic-macrocycle BMS-reported current", loc="left", fontweight="bold")
    ax_d.grid(axis="y", color=COLORS["grid"], lw=0.45)
    ax_d.text(
        0.98,
        0.96,
        f"n = {len(current)}\nmedian charge = {np.median(charge):.3f} Ah",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        color=COLORS["muted"],
        fontsize=6.8,
    )

    for label, ax in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        panel_label(ax, label)
    return save_figure(fig, output_dir, "fig5_condition_b_repetition")


def plot_figure6(root: Path, output_dir: Path) -> list[str]:
    profiles_dir = root / "battery_test_profiles"
    summaries = json.loads((profiles_dir / "profile_summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 1, figsize=(7.25, 4.6), sharex=False)
    panels = (
        (axes[0], "RBDC-A20", "Illustrative RBDC-A20: 23-action-cycle seed repeated 20 times"),
        (axes[1], "RBDC-MC10", "Illustrative RBDC-MC10: telemetry-derived periodic seed repeated 10 times"),
    )
    for label, (ax, profile_code, title) in zip("ab", panels):
        profile = pd.read_csv(profiles_dir / f"{profile_code}_current_10hz.csv.gz")
        summary = summaries[profile_code]
        time_min = profile["profile_time_s"] / 60.0
        ax.step(time_min, profile["total_current_A_step"], where="post", color=COLORS["ink"], lw=0.8, label="total system")
        ax.step(time_min, profile["pack0_current_A_step"], where="post", color=COLORS["blue"], lw=0.55, alpha=0.85, label="pack 0")
        ax.step(time_min, profile["pack1_current_A_step"], where="post", color=COLORS["orange"], lw=0.55, alpha=0.85, label="pack 1")
        period_min = float(summary["seed_period_s"]) / 60.0
        for boundary in np.arange(period_min, float(summary["profile_duration_min"]), period_min):
            ax.axvline(boundary, color=COLORS["grid"], lw=0.5, zorder=0)
        ax.set_ylabel("Discharge current (A)")
        ax.set_xlabel("Profile time (min)")
        ax.set_title(title, loc="left", fontweight="bold", pad=9)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.45)
        ax.legend(
            ncol=3,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.015),
            handlelength=1.6,
            borderaxespad=0,
        )
        ax.text(
            0.99,
            0.06,
            f"{summary['profile_duration_min']:.2f} min; {summary['profile_charge_Ah']:.2f} Ah",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.8,
            color=COLORS["muted"],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.5},
        )
        ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.10, top=0.95, hspace=0.50)
    return save_figure(fig, output_dir, "fig6_rbdc_current_profiles")


def plot_figure7(root: Path, output_dir: Path) -> list[str]:
    derived = root / "derived"
    voltage = pd.read_csv(derived / "source_data_figure7a_voltage_difference.csv.gz")
    current_blocks = pd.read_csv(derived / "source_data_figure2_current_60s_summary.csv")
    soc_time = pd.read_csv(derived / "soc_coulomb_consistency_timeseries_60s.csv.gz")
    joint = pd.read_csv(derived / "source_data_figure7ef_position_velocity_consistency.csv")
    physical = pd.read_csv(root / "derived" / "physical_consistency_summary.csv").set_index("condition")

    fig = plt.figure(figsize=(7.25, 6.65))
    grid = fig.add_gridspec(
        4,
        2,
        height_ratios=(0.95, 0.95, 0.58, 0.58),
        hspace=0.64,
        wspace=0.34,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    ax_e = fig.add_subplot(grid[2, :])
    ax_f = fig.add_subplot(grid[3, :], sharex=ax_e)

    conditions = ("A", "B")
    levels = sorted(voltage["absolute_pack_voltage_difference_V"].dropna().unique())
    y = np.arange(len(conditions))[::-1]
    left = np.zeros(len(conditions), dtype=float)
    level_colors = [COLORS["green_light"], COLORS["sky"], COLORS["orange"], COLORS["vermillion"]]
    for level, color in zip(levels, level_colors):
        percentages = []
        for condition in conditions:
            values = voltage.loc[
                voltage["condition"].eq(condition),
                "absolute_pack_voltage_difference_V",
            ]
            percentages.append(100.0 * float(values.eq(level).mean()))
        ax_a.barh(y, percentages, left=left, color=color, edgecolor="white", lw=0.6, label=f"{level:g} V")
        for idx, value in enumerate(percentages):
            if value >= 4:
                ax_a.text(left[idx] + value / 2, y[idx], f"{value:.1f}%", ha="center", va="center", fontsize=6.3)
        left += np.asarray(percentages)
    ax_a.set_xlim(0, 100)
    ax_a.set_yticks(y, ["Condition A", "Condition B"])
    ax_a.set_xlabel("Share of 10 Hz rows (%)")
    ax_a.set_title("Pack-voltage agreement", loc="left", fontweight="bold", pad=7)
    ax_a.legend(
        ncol=max(1, len(levels)),
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=6.2,
        columnspacing=0.8,
    )
    ax_a.grid(axis="x", color=COLORS["grid"], lw=0.45)

    current_colors = {"A": COLORS["blue"], "B": COLORS["orange"]}
    current_markers = {"A": "o", "B": "s"}
    for condition in conditions:
        subset = current_blocks.loc[current_blocks["condition"].eq(condition)]
        ax_b.scatter(
            subset["pack0_median_A"],
            subset["pack1_median_A"],
            s=13,
            alpha=0.58,
            color=current_colors[condition],
            marker=current_markers[condition],
            edgecolors="none",
            label=f"Condition {condition}",
        )
    current_limits = (2.2, 7.4)
    ax_b.plot(current_limits, current_limits, color=COLORS["muted"], lw=0.9, ls="--", label="equal sharing")
    ax_b.set_xlim(*current_limits)
    ax_b.set_ylim(*current_limits)
    ax_b.set_xlabel("Pack 0 median current (A)")
    ax_b.set_ylabel("Pack 1 median current (A)")
    ax_b.set_title("Pack-current sharing in 60 s blocks", loc="left", fontweight="bold", pad=7)
    ax_b.legend(loc="upper left", fontsize=5.9)
    ax_b.text(
        0.98,
        0.04,
        f"clean-window Ah imbalance\nA: {physical.loc['A', 'absolute_pack_charge_imbalance_pct_of_mean']:.1f}%  |  B: {physical.loc['B', 'absolute_pack_charge_imbalance_pct_of_mean']:.1f}%",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.9,
        color=COLORS["muted"],
    )
    ax_b.grid(color=COLORS["grid"], lw=0.45)

    line_styles = {0: "-", 1: "--"}
    for (condition, pack), subset in soc_time.groupby(["condition", "pack_index_run_local"], sort=True):
        subset = subset.sort_values("elapsed_h")
        initial = float(subset["soc_from_integrated_current_nominal_17Ah_pct"].iloc[0])
        cumulative_ah = (
            initial - subset["soc_from_integrated_current_nominal_17Ah_pct"].to_numpy(dtype=float)
        ) * 17.0 / 100.0
        ax_c.plot(
            subset["elapsed_h"],
            cumulative_ah,
            color=current_colors[condition],
            ls=line_styles[int(pack)],
            lw=1.2,
            label=f"{condition} pack {int(pack)}",
        )
    ax_c.set_xlabel("Elapsed clean-operation time (h)")
    ax_c.set_ylabel("Cumulative charge (Ah)")
    ax_c.set_title("Reported-current integration", loc="left", fontweight="bold", pad=7)
    ax_c.legend(ncol=2, loc="upper left", fontsize=5.8, columnspacing=0.8)
    ax_c.grid(color=COLORS["grid"], lw=0.45)

    for (condition, pack), subset in soc_time.groupby(["condition", "pack_index_run_local"], sort=True):
        subset = subset.sort_values("elapsed_h")
        bms_drop = float(subset["bms_reported_soc_pct"].iloc[0]) - subset["bms_reported_soc_pct"].to_numpy(dtype=float)
        model_column = "soc_from_integrated_current_soh_adjusted_pct"
        integrated_drop = float(subset[model_column].iloc[0]) - subset[model_column].to_numpy(dtype=float)
        residual = bms_drop - integrated_drop
        ax_d.plot(
            subset["elapsed_h"],
            residual,
            color=current_colors[condition],
            ls=line_styles[int(pack)],
            lw=1.05,
            label=f"{condition} pack {int(pack)}",
        )
    ax_d.axhline(0.0, color=COLORS["muted"], lw=0.8, ls="--")
    ax_d.set_xlabel("Elapsed clean-operation time (h)")
    ax_d.set_ylabel("Residual (percentage points)")
    ax_d.set_title("BMS SOC drop minus SOH-adjusted integration", loc="left", fontweight="bold", pad=7)
    ax_d.text(0.02, 0.96, "colours and line styles follow panel c", transform=ax_d.transAxes, ha="left", va="top", fontsize=5.8, color=COLORS["muted"])
    ax_d.text(0.98, 0.04, "positive: BMS SOC declines faster", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.8, color=COLORS["muted"])
    ax_d.grid(color=COLORS["grid"], lw=0.45)

    active = joint.loc[joint["active_position_threshold_gt_0_05_rad"].eq(1)].copy()
    active_positions = sorted(active["array_position_0_based"].astype(int).unique())
    position_to_x = {position: index for index, position in enumerate(active_positions)}
    for condition, color, marker, offset in (("A", COLORS["blue"], "o", -0.10), ("B", COLORS["orange"], "s", 0.10)):
        subset = active.loc[active["condition"].eq(condition)]
        x_values = subset["array_position_0_based"].astype(int).map(position_to_x).to_numpy(dtype=float) + offset
        sizes = 13 + 13 * np.sqrt(subset["robust_position_range_p01_p99_rad"].to_numpy(dtype=float))
        ax_e.scatter(
            x_values,
            subset["reported_velocity_per_position_derivative_gain"],
            color=color,
            marker=marker,
            s=sizes,
            edgecolor="white",
            linewidth=0.45,
            label=f"Condition {condition}",
            zorder=3,
        )
        ax_f.scatter(
            x_values,
            subset["position_derivative_vs_reported_velocity_correlation"],
            color=color,
            marker=marker,
            s=sizes,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )
    ax_e.axhline(1.0, color=COLORS["muted"], lw=0.8, ls="--")
    ax_e.set_ylim(0.94, 2.12)
    ax_e.set_ylabel("Velocity / derivative gain")
    ax_e.set_title("Active-joint velocity-scale gain", loc="left", fontweight="bold", pad=7)
    ax_e.legend(loc="upper left", ncol=2, fontsize=5.9)
    active_counts = active.groupby("condition").size().to_dict()
    ax_e.text(
        0.99,
        0.92,
        f"active channels: A={active_counts.get('A', 0)} | B={active_counts.get('B', 0)}\nmarker area: robust position range",
        transform=ax_e.transAxes,
        ha="right",
        va="top",
        fontsize=5.8,
        color=COLORS["muted"],
    )
    ax_f.set_ylim(0.9965, 1.0002)
    ax_f.set_ylabel("Position-velocity correlation")
    ax_f.set_title("Active-joint waveform correlation", loc="left", fontweight="bold", pad=7)
    joint_labels_all = [f"B{i}" for i in range(1, 6)] + [f"H{i}" for i in range(1, 4)] + [f"L{i}" for i in range(1, 8)] + [f"R{i}" for i in range(1, 8)]
    active_labels = [joint_labels_all[position] for position in active_positions]
    ax_f.set_xlim(-0.7, len(active_positions) - 0.3)
    ax_f.set_xticks(np.arange(len(active_positions)), active_labels, rotation=45, ha="right")
    ax_f.set_xlabel("Active controller joint channel (B body, L/R arm)")
    ax_f.text(0.99, 0.08, "head J1-J3 omitted: robust range <= 0.05 rad", transform=ax_f.transAxes, ha="right", va="bottom", fontsize=5.8, color=COLORS["muted"])
    ax_e.tick_params(labelbottom=False)
    for ax in (ax_e, ax_f):
        ax.grid(color=COLORS["grid"], lw=0.45)

    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    ax_c.text(-0.20, 1.04, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax_d.text(-0.20, 1.04, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    panel_label(ax_e, "e")
    panel_label(ax_f, "f")
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.08, top=0.965)
    return save_figure(fig, output_dir, "fig7_physical_consistency")


def build_publication_figures(root: Path, output_dir: Path) -> dict[str, object]:
    root = root.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    outputs = {
        "Figure 2": plot_figure2(root, output_dir),
        "Figure 3": plot_figure3(root, output_dir),
        "Figure 4": plot_figure4(root, output_dir),
        "Figure 5": plot_figure5(root, output_dir),
        "Figure 6": plot_figure6(root, output_dir),
        "Figure 7": plot_figure7(root, output_dir),
    }
    report = {
        "dataset_root": str(root),
        "output_dir": str(output_dir),
        "figures": outputs,
        "note": "Figure 1 is a workflow schematic with an editable PowerPoint source; it contains no quantitative data traces.",
    }
    (output_dir / "figure_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=default_dataset_root())
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    output_dir = (args.output_dir or (root / "publication_figures")).resolve()
    report = build_publication_figures(root, output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
