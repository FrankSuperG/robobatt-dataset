#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Build condition-level derived records and publication figures."""

from __future__ import annotations

import gzip
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from motion_segmentation import (
    CONDITION_A_CONFIG,
    CONDITION_B_CONFIG,
    detect_peak_cycles,
    load_public_joint_table,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "analysis_outputs" / "submission_dataset_10hz"
DERIVED = DATASET / "derived"
FIGURES = DATASET / "figures"
METADATA = DATASET / "metadata"
MANUSCRIPT_TABLES = ROOT / "analysis_outputs" / "scientific_data_release" / "tables"
NEW_AUDIT = ROOT / "analysis_outputs" / "new_condition_2" / "audit"

CONDITION_WINDOWS = {
    "A": (pd.Timestamp("2026-06-03T02:51:23.200Z"), pd.Timestamp("2026-06-03T07:11:15.500Z")),
    "B": (pd.Timestamp("2026-06-08T05:34:21.200Z"), pd.Timestamp("2026-06-08T09:52:18.400Z")),
}

# Descriptive split inside the retained Condition-B routine-entry prefix. This
# timestamp is not used by the cycle detector.
CONDITION_B_ROUTINE_ENTRY_SPLIT_UTC = pd.Timestamp("2026-06-08T05:40:00.000Z")

COLORS = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#7A5195",
    "ink": "#202936",
    "muted": "#667085",
    "grid": "#D9DEE7",
    "light": "#EFF3F7",
}

JOINT_NAMES = [
    "body J1",
    "body J2",
    "body J3",
    "body J4",
    "body J5",
    "head J1",
    "head J2",
    "head J3",
    "left arm J1",
    "left arm J2",
    "left arm J3",
    "left arm J4",
    "left arm J5",
    "left arm J6",
    "left arm J7",
    "right arm J1",
    "right arm J2",
    "right arm J3",
    "right arm J4",
    "right arm J5",
    "right arm J6",
    "right arm J7",
]

RAW_JOINT_NAMES = [
    "idx01_body_joint1",
    "idx02_body_joint2",
    "idx03_body_joint3",
    "idx04_body_joint4",
    "idx05_body_joint5",
    "idx11_head_joint1",
    "idx12_head_joint2",
    "idx13_head_joint3",
    "idx21_arm_l_joint1",
    "idx22_arm_l_joint2",
    "idx23_arm_l_joint3",
    "idx24_arm_l_joint4",
    "idx25_arm_l_joint5",
    "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]

CHASSIS_NAMES = [
    "idx112_chassis_lwheel_front_joint2",
    "idx122_chassis_lwheel_rear_joint2",
    "idx132_chassis_rwheel_front_joint2",
    "idx142_chassis_rwheel_rear_joint2",
    "idx111_chassis_lwheel_front_joint1",
    "idx121_chassis_lwheel_rear_joint1",
    "idx131_chassis_rwheel_front_joint1",
    "idx141_chassis_rwheel_rear_joint1",
]


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.2,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def build_figure2_source_data() -> dict[str, int]:
    """Create fixed-clean-window current and voltage summaries from 10 Hz rows."""
    current_parts: list[pd.DataFrame] = []
    voltage_summary_parts: list[pd.DataFrame] = []
    condition_dirs = {
        "A": DATASET / "condition_a_repetitive_dual_arm",
        "B": DATASET / "condition_b_multijoint_chassis",
    }
    for condition, condition_dir in condition_dirs.items():
        start, end = CONDITION_WINDOWS[condition]
        start_ns, end_ns = int(start.value), int(end.value)
        columns = [
            "bin_epoch_ns",
            "missing_bms_state",
            "pack0.battery_bms_output_current",
            "pack1.battery_bms_output_current",
            "pack0.battery_bms_output_voltage",
            "pack1.battery_bms_output_voltage",
        ]
        data = pd.read_csv(
            condition_dir / "battery_bms_10hz_zoh.csv.gz",
            usecols=columns,
        )
        data = data.loc[
            data["bin_epoch_ns"].between(start_ns, end_ns)
            & data["missing_bms_state"].eq(0)
        ].dropna().copy()
        data["condition"] = condition
        elapsed_ns = data["bin_epoch_ns"].to_numpy(dtype=np.int64) - start_ns
        data["elapsed_h"] = elapsed_ns / 3.6e12
        data["pack0_current_A"] = data["pack0.battery_bms_output_current"]
        data["pack1_current_A"] = data["pack1.battery_bms_output_current"]
        data["total_current_A"] = data["pack0_current_A"] + data["pack1_current_A"]
        data["pack0_voltage_V"] = data["pack0.battery_bms_output_voltage"]
        data["pack1_voltage_V"] = data["pack1.battery_bms_output_voltage"]
        data["mean_pack_voltage_V"] = 0.5 * (
            data["pack0_voltage_V"] + data["pack1_voltage_V"]
        )

        current_block = elapsed_ns // 60_000_000_000
        current_summary = (
            data.assign(block_index=current_block)
            .groupby("block_index", as_index=False)
            .agg(
                elapsed_h=("elapsed_h", "median"),
                total_median_A=("total_current_A", "median"),
                total_p10_A=("total_current_A", lambda values: values.quantile(0.10)),
                total_p90_A=("total_current_A", lambda values: values.quantile(0.90)),
                pack0_median_A=("pack0_current_A", "median"),
                pack1_median_A=("pack1_current_A", "median"),
                represented_rows_10hz=("total_current_A", "size"),
            )
        )
        current_summary.insert(0, "condition", condition)
        current_summary.insert(1, "scope", "clean_analysis_window")
        current_summary.insert(2, "clean_start_utc", start.isoformat())
        current_summary.insert(3, "clean_end_utc", end.isoformat())
        current_parts.append(current_summary)

        voltage_block = elapsed_ns // 600_000_000_000
        voltage_summary = (
            data.assign(block_index=voltage_block)
            .groupby("block_index", as_index=False)
            .agg(
                elapsed_h=("elapsed_h", "median"),
                pack0_median_V=("pack0_voltage_V", "median"),
                pack1_median_V=("pack1_voltage_V", "median"),
                pack0_min_V=("pack0_voltage_V", "min"),
                pack0_max_V=("pack0_voltage_V", "max"),
                pack1_min_V=("pack1_voltage_V", "min"),
                pack1_max_V=("pack1_voltage_V", "max"),
                represented_rows_10hz=("mean_pack_voltage_V", "size"),
            )
        )
        voltage_summary["all_pack_min_V"] = voltage_summary[
            ["pack0_min_V", "pack1_min_V"]
        ].min(axis=1)
        voltage_summary["all_pack_max_V"] = voltage_summary[
            ["pack0_max_V", "pack1_max_V"]
        ].max(axis=1)
        voltage_summary["summary_window_s"] = 600
        voltage_summary.insert(0, "condition", condition)
        voltage_summary.insert(1, "scope", "clean_analysis_window")
        voltage_summary.insert(2, "clean_start_utc", start.isoformat())
        voltage_summary.insert(3, "clean_end_utc", end.isoformat())
        voltage_summary_parts.append(voltage_summary)

    current_output = pd.concat(current_parts, ignore_index=True)
    voltage_summary_output = pd.concat(voltage_summary_parts, ignore_index=True)
    current_output.to_csv(DERIVED / "source_data_figure2_current_60s_summary.csv", index=False)
    voltage_summary_output.to_csv(
        DERIVED / "bms_voltage_600s_summary.csv", index=False
    )
    return {
        "current_summary_rows": int(len(current_output)),
        "voltage_summary_rows": int(len(voltage_summary_output)),
    }


def make_10hz_event_validation_figure() -> None:
    condition_dirs = {
        "Condition A": DATASET / "condition_a_repetitive_dual_arm",
        "Condition B": DATASET / "condition_b_multijoint_chassis",
    }
    colors = {"Condition A": COLORS["blue"], "Condition B": COLORS["orange"]}
    records: dict[str, dict[str, object]] = {}
    for label, condition_dir in condition_dirs.items():
        condition_id = label[-1]
        window_start, window_end = CONDITION_WINDOWS[condition_id]
        window_start_ns, window_end_ns = int(window_start.value), int(window_end.value)
        bms = pd.read_csv(
            condition_dir / "battery_bms_10hz_zoh.csv.gz",
            usecols=[
                "bin_epoch_ns",
                "missing_bms_state",
                "total_output_current_A",
                "pack0.battery_bms_output_voltage",
                "pack1.battery_bms_output_voltage",
            ],
        )
        bms = bms.loc[
            bms["missing_bms_state"].eq(0)
            & bms["bin_epoch_ns"].between(window_start_ns, window_end_ns)
        ].dropna().reset_index(drop=True)
        current = bms["total_output_current_A"].to_numpy(dtype=float)
        times = bms["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
        changed = np.r_[True, ~np.isclose(current[1:], current[:-1], atol=1e-9)]
        transition_times = times[changed]
        state_runs = pd.read_csv(condition_dir / "bms_logger_state_runs.csv.gz")
        state_runs = state_runs.loc[
            state_runs["last_observed_epoch_ns"].ge(window_start_ns)
            & state_runs["start_epoch_ns"].le(window_end_ns)
        ].reset_index(drop=True)
        records[label] = {
            "bms": bms,
            "intervals": np.diff(transition_times),
            "rows": len(bms),
            "runs": len(state_runs),
        }

    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.0))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    occupancy_parts = []
    row_positions = {
        ("Condition A", "pack 0"): 3.0,
        ("Condition A", "pack 1"): 2.0,
        ("Condition B", "pack 0"): 1.0,
        ("Condition B", "pack 1"): 0.0,
    }
    for condition_label in condition_dirs:
        voltage_data = records[condition_label]["bms"]
        for pack_label, column in (
            ("pack 0", "pack0.battery_bms_output_voltage"),
            ("pack 1", "pack1.battery_bms_output_voltage"),
        ):
            level_counts = voltage_data[column].value_counts().sort_index()
            occupancy_parts.append(
                pd.DataFrame(
                    {
                        "condition": condition_label,
                        "pack_label": pack_label,
                        "reported_voltage_V": level_counts.index.to_numpy(dtype=float),
                        "held_rows": level_counts.to_numpy(dtype=int),
                        "occupancy_pct": 100.0
                        * level_counts.to_numpy(dtype=float)
                        / level_counts.sum(),
                        "analysis_duration_h": len(voltage_data) * 0.1 / 3600.0,
                        "scope": "complete clean analysis interval",
                    }
                )
            )
    voltage_occupancy = pd.concat(occupancy_parts, ignore_index=True)
    voltage_occupancy["percentage_label_threshold_pct"] = 8.0
    voltage_occupancy["percentage_label_displayed"] = (
        voltage_occupancy["occupancy_pct"].ge(8.0).astype(int)
    )
    voltage_occupancy.to_csv(
        DERIVED / "bms_voltage_reporting_grid.csv.gz",
        index=False,
        compression="gzip",
    )
    for (condition_label, pack_label), y_value in row_positions.items():
        color = COLORS["blue"] if pack_label == "pack 0" else COLORS["orange"]
        subset = voltage_occupancy.loc[
            voltage_occupancy["condition"].eq(condition_label)
            & voltage_occupancy["pack_label"].eq(pack_label)
        ]
        ax_a.scatter(
            subset["reported_voltage_V"],
            np.full(len(subset), y_value),
            s=7.5 * subset["occupancy_pct"].to_numpy(dtype=float),
            facecolor=color,
            edgecolor=COLORS["ink"],
            linewidth=0.45,
            alpha=0.78,
            zorder=3,
        )
        for row in subset.itertuples(index=False):
            if int(row.percentage_label_displayed) == 1:
                ax_a.text(
                    float(row.reported_voltage_V),
                    y_value + 0.22,
                    f"{float(row.occupancy_pct):.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=5.9,
                    color=COLORS["ink"],
                )
    voltage_min = math.floor(float(voltage_occupancy["reported_voltage_V"].min()) * 2) / 2
    voltage_max = math.ceil(float(voltage_occupancy["reported_voltage_V"].max()) * 2) / 2
    ax_a.set_xticks(np.arange(voltage_min, voltage_max + 0.25, 0.5))
    ax_a.set_xlim(voltage_min - 0.22, voltage_max + 0.22)
    ax_a.set_ylim(-0.42, 3.48)
    ax_a.set_yticks(
        [0, 1, 2, 3],
        ["B pack 1", "B pack 0", "A pack 1", "A pack 0"],
    )
    ax_a.set_xlabel("Reported voltage level (V)")
    ax_a.set_ylabel("Pack-level BMS field")
    ax_a.set_title("Clean-window voltage-level occupancy", loc="left", fontweight="bold")
    ax_a.grid(axis="x", color=COLORS["grid"], lw=0.45)

    bins = np.arange(0.0, 15.1, 0.5)
    transition_source = []
    for label in condition_dirs:
        intervals = np.asarray(records[label]["intervals"], dtype=float)
        intervals = intervals[intervals > 0]
        transition_source.append(
            pd.DataFrame(
                {
                    "condition": label,
                    "interval_between_10hz_current_value_changes_s": intervals,
                    "plotted_in_figure3b_through_15s": (intervals <= 15).astype(int),
                }
            )
        )
        plotted_intervals = intervals[intervals <= 15]
        ax_b.hist(plotted_intervals, bins=bins, histtype="step", lw=1.2, color=colors[label], label=label)
    pd.concat(transition_source, ignore_index=True).to_csv(
        DERIVED / "bms_current_transition_intervals.csv.gz",
        index=False,
        compression="gzip",
    )
    ax_b.set_xlabel("Interval between current changes (s)")
    ax_b.set_ylabel("Count")
    ax_b.set_title("10 Hz current-value changes", loc="left", fontweight="bold")
    ax_b.grid(color=COLORS["grid"], lw=0.45)
    ax_b.legend(frameon=False)

    x = np.arange(2)
    rows = [records[label]["rows"] for label in condition_dirs]
    runs = [records[label]["runs"] for label in condition_dirs]
    pd.DataFrame(
        {
            "condition": list(condition_dirs),
            "clean_interval_10hz_rows": rows,
            "clean_interval_source_state_runs": runs,
            "row_to_state_run_ratio": [row_count / run_count for row_count, run_count in zip(rows, runs)],
            "encoding_scope": [
                "clean analysis interval; source-message state runs overlapping the interval"
                for _ in condition_dirs
            ],
        }
    ).to_csv(DERIVED / "bms_state_run_counts.csv", index=False)
    width = 0.34
    ax_c.bar(x - width / 2, rows, width, color=COLORS["sky"], label="10 Hz rows")
    ax_c.bar(x + width / 2, runs, width, color=COLORS["blue"], label="Source state runs")
    ax_c.set_yscale("log")
    ax_c.set_xticks(x, ["A", "B"])
    ax_c.set_ylabel("Record count (log scale)")
    ax_c.set_title("Clean-interval persistence", loc="left", fontweight="bold")
    ax_c.grid(axis="y", color=COLORS["grid"], lw=0.45)
    ax_c.legend(frameon=False)
    for idx, (row_count, run_count) in enumerate(zip(rows, runs)):
        ax_c.text(idx, row_count * 1.13, f"{row_count / run_count:.1f}x", ha="center", va="bottom", fontsize=6.8)

    example = records["Condition A"]
    bms = example["bms"]
    example_start_ns = int(bms["bin_epoch_ns"].iloc[0])
    voltage_example = bms.loc[
        bms["bin_epoch_ns"].le(example_start_ns + 600_000_000_000)
    ].copy()
    elapsed = (
        voltage_example["bin_epoch_ns"].to_numpy(dtype=np.int64) - example_start_ns
    ) / 1e9
    pack0_voltage = voltage_example[
        "pack0.battery_bms_output_voltage"
    ].to_numpy(dtype=float)
    pack1_voltage = voltage_example[
        "pack1.battery_bms_output_voltage"
    ].to_numpy(dtype=float)
    pd.DataFrame(
        {
            "elapsed_s": elapsed,
            "pack0_reported_voltage_V": pack0_voltage,
            "pack1_reported_voltage_V": pack1_voltage,
            "source_scope": "Condition A first 10 min of the clean analysis interval in the deposited 10 Hz BMS table",
            "selection_rule": "first 600 s beginning at the predefined clean-analysis start; selected without reference to voltage values",
        }
    ).to_csv(
        DERIVED / "bms_voltage_step_example.csv.gz",
        index=False,
        compression="gzip",
    )
    ax_d.step(elapsed, pack0_voltage, where="post", color=COLORS["blue"], lw=1.0, label="pack 0")
    ax_d.step(elapsed, pack1_voltage, where="post", color=COLORS["orange"], lw=1.0, label="pack 1")
    ax_d.set_xlabel("Condition-A first 10 min (s)")
    ax_d.set_ylabel("Reported voltage (V)")
    ax_d.set_title("Deposited 10 Hz voltage steps", loc="left", fontweight="bold")
    ax_d.grid(color=COLORS["grid"], lw=0.45)
    ax_d.legend(frameon=False)
    ax_d.text(
        0.98,
        0.06,
        "direct deposited rows",
        transform=ax_d.transAxes,
        ha="right",
        color=COLORS["muted"],
        fontsize=6.8,
    )

    for label, ax in zip("abcd", axes.flat):
        panel_label(ax, label)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.10, top=0.90, wspace=0.30, hspace=0.43)
    fig.suptitle("BMS reporting fidelity and compact representation", x=0.02, y=0.985, ha="left", fontsize=10.3, fontweight="bold", color=COLORS["ink"])
    save_figure(fig, "bms_10hz_event_validation")


def _load_bms_for_interval(condition_dir: str, start_ns: int, end_ns: int) -> pd.DataFrame:
    bms = pd.read_csv(DATASET / condition_dir / "battery_bms_10hz_zoh.csv.gz")
    return (
        bms.loc[
            bms["bin_epoch_ns"].between(start_ns, end_ns)
            & bms["missing_bms_state"].eq(0)
        ]
        .sort_values("bin_epoch_ns")
        .reset_index(drop=True)
    )


def summarize_condition_a_cycles_public() -> dict[str, object]:
    """Build the Condition-A catalogue and 22-joint phase curves from public data."""
    condition_dir = "condition_a_repetitive_dual_arm"
    joint = load_public_joint_table(DATASET, condition_dir, CONDITION_A_CONFIG)
    catalogue, peaks = detect_peak_cycles(joint, CONDITION_A_CONFIG)
    catalogue["cycle_id"] = catalogue["candidate_cycle_id"] + 1
    catalogue["samples_10hz"] = (
        catalogue["right_row_index"] - catalogue["left_row_index"] + 1
    )
    catalogue["contains_analysis_ready"] = catalogue["accepted_cycle"].astype(bool)
    catalogue["contains_terminal_or_fault"] = False
    catalogue["sample_class_modes"] = np.where(
        catalogue["accepted_cycle"].eq(1),
        "bms_discharge_operation",
        "duration_outside_baseline_range",
    )
    catalogue["action_benchmark_inclusion"] = np.where(
        catalogue["accepted_cycle"].eq(1),
        "recommended_standard_cycle",
        "duration_rejected_cycle",
    )

    positions = joint[[f"position_rad_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    velocities = joint[[f"velocity_rad_s_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    motor_currents = joint[[f"motor_current_raw_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    time_s = joint["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    start_ns = int(pd.Timestamp(CONDITION_A_CONFIG.analysis_start_utc).value)
    end_ns = int(pd.Timestamp(CONDITION_A_CONFIG.analysis_end_utc).value)
    bms = _load_bms_for_interval(condition_dir, start_ns, end_ns)
    bms_s = bms["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9

    accepted = catalogue.loc[catalogue["accepted_cycle"].eq(1)].copy()
    phase = np.linspace(0.0, 1.0, 101)
    phase_positions = np.empty((len(accepted), len(phase), 22), dtype=np.float32)
    phase_motor_proxy = np.empty((len(accepted), len(phase)), dtype=np.float32)
    phase_velocity_rms = np.empty((len(accepted), len(phase)), dtype=np.float32)
    cycle_ranges = np.empty((len(accepted), 22), dtype=np.float32)
    repeatability_rows: list[dict[str, object]] = []
    catalogue_metrics: list[dict[str, object]] = []

    for sequence_id, row in enumerate(accepted.itertuples(index=False)):
        left = int(row.left_row_index)
        right = int(row.right_row_index)
        source_t = time_s[left : right + 1]
        normalized_t = (source_t - source_t[0]) / (source_t[-1] - source_t[0])
        source_position = positions[left : right + 1]
        source_velocity = velocities[left : right + 1]
        source_motor = motor_currents[left : right + 1]
        motor_proxy = np.sum(np.abs(source_motor), axis=1)
        velocity_rms = np.sqrt(np.mean(np.square(source_velocity), axis=1))
        for channel in range(22):
            phase_positions[sequence_id, :, channel] = np.interp(
                phase, normalized_t, source_position[:, channel]
            )
        phase_motor_proxy[sequence_id] = np.interp(phase, normalized_t, motor_proxy)
        phase_velocity_rms[sequence_id] = np.interp(phase, normalized_t, velocity_rms)
        cycle_ranges[sequence_id] = np.ptp(source_position, axis=0)

        bms_mask = (bms_s >= float(row.start_epoch_s)) & (bms_s < float(row.end_epoch_s))
        bms_cycle = bms.loc[bms_mask]
        total_current = bms_cycle["total_output_current_A"].to_numpy(dtype=float)
        power = bms_cycle["bms_field_product_power_W"].to_numpy(dtype=float)
        duration_s = float(row.duration_s)
        metrics = {
            "candidate_cycle_id": int(row.candidate_cycle_id),
            "assigned_samples_10hz": int(len(source_t)),
            "mean_total_output_current_A": float(np.mean(total_current)),
            "peak_total_output_current_A": float(np.max(total_current)),
            "mean_bms_field_product_power_W": float(np.mean(power)),
            "peak_bms_field_product_power_W": float(np.max(power)),
            "bms_field_product_energy_Wh": float(np.sum(power) * 0.1 / 3600.0),
        }
        catalogue_metrics.append(metrics)
        repeatability_rows.append(
            {
                "cycle_id": int(row.cycle_id),
                "candidate_cycle_id": int(row.candidate_cycle_id),
                "start_epoch_s": float(row.start_epoch_s),
                "end_epoch_s": float(row.end_epoch_s),
                "start_utc": row.start_utc,
                "end_utc": row.end_utc,
                "duration_s": duration_s,
                "samples_10hz": int(len(source_t)),
                "left_joint4_range_rad": float(np.ptp(source_position[:, 11])),
                "right_joint4_range_rad": float(np.ptp(source_position[:, 18])),
                "left_right_antisymmetry_rms_rad": float(
                    np.sqrt(np.mean(np.square(source_position[:, 11] + source_position[:, 18])))
                ),
                "mean_joint_abs_motor_current_raw": float(np.mean(motor_proxy)),
                "peak_joint_abs_motor_current_raw": float(np.max(motor_proxy)),
                "motor_current_exposure_raw_s": float(np.mean(motor_proxy) * duration_s),
                "mean_joint_velocity_rms_rad_s": float(np.mean(velocity_rms)),
            }
        )

    catalogue = catalogue.merge(pd.DataFrame(catalogue_metrics), on="candidate_cycle_id", how="left")
    catalogue.to_csv(DERIVED / "condition_a_action_cycle_catalog.csv", index=False)

    repeatability = pd.DataFrame(repeatability_rows)
    left_reference = np.nanmedian(phase_positions[:, :, 11], axis=0)
    right_reference = np.nanmedian(phase_positions[:, :, 18], axis=0)
    repeatability["left_position_curve_rmse_rad"] = np.sqrt(
        np.nanmean(np.square(phase_positions[:, :, 11] - left_reference), axis=1)
    )
    repeatability["right_position_curve_rmse_rad"] = np.sqrt(
        np.nanmean(np.square(phase_positions[:, :, 18] - right_reference), axis=1)
    )
    repeatability["mean_position_curve_rmse_rad"] = repeatability[
        ["left_position_curve_rmse_rad", "right_position_curve_rmse_rad"]
    ].mean(axis=1)
    repeatability.to_csv(
        DERIVED / "condition_a_dual_arm_motion_cycle_repeatability.csv", index=False
    )

    phase_table: dict[str, np.ndarray] = {
        "phase": phase,
        "cycle_count": np.full(len(phase), len(accepted), dtype=int),
    }
    for channel in range(22):
        for statistic, function in (
            ("median", np.nanmedian),
            ("p10", lambda values, axis: np.nanpercentile(values, 10, axis=axis)),
            ("p90", lambda values, axis: np.nanpercentile(values, 90, axis=axis)),
        ):
            phase_table[f"position_rad_{channel:02d}_{statistic}"] = function(
                phase_positions[:, :, channel], axis=0
            )
    for output_name, values in (
        ("joint_abs_motor_current_sum_raw", phase_motor_proxy),
        ("joint_velocity_rms_rad_s", phase_velocity_rms),
    ):
        phase_table[f"{output_name}_median"] = np.nanmedian(values, axis=0)
        phase_table[f"{output_name}_p10"] = np.nanpercentile(values, 10, axis=0)
        phase_table[f"{output_name}_p90"] = np.nanpercentile(values, 90, axis=0)
    for alias, channel in (("pos_arm_l_joint4_rad", 11), ("pos_arm_r_joint4_rad", 18)):
        for statistic in ("median", "p10", "p90"):
            phase_table[f"{alias}_{statistic}"] = phase_table[
                f"position_rad_{channel:02d}_{statistic}"
            ]
    phase_curve = pd.DataFrame(phase_table)
    phase_curve.to_csv(DERIVED / "condition_a_dual_arm_motion_cycle_curve.csv", index=False)

    range_rows = []
    for channel, (raw_name, label) in enumerate(zip(RAW_JOINT_NAMES, JOINT_NAMES)):
        values = cycle_ranges[:, channel]
        range_rows.append(
            {
                "channel_index": channel,
                "raw_channel_name": raw_name,
                "location_label": label,
                "median_cycle_range_rad": float(np.nanmedian(values)),
                "p10_cycle_range_rad": float(np.nanpercentile(values, 10)),
                "p90_cycle_range_rad": float(np.nanpercentile(values, 90)),
                "repeated_motion_active": int(np.nanmedian(values) > 0.05),
            }
        )
    range_table = pd.DataFrame(range_rows)
    range_table.to_csv(DERIVED / "condition_a_joint_cycle_ranges.csv", index=False)

    summary = {
        "input_table": f"{condition_dir}/joint_state_10hz_last_message.csv.gz",
        "analysis_start_utc": CONDITION_A_CONFIG.analysis_start_utc,
        "analysis_end_utc": CONDITION_A_CONFIG.analysis_end_utc,
        "boundary_signal": "right arm J4 position (array position 18)",
        "candidate_boundaries": int(len(peaks)),
        "candidate_cycles": int(len(catalogue)),
        "accepted_cycles": int(len(accepted)),
        "rejected_by_duration": int(len(catalogue) - len(accepted)),
        "active_repeated_joint_position_channels": int(
            range_table["repeated_motion_active"].sum()
        ),
        "active_joint_names": range_table.loc[
            range_table["repeated_motion_active"].eq(1), "location_label"
        ].tolist(),
    }
    (DERIVED / "condition_a_repetition_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "summary": summary,
        "catalogue": catalogue,
        "repeatability": repeatability,
        "phase_curve": phase_curve,
        "joint_ranges": range_table,
    }


def summarize_condition_b_cycles_public() -> dict[str, object]:
    """Build Condition-B macrocycles directly from the public 10 Hz tables."""
    condition_dir = "condition_b_multijoint_chassis"
    joint = load_public_joint_table(DATASET, condition_dir, CONDITION_B_CONFIG)
    catalogue, peaks = detect_peak_cycles(joint, CONDITION_B_CONFIG)
    catalogue = catalogue.rename(columns={"accepted_cycle": "accepted_macrocycle"})
    catalogue["boundary_signal"] = (
        "body J2 position peaks; prominence 0.20 rad; minimum separation 100 s"
    )
    catalogue["accepted_cycle_sequence_id"] = np.nan

    start_ns = int(pd.Timestamp(CONDITION_B_CONFIG.analysis_start_utc).value)
    end_ns = int(pd.Timestamp(CONDITION_B_CONFIG.analysis_end_utc).value)
    chassis = pd.read_csv(DATASET / condition_dir / "chassis_state_10hz_last_message.csv.gz")
    chassis = (
        chassis.loc[
            chassis["bin_epoch_ns"].between(start_ns, end_ns)
            & chassis["missing_bin"].eq(0)
        ]
        .sort_values("bin_epoch_ns")
        .reset_index(drop=True)
    )
    bms = _load_bms_for_interval(condition_dir, start_ns, end_ns)

    joint_s = joint["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    chassis_s = chassis["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    bms_s = bms["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    joint_position = joint[[f"position_rad_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    joint_velocity = joint[[f"velocity_rad_s_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    chassis_position = chassis[[f"position_raw_{idx:02d}" for idx in range(8)]].to_numpy(dtype=float)
    bms_columns = [
        "total_output_current_A",
        "pack0.battery_bms_output_current",
        "pack1.battery_bms_output_current",
        "pack0.battery_bms_output_voltage",
        "pack1.battery_bms_output_voltage",
        "bms_field_product_power_W",
    ]
    phase = np.linspace(0.0, 1.0, 101)
    accepted_rows = catalogue.loc[catalogue["accepted_macrocycle"].eq(1)]
    joint_phase_cycles: list[np.ndarray] = []
    chassis_phase_cycles: list[np.ndarray] = []
    bms_phase_cycles: list[np.ndarray] = []
    joint_ranges: list[np.ndarray] = []
    chassis_ranges: list[np.ndarray] = []

    for sequence_id, row in enumerate(accepted_rows.itertuples(index=False)):
        left = int(row.left_row_index)
        right = int(row.right_row_index)
        start_s = float(row.start_epoch_s)
        end_s = float(row.end_epoch_s)
        j_values = joint_position[left : right + 1]
        j_velocity = joint_velocity[left : right + 1]
        c_mask = (chassis_s >= start_s) & (chassis_s <= end_s)
        b_mask = (bms_s >= start_s) & (bms_s < end_s)
        c_values = chassis_position[c_mask]
        b_values = bms.loc[b_mask, bms_columns].to_numpy(dtype=float)
        b_time = bms_s[b_mask]
        joint_phase_cycles.append(
            interpolate_cycle(joint_s, joint_position, start_s, end_s, phase)
        )
        chassis_phase_cycles.append(
            interpolate_cycle(chassis_s, chassis_position, start_s, end_s, phase)
        )
        bms_phase_cycles.append(
            interpolate_cycle(b_time, b_values, start_s, end_s, phase)
        )
        joint_ranges.append(np.ptp(j_values, axis=0))
        chassis_ranges.append(np.ptp(c_values, axis=0))
        total_current = b_values[:, 0]
        power = b_values[:, -1]
        row_index = catalogue.index[
            catalogue["candidate_cycle_id"].eq(int(row.candidate_cycle_id))
        ][0]
        catalogue.loc[row_index, "accepted_cycle_sequence_id"] = sequence_id
        catalogue.loc[row_index, "mean_total_current_A"] = float(np.mean(total_current))
        catalogue.loc[row_index, "p95_total_current_A"] = float(np.quantile(total_current, 0.95))
        catalogue.loc[row_index, "max_total_current_A"] = float(np.max(total_current))
        catalogue.loc[row_index, "charge_throughput_Ah"] = float(
            np.sum(total_current) * 0.1 / 3600.0
        )
        catalogue.loc[row_index, "bms_field_product_energy_Wh"] = float(
            np.sum(power) * 0.1 / 3600.0
        )
        catalogue.loc[row_index, "mean_joint_abs_velocity_sum_rad_s"] = float(
            np.mean(np.sum(np.abs(j_velocity), axis=1))
        )

    catalogue.to_csv(DERIVED / "condition_b_macrocycle_catalog.csv", index=False)
    joint_stack = np.asarray(joint_phase_cycles)
    chassis_stack = np.asarray(chassis_phase_cycles)
    bms_stack = np.asarray(bms_phase_cycles)
    joint_ranges_array = np.asarray(joint_ranges)
    chassis_ranges_array = np.asarray(chassis_ranges)

    joint_range_rows = []
    for idx, raw_name in enumerate(RAW_JOINT_NAMES):
        values = joint_ranges_array[:, idx]
        joint_range_rows.append(
            {
                "channel_index": idx,
                "raw_channel_name": raw_name,
                "location_label": JOINT_NAMES[idx],
                "median_cycle_range_rad": float(np.nanmedian(values)),
                "p10_cycle_range_rad": float(np.nanquantile(values, 0.10)),
                "p90_cycle_range_rad": float(np.nanquantile(values, 0.90)),
                "repeated_motion_active": int(np.nanmedian(values) > 0.05),
            }
        )
    joint_range_table = pd.DataFrame(joint_range_rows)
    joint_range_table.to_csv(DERIVED / "condition_b_joint_macrocycle_ranges.csv", index=False)

    chassis_rows = []
    for idx, raw_name in enumerate(CHASSIS_NAMES):
        values = chassis_ranges_array[:, idx]
        chassis_rows.append(
            {
                "channel_index": idx,
                "raw_channel_name": raw_name,
                "median_cycle_position_range_raw": float(np.nanmedian(values)),
                "p10_cycle_position_range_raw": float(np.nanquantile(values, 0.10)),
                "p90_cycle_position_range_raw": float(np.nanquantile(values, 0.90)),
                "repeated_position_active": int(np.nanmedian(values) > 1.0),
            }
        )
    chassis_range_table = pd.DataFrame(chassis_rows)
    chassis_range_table.to_csv(DERIVED / "condition_b_chassis_macrocycle_ranges.csv", index=False)

    phase_table: dict[str, np.ndarray] = {"normalized_phase": phase}
    for idx, raw_name in enumerate(RAW_JOINT_NAMES):
        safe = raw_name.replace("idx", "joint_")
        phase_table[f"{safe}_position_median_rad"] = np.nanmedian(joint_stack[:, :, idx], axis=0)
        phase_table[f"{safe}_position_p10_rad"] = np.nanquantile(joint_stack[:, :, idx], 0.10, axis=0)
        phase_table[f"{safe}_position_p90_rad"] = np.nanquantile(joint_stack[:, :, idx], 0.90, axis=0)
    for idx, raw_name in enumerate(CHASSIS_NAMES):
        safe = raw_name.replace("idx", "chassis_")
        phase_table[f"{safe}_position_median_raw"] = np.nanmedian(chassis_stack[:, :, idx], axis=0)
    for idx, name in enumerate(
        [
            "total_current_A",
            "pack0_current_A",
            "pack1_current_A",
            "pack0_voltage_V",
            "pack1_voltage_V",
            "bms_field_product_power_W",
        ]
    ):
        phase_table[f"{name}_median"] = np.nanmedian(bms_stack[:, :, idx], axis=0)
        phase_table[f"{name}_p10"] = np.nanquantile(bms_stack[:, :, idx], 0.10, axis=0)
        phase_table[f"{name}_p90"] = np.nanquantile(bms_stack[:, :, idx], 0.90, axis=0)
    phase_df = pd.DataFrame(phase_table)
    phase_df.to_csv(DERIVED / "condition_b_macrocycle_phase_curve.csv", index=False)

    accepted_catalogue = catalogue.loc[catalogue["accepted_macrocycle"].eq(1)].copy()
    accepted_catalogue = accepted_catalogue.sort_values(
        "accepted_cycle_sequence_id"
    ).reset_index(drop=True)
    durations = accepted_catalogue["duration_s"].to_numpy(dtype=float)
    segmentation_analysis_duration_s = (end_ns - start_ns) / 1e9
    clean_start, clean_end = CONDITION_WINDOWS["B"]
    clean_analysis_duration_s = (clean_end.value - clean_start.value) / 1e9
    catalogued_duration_s = float(durations.sum())

    # The canonical detector runs on the complete clean analysis window. The
    # retained leading interval is audited descriptively, not used to tune the
    # detector start.
    canonical_peak_times_ns = joint.loc[peaks, "bin_epoch_ns"].to_numpy(dtype=np.int64)
    first_boundary_ns = int(
        pd.Timestamp(accepted_catalogue["start_utc"].iloc[0]).value
    )
    routine_entry_split_ns = int(CONDITION_B_ROUTINE_ENTRY_SPLIT_UTC.value)
    first_two_boundary_ns = [
        int(pd.Timestamp(value).value)
        for value in accepted_catalogue["start_utc"].iloc[:2]
    ]

    segment_specs = [
        (
            "clean_start_to_routine_entry_activity_split",
            int(clean_start.value),
            routine_entry_split_ns,
            "stationary hold and initial commanded multijoint activity",
        ),
        (
            "routine_entry_activity_split_to_first_boundary",
            routine_entry_split_ns,
            first_boundary_ns,
            "routine-entry transition and an incomplete leading period",
        ),
        (
            "first_complete_peak_to_peak_period",
            first_two_boundary_ns[0],
            first_two_boundary_ns[1],
            "first complete telemetry-derived periodic macrocycle",
        ),
    ]
    velocity_columns = [f"velocity_rad_s_{idx:02d}" for idx in range(22)]
    prefix_rows = []
    for segment_id, segment_start_ns, segment_end_ns, interpretation in segment_specs:
        mask = joint["bin_epoch_ns"].between(
            segment_start_ns, segment_end_ns, inclusive="left"
        )
        segment = joint.loc[mask]
        body_j2 = segment["position_rad_01"]
        prefix_rows.append(
            {
                "segment_id": segment_id,
                "start_utc": pd.Timestamp(segment_start_ns, tz="UTC").isoformat(),
                "end_utc": pd.Timestamp(segment_end_ns, tz="UTC").isoformat(),
                "duration_s": (segment_end_ns - segment_start_ns) / 1e9,
                "rows_10hz": int(len(segment)),
                "body_j2_min_rad": float(body_j2.min()),
                "body_j2_max_rad": float(body_j2.max()),
                "body_j2_range_rad": float(body_j2.max() - body_j2.min()),
                "mean_joint_abs_velocity_sum_rad_s": float(
                    segment[velocity_columns].abs().sum(axis=1).mean()
                ),
                "canonical_boundaries_strictly_inside": int(
                    np.sum(
                        (canonical_peak_times_ns > segment_start_ns)
                        & (canonical_peak_times_ns < segment_end_ns)
                    )
                ),
                "interpretation": interpretation,
                "canonical_full_clean_candidate_boundaries": int(len(peaks)),
                "canonical_detector_uses_full_clean_window": 1,
                "routine_entry_split_is_detector_parameter": 0,
            }
        )
    pd.DataFrame(prefix_rows).to_csv(
        DERIVED / "condition_b_preboundary_interval_audit.csv", index=False
    )
    summary = {
        "input_table": f"{condition_dir}/joint_state_10hz_last_message.csv.gz",
        "analysis_start_utc": CONDITION_B_CONFIG.analysis_start_utc,
        "analysis_end_utc": CONDITION_B_CONFIG.analysis_end_utc,
        "clean_record_start_utc": clean_start.isoformat(),
        "clean_record_end_utc": clean_end.isoformat(),
        "boundary_signal": "body J2 position peaks (array position 1)",
        "candidate_boundaries": int(len(peaks)),
        "candidate_cycles": int(len(catalogue)),
        "accepted_macrocycles": int(len(accepted_catalogue)),
        "rejected_by_duration": int(len(catalogue) - len(accepted_catalogue)),
        "macrocycle_period_median_s": float(np.median(durations)),
        "macrocycle_period_p10_s": float(np.quantile(durations, 0.10)),
        "macrocycle_period_p90_s": float(np.quantile(durations, 0.90)),
        "catalogue_start_utc": str(accepted_catalogue["start_utc"].iloc[0]),
        "catalogue_end_utc": str(accepted_catalogue["end_utc"].iloc[-1]),
        "catalogued_duration_s": catalogued_duration_s,
        "segmentation_analysis_duration_s": segmentation_analysis_duration_s,
        "clean_analysis_duration_s": clean_analysis_duration_s,
        "catalogue_time_coverage_pct": 100.0
        * catalogued_duration_s
        / clean_analysis_duration_s,
        "uncatalogued_before_first_boundary_s": (
            pd.Timestamp(accepted_catalogue["start_utc"].iloc[0]).value
            - clean_start.value
        )
        / 1e9,
        "uncatalogued_after_last_boundary_s": (
            clean_end.value
            - pd.Timestamp(accepted_catalogue["end_utc"].iloc[-1]).value
        )
        / 1e9,
        "canonical_detector_candidate_boundaries": int(len(peaks)),
        "canonical_detector_candidate_cycles": int(len(catalogue)),
        "canonical_detector_first_boundary_utc": pd.Timestamp(
            int(canonical_peak_times_ns[0]), tz="UTC"
        ).isoformat(),
        "canonical_detector_uses_full_clean_window": 1,
        "routine_entry_split_utc": CONDITION_B_ROUTINE_ENTRY_SPLIT_UTC.isoformat(),
        "routine_entry_split_basis": "descriptive telemetry audit split; not a detector parameter",
        "routine_entry_initial_phase_duration_s": (
            routine_entry_split_ns - clean_start.value
        )
        / 1e9,
        "routine_entry_transition_duration_s": (
            first_boundary_ns - routine_entry_split_ns
        )
        / 1e9,
        "routine_entry_initial_body_j2_range_rad": prefix_rows[0]["body_j2_range_rad"],
        "active_repeated_joint_position_channels": int(
            joint_range_table["repeated_motion_active"].sum()
        ),
        "active_repeated_chassis_position_channels": int(
            chassis_range_table["repeated_position_active"].sum()
        ),
        "joint_active_names": joint_range_table.loc[
            joint_range_table["repeated_motion_active"].eq(1), "raw_channel_name"
        ].tolist(),
        "joint_stationary_names": joint_range_table.loc[
            joint_range_table["repeated_motion_active"].eq(0), "raw_channel_name"
        ].tolist(),
        "chassis_active_names": chassis_range_table.loc[
            chassis_range_table["repeated_position_active"].eq(1), "raw_channel_name"
        ].tolist(),
    }
    figure5a_selection = make_condition_b_figure(
        joint, accepted_catalogue, joint_stack, chassis_stack, summary
    )
    summary.update(figure5a_selection)
    (DERIVED / "condition_b_repetition_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "summary": summary,
        "catalogue": accepted_catalogue,
        "joint_ranges": joint_range_table,
        "chassis_ranges": chassis_range_table,
        "phase_curve": phase_df,
    }


def clustered_change_anchors(joint: pd.DataFrame) -> list[int]:
    position = joint["position_rad_04"].to_numpy(dtype=float)
    delta = np.diff(position)
    candidates = (np.where(np.abs(delta) > 0.4)[0] + 1).tolist()
    groups: list[list[int]] = []
    for index in candidates:
        if not groups or index - groups[-1][-1] > 5:
            groups.append([index])
        else:
            groups[-1].append(index)
    return [max(group, key=lambda idx: abs(delta[idx - 1])) for group in groups]


def interpolate_cycle(time_s: np.ndarray, values: np.ndarray, start_s: float, end_s: float, phase: np.ndarray) -> np.ndarray:
    mask = (time_s >= start_s) & (time_s <= end_s)
    if mask.sum() < 2:
        return np.full((len(phase), values.shape[1]), np.nan)
    target = start_s + phase * (end_s - start_s)
    return np.column_stack([np.interp(target, time_s[mask], values[mask, idx]) for idx in range(values.shape[1])])


def summarize_condition_b_cycles() -> dict[str, object]:
    joint = pd.read_csv(NEW_AUDIT / "joint_state_1hz_full_channels.csv.gz")
    chassis = pd.read_csv(NEW_AUDIT / "chassis_joint_status_1hz_full_channels.csv.gz")
    start = pd.Timestamp("2026-06-08T05:40:00Z")
    end = CONDITION_WINDOWS["B"][1]
    joint_time = pd.to_datetime(joint["timestamp_utc"], utc=True)
    joint = joint.loc[(joint_time >= start) & (joint_time <= end)].reset_index(drop=True)
    chassis_time = pd.to_datetime(chassis["timestamp_utc"], utc=True)
    chassis = chassis.loc[(chassis_time >= start) & (chassis_time <= end)].reset_index(drop=True)

    anchors = clustered_change_anchors(joint)
    anchor_s = joint.loc[anchors, "epoch_s"].to_numpy(dtype=float)
    anchor_utc = joint.loc[anchors, "timestamp_utc"].tolist()
    cycle_rows: list[dict[str, object]] = []
    accepted_pairs: list[tuple[int, int]] = []
    for idx in range(len(anchors) - 1):
        duration = anchor_s[idx + 1] - anchor_s[idx]
        accepted = 110.0 <= duration <= 122.0
        cycle_rows.append(
            {
                "candidate_cycle_id": idx,
                "start_utc": anchor_utc[idx],
                "end_utc": anchor_utc[idx + 1],
                "duration_s": duration,
                "accepted_macrocycle": int(accepted),
                "boundary_signal": "idx05_body_joint5 position change |delta| > 0.4 rad; events within 5 s clustered",
            }
        )
        if accepted:
            accepted_pairs.append((idx, idx + 1))
    catalogue = pd.DataFrame(cycle_rows)

    bms_path = DATASET / "condition_b_multijoint_chassis" / "battery_bms_10hz_zoh.csv.gz"
    bms_cols = [
        "bin_epoch_ns",
        "total_output_current_A",
        "pack0.battery_bms_output_current",
        "pack1.battery_bms_output_current",
        "pack0.battery_bms_output_voltage",
        "pack1.battery_bms_output_voltage",
        "bms_field_product_power_W",
    ]
    bms = pd.read_csv(bms_path, usecols=bms_cols).dropna()
    bms_s = bms["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9

    joint_s = joint["epoch_s"].to_numpy(dtype=float)
    joint_position = joint[[f"position_rad_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    joint_velocity = joint[[f"velocity_rad_s_{idx:02d}" for idx in range(22)]].to_numpy(dtype=float)
    chassis_s = chassis["epoch_s"].to_numpy(dtype=float)
    chassis_position = chassis[[f"position_raw_{idx:02d}" for idx in range(8)]].to_numpy(dtype=float)
    phase = np.linspace(0.0, 1.0, 101)
    joint_phase_cycles = []
    chassis_phase_cycles = []
    bms_phase_cycles = []
    joint_ranges = []
    chassis_ranges = []

    for cycle_id, (left, right) in enumerate(accepted_pairs):
        start_s, end_s = anchor_s[left], anchor_s[right]
        j_mask = (joint_s >= start_s) & (joint_s <= end_s)
        c_mask = (chassis_s >= start_s) & (chassis_s <= end_s)
        b_mask = (bms_s >= start_s) & (bms_s <= end_s)
        j_values = joint_position[j_mask]
        j_velocity_values = joint_velocity[j_mask]
        c_values = chassis_position[c_mask]
        b_values = bms.loc[b_mask, bms_cols[1:]].to_numpy(dtype=float)
        b_time = bms_s[b_mask]
        if len(j_values) < 100 or len(b_values) < 100:
            continue
        joint_phase_cycles.append(interpolate_cycle(joint_s, joint_position, start_s, end_s, phase))
        chassis_phase_cycles.append(interpolate_cycle(chassis_s, chassis_position, start_s, end_s, phase))
        bms_phase_cycles.append(interpolate_cycle(b_time, b_values, start_s, end_s, phase))
        joint_ranges.append(np.ptp(j_values, axis=0))
        chassis_ranges.append(np.ptp(c_values, axis=0) if len(c_values) else np.full(8, np.nan))
        current = b_values[:, 0]
        energy = b_values[:, -1]
        dt = np.diff(b_time, append=b_time[-1] + 0.1)
        row_index = catalogue.index[catalogue["candidate_cycle_id"].eq(left)][0]
        catalogue.loc[row_index, "accepted_cycle_sequence_id"] = cycle_id
        catalogue.loc[row_index, "mean_total_current_A"] = float(np.mean(current))
        catalogue.loc[row_index, "p95_total_current_A"] = float(np.quantile(current, 0.95))
        catalogue.loc[row_index, "max_total_current_A"] = float(np.max(current))
        catalogue.loc[row_index, "charge_throughput_Ah"] = float(np.sum(current * dt) / 3600.0)
        catalogue.loc[row_index, "bms_field_product_energy_Wh"] = float(np.sum(energy * dt) / 3600.0)
        catalogue.loc[row_index, "mean_joint_abs_velocity_sum_rad_s"] = float(
            np.mean(np.sum(np.abs(j_velocity_values), axis=1))
        )

    catalogue.to_csv(DERIVED / "condition_b_macrocycle_catalog.csv", index=False)

    joint_ranges_array = np.asarray(joint_ranges)
    joint_range_rows = []
    for idx, raw_name in enumerate(RAW_JOINT_NAMES):
        values = joint_ranges_array[:, idx]
        joint_range_rows.append(
            {
                "channel_index": idx,
                "raw_channel_name": raw_name,
                "location_label": JOINT_NAMES[idx],
                "median_cycle_range_rad": float(np.nanmedian(values)),
                "p10_cycle_range_rad": float(np.nanquantile(values, 0.10)),
                "p90_cycle_range_rad": float(np.nanquantile(values, 0.90)),
                "repeated_motion_active": int(np.nanmedian(values) > 0.05),
            }
        )
    joint_range_table = pd.DataFrame(joint_range_rows)
    joint_range_table.to_csv(DERIVED / "condition_b_joint_macrocycle_ranges.csv", index=False)

    chassis_ranges_array = np.asarray(chassis_ranges)
    chassis_rows = []
    for idx, raw_name in enumerate(CHASSIS_NAMES):
        values = chassis_ranges_array[:, idx]
        chassis_rows.append(
            {
                "channel_index": idx,
                "raw_channel_name": raw_name,
                "median_cycle_position_range_raw": float(np.nanmedian(values)),
                "p10_cycle_position_range_raw": float(np.nanquantile(values, 0.10)),
                "p90_cycle_position_range_raw": float(np.nanquantile(values, 0.90)),
                "repeated_position_active": int(np.nanmedian(values) > 1.0),
            }
        )
    chassis_range_table = pd.DataFrame(chassis_rows)
    chassis_range_table.to_csv(DERIVED / "condition_b_chassis_macrocycle_ranges.csv", index=False)

    joint_stack = np.asarray(joint_phase_cycles)
    chassis_stack = np.asarray(chassis_phase_cycles)
    bms_stack = np.asarray(bms_phase_cycles)
    phase_table: dict[str, np.ndarray] = {"normalized_phase": phase}
    for idx, raw_name in enumerate(RAW_JOINT_NAMES):
        safe = raw_name.replace("idx", "joint_")
        phase_table[f"{safe}_position_median_rad"] = np.nanmedian(joint_stack[:, :, idx], axis=0)
        phase_table[f"{safe}_position_p10_rad"] = np.nanquantile(joint_stack[:, :, idx], 0.10, axis=0)
        phase_table[f"{safe}_position_p90_rad"] = np.nanquantile(joint_stack[:, :, idx], 0.90, axis=0)
    for idx, raw_name in enumerate(CHASSIS_NAMES):
        safe = raw_name.replace("idx", "chassis_")
        phase_table[f"{safe}_position_median_raw"] = np.nanmedian(chassis_stack[:, :, idx], axis=0)
    bms_names = [
        "total_current_A",
        "pack0_current_A",
        "pack1_current_A",
        "pack0_voltage_V",
        "pack1_voltage_V",
        "bms_field_product_power_W",
    ]
    for idx, name in enumerate(bms_names):
        phase_table[f"{name}_median"] = np.nanmedian(bms_stack[:, :, idx], axis=0)
        phase_table[f"{name}_p10"] = np.nanquantile(bms_stack[:, :, idx], 0.10, axis=0)
        phase_table[f"{name}_p90"] = np.nanquantile(bms_stack[:, :, idx], 0.90, axis=0)
    phase_df = pd.DataFrame(phase_table)
    phase_df.to_csv(DERIVED / "condition_b_macrocycle_phase_curve.csv", index=False)

    # The median spacing of body-joint transitions describes internal action bouts.
    body2_delta = np.diff(joint["position_rad_01"].to_numpy(dtype=float))
    body2_candidates = (np.where(np.abs(body2_delta) > 0.03)[0] + 1).tolist()
    body2_groups: list[list[int]] = []
    for index in body2_candidates:
        if not body2_groups or index - body2_groups[-1][-1] > 5:
            body2_groups.append([index])
        else:
            body2_groups[-1].append(index)
    body2_events = [max(group, key=lambda idx: abs(body2_delta[idx - 1])) for group in body2_groups]
    internal_intervals = np.diff(joint.loc[body2_events, "epoch_s"].to_numpy(dtype=float))
    internal_intervals = internal_intervals[(internal_intervals >= 8) & (internal_intervals <= 60)]

    accepted_catalogue = catalogue[catalogue["accepted_cycle_sequence_id"].notna()].copy()
    durations = accepted_catalogue["duration_s"].to_numpy(dtype=float)
    summary = {
        "boundary_signal": "idx05_body_joint5 position",
        "candidate_boundaries": len(anchors),
        "accepted_macrocycles": int(len(accepted_catalogue)),
        "macrocycle_period_median_s": float(np.median(durations)),
        "macrocycle_period_p10_s": float(np.quantile(durations, 0.10)),
        "macrocycle_period_p90_s": float(np.quantile(durations, 0.90)),
        "internal_body_joint_transition_interval_median_s": float(np.median(internal_intervals)),
        "active_repeated_joint_position_channels": int(joint_range_table["repeated_motion_active"].sum()),
        "active_repeated_chassis_position_channels": int(chassis_range_table["repeated_position_active"].sum()),
        "joint_active_names": joint_range_table.loc[joint_range_table["repeated_motion_active"].eq(1), "raw_channel_name"].tolist(),
        "joint_stationary_names": joint_range_table.loc[joint_range_table["repeated_motion_active"].eq(0), "raw_channel_name"].tolist(),
        "chassis_active_names": chassis_range_table.loc[chassis_range_table["repeated_position_active"].eq(1), "raw_channel_name"].tolist(),
    }
    (DERIVED / "condition_b_repetition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_condition_b_figure(joint, accepted_catalogue, joint_stack, chassis_stack, summary)
    return {
        "summary": summary,
        "catalogue": accepted_catalogue,
        "joint_ranges": joint_range_table,
        "chassis_ranges": chassis_range_table,
        "phase_curve": phase_df,
    }


def make_condition_b_figure(
    joint: pd.DataFrame,
    accepted_catalogue: pd.DataFrame,
    joint_stack: np.ndarray,
    chassis_stack: np.ndarray,
    summary: dict[str, object],
) -> dict[str, object]:
    fig = plt.figure(figsize=(7.25, 5.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.88, 1.12])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    ordered = accepted_catalogue.sort_values("accepted_cycle_sequence_id").reset_index(
        drop=True
    )
    if len(ordered) < 3:
        raise RuntimeError("Figure 5a requires at least three accepted macrocycles")
    analysis_start_ns = pd.Timestamp(str(summary["clean_record_start_utc"])).value
    analysis_end_ns = pd.Timestamp(str(summary["clean_record_end_utc"])).value
    analysis_midpoint_ns = (analysis_start_ns + analysis_end_ns) // 2
    analysis_midpoint_s = analysis_midpoint_ns / 1e9
    triplet_candidates = []
    for start_index in range(len(ordered) - 2):
        triplet_midpoint_s = 0.5 * (
            float(ordered.loc[start_index, "start_epoch_s"])
            + float(ordered.loc[start_index + 2, "end_epoch_s"])
        )
        first_sequence_id = int(
            ordered.loc[start_index, "accepted_cycle_sequence_id"]
        )
        triplet_candidates.append(
            (
                abs(triplet_midpoint_s - analysis_midpoint_s),
                first_sequence_id,
                start_index,
            )
        )
    _, _, selected_start_index = min(triplet_candidates)
    selected = ordered.iloc[selected_start_index : selected_start_index + 3].copy()
    example_start_s = float(selected["start_epoch_s"].iloc[0])
    example_end_s = float(selected["end_epoch_s"].iloc[-1])
    joint_time_s = joint["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    example = joint.loc[
        (joint_time_s >= example_start_s) & (joint_time_s <= example_end_s)
    ].copy()
    example_time_s = example["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    elapsed = example_time_s - example_start_s
    boundary_times_s = np.r_[
        selected["start_epoch_s"].to_numpy(dtype=float),
        float(selected["end_epoch_s"].iloc[-1]),
    ]
    boundary_order = np.full(len(example), -1, dtype=int)
    for order, boundary_time_s in enumerate(boundary_times_s):
        nearest = int(np.argmin(np.abs(example_time_s - boundary_time_s)))
        if abs(example_time_s[nearest] - boundary_time_s) > 0.051:
            raise RuntimeError("Figure 5a boundary does not align with a 10 Hz row")
        boundary_order[nearest] = order
    displayed_sequence = np.full(len(example), -1, dtype=int)
    for row in selected.itertuples(index=False):
        mask = (example_time_s >= float(row.start_epoch_s)) & (
            example_time_s < float(row.end_epoch_s)
        )
        displayed_sequence[mask] = int(row.accepted_cycle_sequence_id)
    displayed_sequence[-1] = int(selected["accepted_cycle_sequence_id"].iloc[-1])
    selection_rule = (
        "three consecutive accepted telemetry-derived periodic macrocycles whose "
        "combined temporal midpoint is closest to the predefined clean-record midpoint; "
        "ties use the earliest sequence ID"
    )
    clean_midpoint_utc = pd.to_datetime(analysis_midpoint_ns, utc=True).isoformat()
    pd.DataFrame(
        {
            "timestamp_utc": example["timestamp_utc"].to_numpy(),
            "elapsed_s": elapsed,
            "body_J2_position_rad": example["position_rad_01"].to_numpy(dtype=float),
            "left_arm_J4_position_rad": example["position_rad_11"].to_numpy(dtype=float),
            "right_arm_J4_position_rad": example["position_rad_18"].to_numpy(dtype=float),
            "detected_boundary": (boundary_order >= 0).astype(int),
            "boundary_order_0_to_3": boundary_order,
            "displayed_macrocycle_sequence_id": displayed_sequence,
            "selected_first_macrocycle_sequence_id": int(
                selected["accepted_cycle_sequence_id"].iloc[0]
            ),
            "selected_last_macrocycle_sequence_id": int(
                selected["accepted_cycle_sequence_id"].iloc[-1]
            ),
            "selection_rule": selection_rule,
            "clean_record_midpoint_utc": clean_midpoint_utc,
        }
    ).to_csv(
        DERIVED / "source_data_figure5a_representative_trace.csv.gz",
        index=False,
        compression="gzip",
    )
    ax_a.plot(
        elapsed,
        example["position_rad_01"],
        color=COLORS["green"],
        label="body J2 (anchor)",
    )
    ax_a.plot(elapsed, example["position_rad_11"], color=COLORS["blue"], label="left arm J4", alpha=0.9)
    ax_a.plot(elapsed, example["position_rad_18"], color=COLORS["orange"], label="right arm J4", alpha=0.9)
    for order, boundary_time_s in enumerate(boundary_times_s):
        ax_a.axvline(
            boundary_time_s - example_start_s,
            color=COLORS["ink"],
            lw=0.75,
            ls=(0, (3, 2)),
            alpha=0.72,
            label="detected boundary" if order == 0 else None,
        )
    ax_a.set_xlabel("Elapsed time (s)")
    ax_a.set_ylabel("Joint position (rad)")
    trace_span = example_end_s - example_start_s
    boundary_margin = 0.015 * trace_span
    ax_a.set_xlim(-boundary_margin, trace_span + boundary_margin)
    ax_a.set_title("Deterministic mid-record boundaries", loc="left", fontweight="bold")
    ax_a.grid(color=COLORS["grid"], lw=0.45)
    ax_a.legend(
        frameon=False,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.50, 0.48),
        handlelength=1.5,
    )

    durations = accepted_catalogue["duration_s"].to_numpy(dtype=float)
    bins = np.arange(math.floor(durations.min()) - 0.5, math.ceil(durations.max()) + 1.5, 1.0)
    ax_b.hist(durations, bins=bins, color=COLORS["sky"], edgecolor="white", lw=0.5)
    median_period = float(summary["macrocycle_period_median_s"])
    ax_b.axvline(median_period, color=COLORS["vermillion"], lw=1.3, label=f"median {median_period:.0f} s")
    ax_b.set_xlabel("Macrocycle duration (s)")
    ax_b.set_ylabel("Cycle count")
    ax_b.set_title("Boundary-to-boundary period", loc="left", fontweight="bold")
    ax_b.grid(axis="y", color=COLORS["grid"], lw=0.45)
    ax_b.legend(frameon=False)

    joint_median = np.nanmedian(joint_stack, axis=0).T
    joint_center = joint_median - np.nanmean(joint_median, axis=1, keepdims=True)
    joint_scale = np.nanmax(np.abs(joint_center), axis=1, keepdims=True)
    joint_normalized = np.divide(joint_center, joint_scale, out=np.zeros_like(joint_center), where=joint_scale > 1e-6)
    active = list(range(22))
    image = ax_c.imshow(joint_normalized[active], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest", extent=[0, 100, len(active) - 0.5, -0.5])
    ax_c.set_yticks(range(len(active)), [JOINT_NAMES[idx] for idx in active])
    ax_c.set_xlabel("Normalized macrocycle phase (%)")
    ax_c.set_title("Median phase-resolved joint positions", loc="left", fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax_c, fraction=0.045, pad=0.02)
    colorbar.ax.set_title("Normalized\nposition", fontsize=6.5, pad=4)

    current = accepted_catalogue["mean_total_current_A"].dropna().to_numpy(dtype=float)
    peak = accepted_catalogue["max_total_current_A"].dropna().to_numpy(dtype=float)
    charge = accepted_catalogue["charge_throughput_Ah"].dropna().to_numpy(dtype=float)
    box = ax_d.boxplot([current, peak], positions=[1, 2], widths=0.48, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], [COLORS["blue"], COLORS["orange"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for line in box["medians"]:
        line.set_color(COLORS["ink"])
        line.set_linewidth(1.2)
    ax_d.set_xticks([1, 2], ["cycle mean", "cycle maximum"])
    ax_d.set_ylabel("Total BMS-reported current (A)")
    ax_d.set_title("Macrocycle electrical demand", loc="left", fontweight="bold")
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
    fig.suptitle("Angle-resolved repetition structure of Condition B", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=COLORS["ink"])
    save_figure(fig, "condition_b_repetition_validation")
    return {
        "figure5a_selection_rule": selection_rule,
        "figure5a_first_macrocycle_sequence_id": int(
            selected["accepted_cycle_sequence_id"].iloc[0]
        ),
        "figure5a_last_macrocycle_sequence_id": int(
            selected["accepted_cycle_sequence_id"].iloc[-1]
        ),
        "figure5a_example_start_utc": str(selected["start_utc"].iloc[0]),
        "figure5a_example_end_utc": str(selected["end_utc"].iloc[-1]),
        "figure5a_displayed_boundary_count": int(len(boundary_times_s)),
        "figure5a_clean_midpoint_utc": clean_midpoint_utc,
    }


def build_protocol_table(condition_b: dict[str, object]) -> pd.DataFrame:
    repeatability = pd.read_csv(
        DERIVED / "condition_a_dual_arm_motion_cycle_repeatability.csv"
    )
    summary_b = condition_b["summary"]
    rows = [
        {
            "condition": "A",
            "date_utc": "2026-06-03",
            "motion_description": "Unloaded arms move forward/backward in counter-phase; left backward when right forward",
            "repeated_time_structure": f"continuous cycles; median {repeatability['duration_s'].median():.1f} s",
            "articulated_motor_scope": "14 arm motors; body and head held at their recorded set positions",
            "recorded_joint_angle_excursions_rad": "arm J1-J7 on both sides repeat; primary arm-J4 rotation approximately +/-0.3 rad",
            "chassis_position_activity": "no chassis stream",
            "payload": "no payload in either hand",
            "cycle_records": int(len(repeatability)),
        },
        {
            "condition": "B",
            "date_utc": "2026-06-08",
            "motion_description": "Unloaded scripted multijoint and chassis routine repeated periodically; exact controller subtask labels are not inferred",
            "repeated_time_structure": f"telemetry-derived periodic macrocycle median {summary_b['macrocycle_period_median_s']:.1f} s",
            "articulated_motor_scope": "operator-reported protocol participation: 22 motors; measured displacement: 19 position channels above 0.05 rad; raw motor-current variability is reported separately",
            "recorded_joint_angle_excursions_rad": "channel-level median, p10 and p90 telemetry-derived periodic-macrocycle ranges are deposited",
            "chassis_position_activity": "four joint2 channels: median macrocycle ranges 24--31 raw units; four joint1 channels: at most 0.0018 raw units",
            "payload": "no external payload",
            "cycle_records": int(summary_b["accepted_macrocycles"]),
        },
    ]
    table = pd.DataFrame(rows)
    table.to_csv(DERIVED / "condition_motion_protocol_table.csv", index=False)
    return table


def copy_condition_a_derived_records() -> None:
    semantic_renames = {
        "mean_power_W": "mean_bms_field_product_power_W",
        "peak_power_W": "peak_bms_field_product_power_W",
        "p95_power_W": "p95_bms_field_product_power_W",
        "energy_Wh": "bms_field_product_energy_Wh",
        "mean_joint_abs_motor_current_sum_A": "mean_joint_abs_motor_current_sum_raw",
        "peak_joint_abs_motor_current_sum_A": "peak_joint_abs_motor_current_sum_raw",
        "joint_abs_motor_current_sum_A_median": "joint_abs_motor_current_sum_raw_median",
        "joint_abs_motor_current_sum_A_p10": "joint_abs_motor_current_sum_raw_p10",
        "joint_abs_motor_current_sum_A_p90": "joint_abs_motor_current_sum_raw_p90",
        "mean_joint_abs_motor_current_A": "mean_joint_abs_motor_current_raw",
        "peak_joint_abs_motor_current_A": "peak_joint_abs_motor_current_raw",
        "motor_current_exposure_A_s": "motor_current_exposure_raw_s",
    }
    for filename in (
        "dual_arm_motion_cycle_curve.csv",
        "dual_arm_motion_cycle_repeatability.csv",
        "action_cycle_catalog.csv",
    ):
        source = MANUSCRIPT_TABLES / filename
        if source.exists():
            table = pd.read_csv(source)
            table = table.rename(
                columns={name: replacement for name, replacement in semantic_renames.items() if name in table}
            )
            table.to_csv(DERIVED / f"condition_a_{filename}", index=False)


def write_figure_source_index() -> None:
    rows = [
        ("1", "-", "publication_figures/fig1_workflow_schematic.png; publication_figures/Figure1_editable_workflow.pptx", "Workflow schematic with editable PowerPoint labels; no quantitative source data"),
        ("2", "a", "derived/source_data_figure2_condition_a_joint_native.csv.gz", "Deterministic Condition-A native joint window and 22-joint motor-current proxy"),
        ("2", "b", "derived/source_data_figure2_condition_b_joint_native.csv.gz; derived/source_data_figure2_condition_b_chassis_native.csv.gz", "Deterministic Condition-B native joint/chassis window and motor-current proxies"),
        ("2", "c-d", "derived/source_data_figure2_current_60s_summary.csv", "Complete clean-analysis-window 60 s BMS-current summaries for Conditions A and B"),
        ("3", "a-c", "metadata/native_motor_stream_summary.csv; metadata/native_to_10hz_information_retention.csv", "Full-record cadence, array-update fractions and native-to-10 Hz peak-retention audit"),
        ("4", "a-b", "derived/condition_a_dual_arm_motion_cycle_curve.csv", "Condition-A phase-resolved motion and motor-current proxy"),
        ("4", "c-d", "derived/condition_a_dual_arm_motion_cycle_repeatability.csv; derived/condition_a_joint_cycle_ranges.csv", "Condition-A joint activity and cycle-level repeatability metrics"),
        ("5", "a", "derived/source_data_figure5a_representative_trace.csv.gz", "Deterministically selected Condition-B body-J2 anchor, arm positions, four boundaries and selection provenance"),
        ("5", "b,d", "derived/condition_b_macrocycle_catalog.csv", "Condition-B telemetry-derived periodic-macrocycle duration and current distributions"),
        ("5", "c", "derived/condition_b_macrocycle_phase_curve.csv", "Condition-B phase-resolved records for all 22 joint-position channels and eight chassis channels"),
        ("5", "validation", "derived/condition_b_preboundary_interval_audit.csv", "Canonical full-clean detector and deterministic audit of the interval preceding the first Condition-B boundary"),
        ("6", "a", "battery_test_profiles/RBDC-A20_current_10hz.csv.gz; battery_test_profiles/RBDC-A20_steps.csv", "RBDC-A20 current trace and compact steps"),
        ("6", "b", "battery_test_profiles/RBDC-MC10_current_10hz.csv.gz; battery_test_profiles/RBDC-MC10_steps.csv", "RBDC-MC10 current trace and compact steps"),
        ("7", "a", "derived/source_data_figure7a_voltage_difference.csv.gz", "Parallel-pack reported-voltage difference distribution"),
        ("7", "b", "derived/source_data_figure2_current_60s_summary.csv", "Pack-0 versus pack-1 median current in clean-analysis-window 60 s blocks"),
        ("7", "c-d", "derived/soc_coulomb_consistency_timeseries_60s.csv.gz", "Cumulative reported-current integration and time-resolved BMS-SOC-drop residuals"),
        ("7", "e-f", "derived/source_data_figure7ef_position_velocity_consistency.csv", "Active-joint filtered position-derivative gain and correlation"),
    ]
    METADATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["figure", "panels", "source_files", "contents"]).to_csv(
        METADATA / "figure_source_data_index.csv",
        index=False,
    )


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    for obsolete in (
        DERIVED / "condition_a_bms_event_linear_display_1hz.csv.gz",
        DERIVED / "condition_b_bms_event_linear_display_1hz.csv.gz",
        FIGURES / "event_interpolated_bms_overview.png",
        FIGURES / "event_interpolated_bms_overview.pdf",
        FIGURES / "event_interpolated_bms_overview.svg",
        DERIVED / "source_data_figure3a_voltage_reporting_grid_interval.csv.gz",
        DERIVED / "source_data_figure2_voltage_180s_summary.csv",
        DERIVED / "source_data_figure2_voltage_zoh_transitions.csv.gz",
        DERIVED / "source_data_figure3d_zoh_reconstruction.csv.gz",
        DERIVED / "source_data_figure2_voltage_600s_summary.csv",
        DERIVED / "source_data_figure3a_voltage_reporting_grid.csv.gz",
        DERIVED / "source_data_figure3b_current_transition_intervals.csv.gz",
        DERIVED / "source_data_figure3c_state_run_counts.csv",
        DERIVED / "source_data_figure3d_10hz_voltage_steps.csv.gz",
    ):
        obsolete.unlink(missing_ok=True)
    figure2_sources = build_figure2_source_data()
    make_10hz_event_validation_figure()
    condition_a = summarize_condition_a_cycles_public()
    condition_b = summarize_condition_b_cycles_public()
    protocol = build_protocol_table(condition_b)
    write_figure_source_index()
    print(
        json.dumps(
            {
                "figure2_source_rows": figure2_sources,
                "condition_a_repetition": condition_a["summary"],
                "condition_b_repetition": condition_b["summary"],
                "protocol_rows": len(protocol),
                "output": str(DATASET),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
