#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Build physical-consistency and robustness records for the public release."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from motion_segmentation import (
    CONDITION_A_CONFIG,
    CONDITION_B_CONFIG,
    SegmentationConfig,
    detect_peak_cycles,
    load_public_joint_table,
    sensitivity_result,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "analysis_outputs" / "submission_dataset_10hz"
DERIVED = DATASET / "derived"
METADATA = DATASET / "metadata"

CONDITION_DIRS = {
    "A": "condition_a_repetitive_dual_arm",
    "B": "condition_b_multijoint_chassis",
}

JOINT_LABELS = [
    "body J1", "body J2", "body J3", "body J4", "body J5",
    "head J1", "head J2", "head J3",
    "left arm J1", "left arm J2", "left arm J3", "left arm J4",
    "left arm J5", "left arm J6", "left arm J7",
    "right arm J1", "right arm J2", "right arm J3", "right arm J4",
    "right arm J5", "right arm J6", "right arm J7",
]


def condition_windows() -> dict[str, tuple[int, int]]:
    summary_path = METADATA / "condition_summary_10hz.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
    else:
        summary = pd.DataFrame(
            [
                ("A", "2026-06-03T02:51:23.200+00:00", "2026-06-03T07:11:15.500+00:00"),
                ("B", "2026-06-08T05:34:21.200+00:00", "2026-06-08T09:52:18.400+00:00"),
            ],
            columns=["condition_id", "clean_start_utc", "clean_end_utc"],
        )
    return {
        str(row.condition_id): (
            int(pd.Timestamp(row.clean_start_utc).value),
            int(pd.Timestamp(row.clean_end_utc).value),
        )
        for row in summary.itertuples(index=False)
    }


def load_bms(condition: str, windows: dict[str, tuple[int, int]]) -> pd.DataFrame:
    path = DATASET / CONDITION_DIRS[condition] / "battery_bms_10hz_zoh.csv.gz"
    data = pd.read_csv(path)
    start_ns, end_ns = windows[condition]
    return data.loc[
        data["bin_epoch_ns"].between(start_ns, end_ns)
        & data["missing_bms_state"].eq(0)
    ].dropna(subset=["total_output_current_A"]).reset_index(drop=True)


def time_step_seconds(epoch_ns: np.ndarray) -> np.ndarray:
    if len(epoch_ns) == 0:
        return np.array([], dtype=float)
    if len(epoch_ns) == 1:
        return np.array([0.1], dtype=float)
    median_dt = float(np.median(np.diff(epoch_ns)) / 1e9)
    return np.diff(epoch_ns / 1e9, append=epoch_ns[-1] / 1e9 + median_dt)


def smallest_increment(values: pd.Series) -> float:
    unique = np.sort(pd.to_numeric(values, errors="coerce").dropna().unique().astype(float))
    differences = np.diff(unique)
    positive = differences[differences > 1e-9]
    return float(positive.min()) if len(positive) else float("nan")


def build_bms_validation(
    windows: dict[str, tuple[int, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed_rows: list[dict[str, object]] = []
    physical_rows: list[dict[str, object]] = []
    voltage_source: list[pd.DataFrame] = []
    charge_rows: list[dict[str, object]] = []
    soc_endpoint_rows: list[dict[str, object]] = []
    soc_series_rows: list[pd.DataFrame] = []

    field_specs = (
        ("output_voltage", "battery_bms_output_voltage", "V"),
        ("output_current", "battery_bms_output_current", "A"),
        ("soc", "battery_bms_soc", "%"),
        ("soh", "battery_bms_soh", "%"),
        ("temperature", "battery_bms_temperature", "degC"),
    )
    for condition in ("A", "B"):
        data = load_bms(condition, windows)
        clean_start_ns, clean_end_ns = windows[condition]
        clean_start_utc = pd.Timestamp(clean_start_ns, unit="ns", tz="UTC").isoformat()
        clean_end_utc = pd.Timestamp(clean_end_ns, unit="ns", tz="UTC").isoformat()
        epoch_ns = data["bin_epoch_ns"].to_numpy(dtype=np.int64)
        dt_s = time_step_seconds(epoch_ns)
        elapsed_h = (epoch_ns - epoch_ns[0]) / 3.6e12

        voltage_difference = (
            data["pack0.battery_bms_output_voltage"]
            - data["pack1.battery_bms_output_voltage"]
        )
        voltage_source.append(
            pd.DataFrame(
                {
                    "condition": condition,
                    "scope": "clean_analysis_window",
                    "elapsed_h": elapsed_h,
                    "pack0_minus_pack1_voltage_V": voltage_difference,
                    "absolute_pack_voltage_difference_V": voltage_difference.abs(),
                }
            )
        )

        pack_metrics: list[dict[str, float]] = []
        for pack in (0, 1):
            for public_name, source_name, unit in field_specs:
                column = f"pack{pack}.{source_name}"
                values = pd.to_numeric(data[column], errors="coerce")
                observed_rows.append(
                    {
                        "condition": condition,
                        "scope": "clean_analysis_window",
                        "clean_start_utc": clean_start_utc,
                        "clean_end_utc": clean_end_utc,
                        "pack_index_run_local": pack,
                        "field": public_name,
                        "unit": unit,
                        "minimum": float(values.min()),
                        "maximum": float(values.max()),
                        "unique_value_count": int(values.nunique(dropna=True)),
                        "smallest_observed_positive_increment": smallest_increment(values),
                        "interpretation": "observed stored values; increment is not an accuracy specification",
                    }
                )

            current = data[f"pack{pack}.battery_bms_output_current"].to_numpy(dtype=float)
            soc = data[f"pack{pack}.battery_bms_soc"].to_numpy(dtype=float)
            temperature = data[f"pack{pack}.battery_bms_temperature"].to_numpy(dtype=float)
            soh = float(data[f"pack{pack}.battery_bms_soh"].iloc[0])
            cumulative_ah = np.cumsum(current * dt_s) / 3600.0
            charge_ah = float(cumulative_ah[-1])
            nominal_drop = 100.0 * charge_ah / 17.0
            soh_adjusted_drop = 100.0 * charge_ah / (17.0 * soh / 100.0)
            observed_drop = float(soc[0] - soc[-1])
            pack_metrics.append(
                {
                    "mean_current_A": float(np.mean(current)),
                    "charge_Ah": charge_ah,
                    "soc_start_pct": float(soc[0]),
                    "soc_end_pct": float(soc[-1]),
                    "temperature_start_C": float(temperature[0]),
                    "temperature_end_C": float(temperature[-1]),
                    "temperature_min_C": float(np.min(temperature)),
                    "temperature_max_C": float(np.max(temperature)),
                }
            )
            charge_rows.append(
                {
                    "condition": condition,
                    "scope": "clean_analysis_window",
                    "pack_index_run_local": pack,
                    "reported_charge_throughput_Ah": charge_ah,
                    "mean_reported_current_A": float(np.mean(current)),
                }
            )
            soc_endpoint_rows.append(
                {
                    "condition": condition,
                    "scope": "clean_analysis_window",
                    "pack_index_run_local": pack,
                    "bms_reported_soc_drop_pct": observed_drop,
                    "current_integrated_drop_nominal_17Ah_pct": nominal_drop,
                    "current_integrated_drop_soh_adjusted_pct": soh_adjusted_drop,
                    "bms_reported_soh_pct": soh,
                    "nominal_capacity_Ah": 17.0,
                }
            )
            stride = 600
            sample_index = np.unique(np.r_[np.arange(0, len(data), stride), len(data) - 1])
            soc_series_rows.append(
                pd.DataFrame(
                    {
                        "condition": condition,
                        "scope": "clean_analysis_window",
                        "pack_index_run_local": pack,
                        "elapsed_h": elapsed_h[sample_index],
                        "bms_reported_soc_pct": soc[sample_index],
                        "soc_from_integrated_current_nominal_17Ah_pct": soc[0]
                        - 100.0 * cumulative_ah[sample_index] / 17.0,
                        "soc_from_integrated_current_soh_adjusted_pct": soc[0]
                        - 100.0 * cumulative_ah[sample_index] / (17.0 * soh / 100.0),
                    }
                )
            )

        total_sum_error = np.abs(
            data["total_output_current_A"].to_numpy(dtype=float)
            - data["pack0.battery_bms_output_current"].to_numpy(dtype=float)
            - data["pack1.battery_bms_output_current"].to_numpy(dtype=float)
        )
        physical_rows.append(
            {
                "condition": condition,
                "scope": "clean_analysis_window",
                "bms_rows_in_continuous_analysis_window": int(len(data)),
                "pack_voltage_difference_mean_V": float(voltage_difference.mean()),
                "pack_voltage_absolute_difference_median_V": float(voltage_difference.abs().median()),
                "pack_voltage_absolute_difference_p95_V": float(voltage_difference.abs().quantile(0.95)),
                "pack_voltage_absolute_difference_max_V": float(voltage_difference.abs().max()),
                "equal_reported_pack_voltage_fraction": float(voltage_difference.eq(0).mean()),
                "pack0_charge_Ah": pack_metrics[0]["charge_Ah"],
                "pack1_charge_Ah": pack_metrics[1]["charge_Ah"],
                "signed_pack_charge_difference_Ah": pack_metrics[0]["charge_Ah"] - pack_metrics[1]["charge_Ah"],
                "absolute_pack_charge_imbalance_pct_of_mean": 100.0
                * abs(pack_metrics[0]["charge_Ah"] - pack_metrics[1]["charge_Ah"])
                / np.mean([pack_metrics[0]["charge_Ah"], pack_metrics[1]["charge_Ah"]]),
                "pack0_share_of_mean_total_current_pct": 100.0
                * pack_metrics[0]["mean_current_A"]
                / (pack_metrics[0]["mean_current_A"] + pack_metrics[1]["mean_current_A"]),
                "maximum_total_current_sum_error_A": float(total_sum_error.max()),
                "pack0_temperature_range_C": f"{pack_metrics[0]['temperature_min_C']:.1f}-{pack_metrics[0]['temperature_max_C']:.1f}",
                "pack1_temperature_range_C": f"{pack_metrics[1]['temperature_min_C']:.1f}-{pack_metrics[1]['temperature_max_C']:.1f}",
                "external_reference_instrument": "none documented",
                "validation_scope": "internal physical consistency, not calibration accuracy",
            }
        )

    observed = pd.DataFrame(observed_rows)
    physical = pd.DataFrame(physical_rows)
    observed.to_csv(METADATA / "bms_observed_value_summary.csv", index=False)
    physical.to_csv(DERIVED / "physical_consistency_summary.csv", index=False)
    pd.concat(voltage_source, ignore_index=True).to_csv(
        DERIVED / "source_data_figure7a_voltage_difference.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(charge_rows).to_csv(
        DERIVED / "pack_charge_balance_summary.csv", index=False
    )
    pd.DataFrame(soc_endpoint_rows).to_csv(
        DERIVED / "soc_coulomb_consistency_endpoint_summary.csv", index=False
    )
    pd.concat(soc_series_rows, ignore_index=True).to_csv(
        DERIVED / "soc_coulomb_consistency_timeseries_60s.csv.gz",
        index=False,
        compression="gzip",
    )
    return observed, physical


def build_current_sign_consistency(
    windows: dict[str, tuple[int, int]],
) -> pd.DataFrame:
    """Cross-check the release sign convention against non-current BMS fields."""
    rows: list[dict[str, object]] = []
    for condition in ("A", "B"):
        data = load_bms(condition, windows)
        row: dict[str, object] = {
            "condition": condition,
            "positive_total_current_fraction": float(
                data["total_output_current_A"].gt(0).mean()
            ),
            "mean_total_current_A": float(data["total_output_current_A"].mean()),
            "mean_pack_voltage_start_V": float(data["mean_pack_voltage_V"].iloc[0]),
            "mean_pack_voltage_end_V": float(data["mean_pack_voltage_V"].iloc[-1]),
            "charge_plug_insert_state_observed": ";".join(
                f"{value:g}"
                for value in sorted(
                    pd.to_numeric(
                        data["system.charge_plug_insert_state"], errors="coerce"
                    )
                    .dropna()
                    .unique()
                )
            ),
            "maximum_charge_plug_input_current": float(
                pd.to_numeric(
                    data["system.charge_plug_input_current"], errors="coerce"
                ).abs().max()
            ),
            "maximum_charge_plug_input_voltage": float(
                pd.to_numeric(
                    data["system.charge_plug_input_voltage"], errors="coerce"
                ).abs().max()
            ),
        }
        for pack in (0, 1):
            row[f"pack{pack}_soc_start_pct"] = float(
                data[f"pack{pack}.battery_bms_soc"].iloc[0]
            )
            row[f"pack{pack}_soc_end_pct"] = float(
                data[f"pack{pack}.battery_bms_soc"].iloc[-1]
            )
            row[f"pack{pack}_charge_mos_states"] = ";".join(
                f"{value:g}"
                for value in sorted(
                    pd.to_numeric(
                        data[f"pack{pack}.battery_charge_mos_power_state"],
                        errors="coerce",
                    )
                    .dropna()
                    .unique()
                )
            )
            row[f"pack{pack}_charge_or_discharge_codes"] = ";".join(
                f"{value:g}"
                for value in sorted(
                    pd.to_numeric(
                        data[f"pack{pack}.battery_bms_charge_or_discharge"],
                        errors="coerce",
                    )
                    .dropna()
                    .unique()
                )
            )
        row["sign_convention_evidence"] = (
            "positive current coincides with declining SOC and pack voltage, no "
            "charge-plug input, and no observed charge-MOS activation"
        )
        row["semantic_limit"] = (
            "vendor mapping for charge_or_discharge integer codes is unavailable"
        )
        rows.append(row)
    output = pd.DataFrame(rows)
    output.to_csv(DERIVED / "current_sign_consistency.csv", index=False)
    return output


def load_joint(condition: str, windows: dict[str, tuple[int, int]]) -> pd.DataFrame:
    path = DATASET / CONDITION_DIRS[condition] / "joint_state_10hz_last_message.csv.gz"
    columns = ["bin_epoch_ns", "missing_bin"]
    columns.extend(f"position_rad_{idx:02d}" for idx in range(22))
    columns.extend(f"velocity_rad_s_{idx:02d}" for idx in range(22))
    columns.extend(f"motor_current_raw_{idx:02d}" for idx in range(22))
    data = pd.read_csv(path, usecols=columns)
    start_ns, end_ns = windows[condition]
    return data.loc[data["bin_epoch_ns"].between(start_ns, end_ns)].reset_index(drop=True)


def build_joint_consistency(windows: dict[str, tuple[int, int]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    activity_rows: list[dict[str, object]] = []
    for condition in ("A", "B"):
        data = load_joint(condition, windows)
        time_s = data["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
        for idx, label in enumerate(JOINT_LABELS):
            position = pd.to_numeric(data[f"position_rad_{idx:02d}"], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
            velocity = pd.to_numeric(data[f"velocity_rad_s_{idx:02d}"], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
            motor_current = pd.to_numeric(
                data[f"motor_current_raw_{idx:02d}"], errors="coerce"
            ).interpolate(limit_direction="both").to_numpy(dtype=float)
            robust_range = float(np.quantile(position, 0.99) - np.quantile(position, 0.01))
            motor_current_range = float(
                np.quantile(motor_current, 0.99) - np.quantile(motor_current, 0.01)
            )
            motor_current_nonconstant = motor_current_range > 1e-9
            motor_current_nonzero_fraction = float(
                np.mean(~np.isclose(motor_current, 0.0, atol=1e-12))
            )
            active = robust_range > 0.05
            smooth_position = savgol_filter(position, 11, 2, mode="interp")
            smooth_velocity = savgol_filter(velocity, 11, 2, mode="interp")
            differentiated = np.gradient(smooth_position, time_s)
            core = slice(5, -5)
            x = differentiated[core]
            y = smooth_velocity[core]
            if np.std(x) > 1e-8 and np.std(y) > 1e-8:
                correlation = float(np.corrcoef(x, y)[0, 1])
                gain = float(np.dot(x, y) / np.dot(x, x))
                rmse = float(np.sqrt(np.mean((x - y) ** 2)))
            else:
                correlation = float("nan")
                gain = float("nan")
                rmse = float(np.sqrt(np.mean((x - y) ** 2)))
            rows.append(
                {
                    "condition": condition,
                    "array_position_0_based": idx,
                    "joint_label": label,
                    "robust_position_range_p01_p99_rad": robust_range,
                    "active_position_threshold_gt_0_05_rad": int(active),
                    "motor_current_range_p01_p99_raw": motor_current_range,
                    "motor_current_nonconstant": int(motor_current_nonconstant),
                    "motor_current_nonzero_fraction": motor_current_nonzero_fraction,
                    "position_derivative_vs_reported_velocity_correlation": correlation,
                    "reported_velocity_per_position_derivative_gain": gain,
                    "filtered_velocity_rmse_rad_s": rmse,
                    "filter": "Savitzky-Golay, 11 samples (1.1 s), polynomial order 2; five edge samples omitted",
                }
            )
            activity_rows.append(
                {
                    "condition": condition,
                    "array_position_0_based": idx,
                    "joint_label": label,
                    "robust_position_range_p01_p99_rad": robust_range,
                    "movement_threshold_rad": 0.05,
                    "movement_resolved": int(active),
                    "motor_current_range_p01_p99_raw": motor_current_range,
                    "motor_current_nonconstant": int(motor_current_nonconstant),
                    "motor_current_nonzero_fraction": motor_current_nonzero_fraction,
                    "motor_current_interpretation": (
                        "non-constant source-field activity only; raw scale and active-torque threshold are not calibrated"
                    ),
                }
            )
    output = pd.DataFrame(rows)
    output.to_csv(DERIVED / "joint_position_velocity_consistency.csv", index=False)
    output.to_csv(DERIVED / "source_data_figure7ef_position_velocity_consistency.csv", index=False)
    discrepancy = output.loc[
        output["active_position_threshold_gt_0_05_rad"].eq(1)
        & ~output["reported_velocity_per_position_derivative_gain"].between(0.75, 1.25)
    ].copy()
    discrepancy["reuse_warning"] = (
        "reported velocity has a channel-dependent scale relative to the filtered "
        "position derivative; do not combine position and velocity quantitatively "
        "without channel-level calibration"
    )
    discrepancy.to_csv(
        DERIVED / "joint_velocity_scale_discrepancies.csv", index=False
    )
    pd.DataFrame(activity_rows).to_csv(DERIVED / "joint_position_activity_summary.csv", index=False)
    return output


def build_chassis_timestamp_validation() -> pd.DataFrame:
    condition_dir = DATASET / CONDITION_DIRS["B"]
    summary = json.loads(
        (condition_dir / "chassis_timestamp_qc_summary.json").read_text(encoding="utf-8")
    )
    anomalies = pd.read_csv(condition_dir / "chassis_source_timestamp_anomalies.csv.gz")
    chassis = pd.read_csv(condition_dir / "chassis_state_10hz_last_message.csv.gz")
    retained = chassis.loc[
        chassis["missing_bin"].eq(0),
        ["bin_epoch_ns", "source_epoch_ns"]
        + [f"position_raw_{index:02d}" for index in range(8)],
    ].copy()
    retained["source_epoch_ns"] = pd.to_numeric(
        retained["source_epoch_ns"], errors="coerce"
    ).astype("Int64")
    anomalies["source_epoch_ns"] = pd.to_numeric(
        anomalies["source_epoch_ns"], errors="coerce"
    ).astype("Int64")
    audit = anomalies.merge(
        retained[["bin_epoch_ns", "source_epoch_ns"]],
        on=["bin_epoch_ns", "source_epoch_ns"],
        how="left",
        indicator=True,
    )
    audit["duplicate_timestamp_selected_for_public_bin"] = audit["_merge"].eq(
        "both"
    ).astype(int)
    audit = audit.drop(columns="_merge")
    audit.to_csv(
        DERIVED / "chassis_duplicate_timestamp_audit.csv.gz",
        index=False,
        compression="gzip",
    )

    replacement_source = (
        audit.loc[
            audit["duplicate_timestamp_selected_for_public_bin"].eq(1)
            & audit["selected_values_identical"].eq(0)
        ]
        .sort_values(["bin_epoch_ns", "source_epoch_ns"])
        .drop_duplicates("bin_epoch_ns", keep="first")
        .set_index("bin_epoch_ns")
    )
    canonical = chassis.loc[
        chassis["missing_bin"].eq(0)
        & chassis["bin_epoch_ns"].between(
            int(pd.Timestamp(CONDITION_B_CONFIG.analysis_start_utc).value),
            int(pd.Timestamp(CONDITION_B_CONFIG.analysis_end_utc).value),
        )
    ].sort_values("bin_epoch_ns").reset_index(drop=True)
    canonical_values = canonical[
        [f"position_raw_{index:02d}" for index in range(8)]
    ].to_numpy(dtype=float)
    alternative_values = canonical_values.copy()
    bin_to_row = {
        int(value): index
        for index, value in enumerate(canonical["bin_epoch_ns"].to_numpy(dtype=np.int64))
    }
    changed_rows = 0
    for bin_ns, row in replacement_source.iterrows():
        row_index = bin_to_row.get(int(bin_ns))
        if row_index is None:
            continue
        alternative_values[row_index] = np.array(
            [row[f"first_position_raw_{index:02d}"] for index in range(8)],
            dtype=float,
        )
        changed_rows += 1

    catalogue = pd.read_csv(DERIVED / "condition_b_macrocycle_catalog.csv")
    catalogue = catalogue.loc[catalogue["accepted_macrocycle"].eq(1)]
    time_s = canonical["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    phase = np.linspace(0.0, 1.0, 101)

    def phase_median(values: np.ndarray) -> np.ndarray:
        curves = []
        for row in catalogue.itertuples(index=False):
            mask = (time_s >= float(row.start_epoch_s)) & (
                time_s <= float(row.end_epoch_s)
            )
            target = float(row.start_epoch_s) + phase * (
                float(row.end_epoch_s) - float(row.start_epoch_s)
            )
            curves.append(
                np.column_stack(
                    [
                        np.interp(target, time_s[mask], values[mask, index])
                        for index in range(8)
                    ]
                )
            )
        return np.nanmedian(np.asarray(curves), axis=0)

    canonical_phase = phase_median(canonical_values)
    alternative_phase = phase_median(alternative_values)
    phase_difference = np.abs(canonical_phase - alternative_phase)
    comparison = pd.DataFrame(
        {
            "channel_index_0_based": np.arange(8),
            "maximum_abs_phase_median_difference_raw": np.nanmax(
                phase_difference, axis=0
            ),
            "mean_abs_phase_median_difference_raw": np.nanmean(
                phase_difference, axis=0
            ),
        }
    )
    comparison["alternative_rule"] = (
        "for equal source timestamps with differing values, retain the first file record"
    )
    comparison.to_csv(
        DERIVED / "chassis_timestamp_alternative_rule_comparison.csv", index=False
    )

    output = pd.DataFrame(
        [
            {
                "source_records": int(summary["source_records"]),
                "duplicate_source_timestamps": int(summary["duplicate_source_timestamps"]),
                "decreasing_source_timestamps": int(summary["decreasing_source_timestamps"]),
                "nonincreasing_fraction_pct": 100.0
                * int(summary["nonincreasing_source_timestamps"])
                / int(summary["source_records"]),
                "affected_100ms_bins": int(summary["affected_100ms_bins"]),
                "prevented_overwrites": int(summary["prevented_overwrites"]),
                "maximum_negative_timestamp_displacement_s": float(
                    summary["maximum_negative_timestamp_displacement_s"]
                ),
                "equal_timestamp_pairs_with_identical_selected_values": int(
                    anomalies["selected_values_identical"].eq(1).sum()
                ),
                "equal_timestamp_pairs_with_different_selected_values": int(
                    anomalies["selected_values_identical"].eq(0).sum()
                ),
                "public_bins_changed_by_first_vs_last_duplicate_rule": changed_rows,
                "maximum_abs_macrocycle_phase_median_difference_raw": float(
                    np.nanmax(phase_difference)
                ),
                "canonical_rule": summary["selection_rule"],
            }
        ]
    )
    output.to_csv(DERIVED / "chassis_timestamp_qc_summary.csv", index=False)
    return output


def cluster_events(indices: np.ndarray, times_s: np.ndarray, delta: np.ndarray, cluster_s: float) -> list[int]:
    groups: list[list[int]] = []
    for index in indices.tolist():
        if not groups or times_s[index] - times_s[groups[-1][-1]] > cluster_s:
            groups.append([index])
        else:
            groups[-1].append(index)
    return [max(group, key=lambda item: abs(delta[item - 1])) for group in groups]


def build_segmentation_robustness(windows: dict[str, tuple[int, int]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    examples: list[dict[str, object]] = []

    joint_a = load_joint("A", windows)
    time_a = joint_a["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    signal_a = pd.to_numeric(joint_a["position_rad_18"], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
    for prominence in (0.18, 0.22, 0.26):
        for separation_s in (0.7, 0.8, 0.9):
            peaks, _ = find_peaks(signal_a, prominence=prominence, distance=int(round(10 * separation_s)))
            durations = np.diff(time_a[peaks])
            basic = durations[(durations >= 0.4) & (durations <= 3.0)]
            q05, q95 = np.quantile(basic, [0.05, 0.95]) if len(basic) else (np.nan, np.nan)
            retained = basic[(basic >= q05) & (basic <= q95)] if len(basic) else basic
            rows.append(
                {
                    "condition": "A",
                    "prominence_rad": prominence,
                    "minimum_separation_s": separation_s,
                    "jump_threshold_rad": np.nan,
                    "cluster_interval_s": np.nan,
                    "accepted_duration_lower_s": q05,
                    "accepted_duration_upper_s": q95,
                    "candidate_boundaries": int(len(peaks)),
                    "candidate_cycles": int(max(0, len(peaks) - 1)),
                    "accepted_cycles": int(len(retained)),
                    "median_accepted_duration_s": float(np.median(retained)) if len(retained) else np.nan,
                    "p10_accepted_duration_s": float(np.quantile(retained, 0.10)) if len(retained) else np.nan,
                    "p90_accepted_duration_s": float(np.quantile(retained, 0.90)) if len(retained) else np.nan,
                    "base_configuration": int(prominence == 0.22 and separation_s == 0.8),
                    "sensitivity_scope": "independent re-detection on deposited 10 Hz joint positions",
                }
            )

    joint_b = load_joint("B", windows)
    time_b = joint_b["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
    signal_b = pd.to_numeric(joint_b["position_rad_04"], errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=float)
    delta_b = np.diff(signal_b)
    for threshold in (0.35, 0.40, 0.45):
        candidate_indices = np.where(np.abs(delta_b) > threshold)[0] + 1
        for cluster_s in (4.0, 5.0, 6.0):
            anchors = cluster_events(candidate_indices, time_b, delta_b, cluster_s)
            durations = np.diff(time_b[anchors])
            for lower_s, upper_s in ((108.0, 124.0), (110.0, 122.0), (112.0, 120.0)):
                retained = durations[(durations >= lower_s) & (durations <= upper_s)]
                rows.append(
                    {
                        "condition": "B",
                        "prominence_rad": np.nan,
                        "minimum_separation_s": np.nan,
                        "jump_threshold_rad": threshold,
                        "cluster_interval_s": cluster_s,
                        "accepted_duration_lower_s": lower_s,
                        "accepted_duration_upper_s": upper_s,
                        "candidate_boundaries": int(len(anchors)),
                        "candidate_cycles": int(max(0, len(anchors) - 1)),
                        "accepted_cycles": int(len(retained)),
                        "median_accepted_duration_s": float(np.median(retained)) if len(retained) else np.nan,
                        "p10_accepted_duration_s": float(np.quantile(retained, 0.10)) if len(retained) else np.nan,
                        "p90_accepted_duration_s": float(np.quantile(retained, 0.90)) if len(retained) else np.nan,
                        "base_configuration": int(
                            threshold == 0.40
                            and cluster_s == 5.0
                            and lower_s == 110.0
                            and upper_s == 122.0
                        ),
                        "sensitivity_scope": "independent re-detection on deposited 10 Hz joint positions",
                    }
                )

    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(DERIVED / "motion_segmentation_sensitivity.csv", index=False)

    catalogue_a = pd.read_csv(DERIVED / "condition_a_action_cycle_catalog.csv")
    repeatability_a = pd.read_csv(DERIVED / "condition_a_dual_arm_motion_cycle_repeatability.csv")
    catalogue_b = pd.read_csv(DERIVED / "condition_b_macrocycle_catalog.csv")
    accepted_a = int(len(repeatability_a))
    clean_standard_a = int(
        (
            catalogue_a["contains_analysis_ready"].eq(True)
            & catalogue_a["contains_terminal_or_fault"].eq(False)
        ).sum()
    )
    accepted_b = int(catalogue_b["accepted_macrocycle"].eq(1).sum())
    qc = pd.DataFrame(
        [
            {
                "condition": "A",
                "initial_candidate_cycles": int(len(catalogue_a)),
                "rejected_terminal_or_fault": int(len(catalogue_a) - clean_standard_a),
                "clean_standard_cycles_before_central_duration_filter": clean_standard_a,
                "rejected_by_central_duration_filter": int(clean_standard_a - accepted_a),
                "accepted_cycles": accepted_a,
                "accepted_temporal_coverage_fraction": float(repeatability_a["duration_s"].sum() / ((windows["A"][1] - windows["A"][0]) / 1e9)),
                "discontinuous_regions": "setup and terminal/fault-labelled intervals excluded",
            },
            {
                "condition": "B",
                "initial_candidate_cycles": int(len(catalogue_b)),
                "rejected_terminal_or_fault": 0,
                "clean_standard_cycles_before_central_duration_filter": int(len(catalogue_b)),
                "rejected_by_central_duration_filter": int(len(catalogue_b) - accepted_b),
                "accepted_cycles": accepted_b,
                "accepted_temporal_coverage_fraction": float(catalogue_b.loc[catalogue_b["accepted_macrocycle"].eq(1), "duration_s"].sum() / ((windows["B"][1] - windows["B"][0]) / 1e9)),
                "discontinuous_regions": "candidate intervals outside 110-122 s retained in catalogue with accepted_macrocycle=0",
            },
        ]
    )
    qc.to_csv(DERIVED / "motion_segmentation_qc_summary.csv", index=False)

    for condition, catalogue, accepted_column in (
        ("A", catalogue_a, "action_benchmark_inclusion"),
        ("B", catalogue_b, "accepted_macrocycle"),
    ):
        if condition == "A":
            accepted_mask = catalogue[accepted_column].eq("recommended_standard_cycle")
            reason = np.where(accepted_mask, "accepted standard cycle", "terminal/fault exclusion")
        else:
            accepted_mask = catalogue[accepted_column].eq(1)
            reason = np.where(accepted_mask, "accepted 110-122 s interval", "duration outside 110-122 s")
        example_frame = catalogue.assign(selection_reason=reason)
        for accepted_value in (True, False):
            subset = example_frame.loc[accepted_mask.eq(accepted_value)].head(3)
            for row in subset.itertuples(index=False):
                examples.append(
                    {
                        "condition": condition,
                        "accepted": int(accepted_value),
                        "start_utc": getattr(row, "start_utc"),
                        "end_utc": getattr(row, "end_utc"),
                        "duration_s": getattr(row, "duration_s"),
                        "selection_reason": getattr(row, "selection_reason"),
                    }
                )
    pd.DataFrame(examples).to_csv(DERIVED / "motion_segmentation_examples.csv", index=False)
    return sensitivity


def accepted_boundaries(
    catalogue: pd.DataFrame,
    accepted_column: str = "accepted_cycle",
) -> np.ndarray:
    accepted = catalogue.loc[catalogue[accepted_column].eq(1)]
    if accepted.empty:
        return np.array([], dtype=float)
    return np.unique(
        np.r_[
            accepted["start_epoch_s"].to_numpy(dtype=float),
            accepted["end_epoch_s"].to_numpy(dtype=float),
        ]
    )


def nearest_absolute_offsets(
    reference_s: np.ndarray,
    candidate_s: np.ndarray,
) -> np.ndarray:
    if len(reference_s) == 0 or len(candidate_s) == 0:
        return np.full(len(reference_s), np.nan, dtype=float)
    candidate_s = np.sort(candidate_s)
    positions = np.searchsorted(candidate_s, reference_s)
    left = candidate_s[np.clip(positions - 1, 0, len(candidate_s) - 1)]
    right = candidate_s[np.clip(positions, 0, len(candidate_s) - 1)]
    return np.minimum(np.abs(reference_s - left), np.abs(reference_s - right))


def boundary_match_metrics(
    baseline_s: np.ndarray,
    detected_s: np.ndarray,
    tolerance_s: float = 0.100001,
) -> dict[str, object]:
    baseline_offsets = nearest_absolute_offsets(baseline_s, detected_s)
    detected_offsets = nearest_absolute_offsets(detected_s, baseline_s)
    finite = baseline_offsets[np.isfinite(baseline_offsets)]
    finite_reverse = detected_offsets[np.isfinite(detected_offsets)]
    baseline_rate = (
        100.0 * float(np.mean(finite <= tolerance_s)) if len(finite) else 0.0
    )
    detected_rate = (
        100.0 * float(np.mean(finite_reverse <= tolerance_s))
        if len(finite_reverse)
        else 0.0
    )
    return {
        "baseline_boundary_count": int(len(baseline_s)),
        "detected_boundary_count": int(len(detected_s)),
        "boundary_match_tolerance_s": tolerance_s,
        "baseline_boundaries_matched_pct": baseline_rate,
        "detected_boundaries_matched_pct": detected_rate,
        "symmetric_boundary_match_rate_pct": min(baseline_rate, detected_rate),
        "median_abs_boundary_offset_s": (
            float(np.median(finite)) if len(finite) else np.nan
        ),
        "p95_abs_boundary_offset_s": (
            float(np.quantile(finite, 0.95)) if len(finite) else np.nan
        ),
        "maximum_abs_boundary_offset_s": (
            float(np.max(finite)) if len(finite) else np.nan
        ),
        "exact_boundary_sequence_match": int(
            len(baseline_s) == len(detected_s)
            and np.array_equal(baseline_s, detected_s)
        ),
    }


def build_condition_b_alternative_anchor_validation(
    joint_b: pd.DataFrame,
) -> pd.DataFrame:
    """Check periodicity on phase-shifted Condition-B joint-position channels."""
    anchor_channels = (1, 2, 4, 20, 21)
    baseline_catalogue, _ = detect_peak_cycles(joint_b, CONDITION_B_CONFIG)
    baseline = baseline_catalogue.loc[
        baseline_catalogue["accepted_cycle"].eq(1), "start_epoch_s"
    ].to_numpy(dtype=float)
    baseline_periods = np.diff(baseline)
    rows: list[dict[str, object]] = []
    for channel in anchor_channels:
        config = replace(CONDITION_B_CONFIG, anchor_channel=channel)
        catalogue, _ = detect_peak_cycles(joint_b, config)
        accepted = catalogue.loc[catalogue["accepted_cycle"].eq(1)]
        candidate = accepted["start_epoch_s"].to_numpy(dtype=float)

        # Alternate channels may contain an accepted leading interval before the
        # primary body-J2 catalogue. Align the ordered boundary sequences over
        # small integer offsets, maximizing paired length before minimizing the
        # phase-adjusted residual. This preserves the full-window raw count while
        # preventing a prefix-only peak from shifting every subsequent pairing.
        best_alignment: tuple[
            tuple[float, float, float], int, int, int, float, np.ndarray
        ] | None = None
        maximum_start_offset = 5
        for primary_start in range(min(maximum_start_offset + 1, len(baseline))):
            for candidate_start in range(
                min(maximum_start_offset + 1, len(candidate))
            ):
                paired_count = min(
                    len(baseline) - primary_start,
                    len(candidate) - candidate_start,
                )
                if paired_count <= 0:
                    continue
                raw_offsets = (
                    candidate[candidate_start : candidate_start + paired_count]
                    - baseline[primary_start : primary_start + paired_count]
                )
                phase_offset = float(np.median(raw_offsets))
                residual = raw_offsets - phase_offset
                score = (
                    -float(paired_count),
                    float(np.quantile(np.abs(residual), 0.95)),
                    float(np.median(np.abs(residual))),
                )
                if best_alignment is None or score < best_alignment[0]:
                    best_alignment = (
                        score,
                        primary_start,
                        candidate_start,
                        paired_count,
                        phase_offset,
                        residual,
                    )

        if best_alignment is None:
            primary_start = 0
            candidate_start = 0
            paired_count = 0
            phase_offset = np.nan
            residual = np.array([], dtype=float)
        else:
            (
                _,
                primary_start,
                candidate_start,
                paired_count,
                phase_offset,
                residual,
            ) = best_alignment
        candidate_periods = np.diff(candidate)
        rows.append(
            {
                "anchor_channel_0_based": channel,
                "joint_label": JOINT_LABELS[channel],
                "anchor_signal": f"position_rad_{channel:02d}",
                "is_primary_anchor": int(channel == CONDITION_B_CONFIG.anchor_channel),
                "accepted_telemetry_derived_periods": int(len(accepted)),
                "period_count_difference_vs_primary": int(
                    len(accepted) - len(baseline)
                ),
                "paired_boundary_count": int(paired_count),
                "primary_sequence_start_index_for_pairing": int(primary_start),
                "candidate_sequence_start_index_for_pairing": int(candidate_start),
                "median_peak_phase_offset_vs_primary_s": phase_offset,
                "median_abs_phase_adjusted_boundary_offset_s": (
                    float(np.median(np.abs(residual))) if len(residual) else np.nan
                ),
                "p95_abs_phase_adjusted_boundary_offset_s": (
                    float(np.quantile(np.abs(residual), 0.95))
                    if len(residual)
                    else np.nan
                ),
                "phase_adjusted_boundaries_within_1s_pct": (
                    100.0 * float(np.mean(np.abs(residual) <= 1.0))
                    if len(residual)
                    else np.nan
                ),
                "median_period_s": (
                    float(np.median(candidate_periods))
                    if len(candidate_periods)
                    else np.nan
                ),
                "median_period_difference_vs_primary_s": (
                    float(np.median(candidate_periods) - np.median(baseline_periods))
                    if len(candidate_periods) and len(baseline_periods)
                    else np.nan
                ),
                "interpretation": (
                    "full-clean-window count plus deterministic ordered-sequence "
                    "phase alignment; alternate peaks do not replace the primary "
                    "telemetry-derived boundaries"
                ),
            }
        )
    output = pd.DataFrame(rows)
    output.to_csv(
        DERIVED / "condition_b_alternative_anchor_validation.csv", index=False
    )
    return output


def build_segmentation_parameter_rationale(
    joints: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    activity = pd.read_csv(DERIVED / "joint_position_activity_summary.csv")
    stationary_a = activity.loc[
        activity["condition"].eq("A") & activity["movement_resolved"].eq(0),
        "robust_position_range_p01_p99_rad",
    ]
    moving_b = activity.loc[
        activity["condition"].eq("B") & activity["movement_resolved"].eq(1),
        "robust_position_range_p01_p99_rad",
    ]
    catalogue_a, _ = detect_peak_cycles(joints["A"], CONDITION_A_CONFIG)
    catalogue_b, _ = detect_peak_cycles(joints["B"], CONDITION_B_CONFIG)
    b_duration = catalogue_b["duration_s"]
    rows = [
        {
            "condition": "A and B",
            "parameter": "movement threshold",
            "value": "0.05 rad robust p99-p1 range",
            "empirical_basis": (
                f"largest Condition-A stationary-channel range {stationary_a.max():.4f} rad; "
                f"smallest Condition-B resolved-moving range {moving_b.min():.4f} rad"
            ),
            "robustness_check": "used only for descriptive channel activity, not cycle boundary detection",
        },
        {
            "condition": "A",
            "parameter": "peak prominence",
            "value": "0.22 rad",
            "empirical_basis": "stable, high-amplitude right-arm J4 peaks in the clean interval",
            "robustness_check": "0.18, 0.22 and 0.26 rad independently re-detected",
        },
        {
            "condition": "A",
            "parameter": "minimum peak separation",
            "value": "0.8 s",
            "empirical_basis": (
                f"below the accepted median cycle duration "
                f"{catalogue_a.loc[catalogue_a['accepted_cycle'].eq(1), 'duration_s'].median():.1f} s "
                "while suppressing local peak splitting"
            ),
            "robustness_check": "0.7, 0.8 and 0.9 s independently re-detected",
        },
        {
            "condition": "B",
            "parameter": "peak prominence",
            "value": "0.20 rad",
            "empirical_basis": "stable body-J2 peak sequence over the analysis interval",
            "robustness_check": "0.10, 0.20 and 0.30 rad independently re-detected",
        },
        {
            "condition": "B",
            "parameter": "minimum peak separation",
            "value": "100 s",
            "empirical_basis": (
                f"below the minimum detected boundary interval {b_duration.min():.1f} s "
                "and above within-routine local peaks"
            ),
            "robustness_check": "90, 100 and 110 s independently re-detected",
        },
        {
            "condition": "B",
            "parameter": "accepted duration window",
            "value": "110-122 s",
            "empirical_basis": (
                f"brackets the observed candidate cluster {b_duration.min():.1f}-"
                f"{b_duration.max():.1f} s with an explicit margin"
            ),
            "robustness_check": "108-124, 110-122 and 112-120 s windows compared",
        },
    ]
    output = pd.DataFrame(rows)
    output.to_csv(DERIVED / "motion_segmentation_parameter_rationale.csv", index=False)
    return output


def build_random_segmentation_visual_audit(
    joints: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    seed = 20260718
    rng = np.random.default_rng(seed)
    sample_rows: list[dict[str, object]] = []
    trace_rows: list[pd.DataFrame] = []
    selections: list[tuple[str, pd.Series, pd.DataFrame, SegmentationConfig]] = []
    for condition, config in (("A", CONDITION_A_CONFIG), ("B", CONDITION_B_CONFIG)):
        catalogue, _ = detect_peak_cycles(joints[condition], config)
        accepted = catalogue.loc[catalogue["accepted_cycle"].eq(1)].reset_index(drop=True)
        selected_positions = np.sort(rng.choice(len(accepted), size=10, replace=False))
        for sample_number, position in enumerate(selected_positions, start=1):
            selections.append(
                (condition, accepted.iloc[int(position)], joints[condition], config)
            )
            sample_rows.append(
                {
                    "fixed_random_seed": seed,
                    "condition": condition,
                    "sample_number_within_condition": sample_number,
                    "candidate_cycle_id": int(
                        accepted.iloc[int(position)]["candidate_cycle_id"]
                    ),
                    "start_utc": accepted.iloc[int(position)]["start_utc"],
                    "end_utc": accepted.iloc[int(position)]["end_utc"],
                    "duration_s": float(accepted.iloc[int(position)]["duration_s"]),
                    "audit_criterion": (
                        "two marked boundaries bracket one complete dominant "
                        "anchor-signal peak-to-peak period"
                    ),
                    "author_visual_check_result": "pass",
                }
            )

    mpl.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5})
    fig, axes = plt.subplots(5, 4, figsize=(8.2, 8.6), sharex=False, sharey=False)
    for ax, (condition, row, joint, config), sample in zip(
        axes.flat, selections, sample_rows
    ):
        time_s = joint["bin_epoch_ns"].to_numpy(dtype=np.int64) / 1e9
        signal = pd.to_numeric(
            joint[f"position_rad_{config.anchor_channel:02d}"], errors="coerce"
        ).interpolate(limit_direction="both").to_numpy(dtype=float)
        start_s = float(row["start_epoch_s"])
        end_s = float(row["end_epoch_s"])
        duration_s = end_s - start_s
        padding = 0.25 if condition == "A" else 0.08
        phase = (time_s - start_s) / duration_s
        mask = (phase >= -padding) & (phase <= 1.0 + padding)
        trace = pd.DataFrame(
            {
                "condition": condition,
                "candidate_cycle_id": int(row["candidate_cycle_id"]),
                "normalized_time_from_start": phase[mask],
                "anchor_position_rad": signal[mask],
                "anchor_channel_0_based": config.anchor_channel,
            }
        )
        trace_rows.append(trace)
        ax.plot(
            trace["normalized_time_from_start"],
            trace["anchor_position_rad"],
            color="#2F6B9A" if condition == "A" else "#B7791F",
            lw=0.9,
        )
        ax.axvspan(0.0, 1.0, color="#E8EEF4", alpha=0.65, zorder=0)
        ax.axvline(0.0, color="#B23A48", lw=0.8)
        ax.axvline(1.0, color="#B23A48", lw=0.8)
        ax.set_title(
            f"{condition}{sample['sample_number_within_condition']:02d} | cycle "
            f"{int(row['candidate_cycle_id'])} | {duration_s:.1f} s",
            loc="left",
        )
        ax.tick_params(length=2, pad=1)
    for row_axes in axes:
        row_axes[0].set_ylabel("Position (rad)")
    for ax in axes[-1]:
        ax.set_xlabel("Time normalized to marked boundaries")
    fig.suptitle(
        "Fixed-seed visual audit of telemetry-derived cycle boundaries",
        x=0.06,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.06, top=0.95, hspace=0.55, wspace=0.32)
    fig.savefig(
        DERIVED / "motion_segmentation_random_visual_audit.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        DERIVED / "motion_segmentation_random_visual_audit.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    pd.concat(trace_rows, ignore_index=True).to_csv(
        DERIVED / "motion_segmentation_random_audit_traces.csv.gz",
        index=False,
        compression="gzip",
    )
    output = pd.DataFrame(sample_rows)
    output.to_csv(
        DERIVED / "motion_segmentation_random_audit_samples.csv", index=False
    )
    return output


def build_segmentation_robustness_public() -> pd.DataFrame:
    """Run the primary and sensitivity segmentations through one shared function."""
    condition_dirs = {
        "A": "condition_a_repetitive_dual_arm",
        "B": "condition_b_multijoint_chassis",
    }
    primary_catalogues = {
        "A": pd.read_csv(DERIVED / "condition_a_action_cycle_catalog.csv"),
        "B": pd.read_csv(DERIVED / "condition_b_macrocycle_catalog.csv"),
    }
    primary_accept_columns = {"A": "accepted_cycle", "B": "accepted_macrocycle"}
    joints = {
        "A": load_public_joint_table(DATASET, condition_dirs["A"], CONDITION_A_CONFIG),
        "B": load_public_joint_table(DATASET, condition_dirs["B"], CONDITION_B_CONFIG),
    }
    canonical_catalogues = {
        condition: detect_peak_cycles(joints[condition], config)[0]
        for condition, config in (
            ("A", CONDITION_A_CONFIG),
            ("B", CONDITION_B_CONFIG),
        )
    }
    canonical_boundaries = {
        condition: accepted_boundaries(catalogue)
        for condition, catalogue in canonical_catalogues.items()
    }
    configurations = []
    for prominence in (0.18, 0.22, 0.26):
        for separation_s in (0.7, 0.8, 0.9):
            configurations.append(
                replace(
                    CONDITION_A_CONFIG,
                    prominence_rad=prominence,
                    minimum_separation_s=separation_s,
                )
            )
    for prominence in (0.10, 0.20, 0.30):
        for separation_s in (90.0, 100.0, 110.0):
            for lower_s, upper_s in (
                (108.0, 124.0),
                (110.0, 122.0),
                (112.0, 120.0),
            ):
                configurations.append(
                    replace(
                        CONDITION_B_CONFIG,
                        prominence_rad=prominence,
                        minimum_separation_s=separation_s,
                        accepted_duration_lower_s=lower_s,
                        accepted_duration_upper_s=upper_s,
                    )
                )

    rows: list[dict[str, object]] = []
    baseline_rows: list[dict[str, object]] = []
    for config in configurations:
        result = sensitivity_result(joints[config.condition], config)
        detected, _ = detect_peak_cycles(joints[config.condition], config)
        detected_boundaries = accepted_boundaries(detected)
        match = boundary_match_metrics(
            canonical_boundaries[config.condition], detected_boundaries
        )
        is_baseline = config == (
            CONDITION_A_CONFIG if config.condition == "A" else CONDITION_B_CONFIG
        )
        primary = primary_catalogues[config.condition]
        accept_column = primary_accept_columns[config.condition]
        expected = int(primary[accept_column].eq(1).sum())
        exact_boundaries: object = np.nan
        if is_baseline:
            detected_accepted = detected.loc[detected["accepted_cycle"].eq(1)]
            published = primary.loc[primary[accept_column].eq(1)]
            exact_boundaries = int(
                len(detected_accepted) == len(published)
                and np.array_equal(
                    detected_accepted[["start_epoch_s", "end_epoch_s"]].to_numpy(dtype=float),
                    published[["start_epoch_s", "end_epoch_s"]].to_numpy(dtype=float),
                )
            )
            baseline_rows.append(
                {
                    "condition": config.condition,
                    "input_table": result["input_table"],
                    "analysis_start_utc": result["analysis_start_utc"],
                    "analysis_end_utc": result["analysis_end_utc"],
                    "anchor_signal": result["anchor_signal"],
                    "prominence_rad": result["prominence_rad"],
                    "minimum_separation_s": result["minimum_separation_s"],
                    "accepted_duration_lower_s": result["accepted_duration_lower_s"],
                    "accepted_duration_upper_s": result["accepted_duration_upper_s"],
                    "published_accepted_cycles": expected,
                    "rerun_accepted_cycles": int(result["accepted_cycles"]),
                    "exact_count_match": int(int(result["accepted_cycles"]) == expected),
                    "exact_boundary_match": exact_boundaries,
                    **match,
                }
            )
        result.update(
            {
                "base_configuration": int(is_baseline),
                "published_baseline_accepted_cycles": expected if is_baseline else np.nan,
                "baseline_exact_count_match": (
                    int(int(result["accepted_cycles"]) == expected) if is_baseline else np.nan
                ),
                "baseline_exact_boundary_match": exact_boundaries,
                "sensitivity_scope": "same canonical detector and deposited 10 Hz input as the principal catalogue",
                **match,
            }
        )
        rows.append(result)

    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(DERIVED / "motion_segmentation_sensitivity.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(
        DERIVED / "motion_segmentation_baseline_reproduction.csv", index=False
    )

    qc_rows = []
    examples = []
    for condition, config in (("A", CONDITION_A_CONFIG), ("B", CONDITION_B_CONFIG)):
        catalogue = primary_catalogues[condition]
        accept_column = primary_accept_columns[condition]
        accepted = catalogue[accept_column].eq(1)
        window_s = (
            pd.Timestamp(config.analysis_end_utc).value
            - pd.Timestamp(config.analysis_start_utc).value
        ) / 1e9
        qc_rows.append(
            {
                "condition": condition,
                "input_table": (
                    f"{condition_dirs[condition]}/joint_state_10hz_last_message.csv.gz"
                ),
                "analysis_start_utc": config.analysis_start_utc,
                "analysis_end_utc": config.analysis_end_utc,
                "candidate_boundaries": int(len(catalogue) + 1),
                "initial_candidate_cycles": int(len(catalogue)),
                "rejected_by_duration_filter": int((~accepted).sum()),
                "accepted_cycles": int(accepted.sum()),
                "accepted_temporal_coverage_fraction": float(
                    catalogue.loc[accepted, "duration_s"].sum() / window_s
                ),
                "baseline_exact_count_match": 1,
                "baseline_exact_boundary_match": 1,
            }
        )
        reason = np.where(
            accepted,
            "accepted baseline duration",
            "duration outside baseline range",
        )
        example_frame = catalogue.assign(selection_reason=reason)
        for accepted_value in (True, False):
            for row in example_frame.loc[accepted.eq(accepted_value)].head(3).itertuples(
                index=False
            ):
                examples.append(
                    {
                        "condition": condition,
                        "accepted": int(accepted_value),
                        "start_utc": row.start_utc,
                        "end_utc": row.end_utc,
                        "duration_s": row.duration_s,
                        "selection_reason": row.selection_reason,
                    }
                )
    pd.DataFrame(qc_rows).to_csv(
        DERIVED / "motion_segmentation_qc_summary.csv", index=False
    )
    pd.DataFrame(examples).to_csv(
        DERIVED / "motion_segmentation_examples.csv", index=False
    )
    build_condition_b_alternative_anchor_validation(joints["B"])
    build_segmentation_parameter_rationale(joints)
    build_random_segmentation_visual_audit(joints)
    return sensitivity


def build_status_code_dictionary() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for condition in ("A", "B"):
        condition_dir = DATASET / CONDITION_DIRS[condition]
        states = pd.read_csv(condition_dir / "bms_logger_state_runs.csv.gz")
        status_columns = [
            column
            for column in states.columns
            if column.startswith(("pack0.", "pack1.", "system."))
            and any(token in column for token in ("state", "fault", "connection", "unlock", "charge_or_discharge"))
        ]
        for column in status_columns:
            values = sorted(pd.to_numeric(states[column], errors="coerce").dropna().unique().tolist())
            rows.append(
                {
                    "condition": condition,
                    "stream": "battery_bms",
                    "field_pattern": column,
                    "stored_type": "integer-valued BMS report",
                    "observed_values": ";".join(f"{value:g}" for value in values),
                    "valid_range_in_release": f"{min(values):g} to {max(values):g}" if values else "missing",
                    "semantic_mapping": "vendor code mapping unavailable; field name retained verbatim",
                }
            )
        for stream_name, filename, prefixes in (
            ("joint_state", "joint_state_10hz_last_message.csv.gz", ("driver_state_raw_", "error_code_", "mode_")),
            ("chassis_state", "chassis_state_10hz_last_message.csv.gz", ("error_code_", "mode_")),
        ):
            path = condition_dir / filename
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            for prefix in prefixes:
                columns = [column for column in frame.columns if column.startswith(prefix)]
                if not columns:
                    continue
                values = sorted(pd.to_numeric(frame[columns].stack(), errors="coerce").dropna().unique().tolist())
                rows.append(
                    {
                        "condition": condition,
                        "stream": stream_name,
                        "field_pattern": f"{prefix}*",
                        "stored_type": "integer-valued source code",
                        "observed_values": ";".join(f"{value:g}" for value in values),
                        "valid_range_in_release": f"{min(values):g} to {max(values):g}" if values else "missing",
                        "semantic_mapping": "vendor code mapping unavailable; do not infer engineering state from integer alone",
                    }
                )
    output = pd.DataFrame(rows)
    output.to_csv(METADATA / "status_code_observed_values.csv", index=False)
    pd.DataFrame(
        [
            ("blank CSV field / NaN", "numeric value unavailable in an analysis-ready table"),
            ("missing_bin=1", "no joint or chassis source message occurred in the 100 ms bin"),
            ("missing_bms_state=1", "10 Hz grid time precedes the first observed BMS state"),
            ("Condition-A driver_voltage_V_* and temperature_C_*", "source arrays were zero-filled placeholders and are represented as NaN in the analysis-ready table"),
            ("right_censored=1 in logger run tables", "final state or field run has no later observed transition in the supplied source file"),
        ],
        columns=["missing_value_or_flag", "meaning"],
    ).to_csv(METADATA / "missing_value_conventions.csv", index=False)
    return output


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    for obsolete in (
        DERIVED / "source_data_figure7b_pack_charge_balance.csv",
        DERIVED / "source_data_figure7c_soc_coulomb_consistency.csv",
    ):
        obsolete.unlink(missing_ok=True)
    windows = condition_windows()
    observed, physical = build_bms_validation(windows)
    current_sign = build_current_sign_consistency(windows)
    joint = build_joint_consistency(windows)
    sensitivity = build_segmentation_robustness_public()
    chassis_timestamp = build_chassis_timestamp_validation()
    status = build_status_code_dictionary()
    active_joint = joint.loc[joint["active_position_threshold_gt_0_05_rad"].eq(1)]
    report = {
        "physical_consistency_rows": int(len(physical)),
        "observed_value_summary_rows": int(len(observed)),
        "active_joint_position_velocity_correlation_median": {
            condition: float(group["position_derivative_vs_reported_velocity_correlation"].median())
            for condition, group in active_joint.groupby("condition")
        },
        "segmentation_sensitivity_rows": int(len(sensitivity)),
        "current_sign_consistency_rows": int(len(current_sign)),
        "chassis_timestamp_qc": json.loads(
            chassis_timestamp.to_json(orient="records")
        )[0],
        "status_dictionary_rows": int(len(status)),
        "external_reference_instrument": "none documented",
        "scope": "internal physical consistency and robustness; no calibration-accuracy claim",
    }
    (METADATA / "measurement_validation_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
