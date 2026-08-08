#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Validate the public robot-battery dataset and derived current profiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_FILES = (
    "condition_a_repetitive_dual_arm/battery_bms_10hz_zoh.csv.gz",
    "condition_a_repetitive_dual_arm/joint_state_10hz_last_message.csv.gz",
    "condition_a_repetitive_dual_arm/bms_logger_state_runs.csv.gz",
    "condition_a_repetitive_dual_arm/bms_10hz_state_runs.csv.gz",
    "condition_a_repetitive_dual_arm/bms_logger_change_points.csv.gz",
    "condition_a_repetitive_dual_arm/bms_logger_event_summary.json",
    "condition_b_multijoint_chassis/battery_bms_10hz_zoh.csv.gz",
    "condition_b_multijoint_chassis/joint_state_10hz_last_message.csv.gz",
    "condition_b_multijoint_chassis/chassis_state_10hz_last_message.csv.gz",
    "condition_b_multijoint_chassis/bms_logger_state_runs.csv.gz",
    "condition_b_multijoint_chassis/bms_10hz_state_runs.csv.gz",
    "condition_b_multijoint_chassis/bms_logger_change_points.csv.gz",
    "condition_b_multijoint_chassis/bms_logger_event_summary.json",
    "derived/condition_a_dual_arm_motion_cycle_curve.csv",
    "derived/condition_a_dual_arm_motion_cycle_repeatability.csv",
    "derived/condition_a_joint_cycle_ranges.csv",
    "derived/condition_a_repetition_summary.json",
    "derived/condition_a_action_cycle_catalog.csv",
    "derived/condition_b_macrocycle_catalog.csv",
    "derived/condition_b_macrocycle_phase_curve.csv",
    "derived/condition_b_repetition_summary.json",
    "derived/physical_consistency_summary.csv",
    "derived/joint_position_velocity_consistency.csv",
    "derived/joint_velocity_scale_discrepancies.csv",
    "derived/source_data_figure7ef_position_velocity_consistency.csv",
    "derived/motion_segmentation_qc_summary.csv",
    "derived/motion_segmentation_baseline_reproduction.csv",
    "derived/motion_segmentation_sensitivity.csv",
    "derived/motion_segmentation_parameter_rationale.csv",
    "derived/motion_segmentation_random_audit_samples.csv",
    "derived/motion_segmentation_random_audit_traces.csv.gz",
    "derived/motion_segmentation_random_visual_audit.pdf",
    "derived/condition_b_alternative_anchor_validation.csv",
    "derived/condition_b_preboundary_interval_audit.csv",
    "derived/current_sign_consistency.csv",
    "derived/chassis_timestamp_qc_summary.csv",
    "derived/chassis_timestamp_alternative_rule_comparison.csv",
    "derived/chassis_duplicate_timestamp_audit.csv.gz",
    "derived/source_data_figure2_condition_a_joint_native.csv.gz",
    "derived/source_data_figure2_condition_b_joint_native.csv.gz",
    "derived/source_data_figure2_condition_b_chassis_native.csv.gz",
    "derived/source_data_figure2_current_60s_summary.csv",
    "derived/bms_voltage_600s_summary.csv",
    "derived/bms_voltage_reporting_grid.csv.gz",
    "derived/bms_current_transition_intervals.csv.gz",
    "derived/bms_state_run_counts.csv",
    "derived/bms_voltage_step_example.csv.gz",
    "derived/pack_charge_balance_summary.csv",
    "derived/soc_coulomb_consistency_endpoint_summary.csv",
    "derived/source_data_figure5a_representative_trace.csv.gz",
    "derived/source_data_figure7a_voltage_difference.csv.gz",
    "derived/soc_coulomb_consistency_timeseries_60s.csv.gz",
    "battery_test_profiles/RBDC-A20_current_10hz.csv.gz",
    "battery_test_profiles/RBDC-MC10_current_10hz.csv.gz",
    "battery_test_profiles/RBDC_seed_selection_candidates.csv",
    "battery_test_profiles/RBDC_selection_sensitivity.csv",
    "battery_test_profiles/RBDC_profile_representativeness.csv",
    "metadata/data_dictionary.csv",
    "metadata/tabular_field_dictionary.csv",
    "metadata/figure_source_data_index.csv",
    "metadata/acquisition_system_metadata.csv",
    "metadata/bms_observed_value_summary.csv",
    "metadata/status_code_observed_values.csv",
    "metadata/processing_revision_history.csv",
    "metadata/native_motor_stream_summary.csv",
    "metadata/native_motor_channel_transition_summary.csv",
    "metadata/native_to_10hz_information_retention.csv",
    "metadata/native_motor_field_dictionary.csv",
    "LICENSE_DATA_CC_BY_4.0.txt",
    "LICENSE_CODE_MIT.txt",
    "LICENSE_SCOPE.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def on_grid(values: pd.Series, scale: float, tolerance: float = 1e-5) -> bool:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    return bool(np.all(np.abs(array * scale - np.rint(array * scale)) <= tolerance))


def validate_bms(root: Path, relative_dir: str) -> dict[str, object]:
    path = root / relative_dir / "battery_bms_10hz_zoh.csv.gz"
    bms = pd.read_csv(path)
    time = bms["bin_epoch_ns"].to_numpy(dtype=np.int64)
    spacing = np.diff(time)
    current_columns = (
        "pack0.battery_bms_output_current",
        "pack1.battery_bms_output_current",
    )
    voltage_columns = (
        "pack0.battery_bms_output_voltage",
        "pack1.battery_bms_output_voltage",
    )
    return {
        "rows": int(len(bms)),
        "strict_10hz_grid": bool(len(spacing) == 0 or np.all(spacing == 100_000_000)),
        "current_on_0.1_A_grid": all(on_grid(bms[column], 10.0) for column in current_columns),
        "voltage_on_0.5_V_grid": all(on_grid(bms[column], 2.0) for column in voltage_columns),
    }


def validate_logger_events(root: Path, relative_dir: str) -> dict[str, object]:
    condition_dir = root / relative_dir
    summary = json.loads(
        (condition_dir / "bms_logger_event_summary.json").read_text(encoding="utf-8")
    )
    runs = pd.read_csv(condition_dir / "bms_logger_state_runs.csv.gz")
    bms = pd.read_csv(condition_dir / "battery_bms_10hz_zoh.csv.gz")
    valid = bms.loc[bms["missing_bms_state"].eq(0)].copy()
    starts = runs["start_epoch_ns"].to_numpy(dtype=np.int64)
    grid = valid["bin_epoch_ns"].to_numpy(dtype=np.int64)
    indices = np.searchsorted(starts, grid, side="right") - 1
    fields = (
        "pack0.battery_bms_output_current",
        "pack1.battery_bms_output_current",
        "pack0.battery_bms_output_voltage",
        "pack1.battery_bms_output_voltage",
        "pack0.battery_bms_soc",
        "pack1.battery_bms_soc",
        "pack0.battery_bms_temperature",
        "pack1.battery_bms_temperature",
    )
    maximum_mismatch = 0.0
    for field in fields:
        expanded_values = runs[field].to_numpy(dtype=float)[indices]
        maximum_mismatch = max(
            maximum_mismatch,
            float(np.nanmax(np.abs(expanded_values - valid[field].to_numpy(dtype=float)))),
        )
    return {
        "raw_logger_records": int(summary["raw_records"]),
        "state_runs": int(len(runs)),
        "state_run_count_matches_summary": int(len(runs)) == int(summary["state_runs"]),
        "message_count_sum": int(runs["raw_message_count"].sum()),
        "message_count_preserved": int(runs["raw_message_count"].sum()) == int(summary["raw_records"]),
        "nonpositive_host_message_intervals": int(summary["nonpositive_message_intervals"]),
        "maximum_10hz_run_expansion_mismatch": maximum_mismatch,
        "timestamp_scope_is_host_first_observation": "first observation" in str(summary["timestamp_scope"]).lower(),
    }


def validate_analysis_missingness(root: Path) -> dict[str, object]:
    joint_a = pd.read_csv(
        root / "condition_a_repetitive_dual_arm" / "joint_state_10hz_last_message.csv.gz",
        usecols=lambda column: column.startswith(("temperature_C_", "driver_voltage_V_")),
    )
    unavailable_columns = list(joint_a.columns)
    return {
        "condition_a_unavailable_driver_temperature_columns": len(unavailable_columns),
        "condition_a_unavailable_fields_all_nan": bool(joint_a[unavailable_columns].isna().all().all()),
    }


def validate_motor_figure_sources(root: Path) -> dict[str, object]:
    derived = root / "derived"
    timing = pd.read_csv(root / "metadata" / "native_motor_stream_summary.csv")
    retention = pd.read_csv(
        root / "metadata" / "native_to_10hz_information_retention.csv"
    )
    expected_streams = {
        "condition_a_joint",
        "condition_b_joint",
        "condition_b_chassis",
    }

    windows = {
        "condition_a_joint": (
            pd.read_csv(derived / "source_data_figure2_condition_a_joint_native.csv.gz"),
            0.01,
            1_200,
        ),
        "condition_b_joint": (
            pd.read_csv(derived / "source_data_figure2_condition_b_joint_native.csv.gz"),
            0.01,
            2_000,
        ),
        "condition_b_chassis": (
            pd.read_csv(derived / "source_data_figure2_condition_b_chassis_native.csv.gz"),
            0.005,
            4_000,
        ),
    }
    window_checks = {}
    for name, (table, expected_interval_s, expected_rows) in windows.items():
        elapsed = table["elapsed_s"].to_numpy(dtype=float)
        window_checks[name] = {
            "expected_row_count": len(table) == expected_rows,
            "time_order_valid": bool(np.all(np.diff(elapsed) >= 0)),
            "median_interval_matches_source_cadence": bool(
                np.isclose(np.median(np.diff(elapsed)), expected_interval_s, atol=2e-5)
            ),
            "no_interpolated_marker_column": not any(
                "interpol" in column.lower() for column in table.columns
            ),
        }

    current_summary = pd.read_csv(
        derived / "source_data_figure2_current_60s_summary.csv"
    )
    summary_checks = {}
    for condition, expected_rows in (("A", 260), ("B", 258)):
        subset = current_summary.loc[
            current_summary["condition"].eq(condition)
        ].sort_values("block_index")
        summary_checks[f"condition_{condition.lower()}"] = {
            "scope_is_clean_analysis_window": bool(
                subset["scope"].eq("clean_analysis_window").all()
            ),
            "expected_block_count": len(subset) == expected_rows,
            "covers_more_than_four_hours": float(subset["elapsed_h"].max()) > 4.0,
            "block_indices_are_consecutive": bool(
                np.array_equal(
                    subset["block_index"].to_numpy(dtype=int),
                    np.arange(len(subset)),
                )
            ),
            "median_within_p10_p90": bool(
                subset["total_median_A"].between(
                    subset["total_p10_A"], subset["total_p90_A"]
                ).all()
            ),
            "full_blocks_represent_600_rows": bool(
                subset.iloc[:-1]["represented_rows_10hz"].eq(600).all()
            ),
        }
    return {
        "full_record_metadata": {
            "all_three_streams_present": set(timing["stream_id"]) == expected_streams,
            "all_retention_rows_present": set(retention["stream_id"]) == expected_streams,
            "joint_rates_near_100_hz": bool(
                timing.loc[timing["stream_id"].str.endswith("joint"), "mean_controller_message_rate_hz"].between(99.8, 100.2).all()
            ),
            "chassis_rate_near_200_hz": bool(
                timing.loc[timing["stream_id"].eq("condition_b_chassis"), "mean_controller_message_rate_hz"].between(199.8, 200.2).all()
            ),
        },
        "deterministic_windows": window_checks,
        "clean_analysis_window_current_summary": summary_checks,
    }


def validate_display_and_persistence(root: Path) -> dict[str, object]:
    summary = pd.read_csv(
        root / "derived" / "bms_voltage_600s_summary.csv"
    )
    voltage_checks = {}
    for condition in ("A", "B"):
        blocks = summary.loc[summary["condition"].eq(condition)]
        voltage_checks[f"condition_{condition.lower()}"] = {
            "scope_is_clean_analysis_window": bool(
                blocks["scope"].eq("clean_analysis_window").all()
            ),
            "pack_medians_within_observed_ranges": bool(
                blocks["pack0_median_V"].between(
                    blocks["pack0_min_V"], blocks["pack0_max_V"]
                ).all()
                and blocks["pack1_median_V"].between(
                    blocks["pack1_min_V"], blocks["pack1_max_V"]
                ).all()
            ),
            "combined_range_contains_both_pack_ranges": bool(
                (blocks["all_pack_min_V"] <= blocks[["pack0_min_V", "pack1_min_V"]].min(axis=1)).all()
                and (blocks["all_pack_max_V"] >= blocks[["pack0_max_V", "pack1_max_V"]].max(axis=1)).all()
            ),
            "summary_window_is_600_s": bool(blocks["summary_window_s"].eq(600).all()),
            "smooth_or_monotone_voltage_column_absent": not any(
                token in column.lower()
                for column in summary.columns.tolist()
                for token in ("smooth", "monotone", "interpol")
            ),
        }

    occupancy = pd.read_csv(
        root / "derived" / "bms_voltage_reporting_grid.csv.gz"
    )
    counts = pd.read_csv(
        root / "derived" / "bms_state_run_counts.csv"
    )
    condition_summary = pd.read_csv(
        root / "metadata" / "condition_summary_10hz.csv"
    ).set_index("condition_id")
    condition_dirs = {
        "A": "condition_a_repetitive_dual_arm",
        "B": "condition_b_multijoint_chassis",
    }
    count_checks: dict[str, dict[str, bool]] = {}
    for condition, condition_dir in condition_dirs.items():
        start_ns = int(
            pd.Timestamp(condition_summary.loc[condition, "clean_start_utc"]).value
        )
        end_ns = int(
            pd.Timestamp(condition_summary.loc[condition, "clean_end_utc"]).value
        )
        bms_counts = pd.read_csv(
            root / condition_dir / "battery_bms_10hz_zoh.csv.gz",
            usecols=["bin_epoch_ns", "missing_bms_state"],
        )
        runs = pd.read_csv(
            root / condition_dir / "bms_logger_state_runs.csv.gz",
            usecols=["start_epoch_ns", "last_observed_epoch_ns"],
        )
        expected_rows = int(
            (
                bms_counts["missing_bms_state"].eq(0)
                & bms_counts["bin_epoch_ns"].between(start_ns, end_ns)
            ).sum()
        )
        expected_runs = int(
            (
                runs["last_observed_epoch_ns"].ge(start_ns)
                & runs["start_epoch_ns"].le(end_ns)
            ).sum()
        )
        row = counts.loc[counts["condition"].eq(f"Condition {condition}")].iloc[0]
        count_checks[f"condition_{condition.lower()}"] = {
            "clean_interval_row_numerator_matches": int(
                row["clean_interval_10hz_rows"]
            )
            == expected_rows,
            "clean_interval_run_denominator_matches": int(
                row["clean_interval_source_state_runs"]
            )
            == expected_runs,
            "reported_ratio_matches_numerator_over_denominator": bool(
                np.isclose(
                    float(row["row_to_state_run_ratio"]),
                    expected_rows / expected_runs,
                    atol=1e-12,
                )
            ),
            "scope_explicitly_names_clean_interval": "clean analysis interval"
            in str(row["encoding_scope"]).lower(),
        }

    example = pd.read_csv(
        root / "derived" / "bms_voltage_step_example.csv.gz"
    )
    bms = pd.read_csv(
        root
        / "condition_a_repetitive_dual_arm"
        / "battery_bms_10hz_zoh.csv.gz",
        usecols=[
            "bin_epoch_ns",
            "missing_bms_state",
            "pack0.battery_bms_output_voltage",
            "pack1.battery_bms_output_voltage",
        ],
    )
    start_ns = int(pd.Timestamp("2026-06-03T02:51:23.200Z").value)
    direct = bms.loc[
        bms["missing_bms_state"].eq(0)
        & bms["bin_epoch_ns"].between(
            start_ns, start_ns + 600_000_000_000
        )
    ]
    trace = pd.read_csv(
        root / "derived" / "source_data_figure5a_representative_trace.csv.gz"
    )
    catalogue = pd.read_csv(root / "derived" / "condition_b_macrocycle_catalog.csv")
    accepted = (
        catalogue.loc[catalogue["accepted_macrocycle"].eq(1)]
        .sort_values("accepted_cycle_sequence_id")
        .reset_index(drop=True)
    )
    repetition_summary = json.loads(
        (root / "derived" / "condition_b_repetition_summary.json").read_text(
            encoding="utf-8"
        )
    )
    analysis_start_ns = pd.Timestamp(
        repetition_summary["clean_record_start_utc"]
    ).value
    analysis_end_ns = pd.Timestamp(
        repetition_summary["clean_record_end_utc"]
    ).value
    analysis_midpoint_s = ((analysis_start_ns + analysis_end_ns) // 2) / 1e9
    candidates = []
    for start_index in range(len(accepted) - 2):
        midpoint_s = 0.5 * (
            float(accepted.loc[start_index, "start_epoch_s"])
            + float(accepted.loc[start_index + 2, "end_epoch_s"])
        )
        candidates.append(
            (
                abs(midpoint_s - analysis_midpoint_s),
                int(accepted.loc[start_index, "accepted_cycle_sequence_id"]),
                start_index,
            )
        )
    _, _, selected_start = min(candidates)
    expected_triplet = accepted.iloc[selected_start : selected_start + 3]
    expected_boundaries_s = np.r_[
        expected_triplet["start_epoch_s"].to_numpy(dtype=float),
        float(expected_triplet["end_epoch_s"].iloc[-1]),
    ]
    observed_boundaries_s = (
        pd.to_datetime(
            trace.loc[trace["detected_boundary"].eq(1), "timestamp_utc"], utc=True
        ).astype("int64")
        / 1e9
    ).to_numpy(dtype=float)
    catalogue_duration_s = float(accepted["duration_s"].sum())
    expected_clean_duration_s = (analysis_end_ns - analysis_start_ns) / 1e9
    expected_coverage_pct = (
        100.0 * catalogue_duration_s / expected_clean_duration_s
    )
    expected_before_s = (
        pd.Timestamp(accepted["start_utc"].iloc[0]).value - analysis_start_ns
    ) / 1e9
    expected_after_s = (
        analysis_end_ns - pd.Timestamp(accepted["end_utc"].iloc[-1]).value
    ) / 1e9
    return {
        "figure2_voltage": voltage_checks,
        "figure3a_percentage_labels": {
            "threshold_column_is_8_pct": bool(
                occupancy["percentage_label_threshold_pct"].eq(8.0).all()
            ),
            "display_flags_match_threshold": bool(
                occupancy["percentage_label_displayed"].eq(
                    occupancy["occupancy_pct"].ge(8.0).astype(int)
                ).all()
            ),
        },
        "figure3c_clean_interval_counts": count_checks,
        "figure3d_direct_voltage_steps": {
            "strict_10hz_example_grid": bool(
                np.allclose(np.diff(example["elapsed_s"]), 0.1, atol=1e-9)
            ),
            "raw_values_on_0_5V_grid": bool(
                on_grid(example["pack0_reported_voltage_V"], 2.0)
                and on_grid(example["pack1_reported_voltage_V"], 2.0)
            ),
            "direct_example_matches_deposited_rows": bool(
                len(example) == len(direct)
                and np.allclose(
                    example["pack0_reported_voltage_V"],
                    direct["pack0.battery_bms_output_voltage"],
                )
                and np.allclose(
                    example["pack1_reported_voltage_V"],
                    direct["pack1.battery_bms_output_voltage"],
                )
            ),
            "source_scope_states_no_reconstruction": bool(
                example["source_scope"].str.contains(
                    "clean analysis interval in the deposited 10 Hz BMS table"
                ).all()
            ),
            "selection_rule_is_first_600s_without_value_selection": bool(
                example["selection_rule"].str.contains(
                    "first 600 s beginning at the predefined clean-analysis start"
                ).all()
                and example["selection_rule"].str.contains(
                    "without reference to voltage values"
                ).all()
            ),
        },
        "figure5a_boundary_example": {
            "body_j2_anchor_is_in_source": "body_J2_position_rad"
            in trace.columns,
            "four_boundaries_are_displayed": int(trace["detected_boundary"].sum())
            == 4,
            "displayed_boundaries_match_selected_catalogue_rows": bool(
                len(observed_boundaries_s) == len(expected_boundaries_s)
                and np.allclose(
                    observed_boundaries_s, expected_boundaries_s, atol=0.051
                )
            ),
            "selected_triplet_is_deterministic_mid_record_choice": bool(
                int(trace["selected_first_macrocycle_sequence_id"].iloc[0])
                == int(expected_triplet["accepted_cycle_sequence_id"].iloc[0])
                and int(trace["selected_last_macrocycle_sequence_id"].iloc[0])
                == int(expected_triplet["accepted_cycle_sequence_id"].iloc[-1])
                and trace["selection_rule"].str.contains(
                    "closest to the predefined clean-record midpoint"
                ).all()
            ),
        },
        "condition_b_catalogue_coverage": {
            "summary_clean_duration_matches_clean_boundaries": bool(
                np.isclose(
                    float(repetition_summary["clean_analysis_duration_s"]),
                    expected_clean_duration_s,
                    atol=1e-9,
                )
            ),
            "summary_coverage_matches_catalogue": bool(
                np.isclose(
                    float(repetition_summary["catalogue_time_coverage_pct"]),
                    expected_coverage_pct,
                    atol=1e-9,
                )
            ),
            "coverage_is_between_zero_and_100_pct": bool(
                0.0 < expected_coverage_pct <= 100.0
            ),
            "leading_uncovered_duration_matches": bool(
                np.isclose(
                    float(
                        repetition_summary[
                            "uncatalogued_before_first_boundary_s"
                        ]
                    ),
                    expected_before_s,
                    atol=1e-9,
                )
            ),
            "trailing_uncovered_duration_matches": bool(
                np.isclose(
                    float(
                        repetition_summary[
                            "uncatalogued_after_last_boundary_s"
                        ]
                    ),
                    expected_after_s,
                    atol=1e-9,
                )
            ),
        },
    }


def validate_profile(root: Path, profile_code: str, summary: dict[str, object]) -> dict[str, object]:
    profile_dir = root / "battery_test_profiles"
    profile = pd.read_csv(profile_dir / f"{profile_code}_current_10hz.csv.gz")
    steps = pd.read_csv(profile_dir / f"{profile_code}_steps.csv")
    time = profile["profile_time_s"].to_numpy(dtype=float)
    spacing = np.diff(time)
    current_sum_error = np.abs(
        profile["pack0_current_A_step"].to_numpy(dtype=float)
        + profile["pack1_current_A_step"].to_numpy(dtype=float)
        - profile["total_current_A_step"].to_numpy(dtype=float)
    )
    duration_s = len(profile) * 0.1
    charge_ah = float(profile["total_current_A_step"].sum() * 0.1 / 3600.0)
    step_duration_s = float(steps["duration_s"].sum())
    cycler = pd.read_csv(profile_dir / f"{profile_code}_cycler_current_10hz.csv.gz")
    return {
        "rows": int(len(profile)),
        "strict_10hz_grid": bool(len(spacing) == 0 or np.allclose(spacing, 0.1, atol=1e-9)),
        "maximum_pack_sum_error_A": float(current_sum_error.max()),
        "duration_s": duration_s,
        "duration_matches_summary": bool(np.isclose(duration_s, float(summary["profile_duration_s"]), atol=0.11)),
        "step_duration_matches_profile": bool(np.isclose(step_duration_s, duration_s, atol=1e-6)),
        "charge_throughput_Ah": charge_ah,
        "charge_matches_summary": bool(np.isclose(charge_ah, float(summary["profile_charge_Ah"]), atol=1e-9)),
        "current_on_0.1_A_grid": on_grid(profile["total_current_A_step"], 10.0),
        "cycler_columns_are_current_only": list(cycler.columns) == ["time_s", "total_system_current_A"],
        "cycler_contains_no_voltage": not any("voltage" in column.lower() for column in cycler.columns),
        "physical_cycler_execution_not_overclaimed": str(summary.get("physical_cycler_execution_validation", "")).lower() == "not performed",
        "controller_polling_provenance_documented": "configured main-controller bms polling and recording cadence: 10 hz"
        in str(summary.get("acquisition_note", "")).lower(),
    }


def validate_derived_semantics(root: Path) -> dict[str, object]:
    curve = pd.read_csv(root / "derived" / "condition_a_dual_arm_motion_cycle_curve.csv", nrows=1)
    repeatability = pd.read_csv(
        root / "derived" / "condition_a_dual_arm_motion_cycle_repeatability.csv", nrows=1
    )
    catalogue = pd.read_csv(root / "derived" / "condition_a_action_cycle_catalog.csv", nrows=1)
    dictionary = pd.read_csv(root / "metadata" / "data_dictionary.csv")
    columns = set(curve.columns) | set(repeatability.columns) | set(catalogue.columns)
    forbidden = {
        "mean_power_W",
        "peak_power_W",
        "p95_power_W",
        "energy_Wh",
        "mean_joint_abs_motor_current_sum_A",
        "peak_joint_abs_motor_current_sum_A",
        "joint_abs_motor_current_sum_A_median",
        "joint_abs_motor_current_sum_A_p10",
        "joint_abs_motor_current_sum_A_p90",
        "mean_joint_abs_motor_current_A",
        "peak_joint_abs_motor_current_A",
        "motor_current_exposure_A_s",
    }
    required = {
        "mean_bms_field_product_power_W",
        "bms_field_product_energy_Wh",
        "joint_abs_motor_current_sum_raw_median",
        "mean_joint_abs_motor_current_raw",
        "motor_current_exposure_raw_s",
    }
    dictionary_patterns = set(dictionary["field_pattern"].astype(str))
    return {
        "forbidden_ambiguous_columns": sorted(columns & forbidden),
        "required_explicit_columns_present": sorted(required - columns) == [],
        "dictionary_marks_soc_as_bms_reported": "soc*_pct" in dictionary_patterns,
        "dictionary_marks_motor_current_as_raw": "*_motor_current*_raw*" in dictionary_patterns,
    }


def validate_acquisition_metadata(root: Path) -> dict[str, object]:
    metadata = pd.read_csv(root / "metadata" / "acquisition_system_metadata.csv").set_index(
        "metadata_field"
    )
    rate = float(metadata.loc["bms_controller_polling_rate_Hz", "value"])
    path_text = str(metadata.loc["bms_signal_path", "value"]).lower()
    grid = float(metadata.loc["public_analysis_grid_Hz", "value"])
    return {
        "bms_controller_polling_rate_Hz": rate,
        "public_analysis_grid_Hz": grid,
        "controller_side_bms_path_documented": "main controller" in path_text
        and "poll" in path_text and "record" in path_text,
        "ten_hz_polling_matches_public_grid": bool(
            np.isclose(rate, 10.0) and np.isclose(grid, 10.0)
        ),
    }


def validate_segmentation(root: Path) -> dict[str, object]:
    baseline = pd.read_csv(root / "derived" / "motion_segmentation_baseline_reproduction.csv")
    sensitivity = pd.read_csv(root / "derived" / "motion_segmentation_sensitivity.csv")
    qc = pd.read_csv(root / "derived" / "motion_segmentation_qc_summary.csv")
    catalogue_a = pd.read_csv(root / "derived" / "condition_a_action_cycle_catalog.csv")
    catalogue_b = pd.read_csv(root / "derived" / "condition_b_macrocycle_catalog.csv")
    alternative = pd.read_csv(
        root / "derived" / "condition_b_alternative_anchor_validation.csv"
    )
    audit = pd.read_csv(
        root / "derived" / "motion_segmentation_random_audit_samples.csv"
    )
    preboundary = pd.read_csv(
        root / "derived" / "condition_b_preboundary_interval_audit.csv"
    )
    repetition_b = json.loads(
        (root / "derived" / "condition_b_repetition_summary.json").read_text(
            encoding="utf-8"
        )
    )
    public_counts = {
        "A": int(catalogue_a["accepted_cycle"].sum()),
        "B": int(catalogue_b["accepted_macrocycle"].sum()),
    }
    conditions: dict[str, object] = {}
    for condition in ("A", "B"):
        base = baseline.loc[baseline["condition"].eq(condition)].iloc[0]
        rows = sensitivity.loc[sensitivity["condition"].eq(condition)]
        qc_row = qc.loc[qc["condition"].eq(condition)].iloc[0]
        expected = public_counts[condition]
        conditions[condition] = {
            "public_catalogue_accepted_cycles": expected,
            "baseline_published_cycles": int(base["published_accepted_cycles"]),
            "baseline_rerun_cycles": int(base["rerun_accepted_cycles"]),
            "exact_count_match": bool(base["exact_count_match"]),
            "exact_boundary_match": bool(base["exact_boundary_match"]),
            "qc_exact_count_match": bool(qc_row["baseline_exact_count_match"]),
            "qc_exact_boundary_match": bool(qc_row["baseline_exact_boundary_match"]),
            "sensitivity_rows": int(len(rows)),
            "sensitivity_min_accepted": int(rows["accepted_cycles"].min()),
            "sensitivity_max_accepted": int(rows["accepted_cycles"].max()),
            "all_counts_equal_public_catalogue": bool(
                int(base["published_accepted_cycles"]) == expected
                and int(base["rerun_accepted_cycles"]) == expected
                and rows["accepted_cycles"].eq(expected).all()
            ),
            "all_boundary_match_rates_100_pct": bool(
                np.isclose(rows["symmetric_boundary_match_rate_pct"], 100.0).all()
            ),
            "maximum_p95_boundary_offset_s": float(
                rows["p95_abs_boundary_offset_s"].max()
            ),
        }
    conditions["condition_b_alternative_anchors"] = {
        "anchor_rows": int(len(alternative)),
        "minimum_full_clean_period_count": int(
            alternative["accepted_telemetry_derived_periods"].min()
        ),
        "maximum_full_clean_period_count": int(
            alternative["accepted_telemetry_derived_periods"].max()
        ),
        "maximum_absolute_period_count_difference": int(
            alternative["period_count_difference_vs_primary"].abs().max()
        ),
        "all_aligned_series_pair_public_boundary_count": bool(
            alternative["paired_boundary_count"].eq(public_counts["B"]).all()
        ),
        "maximum_phase_adjusted_p95_offset_s": float(
            alternative["p95_abs_phase_adjusted_boundary_offset_s"].max()
        ),
        "minimum_phase_adjusted_match_within_1s_pct": float(
            alternative["phase_adjusted_boundaries_within_1s_pct"].min()
        ),
    }
    conditions["fixed_seed_visual_audit"] = {
        "sample_rows": int(len(audit)),
        "condition_a_samples": int(audit["condition"].eq("A").sum()),
        "condition_b_samples": int(audit["condition"].eq("B").sum()),
        "all_author_visual_checks_pass": bool(
            audit["author_visual_check_result"].eq("pass").all()
        ),
    }
    expected_preboundary_segments = {
        "clean_start_to_routine_entry_activity_split",
        "routine_entry_activity_split_to_first_boundary",
        "first_complete_peak_to_peak_period",
    }
    prefix_rows = preboundary.loc[
        preboundary["segment_id"].isin(
            {
                "clean_start_to_routine_entry_activity_split",
                "routine_entry_activity_split_to_first_boundary",
            }
        )
    ]
    conditions["condition_b_preboundary_audit"] = {
        "three_expected_segments_present": bool(
            len(preboundary) == 3
            and set(preboundary["segment_id"]) == expected_preboundary_segments
        ),
        "canonical_detector_uses_full_clean_window": bool(
            preboundary["canonical_detector_uses_full_clean_window"].eq(1).all()
            and int(repetition_b["canonical_detector_uses_full_clean_window"]) == 1
        ),
        "canonical_boundary_count_matches_public_catalogue": bool(
            preboundary["canonical_full_clean_candidate_boundaries"]
            .eq(public_counts["B"] + 1)
            .all()
            and int(repetition_b["canonical_detector_candidate_boundaries"])
            == public_counts["B"] + 1
        ),
        "routine_entry_split_not_detector_parameter": bool(
            preboundary["routine_entry_split_is_detector_parameter"].eq(0).all()
        ),
        "no_canonical_boundary_strictly_inside_prefix": bool(
            len(prefix_rows) == 2
            and prefix_rows["canonical_boundaries_strictly_inside"].eq(0).all()
        ),
        "prefix_duration_matches_catalogue_summary": bool(
            np.isclose(
                float(prefix_rows["duration_s"].sum()),
                float(repetition_b["uncatalogued_before_first_boundary_s"]),
                atol=1e-9,
            )
        ),
        "routine_entry_transition_duration_matches_summary": bool(
            np.isclose(
                float(
                    preboundary.loc[
                        preboundary["segment_id"].eq(
                            "routine_entry_activity_split_to_first_boundary"
                        ),
                        "duration_s",
                    ].iloc[0]
                ),
                float(repetition_b["routine_entry_transition_duration_s"]),
                atol=1e-9,
            )
        ),
        "initial_phase_has_limited_body_j2_excursion": bool(
            float(
                preboundary.loc[
                    preboundary["segment_id"].eq(
                        "clean_start_to_routine_entry_activity_split"
                    ),
                    "body_j2_range_rad",
                ].iloc[0]
            )
            <= 0.1001
        ),
    }
    return conditions


def validate_current_sign(root: Path) -> dict[str, object]:
    table = pd.read_csv(root / "derived" / "current_sign_consistency.csv")
    return {
        "rows": int(len(table)),
        "positive_current_fraction_min": float(
            table["positive_total_current_fraction"].min()
        ),
        "all_pack_soc_endpoints_decline": bool(
            (
                table["pack0_soc_end_pct"].lt(table["pack0_soc_start_pct"])
                & table["pack1_soc_end_pct"].lt(table["pack1_soc_start_pct"])
            ).all()
        ),
        "all_mean_voltage_endpoints_decline": bool(
            table["mean_pack_voltage_end_V"].lt(
                table["mean_pack_voltage_start_V"]
            ).all()
        ),
        "no_charge_plug_input": bool(
            table["charge_plug_insert_state_observed"].astype(str).eq("0").all()
            and table["maximum_charge_plug_input_current"].eq(0).all()
            and table["maximum_charge_plug_input_voltage"].eq(0).all()
        ),
    }


def validate_tabular_field_dictionary(root: Path) -> dict[str, object]:
    dictionary = pd.read_csv(root / "metadata" / "tabular_field_dictionary.csv")
    required_columns = {
        "relative_file",
        "field_name",
        "stored_data_type",
        "unit",
        "description",
        "sign_or_code_convention",
        "source",
        "missing_value_convention",
        "is_derived",
    }
    core_files = (
        "condition_a_repetitive_dual_arm/battery_bms_10hz_zoh.csv.gz",
        "condition_a_repetitive_dual_arm/joint_state_10hz_last_message.csv.gz",
        "condition_b_multijoint_chassis/battery_bms_10hz_zoh.csv.gz",
        "condition_b_multijoint_chassis/joint_state_10hz_last_message.csv.gz",
        "condition_b_multijoint_chassis/chassis_state_10hz_last_message.csv.gz",
    )
    expected = {
        (relative, field)
        for relative in core_files
        for field in pd.read_csv(root / relative, nrows=0).columns
    }
    documented = set(
        zip(dictionary["relative_file"], dictionary["field_name"])
    )
    required_text = [
        "stored_data_type",
        "unit",
        "description",
        "sign_or_code_convention",
        "source",
        "missing_value_convention",
        "is_derived",
    ]
    unit_mismatches: list[str] = []
    for row in dictionary.itertuples(index=False):
        field = str(row.field_name).lower()
        unit = str(row.unit)
        expected_unit = None
        if field.endswith("_pct"):
            expected_unit = "%"
        elif field.endswith("_fraction") or field.endswith("_ratio"):
            expected_unit = "1"
        elif field.endswith("_ah_per_h"):
            expected_unit = "Ah h-1"
        elif field.endswith("_h"):
            expected_unit = "h"
        elif field.endswith("_ms"):
            expected_unit = "ms"
        elif field.endswith("_s") and "rad_s" not in field:
            expected_unit = "s"
        elif "motor_current_raw" in field or (
            "motor_current" in field and "_raw" in field
        ):
            expected_unit = "source-field raw unit"
        if expected_unit is not None and unit != expected_unit:
            unit_mismatches.append(
                f"{row.relative_file}:{row.field_name}={unit}, expected {expected_unit}"
            )

    return {
        "rows": int(len(dictionary)),
        "required_columns_present": required_columns.issubset(dictionary.columns),
        "core_field_pairs_expected": int(len(expected)),
        "core_field_pairs_missing": int(len(expected - documented)),
        "required_metadata_cells_nonblank": bool(
            dictionary[required_text].notna().all().all()
            and dictionary[required_text]
            .astype(str)
            .apply(lambda column: column.str.strip().ne("").all())
            .all()
        ),
        "rule_based_unit_mismatch_count": len(unit_mismatches),
        "rule_based_unit_mismatches": unit_mismatches,
    }


def validate_chassis_timestamps(root: Path) -> dict[str, object]:
    summary = pd.read_csv(root / "derived" / "chassis_timestamp_qc_summary.csv").iloc[0]
    alternative = pd.read_csv(
        root / "derived" / "chassis_timestamp_alternative_rule_comparison.csv"
    )
    chassis_path = (
        root
        / "condition_b_multijoint_chassis"
        / "chassis_state_10hz_last_message.csv.gz"
    )
    required_provenance = {
        "source_duplicate_timestamp_count_in_bin",
        "source_decreasing_timestamp_count_in_bin",
        "source_prevented_overwrite_count_in_bin",
        "timestamp_qc_flag",
    }
    header = set(pd.read_csv(chassis_path, nrows=0).columns)
    provenance = pd.read_csv(
        chassis_path,
        usecols=sorted(required_provenance),
    )
    return {
        "source_records": int(summary["source_records"]),
        "duplicate_source_timestamps": int(summary["duplicate_source_timestamps"]),
        "decreasing_source_timestamps": int(summary["decreasing_source_timestamps"]),
        "affected_100ms_bins": int(summary["affected_100ms_bins"]),
        "prevented_overwrites": int(summary["prevented_overwrites"]),
        "maximum_negative_timestamp_displacement_s": float(
            summary["maximum_negative_timestamp_displacement_s"]
        ),
        "provenance_columns_present": required_provenance.issubset(header),
        "per_bin_duplicate_count_matches_source_audit": int(
            provenance["source_duplicate_timestamp_count_in_bin"].sum()
        )
        == int(summary["duplicate_source_timestamps"]),
        "per_bin_decreasing_count_matches_source_audit": int(
            provenance["source_decreasing_timestamp_count_in_bin"].sum()
        )
        == int(summary["decreasing_source_timestamps"]),
        "alternative_rule_changes_public_bins": int(
            summary["public_bins_changed_by_first_vs_last_duplicate_rule"]
        ),
        "maximum_alternative_phase_difference_raw": float(
            alternative["maximum_abs_phase_median_difference_raw"].max()
        ),
    }


def validate_velocity_scale_discrepancies(root: Path) -> dict[str, object]:
    discrepancies = pd.read_csv(
        root / "derived" / "joint_velocity_scale_discrepancies.csv"
    )
    source = pd.read_csv(
        root / "derived" / "source_data_figure7ef_position_velocity_consistency.csv"
    )
    expected_positions = {8, 9, 15, 16}
    return {
        "discrepancy_rows": int(len(discrepancies)),
        "expected_condition_a_array_positions_present": set(
            discrepancies["array_position_0_based"].astype(int)
        )
        == expected_positions,
        "all_gains_between_2_and_2_1": bool(
            discrepancies["reported_velocity_per_position_derivative_gain"].between(
                2.0, 2.1
            ).all()
        ),
        "reuse_warning_present_for_every_row": bool(
            discrepancies["reuse_warning"].astype(str).str.len().gt(20).all()
        ),
        "figure7ef_channel_level_source_rows": int(len(source)),
        "figure7ef_source_not_empty": not source.empty,
    }


def validate_figure7_sources(root: Path) -> dict[str, object]:
    derived = root / "derived"
    voltage = pd.read_csv(
        derived / "source_data_figure7a_voltage_difference.csv.gz"
    )
    current = pd.read_csv(
        derived / "source_data_figure2_current_60s_summary.csv"
    )
    soc_time = pd.read_csv(
        derived / "soc_coulomb_consistency_timeseries_60s.csv.gz"
    )
    joint = pd.read_csv(
        derived / "source_data_figure7ef_position_velocity_consistency.csv"
    )
    soc_groups = list(
        soc_time.groupby(["condition", "pack_index_run_local"], sort=True)
    )
    return {
        "voltage_contains_both_conditions": set(voltage["condition"]) == {"A", "B"},
        "voltage_difference_on_0_5V_grid": on_grid(
            voltage["absolute_pack_voltage_difference_V"], 2.0
        ),
        "current_summary_contains_both_conditions": set(current["condition"]) == {"A", "B"},
        "current_pack_medians_are_finite": bool(
            np.isfinite(
                current[["pack0_median_A", "pack1_median_A"]].to_numpy(dtype=float)
            ).all()
        ),
        "four_soc_timeseries_present": len(soc_groups) == 4,
        "soc_timeseries_are_time_ordered": bool(
            all(
                np.all(np.diff(group["elapsed_h"].to_numpy(dtype=float)) >= 0)
                for _, group in soc_groups
            )
        ),
        "soc_timeseries_start_from_reported_initial_soc": bool(
            all(
                np.isclose(
                    float(group["bms_reported_soc_pct"].iloc[0]),
                    float(group["soc_from_integrated_current_nominal_17Ah_pct"].iloc[0]),
                )
                and np.isclose(
                    float(group["bms_reported_soc_pct"].iloc[0]),
                    float(group["soc_from_integrated_current_soh_adjusted_pct"].iloc[0]),
                )
                for _, group in soc_groups
            )
        ),
        "active_joint_counts_match_protocol_summary": bool(
            int(
                joint.loc[
                    joint["condition"].eq("A"),
                    "active_position_threshold_gt_0_05_rad",
                ].sum()
            )
            == 14
            and int(
                joint.loc[
                    joint["condition"].eq("B"),
                    "active_position_threshold_gt_0_05_rad",
                ].sum()
            )
            == 19
        ),
    }


def validate_manifest(root: Path) -> dict[str, object]:
    manifest_path = root / "metadata" / "file_manifest_sha256.csv"
    if not manifest_path.exists():
        return {"present": False, "rows": 0, "mismatches": ["manifest missing"]}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    mismatches = []
    for row in rows:
        path = root / row["relative_path"]
        if not path.is_file():
            mismatches.append(f"missing: {row['relative_path']}")
            continue
        if path.stat().st_size != int(row["bytes"]):
            mismatches.append(f"size: {row['relative_path']}")
            continue
        if sha256(path) != row["sha256"]:
            mismatches.append(f"sha256: {row['relative_path']}")
    return {"present": True, "rows": len(rows), "mismatches": mismatches}


def all_checks_pass(report: dict[str, object]) -> bool:
    if report["missing_required_files"]:
        return False
    for condition in report["bms"].values():
        if not all(
            condition[key]
            for key in ("strict_10hz_grid", "current_on_0.1_A_grid", "voltage_on_0.5_V_grid")
        ):
            return False
    for condition in report["logger_events"].values():
        if not all(
            condition[key]
            for key in (
                "state_run_count_matches_summary",
                "message_count_preserved",
                "timestamp_scope_is_host_first_observation",
            )
        ):
            return False
        if condition["nonpositive_host_message_intervals"] != 0:
            return False
        if condition["maximum_10hz_run_expansion_mismatch"] > 1e-12:
            return False
    if not report["analysis_missingness"]["condition_a_unavailable_fields_all_nan"]:
        return False
    motor_sources = report["motor_figure_sources"]
    if not all(motor_sources["full_record_metadata"].values()):
        return False
    if not all(
        all(item.values())
        for item in motor_sources["deterministic_windows"].values()
    ):
        return False
    if not all(
        all(item.values())
        for item in motor_sources["clean_analysis_window_current_summary"].values()
    ):
        return False
    for profile in report["profiles"].values():
        if not all(
            profile[key]
            for key in (
                "strict_10hz_grid",
                "duration_matches_summary",
                "step_duration_matches_profile",
                "charge_matches_summary",
                "current_on_0.1_A_grid",
                "cycler_columns_are_current_only",
                "cycler_contains_no_voltage",
                "physical_cycler_execution_not_overclaimed",
                "controller_polling_provenance_documented",
            )
        ):
            return False
        if profile["maximum_pack_sum_error_A"] > 1e-6:
            return False
    semantics = report["derived_semantics"]
    if semantics["forbidden_ambiguous_columns"]:
        return False
    if not all(
        semantics[key]
        for key in (
            "required_explicit_columns_present",
            "dictionary_marks_soc_as_bms_reported",
            "dictionary_marks_motor_current_as_raw",
        )
    ):
        return False
    acquisition = report["acquisition_metadata"]
    if not acquisition["controller_side_bms_path_documented"]:
        return False
    if not acquisition["ten_hz_polling_matches_public_grid"]:
        return False
    segmentation = report["segmentation"]
    for condition_name in ("A", "B"):
        condition = segmentation[condition_name]
        if not all(
            condition[key]
            for key in (
                "exact_count_match",
                "exact_boundary_match",
                "qc_exact_count_match",
                "qc_exact_boundary_match",
                "all_counts_equal_public_catalogue",
                "all_boundary_match_rates_100_pct",
            )
        ):
            return False
        if condition["maximum_p95_boundary_offset_s"] > 0.100001:
            return False
    alternate = segmentation["condition_b_alternative_anchors"]
    if alternate["maximum_absolute_period_count_difference"] > 1:
        return False
    if not alternate["all_aligned_series_pair_public_boundary_count"]:
        return False
    if alternate["maximum_phase_adjusted_p95_offset_s"] > 1.0:
        return False
    if alternate["minimum_phase_adjusted_match_within_1s_pct"] < 95.0:
        return False
    audit = segmentation["fixed_seed_visual_audit"]
    if not audit["all_author_visual_checks_pass"]:
        return False
    if audit["condition_a_samples"] != 10 or audit["condition_b_samples"] != 10:
        return False
    preboundary = segmentation["condition_b_preboundary_audit"]
    if not all(preboundary.values()):
        return False
    sign = report["current_sign_consistency"]
    if sign["positive_current_fraction_min"] < 0.99:
        return False
    if not all(
        sign[key]
        for key in (
            "all_pack_soc_endpoints_decline",
            "all_mean_voltage_endpoints_decline",
            "no_charge_plug_input",
        )
    ):
        return False
    dictionary = report["tabular_field_dictionary"]
    if not all(
        dictionary[key]
        for key in (
            "required_columns_present",
            "required_metadata_cells_nonblank",
        )
    ):
        return False
    if dictionary["core_field_pairs_missing"] != 0:
        return False
    if dictionary["rule_based_unit_mismatch_count"] != 0:
        return False
    chassis = report["chassis_timestamp_qc"]
    if not chassis["provenance_columns_present"]:
        return False
    if not chassis["per_bin_duplicate_count_matches_source_audit"]:
        return False
    if not chassis["per_bin_decreasing_count_matches_source_audit"]:
        return False
    if chassis["decreasing_source_timestamps"] != 0:
        return False
    if chassis["prevented_overwrites"] != 0:
        return False
    if chassis["maximum_negative_timestamp_displacement_s"] != 0.0:
        return False
    if chassis["alternative_rule_changes_public_bins"] != 0:
        return False
    if chassis["maximum_alternative_phase_difference_raw"] != 0.0:
        return False
    velocity = report["velocity_scale_discrepancies"]
    if not all(
        velocity[key]
        for key in (
            "expected_condition_a_array_positions_present",
            "all_gains_between_2_and_2_1",
            "reuse_warning_present_for_every_row",
            "figure7ef_source_not_empty",
        )
    ):
        return False
    if velocity["discrepancy_rows"] != 4:
        return False
    if not all(report["figure7_sources"].values()):
        return False
    manifest = report.get("manifest")
    if manifest and manifest["mismatches"]:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.dataset_root.resolve()

    missing = [relative for relative in REQUIRED_FILES if not (root / relative).is_file()]
    profile_summaries = json.loads(
        (root / "battery_test_profiles" / "profile_summary.json").read_text(encoding="utf-8")
    )
    report: dict[str, object] = {
        "dataset_root": str(root),
        "missing_required_files": missing,
        "bms": {
            "condition_a": validate_bms(root, "condition_a_repetitive_dual_arm"),
            "condition_b": validate_bms(root, "condition_b_multijoint_chassis"),
        },
        "logger_events": {
            "condition_a": validate_logger_events(root, "condition_a_repetitive_dual_arm"),
            "condition_b": validate_logger_events(root, "condition_b_multijoint_chassis"),
        },
        "analysis_missingness": validate_analysis_missingness(root),
        "motor_figure_sources": validate_motor_figure_sources(root),
        "profiles": {
            code: validate_profile(root, code, summary)
            for code, summary in profile_summaries.items()
        },
        "derived_semantics": validate_derived_semantics(root),
        "acquisition_metadata": validate_acquisition_metadata(root),
        "segmentation": validate_segmentation(root),
        "current_sign_consistency": validate_current_sign(root),
        "tabular_field_dictionary": validate_tabular_field_dictionary(root),
        "chassis_timestamp_qc": validate_chassis_timestamps(root),
        "velocity_scale_discrepancies": validate_velocity_scale_discrepancies(root),
        "figure7_sources": validate_figure7_sources(root),
    }
    if not args.skip_checksums:
        report["manifest"] = validate_manifest(root)
    report["all_checks_pass"] = all_checks_pass(report)

    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    raise SystemExit(0 if report["all_checks_pass"] else 1)


if __name__ == "__main__":
    main()
