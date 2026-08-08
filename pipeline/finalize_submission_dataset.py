#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Finalize the public 10 Hz dataset, metadata and upload archive."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "analysis_outputs" / "submission_dataset_10hz"
METADATA = DATASET / "metadata"
ARCHIVE_BASE = ROOT / "analysis_outputs" / "robobatt_10hz_release_v1.0.0"

CLEAN_WINDOWS = {
    "A": ("2026-06-03T02:51:23.200+00:00", "2026-06-03T07:11:15.500+00:00"),
    "B": ("2026-06-08T05:34:21.200+00:00", "2026-06-08T09:52:18.400+00:00"),
}

CONDITION_DIRS = {
    "A": "condition_a_repetitive_dual_arm",
    "B": "condition_b_multijoint_chassis",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_battery_metadata() -> None:
    rows = [
        ("chemistry", "Lithium iron phosphate (LiFePO4, LFP)", "operator-provided test metadata"),
        ("monitored_pack_count", "2", "two pack-level BMS records"),
        ("inter_pack_connection", "simple parallel", "operator-provided test metadata"),
        ("battery_signal_source", "pack-level BMS", "no cell-level voltage records"),
        ("nominal_voltage_V_per_pack", "48", "author-provided nominal value"),
        ("nominal_capacity_Ah_per_pack", "17", "author-provided nominal value"),
        ("nominal_energy_Wh_per_pack", "816", "author-provided nominal value"),
        ("nominal_parallel_capacity_Ah", "34", "two 17 Ah packs in parallel"),
        ("nominal_parallel_energy_Wh", "1632", "two 816 Wh packs in parallel"),
        ("cross_condition_platform", "AGIBOT G2 Pro in both tests", "operator-provided model designation; public manufacturer literature names the AGIBOT G2 product family"),
        ("physical_robot_continuity", "unknown", "the supplied logs do not contain a unique robot identifier"),
        ("physical_pack_continuity", "unknown", "SOH values and run-local indices do not establish pack identity across dates"),
        ("pack_index_semantics", "run-local order in the two-entry battery_states array", "stable within a source file; cross-date mapping unknown"),
        ("pack_service_state", "previously operated", "operator-provided test metadata"),
        ("test_dates_utc", "2026-06-03; 2026-06-08", "telemetry record dates"),
        ("bms_reported_soh_condition_a_pct", "pack0 92; pack1 93", "device-reported metadata"),
        ("bms_reported_soh_condition_b_pct", "pack0 94; pack1 94", "device-reported metadata"),
        ("pack_age_and_cycle_history", "not supplied", "precludes ageing or independent SOH inference"),
    ]
    pd.DataFrame(rows, columns=["field", "value", "source_note"]).to_csv(
        METADATA / "battery_pack_metadata.csv", index=False
    )


def write_acquisition_metadata() -> None:
    rows = [
        ("robot_manufacturer", "AGIBOT Innovation (Shanghai) Technology Co., Ltd.", "known", "operator-provided metadata and official AGIBOT product literature"),
        ("robot_brand", "AGIBOT (Zhiyuan Robotics)", "known", "manufacturer identity"),
        ("robot_model", "G2 Pro", "operator-provided", "variant designation supplied for both tests"),
        ("robot_public_product_family", "AGIBOT G2", "known", "official AGIBOT product literature"),
        ("robot_public_product_source_url", "https://www.agibot.com/products/G2", "known", "official manufacturer product page; accessed 2026-07-19"),
        ("robot_platform_class", "mobile dual-arm articulated embodied-operation robot", "known", "source telemetry, operator-provided metadata and official G2 product-family description"),
        ("robot_model_relation_between_runs", "AGIBOT G2 Pro in both records", "operator-provided", "same model; physical-unit continuity is not established"),
        ("physical_robot_unit_same_between_runs", "unknown", "unavailable", "no unique robot identifier"),
        ("battery_chemistry", "lithium iron phosphate (LFP)", "known", "operator-provided test metadata"),
        ("battery_configuration_per_run", "two 48 V, 17 Ah packs in simple parallel", "known", "operator-provided test metadata"),
        ("battery_pack_manufacturer_model", "unknown", "unavailable", "not present in supplied records"),
        ("bms_manufacturer_model", "unknown", "unavailable", "not present in supplied records"),
        ("bms_signal_path", "robot main controller polls and records pack-level BMS-reported values", "known", "operator-provided controller description"),
        ("bms_controller_polling_rate_Hz", "10", "configured", "main-controller task period is 100 ms"),
        ("bms_source_update_indicator", "unavailable", "unavailable", "no response counter, update flag, or BMS source timestamp in supplied records"),
        ("bms_communication_interface_protocol", "unknown", "unavailable", "interface and protocol documentation not supplied"),
        ("bms_low_level_adc_implementation", "not documented", "unavailable", "controller polling cadence does not establish internal sensing bandwidth"),
        ("bms_voltage_observed_increment_V", "0.5", "observed", "stored-value grid, not accuracy"),
        ("bms_current_observed_increment_A", "0.1", "observed", "stored-value grid, not accuracy"),
        ("bms_measurement_range_accuracy", "unknown", "unavailable", "vendor specification not supplied"),
        ("public_analysis_grid_Hz", "10", "known", "matches the configured main-controller polling cadence"),
        ("timestamp_clock", "main-controller message-header clock", "known", "native HDF5 timestamps and retained source-message timestamps preserve recorded epoch values"),
        ("aligned_bin_timestamp_semantics", "UTC-aligned 100 ms bin start", "derived", "bin_epoch_ns and timestamp_utc are derived grid coordinates; no calendar-time offset or anonymization is applied"),
        ("bms_response_timestamp", "unavailable", "unavailable", "the configured controller grid is retained, but no distinct BMS-response timestamp is present"),
        ("duplicate_handling", "unchanged host messages counted in logger state runs; latest state used for 10 Hz ZOH", "known", "processing scripts"),
        ("out_of_order_handling", "non-increasing BMS host timestamps counted; none observed in either run", "known", "logger event summaries"),
        ("joint_chassis_bin_rule", "latest-timestamp controller message in each 100 ms bin; empty bins marked", "known", "processing scripts"),
        ("power_board_identifier_string", "g02_chassis", "observed", "not treated as a unique physical serial identifier"),
        ("power_board_hardware_version", "1.0.1", "observed", "both records"),
        ("power_board_software_version", "0.0.15 (A); 0.0.17 (B)", "observed", "source messages"),
        ("logger_hardware_os_middleware", "unknown", "unavailable", "not supplied"),
        ("pack_age_cycle_history", "unknown", "unavailable", "operator-provided metadata identify previously operated packs; age and cycle history unavailable"),
        ("ambient_conditions", "unknown", "unavailable", "not recorded"),
        ("charger_power_distribution_configuration", "unknown beyond simple parallel packs and logged power-board fields", "partly known", "hardware schematic not supplied"),
        ("condition_a_payload", "no object in either hand", "known", "operator-provided test metadata"),
        ("condition_b_payload", "no external payload", "known", "operator-provided test metadata"),
        ("external_voltage_current_reference", "none documented", "unavailable", "no independent calibration instrument record"),
        ("condition_a_initial_soc_pct", "pack0 100; pack1 100", "observed", "clean analysis-window start"),
        ("condition_a_initial_temperature_C", "pack0 34; pack1 33", "observed", "clean analysis-window start"),
        ("condition_b_initial_soc_pct", "pack0 100; pack1 97.6", "observed", "clean analysis-window start"),
        ("condition_b_initial_temperature_C", "pack0 33; pack1 33", "observed", "clean analysis-window start"),
    ]
    pd.DataFrame(
        rows,
        columns=["metadata_field", "value", "availability", "evidence_or_implication"],
    ).to_csv(METADATA / "acquisition_system_metadata.csv", index=False)


def write_raw_current_refresh_audit() -> None:
    rows = []
    for condition, directory_name in CONDITION_DIRS.items():
        field_runs = pd.read_csv(
            DATASET / directory_name / "bms_logger_field_runs.csv.gz"
        )
        for pack_index in (0, 1):
            field = f"pack{pack_index}.battery_bms_output_current"
            selected = field_runs.loc[
                field_runs["field"].eq(field)
                & field_runs["right_censored"].eq(0)
            ]
            intervals = selected["duration_to_next_change_s"]
            repeated_messages = selected["raw_message_count"]
            rows.append(
                {
                    "condition": condition,
                    "pack_index_run_local": pack_index,
                    "source_field": field,
                    "completed_constant_value_runs": len(selected),
                    "median_change_interval_s": intervals.median(),
                    "p10_change_interval_s": intervals.quantile(0.10),
                    "p90_change_interval_s": intervals.quantile(0.90),
                    "p95_change_interval_s": intervals.quantile(0.95),
                    "maximum_change_interval_s": intervals.max(),
                    "median_identical_host_messages_per_run": repeated_messages.median(),
                    "p90_identical_host_messages_per_run": repeated_messages.quantile(0.90),
                    "interpretation": (
                        "direct pre-binning raw-host audit; numeric change timing is "
                        "not the internal BMS sensing rate"
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(
        METADATA / "raw_host_current_refresh_audit.csv", index=False
    )


def write_public_condition_summary() -> None:
    rows = []
    labels = {
        "A": "unloaded repetitive counter-phase dual-arm motion",
        "B": "unloaded repeated multijoint motion with chassis telemetry",
    }
    for condition in ("A", "B"):
        directory = DATASET / CONDITION_DIRS[condition]
        start_text, end_text = CLEAN_WINDOWS[condition]
        start_ns = int(pd.Timestamp(start_text).value)
        end_ns = int(pd.Timestamp(end_text).value)
        bms = pd.read_csv(directory / "battery_bms_10hz_zoh.csv.gz")
        bms = bms.loc[
            bms["bin_epoch_ns"].between(start_ns, end_ns)
            & bms["missing_bms_state"].eq(0)
        ].reset_index(drop=True)
        joint = pd.read_csv(directory / "joint_state_10hz_last_message.csv.gz")
        joint = joint.loc[
            joint["bin_epoch_ns"].between(start_ns, end_ns)
            & joint["missing_bin"].eq(0)
        ]
        joint_ranges = [
            joint[f"position_rad_{index:02d}"].quantile(0.99)
            - joint[f"position_rad_{index:02d}"].quantile(0.01)
            for index in range(22)
        ]
        active_chassis = 0
        chassis_path = directory / "chassis_state_10hz_last_message.csv.gz"
        if chassis_path.exists():
            chassis = pd.read_csv(chassis_path)
            chassis = chassis.loc[
                chassis["bin_epoch_ns"].between(start_ns, end_ns)
                & chassis["missing_bin"].eq(0)
            ]
            chassis_ranges = [
                chassis[f"position_raw_{index:02d}"].quantile(0.99)
                - chassis[f"position_raw_{index:02d}"].quantile(0.01)
                for index in range(8)
            ]
            active_chassis = int(sum(value > 1.0 for value in chassis_ranges))
        total = bms["total_output_current_A"]
        pack0 = bms["pack0.battery_bms_output_current"]
        rows.append(
            {
                "condition_id": condition,
                "condition_label": labels[condition],
                "clean_start_utc": start_text,
                "clean_end_utc": end_text,
                "clean_span_h": (end_ns - start_ns) / 3.6e12,
                "clean_rows_10hz": int(len(bms)),
                "charge_throughput_Ah": float(total.sum() * 0.1 / 3600.0),
                "mean_total_current_A": float(total.mean()),
                "p95_total_current_A": float(total.quantile(0.95)),
                "max_total_current_A": float(total.max()),
                "pack0_mean_current_share_pct": float(100.0 * pack0.mean() / total.mean()),
                "soc0_start_pct": float(bms["pack0.battery_bms_soc"].iloc[0]),
                "soc1_start_pct": float(bms["pack1.battery_bms_soc"].iloc[0]),
                "soc0_end_pct": float(bms["pack0.battery_bms_soc"].iloc[-1]),
                "soc1_end_pct": float(bms["pack1.battery_bms_soc"].iloc[-1]),
                "soh0_pct": float(bms["pack0.battery_bms_soh"].iloc[0]),
                "soh1_pct": float(bms["pack1.battery_bms_soh"].iloc[0]),
                "active_joint_position_channels": int(sum(value > 0.05 for value in joint_ranges)),
                "active_chassis_position_channels": active_chassis,
                "reference_current_profile": "RBDC-A20" if condition == "A" else "RBDC-MC10",
            }
        )
    pd.DataFrame(rows).to_csv(METADATA / "condition_summary_10hz.csv", index=False)


def write_data_dictionary_extensions() -> None:
    path = METADATA / "data_dictionary.csv"
    dictionary = pd.read_csv(path)
    extensions = pd.DataFrame(
        [
            (
                "*_motor_current*_raw*",
                "Joint or chassis motor-current workload field with undocumented engineering scale",
                "raw unit",
                "reported or derived proxy",
            ),
            (
                "*_bms_field_product_power_W*",
                "Product of BMS-reported pack voltage and current; not an independent power measurement",
                "W",
                "derived",
            ),
            (
                "*_bms_field_product_energy_Wh*",
                "Time integral of a BMS voltage-current field product; not independently metered energy",
                "Wh",
                "derived",
            ),
            (
                "soc*_pct",
                "Pack-level BMS-reported state of charge; not independently measured ground truth",
                "%",
                "reported",
            ),
            (
                "RBDC-*_cycler_current_10hz.csv.gz",
                "Illustrative battery-cycler input containing elapsed time and robot-test 10 Hz BMS-reported discharge current only",
                "s, A",
                "illustrative derived profile; not a validated standard",
            ),
            (
                "velocity_rad_s_*",
                "BMS-independent joint velocity report; channel-level gain checks against filtered position derivatives are deposited and must be consulted before quantitative position-velocity fusion",
                "rad s-1 (reported)",
                "reported; channel-dependent scale discrepancy documented",
            ),
        ],
        columns=dictionary.columns,
    )
    dictionary = pd.concat([dictionary, extensions], ignore_index=True)
    dictionary = dictionary.drop_duplicates(subset=["field_pattern"], keep="last")
    dictionary.to_csv(path, index=False)


def infer_unit(field: str) -> str:
    lower = field.lower()
    if lower.endswith("_utc") or "timestamp_utc" in lower:
        return "ISO 8601 UTC"
    if lower.endswith("epoch_ns") or lower.endswith("_ns"):
        return "ns since Unix epoch"
    if lower.endswith("_pct") or "soc_pct" in lower or "soh_pct" in lower:
        return "%"
    if lower.endswith("_fraction") or lower.endswith("_ratio"):
        return "1"
    if any(token in lower for token in ("correlation", "coefficient_of_variation")):
        return "1"
    if lower.endswith("_ah_per_h"):
        return "Ah h-1"
    if lower.endswith("_h") or "elapsed_h" in lower or "span_h" in lower:
        return "h"
    if lower.endswith("_ms"):
        return "ms"
    if lower.endswith("_s") or "duration_s" in lower or "time_s" in lower:
        return "s"
    if lower.endswith("_hz"):
        return "Hz"
    if "rad_s" in lower or "velocity_rad_s" in lower:
        return "rad s-1"
    if "_rad" in lower or lower.startswith("position_rad"):
        return "rad"
    if lower.endswith("_ah") or "charge_throughput_ah" in lower:
        return "Ah"
    if lower.endswith("_wh"):
        return "Wh"
    if lower.endswith("_w"):
        return "W"
    if "raw" in lower or "motor_current_proxy" in lower:
        return "source-field raw unit"
    if lower.endswith("_v") or "voltage_v" in lower or "voltage" in lower:
        return "V"
    if lower.endswith("_a") or "current_a" in lower or "current" in lower:
        return "A"
    if lower.endswith("_c") or "temperature_c" in lower or "temperature" in lower:
        return "degC"
    if "count" in lower or lower.endswith("_id") or "index" in lower:
        return "count or index"
    if any(token in lower for token in ("state", "fault", "mode", "error", "flag")):
        return "integer code or 0/1 flag"
    return "dimensionless or mixed; see description"


def infer_description(field: str) -> str:
    special = {
        "bin_epoch_ns": "Start time of the public 100 ms bin as integer Unix epoch nanoseconds",
        "timestamp_utc": "UTC timestamp corresponding to the public bin",
        "source_epoch_ns": "Timestamp of the retained source message as integer Unix epoch nanoseconds",
        "source_timestamp_utc": "UTC timestamp of the retained source message",
        "missing_bin": "Flag equal to 1 when no source message occurred in the 100 ms bin",
        "missing_bms_state": "Flag equal to 1 before the first available BMS state on the public grid",
        "total_output_current_A": "Sum of the two run-local BMS-reported pack output currents",
        "mean_pack_voltage_V": "Arithmetic mean of the two run-local BMS-reported pack voltages",
        "mean_soc_pct": "Arithmetic mean of the two run-local BMS-reported pack SOC values",
        "bms_field_product_power_W": "Sum of pack-level BMS-reported voltage-current products; not independently metered power",
        "fixed_48V_current_power_index_W": "Total BMS-reported current multiplied by the nominal 48 V value; not measured power",
    }
    if field in special:
        return special[field]
    if field.startswith("pack") and "." in field:
        pack, name = field.split(".", 1)
        return f"{pack} run-local BMS-reported field: {name.replace('_', ' ')}"
    if field.startswith("position_rad_"):
        return "Joint position at the zero-based channel index encoded by the suffix"
    if field.startswith("velocity_rad_s_"):
        return "Reported joint velocity at the zero-based channel index encoded by the suffix"
    if field.startswith("motor_current_raw_"):
        return "Controller-reported motor-current field with undocumented engineering scale"
    if field.startswith("position_raw_"):
        return "Chassis position field in undocumented source units"
    if field.startswith("motor_") or field.startswith("driver_"):
        return field.replace("_", " ").capitalize() + "; consult channel map and calibration limits"
    if any(token in field.lower() for token in ("state", "fault", "mode", "error", "flag")):
        return field.replace("_", " ").capitalize() + "; observed code values are deposited separately"
    return field.replace("_", " ").replace(".", " ").capitalize()


def infer_sign_or_code(field: str) -> str:
    lower = field.lower()
    if "output_current" in lower or field == "total_output_current_A":
        return "positive denotes discharge in this release; inferred and cross-checked against SOC, voltage and charge-input states"
    if "cycler" in lower and "current" in lower:
        return "positive command denotes discharge"
    if "motor_current" in lower:
        return "source sign and engineering scale not calibrated"
    if lower.startswith(("position_rad_", "velocity_rad_s_", "position_raw_")):
        return "source coordinate sign retained; physical positive axis not documented"
    if "missing" in lower or lower.endswith("_flag"):
        return "1 denotes the named condition; 0 denotes its absence"
    if any(token in lower for token in ("state", "fault", "mode", "error", "charge_or_discharge")):
        return "integer retained verbatim; vendor semantic mapping unavailable unless explicitly described"
    if "power" in lower:
        return "sign follows the release current convention; value is derived unless stated otherwise"
    return "not sign-sensitive or self-describing"


def infer_storage_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        values = pd.to_numeric(series, errors="coerce").dropna()
        if len(values) and bool((values % 1 == 0).all()):
            return "numeric, integer-valued in sample"
        return "floating-point numeric"
    return "text"


def write_tabular_field_dictionary() -> None:
    output_path = METADATA / "tabular_field_dictionary.csv"
    excluded = {
        output_path,
        METADATA / "file_manifest_sha256.csv",
    }
    paths = sorted(
        {
            *DATASET.rglob("*.csv"),
            *DATASET.rglob("*.csv.gz"),
        }
        - excluded
    )
    rows: list[dict[str, object]] = []
    for path in paths:
        relative = str(path.relative_to(DATASET))
        try:
            sample = pd.read_csv(path, nrows=200)
        except (pd.errors.EmptyDataError, UnicodeDecodeError):
            continue
        is_derived_file = relative.startswith(("derived/", "battery_test_profiles/", "figures/"))
        for field in sample.columns:
            timing_derived = field in {
                "bin_epoch_ns",
                "timestamp_utc",
                "missing_bin",
                "missing_bms_state",
                "state_age_s",
                "source_message_count_in_bin",
                "source_duplicate_timestamp_count_in_bin",
                "source_decreasing_timestamp_count_in_bin",
                "source_prevented_overwrite_count_in_bin",
                "timestamp_qc_flag",
                "total_output_current_A",
                "mean_pack_voltage_V",
                "mean_soc_pct",
                "bms_field_product_power_W",
                "fixed_48V_current_power_index_W",
            }
            if relative.startswith("metadata/"):
                source = "release metadata or processing output"
                derived_flag = "metadata"
            elif is_derived_file or timing_derived:
                source = "derived from deposited telemetry by release code"
                derived_flag = "yes"
            else:
                source = "controller/BMS source field retained in public table"
                derived_flag = "no"
            if field in ("missing_bin", "missing_bms_state"):
                missing = "flag itself is present; 1 identifies missing source state"
            elif relative.endswith("joint_state_10hz_last_message.csv.gz") or relative.endswith("chassis_state_10hz_last_message.csv.gz"):
                missing = "blank/NaN when unavailable; missing_bin=1 identifies empty 100 ms bins"
            elif relative.endswith("battery_bms_10hz_zoh.csv.gz"):
                missing = "blank/NaN before first valid state; missing_bms_state=1 identifies those rows"
            else:
                missing = "blank CSV field/NaN denotes unavailable or not applicable; file-specific flags take precedence"
            rows.append(
                {
                    "relative_file": relative,
                    "field_name": field,
                    "stored_data_type": infer_storage_type(sample[field]),
                    "unit": infer_unit(field),
                    "description": infer_description(field),
                    "sign_or_code_convention": infer_sign_or_code(field),
                    "source": source,
                    "missing_value_convention": missing,
                    "is_derived": derived_flag,
                }
            )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def write_processing_revision_history() -> None:
    current = pd.read_csv(METADATA / "condition_summary_10hz.csv").set_index(
        "condition_id"
    )
    rows = [
        {
            "condition": "B",
            "metric": "analysis_rows_10hz",
            "previous_value": 154663,
            "revised_value": int(current.loc["B", "clean_rows_10hz"]),
            "change": int(current.loc["B", "clean_rows_10hz"]) - 154663,
            "reason": (
                "revised definition includes every available BMS row on the 0.1 s controller grid "
                "inside the fixed analysis window; the previous value applied additional "
                "state/current/switch filters"
            ),
        },
        {
            "condition": "B",
            "metric": "charge_throughput_Ah",
            "previous_value": 30.726971480113537,
            "revised_value": float(current.loc["B", "charge_throughput_Ah"]),
            "change": float(current.loc["B", "charge_throughput_Ah"])
            - 30.726971480113537,
            "reason": (
                "revised value integrates all rows on the strict 0.1 s grid using "
                "sum(current*0.1 s)/3600; the previous value used a filtered, "
                "segmented trapezoidal calculation"
            ),
        },
    ]
    pd.DataFrame(rows).to_csv(
        METADATA / "processing_revision_history.csv", index=False
    )


def remove_superseded_records() -> None:
    for name in (
        "condition_a_dual_arm_standard_bms_current_profile_10hz.csv",
        "condition_a_dual_arm_standard_bms_current_steps.csv",
    ):
        path = DATASET / "derived" / name
        if path.exists():
            path.unlink()


def write_scope() -> None:
    scope = {
        "package_title": "Robot battery and motion telemetry at 10 Hz",
        "public_sampling_frequency_Hz": 10,
        "bms_acquisition_definition": "configured main-controller polling and recording cadence is 10 Hz; internal BMS sensing bandwidth is not established",
        "bms_source_update_indicator": "unavailable; no response counter, update flag, or BMS source timestamp",
        "conditions": ["A: unloaded counter-phase dual-arm routine", "B: unloaded repeated multijoint routine with chassis telemetry"],
        "cross_condition_platform": "operator-provided metadata identifies an AGIBOT G2 Pro in both records; physical unit continuity unknown",
        "physical_pack_continuity": "unknown",
        "pack_index_semantics": "run-local battery_states array position",
        "test_dates_utc": ["2026-06-03", "2026-06-08"],
        "bms_reported_soh_pct": {"A": [92, 93], "B": [94, 94]},
        "soh_interpretation": "run-local device metadata; not evidence of an SOH increase, independent capacity, or ageing",
        "battery_test_profile_identifiers": "RBDC-A20 and RBDC-MC10 are illustrative dataset-specific derivatives, not standards",
        "physical_cycler_validation": "not performed",
        "battery_cycler_control_quantity": "discharge current only",
        "voltage_in_battery_cycler_commands": False,
        "voltage_role": "independently monitored battery response",
        "timestamp_semantics": {
            "native_and_selected_source_timestamps": "recorded main-controller epoch values",
            "aligned_bin_timestamps": "derived UTC-aligned 100 ms bin starts on the unchanged calendar-time clock",
            "calendar_time_anonymization_or_offset": False,
            "distinct_bms_response_timestamp": "unavailable",
        },
        "record_scope": "condition folders retain complete deposited 10 Hz intervals including setup and terminal-disconnect context",
        "analysis_scope": "figures, cycle catalogues and summary statistics use fixed clean-analysis windows in condition_summary_10hz.csv",
        "condition_a_terminal_voltage_note": "a terminal pack-0 value of 4.0 V is outside the clean-analysis window",
        "data_license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "code_license": "MIT License",
    }
    (METADATA / "release_scope.json").write_text(json.dumps(scope, indent=2), encoding="utf-8")


def write_license_files() -> None:
    data_license = """Creative Commons Attribution 4.0 International (CC BY 4.0)

SPDX-License-Identifier: CC-BY-4.0

Except for files under code/, the data, metadata, documentation, derived tables,
battery-test profiles and publication figures in this release are licensed
under the Creative Commons Attribution 4.0 International license.

You may share and adapt this material for any purpose, including commercially,
provided that appropriate credit is given, a link to the license is supplied,
and changes are indicated. No additional restrictions may be applied.

License summary: https://creativecommons.org/licenses/by/4.0/
Legal code: https://creativecommons.org/licenses/by/4.0/legalcode
"""
    code_license = """MIT License

Copyright (c) 2026 Feng Guo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    scope = """# License scope

- `LICENSE_DATA_CC_BY_4.0.txt` applies to data, metadata, documentation,
  derived tables, battery-test profiles and publication figures.
- `LICENSE_CODE_MIT.txt` applies to files under `code/`.
- Third-party names and trademarks remain the property of their respective
  owners and are not licensed by this release.
"""
    (DATASET / "LICENSE_DATA_CC_BY_4.0.txt").write_text(data_license, encoding="ascii")
    (DATASET / "LICENSE_CODE_MIT.txt").write_text(code_license, encoding="ascii")
    (DATASET / "LICENSE_SCOPE.md").write_text(scope, encoding="ascii")
    (DATASET / "LICENSES_TO_SELECT.md").unlink(missing_ok=True)

    code_dir = DATASET / "code"
    if code_dir.is_dir():
        environment = """name: robobatt
channels:
  - conda-forge
dependencies:
  - python=3.9.13
  - pip
  - pip:
      - -r requirements.txt
"""
        (code_dir / "environment.yml").write_text(environment, encoding="ascii")


def write_manifest() -> None:
    manifest_path = METADATA / "file_manifest_sha256.csv"
    mutable_validation_reports = {
        METADATA / "public_release_validation.json",
        METADATA / "validation_report.json",
    }
    rows = []
    for path in sorted(
        item
        for item in DATASET.rglob("*")
        if item.is_file()
        and item != manifest_path
        and item not in mutable_validation_reports
    ):
        rows.append(
            {
                "relative_path": str(path.relative_to(DATASET)),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    pd.DataFrame(rows).to_csv(manifest_path, index=False)


def build_archive() -> Path:
    archive = Path(shutil.make_archive(str(ARCHIVE_BASE), "zip", root_dir=DATASET))
    archive.with_suffix(".zip.sha256").write_text(f"{digest(archive)}  {archive.name}\n", encoding="ascii")
    return archive


def main() -> None:
    METADATA.mkdir(parents=True, exist_ok=True)
    remove_superseded_records()
    write_battery_metadata()
    write_acquisition_metadata()
    write_raw_current_refresh_audit()
    write_public_condition_summary()
    write_data_dictionary_extensions()
    write_processing_revision_history()
    write_scope()
    write_license_files()
    write_tabular_field_dictionary()
    write_manifest()
    archive = build_archive()
    print(json.dumps({"dataset": str(DATASET), "archive": str(archive), "bytes": archive.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
