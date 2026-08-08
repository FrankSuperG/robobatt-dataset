#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Build a compact, auditable 10 Hz submission dataset from robot logs.

Joint and chassis streams retain the last host-published message in each
100 ms bin. BMS tables retain the latest controller-recorded BMS state on each
configured 100 ms bin. The release keeps separate event tables for the
pre-binning host message sequence and for the standardized 10 Hz table.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import ujson


GRID_NS = 100_000_000
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "analysis_outputs" / "submission_dataset_10hz"
BMS_EVENT_ROOT = ROOT / "analysis_outputs" / "bms_event_tables"

CONDITIONS = {
    "condition_a_repetitive_dual_arm": {
        "label": "Repetitive counter-phase dual-arm motion",
        "joint": ROOT / "joint_state.json",
        "chassis": None,
        "event_dir": BMS_EVENT_ROOT / "repetitive_dual_arm_run",
        "unavailable_joint_fields": {"temperature_C", "driver_voltage_V"},
    },
    "condition_b_multijoint_chassis": {
        "label": "Repetitive multijoint motion with chassis telemetry",
        "joint": ROOT / "new_data 2" / "joint_state.json",
        "chassis": ROOT / "new_data 2" / "chassis_joint_status.json",
        "event_dir": BMS_EVENT_ROOT / "multijoint_chassis_run",
        "unavailable_joint_fields": set(),
    },
}

JOINT_FIELDS = [
    ("position_rad", "position", 22),
    ("velocity_rad_s", "velocity", 22),
    ("effort_raw", "effort", 22),
    ("motor_current_raw", "motor_current", 22),
    ("motor_velocity_raw", "motor_velocity", 22),
    ("motor_position_raw", "motor_position", 22),
    ("temperature_C", "temperature", 22),
    ("driver_voltage_V", "voltage", 14),
    ("driver_state_raw", "driver_state", 14),
    ("error_code", "error_code", 22),
    ("mode", "mode", 22),
]

CHASSIS_FIELDS = [
    ("position_raw", "position", 8),
    ("velocity_raw", "velocity", 8),
    ("effort_raw", "effort", 8),
    ("motor_current_raw", "motor_current", 8),
    ("motor_velocity_raw", "motor_velocity", 8),
    ("motor_position_raw", "motor_position", 8),
    ("temperature_C", "temperature", 8),
    ("error_code", "error_code", 8),
    ("mode", "mode", 8),
]


def stamp_ns(record: dict[str, Any]) -> int:
    stamp = record["header"]["stamp"]
    return int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])


def iso_utc(epoch_ns: int) -> str:
    return datetime.fromtimestamp(epoch_ns / 1e9, tz=timezone.utc).isoformat(timespec="milliseconds")


def read_json_lines(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line.startswith(b"{"):
                continue
            try:
                yield ujson.loads(line)
            except ValueError:
                continue


def columns_for(fields: list[tuple[str, str, int]]) -> list[str]:
    columns = [
        "bin_epoch_ns",
        "timestamp_utc",
        "source_epoch_ns",
        "source_timestamp_utc",
        "source_offset_within_bin_ms",
        "source_message_count_in_bin",
        "source_duplicate_timestamp_count_in_bin",
        "source_decreasing_timestamp_count_in_bin",
        "source_prevented_overwrite_count_in_bin",
        "timestamp_qc_flag",
        "missing_bin",
    ]
    for output_name, _, length in fields:
        columns.extend(f"{output_name}_{idx:02d}" for idx in range(length))
    return columns


def flatten_record(
    record: dict[str, Any],
    fields: list[tuple[str, str, int]],
    unavailable_output_fields: set[str],
) -> list[Any]:
    values: list[Any] = []
    for output_name, source_name, length in fields:
        if output_name in unavailable_output_fields:
            values.extend([""] * length)
            continue
        source = record.get(source_name, [])
        for idx in range(length):
            value = source[idx] if idx < len(source) else ""
            if isinstance(value, float) and not math.isfinite(value):
                value = ""
            values.append(value)
    return values


def write_snapshot_row(
    writer: csv.writer,
    bin_ns: int,
    record: dict[str, Any] | None,
    record_ns: int | None,
    count: int,
    duplicate_count: int,
    decreasing_count: int,
    prevented_overwrite_count: int,
    fields: list[tuple[str, str, int]],
    unavailable_output_fields: set[str],
) -> None:
    if record is None or record_ns is None:
        blanks = sum(length for _, _, length in fields)
        writer.writerow(
            [bin_ns, iso_utc(bin_ns), "", "", "", 0, 0, 0, 0, 0, 1]
            + [""] * blanks
        )
        return
    writer.writerow(
        [
            bin_ns,
            iso_utc(bin_ns),
            record_ns,
            iso_utc(record_ns),
            (record_ns - bin_ns) / 1e6,
            count,
            duplicate_count,
            decreasing_count,
            prevented_overwrite_count,
            int(duplicate_count > 0 or decreasing_count > 0 or prevented_overwrite_count > 0),
            0,
        ]
        + flatten_record(record, fields, unavailable_output_fields)
    )


def downsample_last_message(
    source: Path,
    destination: Path,
    fields: list[tuple[str, str, int]],
    channel_map_path: Path,
    stream_name: str,
    unavailable_output_fields: set[str] | None = None,
) -> dict[str, Any]:
    unavailable_output_fields = unavailable_output_fields or set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = columns_for(fields)
    current_bin: int | None = None
    current_record: dict[str, Any] | None = None
    current_record_ns: int | None = None
    current_count = 0
    current_duplicate_count = 0
    current_decreasing_count = 0
    current_prevented_overwrite_count = 0
    raw_records = 0
    nonincreasing_timestamps = 0
    duplicate_timestamps = 0
    decreasing_timestamps = 0
    prevented_overwrites = 0
    maximum_negative_displacement_ns = 0
    previous_ns: int | None = None
    previous_record: dict[str, Any] | None = None
    first_ns: int | None = None
    last_ns: int | None = None
    bins_written = 0
    missing_bins = 0
    channel_names: list[str] = []
    affected_bins: set[int] = set()
    anomaly_rows: list[dict[str, Any]] = []

    with gzip.open(destination, "wt", newline="", compresslevel=5) as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for record in read_json_lines(source):
            epoch_ns = stamp_ns(record)
            raw_records += 1
            if first_ns is None:
                first_ns = epoch_ns
                channel_names = list(record.get("name", []))
            is_duplicate = previous_ns is not None and epoch_ns == previous_ns
            is_decreasing = previous_ns is not None and epoch_ns < previous_ns
            if is_duplicate or is_decreasing:
                nonincreasing_timestamps += 1
                affected_bins.add((epoch_ns // GRID_NS) * GRID_NS)
                if is_duplicate:
                    duplicate_timestamps += 1
                else:
                    decreasing_timestamps += 1
                    maximum_negative_displacement_ns = max(
                        maximum_negative_displacement_ns,
                        int(previous_ns - epoch_ns),
                    )
                anomaly = {
                    "source_epoch_ns": epoch_ns,
                    "source_timestamp_utc": iso_utc(epoch_ns),
                    "bin_epoch_ns": (epoch_ns // GRID_NS) * GRID_NS,
                    "relation_to_previous": "equal" if is_duplicate else "decreasing",
                    "negative_displacement_s": (
                        0.0 if is_duplicate else (previous_ns - epoch_ns) / 1e9
                    ),
                }
                if previous_record is not None:
                    previous_values = flatten_record(
                        previous_record, fields, unavailable_output_fields
                    )
                    current_values = flatten_record(
                        record, fields, unavailable_output_fields
                    )
                    anomaly["selected_values_identical"] = int(
                        previous_values == current_values
                    )
                    if stream_name.endswith("chassis_state"):
                        previous_position = previous_record.get("position", [])
                        current_position = record.get("position", [])
                        for index in range(8):
                            anomaly[f"first_position_raw_{index:02d}"] = (
                                previous_position[index]
                                if index < len(previous_position)
                                else np.nan
                            )
                            anomaly[f"last_position_raw_{index:02d}"] = (
                                current_position[index]
                                if index < len(current_position)
                                else np.nan
                            )
                anomaly_rows.append(anomaly)
            last_ns = epoch_ns
            bin_ns = (epoch_ns // GRID_NS) * GRID_NS

            if current_bin is None:
                current_bin = bin_ns
            if bin_ns < current_bin:
                prevented_overwrites += 1
                current_prevented_overwrite_count += 1
                affected_bins.add(bin_ns)
                previous_ns = epoch_ns
                previous_record = record
                continue
            if bin_ns != current_bin:
                write_snapshot_row(
                    writer,
                    current_bin,
                    current_record,
                    current_record_ns,
                    current_count,
                    current_duplicate_count,
                    current_decreasing_count,
                    current_prevented_overwrite_count,
                    fields,
                    unavailable_output_fields,
                )
                bins_written += 1
                for gap_bin in range(current_bin + GRID_NS, bin_ns, GRID_NS):
                    write_snapshot_row(
                        writer,
                        gap_bin,
                        None,
                        None,
                        0,
                        0,
                        0,
                        0,
                        fields,
                        unavailable_output_fields,
                    )
                    bins_written += 1
                    missing_bins += 1
                current_bin = bin_ns
                current_count = 0
                current_duplicate_count = 0
                current_decreasing_count = 0
                current_prevented_overwrite_count = 0
            if is_duplicate:
                current_duplicate_count += 1
            if is_decreasing:
                current_decreasing_count += 1
            if current_record_ns is not None and epoch_ns < current_record_ns:
                prevented_overwrites += 1
                current_prevented_overwrite_count += 1
            else:
                current_record = record
                current_record_ns = epoch_ns
            current_count += 1
            previous_ns = epoch_ns
            previous_record = record

        if current_bin is not None:
            write_snapshot_row(
                writer,
                current_bin,
                current_record,
                current_record_ns,
                current_count,
                current_duplicate_count,
                current_decreasing_count,
                current_prevented_overwrite_count,
                fields,
                unavailable_output_fields,
            )
            bins_written += 1

    stream_short = "chassis" if stream_name.endswith("chassis_state") else "joint"
    if anomaly_rows:
        pd.DataFrame(anomaly_rows).to_csv(
            destination.parent / f"{stream_short}_source_timestamp_anomalies.csv.gz",
            index=False,
            compression="gzip",
        )
    timestamp_qc = {
        "stream": stream_name,
        "source_records": raw_records,
        "nonincreasing_source_timestamps": nonincreasing_timestamps,
        "duplicate_source_timestamps": duplicate_timestamps,
        "decreasing_source_timestamps": decreasing_timestamps,
        "affected_100ms_bins": len(affected_bins),
        "prevented_overwrites": prevented_overwrites,
        "maximum_negative_timestamp_displacement_s": maximum_negative_displacement_ns / 1e9,
        "selection_rule": "latest source timestamp in each 100 ms bin; equal timestamps use the later file record",
    }
    (destination.parent / f"{stream_short}_timestamp_qc_summary.json").write_text(
        json.dumps(timestamp_qc, indent=2), encoding="utf-8"
    )

    channel_rows = []
    for idx, name in enumerate(channel_names):
        channel_rows.append(
            {
                "stream": stream_name,
                "channel_index_0_based": idx,
                "raw_channel_name": name,
            }
        )
    pd.DataFrame(channel_rows).to_csv(channel_map_path, index=False)
    duration_s = ((last_ns or 0) - (first_ns or 0)) / 1e9
    return {
        "stream": stream_name,
        "first_utc": iso_utc(first_ns) if first_ns is not None else None,
        "last_utc": iso_utc(last_ns) if last_ns is not None else None,
        "duration_s": duration_s,
        "ten_hz_rows": bins_written,
        "missing_ten_hz_bins": missing_bins,
        "nonincreasing_source_timestamps": nonincreasing_timestamps,
        "duplicate_source_timestamps": duplicate_timestamps,
        "decreasing_source_timestamps": decreasing_timestamps,
        "affected_100ms_bins": len(affected_bins),
        "prevented_overwrites": prevented_overwrites,
        "maximum_negative_timestamp_displacement_s": maximum_negative_displacement_ns / 1e9,
        "selection_rule": "latest source timestamp in each 100 ms bin; equal timestamps use the later file record; empty bins retained with missing_bin=1",
        "unavailable_fields_written_as_missing": sorted(unavailable_output_fields),
        "output": str(destination.relative_to(DEFAULT_OUT.parent if destination.is_relative_to(DEFAULT_OUT.parent) else ROOT)),
    }


def write_bms_event_tables_from_10hz(data: pd.DataFrame, condition_dir: Path) -> dict[str, int]:
    """Encode published 10 Hz BMS rows without retaining sub-grid provenance."""
    selected = [column for column in data.columns if column.startswith(("pack0.", "pack1.", "system."))]
    valid = data.loc[data["missing_bms_state"].eq(0), ["bin_epoch_ns", "timestamp_utc"] + selected].copy()
    valid = valid.reset_index(drop=True)
    values = valid[selected]
    changed = values.ne(values.shift()).any(axis=1)
    if len(changed):
        changed.iloc[0] = True
    run_id = changed.cumsum().astype(np.int64) - 1
    valid["run_id"] = run_id

    run_rows: list[dict[str, Any]] = []
    for _, group in valid.groupby("run_id", sort=True):
        start_ns = int(group["bin_epoch_ns"].iloc[0])
        end_ns = int(group["bin_epoch_ns"].iloc[-1])
        row = {
            "run_id": int(group["run_id"].iloc[0]),
            "start_epoch_ns": start_ns,
            "start_utc": iso_utc(start_ns),
            "end_epoch_ns": end_ns,
            "end_utc": iso_utc(end_ns),
            "duration_s": (end_ns - start_ns + GRID_NS) / 1e9,
            "ten_hz_row_count": int(len(group)),
        }
        row.update({column: group[column].iloc[0] for column in selected})
        run_rows.append(row)
    state_runs = pd.DataFrame(run_rows)
    state_runs.to_csv(condition_dir / "bms_10hz_state_runs.csv.gz", index=False, compression="gzip")

    field_run_rows: list[dict[str, Any]] = []
    change_rows: list[dict[str, Any]] = []
    for field in selected:
        field_data = valid[["bin_epoch_ns", "timestamp_utc", field]].copy()
        field_changed = field_data[field].ne(field_data[field].shift())
        if len(field_changed):
            field_changed.iloc[0] = True
        starts = np.flatnonzero(field_changed.to_numpy())
        ends = np.r_[starts[1:], len(field_data)]
        for field_run_id, (left, right) in enumerate(zip(starts, ends)):
            start_ns = int(field_data["bin_epoch_ns"].iloc[left])
            end_ns = int(field_data["bin_epoch_ns"].iloc[right - 1])
            value = field_data[field].iloc[left]
            field_run_rows.append(
                {
                    "field": field,
                    "field_run_id": field_run_id,
                    "start_epoch_ns": start_ns,
                    "start_utc": iso_utc(start_ns),
                    "end_epoch_ns": end_ns,
                    "end_utc": iso_utc(end_ns),
                    "duration_s": (end_ns - start_ns + GRID_NS) / 1e9,
                    "ten_hz_row_count": int(right - left),
                    "reported_value": value,
                }
            )
            change_rows.append(
                {
                    "field": field,
                    "observed_epoch_ns": start_ns,
                    "observed_utc": iso_utc(start_ns),
                    "reported_value": value,
                    "transition_type": "initial" if field_run_id == 0 else "change",
                }
            )
    pd.DataFrame(field_run_rows).to_csv(
        condition_dir / "bms_10hz_field_runs.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(change_rows).to_csv(
        condition_dir / "bms_10hz_change_points.csv.gz", index=False, compression="gzip"
    )
    return {
        "state_runs_10hz": int(len(state_runs)),
        "field_runs_10hz": int(len(field_run_rows)),
        "change_points_10hz": int(len(change_rows)),
    }


def copy_logger_event_tables(event_dir: Path, condition_dir: Path) -> dict[str, Any]:
    """Copy transition-complete BMS tables built before 10 Hz standardization."""
    source_to_target = {
        "bms_state_runs.csv.gz": "bms_logger_state_runs.csv.gz",
        "bms_field_runs.csv.gz": "bms_logger_field_runs.csv.gz",
        "bms_change_points.csv.gz": "bms_logger_change_points.csv.gz",
        "bms_event_table_summary.json": "bms_logger_event_summary.json",
    }
    for source_name, target_name in source_to_target.items():
        source = event_dir / source_name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, condition_dir / target_name)
    summary = json.loads((event_dir / "bms_event_table_summary.json").read_text(encoding="utf-8"))
    return {
        "logger_message_records": int(summary["raw_records"]),
        "logger_message_publication_rate_Hz": float(summary["message_publication_rate_Hz"]),
        "logger_nonpositive_message_intervals": int(summary["nonpositive_message_intervals"]),
        "logger_max_message_gap_s": float(summary["max_message_gap_s"]),
        "logger_state_runs": int(summary["state_runs"]),
        "logger_repeated_message_fraction": float(summary["repeated_message_fraction"]),
        "logger_state_run_message_count_sum": int(summary["state_run_message_count_sum"]),
        "logger_timestamp_scope": summary["timestamp_scope"],
    }


def build_bms_10hz(event_dir: Path, destination: Path) -> dict[str, Any]:
    state_path = event_dir / "bms_state_runs.csv.gz"
    states = pd.read_csv(state_path)
    states["start_epoch_ns"] = states["start_epoch_ns"].astype(np.int64)
    first_grid = int(states["start_epoch_ns"].iloc[0] // GRID_NS * GRID_NS)
    last_observed = int(states["last_observed_epoch_ns"].iloc[-1])
    last_grid = int(last_observed // GRID_NS * GRID_NS)
    grid = pd.DataFrame({"bin_epoch_ns": np.arange(first_grid, last_grid + GRID_NS, GRID_NS, dtype=np.int64)})
    keep = [c for c in states.columns if c not in {"last_observed_utc", "next_change_utc"}]
    merged = pd.merge_asof(
        grid,
        states[keep].sort_values("start_epoch_ns"),
        left_on="bin_epoch_ns",
        right_on="start_epoch_ns",
        direction="backward",
    )
    merged["timestamp_utc"] = [iso_utc(int(value)) for value in merged["bin_epoch_ns"]]
    merged["missing_bms_state"] = merged["run_id"].isna().astype(np.int8)
    merged["state_age_s"] = (merged["bin_epoch_ns"] - merged["start_epoch_ns"]) / 1e9
    merged["total_output_current_A"] = (
        merged["pack0.battery_bms_output_current"] + merged["pack1.battery_bms_output_current"]
    )
    merged["mean_pack_voltage_V"] = 0.5 * (
        merged["pack0.battery_bms_output_voltage"] + merged["pack1.battery_bms_output_voltage"]
    )
    merged["mean_soc_pct"] = 0.5 * (merged["pack0.battery_bms_soc"] + merged["pack1.battery_bms_soc"])
    merged["bms_field_product_power_W"] = (
        merged["pack0.battery_bms_output_voltage"] * merged["pack0.battery_bms_output_current"]
        + merged["pack1.battery_bms_output_voltage"] * merged["pack1.battery_bms_output_current"]
    )
    merged["fixed_48V_current_power_index_W"] = 48.0 * merged["total_output_current_A"]
    front = [
        "bin_epoch_ns",
        "timestamp_utc",
        "missing_bms_state",
        "state_age_s",
        "total_output_current_A",
        "mean_pack_voltage_V",
        "mean_soc_pct",
        "bms_field_product_power_W",
        "fixed_48V_current_power_index_W",
    ]
    remaining = [c for c in merged.columns if c not in front]
    published = merged[front + remaining].copy()
    for column in (
        "run_id",
        "start_epoch_ns",
        "start_utc",
        "raw_message_count",
        "last_observed_epoch_ns",
        "next_change_epoch_ns",
        "duration_to_next_change_s",
        "right_censored",
    ):
        if column in published.columns:
            published = published.drop(columns=column)
    selected_public = [
        column for column in published.columns if column.startswith(("pack0.", "pack1.", "system."))
    ]
    valid_mask = published["missing_bms_state"].eq(0)
    valid_values = published.loc[valid_mask, selected_public]
    valid_changes = valid_values.ne(valid_values.shift()).any(axis=1)
    if len(valid_changes):
        valid_changes.iloc[0] = True
    valid_bins = published.loc[valid_mask, "bin_epoch_ns"]
    run_starts = valid_bins.where(valid_changes).ffill()
    published.loc[valid_mask, "state_age_s"] = (valid_bins - run_starts) / 1e9
    published.to_csv(destination, index=False, compression={"method": "gzip", "compresslevel": 5})
    event_counts = write_bms_event_tables_from_10hz(published, destination.parent)
    logger_counts = copy_logger_event_tables(event_dir, destination.parent)
    return {
        "stream": "battery_bms",
        "ten_hz_rows": int(len(merged)),
        "first_utc": iso_utc(first_grid),
        "last_utc": iso_utc(last_grid),
        "held_value_selection_rule": (
            "for each 0.1 s public timestamp, retain the latest controller-recorded "
            "BMS state observed at or before that timestamp; repeat unchanged values"
        ),
        "output": str(destination.relative_to(ROOT)),
        **event_counts,
        **logger_counts,
    }


def build_dictionary() -> pd.DataFrame:
    rows = [
        ("timestamp_utc", "UTC timestamp at the start of each 100 ms bin", "ISO 8601", "derived"),
        ("source_timestamp_utc", "Timestamp of the retained message represented by the 10 Hz row", "ISO 8601", "observed"),
        ("source_message_count_in_bin", "Number of host-published source messages in the 100 ms bin", "count", "derived from source records"),
        ("source_duplicate_timestamp_count_in_bin", "Number of source records in the bin whose timestamp equals the preceding source record", "count", "timestamp QC"),
        ("source_decreasing_timestamp_count_in_bin", "Number of source records in the bin whose timestamp is earlier than the preceding source record", "count", "timestamp QC"),
        ("source_prevented_overwrite_count_in_bin", "Number of older source records prevented from replacing the latest-timestamp record for the bin", "count", "timestamp QC"),
        ("timestamp_qc_flag", "One when a source timestamp duplicate, decrease or prevented overwrite affects the bin", "boolean", "timestamp QC"),
        ("missing_bin", "One when no source message occurred in the bin", "boolean", "derived"),
        ("missing_bms_state", "One before the first observed BMS state on the regular grid", "boolean", "derived"),
        ("position_rad_*", "Joint position array element", "rad", "reported"),
        ("velocity_rad_s_*", "Joint velocity array element", "rad s-1", "reported"),
        ("effort_raw_*", "Effort array element; calibration/physical unit not supplied", "raw unit", "reported"),
        ("motor_current_raw_*", "Motor-current array element; encoding is condition dependent", "raw unit", "reported"),
        ("driver_voltage_V_*", "Joint-driver voltage source-subarray element; unavailable zero-filled source fields are NaN, and the 14-element subarray has no physical-joint mapping in the deposited record", "V", "reported source-subarray position when available"),
        ("temperature_C_*", "Temperature array element; unavailable zero-filled source fields are NaN in analysis-ready tables", "degC", "reported when available"),
        ("total_output_current_A", "Sum of the two BMS-reported pack currents", "A", "derived"),
        ("mean_pack_voltage_V", "Mean of the two BMS-reported pack voltages", "V", "derived"),
        ("bms_field_product_power_W", "Sum of BMS-reported pack voltage-current products", "W", "derived"),
        ("fixed_48V_current_power_index_W", "48 times total reported current; not measured power", "W", "assumption-based index"),
        ("state_age_s", "Time since the first 10 Hz row carrying the retained BMS state", "s", "derived"),
        ("bms_logger_state_runs.csv.gz", "Selected BMS states before 10 Hz binning, with first/last host timestamp and repeated-message count", "mixed", "host-message event representation"),
        ("bms_logger_change_points.csv.gz", "Initial value and every first-observed selected-field transition before 10 Hz binning", "mixed", "host-message event representation"),
    ]
    return pd.DataFrame(rows, columns=["field_pattern", "description", "unit", "provenance"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(out: Path, summaries: list[dict[str, Any]]) -> None:
    rows = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "file_manifest_sha256.csv"):
        rows.append(
            {
                "relative_path": str(path.relative_to(out)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(rows).to_csv(out / "metadata" / "file_manifest_sha256.csv", index=False)
    (out / "metadata" / "build_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


def write_readme(out: Path) -> None:
    text = """# RoboBATT 10 Hz source release

RoboBATT means Robot Battery and Actuator Telemetry Traces. This folder
contains analysis-ready 10 Hz telemetry from two robot operating conditions
and two derived current-only battery-test profiles. Each recorded platform used two
48 V, 17 Ah lithium iron phosphate packs connected in simple parallel. Battery
variables are pack-level BMS reports; no cell-level voltages are included. The
records were acquired on 3 June 2026 (Condition A) and 8 June 2026 (Condition
B). Operator-provided test metadata identify the platform in both records as
an AGIBOT G2 Pro manufactured by AGIBOT Innovation (Shanghai) Technology Co.,
Ltd. (Zhiyuan Robotics); public manufacturer literature names the product
family [AGIBOT G2](https://www.agibot.com/products/G2). The released interface contains 22 articulated channels
(five body, three head and seven per arm), and Condition B also contains eight
chassis channels. These are recorded interface channels rather than a complete
manufacturer degree-of-freedom specification. The physical robot unit,
physical battery-pack continuity and cross-date pack-index mapping are not
established by the supplied metadata. According to operator-provided metadata,
both records used previously operated packs; pack age and cycle history were
not available.

## Folder map

- `condition_a_repetitive_dual_arm/`: Condition-A BMS and 22-joint tables,
  plus pre-binning host-message and 10 Hz BMS event tables.
- `condition_b_multijoint_chassis/`: Condition-B BMS, 22-joint and eight-channel
  chassis tables, compact BMS states and field transitions.
- `derived/`: motion-cycle and macrocycle catalogues, phase curves, validation
  tables and figure source data.
- `battery_test_profiles/`: RBDC-A20 and RBDC-MC10 current commands, compact
  step tables, source seeds and provenance files.
- `metadata/`: data dictionaries, channel maps, build summaries and SHA-256
  checksums.

## Timestamp and sampling semantics

- Native message timestamps and selected source-message timestamps retain the
  recorded main-controller epoch values. In the aligned tables,
  `bin_epoch_ns` and `timestamp_utc` identify derived UTC-aligned 100 ms bin
  starts. No calendar-time offset, anonymization or transformation is applied.
  A distinct BMS-response timestamp is unavailable.

- Joint and chassis files retain the last actually published message in each
  100 ms bin. Empty bins are present and marked by `missing_bin=1`.
- The acquisition configuration sets the robot main controller to poll and
  record BMS-reported values every 100 ms. The 10 Hz label therefore denotes
  the configured controller-side cadence, not internal BMS sensing bandwidth.
- The higher-cadence host carrier republishes the most recent two-pack state
  and contains no BMS response counter, update flag or source timestamp. A new
  numerically unchanged response cannot be distinguished from a cached
  republication.
- `battery_bms_10hz_zoh.csv.gz` is the authoritative public battery sequence on
  the configured 10 Hz controller grid. The `zoh` suffix documents that an
  unchanged reported value remains held on adjacent rows; it does not denote
  interpolation or reconstruction of an unmeasured analogue waveform. The
  table preserves the reported 0.5 V voltage grid and 0.1 A current grid. The
  release convention assigns positive current
  to discharge, consistent with the overall BMS-reported SOC decrease; vendor
  sign documentation was not supplied.
- `bms_logger_change_points.csv.gz` and `bms_logger_state_runs.csv.gz` preserve
  every selected-field transition first observed in the pre-binning host
  message sequence and the count of repeated messages in each state run. They
  omit individual timestamps inside unchanged runs and are therefore
  complete for selected-field transitions and count-preserving, but not
  message-timestamp complete.
- `bms_10hz_*` files are optional lossless run-length and change-point encodings
  of the authoritative 10 Hz table. Expanding them is a storage-integrity
  operation, not signal reconstruction.
- In the complete repository, Figure 2 combines this 10 Hz BMS layer with
  deterministic native-cadence motor windows, and Figure 3 quantifies motor
  cadence and native-to-10 Hz peak retention. No signal is interpolated for
  either figure.

## Complete records and analysis windows

The condition folders retain the complete deposited 10 Hz intervals, including
setup and terminal-disconnect context. Manuscript summaries, figures and cycle
catalogues use the fixed clean-analysis bounds in
`metadata/condition_summary_10hz.csv`. In Condition A, a terminal pack-0 value
of 4.0 V lies outside the clean-analysis window and must not be interpreted as
an in-operation pack voltage. Summary tables identify their scope explicitly.

## Conditions

- Condition A: unloaded counter-phase dual-arm repeated motion. The two arms
  move in opposite directions; all 14 arm position channels vary while body and
  head channels remain effectively stationary.
- Condition B: operator-provided test metadata describe an unloaded repeated multijoint routine
  in which all 22
  articulated motors participate, with a telemetry-derived periodic macrocycle near
  116.2 s and internal movement bouts separated by roughly 20-30 s. Median
  within-macrocycle angular excursions are 0.14-1.18 rad for the five body
  channels and 0.83-3.00 rad for the 14 arm channels; the largest head-channel
  90th-percentile range is 0.0025 rad. Thus, participation in the protocol does
  not imply a large resolved angle change in every channel. Four chassis
  `joint2` channels vary by 24-31 raw units per median macrocycle; the four
  `joint1` channels remain at or below 0.0018 raw units. Exact controller
  subtask labels are not inferred.

## Derived current-only test profiles

- `RBDC-A20` repeats a 61.0 s Condition-A seed containing 23 complete
  arm cycles twenty times, giving 20.33 min of total-system current demand.
- `RBDC-MC10` repeats one measured 116.8 s Condition-B macrocycle ten times,
  giving 19.47 min of total-system current demand.
- Cycler command files contain time and current only. They encode the
  controller-recorded BMS-current staircase on a 0.1 s command grid, not an
  independently measured motor-bus waveform. No physical cycler execution or
  command-tracking validation is included. Voltage is a monitored response of
  the battery under test and is not a command.

## Interpretation limits

- The 10 Hz rate denotes the configured main-controller polling and recording
  cadence; it is not a specification of the BMS sensing, filtering or caching
  implementation.
- BMS voltage-current products are derived fields, not wattmeter measurements.
- Joint and chassis `motor_current_raw_*` values retain raw units because an
  independent engineering calibration was not supplied.
- Pack-level SOC is a BMS-reported device estimate, not independently measured
  ground truth.
- BMS-reported SOH was 92% and 93% in Condition A and 94% and 94% in
  Condition B. These run-local values do not establish an SOH increase because
  physical pack identity, BMS algorithm state and calibration are not known.
  The release must not be interpreted as an ageing experiment.
- Joint effort and motor-current fields cannot be converted to mechanical or
  electrical motor power without independent calibration.
- Pack 0 and pack 1 are run-local positions in the two-entry `battery_states`
  array. Their order is stable within each file; physical identity and
  cross-condition continuity are not documented.
- This script creates the 10 Hz alignment layer. The companion
  `build_native_motor_release.py` output preserves every numeric motor record
  and source timestamp in compressed HDF5; original verbose JSON envelopes are
  not required for public motor-data reuse.

## Licenses

Data, metadata, documentation, derived tables, battery-test profiles and
publication figures are released under CC BY 4.0. Code is released under the
MIT License. The top-level license files define the scope.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and args.force:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata").mkdir(exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for condition_id, config in CONDITIONS.items():
        condition_dir = out / condition_id
        condition_dir.mkdir(parents=True, exist_ok=True)
        event_dir: Path = config["event_dir"]
        summaries.append(build_bms_10hz(event_dir, condition_dir / "battery_bms_10hz_zoh.csv.gz"))

        summaries.append(
            downsample_last_message(
                config["joint"],
                condition_dir / "joint_state_10hz_last_message.csv.gz",
                JOINT_FIELDS,
                out / "metadata" / f"{condition_id}_joint_channel_map.csv",
                f"{condition_id}.joint_state",
                config["unavailable_joint_fields"],
            )
        )
        if config["chassis"] is not None:
            summaries.append(
                downsample_last_message(
                    config["chassis"],
                    condition_dir / "chassis_state_10hz_last_message.csv.gz",
                    CHASSIS_FIELDS,
                    out / "metadata" / f"{condition_id}_chassis_channel_map.csv",
                    f"{condition_id}.chassis_state",
                )
            )

    build_dictionary().to_csv(out / "metadata" / "data_dictionary.csv", index=False)
    write_readme(out)
    write_manifest(out, summaries)
    print(json.dumps({"output": str(out), "streams": summaries}, indent=2))


if __name__ == "__main__":
    main()
