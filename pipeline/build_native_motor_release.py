#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Build a compact native-cadence release of robot joint-drive telemetry.

The source JSON Lines are converted numerically without temporal resampling.
Invariant channel names are stored once per HDF5 file instead of once per row.
The script also audits timestamp cadence, value transitions and the information
lost when selecting the latest controller message in each 100 ms bin.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

try:
    import ujson as json_loader
except ImportError:  # pragma: no cover - standard-library fallback
    json_loader = json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "analysis_outputs" / "native_motor_telemetry"


@dataclass(frozen=True)
class StreamSpec:
    stream_id: str
    source: Path
    output_name: str
    nominal_cadence_label: str


STREAMS = (
    StreamSpec(
        "condition_a_joint",
        ROOT / "joint_state.json",
        "condition_a_joint_state_native.h5",
        "native controller-message telemetry; observed cadence is quantified in metadata",
    ),
    StreamSpec(
        "condition_b_joint",
        ROOT / "new_data 2" / "joint_state.json",
        "condition_b_joint_state_native.h5",
        "native controller-message telemetry; observed cadence is quantified in metadata",
    ),
    StreamSpec(
        "condition_b_chassis",
        ROOT / "new_data 2" / "chassis_joint_status.json",
        "condition_b_chassis_state_native.h5",
        "native controller-message telemetry; observed cadence is quantified in metadata",
    ),
)

SIGNAL_FIELDS = (
    "position",
    "velocity",
    "effort",
    "motor_current",
    "motor_velocity",
    "motor_position",
    "temperature",
    "voltage",
    "driver_state",
    "error_code",
    "mode",
)

INTEGER_FIELDS = {"driver_state", "error_code", "mode"}
BATCH_ROWS = 4096


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp_ns(record: dict[str, Any]) -> int:
    stamp = record["header"]["stamp"]
    return int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])


def first_record(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("{"):
                return json_loader.loads(line)
    raise ValueError(f"No JSON record found in {path}")


def create_datasets(
    output: h5py.File, record: dict[str, Any]
) -> tuple[dict[str, h5py.Dataset], dict[str, int]]:
    widths = {field: len(record[field]) for field in SIGNAL_FIELDS if field in record}
    datasets: dict[str, h5py.Dataset] = {
        "timestamp_ns": output.create_dataset(
            "timestamp_ns",
            shape=(0,),
            maxshape=(None,),
            chunks=(32768,),
            dtype=np.int64,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
        )
    }
    signals = output.create_group("signals")
    for field, width in widths.items():
        dtype = np.int64 if field in INTEGER_FIELDS else np.float64
        datasets[field] = signals.create_dataset(
            field,
            shape=(0, width),
            maxshape=(None, width),
            chunks=(BATCH_ROWS, width),
            dtype=dtype,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
        )
    string_dtype = h5py.string_dtype(encoding="utf-8")
    output.create_dataset(
        "channel_names",
        data=np.asarray(record["name"], dtype=object),
        dtype=string_dtype,
    )
    apply_channel_axis_metadata(output)
    return datasets, widths


def apply_channel_axis_metadata(handle: h5py.File) -> None:
    """Describe whether each signal axis is keyed by ``channel_names``."""
    channel_count = int(len(handle["channel_names"]))
    for field, dataset in handle["signals"].items():
        width = int(dataset.shape[1])
        dataset.attrs["signal_width"] = width
        if width == channel_count:
            dataset.attrs["column_mapping"] = (
                "exact_positional_match_to_channel_names"
            )
            dataset.attrs["mapping_reference"] = "/channel_names"
        else:
            dataset.attrs["column_mapping"] = "source_subarray_position_only"
            dataset.attrs["mapping_reference"] = (
                "no physical-channel mapping is encoded in the deposited source record"
            )


def append_batch(
    datasets: dict[str, h5py.Dataset],
    widths: dict[str, int],
    timestamps: list[int],
    values: dict[str, list[list[float | int]]],
    start: int,
) -> None:
    count = len(timestamps)
    stop = start + count
    datasets["timestamp_ns"].resize((stop,))
    datasets["timestamp_ns"][start:stop] = np.asarray(timestamps, dtype=np.int64)
    for field, width in widths.items():
        dataset = datasets[field]
        dataset.resize((stop, width))
        dtype = np.int64 if field in INTEGER_FIELDS else np.float64
        dataset[start:stop, :] = np.asarray(values[field], dtype=dtype)


def quantiles(values: np.ndarray, probabilities: tuple[float, ...]) -> list[float]:
    if values.size == 0:
        return [float("nan")] * len(probabilities)
    return [float(x) for x in np.quantile(values, probabilities)]


def audit_hdf5(
    path: Path,
    stream_id: str,
    source_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    with h5py.File(path, "r") as handle:
        timestamps = handle["timestamp_ns"][:]
        rows = int(timestamps.size)
        duration_s = float((timestamps[-1] - timestamps[0]) / 1e9)
        intervals_ns = np.diff(timestamps)
        positive_ms = intervals_ns[intervals_ns > 0].astype(np.float64) / 1e6
        p01_ms, median_ms, p99_ms = quantiles(positive_ms, (0.01, 0.5, 0.99))
        rate_hz = float((rows - 1) / duration_s)

        current = handle["signals/motor_current"]
        velocity = handle["signals/velocity"]
        bins = timestamps // 100_000_000
        latest_10hz = np.r_[np.flatnonzero(np.diff(bins) != 0), rows - 1]

        native_load = np.empty(rows, dtype=np.float64)
        native_speed = np.empty(rows, dtype=np.float64)
        native_current_peak = np.zeros(current.shape[1], dtype=np.float64)
        current_10hz = np.empty(
            (latest_10hz.size, current.shape[1]), dtype=np.float64
        )
        velocity_10hz = np.empty(
            (latest_10hz.size, velocity.shape[1]), dtype=np.float64
        )
        transition_counts = {
            field: np.zeros(handle[f"signals/{field}"].shape[1], dtype=np.int64)
            for field in ("motor_current", "position", "velocity")
        }
        array_transition_counts = {field: 0 for field in transition_counts}
        previous_values: dict[str, np.ndarray] = {}
        for start in range(0, rows, 100_000):
            stop = min(rows, start + 100_000)
            current_block = np.asarray(current[start:stop, :], dtype=np.float64)
            velocity_block = np.asarray(velocity[start:stop, :], dtype=np.float64)
            position_block = np.asarray(
                handle["signals/position"][start:stop, :], dtype=np.float64
            )
            native_load[start:stop] = np.abs(current_block).sum(axis=1)
            native_speed[start:stop] = np.sqrt(np.mean(velocity_block**2, axis=1))
            native_current_peak = np.maximum(
                native_current_peak, np.max(np.abs(current_block), axis=0)
            )
            ten_hz_start = int(np.searchsorted(latest_10hz, start, side="left"))
            ten_hz_stop = int(np.searchsorted(latest_10hz, stop, side="left"))
            local_indices = latest_10hz[ten_hz_start:ten_hz_stop] - start
            current_10hz[ten_hz_start:ten_hz_stop, :] = current_block[local_indices]
            velocity_10hz[ten_hz_start:ten_hz_stop, :] = velocity_block[
                local_indices
            ]

            for field, block in (
                ("motor_current", current_block),
                ("position", position_block),
                ("velocity", velocity_block),
            ):
                if field in previous_values:
                    comparison = np.vstack((previous_values[field], block))
                    changed = comparison[1:, :] != comparison[:-1, :]
                else:
                    changed = block[1:, :] != block[:-1, :]
                transition_counts[field] += changed.sum(axis=0, dtype=np.int64)
                array_transition_counts[field] += int(np.any(changed, axis=1).sum())
                previous_values[field] = block[-1:, :]
        load_10hz = np.abs(current_10hz).sum(axis=1)
        speed_10hz = np.sqrt(np.mean(velocity_10hz**2, axis=1))
        current_peak_10hz = np.max(np.abs(current_10hz), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            channel_peak_loss = 100.0 * (
                1.0 - current_peak_10hz / native_current_peak
            )
        finite_loss = channel_peak_loss[np.isfinite(channel_peak_loss)]

        retention = {
            "stream_id": stream_id,
            "native_rows": rows,
            "latest_message_10hz_rows": int(latest_10hz.size),
            "native_sum_abs_motor_current_peak_raw": float(native_load.max()),
            "ten_hz_sum_abs_motor_current_peak_raw": float(load_10hz.max()),
            "aggregate_peak_loss_pct": float(
                100.0 * (1.0 - load_10hz.max() / native_load.max())
            ),
            "native_sum_abs_motor_current_p99_raw": float(
                np.quantile(native_load, 0.99)
            ),
            "ten_hz_sum_abs_motor_current_p99_raw": float(
                np.quantile(load_10hz, 0.99)
            ),
            "channel_peak_loss_median_pct": float(np.median(finite_loss)),
            "channel_peak_loss_p90_pct": float(np.quantile(finite_loss, 0.9)),
            "channel_peak_loss_max_pct": float(np.max(finite_loss)),
            "native_velocity_rms_across_channels_peak": float(native_speed.max()),
            "ten_hz_velocity_rms_across_channels_peak": float(speed_10hz.max()),
            "velocity_peak_loss_pct": float(
                100.0 * (1.0 - speed_10hz.max() / native_speed.max())
            ),
            "selection_rule": "latest timestamped controller message in each 100 ms bin",
        }

        channel_rows: list[dict[str, Any]] = []
        names = [
            item.decode("utf-8") if isinstance(item, bytes) else str(item)
            for item in handle["channel_names"][:]
        ]
        for field, counts in transition_counts.items():
            for index, count in enumerate(counts):
                name = names[index] if index < len(names) else f"field_index_{index}"
                native_peak = (
                    float(native_current_peak[index])
                    if field == "motor_current"
                    else float("nan")
                )
                ten_hz_peak = (
                    float(current_peak_10hz[index])
                    if field == "motor_current"
                    else float("nan")
                )
                peak_loss = (
                    float(channel_peak_loss[index])
                    if field == "motor_current"
                    else float("nan")
                )
                channel_rows.append(
                    {
                        "stream_id": stream_id,
                        "field": field,
                        "channel_index_0_based": index,
                        "channel_name": name,
                        "value_transition_count": int(count),
                        "value_transition_fraction": float(count / max(rows - 1, 1)),
                        "observed_value_transition_rate_hz": float(count / duration_s),
                        "native_absolute_peak_raw": native_peak,
                        "latest_message_10hz_absolute_peak_raw": ten_hz_peak,
                        "native_to_10hz_peak_loss_pct": peak_loss,
                    }
                )

        summary = {
            "stream_id": stream_id,
            "source_records": rows,
            "first_timestamp_ns": int(timestamps[0]),
            "last_timestamp_ns": int(timestamps[-1]),
            "duration_s": duration_s,
            "mean_controller_message_rate_hz": rate_hz,
            "positive_interval_p01_ms": p01_ms,
            "positive_interval_median_ms": median_ms,
            "positive_interval_p99_ms": p99_ms,
            "duplicate_timestamp_count": int(np.sum(intervals_ns == 0)),
            "decreasing_timestamp_count": int(np.sum(intervals_ns < 0)),
            "maximum_message_gap_s": float(np.max(intervals_ns) / 1e9),
            "motor_current_array_transition_fraction": float(
                array_transition_counts["motor_current"] / max(rows - 1, 1)
            ),
            "position_array_transition_fraction": float(
                array_transition_counts["position"] / max(rows - 1, 1)
            ),
            "source_bytes": source_bytes,
            "hdf5_bytes": path.stat().st_size,
            "numeric_compression_ratio": float(source_bytes / path.stat().st_size),
            "hdf5_file": path.name,
            "interpretation": "controller message/header cadence; internal drive-sensor sampling rate is not identified",
        }
    return summary, channel_rows, retention


def convert_stream(spec: StreamSpec, output_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    output_path = output_dir / spec.output_name
    if output_path.exists():
        with h5py.File(output_path, "r+") as existing:
            complete = int(existing.attrs.get("source_record_count", 0)) == int(
                existing["timestamp_ns"].shape[0]
            )
            matching_stream = existing.attrs.get("stream_id", "") == spec.stream_id
            if complete and matching_stream:
                existing.attrs["cadence_description"] = spec.nominal_cadence_label
                apply_channel_axis_metadata(existing)
        if complete and matching_stream:
            print(f"  Reusing complete HDF5 file: {output_path.name}", flush=True)
            return audit_hdf5(
                output_path,
                spec.stream_id,
                spec.source.stat().st_size,
            )

    initial = first_record(spec.source)
    expected_names = tuple(initial["name"])

    with h5py.File(output_path, "w") as handle:
        handle.attrs["stream_id"] = spec.stream_id
        handle.attrs["source_file"] = spec.source.relative_to(ROOT).as_posix()
        handle.attrs["cadence_description"] = spec.nominal_cadence_label
        handle.attrs["temporal_processing"] = "none; source message order and timestamps retained"
        handle.attrs["value_processing"] = "numeric JSON values stored as float64 or int64 without resampling"
        datasets, widths = create_datasets(handle, initial)
        timestamps: list[int] = []
        values = {field: [] for field in widths}
        written = 0

        with spec.source.open("r", encoding="utf-8", errors="replace") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.startswith("{"):
                    continue
                record = json_loader.loads(line)
                if tuple(record["name"]) != expected_names:
                    raise ValueError(
                        f"Channel-name order changed in {spec.source} at line {line_number}"
                    )
                timestamps.append(timestamp_ns(record))
                for field, width in widths.items():
                    field_values = record[field]
                    if len(field_values) != width:
                        raise ValueError(
                            f"{field} width changed in {spec.source} at line {line_number}"
                        )
                    values[field].append(field_values)

                if len(timestamps) >= BATCH_ROWS:
                    append_batch(datasets, widths, timestamps, values, written)
                    written += len(timestamps)
                    timestamps.clear()
                    for field in values:
                        values[field].clear()

        if timestamps:
            append_batch(datasets, widths, timestamps, values, written)
            written += len(timestamps)
        handle.attrs["source_record_count"] = written

    return audit_hdf5(
        output_path,
        spec.stream_id,
        spec.source.stat().st_size,
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(output_dir: Path, summaries: list[dict[str, Any]], channel_rows: list[dict[str, Any]], retention: list[dict[str, Any]]) -> None:
    metadata = output_dir / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    write_csv(metadata / "native_motor_stream_summary.csv", summaries)
    write_csv(metadata / "native_motor_channel_transition_summary.csv", channel_rows)
    write_csv(metadata / "native_to_10hz_information_retention.csv", retention)

    signal_map_rows: list[dict[str, Any]] = []
    for summary in summaries:
        stream_id = str(summary["stream_id"])
        hdf5_file = str(summary["hdf5_file"])
        with h5py.File(output_dir / hdf5_file, "r") as handle:
            names = [
                item.decode("utf-8") if isinstance(item, bytes) else str(item)
                for item in handle["channel_names"][:]
            ]
            for signal, dataset in sorted(handle["signals"].items()):
                width = int(dataset.shape[1])
                exact = width == len(names)
                for column in range(width):
                    signal_map_rows.append(
                        {
                            "stream_id": stream_id,
                            "hdf5_file": hdf5_file,
                            "signal": signal,
                            "hdf5_path": f"signals/{signal}",
                            "signal_width": width,
                            "signal_column_0_based": column,
                            "mapping_status": (
                                "exact_positional_match_to_channel_names"
                                if exact
                                else "source_subarray_position_only"
                            ),
                            "mapped_channel_index_0_based": column if exact else "",
                            "mapped_channel_name": names[column] if exact else "",
                            "interpretation": (
                                "Column maps exactly to channel_names at the same index."
                                if exact
                                else "The source array is narrower than channel_names; its physical-channel mapping is not established by the deposited record."
                            ),
                        }
                    )
    write_csv(metadata / "native_motor_signal_channel_map.csv", signal_map_rows)

    field_rows = [
        {
            "hdf5_path": "timestamp_ns",
            "stored_type": "int64",
            "unit": "ns since Unix epoch",
            "description": "Source controller message-header timestamp; no resampling applied",
            "calibration_status": "software clock",
            "channel_axis_semantics": "not applicable",
            "mapping_reference": "not applicable",
        },
        {
            "hdf5_path": "channel_names",
            "stored_type": "UTF-8 string",
            "unit": "not applicable",
            "description": "Invariant source channel names in array order",
            "calibration_status": "source identifiers",
            "channel_axis_semantics": "reference axis for signals whose width equals this array length",
            "mapping_reference": "metadata/native_motor_signal_channel_map.csv",
        },
    ]
    definitions = {
        "position": ("rad", "Reported joint position"),
        "velocity": ("rad s-1", "Reported joint velocity"),
        "effort": ("source-field raw unit", "Reported effort; torque calibration not supplied"),
        "motor_current": ("source-field raw unit", "Reported motor-current field; encoding is condition dependent"),
        "motor_velocity": ("rad s-1", "Reported motor velocity"),
        "motor_position": ("rad", "Reported motor position"),
        "temperature": ("degree C", "Reported drive temperature; zero placeholders may be present"),
        "voltage": ("V", "Reported controller-side drive voltage; channel coverage is source dependent"),
        "driver_state": ("raw code", "Vendor driver-state code"),
        "error_code": ("raw code", "Vendor error code"),
        "mode": ("raw code", "Vendor mode code"),
    }
    for field, (unit, description) in definitions.items():
        field_rows.append(
            {
                "hdf5_path": f"signals/{field}",
                "stored_type": "int64" if field in INTEGER_FIELDS else "float64",
                "unit": unit,
                "description": description,
                "calibration_status": "reported source field; consult condition-specific limitations",
                "channel_axis_semantics": "stream-specific; do not assume every signal uses channel_names",
                "mapping_reference": "metadata/native_motor_signal_channel_map.csv",
            }
        )
    write_csv(metadata / "native_motor_field_dictionary.csv", field_rows)

    readme = """# Native joint-drive telemetry

This directory contains controller-recorded joint-drive and chassis streams at
their native message cadence. No temporal resampling is applied:

- `condition_a_joint_state_native.h5`: 22 articulated channels.
- `condition_b_joint_state_native.h5`: 22 articulated channels.
- `condition_b_chassis_state_native.h5`: eight chassis channels.

Each HDF5 file stores `timestamp_ns`, one invariant `channel_names` array and
numeric source arrays under `signals/`. Gzip compression, byte shuffling and
Fletcher32 chunk checks are enabled. The files preserve source timestamps and
numeric values but remove repeated JSON keys and channel-name strings.
Integer epoch-nanosecond values are retained from the source message headers;
no timestamp offset, anonymization or calendar-time transformation is applied.

Signal widths are source-field properties. Arrays whose width equals the
`channel_names` length map positionally to that array. The 14-column
`driver_state`, `temperature` or `voltage` source subarrays in the joint files
are not keyed by the 22-name array in the deposited records; their columns are
therefore documented only as source-subarray positions and are not assigned to
physical joints. Exact stream/signal mappings are listed in
`metadata/native_motor_signal_channel_map.csv` and repeated as HDF5 dataset
attributes.

Observed message intervals and rates are reported in
`metadata/native_motor_stream_summary.csv`. They describe controller
message-header cadence, not internal ADC or drive-sensor sampling rates.
`motor_current` and
`effort` remain in source-field raw units because vendor calibration was not
available; Condition-B arm motor-current encoding differs from Condition A.

The `metadata/` directory gives stream timing, signal-axis mappings,
channel-level value-transition rates, native-to-10 Hz information-retention
checks, a field dictionary and SHA-256 checksums. Use the separate 10 Hz aligned
release for direct fusion with the BMS tables.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    manifest_rows = []
    for path in sorted(item for item in output_dir.rglob("*") if item.is_file()):
        if path.name in {"MANIFEST_SHA256.csv", "validation_report.json"}:
            continue
        manifest_rows.append(
            {
                "relative_path": path.relative_to(output_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    write_csv(metadata / "MANIFEST_SHA256.csv", manifest_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    channel_rows: list[dict[str, Any]] = []
    retention_rows: list[dict[str, Any]] = []
    for spec in STREAMS:
        print(f"Converting {spec.stream_id}: {spec.source}", flush=True)
        summary, channels, retention = convert_stream(spec, output_dir)
        summaries.append(summary)
        channel_rows.extend(channels)
        retention_rows.append(retention)
        print(
            f"  {summary['source_records']:,} rows, "
            f"{summary['mean_controller_message_rate_hz']:.3f} Hz, "
            f"{summary['hdf5_bytes'] / 1e9:.2f} GB HDF5",
            flush=True,
        )
    write_metadata(output_dir, summaries, channel_rows, retention_rows)
    print(f"Wrote native motor release to {output_dir}")


if __name__ == "__main__":
    main()
