#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Validate the deposited native-cadence motor telemetry release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


EXPECTED = {
    "condition_a_joint": {
        "file": "condition_a_joint_state_native.h5",
        "rows": 1_620_755,
        "channels": 22,
        "rate_range_hz": (99.9, 100.1),
    },
    "condition_b_joint": {
        "file": "condition_b_joint_state_native.h5",
        "rows": 1_567_419,
        "channels": 22,
        "rate_range_hz": (99.8, 100.2),
    },
    "condition_b_chassis": {
        "file": "condition_b_chassis_state_native.h5",
        "rows": 3_133_983,
        "channels": 8,
        "rate_range_hz": (199.8, 200.2),
    },
}

EXPECTED_SIGNAL_WIDTHS = {
    "condition_a_joint": {
        "driver_state": 14,
        "effort": 22,
        "error_code": 22,
        "mode": 22,
        "motor_current": 22,
        "motor_position": 22,
        "motor_velocity": 22,
        "position": 22,
        "temperature": 14,
        "velocity": 22,
        "voltage": 14,
    },
    "condition_b_joint": {
        "driver_state": 14,
        "effort": 22,
        "error_code": 22,
        "mode": 22,
        "motor_current": 22,
        "motor_position": 22,
        "motor_velocity": 22,
        "position": 22,
        "temperature": 22,
        "velocity": 22,
        "voltage": 14,
    },
    "condition_b_chassis": {
        "effort": 8,
        "error_code": 8,
        "mode": 8,
        "motor_current": 8,
        "motor_position": 8,
        "motor_velocity": 8,
        "position": 8,
        "temperature": 8,
        "velocity": 8,
    },
}

ROW_ALIGNED_SIGNALS = {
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
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csv_by_key(path: Path, key: str) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def validate_stream(root: Path, stream_id: str, expected: dict[str, object]) -> dict[str, object]:
    path = root / str(expected["file"])
    if not path.is_file():
        raise AssertionError(f"Missing native HDF5 file: {path}")

    with h5py.File(path, "r") as handle:
        if str(handle.attrs["stream_id"]) != stream_id:
            raise AssertionError(f"Unexpected stream_id in {path.name}")
        timestamps = np.asarray(handle["timestamp_ns"][:], dtype=np.int64)
        rows = int(timestamps.size)
        if rows != int(expected["rows"]):
            raise AssertionError(f"{path.name}: {rows} rows, expected {expected['rows']}")
        if int(handle.attrs["source_record_count"]) != rows:
            raise AssertionError(f"{path.name}: source_record_count mismatch")
        if len(handle["channel_names"]) != int(expected["channels"]):
            raise AssertionError(f"{path.name}: channel-name count mismatch")
        if len(set(map(str, handle["channel_names"].asstr()[:]))) != int(expected["channels"]):
            raise AssertionError(f"{path.name}: channel names are not unique")

        intervals = np.diff(timestamps)
        decreasing = int(np.sum(intervals < 0))
        duplicate = int(np.sum(intervals == 0))
        if decreasing:
            raise AssertionError(f"{path.name}: {decreasing} decreasing timestamps")
        duration_s = float((timestamps[-1] - timestamps[0]) / 1e9)
        mean_rate_hz = float((rows - 1) / duration_s)
        low, high = expected["rate_range_hz"]  # type: ignore[misc]
        if not float(low) <= mean_rate_hz <= float(high):
            raise AssertionError(f"{path.name}: unexpected rate {mean_rate_hz:.6f} Hz")

        signal_names = set(handle["signals"].keys())
        required = {"position", "velocity", "effort", "motor_current"}
        if not required.issubset(signal_names):
            raise AssertionError(f"{path.name}: missing required signals {required - signal_names}")
        if signal_names != set(EXPECTED_SIGNAL_WIDTHS[stream_id]):
            raise AssertionError(f"{path.name}: unexpected signal set")
        channel_names = list(map(str, handle["channel_names"].asstr()[:]))
        for name in signal_names:
            if name not in ROW_ALIGNED_SIGNALS:
                raise AssertionError(f"{path.name}: undocumented signal {name}")
            dataset = handle[f"signals/{name}"]
            if dataset.ndim != 2 or dataset.shape[0] != rows:
                raise AssertionError(f"{path.name}: invalid shape for signals/{name}")
            if dataset.shape[1] <= 0:
                raise AssertionError(f"{path.name}: empty signal width for {name}")
            expected_width = EXPECTED_SIGNAL_WIDTHS[stream_id][name]
            if int(dataset.shape[1]) != expected_width:
                raise AssertionError(
                    f"{path.name}: signals/{name} width {dataset.shape[1]}, expected {expected_width}"
                )
            expected_mapping = (
                "exact_positional_match_to_channel_names"
                if expected_width == len(channel_names)
                else "source_subarray_position_only"
            )
            if str(dataset.attrs.get("column_mapping", "")) != expected_mapping:
                raise AssertionError(
                    f"{path.name}: signals/{name} has missing or incorrect column mapping metadata"
                )
            # Reading deterministic edge rows exercises decompression and Fletcher32.
            sample = dataset[[0, rows // 2, rows - 1], :]
            if np.issubdtype(dataset.dtype, np.floating) and not np.isfinite(sample).all():
                raise AssertionError(f"{path.name}: non-finite sampled values in {name}")

    return {
        "stream_id": stream_id,
        "file": path.name,
        "rows": rows,
        "mean_controller_message_rate_hz": mean_rate_hz,
        "duplicate_timestamp_count": duplicate,
        "decreasing_timestamp_count": decreasing,
        "status": "pass",
    }


def validate_signal_channel_map(root: Path) -> dict[str, object]:
    path = root / "metadata" / "native_motor_signal_channel_map.csv"
    if not path.is_file():
        raise AssertionError(f"Missing signal-channel map: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    expected_rows = sum(
        width
        for widths in EXPECTED_SIGNAL_WIDTHS.values()
        for width in widths.values()
    )
    if len(rows) != expected_rows:
        raise AssertionError(
            f"Signal-channel map has {len(rows)} rows, expected {expected_rows}"
        )

    keyed = {
        (row["stream_id"], row["signal"], int(row["signal_column_0_based"])): row
        for row in rows
    }
    for stream_id, widths in EXPECTED_SIGNAL_WIDTHS.items():
        hdf5_path = root / str(EXPECTED[stream_id]["file"])
        with h5py.File(hdf5_path, "r") as handle:
            names = list(map(str, handle["channel_names"].asstr()[:]))
        for signal, width in widths.items():
            exact = width == len(names)
            for column in range(width):
                row = keyed[(stream_id, signal, column)]
                expected_status = (
                    "exact_positional_match_to_channel_names"
                    if exact
                    else "source_subarray_position_only"
                )
                if row["mapping_status"] != expected_status:
                    raise AssertionError(
                        f"Incorrect map status for {stream_id}/{signal}/{column}"
                    )
                if exact:
                    if int(row["mapped_channel_index_0_based"]) != column:
                        raise AssertionError("Mapped channel index mismatch")
                    if row["mapped_channel_name"] != names[column]:
                        raise AssertionError("Mapped channel name mismatch")
                elif row["mapped_channel_index_0_based"] or row["mapped_channel_name"]:
                    raise AssertionError(
                        "Narrow source subarray was assigned an unsupported physical-channel mapping"
                    )
    return {
        "rows": len(rows),
        "exact_mapping_rows": sum(
            row["mapping_status"] == "exact_positional_match_to_channel_names"
            for row in rows
        ),
        "source_subarray_position_only_rows": sum(
            row["mapping_status"] == "source_subarray_position_only" for row in rows
        ),
        "status": "pass",
    }


def validate_native_manifest(root: Path) -> int:
    manifest = root / "metadata" / "MANIFEST_SHA256.csv"
    checked = 0
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = root / row["relative_path"]
            if not path.is_file():
                raise AssertionError(f"Manifest file missing: {path}")
            if path.stat().st_size != int(row["bytes"]):
                raise AssertionError(f"Manifest size mismatch: {path}")
            if sha256(path) != row["sha256"]:
                raise AssertionError(f"Manifest digest mismatch: {path}")
            checked += 1
    return checked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    native = root / "native_motor_telemetry"
    if not native.is_dir() and root.name == "native_motor_telemetry":
        native = root
    if not native.is_dir():
        raise FileNotFoundError(native)

    summary = load_csv_by_key(
        native / "metadata" / "native_motor_stream_summary.csv", "stream_id"
    )
    retention = load_csv_by_key(
        native / "metadata" / "native_to_10hz_information_retention.csv", "stream_id"
    )
    results = []
    for stream_id, expected in EXPECTED.items():
        result = validate_stream(native, stream_id, expected)
        if int(summary[stream_id]["source_records"]) != result["rows"]:
            raise AssertionError(f"{stream_id}: metadata row-count mismatch")
        reported_rate = float(summary[stream_id]["mean_controller_message_rate_hz"])
        if not np.isclose(reported_rate, result["mean_controller_message_rate_hz"], atol=1e-9):
            raise AssertionError(f"{stream_id}: metadata rate mismatch")
        if int(retention[stream_id]["native_rows"]) != result["rows"]:
            raise AssertionError(f"{stream_id}: retention row-count mismatch")
        results.append(result)

    signal_channel_map = validate_signal_channel_map(native)

    checksum_files = 0 if args.skip_checksums else validate_native_manifest(native)
    report = {
        "status": "pass",
        "native_root": str(native),
        "streams": results,
        "signal_channel_map": signal_channel_map,
        "native_manifest_files_checked": checksum_files,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
