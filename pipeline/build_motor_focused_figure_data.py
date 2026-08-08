#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Create compact source tables for the motor-focused manuscript figures."""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "analysis_outputs" / "native_motor_telemetry"
DATASET = ROOT / "analysis_outputs" / "submission_dataset_10hz"
DERIVED = DATASET / "derived"
METADATA = DATASET / "metadata"

STREAM_FILES = {
    "condition_a_joint": NATIVE / "condition_a_joint_state_native.h5",
    "condition_b_joint": NATIVE / "condition_b_joint_state_native.h5",
    "condition_b_chassis": NATIVE / "condition_b_chassis_state_native.h5",
}


def utc_to_ns(value: str) -> int:
    return int(pd.Timestamp(value).value)


def source_window(
    path: Path,
    start_ns: int,
    duration_s: float,
    position_indices: tuple[int, ...],
) -> pd.DataFrame:
    stop_ns = start_ns + round(duration_s * 1e9)
    with h5py.File(path, "r") as handle:
        timestamps = handle["timestamp_ns"][:]
        start = int(np.searchsorted(timestamps, start_ns, side="left"))
        stop = int(np.searchsorted(timestamps, stop_ns, side="right"))
        selected_timestamps = timestamps[start:stop]
        current = np.asarray(handle["signals/motor_current"][start:stop, :])
        velocity = np.asarray(handle["signals/velocity"][start:stop, :])
        position = np.asarray(handle["signals/position"][start:stop, :])
        names = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in handle["channel_names"][:]
        ]
    result = pd.DataFrame(
        {
            "timestamp_ns": selected_timestamps,
            "elapsed_s": (selected_timestamps - selected_timestamps[0]) / 1e9,
            "sum_abs_motor_current_raw": np.abs(current).sum(axis=1),
            "velocity_rms_across_channels": np.sqrt(np.mean(velocity**2, axis=1)),
        }
    )
    for index in position_indices:
        short_name = names[index].split("_", 1)[-1]
        result[f"position_{short_name}_rad"] = position[:, index]
    return result


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(METADATA / "condition_summary_10hz.csv")
    windows = {"A": 12.0, "B": 20.0}
    midpoints: dict[str, int] = {}
    for condition in ("A", "B"):
        row = summary.loc[summary["condition_id"].eq(condition)].iloc[0]
        clean_start = utc_to_ns(row["clean_start_utc"])
        clean_end = utc_to_ns(row["clean_end_utc"])
        midpoint = (clean_start + clean_end) // 2
        start_ns = midpoint - round(windows[condition] * 1e9 / 2)
        midpoints[condition] = start_ns

    a_joint = source_window(
        STREAM_FILES["condition_a_joint"], midpoints["A"], windows["A"], (11, 18)
    )
    b_joint = source_window(
        STREAM_FILES["condition_b_joint"], midpoints["B"], windows["B"], (1, 11, 18)
    )
    b_chassis = source_window(
        STREAM_FILES["condition_b_chassis"], midpoints["B"], windows["B"], (0, 1, 2, 3)
    )
    a_joint.to_csv(
        DERIVED / "source_data_figure2_condition_a_joint_native.csv.gz",
        index=False,
        compression="gzip",
    )
    b_joint.to_csv(
        DERIVED / "source_data_figure2_condition_b_joint_native.csv.gz",
        index=False,
        compression="gzip",
    )
    b_chassis.to_csv(
        DERIVED / "source_data_figure2_condition_b_chassis_native.csv.gz",
        index=False,
        compression="gzip",
    )

    for name in (
        "native_motor_stream_summary.csv",
        "native_motor_channel_transition_summary.csv",
        "native_to_10hz_information_retention.csv",
        "native_motor_field_dictionary.csv",
        "native_motor_signal_channel_map.csv",
    ):
        shutil.copy2(NATIVE / "metadata" / name, METADATA / name)

    for obsolete_name in (
        "source_data_figure2_condition_a_bms_10hz.csv",
        "source_data_figure2_condition_b_bms_10hz.csv",
        "source_data_figure3d_native_motor_current_trace.csv.gz",
        "source_data_figure3d_10hz_motor_current_trace.csv",
        "source_data_figure3d_trace_selection.csv",
    ):
        (DERIVED / obsolete_name).unlink(missing_ok=True)
    print("Wrote native-window source tables; removed obsolete enlarged-current figure data")


if __name__ == "__main__":
    main()
