#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Canonical motion segmentation on the deposited 10 Hz joint tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


GRID_HZ = 10.0


@dataclass(frozen=True)
class SegmentationConfig:
    condition: str
    anchor_channel: int
    prominence_rad: float
    minimum_separation_s: float
    accepted_duration_lower_s: float
    accepted_duration_upper_s: float
    analysis_start_utc: str
    analysis_end_utc: str


CONDITION_A_CONFIG = SegmentationConfig(
    condition="A",
    anchor_channel=18,
    prominence_rad=0.22,
    minimum_separation_s=0.8,
    accepted_duration_lower_s=0.4,
    accepted_duration_upper_s=3.0,
    analysis_start_utc="2026-06-03T02:51:23.200Z",
    analysis_end_utc="2026-06-03T07:11:15.500Z",
)


CONDITION_B_CONFIG = SegmentationConfig(
    condition="B",
    anchor_channel=1,
    prominence_rad=0.20,
    minimum_separation_s=100.0,
    accepted_duration_lower_s=110.0,
    accepted_duration_upper_s=122.0,
    analysis_start_utc="2026-06-08T05:34:21.200Z",
    analysis_end_utc="2026-06-08T09:52:18.400Z",
)


def load_public_joint_table(
    dataset_root: Path,
    condition_dir: str,
    config: SegmentationConfig,
) -> pd.DataFrame:
    path = dataset_root / condition_dir / "joint_state_10hz_last_message.csv.gz"
    data = pd.read_csv(path)
    start_ns = int(pd.Timestamp(config.analysis_start_utc).value)
    end_ns = int(pd.Timestamp(config.analysis_end_utc).value)
    return (
        data.loc[
            data["bin_epoch_ns"].between(start_ns, end_ns)
            & data["missing_bin"].eq(0)
        ]
        .sort_values("bin_epoch_ns")
        .reset_index(drop=True)
    )


def detect_peak_cycles(
    joint: pd.DataFrame,
    config: SegmentationConfig,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Detect peak-to-peak cycles and retain the configured duration range."""
    signal_column = f"position_rad_{config.anchor_channel:02d}"
    signal = (
        pd.to_numeric(joint[signal_column], errors="coerce")
        .interpolate(limit_direction="both")
        .to_numpy(dtype=float)
    )
    distance_samples = int(round(config.minimum_separation_s * GRID_HZ))
    peaks, properties = find_peaks(
        signal,
        prominence=config.prominence_rad,
        distance=distance_samples,
    )
    time_ns = joint["bin_epoch_ns"].to_numpy(dtype=np.int64)
    rows: list[dict[str, object]] = []
    for candidate_id, (left, right) in enumerate(zip(peaks[:-1], peaks[1:])):
        start_ns = int(time_ns[left])
        end_ns = int(time_ns[right])
        duration_s = (end_ns - start_ns) / 1e9
        accepted = (
            config.accepted_duration_lower_s
            <= duration_s
            <= config.accepted_duration_upper_s
        )
        rows.append(
            {
                "candidate_cycle_id": candidate_id,
                "left_row_index": int(left),
                "right_row_index": int(right),
                "start_epoch_s": start_ns / 1e9,
                "end_epoch_s": end_ns / 1e9,
                "start_utc": pd.Timestamp(start_ns, tz="UTC").isoformat(),
                "end_utc": pd.Timestamp(end_ns, tz="UTC").isoformat(),
                "duration_s": duration_s,
                "accepted_cycle": int(accepted),
                "anchor_channel_0_based": config.anchor_channel,
                "anchor_signal": signal_column,
                "prominence_rad": config.prominence_rad,
                "minimum_separation_s": config.minimum_separation_s,
                "accepted_duration_lower_s": config.accepted_duration_lower_s,
                "accepted_duration_upper_s": config.accepted_duration_upper_s,
                "left_peak_prominence_rad": float(properties["prominences"][candidate_id]),
            }
        )
    return pd.DataFrame(rows), peaks


def sensitivity_result(
    joint: pd.DataFrame,
    config: SegmentationConfig,
) -> dict[str, object]:
    catalogue, peaks = detect_peak_cycles(joint, config)
    accepted = catalogue.loc[catalogue["accepted_cycle"].eq(1), "duration_s"]
    return {
        "condition": config.condition,
        "input_table": (
            "condition_a_repetitive_dual_arm/joint_state_10hz_last_message.csv.gz"
            if config.condition == "A"
            else "condition_b_multijoint_chassis/joint_state_10hz_last_message.csv.gz"
        ),
        "analysis_start_utc": config.analysis_start_utc,
        "analysis_end_utc": config.analysis_end_utc,
        "anchor_channel_0_based": config.anchor_channel,
        "anchor_signal": f"position_rad_{config.anchor_channel:02d}",
        "prominence_rad": config.prominence_rad,
        "minimum_separation_s": config.minimum_separation_s,
        "accepted_duration_lower_s": config.accepted_duration_lower_s,
        "accepted_duration_upper_s": config.accepted_duration_upper_s,
        "candidate_boundaries": int(len(peaks)),
        "candidate_cycles": int(len(catalogue)),
        "accepted_cycles": int(len(accepted)),
        "rejected_by_duration": int(len(catalogue) - len(accepted)),
        "median_accepted_duration_s": float(accepted.median()),
        "p10_accepted_duration_s": float(accepted.quantile(0.10)),
        "p90_accepted_duration_s": float(accepted.quantile(0.90)),
    }
