#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Create compact BMS state-run and change-point tables.

The tables preserve the first timestamp at which each reported value was seen.
They do not claim that this timestamp is an internal BMS sample timestamp.
They preserve all transitions of the selected fields, while intentionally
omitting redundant per-message timestamps inside unchanged runs. Exact signal
reconstruction uses zero-order hold, not linear interpolation.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ujson


SYSTEM_FIELDS = [
    "battery_power_supply_button_fault_state",
    "battery_power_supply_button_state",
    "battery_power_switch_power_state",
    "charge_plug_input_current",
    "charge_plug_input_open_circuit_fault_state",
    "charge_plug_input_short_circuit_fault_state",
    "charge_plug_input_voltage",
    "charge_plug_insert_state",
    "chassis_output_power_state",
    "chassis_power_board_power_state",
    "chassis_power_board_temperature",
]


def stamp_ns(record: dict[str, Any]) -> int:
    stamp = record["header"]["stamp"]
    return int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])


def iso_utc(epoch_ns: int | None) -> str | None:
    if epoch_ns is None:
        return None
    return datetime.fromtimestamp(epoch_ns / 1e9, tz=timezone.utc).isoformat()


def read_json_lines(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or not line.startswith(b"{"):
                continue
            try:
                yield ujson.loads(line)
            except ValueError:
                continue


def normalized_value(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def discover_columns(first: dict[str, Any]) -> tuple[list[str], list[tuple[str, int | None, str]]]:
    batteries = first.get("battery_states", [])
    if len(batteries) != 2:
        raise ValueError("Expected exactly two battery_states entries")
    battery_fields = sorted(set(batteries[0]) | set(batteries[1]))
    columns: list[str] = []
    specs: list[tuple[str, int | None, str]] = []
    for pack_idx in range(2):
        for field in battery_fields:
            column = f"pack{pack_idx}.{field}"
            columns.append(column)
            specs.append((column, pack_idx, field))
    for field in SYSTEM_FIELDS:
        column = f"system.{field}"
        columns.append(column)
        specs.append((column, None, field))
    return columns, specs


def flatten_state(record: dict[str, Any], specs: list[tuple[str, int | None, str]]) -> tuple[Any, ...]:
    batteries = record.get("battery_states", [])
    values: list[Any] = []
    for _, pack_idx, field in specs:
        if pack_idx is None:
            values.append(normalized_value(record.get(field)))
        else:
            values.append(normalized_value(batteries[pack_idx].get(field)))
    return tuple(values)


def scan_state_runs(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    records = 0
    parse_or_nonjson_lines = 0
    first_ns: int | None = None
    last_ns: int | None = None
    previous_message_ns: int | None = None
    nonpositive_intervals = 0
    max_gap_s = 0.0
    columns: list[str] = []
    specs: list[tuple[str, int | None, str]] = []
    current_state: tuple[Any, ...] | None = None
    run_start_ns: int | None = None
    run_last_ns: int | None = None
    run_messages = 0
    rows: list[dict[str, Any]] = []

    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or not line.startswith(b"{"):
                parse_or_nonjson_lines += 1
                continue
            try:
                record = ujson.loads(line)
            except ValueError:
                parse_or_nonjson_lines += 1
                continue
            epoch_ns = stamp_ns(record)
            if first_ns is None:
                first_ns = epoch_ns
                columns, specs = discover_columns(record)
            if previous_message_ns is not None:
                delta_ns = epoch_ns - previous_message_ns
                if delta_ns <= 0:
                    nonpositive_intervals += 1
                max_gap_s = max(max_gap_s, delta_ns / 1e9)
            previous_message_ns = epoch_ns
            last_ns = epoch_ns
            records += 1
            state = flatten_state(record, specs)
            if current_state is None:
                current_state = state
                run_start_ns = epoch_ns
                run_last_ns = epoch_ns
                run_messages = 1
                continue
            if state == current_state:
                run_last_ns = epoch_ns
                run_messages += 1
                continue

            assert run_start_ns is not None and run_last_ns is not None
            row: dict[str, Any] = {
                "run_id": len(rows),
                "start_epoch_ns": run_start_ns,
                "start_utc": iso_utc(run_start_ns),
                "last_observed_epoch_ns": run_last_ns,
                "last_observed_utc": iso_utc(run_last_ns),
                "next_change_epoch_ns": epoch_ns,
                "next_change_utc": iso_utc(epoch_ns),
                "duration_to_next_change_s": (epoch_ns - run_start_ns) / 1e9,
                "raw_message_count": run_messages,
                "right_censored": 0,
            }
            row.update(dict(zip(columns, current_state)))
            rows.append(row)
            current_state = state
            run_start_ns = epoch_ns
            run_last_ns = epoch_ns
            run_messages = 1

    if current_state is None or run_start_ns is None or run_last_ns is None or first_ns is None or last_ns is None:
        raise RuntimeError(f"No JSON records parsed from {path}")
    final_row: dict[str, Any] = {
        "run_id": len(rows),
        "start_epoch_ns": run_start_ns,
        "start_utc": iso_utc(run_start_ns),
        "last_observed_epoch_ns": run_last_ns,
        "last_observed_utc": iso_utc(run_last_ns),
        "next_change_epoch_ns": np.nan,
        "next_change_utc": None,
        "duration_to_next_change_s": (run_last_ns - run_start_ns) / 1e9,
        "raw_message_count": run_messages,
        "right_censored": 1,
    }
    final_row.update(dict(zip(columns, current_state)))
    rows.append(final_row)
    frame = pd.DataFrame(rows)
    duration_s = (last_ns - first_ns) / 1e9
    summary = {
        "raw_path": str(path),
        "raw_bytes": path.stat().st_size,
        "raw_records": records,
        "parse_or_nonjson_lines": parse_or_nonjson_lines,
        "first_utc": iso_utc(first_ns),
        "last_utc": iso_utc(last_ns),
        "duration_s": duration_s,
        "message_publication_rate_Hz": records / duration_s,
        "nonpositive_message_intervals": nonpositive_intervals,
        "max_message_gap_s": max_gap_s,
        "selected_state_columns": columns,
        "state_runs": len(frame),
        "repeated_message_fraction": 1.0 - len(frame) / records,
        "state_run_message_count_sum": int(frame["raw_message_count"].sum()),
    }
    return frame, summary


def build_field_runs_and_events(state_runs: pd.DataFrame, fields: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    for field in fields:
        active_value: Any = None
        active_start_ns: int | None = None
        active_last_ns: int | None = None
        active_messages = 0
        initialized = False
        previous_value: Any = None
        # Explicit indexed iteration is inexpensive because the state-run table is small.
        for idx in state_runs.index:
            value = normalized_value(state_runs.at[idx, field])
            start_ns = int(state_runs.at[idx, "start_epoch_ns"])
            last_observed_ns = int(state_runs.at[idx, "last_observed_epoch_ns"])
            messages = int(state_runs.at[idx, "raw_message_count"])
            if not initialized:
                initialized = True
                active_value = value
                active_start_ns = start_ns
                active_last_ns = last_observed_ns
                active_messages = messages
                event_rows.append(
                    {
                        "observed_epoch_ns": start_ns,
                        "observed_utc": iso_utc(start_ns),
                        "field": field,
                        "event_type": "initial",
                        "previous_value": None,
                        "reported_value": value,
                    }
                )
                continue
            if value == active_value:
                active_last_ns = last_observed_ns
                active_messages += messages
                continue
            assert active_start_ns is not None and active_last_ns is not None
            run_rows.append(
                {
                    "field": field,
                    "start_epoch_ns": active_start_ns,
                    "start_utc": iso_utc(active_start_ns),
                    "last_observed_epoch_ns": active_last_ns,
                    "last_observed_utc": iso_utc(active_last_ns),
                    "next_change_epoch_ns": start_ns,
                    "next_change_utc": iso_utc(start_ns),
                    "duration_to_next_change_s": (start_ns - active_start_ns) / 1e9,
                    "raw_message_count": active_messages,
                    "reported_value": active_value,
                    "right_censored": 0,
                }
            )
            previous_value = active_value
            event_rows.append(
                {
                    "observed_epoch_ns": start_ns,
                    "observed_utc": iso_utc(start_ns),
                    "field": field,
                    "event_type": "change",
                    "previous_value": previous_value,
                    "reported_value": value,
                }
            )
            active_value = value
            active_start_ns = start_ns
            active_last_ns = last_observed_ns
            active_messages = messages
        assert active_start_ns is not None and active_last_ns is not None
        run_rows.append(
            {
                "field": field,
                "start_epoch_ns": active_start_ns,
                "start_utc": iso_utc(active_start_ns),
                "last_observed_epoch_ns": active_last_ns,
                "last_observed_utc": iso_utc(active_last_ns),
                "next_change_epoch_ns": np.nan,
                "next_change_utc": None,
                "duration_to_next_change_s": (active_last_ns - active_start_ns) / 1e9,
                "raw_message_count": active_messages,
                "reported_value": active_value,
                "right_censored": 1,
            }
        )
    return pd.DataFrame(run_rows), pd.DataFrame(event_rows)


def plot_encoding_example(state_runs: pd.DataFrame, out_path: Path) -> None:
    required = ["pack0.battery_bms_output_current", "pack1.battery_bms_output_current"]
    if any(field not in state_runs for field in required):
        return
    t0_ns = int(state_runs["start_epoch_ns"].iloc[0])
    elapsed = (state_runs["start_epoch_ns"].astype(np.int64) - t0_ns) / 1e9
    total_current = state_runs[required].sum(axis=1)
    changes = np.flatnonzero(np.r_[True, np.diff(total_current.to_numpy()) != 0])
    if len(changes) < 4:
        start_s = 0.0
    else:
        middle = changes[len(changes) // 2]
        start_s = max(0.0, float(elapsed.iloc[middle]) - 30.0)
    end_s = start_s + 120.0
    mask = (elapsed >= start_s - 10) & (elapsed <= end_s + 10)
    x = elapsed[mask].to_numpy()
    y = total_current[mask].to_numpy()
    if len(x) < 2:
        return
    grid = np.linspace(start_s, end_s, 1201)
    linear = np.interp(grid, x, y)
    fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
    ax.step(x, y, where="post", color="#0072B2", linewidth=2, label="Exact reported levels, zero-order hold")
    ax.plot(grid, linear, color="#D55E00", linewidth=1.4, linestyle="--", label="Linear interpolation, display only")
    ax.set_xlim(start_s, end_s)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Total BMS-reported current (A)")
    ax.set_title("Change-point storage preserves reported levels without invented resolution")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--condition-id", required=True)
    parser.add_argument("--out-root", default="analysis_outputs/bms_event_tables")
    args = parser.parse_args()

    out_dir = Path(args.out_root) / args.condition_id
    out_dir.mkdir(parents=True, exist_ok=True)
    state_runs, summary = scan_state_runs(Path(args.raw))
    fields = summary["selected_state_columns"]
    field_runs, events = build_field_runs_and_events(state_runs, fields)

    state_path = out_dir / "bms_state_runs.csv.gz"
    field_path = out_dir / "bms_field_runs.csv.gz"
    event_path = out_dir / "bms_change_points.csv.gz"
    state_runs.to_csv(state_path, index=False, compression="gzip")
    field_runs.to_csv(field_path, index=False, compression="gzip")
    events.to_csv(event_path, index=False, compression="gzip")
    figure_path = out_dir / "change_point_held_value_example.png"
    plot_encoding_example(state_runs, figure_path)

    summary.update(
        {
            "condition_id": args.condition_id,
            "state_runs_file": str(state_path),
            "field_runs_file": str(field_path),
            "change_points_file": str(event_path),
            "field_runs": int(len(field_runs)),
            "change_points_including_initial": int(len(events)),
            "state_runs_bytes_gzip": state_path.stat().st_size,
            "field_runs_bytes_gzip": field_path.stat().st_size,
            "change_points_bytes_gzip": event_path.stat().st_size,
            "compact_tables_total_bytes": state_path.stat().st_size + field_path.stat().st_size + event_path.stat().st_size,
            "raw_to_compact_size_ratio": Path(args.raw).stat().st_size / max(1, state_path.stat().st_size + field_path.stat().st_size + event_path.stat().st_size),
            "held_value_lookup_rule": "For a requested time, return the most recent recorded change point at or before that time.",
            "linear_interpolation_policy": "Linear interpolation is not lossless and must not be labelled as measured BMS data; it may only be used as an explicitly labelled visualization transform.",
            "timestamp_scope": "Change timestamps are first observation times in the logger message stream, not independently timestamped BMS acquisition times.",
            "message_count_validation_passed": int(state_runs["raw_message_count"].sum()) == int(summary["raw_records"]),
        }
    )
    summary_path = out_dir / "bms_event_table_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "state_runs": len(state_runs), "field_runs": len(field_runs), "events": len(events)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
