#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Create derived staircase-current test profiles for the two robot conditions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "analysis_outputs" / "submission_dataset_10hz"
OUT = DATASET / "battery_test_profiles"
FIGURES = DATASET / "figures"

CONDITION_DIRS = {
    "A": DATASET / "condition_a_repetitive_dual_arm",
    "B": DATASET / "condition_b_multijoint_chassis",
}

SELECTION_METRICS = (
    "duration_s",
    "mean_total_current_A",
    "p95_total_current_A",
    "charge_throughput_Ah",
    "pack0_mean_current_share_pct",
)

COLORS = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "ink": "#202936",
    "muted": "#667085",
    "grid": "#D9DEE7",
}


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
            "lines.linewidth": 1.1,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_candidate_bms(condition: str) -> pd.DataFrame:
    return pd.read_csv(
        CONDITION_DIRS[condition] / "battery_bms_10hz_zoh.csv.gz",
        usecols=[
            "bin_epoch_ns",
            "pack0.battery_bms_output_current",
            "pack1.battery_bms_output_current",
            "total_output_current_A",
        ],
    ).dropna()


def electrical_candidate_metrics(
    bms: pd.DataFrame,
    start_s: float,
    end_s: float,
) -> dict[str, float]:
    start_ns = int(round(start_s * 1e9))
    end_ns = int(round(end_s * 1e9))
    sample = bms.loc[
        bms["bin_epoch_ns"].ge(start_ns) & bms["bin_epoch_ns"].lt(end_ns)
    ]
    total = sample["total_output_current_A"].to_numpy(dtype=float)
    pack0 = sample["pack0.battery_bms_output_current"].to_numpy(dtype=float)
    if len(total) == 0:
        raise ValueError(f"No BMS rows in candidate interval {start_s}-{end_s}")
    return {
        "mean_total_current_A": float(np.mean(total)),
        "p95_total_current_A": float(np.quantile(total, 0.95)),
        "charge_throughput_Ah": float(np.sum(total) * 0.1 / 3600.0),
        "pack0_mean_current_share_pct": float(100.0 * np.mean(pack0) / np.mean(total)),
    }


def robust_candidate_scores(
    candidates: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    weights = weights or {metric: 1.0 for metric in SELECTION_METRICS}
    scored = candidates.copy()
    score = np.zeros(len(scored), dtype=float)
    normalization: dict[str, dict[str, float]] = {}
    aliases = {
        "duration_s": "duration_component",
        "mean_total_current_A": "mean_current_component",
        "p95_total_current_A": "p95_current_component",
        "charge_throughput_Ah": "charge_component",
        "pack0_mean_current_share_pct": "pack_share_component",
    }
    for metric in SELECTION_METRICS:
        values = scored[metric].to_numpy(dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = max(mad, 1e-6)
        component = np.abs(values - median) / scale
        scored[aliases[metric]] = component
        score += float(weights.get(metric, 0.0)) * component
        normalization[metric] = {
            "median": median,
            "MAD": mad,
            "scale_used": scale,
            "weight": float(weights.get(metric, 0.0)),
        }
    scored["temporal_tie_break_component"] = 0.0
    scored["total_selection_score"] = score
    selected_position = min(
        range(len(scored)),
        key=lambda idx: (float(score[idx]), int(scored.iloc[idx]["candidate_id"])),
    )
    scored["selected"] = (
        np.arange(len(scored), dtype=int) == selected_position
    ).astype(int)
    scored["tie_rule"] = "lowest equal-weight robust score, then earliest candidate ID"
    return scored, normalization


def enumerate_condition_a_candidates(
    source_cycle_count: int = 23,
    duration_lower_s: float = 55.0,
    duration_upper_s: float = 65.0,
) -> pd.DataFrame:
    catalogue = pd.read_csv(DATASET / "derived" / "condition_a_action_cycle_catalog.csv")
    catalogue = catalogue.loc[
        catalogue["contains_analysis_ready"].eq(True) & catalogue["contains_terminal_or_fault"].eq(False)
    ].reset_index(drop=True)
    bms = load_candidate_bms("A")
    rows: list[dict[str, object]] = []
    for start_idx in range(len(catalogue) - source_cycle_count + 1):
        block = catalogue.iloc[start_idx : start_idx + source_cycle_count]
        if not np.all(np.diff(block["cycle_id"].to_numpy()) == 1):
            continue
        start_s = float(block["start_epoch_s"].iloc[0])
        end_s = float(block["end_epoch_s"].iloc[-1])
        duration = end_s - start_s
        if not duration_lower_s <= duration <= duration_upper_s:
            continue
        row: dict[str, object] = {
            "condition": "A",
            "candidate_id": start_idx,
            "source_cycle_first": int(block["cycle_id"].iloc[0]),
            "source_cycle_last": int(block["cycle_id"].iloc[-1]),
            "source_cycle_count": source_cycle_count,
            "start_utc": block["start_utc"].iloc[0],
            "end_utc": block["end_utc"].iloc[-1],
            "start_epoch_s": start_s,
            "end_epoch_s": end_s,
            "duration_s": duration,
            "duration_rule_lower_s": duration_lower_s,
            "duration_rule_upper_s": duration_upper_s,
        }
        row.update(electrical_candidate_metrics(bms, start_s, end_s))
        rows.append(row)
    if not rows:
        raise ValueError("No eligible Condition-A current-profile seed candidates")
    return pd.DataFrame(rows)


def choose_condition_a_block() -> tuple[dict[str, object], pd.DataFrame]:
    candidates = enumerate_condition_a_candidates()
    scored, normalization = robust_candidate_scores(candidates)
    selected = scored.loc[scored["selected"].eq(1)].iloc[0]
    block = {
        "condition": "A",
        "source_cycle_count": 23,
        "source_cycle_first": int(selected["source_cycle_first"]),
        "source_cycle_last": int(selected["source_cycle_last"]),
        "start_s": float(selected["start_epoch_s"]),
        "end_s": float(selected["end_epoch_s"]),
        "start_utc": selected["start_utc"],
        "end_utc": selected["end_utc"],
        "selection": (
            "among 23-consecutive-cycle blocks lasting 55-65 s, minimize the equal-weight "
            "sum of robust absolute deviations for duration, mean current, p95 current, "
            "charge throughput and pack-0 mean-current share; ties use earliest candidate ID"
        ),
        "selection_score": float(selected["total_selection_score"]),
        "selection_normalization": normalization,
    }
    return block, scored


def choose_condition_b_block() -> tuple[dict[str, object], pd.DataFrame]:
    catalogue = pd.read_csv(DATASET / "derived" / "condition_b_macrocycle_catalog.csv")
    catalogue = catalogue.loc[catalogue["accepted_macrocycle"].eq(1) & catalogue["mean_total_current_A"].notna()].copy()
    bms = load_candidate_bms("B")
    candidate_rows: list[dict[str, object]] = []
    for source in catalogue.itertuples(index=False):
        start_s = float(source.start_epoch_s)
        end_s = float(source.end_epoch_s)
        row: dict[str, object] = {
            "condition": "B",
            "candidate_id": int(source.candidate_cycle_id),
            "source_cycle_first": int(source.candidate_cycle_id),
            "source_cycle_last": int(source.candidate_cycle_id),
            "source_cycle_count": 1,
            "start_utc": source.start_utc,
            "end_utc": source.end_utc,
            "start_epoch_s": start_s,
            "end_epoch_s": end_s,
            "duration_s": float(source.duration_s),
            "duration_rule_lower_s": 110.0,
            "duration_rule_upper_s": 122.0,
        }
        row.update(electrical_candidate_metrics(bms, start_s, end_s))
        candidate_rows.append(row)
    candidate_table, normalization = robust_candidate_scores(pd.DataFrame(candidate_rows))
    selected = candidate_table.loc[candidate_table["selected"].eq(1)].iloc[0]
    block = {
        "condition": "B",
        "source_cycle_count": 1,
        "source_cycle_first": int(selected["candidate_id"]),
        "source_cycle_last": int(selected["candidate_id"]),
        "start_s": float(selected["start_epoch_s"]),
        "end_s": float(selected["end_epoch_s"]),
        "start_utc": selected["start_utc"],
        "end_utc": selected["end_utc"],
        "selection": (
            "among accepted telemetry-derived periodic macrocycles, minimize the equal-weight "
            "sum of robust absolute deviations for duration, mean current, p95 current, "
            "charge throughput and pack-0 mean-current share; ties use earliest candidate ID"
        ),
        "selection_score": float(selected["total_selection_score"]),
        "selection_normalization": normalization,
    }
    return block, candidate_table


def build_selection_sensitivity(
    baseline_candidates: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    scenarios: list[tuple[str, dict[str, float]]] = [
        ("equal weights", {metric: 1.0 for metric in SELECTION_METRICS}),
        (
            "current distribution emphasized",
            {
                **{metric: 1.0 for metric in SELECTION_METRICS},
                "mean_total_current_A": 2.0,
                "p95_total_current_A": 2.0,
            },
        ),
        (
            "duration and charge emphasized",
            {
                **{metric: 1.0 for metric in SELECTION_METRICS},
                "duration_s": 2.0,
                "charge_throughput_Ah": 2.0,
            },
        ),
        (
            "pack split emphasized",
            {
                **{metric: 1.0 for metric in SELECTION_METRICS},
                "pack0_mean_current_share_pct": 2.0,
            },
        ),
    ]
    for omitted in SELECTION_METRICS:
        scenarios.append(
            (
                f"leave out {omitted}",
                {
                    metric: 0.0 if metric == omitted else 1.0
                    for metric in SELECTION_METRICS
                },
            )
        )

    rows: list[dict[str, object]] = []

    def append_result(
        condition: str,
        rule_family: str,
        scenario: str,
        candidates: pd.DataFrame,
        weights: dict[str, float],
    ) -> None:
        scored, _ = robust_candidate_scores(candidates, weights)
        selected = scored.loc[scored["selected"].eq(1)].iloc[0]
        rows.append(
            {
                "condition": condition,
                "rule_family": rule_family,
                "scenario": scenario,
                "candidate_count": int(len(candidates)),
                "source_cycle_count": int(selected["source_cycle_count"]),
                "duration_rule_lower_s": float(selected["duration_rule_lower_s"]),
                "duration_rule_upper_s": float(selected["duration_rule_upper_s"]),
                "weights_json": json.dumps(weights, sort_keys=True),
                "selected_candidate_id": int(selected["candidate_id"]),
                "selected_source_cycle_first": int(selected["source_cycle_first"]),
                "selected_source_cycle_last": int(selected["source_cycle_last"]),
                "selected_duration_s": float(selected["duration_s"]),
                "selected_mean_total_current_A": float(selected["mean_total_current_A"]),
                "selected_p95_total_current_A": float(selected["p95_total_current_A"]),
                "selected_charge_throughput_Ah": float(selected["charge_throughput_Ah"]),
                "selected_pack0_mean_current_share_pct": float(
                    selected["pack0_mean_current_share_pct"]
                ),
                "selection_score": float(selected["total_selection_score"]),
            }
        )

    for condition in ("A", "B"):
        for scenario, weights in scenarios:
            append_result(
                condition,
                "metric-weight sensitivity",
                scenario,
                baseline_candidates[condition],
                weights,
            )

    equal_weights = {metric: 1.0 for metric in SELECTION_METRICS}
    structural_variants = (
        (21, 50.0, 60.0),
        (23, 54.0, 66.0),
        (23, 55.0, 65.0),
        (23, 56.0, 64.0),
        (25, 60.0, 70.0),
    )
    for cycle_count, lower_s, upper_s in structural_variants:
        candidates = enumerate_condition_a_candidates(
            source_cycle_count=cycle_count,
            duration_lower_s=lower_s,
            duration_upper_s=upper_s,
        )
        append_result(
            "A",
            "block-definition sensitivity",
            f"{cycle_count} cycles; {lower_s:g}-{upper_s:g} s",
            candidates,
            equal_weights,
        )

    output = pd.DataFrame(rows)
    baseline_ids = {
        condition: int(
            output.loc[
                output["condition"].eq(condition)
                & output["rule_family"].eq("metric-weight sensitivity")
                & output["scenario"].eq("equal weights"),
                "selected_candidate_id",
            ].iloc[0]
        )
        for condition in ("A", "B")
    }
    output["same_candidate_as_baseline"] = [
        int(row.selected_candidate_id == baseline_ids[row.condition])
        for row in output.itertuples(index=False)
    ]
    output.to_csv(OUT / "RBDC_selection_sensitivity.csv", index=False)
    return output


def extract_seed(condition_dir: Path, block: dict[str, object]) -> pd.DataFrame:
    columns = [
        "bin_epoch_ns",
        "timestamp_utc",
        "pack0.battery_bms_output_current",
        "pack1.battery_bms_output_current",
        "total_output_current_A",
    ]
    bms = pd.read_csv(condition_dir / "battery_bms_10hz_zoh.csv.gz", usecols=columns).dropna()
    start_ns = int(round(float(block["start_s"]) * 1e9))
    end_ns = int(round(float(block["end_s"]) * 1e9))
    seed = bms.loc[(bms["bin_epoch_ns"] >= start_ns) & (bms["bin_epoch_ns"] < end_ns)].copy()
    seed = seed.reset_index(drop=True)
    seed["seed_time_s"] = (seed["bin_epoch_ns"] - start_ns) / 1e9
    seed = seed.rename(
        columns={
            "pack0.battery_bms_output_current": "pack0_current_A_step",
            "pack1.battery_bms_output_current": "pack1_current_A_step",
            "total_output_current_A": "total_current_A_step",
        }
    )
    seed["cumulative_charge_Ah"] = np.cumsum(seed["total_current_A_step"].to_numpy(dtype=float) * 0.1 / 3600.0)
    front = [
        "seed_time_s",
        "timestamp_utc",
        "pack0_current_A_step",
        "pack1_current_A_step",
        "total_current_A_step",
        "cumulative_charge_Ah",
    ]
    return seed[front + [column for column in seed.columns if column not in front]]


def repeat_current_seed(seed: pd.DataFrame, period_s: float, repeats: int) -> pd.DataFrame:
    frames = []
    keep = ["pack0_current_A_step", "pack1_current_A_step", "total_current_A_step"]
    for repeat in range(repeats):
        frame = seed[["seed_time_s"] + keep].copy()
        frame.insert(0, "profile_time_s", repeat * period_s + frame["seed_time_s"])
        frame.insert(1, "repeat_index_1_based", repeat + 1)
        frames.append(frame)
    profile = pd.concat(frames, ignore_index=True)
    profile["cumulative_charge_Ah"] = np.cumsum(profile["total_current_A_step"].to_numpy(dtype=float) * 0.1 / 3600.0)
    profile["control_semantics"] = (
        "piecewise-constant discharge current; release convention assigns positive values to discharge"
    )
    return profile


def run_length_steps(profile: pd.DataFrame, nominal_end_s: float) -> pd.DataFrame:
    values = profile[["pack0_current_A_step", "pack1_current_A_step", "total_current_A_step"]].to_numpy(dtype=float)
    change = np.r_[True, np.any(~np.isclose(values[1:], values[:-1], atol=1e-9), axis=1)]
    starts = np.where(change)[0]
    end_indices = np.r_[starts[1:], len(profile)]
    rows = []
    times = profile["profile_time_s"].to_numpy(dtype=float)
    for step_id, (left, right) in enumerate(zip(starts, end_indices)):
        start_s = times[left]
        end_s = times[right] if right < len(times) else nominal_end_s
        rows.append(
            {
                "step_id": step_id,
                "start_time_s": start_s,
                "duration_s": end_s - start_s,
                "pack0_current_A": values[left, 0],
                "pack1_current_A": values[left, 1],
                "total_system_current_A": values[left, 2],
            }
        )
    return pd.DataFrame(rows)


def profile_summary(condition: str, block: dict[str, object], seed: pd.DataFrame, profile: pd.DataFrame, repeats: int) -> dict[str, object]:
    period_s = float(block["end_s"]) - float(block["start_s"])
    current = profile["total_current_A_step"].to_numpy(dtype=float)
    return {
        "condition": condition,
        "source_start_utc": block["start_utc"],
        "source_end_utc": block["end_utc"],
        "source_cycle_count_per_seed": block["source_cycle_count"],
        "source_cycle_first": block["source_cycle_first"],
        "source_cycle_last": block["source_cycle_last"],
        "selection_rule": block["selection"],
        "seed_period_s": period_s,
        "repeat_count": repeats,
        "profile_duration_s": period_s * repeats,
        "profile_duration_min": period_s * repeats / 60.0,
        "mean_total_current_A": float(np.mean(current)),
        "p95_total_current_A": float(np.quantile(current, 0.95)),
        "maximum_total_current_A": float(np.max(current)),
        "profile_charge_Ah": float(profile["cumulative_charge_Ah"].iloc[-1]),
        "current_control_shape": "controller-recorded robot-test BMS current represented as a 0.1 s staircase command",
        "voltage_role": "not included; voltage is a monitored response with independent safety limits",
        "physical_cycler_execution_validation": "not performed",
        "acquisition_note": (
            "configured main-controller BMS polling and recording cadence: 10 Hz; internal sensing bandwidth not established"
        ),
    }


def build_representativeness(
    blocks: dict[str, dict[str, object]],
) -> pd.DataFrame:
    condition_dirs = {
        "A": DATASET / "condition_a_repetitive_dual_arm",
        "B": DATASET / "condition_b_multijoint_chassis",
    }
    condition_summary_path = DATASET / "metadata" / "condition_summary_10hz.csv"
    if condition_summary_path.exists():
        condition_summary = pd.read_csv(condition_summary_path).set_index("condition_id")
    else:
        condition_summary = pd.DataFrame(
            [
                ("A", "2026-06-03T02:51:23.200+00:00", "2026-06-03T07:11:15.500+00:00"),
                ("B", "2026-06-08T05:34:21.200+00:00", "2026-06-08T09:52:18.400+00:00"),
            ],
            columns=["condition_id", "clean_start_utc", "clean_end_utc"],
        ).set_index("condition_id")
    rows: list[dict[str, object]] = []
    for condition in ("A", "B"):
        block = blocks[condition]
        source = pd.read_csv(condition_dirs[condition] / "battery_bms_10hz_zoh.csv.gz")
        start_ns = int(pd.Timestamp(condition_summary.loc[condition, "clean_start_utc"]).value)
        end_ns = int(pd.Timestamp(condition_summary.loc[condition, "clean_end_utc"]).value)
        full = source.loc[
            source["bin_epoch_ns"].between(start_ns, end_ns)
            & source["missing_bms_state"].eq(0)
        ].dropna()
        seed_start_ns = int(round(float(block["start_s"]) * 1e9))
        seed_end_ns = int(round(float(block["end_s"]) * 1e9))
        seed = source.loc[
            (source["bin_epoch_ns"] >= seed_start_ns)
            & (source["bin_epoch_ns"] < seed_end_ns)
        ].dropna()

        def metrics(frame: pd.DataFrame) -> dict[str, float]:
            total = frame["total_output_current_A"].to_numpy(dtype=float)
            pack0 = frame["pack0.battery_bms_output_current"].to_numpy(dtype=float)
            pack1 = frame["pack1.battery_bms_output_current"].to_numpy(dtype=float)
            duration_h = len(frame) * 0.1 / 3600.0
            return {
                "duration_h": duration_h,
                "mean_total_current_A": float(np.mean(total)),
                "p95_total_current_A": float(np.quantile(total, 0.95)),
                "maximum_total_current_A": float(np.max(total)),
                "charge_throughput_Ah": float(np.sum(total) * 0.1 / 3600.0),
                "charge_rate_Ah_per_h": float(np.sum(total) * 0.1 / 3600.0 / duration_h),
                "pack0_mean_current_share_pct": float(100.0 * np.mean(pack0) / np.mean(total)),
                "absolute_pack_charge_difference_Ah": float(
                    abs(np.sum(pack0) - np.sum(pack1)) * 0.1 / 3600.0
                ),
                "soc_min_pct": float(
                    min(frame["pack0.battery_bms_soc"].min(), frame["pack1.battery_bms_soc"].min())
                ),
                "soc_max_pct": float(
                    max(frame["pack0.battery_bms_soc"].max(), frame["pack1.battery_bms_soc"].max())
                ),
                "temperature_min_C": float(
                    min(
                        frame["pack0.battery_bms_temperature"].min(),
                        frame["pack1.battery_bms_temperature"].min(),
                    )
                ),
                "temperature_max_C": float(
                    max(
                        frame["pack0.battery_bms_temperature"].max(),
                        frame["pack1.battery_bms_temperature"].max(),
                    )
                ),
            }

        full_metrics = metrics(full)
        seed_metrics = metrics(seed)
        units = {
            "duration_h": "h",
            "mean_total_current_A": "A",
            "p95_total_current_A": "A",
            "maximum_total_current_A": "A",
            "charge_throughput_Ah": "Ah",
            "charge_rate_Ah_per_h": "Ah h-1",
            "pack0_mean_current_share_pct": "%",
            "absolute_pack_charge_difference_Ah": "Ah",
            "soc_min_pct": "%",
            "soc_max_pct": "%",
            "temperature_min_C": "degC",
            "temperature_max_C": "degC",
        }
        for metric, full_value in full_metrics.items():
            seed_value = seed_metrics[metric]
            rows.append(
                {
                    "condition": condition,
                    "comparison_scope": "clean_analysis_window",
                    "metric": metric,
                    "unit": units[metric],
                    "complete_analysis_window_value": full_value,
                    "selected_seed_value": seed_value,
                    "seed_minus_analysis_window": seed_value - full_value,
                    "relative_difference_pct": (
                        100.0 * (seed_value - full_value) / abs(full_value)
                        if abs(full_value) > 1e-12
                        else np.nan
                    ),
                    "comparison_note": (
                        "absolute throughput and duration are descriptive; rate and distribution metrics assess representativeness"
                    ),
                }
            )

        if condition == "A":
            motion = pd.read_csv(
                DATASET / "derived" / "condition_a_dual_arm_motion_cycle_repeatability.csv"
            )
            selected_motion = motion.loc[
                motion["cycle_id"].between(block["source_cycle_first"], block["source_cycle_last"])
            ]
            metric = "mean_joint_velocity_rms_rad_s"
            full_value = float(motion[metric].median())
            seed_value = float(selected_motion[metric].median())
            unit = "rad s-1"
        else:
            motion = pd.read_csv(DATASET / "derived" / "condition_b_macrocycle_catalog.csv")
            motion = motion.loc[
                motion["accepted_macrocycle"].eq(1)
                & motion["mean_joint_abs_velocity_sum_rad_s"].notna()
            ]
            selected_motion = motion.loc[
                motion["candidate_cycle_id"].eq(block["source_cycle_first"])
            ]
            metric = "mean_joint_abs_velocity_sum_rad_s"
            full_value = float(motion[metric].median())
            seed_value = float(selected_motion[metric].iloc[0])
            unit = "rad s-1"
        rows.append(
            {
                "condition": condition,
                "comparison_scope": "accepted_motion_cycles_within_clean_analysis_window",
                "metric": f"motion_proxy_{metric}",
                "unit": unit,
                "complete_analysis_window_value": full_value,
                "selected_seed_value": seed_value,
                "seed_minus_analysis_window": seed_value - full_value,
                "relative_difference_pct": 100.0 * (seed_value - full_value) / abs(full_value),
                "comparison_note": "analysis-window reference is the median across accepted motion cycles",
            }
        )
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "RBDC_profile_representativeness.csv", index=False)
    return output


def make_profiles() -> tuple[dict[str, object], dict[str, pd.DataFrame]]:
    block_a, candidates_a = choose_condition_a_block()
    block_b, candidates_b = choose_condition_b_block()
    blocks = {"A": block_a, "B": block_b}
    pd.concat([candidates_a, candidates_b], ignore_index=True).to_csv(
        OUT / "RBDC_seed_selection_candidates.csv", index=False
    )
    build_selection_sensitivity({"A": candidates_a, "B": candidates_b})
    outputs: dict[str, pd.DataFrame] = {}
    summaries: dict[str, object] = {}
    profile_index_rows = []
    for condition in ("A", "B"):
        block = blocks[condition]
        period_s = float(block["end_s"]) - float(block["start_s"])
        seed = extract_seed(CONDITION_DIRS[condition], block)
        profile_code = "RBDC-A20" if condition == "A" else "RBDC-MC10"
        seed_code = "RBDC-A-seed" if condition == "A" else "RBDC-MC-seed"
        seed.to_csv(OUT / f"{seed_code}_current_10hz.csv.gz", index=False, compression="gzip")
        repeats_to_build = (20,) if condition == "A" else (10,)
        for repeats in repeats_to_build:
            profile = repeat_current_seed(seed, period_s, repeats)
            stem = profile_code
            profile.to_csv(OUT / f"{stem}_current_10hz.csv.gz", index=False, compression="gzip")
            steps = run_length_steps(profile, period_s * repeats)
            steps.to_csv(OUT / f"{stem}_steps.csv", index=False)
            profile[["profile_time_s", "total_current_A_step"]].rename(
                columns={"profile_time_s": "time_s", "total_current_A_step": "total_system_current_A"}
            ).to_csv(OUT / f"{stem}_cycler_current_10hz.csv.gz", index=False, compression="gzip")
            steps[["start_time_s", "duration_s", "total_system_current_A"]].to_csv(
                OUT / f"{stem}_cycler_steps.csv", index=False
            )
            summary = profile_summary(condition, block, seed, profile, repeats)
            summary["profile_code"] = profile_code
            summary["profile_name"] = (
                "Derived BMS-reported current profile - Counter-phase Arm, 20 min"
                if condition == "A"
                else "Derived BMS-reported current profile - Multijoint and Chassis, 10 telemetry-derived periodic macrocycles"
            )
            summaries[profile_code] = summary
            outputs[profile_code] = profile
            profile_index_rows.append(summary)
    pd.DataFrame(profile_index_rows).to_csv(OUT / "RBDC_profile_index.csv", index=False)
    (OUT / "profile_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    build_representativeness(blocks)
    return summaries, outputs


def make_current_profile_figure(summaries: dict[str, object], profiles: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.25, 4.6), sharex=False)
    panels = [
        (axes[0], "RBDC-A20", "RBDC-A20", "Illustrative RBDC-A20: 23-action-cycle seed repeated 20 times"),
        (axes[1], "RBDC-MC10", "RBDC-MC10", "Illustrative RBDC-MC10: telemetry-derived periodic seed repeated 10 times"),
    ]
    for label, (ax, profile_key, summary_key, title) in zip("ab", panels):
        profile = profiles[profile_key]
        summary = summaries[summary_key]
        time_min = profile["profile_time_s"] / 60.0
        ax.step(time_min, profile["total_current_A_step"], where="post", color=COLORS["ink"], lw=0.8, label="total system")
        ax.step(time_min, profile["pack0_current_A_step"], where="post", color=COLORS["blue"], lw=0.55, alpha=0.85, label="pack 0")
        ax.step(time_min, profile["pack1_current_A_step"], where="post", color=COLORS["orange"], lw=0.55, alpha=0.85, label="pack 1")
        period_min = float(summary["seed_period_s"]) / 60.0
        for boundary in np.arange(period_min, float(summary["profile_duration_min"]), period_min):
            ax.axvline(boundary, color=COLORS["grid"], lw=0.5, zorder=0)
        ax.set_ylabel("Discharge current (A)")
        ax.set_xlabel("Profile time (min)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", color=COLORS["grid"], lw=0.45)
        ax.legend(frameon=False, ncol=3, loc="upper right", handlelength=1.6)
        ax.text(
            0.99,
            0.08,
            f"{summary['profile_duration_min']:.2f} min; {summary['profile_charge_Ah']:.2f} Ah",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.8,
            color=COLORS["muted"],
        )
        ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.10, top=0.96, hspace=0.42)
    save_figure(fig, "battery_test_current_profiles")


def write_readme(summaries: dict[str, object]) -> None:
    a = summaries["RBDC-A20"]
    b10 = summaries["RBDC-MC10"]
    text = f"""# Derived robot battery-current test profiles

These files are current-controlled workload protocols derived from observed BMS
pack-current reports. The release convention assigns positive current to
discharge; vendor sign documentation was not supplied.

## Dataset-specific RBDC profile identifiers

- `RBDC-A20`: Robot Battery Duty Cycle - Counter-phase Arm, 20 min.
  Duration {a['profile_duration_min']:.2f} min and charge throughput
  {a['profile_charge_Ah']:.3f} Ah. One 23-action-cycle seed is repeated 20 times.
- `RBDC-MC10`: Robot Battery Duty Cycle - Multijoint and Chassis,
  10 telemetry-derived periodic macrocycles. Duration {b10['profile_duration_min']:.2f} min and charge
  throughput {b10['profile_charge_Ah']:.3f} Ah.

These are illustrative derivative current profiles from BMS-reported robot-test
demand. They are neither standards nor validated reproductions of the motor-bus
waveform. No physical battery-cycler execution or command-tracking experiment was
performed.

For direct battery-cycler import, use `*_cycler_current_10hz.csv.gz` (time and
total-system current only) or `*_cycler_steps.csv` (step start, duration and
total-system current only). The longer `*_current_10hz.csv.gz` files contain the
same total-current command plus the observed pack-current split and cumulative
charge for provenance. None of the RBDC control files contains voltage.

Use `total_system_current_A` for a two-pack system-level test. The two pack
columns retain run-local reporting provenance; unknown inter-pack BMS timing and
filtering prevent treating them as validated transient-sharing commands. When applying
the profile to a battery with a different capacity, report both the absolute
current and any capacity-normalized scaling explicitly.

The staircase shape is deliberate. The 0.1 s rows carry the observable 0.1 A
BMS reports by zero-order hold; they do not add 10 Hz physical information.
Changing or smoothing the steps defines a different test profile. The true
motor-bus current may contain faster variations that are not observable in
these BMS records.

`RBDC_seed_selection_candidates.csv` gives every eligible seed, score component,
normalization and tie rule. `RBDC_profile_representativeness.csv` compares each
selected seed with its full operating record. `RBDC_selection_sensitivity.csv`
reports leave-one-metric-out, alternative weighting and Condition-A block-rule
sensitivity. These files are examples of reproducible reuse, not the sole or
primary release object.

No voltage command is included. Voltage is a response of the battery under test;
monitor it independently and apply voltage, temperature and other safety cutoffs
appropriate to the tested chemistry and hardware.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    summaries, profiles = make_profiles()
    make_current_profile_figure(summaries, profiles)
    write_readme(summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
