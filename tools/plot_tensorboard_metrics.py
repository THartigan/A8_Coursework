#!/usr/bin/env python3
"""Plot evaluation metrics for every TensorBoard run by step and train time."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PLOT_DEPS = REPO_ROOT / ".plot_deps"
if PLOT_DEPS.is_dir():
    sys.path.insert(0, str(PLOT_DEPS))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


@dataclass(frozen=True)
class Metric:
    filename: str
    title: str
    ylabel: str
    tags: tuple[str, ...]
    normalize_reward: bool = False


EVAL_METRICS = (
    Metric(
        "check_answers",
        "Evaluation check_answer",
        "Mean check_answer reward",
        ("rewards/eval/check_answer", "rewards/eval/check_answer_legacy"),
    ),
    Metric(
        "check_numbers",
        "Evaluation check_numbers",
        "Mean check_numbers reward",
        ("rewards/eval/check_numbers", "rewards/eval/check_numbers_legacy"),
    ),
    Metric(
        "mean_reward_fraction",
        "Evaluation mean reward / maximum possible reward",
        "Mean reward / maximum possible reward",
        ("rewards/eval/mean",),
        normalize_reward=True,
    ),
    Metric(
        "kl_divergence",
        "Evaluation KL divergence",
        "KL divergence",
        ("actor/eval/kl",),
    ),
)

TRAIN_METRICS = tuple(
    Metric(
        metric.filename,
        metric.title.replace("Evaluation", "Training", 1),
        metric.ylabel,
        tuple(tag.replace("/eval/", "/train/") for tag in metric.tags),
        metric.normalize_reward,
    )
    for metric in EVAL_METRICS
)

DISPLAY_NAMES = {
    "baseline-5h": "Baseline",
    "improvement-1-5h": "Improvement 1",
    "improvement-2-5h": "Improvement 2",
    "improvement-3-5h-rerun-2": "Improvement 3",
    "iterations-5h-rerun-2": "Iterations",
    "metamath-gsm8k-level-5h": "Improvement 3 (MM-GSM8K)",
    "metamath-gsm8k-math-level-5h-rerun-3-merged": (
        "Improvement 3 (MM-GSM8K+M)"
    ),
}

RUN_COLORS = {
    "baseline-5h": "#2563EB",
    "improvement-1-5h": "#D97706",
    "improvement-2-5h": "#0F766E",
    "improvement-3-5h-rerun-2": "#DC2626",
    "metamath-gsm8k-level-5h": "#7C3AED",
    "metamath-gsm8k-math-level-5h-rerun-3-merged": "#475569",
}

# These values mirror scripts/rewards.py. Keeping this helper independent avoids
# importing the training stack (JAX) just to normalize TensorBoard scalars.
FORMAT_REWARD_FULL_STEPS = 1000
FORMAT_REWARD_DECAY_STEPS = 500
FORMAT_REWARD_FINAL_SCALE = 0.25


def parse_args() -> argparse.Namespace:
    """Parse command-line options for event input and figure output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "results/tensorboard_final",
        help="Directory containing one TensorBoard event directory per run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results/plots/tensorboard_final",
        help="Destination for the generated PNG files.",
    )
    parser.add_argument(
        "--train-smoothing-window",
        type=int,
        default=200,
        help="Centered moving-average window for training plots (default: 200 steps).",
    )
    parser.add_argument(
        "--baseline-smoothing-window",
        type=int,
        default=50,
        help="Centered window for the standalone baseline plot (default: 50 steps).",
    )
    return parser.parse_args()


def experiment_for_run(run_name: str, experiments: dict[str, dict]) -> str:
    """Map a TensorBoard run name to its experiment configuration."""
    matches = [
        name
        for name in experiments
        if run_name == name or run_name.startswith(f"{name}-")
    ]
    if not matches:
        raise ValueError(f"No experiment configuration matches run {run_name!r}")
    return max(matches, key=len)


def display_name(run_name: str) -> str:
    """Return a publication-friendly label for a run."""
    if run_name in DISPLAY_NAMES:
        return DISPLAY_NAMES[run_name]
    cleaned = re.sub(r"-rerun-\d+", "", run_name)
    cleaned = re.sub(r"-5h|-merged", "", cleaned)
    return cleaned.replace("-", " ").title()


def max_possible_reward(profile: str, step: int) -> float:
    """Return the maximum attainable reward at a given step."""
    if profile == "baseline":
        return 10.0
    if profile == "improvement-1":
        return 12.5
    if profile == "improvement-2":
        decay = min(
            1.0,
            max(0.0, step - FORMAT_REWARD_FULL_STEPS)
            / FORMAT_REWARD_DECAY_STEPS,
        )
        format_scale = 1.0 - decay * (1.0 - FORMAT_REWARD_FINAL_SCALE)
        return 5.5 * format_scale + 7.0
    raise ValueError(f"Unsupported reward profile {profile!r}")


def format_reward_scale(profile: str, step: int) -> float:
    """Return the scheduled format-reward multiplier for a training step."""
    if profile != "improvement-2":
        return 1.0
    decay = min(
        1.0,
        max(0.0, step - FORMAT_REWARD_FULL_STEPS) / FORMAT_REWARD_DECAY_STEPS,
    )
    return 1.0 - decay * (1.0 - FORMAT_REWARD_FINAL_SCALE)


def component_configuration(profile: str):
    """Return active reward components and bounds for an experiment."""
    if profile == "baseline":
        return {
            "exact_format": ("rewards/train/match_format_exactly_unscaled", 0.0, 3.0),
            "approximate_format": (
                "rewards/train/match_format_approximately_baseline",
                -2.5,
                2.5,
            ),
            "answer": ("rewards/train/check_answer_legacy", -1.0, 3.0),
            "number": ("rewards/train/check_numbers_legacy", 0.0, 1.5),
        }
    if profile == "improvement-1":
        return {
            "exact_format": ("rewards/train/match_format_exactly_unscaled", 0.0, 3.0),
            "approximate_format": (
                "rewards/train/match_format_approximately_nonnegative",
                0.0,
                2.5,
            ),
            "answer": ("rewards/train/check_answer", -1.0, 5.0),
            "number": ("rewards/train/check_numbers", 0.0, 2.0),
        }
    if profile == "improvement-2":
        return {
            "exact_format": ("rewards/train/match_format_exactly", 0.0, 3.0),
            "approximate_format": (
                "rewards/train/match_format_approximately",
                0.0,
                2.5,
            ),
            "answer": ("rewards/train/check_answer", -1.0, 5.0),
            "number": ("rewards/train/check_numbers", 0.0, 2.0),
        }
    raise ValueError(f"Unsupported reward profile {profile!r}")


def normalized_component_attainment(run: dict) -> tuple[list[int], list[float], list[float]]:
    """Range-normalise reward components and average their attainment."""
    profile = run["reward_profile"]
    configuration = component_configuration(profile)
    events_by_component = {}
    for component, (tag, minimum, maximum) in configuration.items():
        events = scalar_events(run["accumulator"], (tag,))
        events_by_component[component] = {
            event.step: (event, minimum, maximum) for event in events
        }

    common_steps = sorted(
        set.intersection(
            *(set(events) for events in events_by_component.values())
        )
    )
    steps = []
    wall_times = []
    scores = []
    for step in common_steps:
        scale = format_reward_scale(profile, step)
        component_scores = []
        step_wall_times = []
        for component, events in events_by_component.items():
            event, minimum, maximum = events[step]
            if profile == "improvement-2" and component in {
                "exact_format",
                "approximate_format",
            }:
                maximum *= scale
            component_scores.append((event.value - minimum) / (maximum - minimum))
            step_wall_times.append(event.wall_time)
        steps.append(step)
        wall_times.append(min(step_wall_times))
        scores.append(sum(component_scores) / len(component_scores))
    return steps, wall_times, scores


def scalar_events(accumulator: EventAccumulator, tags: tuple[str, ...]):
    """Load scalar events from a TensorBoard run directory."""
    available = set(accumulator.Tags().get("scalars", []))
    for tag in tags:
        if tag in available:
            # A merged event file can contain repeated steps; the newest value wins.
            by_step = {event.step: event for event in accumulator.Scalars(tag)}
            return [by_step[step] for step in sorted(by_step)]
    return []


def timing_context(accumulator: EventAccumulator) -> tuple[float, list[tuple[float, float]]]:
    """Derive wall-clock timing metadata for a TensorBoard run."""
    anchor_tags = (
        "rewards/train/mean",
        "actor/train/kl",
        "rewards/eval/mean",
        "actor/eval/kl",
    )
    available = set(accumulator.Tags().get("scalars", []))
    anchor_events = [
        accumulator.Scalars(tag)[0]
        for tag in anchor_tags
        if tag in available and accumulator.Scalars(tag)
    ]
    if not anchor_events:
        raise ValueError("Run has no train or evaluation timing scalars")

    train_events = scalar_events(accumulator, ("rewards/train/mean",))
    pauses: list[tuple[float, float]] = []
    if len(train_events) > 2:
        gaps = [
            current.wall_time - previous.wall_time
            for previous, current in zip(train_events, train_events[1:])
        ]
        normal_gap = statistics.median(gaps)
        pause_threshold = max(15 * 60.0, 50.0 * normal_gap)
        for previous, current in zip(train_events, train_events[1:]):
            gap = current.wall_time - previous.wall_time
            if gap > pause_threshold:
                pauses.append((current.wall_time, gap - normal_gap))

    return min(event.wall_time for event in anchor_events), pauses


def active_hours(wall_time: float, start_time: float, pauses: list[tuple[float, float]]) -> float:
    """Convert wall times into cumulative active training hours."""
    paused_seconds = sum(duration for end_time, duration in pauses if end_time <= wall_time)
    return (wall_time - start_time - paused_seconds) / 3600.0


def centered_step_average(
    steps: list[int], values: list[float], window_steps: int
) -> list[float]:
    """Average values within a centered window measured in GRPO steps."""
    half_window = window_steps / 2.0
    prefix_sums = [0.0]
    for value in values:
        prefix_sums.append(prefix_sums[-1] + value)

    smoothed = []
    left = 0
    right = 0
    for step in steps:
        lower_bound = step - half_window
        upper_bound = step + half_window
        while left < len(steps) and steps[left] < lower_bound:
            left += 1
        while right < len(steps) and steps[right] < upper_bound:
            right += 1
        smoothed.append((prefix_sums[right] - prefix_sums[left]) / (right - left))
    return smoothed


def plot_metric(
    metric: Metric,
    axis: str,
    runs: list[dict],
    output_dir: Path,
    split: str,
    train_smoothing_window: int,
) -> Path:
    """Create and save the metric plot."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    plotted = 0
    for run in runs:
        if run["name"] == "iterations-5h-rerun-2":
            continue
        events = scalar_events(run["accumulator"], metric.tags)
        if not events:
            print(f"warning: {run['name']} has no scalar for {metric.filename}", file=sys.stderr)
            continue

        if axis == "training_step":
            x_values = [event.step for event in events]
        else:
            x_values = [
                active_hours(event.wall_time, run["start_time"], run["pauses"])
                for event in events
            ]

        if metric.normalize_reward:
            y_values = [
                event.value / max_possible_reward(run["reward_profile"], event.step)
                for event in events
            ]
        else:
            y_values = [event.value for event in events]

        if split == "train":
            y_values = centered_step_average(
                [event.step for event in events],
                y_values,
                window_steps=train_smoothing_window,
            )

        marker = "o" if len(events) < 100 else None
        ax.plot(
            x_values,
            y_values,
            label=f"{run['display_name']} ({run['num_steps']:,})",
            linewidth=1.7,
            marker=marker,
            markersize=3.0,
            alpha=0.9,
        )
        plotted += 1

    if not plotted:
        plt.close(fig)
        raise ValueError(f"No runs contained {metric.filename}")

    x_description = "training step" if axis == "training_step" else "active training time"
    smoothing_label = (
        f"\nCentered {train_smoothing_window}-step moving average"
        if split == "train"
        else ""
    )
    ax.set_title(
        f"{metric.title} vs {x_description}{smoothing_label}", fontsize=14, pad=12
    )
    ax.set_xlabel("Training step" if axis == "training_step" else "Active training time (hours)")
    ax.set_ylabel(metric.ylabel)
    if axis == "training_step":
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    else:
        ax.set_xlim(0, 5)
    ax.grid(True, color="#d7dce2", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))

    prefix = "" if split == "eval" else f"{split}_"
    output_path = output_dir / f"{prefix}{metric.filename}_vs_{axis}.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_combined_reward_and_kl(
    runs: list[dict],
    output_dir: Path,
    axis: str,
    smoothing_window: int,
) -> Path:
    """Create and save the combined reward and kl plot."""
    comparison_runs = [
        run for run in runs if run["name"] != "iterations-5h-rerun-2"
    ]
    fig, reward_ax = plt.subplots(figsize=(11.2, 6.8))
    kl_ax = reward_ax.twinx()

    run_handles = []
    for run in comparison_runs:
        kl_events = scalar_events(run["accumulator"], ("actor/train/kl",))
        reward_steps, reward_wall_times, reward_values = normalized_component_attainment(run)
        kl_steps = [event.step for event in kl_events]
        kl_values = [event.value for event in kl_events]
        reward_values = centered_step_average(
            reward_steps, reward_values, smoothing_window
        )
        kl_values = centered_step_average(kl_steps, kl_values, smoothing_window)

        if axis == "training_step":
            reward_x = reward_steps
            kl_x = kl_steps
        else:
            reward_x = [
                active_hours(wall_time, run["start_time"], run["pauses"])
                for wall_time in reward_wall_times
            ]
            kl_x = [
                active_hours(event.wall_time, run["start_time"], run["pauses"])
                for event in kl_events
            ]

        color = RUN_COLORS[run["name"]]
        reward_ax.plot(reward_x, reward_values, color=color, linewidth=1.8)
        kl_ax.plot(
            kl_x,
            kl_values,
            color=color,
            linewidth=1.4,
            linestyle="--",
            alpha=0.85,
        )
        run_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2,
                label=f"{run['display_name']} ({run['num_steps']:,})",
            )
        )

    x_description = "GRPO step" if axis == "training_step" else "active training time"
    reward_ax.set_title(
        f"Training reward and KL divergence vs {x_description}"
        f"\nCentered {smoothing_window}-step moving average",
        fontsize=14,
        pad=12,
    )
    reward_ax.set_xlabel(
        "GRPO step" if axis == "training_step" else "Active training time (hours)"
    )
    reward_ax.set_ylabel("Mean normalized reward-component attainment")
    kl_ax.set_ylabel("KL divergence (symlog scale)")
    kl_ax.set_yscale("symlog", linthresh=0.01, base=10)
    kl_ax.set_ylim(bottom=-0.005)
    if axis == "training_step":
        reward_ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value / 1000:g}k")
        )
    else:
        reward_ax.set_xlim(0, 5)

    reward_ax.grid(True, color="#d7dce2", linewidth=0.7, alpha=0.75)
    reward_ax.spines["top"].set_visible(False)
    kl_ax.spines["top"].set_visible(False)
    metric_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=2,
            label="Reward-component attainment",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linewidth=1.6,
            linestyle="--",
            label="KL divergence",
        ),
    ]
    metric_legend = reward_ax.legend(
        handles=metric_handles, loc="lower right", frameon=True, framealpha=0.9
    )
    reward_ax.add_artist(metric_legend)
    reward_ax.legend(
        handles=run_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))

    output_path = output_dir / f"combined_train_reward_and_kl_vs_{axis}.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_baseline_reward_and_kl(
    runs: list[dict], output_dir: Path, smoothing_window: int
) -> Path:
    """Create and save the baseline reward and kl plot."""
    baseline = next((run for run in runs if run["name"] == "baseline-5h"), None)
    if baseline is None:
        raise ValueError("The baseline-5h run is required for the combined figure")

    reward_events = scalar_events(baseline["accumulator"], ("rewards/train/mean",))
    kl_events = scalar_events(baseline["accumulator"], ("actor/train/kl",))
    reward_steps = [event.step for event in reward_events]
    kl_steps = [event.step for event in kl_events]
    reward_values = [event.value for event in reward_events]
    kl_values = [event.value for event in kl_events]
    reward_values = centered_step_average(reward_steps, reward_values, smoothing_window)
    kl_values = centered_step_average(kl_steps, kl_values, smoothing_window)

    fig, reward_ax = plt.subplots(figsize=(10.5, 6.2))
    kl_ax = reward_ax.twinx()
    reward_line = reward_ax.plot(
        reward_steps,
        reward_values,
        color="#2878b5",
        linewidth=1.8,
        label="Mean reward",
    )[0]
    kl_line = kl_ax.plot(
        kl_steps,
        kl_values,
        color="#d1495b",
        linewidth=1.8,
        label="KL divergence",
    )[0]

    reward_ax.set_title(
        "Baseline training reward and KL divergence vs GRPO step"
        f"\nCentered {smoothing_window}-step moving average",
        fontsize=14,
        pad=12,
    )
    reward_ax.set_xlabel("GRPO step")
    reward_ax.set_ylabel("Mean reward", color=reward_line.get_color())
    kl_ax.set_ylabel("KL divergence", color=kl_line.get_color())
    reward_ax.tick_params(axis="y", colors=reward_line.get_color())
    kl_ax.tick_params(axis="y", colors=kl_line.get_color())
    reward_range = max(reward_values) - min(reward_values)
    kl_range = max(kl_values) - min(kl_values)
    reward_ax.set_ylim(
        min(reward_values) - 0.05 * reward_range,
        max(reward_values) + 0.05 * reward_range,
    )
    kl_ax.set_ylim(
        min(kl_values) - 0.30 * kl_range,
        max(kl_values) + 0.05 * kl_range,
    )
    reward_ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value / 1000:g}k")
    )
    reward_ax.grid(True, color="#d7dce2", linewidth=0.7, alpha=0.75)
    reward_ax.spines["top"].set_visible(False)
    kl_ax.spines["top"].set_visible(False)
    reward_ax.legend(
        handles=[reward_line, kl_line], loc="upper right", frameon=False
    )
    fig.tight_layout()

    output_path = output_dir / "baseline_train_reward_and_kl_vs_grpo_step.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_kl_vs_accuracy_diagnostic(
    runs: list[dict], output_dir: Path, smoothing_window: int
) -> Path:
    """Create and save the kl vs accuracy diagnostic plot."""
    comparison_runs = [
        run for run in runs if run["name"] != "iterations-5h-rerun-2"
    ]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    run_handles = []

    for run in comparison_runs:
        accuracy_tags = (
            ("rewards/train/check_numbers_legacy",)
            if run["reward_profile"] == "baseline"
            else ("rewards/train/check_numbers",)
        )
        accuracy_events = scalar_events(run["accumulator"], accuracy_tags)
        kl_events = scalar_events(run["accumulator"], ("actor/train/kl",))
        accuracy_by_step = {event.step: event.value for event in accuracy_events}
        kl_by_step = {event.step: event.value for event in kl_events}
        common_steps = sorted(set(accuracy_by_step) & set(kl_by_step))
        number_maximum = component_configuration(run["reward_profile"])["number"][2]
        accuracy = [
            100.0 * accuracy_by_step[step] / number_maximum for step in common_steps
        ]
        kl = [kl_by_step[step] for step in common_steps]
        accuracy = centered_step_average(common_steps, accuracy, smoothing_window)
        kl = centered_step_average(common_steps, kl, smoothing_window)

        sampled_indices = [0]
        last_sampled_step = common_steps[0]
        for index, step in enumerate(common_steps[1:-1], start=1):
            if step - last_sampled_step >= smoothing_window:
                sampled_indices.append(index)
                last_sampled_step = step
        if sampled_indices[-1] != len(common_steps) - 1:
            sampled_indices.append(len(common_steps) - 1)
        accuracy = [accuracy[index] for index in sampled_indices]
        kl = [kl[index] for index in sampled_indices]

        color = RUN_COLORS[run["name"]]
        ax.plot(
            accuracy,
            kl,
            color=color,
            linewidth=1.7,
            alpha=0.85,
        )
        ax.scatter(
            accuracy[0],
            kl[0],
            color=color,
            marker="o",
            s=55,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.scatter(
            accuracy[-1],
            kl[-1],
            color=color,
            marker="X",
            s=75,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        run_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2,
                label=f"{run['display_name']} ({run['num_steps']:,})",
            )
        )

    ax.set_title(
        "GRPO diagnostic: policy KL vs training exact-match accuracy"
        f"\nCentered {smoothing_window}-step averages; circle = start, X = finish",
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel("Training exact-match accuracy (%)")
    ax.set_ylabel("KL divergence from reference policy (symlog scale)")
    ax.set_yscale("symlog", linthresh=0.01, base=10)
    ax.set_ylim(bottom=-0.005)
    ax.set_xlim(left=0)
    ax.grid(True, color="#d7dce2", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=run_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))

    output_path = output_dir / "diagnostic_kl_vs_train_accuracy.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_publication_pair(
    runs: list[dict], output_dir: Path, smoothing_window: int
) -> Path:
    """Create and save the publication pair plot."""
    comparison_runs = [
        run for run in runs if run["name"] != "iterations-5h-rerun-2"
    ]
    publication_style = {
        "font.family": "serif",
        "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(publication_style):
        fig = plt.figure(figsize=(7.1, 4.75))
        grid = fig.add_gridspec(
            2, 2, height_ratios=(1.0, 1.0), hspace=0.34, wspace=0.46
        )
        reward_ax = fig.add_subplot(grid[0, 0])
        diagnostic_ax = fig.add_subplot(grid[0, 1])
        behavior_ax = fig.add_subplot(grid[1, 0])
        length_ax = fig.add_subplot(grid[1, 1])
        kl_ax = reward_ax.twinx()
        run_handles = []

        for run in comparison_runs:
            color = RUN_COLORS[run["name"]]
            reward_steps, reward_wall_times, reward_values = (
                normalized_component_attainment(run)
            )
            train_kl_events = scalar_events(run["accumulator"], ("actor/train/kl",))
            train_kl_steps = [event.step for event in train_kl_events]
            train_kl_values = centered_step_average(
                train_kl_steps,
                [event.value for event in train_kl_events],
                smoothing_window,
            )
            reward_values = centered_step_average(
                reward_steps, reward_values, smoothing_window
            )
            reward_time = [
                active_hours(wall_time, run["start_time"], run["pauses"])
                for wall_time in reward_wall_times
            ]
            kl_time = [
                active_hours(event.wall_time, run["start_time"], run["pauses"])
                for event in train_kl_events
            ]
            reward_ax.plot(
                reward_time, reward_values, color=color, linewidth=1.3
            )
            kl_ax.plot(
                kl_time,
                train_kl_values,
                color=color,
                linewidth=1.15,
                linestyle="--",
                alpha=0.85,
            )

            accuracy_tag = (
                "rewards/train/check_numbers_legacy"
                if run["reward_profile"] == "baseline"
                else "rewards/train/check_numbers"
            )
            accuracy_events = scalar_events(run["accumulator"], (accuracy_tag,))
            accuracy_steps = [event.step for event in accuracy_events]
            number_maximum = component_configuration(run["reward_profile"])["number"][2]
            training_accuracy = centered_step_average(
                accuracy_steps,
                [100.0 * event.value / number_maximum for event in accuracy_events],
                smoothing_window,
            )
            accuracy_time = [
                active_hours(event.wall_time, run["start_time"], run["pauses"])
                for event in accuracy_events
            ]
            length_events = scalar_events(
                run["accumulator"], ("completions/train/mean_length",)
            )
            length_steps = [event.step for event in length_events]
            mean_length = centered_step_average(
                length_steps,
                [event.value for event in length_events],
                smoothing_window,
            )
            length_time = [
                active_hours(event.wall_time, run["start_time"], run["pauses"])
                for event in length_events
            ]
            behavior_ax.plot(
                accuracy_time,
                training_accuracy,
                color=color,
                linewidth=1.3,
            )
            length_ax.plot(
                length_time,
                mean_length,
                color=color,
                linewidth=1.3,
                alpha=0.9,
            )

            accuracy_by_step = {event.step: event.value for event in accuracy_events}
            kl_by_step = {event.step: event.value for event in train_kl_events}
            common_steps = sorted(set(accuracy_by_step) & set(kl_by_step))
            accuracy = centered_step_average(
                common_steps,
                [
                    100.0 * accuracy_by_step[step] / number_maximum
                    for step in common_steps
                ],
                smoothing_window,
            )
            diagnostic_kl = centered_step_average(
                common_steps,
                [kl_by_step[step] for step in common_steps],
                smoothing_window,
            )
            sampled_indices = [0]
            last_sampled_step = common_steps[0]
            for index, step in enumerate(common_steps[1:-1], start=1):
                if step - last_sampled_step >= smoothing_window:
                    sampled_indices.append(index)
                    last_sampled_step = step
            if sampled_indices[-1] != len(common_steps) - 1:
                sampled_indices.append(len(common_steps) - 1)
            accuracy = [accuracy[index] for index in sampled_indices]
            diagnostic_kl = [diagnostic_kl[index] for index in sampled_indices]
            diagnostic_ax.plot(
                accuracy,
                diagnostic_kl,
                color=color,
                linewidth=1.05,
                alpha=0.85,
            )
            diagnostic_ax.scatter(
                accuracy[0],
                diagnostic_kl[0],
                color=color,
                marker="o",
                s=19,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
            diagnostic_ax.scatter(
                accuracy[-1],
                diagnostic_kl[-1],
                color=color,
                marker="X",
                s=28,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
            run_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linewidth=1.5,
                    label=f"{run['display_name']} ({run['num_steps']:,})",
                )
            )

        reward_ax.set_xlim(0, 5)
        reward_ax.set_xlabel("Active training time (h)")
        reward_ax.set_ylabel("Component attainment")
        kl_ax.set_ylabel("")
        kl_ax.set_yscale("symlog", linthresh=0.01, base=10)
        kl_ax.set_ylim(bottom=-0.005)
        kl_ax.text(
            1.015,
            1.025,
            "KL",
            transform=kl_ax.transAxes,
            ha="left",
            va="bottom",
        )
        reward_ax.text(
            0.02,
            0.97,
            "(a)",
            transform=reward_ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        )
        metric_handles = [
            Line2D([0], [0], color="#1F2937", linewidth=1.4, label="Attainment"),
            Line2D(
                [0],
                [0],
                color="#1F2937",
                linewidth=1.2,
                linestyle="--",
                label="KL",
            ),
        ]
        reward_ax.legend(
            handles=metric_handles,
            loc="lower center",
            bbox_to_anchor=(0.43, 1.025),
            ncol=2,
            frameon=False,
            columnspacing=1.0,
            handlelength=2.2,
        )

        diagnostic_ax.set_xlim(left=0)
        diagnostic_ax.set_xlabel("Training exact match (%)")
        diagnostic_ax.set_ylabel("KL")
        diagnostic_ax.set_yscale("symlog", linthresh=0.01, base=10)
        diagnostic_ax.set_ylim(bottom=-0.005)
        diagnostic_ax.text(
            0.02,
            0.97,
            "(b)",
            transform=diagnostic_ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        )

        behavior_ax.set_xlim(0, 5)
        behavior_ax.set_ylim(bottom=0)
        behavior_ax.set_xlabel("Active training time (h)")
        behavior_ax.set_ylabel("Training exact match (%)")
        behavior_ax.text(
            0.02,
            0.96,
            "(c)",
            transform=behavior_ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        )

        length_ax.set_xlim(0, 5)
        length_ax.set_ylim(bottom=0)
        length_ax.set_xlabel("Active training time (h)")
        length_ax.set_ylabel("Mean response length (tokens)")
        length_ax.text(
            0.02,
            0.96,
            "(d)",
            transform=length_ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        )

        for axis in (reward_ax, diagnostic_ax, behavior_ax, length_ax):
            axis.grid(True, color="#CBD5E1", linewidth=0.45, alpha=0.7)
            axis.spines[["top", "right"]].set_visible(False)
        kl_ax.spines["top"].set_visible(False)
        fig.legend(
            handles=run_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.008),
            ncol=3,
            frameon=False,
            columnspacing=1.0,
            handlelength=2.4,
        )
        fig.subplots_adjust(left=0.085, right=0.935, top=0.92, bottom=0.195)

        output_path = output_dir / "publication_training_curves_and_diagnostic.pdf"
        fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)
    return output_path


def main() -> None:
    """Run the command-line entry point."""
    args = parse_args()
    if args.train_smoothing_window < 1:
        raise ValueError("--train-smoothing-window must be at least 1")
    if args.baseline_smoothing_window < 1:
        raise ValueError("--baseline-smoothing-window must be at least 1")
    experiments_path = REPO_ROOT / "configs/experiments.json"
    experiments = json.loads(experiments_path.read_text())
    run_dirs = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not run_dirs:
        raise FileNotFoundError(f"No run directories found in {args.input_dir}")

    runs = []
    for run_dir in run_dirs:
        accumulator = EventAccumulator(
            str(run_dir), size_guidance={"scalars": 0}
        ).Reload()
        start_time, pauses = timing_context(accumulator)
        experiment = experiment_for_run(run_dir.name, experiments)
        train_events = scalar_events(accumulator, ("rewards/train/mean",))
        runs.append(
            {
                "name": run_dir.name,
                "display_name": display_name(run_dir.name),
                "reward_profile": experiments[experiment]["env"]["REWARD_PROFILE"],
                "accumulator": accumulator,
                "start_time": start_time,
                "pauses": pauses,
                "num_steps": max(event.step for event in train_events),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for split, metrics in (("eval", EVAL_METRICS), ("train", TRAIN_METRICS)):
        outputs.extend(
            plot_metric(
                metric,
                axis,
                runs,
                args.output_dir,
                split,
                args.train_smoothing_window,
            )
            for metric in metrics
            for axis in ("training_step", "training_time")
        )
    outputs.append(
        plot_baseline_reward_and_kl(
            runs, args.output_dir, args.baseline_smoothing_window
        )
    )
    outputs.extend(
        plot_combined_reward_and_kl(
            runs,
            args.output_dir,
            axis,
            args.train_smoothing_window,
        )
        for axis in ("training_step", "training_time")
    )
    outputs.append(
        plot_kl_vs_accuracy_diagnostic(
            runs, args.output_dir, args.train_smoothing_window
        )
    )
    outputs.append(
        plot_publication_pair(runs, args.output_dir, args.train_smoothing_window)
    )
    for output in outputs:
        print(output.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
