"""Plot RND training curves from train.py metrics.csv files.

Example:
    python scripts/plot_rnd_results.py \
      --runs "Standard RND=runs/std_rnd_short" \
             "Adaptive 25k=runs/adaptive_25k_short" \
             "Adaptive 50k=runs/adaptive_50k_short" \
             "Adaptive 100k=runs/adaptive_100k_short" \
      --performance-labels "Standard RND" "Adaptive 25k" \
      --output-prefix rnd_short
"""

import argparse
import csv
import math
import os
import re

import matplotlib.pyplot as plt


def parse_run(value):
    if "=" not in value:
        raise ValueError(f"Run must use LABEL=PATH format, got: {value}")
    label, path = value.split("=", 1)
    return label, path


def read_metrics(run_dir):
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return read_tensorboard_metrics(run_dir)

    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = math.nan
            rows.append(parsed)
    return rows


def read_tensorboard_metrics(run_dir):
    """Fallback reader for runs created before metrics.csv was added."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(run_dir)
    acc.Reload()
    tags = set(acc.Tags().get("scalars", []))
    mapping = {
        "train/intr_reward": "intrinsic_reward_mean",
        "train/intr_reward_raw": "intrinsic_reward_raw_mean",
        "train/ep_success_rate": "success_rate",
        "train/ep_return_mean": "episode_return_mean",
        "train/ep_length_mean": "episode_length_mean",
        "adaptive_rnd/reset_count": "reset_count",
        "adaptive_rnd/rnd_step": "rnd_step",
    }
    by_step = {}
    for tag, key in mapping.items():
        if tag not in tags:
            continue
        for event in acc.Scalars(tag):
            row = by_step.setdefault(event.step, {"steps": float(event.step)})
            row[key] = float(event.value)

    reset_events = parse_reset_events(run_dir)
    for step in reset_events:
        row = by_step.setdefault(step, {"steps": float(step)})
        row["reset_count"] = max(row.get("reset_count", 0), 1)

    return [by_step[step] for step in sorted(by_step)]


def parse_reset_events(run_dir):
    log_path = os.path.join(run_dir, "train.log")
    if not os.path.exists(log_path):
        return []
    steps = []
    pattern = re.compile(r"AdaptiveRND reset #\d+ at rnd_step=(\d+)")
    with open(log_path, errors="ignore") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                steps.append(float(match.group(1)))
    return steps


def series(rows, key):
    xs, ys = [], []
    for row in rows:
        y = row.get(key, math.nan)
        if not math.isnan(y):
            xs.append(row["steps"])
            ys.append(y)
    return xs, ys


def reset_steps(rows):
    steps = []
    prev = 0
    for row in rows:
        count = int(row.get("reset_count", 0))
        if count > prev:
            steps.append(row["steps"])
        prev = count
    return steps


def plot_intrinsic(runs, output_path):
    plt.figure(figsize=(10, 5))
    for label, rows in runs:
        xs, ys = intrinsic_series(rows)
        plt.plot(xs, ys, label=label, linewidth=1.6)
        for step in reset_steps(rows):
            plt.axvline(step, color="gray", alpha=0.15, linewidth=0.8)
    plt.title("Intrinsic Reward Mean")
    plt.xlabel("Training steps")
    plt.ylabel("Intrinsic reward mean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


def intrinsic_series(rows):
    key = (
        "intrinsic_reward_raw_mean"
        if any("intrinsic_reward_raw_mean" in row for row in rows)
        else "intrinsic_reward_mean"
    )
    return series(rows, key)


def plot_intrinsic_log(runs, output_path):
    """Plot intrinsic reward on log scale so collapsed baselines remain visible."""
    plt.figure(figsize=(10, 5))
    eps = 1e-8
    for label, rows in runs:
        xs, ys = intrinsic_series(rows)
        ys = [max(y, eps) for y in ys]
        plt.plot(xs, ys, label=label, linewidth=1.6)
    plt.yscale("log")
    plt.title("Intrinsic Reward Mean (log scale)")
    plt.xlabel("Training steps")
    plt.ylabel("Intrinsic reward mean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


def plot_intrinsic_relative(runs, output_path):
    """Normalize each curve by its own max to compare decay/reset timing."""
    plt.figure(figsize=(10, 5))
    for label, rows in runs:
        xs, ys = intrinsic_series(rows)
        denom = max(ys) if ys else 1.0
        denom = denom if denom > 0 else 1.0
        plt.plot(xs, [y / denom for y in ys], label=label, linewidth=1.6)
    plt.title("Intrinsic Reward Mean (relative to each run max)")
    plt.xlabel("Training steps")
    plt.ylabel("Relative intrinsic reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


def plot_performance(runs, labels, metric, output_path):
    selected = [(label, rows) for label, rows in runs if not labels or label in labels]
    plt.figure(figsize=(10, 5))
    for label, rows in selected:
        xs, ys = series(rows, metric)
        plt.plot(xs, ys, label=label, linewidth=1.8)
    title = "Success Rate" if metric == "success_rate" else "Episode Return Mean"
    plt.title(title)
    plt.xlabel("Training steps")
    plt.ylabel(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="LABEL=RUN_DIR entries")
    parser.add_argument("--performance-labels", nargs="*", default=None)
    parser.add_argument(
        "--performance-metric",
        choices=["success_rate", "episode_return_mean"],
        default="success_rate",
    )
    parser.add_argument("--output-prefix", default="rnd_results")
    args = parser.parse_args()

    runs = [(label, read_metrics(path)) for label, path in map(parse_run, args.runs)]
    plot_intrinsic(runs, f"{args.output_prefix}_intrinsic_reward.png")
    plot_intrinsic_log(runs, f"{args.output_prefix}_intrinsic_reward_log.png")
    plot_intrinsic_relative(runs, f"{args.output_prefix}_intrinsic_reward_relative.png")
    plot_performance(
        runs,
        args.performance_labels,
        args.performance_metric,
        f"{args.output_prefix}_{args.performance_metric}.png",
    )


if __name__ == "__main__":
    main()
