"""Plot multi-seed RND comparisons with mean and standard deviation.

Example:
    python scripts/plot_multiseed_rnd_results.py \
      --groups "Std RND obsnorm=runs/std_rnd_obsnorm_n2_seed0,runs/std_rnd_obsnorm_n2_seed1,runs/std_rnd_obsnorm_n2_seed2" \
               "Adaptive coeff 0.001=runs/adaptive_25k_obsnorm_n2_seed0_coeff001,runs/adaptive_25k_obsnorm_n2_seed1_coeff001,runs/adaptive_25k_obsnorm_n2_seed2_coeff001" \
      --output-prefix obsnorm_multiseed
"""

import argparse
import csv
import math
import os
import re

import matplotlib.pyplot as plt
import numpy as np


TRAINING_DONE_RE = re.compile(
    r"final success rate \(last 50 ep\): ([\d.]+)% \| first success: (.+)$"
)


def parse_group(value):
    if "=" not in value:
        raise ValueError(f"Group must use LABEL=PATH1,PATH2 format, got: {value}")
    label, paths = value.split("=", 1)
    return label, [path.strip() for path in paths.split(",") if path.strip()]


def read_metrics(run_dir):
    path = os.path.join(run_dir, "metrics.csv")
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


def read_final_result(run_dir):
    log_path = os.path.join(run_dir, "train.log")
    with open(log_path, errors="ignore") as f:
        for line in f:
            match = TRAINING_DONE_RE.search(line)
            if not match:
                continue
            final_success = float(match.group(1)) / 100.0
            first_success_text = match.group(2).strip()
            if first_success_text == "never":
                first_success = math.nan
            else:
                first_success = float(first_success_text.replace("step", "").replace(",", "").strip())
            return final_success, first_success
    raise ValueError(f"No final result found in {log_path}")


def metric_by_step(rows, metric):
    return {row["steps"]: row.get(metric, math.nan) for row in rows}


def aggregate_group(run_dirs, metric):
    per_run = [metric_by_step(read_metrics(run_dir), metric) for run_dir in run_dirs]
    steps = sorted(set.intersection(*(set(run.keys()) for run in per_run)))
    values = np.array([[run[step] for step in steps] for run in per_run], dtype=float)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0, ddof=1) if len(run_dirs) > 1 else np.zeros_like(mean)
    return np.array(steps), mean, std


def plot_metric(groups, metric, title, ylabel, output_path, xlim=None):
    plt.figure(figsize=(10, 5))
    for label, run_dirs in groups:
        steps, mean, std = aggregate_group(run_dirs, metric)
        if xlim is not None:
            mask = steps <= xlim
            steps, mean, std = steps[mask], mean[mask], std[mask]
        plt.plot(steps, mean, label=f"{label} mean", linewidth=2.0)
        plt.fill_between(steps, mean - std, mean + std, alpha=0.18)
    plt.title(title)
    plt.xlabel("Training steps")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def write_summary(groups, output_path):
    rows = []
    for label, run_dirs in groups:
        finals = []
        firsts = []
        for run_dir in run_dirs:
            final_success, first_success = read_final_result(run_dir)
            finals.append(final_success)
            firsts.append(first_success)
            rows.append(
                {
                    "group": label,
                    "run": run_dir,
                    "final_success_rate": final_success,
                    "first_success_step": first_success,
                }
            )

        final_arr = np.array(finals, dtype=float)
        first_arr = np.array(firsts, dtype=float)
        rows.append(
            {
                "group": f"{label} mean_std",
                "run": "",
                "final_success_rate": f"{np.nanmean(final_arr):.6f} +/- {np.nanstd(final_arr, ddof=1):.6f}",
                "first_success_step": f"{np.nanmean(first_arr):.1f} +/- {np.nanstd(first_arr, ddof=1):.1f}",
            }
        )

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group", "run", "final_success_rate", "first_success_step"],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_first_success(groups, output_path):
    labels = []
    means = []
    stds = []
    all_firsts = []
    for label, run_dirs in groups:
        firsts = np.array([read_final_result(run_dir)[1] for run_dir in run_dirs], dtype=float)
        labels.append(label)
        means.append(np.nanmean(firsts))
        stds.append(np.nanstd(firsts, ddof=1) if len(firsts) > 1 else 0.0)
        all_firsts.append(firsts)

    x = np.arange(len(labels))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, means, yerr=stds, capsize=10, color=colors[:len(labels)], alpha=0.75, zorder=2)
    # scatter individual seed points on top
    for i, firsts in enumerate(all_firsts):
        ax.scatter(
            np.full_like(firsts, x[i]),
            firsts,
            color=colors[i],
            edgecolors="black",
            zorder=3,
            s=60,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("First success step (lower = faster)")
    ax.set_title("First Success Step Mean ± Std (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", required=True, help="LABEL=RUN_DIR1,RUN_DIR2 entries")
    parser.add_argument("--output-prefix", default="multiseed_rnd")
    args = parser.parse_args()

    groups = [parse_group(value) for value in args.groups]
    # Full success rate (may look flat if both reach 100% quickly)
    plot_metric(
        groups,
        "success_rate",
        "Success Rate Across Seeds",
        "Success rate",
        f"{args.output_prefix}_success_rate_mean_std.png",
    )
    # Zoomed to first 50k steps — shows ramp-up difference
    plot_metric(
        groups,
        "success_rate",
        "Success Rate (first 50k steps)",
        "Success rate",
        f"{args.output_prefix}_success_rate_zoom50k.png",
        xlim=50000,
    )
    plot_metric(
        groups,
        "intrinsic_reward_raw_mean",
        "Raw Intrinsic Reward Across Seeds",
        "Raw intrinsic reward mean",
        f"{args.output_prefix}_intrinsic_reward_mean_std.png",
    )
    plot_first_success(groups, f"{args.output_prefix}_first_success_mean_std.png")
    write_summary(groups, f"{args.output_prefix}_summary.csv")


if __name__ == "__main__":
    main()
