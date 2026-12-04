"""Recreate the evaluation and training curves from saved CSV files."""
import csv
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

SEEDS = (2, 3)
MILESTONES = [50_000, 250_000, *range(500_000, 5_000_001, 500_000)]


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def band(ax, x, values, color, *, lower_bound=None, upper_bound=None, marker=None):
    avg = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    lo, hi = avg - sd, avg + sd
    if lower_bound is not None:
        lo = np.maximum(lower_bound, lo)
    if upper_bound is not None:
        hi = np.minimum(upper_bound, hi)
    ax.fill_between(x, lo, hi, color=color, alpha=.18, lw=0, label="±1 seed SD")
    ax.plot(x, avg, color=color, linewidth=1.8, marker=marker, markersize=3.8, label="Seed mean")
    return avg, sd


def plot_training(ax, rows_by_seed, field, color, window, lower_bound=None):
    steps = [[int(r["step"]) for r in rows] for rows in rows_by_seed]
    assert steps[0] == steps[1]
    values = np.asarray([[float(r[field]) for r in rows] for rows in rows_by_seed])
    if window > 1:
        values = np.lib.stride_tricks.sliding_window_view(values, window, axis=1).mean(axis=-1)
    x = np.asarray(steps[0][window - 1:]) / 1_000_000
    avg, sd = band(ax, x, values, color, lower_bound=lower_bound)
    for line, dash in zip(values, ("--", ":")):
        ax.plot(x, line, color=color, linewidth=.8, linestyle=dash, alpha=.45)
    print(field, "last mean/SD", avg[-1], sd[-1], "per seed", values[:, -1])


def stage_data(evaluations, stage):
    output = []
    for seed in SEEDS:
        for milestone in MILESTONES:
            group = [row for row in evaluations if row["stage"] == stage and
                     int(row["training_seed"]) == seed and int(row["milestone"]) == milestone]
            sampled = [r for r in group if r["mode"] == "sampled"]
            greedy, = [r for r in group if r["mode"] == "greedy"]
            assert sorted(int(r["evaluation_seed"]) for r in sampled) == list(range(10))
            distances = np.asarray([int(r["max_x"]) for r in sampled])
            output.append(dict(seed=seed, stage=stage, milestone=milestone,
                               train_step=int(greedy["train_step"]),
                               sampled_mean_x=distances.mean(), sampled_episode_sd=distances.std(ddof=1),
                               sampled_clears=sum(r["completed"] == "True" for r in sampled),
                               greedy_x=int(greedy["max_x"]), greedy_clear=greedy["completed"] == "True"))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/single-stage"))
    parser.add_argument("--evaluations", type=Path, help="Directory containing evaluation CSVs")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the figures and summary")
    args = parser.parse_args()
    runs_root = args.runs
    evaluation_root = args.evaluations or runs_root
    output = args.out
    if output.exists():
        parser.error("--out must be a new directory")
    runs = [read(runs_root / f"seed-{seed}" / "training.csv") for seed in SEEDS]
    for run in runs:
        steps = [int(r["step"]) for r in run]
        assert steps == list(range(2048, 5_000_000, 2048)) + [5_000_000]
        assert [r["aux_ran"] == "True" for r in run] == [i % 32 == 0 for i in range(1, len(run) + 1)]
        numeric = [k for k in run[0] if k not in ("step", "aux_ran")]
        assert np.isfinite([[float(r[k]) for k in numeric] for r in run]).all()
    evaluation = read(evaluation_root / "checkpoint_evaluation.csv")
    assert len(evaluation) == len(SEEDS) * len(MILESTONES) * 2 * 11

    ink, muted, grid = "#16283A", "#50667A", "#DCE6EF"
    teal, blue, red = "#087F80", "#3659A5", "#A74338"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
        "axes.labelcolor": ink, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": "#BDC9D6", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "xtick.color": muted, "ytick.color": muted,
        "legend.frameon": False, "legend.fontsize": 8.5, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.25), sharex=True)
    fig.subplots_adjust(left=.075, right=.975, top=.84, bottom=.16, wspace=.33, hspace=.48)
    fig.text(.075, .946, "DCPG single-stage training across two seeds", fontsize=22, weight="bold")
    fig.text(.075, .909, "Seeds 2 and 3  |  Reward normalization  |  World 1-1  |  5,000,000 steps per seed",
             fontsize=10.5, color=muted)
    for ax in axes.flat:
        ax.grid(axis="y", color=grid, linewidth=.8)
        ax.set_xlim(0, 5.1)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.tick_params(axis="both", length=3)
    for ax in axes[1]:
        ax.set_xlabel("Training environment steps (millions)")

    full = [run[:-1] for run in runs]
    aux = [[r for r in run if r["aux_ran"] == "True"] for run in runs]
    for ax, source, field, title, unit, color, window, floor in [
        (axes[0, 0], full, "mean_reward", "Raw training reward", "Reward per step", teal, 25, None),
        (axes[0, 1], full, "dist_entropy", "Policy entropy", "Entropy (nats)", blue, 25, 0),
        (axes[0, 2], aux, "value_loss", "Auxiliary critic fitting", "Normalized loss (symlog scale)", red, 1, 0),
    ]:
        plot_training(ax, source, field, color, window, floor)
        ax.set_title(title, pad=9)
        ax.set_ylabel(unit)
        if floor == 0:
            ax.set_ylim(bottom=0)
        if field == "value_loss":
            ax.set_yscale("symlog", linthresh=.005)
        ax.legend(loc="best", ncol=2)

    summary = []
    clears = axes[1, 2]
    for ax, stage, title, color in [
        (axes[1, 0], "1-1", "World 1-1 · Training stage", teal),
        (axes[1, 1], "1-4", "World 1-4 · Held-out stage", blue),
    ]:
        grouped = stage_data(evaluation, stage)
        steps = np.asarray([r["train_step"] for r in grouped]).reshape(2, -1)
        assert (steps[0] == steps[1]).all()
        x = steps[0] / 1_000_000
        sample = np.asarray([r["sampled_mean_x"] for r in grouped]).reshape(2, -1)
        greedy = np.asarray([r["greedy_x"] for r in grouped]).reshape(2, -1)
        clear = np.asarray([r["sampled_clears"] / 10 for r in grouped]).reshape(2, -1)
        avg, sd = band(ax, x, sample, color, lower_bound=0, marker="o")
        ax.lines[0].set_label("Sampled mean")
        gavg, gsd = greedy.mean(axis=0), greedy.std(axis=0, ddof=1)
        ax.plot(x, gavg, color=muted, linewidth=1.15, ls="--", marker=".", label="Greedy mean")
        ax.set_title(title, pad=9)
        ax.set_ylabel("Furthest x-position (pixels)")
        ax.legend(loc="best")
        cavg, csd = band(clears, x, clear, color, lower_bound=0, upper_bound=1,
                         marker="o" if stage == "1-1" else "x")
        for i, milestone in enumerate(MILESTONES):
            summary.append(dict(stage=stage, milestone=milestone, train_step=steps[0, i],
                                sampled_mean_x=avg[i], sampled_seed_sd=sd[i],
                                sampled_clear_rate=cavg[i], sampled_clear_seed_sd=csd[i],
                                greedy_mean_x=gavg[i], greedy_seed_sd=gsd[i]))
        print("Final", stage, "sampled across seeds mean, SD, clear rate", avg[-1], sd[-1], cavg[-1],
              "greedy mean and SD", gavg[-1], gsd[-1])
        print("Final individual seeds", [r for r in grouped if r["milestone"] == 5_000_000])

    clears.set_title("Stage clearance", pad=9)
    clears.set_ylabel("Sampled episodes cleared")
    clears.set_ylim(-.04, 1.04)
    clears.yaxis.set_major_locator(MultipleLocator(.25))
    clears.yaxis.set_major_formatter(PercentFormatter(1))
    clears.legend(handles=[Line2D([0], [0], color=teal, marker="o", label="World 1-1"),
                           Line2D([0], [0], color=blue, marker="x", label="World 1-4")], loc="best")
    fig.text(.075, .096, "Bands show ±1 sample standard deviation across seeds 2 and 3. Reward and entropy use trailing 25-rollout means per seed.",
             color=muted, fontsize=9)
    fig.text(.075, .064, "Each evaluation point averages 10 sampled episodes per seed before aggregation. Thin training lines show individual seeds.",
             color=muted, fontsize=9)
    output.mkdir(parents=True)
    with (output / "checkpoint_summary.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    fig.savefig(output / "learning_curves.png", dpi=200)


if __name__ == "__main__":
    main()

