"""Recreate the evaluation and training curves from saved CSV files."""
import csv
from pathlib import Path
from statistics import mean, stdev
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

SEEDS = (2, 3, 4)
MILESTONES = [50_000, 250_000, *range(500_000, 5_000_001, 500_000)]
TEAL, BLUE, RED, PURPLE = "#007F7C", "#345CAE", "#A3463B", "#7359A7"
INK, MUTED, GRID = "#142739", "#4E6477", "#DCE6EF"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def band(ax, steps, values, color, label, marker=None, bounds=(-np.inf, np.inf)):
    avg = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    x = steps / 1_000_000
    ax.fill_between(x, np.clip(avg - sd, *bounds), np.clip(avg + sd, *bounds),
                    color=color, alpha=.18, lw=0)
    ax.plot(x, avg, color=color, linewidth=1.85, marker=marker, markersize=3.8, label=label)
    return avg, sd


def check_training(runs):
    for seed, rows in zip(SEEDS, runs):
        assert [int(r["step"]) for r in rows] == [*range(2048, 5_000_000, 2048), 5_000_000]
        assert [r["aux_ran"] == "True" for r in rows] == [i % 32 == 0 for i in range(1, len(rows) + 1)]
        fields = [k for k in rows[0] if k not in ("step", "aux_ran")]
        assert np.isfinite([[float(r[k]) for k in fields] for r in rows]).all()
        aux = [r for r in rows if r["aux_ran"] == "True"]
        print(f"Seed {seed}: {len(rows)} rollouts, {len(aux)} auxiliary updates")
        for field in fields:
            observed = aux if field in ("value_loss", "policy_dist") else rows
            values = [float(r[field]) for r in observed]
            print(f"  {field}: min {min(values):.6f}, max {max(values):.6f}, "
                  f"last {values[-1]:.6f}, last25 {mean(values[-25:]):.6f}")


def evaluation_summary(logs):
    summary = []
    for seed, rows in zip(SEEDS, logs):
        assert len(rows) == len(MILESTONES) * 11
        for milestone in MILESTONES:
            group = [r for r in rows if int(r["milestone"]) == milestone]
            sampled = [r for r in group if r["mode"] == "sampled"]
            greedy, = [r for r in group if r["mode"] == "greedy"]
            assert all(int(r["training_seed"]) == seed for r in group)
            assert {r["train_step"] for r in group} == {greedy["train_step"]}
            assert sorted(int(r["evaluation_seed"]) for r in sampled) == list(range(10))
            scores = [int(r["game_score"]) for r in sampled]
            stages = [int(r["stages_cleared"]) for r in sampled]
            summary.append(dict(training_seed=seed, milestone=milestone,
                                train_step=int(greedy["train_step"]), sampled_episodes=len(sampled),
                                sampled_score_mean=mean(scores), sampled_score_episode_sd=stdev(scores),
                                sampled_stages_mean=mean(stages), sampled_stages_episode_sd=stdev(stages),
                                sampled_clear_rate_1_1=sum(s >= 1 for s in stages) / len(stages),
                                sampled_clear_rate_1_2=sum(s >= 2 for s in stages) / len(stages),
                                sampled_best_stages=max(stages), greedy_score=int(greedy["game_score"]),
                                greedy_stages=int(greedy["stages_cleared"]),
                                greedy_last_stage=greedy["last_stage"], greedy_max_x=int(greedy["max_x"])))
        summaries = [r for r in summary if r["training_seed"] == seed]
        later = [r for r in rows if int(r["stages_cleared"]) >= 2]
        reached = [r for r in rows if r["last_stage"] == "1-2"]
        print(f"Seed {seed} milestone, sampled score, stages, greedy score, stages:")
        for r in summaries:
            print(f"  {r['milestone']:>8}: {r['sampled_score_mean']:>7.0f}, {r['sampled_stages_mean']:.2f}, "
                  f"{r['greedy_score']:>6}, {r['greedy_stages']}")
        print(f"  Final: {summaries[-1]}")
        print(f"  Cleared World 1-2 or beyond: {len(later)} of {len(rows)} evaluation episodes")
        if reached:
            print(f"  Max x while ending in World 1-2: {max(int(r['max_x']) for r in reached)}")
    return summary


def plot_seed_four(output, evaluation):
    rows = [r for r in evaluation if r["training_seed"] == 4]
    output = output / "seed-4"
    output.mkdir(parents=True)
    steps = np.asarray([r["train_step"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.1), sharex=True)
    fig.subplots_adjust(left=.105, right=.97, top=.75, bottom=.225, wspace=.29)
    fig.text(.105, .927, "DCPG full-game evaluation · Seed 4", fontsize=19, weight="bold")
    fig.text(.105, .86, "Super Mario Bros.  |  5 million environment steps",
             fontsize=10, color=MUTED)
    for ax, field, title, ylabel, color in (
        (axes[0], "score", "Game score", "Score (game points)", TEAL),
        (axes[1], "stages", "Stages cleared", "Stages per episode", BLUE),
    ):
        x = steps / 1_000_000
        avg = np.asarray([r[f"sampled_{field}_mean"] for r in rows])
        sd = np.asarray([r[f"sampled_{field}_episode_sd"] for r in rows])
        greedy = [r[f"greedy_{field}"] for r in rows]
        ax.fill_between(x, np.maximum(avg - sd, 0), avg + sd, color=color, alpha=.18, lw=0)
        ax.plot(x, avg, color=color, linewidth=1.85, marker="o", ms=3.8, label="Sampled mean")
        ax.plot(x, greedy, color=MUTED, linewidth=1.15, ls="--", marker=".", label="Greedy")
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.set(xlim=(0, 5.1), ylabel=ylabel, xlabel="Training environment steps (millions)")
        ax.set_title(title, pad=9)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.legend(loc="upper left")
    fig.text(.105, .093, "Shading shows ±1 sample standard deviation across the 10 sampled episodes at each checkpoint.",
             fontsize=9, color=MUTED)
    fig.text(.105, .049, "Greedy points show one episode per checkpoint. Bands are clipped at zero.", fontsize=9, color=MUTED)
    with (output / "checkpoint_summary.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig.savefig(output / "learning_curves.png", dpi=220)
    fig.savefig(output / "learning_curves.svg")
    plt.close(fig)
    print(f"Saved seed-4 curves and summary to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/full-game"))
    parser.add_argument("--evaluations", type=Path, help="Directory containing evaluation CSVs")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the figures and summary")
    args = parser.parse_args()
    runs_root = args.runs
    evaluation_root = args.evaluations or runs_root
    output = args.out
    if output.exists():
        parser.error("--out must be a new directory")
    runs = [read_csv(runs_root / f"seed-{seed}" / "training.csv") for seed in SEEDS]
    logs = [read_csv(evaluation_root / f"seed-{seed}" / "full_game_evaluation.csv") for seed in SEEDS]
    check_training(runs)
    evaluation = evaluation_summary(logs)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": "#B9CAD7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "legend.fontsize": 8.5, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), sharex=True)
    fig.subplots_adjust(left=.075, right=.975, top=.84, bottom=.16, wspace=.33, hspace=.43)
    fig.text(.075, .949, "DCPG full-game training in Super Mario Bros.", fontsize=22, weight="bold")
    fig.text(.075, .911, "Seeds 2, 3, and 4  |  5 million environment steps per seed",
             fontsize=10.5, color=MUTED)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.set_xlim(0, 5.1)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.tick_params(axis="both", length=3)
    for ax in axes[1]:
        ax.set_xlabel("Training environment steps (millions)")

    steps = np.asarray([r["train_step"] for r in evaluation]).reshape(len(SEEDS), -1)
    assert (steps == steps[0]).all()
    summary = [dict(milestone=milestone, train_step=step)
               for milestone, step in zip(MILESTONES, steps[0])]
    for ax, field, greedy_field, title, ylabel, color in (
        (axes[0, 0], "score", "greedy_score", "Game score", "Score (game points)", TEAL),
        (axes[0, 1], "stages", "greedy_stages", "Stages cleared", "Stages per episode", BLUE),
    ):
        values = np.asarray([r[f"sampled_{field}_mean"] for r in evaluation]).reshape(len(SEEDS), -1)
        avg, sd = band(ax, steps[0], values, color, "Sampled mean", "o", (0, np.inf))
        greedy = np.asarray([r[greedy_field] for r in evaluation]).reshape(len(SEEDS), -1)
        gavg, gsd = greedy.mean(axis=0), greedy.std(axis=0, ddof=1)
        ax.plot(steps[0] / 1_000_000, gavg, color=MUTED, linewidth=1.15, ls="--", marker=".",
                label="Greedy mean")
        ax.set_title(title, pad=9)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left")
        for i, r in enumerate(summary):
            r.update({f"sampled_{field}_mean": avg[i], f"sampled_{field}_seed_sd": sd[i],
                      f"greedy_{field}_mean": gavg[i], f"greedy_{field}_seed_sd": gsd[i]})
        print(f"Final sampled {field} mean / seed SD: {avg[-1]:.3f} / {sd[-1]:.3f}")

    clears = axes[0, 2]
    for stage, color, marker in (("1_1", TEAL, "o"), ("1_2", PURPLE, "x")):
        field = f"sampled_clear_rate_{stage}"
        values = np.asarray([r[field] for r in evaluation]).reshape(len(SEEDS), -1)
        avg, sd = band(clears, steps[0], values, color, "World " + stage.replace("_", "-"), marker, (0, 1))
        for i, r in enumerate(summary):
            r.update({f"{field}_mean": avg[i], f"{field}_seed_sd": sd[i]})
    clears.set_title("Stage clear rates", pad=9)
    clears.set_ylabel("Sampled episodes cleared")
    clears.set_ylim(-.05, 1.05)
    clears.yaxis.set_major_locator(MultipleLocator(.25))
    clears.yaxis.set_major_formatter(PercentFormatter(1))
    clears.legend(loc="center right")

    full = [rows[:-1] for rows in runs]
    aux = [[r for r in rows if r["aux_ran"] == "True"] for rows in runs]
    for ax, rows, field, title, ylabel, color, window in (
        (axes[1, 0], full, "mean_reward", "Raw training reward", "Reward per step", TEAL, 25),
        (axes[1, 1], full, "dist_entropy", "Policy entropy", "Entropy (nats)", BLUE, 25),
        (axes[1, 2], aux, "value_loss", "Auxiliary critic loss", "Loss (symlog scale)", RED, 1),
    ):
        train_steps = np.asarray([int(r["step"]) for r in rows[0]])[window - 1:]
        values = np.asarray([[float(r[field]) for r in seed_rows] for seed_rows in rows])
        if window > 1:
            values = np.lib.stride_tricks.sliding_window_view(values, window, axis=1).mean(axis=-1)
        bounds = (-np.inf, np.inf) if field == "mean_reward" else (0, np.inf)
        avg, sd = band(ax, train_steps, values, color, "Seed mean", bounds=bounds)
        for line, ls in zip(values, ("--", ":", "-.")):
            ax.plot(train_steps / 1_000_000, line, color=color, lw=.85, ls=ls, alpha=.48)
        ax.set_title(title, pad=9)
        ax.set_ylabel(ylabel)
        if field == "value_loss":
            ax.set_yscale("symlog", linthresh=.005)
            ax.set_ylim(bottom=0)
        print(f"Plotted final {field}: {avg[-1]:.6f} +/- {sd[-1]:.6f}, per seed {values[:, -1]}")

    fig.text(.075, .102, "Shading shows ±1 sample standard deviation across the three training seeds. Bands are clipped at metric bounds.",
             color=MUTED, fontsize=9)
    fig.text(.075, .074, "Each sampled evaluation point averages 10 episodes per seed. Greedy points use one episode per seed.",
             color=MUTED, fontsize=9)
    fig.text(.075, .046, "Reward and entropy use trailing 25-rollout means. Thin lines show individual seeds. Critic loss uses auxiliary updates only.",
             color=MUTED, fontsize=9)

    output.mkdir(parents=True)
    with (output / "checkpoint_summary.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    fig.savefig(output / "learning_curves.png", dpi=220)
    fig.savefig(output / "learning_curves.svg")
    plot_seed_four(output, evaluation)
    print(f"Saved curves and summary to {output}")


if __name__ == "__main__":
    main()




