
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path("submission_separate_dcpg_5M_optimized")
WINDOW = 5
SEEDS = [2, 3, 4]

seed_data = {}


# --------------------------------------------------
# Load evaluation results
# --------------------------------------------------

for seed in SEEDS:

    folder = BASE_DIR / f"seed_{seed}"
    csv_path = folder / "scores.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    with open(csv_path, newline="") as f:
        records = list(csv.DictReader(f))

    steps = np.array([
        int(row["environment_steps"]) for row in records
    ])

    scores = np.array([
        float(row["game_score"]) for row in records
    ])

    if len(steps) == 0:
        raise ValueError(f"No evaluation results for seed {seed}")

    if len(set(steps)) != len(steps):
        raise ValueError(f"Duplicate evaluation steps for seed {seed}")

    seed_data[seed] = (steps, scores)

    print(
        f"Loaded seed {seed}: {len(scores)} evaluations, "
        f"last step = {steps[-1]}"
    )


# --------------------------------------------------
# Individual seed moving-average graphs
# --------------------------------------------------

for seed in SEEDS:

    folder = BASE_DIR / f"seed_{seed}"
    steps, scores = seed_data[seed]

    if len(scores) < WINDOW:
        print(f"Seed {seed}: insufficient evaluations")
        continue

    moving_average = np.convolve(
        scores,
        np.ones(WINDOW) / WINDOW,
        mode="valid"
    )

    ma_steps = steps[WINDOW - 1:]

    plt.figure(figsize=(10, 6))

    plt.plot(
        ma_steps,
        moving_average,
        label="5-evaluation moving average"
    )

    plt.xlabel("Environment steps")
    plt.ylabel("Average game score")
    plt.title(
        f"Optimized Separate DCPG - Seed {seed} "
        "(5-Evaluation MA)"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output = folder / "score_moving_average_5.png"

    plt.savefig(output, dpi=150)
    plt.close()

    print(f"Saved: {output}")


# --------------------------------------------------
# Combined graph: all three seeds
# --------------------------------------------------

common_steps = set(seed_data[2][0])

for seed in [3, 4]:
    common_steps &= set(seed_data[seed][0])

common_steps = np.array(sorted(common_steps))

if len(common_steps) < WINDOW:
    raise ValueError(
        "Not enough common evaluation steps across all three seeds."
    )

aligned_scores = []

for seed in SEEDS:

    steps, scores = seed_data[seed]
    score_lookup = dict(zip(steps, scores))

    aligned_scores.append([
        score_lookup[step] for step in common_steps
    ])

aligned_scores = np.array(aligned_scores)

mean_scores = aligned_scores.mean(axis=0)
std_scores = aligned_scores.std(axis=0)


# Save three-seed combined CSV.

with open(
    BASE_DIR / "combined_scores.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "environment_steps",
        "seed_2",
        "seed_3",
        "seed_4",
        "mean_score",
        "std_score"
    ])

    for i, step in enumerate(common_steps):

        writer.writerow([
            step,
            *aligned_scores[:, i],
            mean_scores[i],
            std_scores[i]
        ])


# Three-seed original mean graph.

plt.figure(figsize=(10, 6))

for i, seed in enumerate(SEEDS):

    plt.plot(
        common_steps,
        aligned_scores[i],
        alpha=0.5,
        label=f"Seed {seed}"
    )

plt.plot(
    common_steps,
    mean_scores,
    linewidth=2.5,
    label="Mean score"
)

plt.fill_between(
    common_steps,
    mean_scores - std_scores,
    mean_scores + std_scores,
    alpha=0.2,
    label="Standard deviation"
)

plt.xlabel("Environment steps")
plt.ylabel("Game score")
plt.title("Optimized Separate DCPG - Three-Seed Mean")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    BASE_DIR / "combined_mean_score.png",
    dpi=150
)

plt.close()


# Three-seed moving average graph.

combined_ma = np.convolve(
    mean_scores,
    np.ones(WINDOW) / WINDOW,
    mode="valid"
)

ma_steps = common_steps[WINDOW - 1:]

plt.figure(figsize=(10, 6))

plt.plot(
    ma_steps,
    combined_ma,
    linewidth=2,
    label="5-evaluation moving average"
)

plt.xlabel("Environment steps")
plt.ylabel("Average game score")

plt.title(
    "Optimized Separate DCPG - Three-Seed "
    "5-Evaluation Moving Average"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    BASE_DIR / "combined_mean_score_moving_average_5.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# Combined graph: Seeds 2 and 3 only
# --------------------------------------------------

selected_seeds = [2, 3]

common_steps_23 = (
    set(seed_data[2][0]) &
    set(seed_data[3][0])
)

common_steps_23 = np.array(
    sorted(common_steps_23)
)

if len(common_steps_23) < WINDOW:
    raise ValueError(
        "Not enough common evaluation steps for Seeds 2 and 3."
    )

scores_23 = []

for seed in selected_seeds:

    steps, scores = seed_data[seed]
    lookup = dict(zip(steps, scores))

    scores_23.append([
        lookup[step] for step in common_steps_23
    ])

scores_23 = np.array(scores_23)

mean_23 = scores_23.mean(axis=0)
std_23 = scores_23.std(axis=0)


# Save Seed 2 and Seed 3 combined CSV.

with open(
    BASE_DIR / "combined_scores_seed2_seed3.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "environment_steps",
        "seed_2",
        "seed_3",
        "mean_score",
        "std_score"
    ])

    for i, step in enumerate(common_steps_23):

        writer.writerow([
            step,
            scores_23[0, i],
            scores_23[1, i],
            mean_23[i],
            std_23[i]
        ])


# Original two-seed mean graph.

plt.figure(figsize=(10, 6))

plt.plot(
    common_steps_23,
    scores_23[0],
    alpha=0.5,
    label="Seed 2"
)

plt.plot(
    common_steps_23,
    scores_23[1],
    alpha=0.5,
    label="Seed 3"
)

plt.plot(
    common_steps_23,
    mean_23,
    linewidth=2.5,
    label="Mean score"
)

plt.fill_between(
    common_steps_23,
    mean_23 - std_23,
    mean_23 + std_23,
    alpha=0.2,
    label="Standard deviation"
)

plt.xlabel("Environment steps")
plt.ylabel("Game score")

plt.title(
    "Optimized Separate DCPG - Seeds 2 and 3"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    BASE_DIR / "combined_seed2_seed3_mean.png",
    dpi=150
)

plt.close()


# Two-seed mean moving-average graph.

mean_ma_23 = np.convolve(
    mean_23,
    np.ones(WINDOW) / WINDOW,
    mode="valid"
)

ma_steps_23 = common_steps_23[WINDOW - 1:]

plt.figure(figsize=(10, 6))

plt.plot(
    ma_steps_23,
    mean_ma_23,
    linewidth=2,
    label="5-evaluation moving average"
)

plt.xlabel("Environment steps")
plt.ylabel("Average game score")

plt.title(
    "Optimized Separate DCPG - Seeds 2 and 3 "
    "(5-Evaluation MA)"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    BASE_DIR / "combined_seed2_seed3_moving_average_5.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# Finished
# --------------------------------------------------

print("\nAll graphs and combined CSV files generated successfully.")

print("\nGenerated files:")
print("- Individual moving averages: 3")
print("- Three-seed original mean graph")
print("- Three-seed moving average graph")
print("- Two-seed original mean graph")
print("- Two-seed moving average graph")
print("- Two combined CSV files")
