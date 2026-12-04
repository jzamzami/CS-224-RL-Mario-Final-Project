import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(__file__).resolve().parent / "submission_separate_dcpg"

seeds = [2, 3, 4]
data = []

for seed in seeds:
    df = pd.read_csv(base_dir / f"seed_{seed}" / "scores.csv")
    data.append(df)

# Use seed 2's evaluation steps as the common x-axis.
steps = data[0]["environment_steps"].to_numpy()

# Interpolate scores from all three seeds onto the same x-axis.
scores = []

for df in data:
    x = df["environment_steps"].to_numpy()
    y = df["game_score"].to_numpy()

    scores.append(np.interp(steps, x, y))

scores = np.array(scores)

mean_scores = scores.mean(axis=0)
std_scores = scores.std(axis=0)

# Plot average learning curve.
plt.figure(figsize=(10, 6))

plt.plot(
    steps,
    mean_scores,
    marker="o",
    label="Mean game score (3 seeds)"
)

plt.fill_between(
    steps,
    np.maximum(mean_scores - std_scores, 0),
    mean_scores + std_scores,
    alpha=0.2,
    label="Standard deviation"
)

plt.xlabel("Environment steps")
plt.ylabel("Game score")
plt.title("Separate DCPG - Average over 3 Seeds")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    base_dir / "average_learning_curve.png",
    dpi=300
)

plt.show()

print("Average scores:")
for step, score, std in zip(steps, mean_scores, std_scores):
    print(f"{step:>9}: {score:.2f} +/- {std:.2f}")

print("\nSaved average_learning_curve.png")

