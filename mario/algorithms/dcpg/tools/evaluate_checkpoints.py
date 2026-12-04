"""Evaluate the checkpoints used in the report with the course emulator."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import load_policy
from dcpg import evaluate
from mario_env import play_game, seed_everything


MILESTONES = (50_000, 250_000, *range(500_000, 5_000_001, 500_000))
SEEDS = {"full-game": (2, 3, 4), "single-stage": (2, 3)}


class EvaluationPolicy:
    def __init__(self, policy, sampled, count_actions=False):
        self.policy = policy
        self.actions = policy.actions
        self.sampled = sampled
        self.counts = Counter() if count_actions else None

    def reset(self):
        self.policy.reset()
        if self.counts is not None:
            self.counts.clear()

    @torch.no_grad()
    def act(self, obs):
        model = self.policy.model
        actor = model.forward_actor(torch.as_tensor(obs).unsqueeze(0),
                                    torch.tensor([self.policy.prev_action]))
        dist = actor["dist"]
        action = int((dist.sample() if self.sampled else dist.probs.argmax(dim=-1)).item())
        self.policy.prev_action = action
        if self.counts is not None:
            self.counts[action] += 1
        return action


def evaluate_episode(task):
    experiment, seed, milestone, step, path, stage, mode, evaluation_seed = task
    torch.set_num_threads(1)
    policy = load_policy(path, device="cpu")
    seed_everything(evaluation_seed)
    wrapped = EvaluationPolicy(policy, mode == "sampled", count_actions=stage is not None)
    row = dict(training_seed=seed, milestone=milestone, train_step=step, checkpoint=path.name,
               mode=mode, evaluation_seed=evaluation_seed)
    if experiment == "full-game":
        return dict(row, **play_game(wrapped, wrapped.actions))
    result = evaluate(wrapped, stage, max_steps=5000)
    action, count = wrapped.counts.most_common(1)[0]
    return dict(row, **result, dominant_action="+".join(wrapped.actions[action]),
                dominant_action_fraction=count / result["steps"])


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=SEEDS)
    parser.add_argument("--runs", type=Path, help="Directory containing seed-N training runs")
    parser.add_argument("--out", type=Path, required=True, help="New directory for evaluation CSVs")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--milestones", type=int, nargs="+", choices=MILESTONES, default=MILESTONES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.out.exists():
        parser.error("--out must be a new directory")
    seeds = args.seeds or SEEDS[args.experiment]
    runs = args.runs or Path("results") / args.experiment
    stages = (None,) if args.experiment == "full-game" else ("1-1", "1-4")
    tasks = []
    for seed in seeds:
        for milestone in args.milestones:
            # Training uses eight 256-step emulators and snapshots at rollout boundaries.
            step = min(5_000_000, ((milestone + 2047) // 2048) * 2048)
            name = "final.pt" if step == 5_000_000 else f"step_{step:09d}.pt"
            checkpoint = runs / f"seed-{seed}" / name
            if not checkpoint.is_file():
                parser.error(f"Missing checkpoint {checkpoint}")
            for stage in stages:
                for mode, eval_seeds in (("greedy", (0,)), ("sampled", range(10))):
                    tasks.extend((args.experiment, seed, milestone, step, checkpoint, stage, mode, index)
                                 for index in eval_seeds)

    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = []
        for count, row in enumerate(workers.map(evaluate_episode, tasks), start=1):
            rows.append(row)
            if count % 11 == 0:
                print(f"Evaluated {count}/{len(tasks)} episodes", flush=True)
    if args.experiment == "full-game":
        for seed in seeds:
            save_rows(args.out / f"seed-{seed}" / "full_game_evaluation.csv",
                      [row for row in rows if row["training_seed"] == seed])
    else:
        save_rows(args.out / "checkpoint_evaluation.csv", rows)


if __name__ == "__main__":
    main()

