"""Play one game and report stages completed and the in-game score.

Run: python verify.py [checkpoint]   (default: checkpoints/ppo_seed2.pt)
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse

import torch

import agent
from mario_env import play_game, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", default="checkpoints/ppo_seed2.pt")
    args = parser.parse_args()
    seed_everything(0)
    policy = agent.load_policy(args.checkpoint)
    with torch.no_grad():
        result = play_game(policy, policy.actions)
    print(f"STAGES CLEARED: {result['stages_cleared']}")
    print(f"GAME SCORE: {result['game_score']}")


if __name__ == "__main__":
    main()
