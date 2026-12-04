"""verify.py's game, plus the total distance Mario travelled.

play_game_with_distance() is the course's play_game/run_game (mario_env.py) line for line: same environment
(unshaped, skip_animations), same loop, same StageTracker. It only adds a passive counter, so the agent's actions,
stages cleared and game score are exactly what verify.py reports.

Distance = sum over the stages played of the furthest x reached in each stage (pixels). A cleared stage counts
its furthest x (close to the flag), so 1-1 cleared + 1500 px into 1-2 is about 3,200 + 1,500.

Run on a checkpoint (like verify.py, on the CPU):  python dcpg_eval.py runs_playon/ppo_s0/best.pt
"""
import json
import os
import sys

import numpy as np


class DistanceCounter:
    """Total distance over stages, computed from a StageTracker before/after each update."""

    def __init__(self):
        self.done_x = 0

    def update(self, tracker, info):
        prev_stage, prev_max = tracker.stage, tracker.max_x
        tracker.update(info)
        if tracker.stage != prev_stage:          # a new stage started: bank the previous stage's furthest x
            self.done_x += prev_max

    def total(self, tracker):
        return int(self.done_x + tracker.max_x)


def run_game_with_distance(env, policy, actions):
    from mario_env import StageTracker
    obs, info = env.reset()
    policy.reset()
    tracker, steps, done, dist = StageTracker(info), 0, False, DistanceCounter()
    while not done and not tracker.finished:
        action = int(policy.act(np.asarray(obs)))
        if not 0 <= action < len(actions):
            raise ValueError(f'action {action} is not in [0, {len(actions)})')
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        dist.update(tracker, info)
        steps += 1
    return {'stages_cleared': tracker.cleared, 'game_score': int(info['score']),
            'last_stage': tracker.stage_name(), 'max_x': tracker.max_x, 'steps': steps,
            'distance': dist.total(tracker)}


def play_game_with_distance(policy, actions, *, skip_animations=True):
    from mario_env import make_env, validate_actions
    actions = validate_actions(actions)
    env = make_env(actions=actions, shaped=False, skip_animations=skip_animations)
    try:
        return run_game_with_distance(env, policy, actions)
    finally:
        env.close()


def main():
    """Same steps as verify.py (CPU, seed 0, agent.load_policy); prints the result as JSON."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import torch
    import agent
    from mario_env import seed_everything
    seed_everything(0)
    policy = agent.load_policy(sys.argv[1])
    with torch.no_grad():
        res = play_game_with_distance(policy, policy.actions)
    print(json.dumps(res))


if __name__ == '__main__':
    main()
