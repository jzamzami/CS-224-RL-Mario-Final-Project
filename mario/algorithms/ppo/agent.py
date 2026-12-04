"""Submission interface used by verify.py: load_policy(path) returns an object with .actions, .reset() and .act(obs).

This folder's agent is PPO (see ppo.py). load_policy loads a PPO checkpoint (checkpoint key 'algo' == 'ppo') and
returns a policy that samples each action from the PPO policy distribution (greedy=False), which is how the
reported results were evaluated.
"""
from pathlib import Path

import torch

from mario_env import COURSE_MOVEMENT

ACTIONS = [list(a) for a in COURSE_MOVEMENT]


def load_policy(path, device: str = 'cpu'):
    algo = torch.load(Path(path), map_location=device, weights_only=True).get('algo')
    if algo != 'ppo':
        raise ValueError(f'{path} is not a PPO checkpoint (algo={algo!r}); this folder only loads PPO checkpoints')
    import ppo
    return ppo.load_policy(path, device=device, greedy=False)
