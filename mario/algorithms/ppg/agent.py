"""Submission interface used by verify.py: load_policy(path) returns an object with .actions, .reset() and .act(obs).

This folder's agent is PPG (see ppg.py). load_policy loads a PPG checkpoint (checkpoint key 'algo' == 'ppg') and
returns a policy that samples each action from the PPG policy distribution (greedy=False), which is how the
reported results were evaluated.
"""
from pathlib import Path

import torch

from mario_env import COURSE_MOVEMENT

ACTIONS = [list(a) for a in COURSE_MOVEMENT]


def load_policy(path, device: str = 'cpu'):
    algo = torch.load(Path(path), map_location=device, weights_only=True).get('algo')
    if algo != 'ppg':
        raise ValueError(f'{path} is not a PPG checkpoint (algo={algo!r}); this folder only loads PPG checkpoints')
    import ppg
    return ppg.load_policy(path, device=device, greedy=False)
