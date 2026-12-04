"""Submission interface used by verify.py: load_policy(path) returns an object with
.actions, .reset() and .act(obs).

Loads both checkpoint formats:
  * PPO / DCPG / DDCPG / DCPG+FI checkpoints written by dcpg_train.py   (needs dcpg_model.py)
  * the course Double-DQN checkpoints, e.g. pretrained.pt                 (needs ddqn.py)
Submit this file, your checkpoint, and dcpg_model.py.
"""
from pathlib import Path

import torch

try:  # keep the course train.py (DDQN) working: it imports these names from agent.py
    from agent_ddqn import ACTIONS, GreedyPolicy, load_agent, save_policy  # noqa: F401
except ImportError:  # submission without ddqn.py
    pass


def load_policy(path, device: str = 'cpu'):
    blob = torch.load(Path(path), map_location=device, weights_only=True)
    if blob.get('format') == 'dcpg-v1':
        from dcpg_model import Policy, build_model
        from mario_env import validate_actions
        model = build_model(blob['cfg']).to(device)
        model.load_state_dict(blob['state_dict'])
        model.eval()
        return Policy(model, validate_actions(blob['actions']), greedy=True, device=device)
    # Course Double-DQN checkpoint (original behaviour).
    from agent_ddqn import load_policy as load_ddqn_policy
    return load_ddqn_policy(path, device=device)
