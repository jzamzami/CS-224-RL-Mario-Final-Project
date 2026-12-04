"""Submission interface used by verify.py: load_policy(path) returns an object with .actions, .reset(), .act(obs).

This is the course agent.py (professor's code, unchanged below) with one addition: load_policy() also loads the
PPO / DDCPG (shared) / DDCPG (separate) checkpoints written by dcpg_train.py (needs dcpg_model.py).
Course DDQN checkpoints such as pretrained.pt load exactly as before, and the names the course code imports
(ACTIONS, GreedyPolicy, save_policy, load_agent) are all here, so this file replaces the course agent.py.
"""
from pathlib import Path

import torch

from mario_env import COURSE_MOVEMENT, validate_actions

ACTIONS = [list(a) for a in COURSE_MOVEMENT]


# ---------------------------------------------------------------- course code (Double-DQN), unchanged
class GreedyPolicy:
    def __init__(self, agent, actions=None):
        self.agent = agent
        self.actions = validate_actions(ACTIONS if actions is None else actions)
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    def act(self, obs):
        self.prev_action = self.agent.select_action(obs, self.prev_action, step=0, exploit_only=True)
        return self.prev_action


def save_policy(agent, path, actions=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dim': tuple(agent.state_dim), 'action_dim': int(agent.action_dim),
                'actions': validate_actions(ACTIONS if actions is None else actions),
                'agent_cfg': vars(agent.cfg), 'online_state_dict': agent.net.online.state_dict()}, path)


def load_agent(path, cfg=None, device: str = 'cpu'):
    """Rebuild the agent from a checkpoint (for example pretrained.pt); cfg replaces the saved training settings."""
    from ddqn import AgentConfig, DDQNAgent
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = cfg or AgentConfig(**dict(loaded['agent_cfg'], device=device))
    agent = DDQNAgent(tuple(loaded['state_dim']), int(loaded['action_dim']), cfg)
    agent.net.online.load_state_dict(loaded['online_state_dict'])
    agent.sync_target()
    return agent, validate_actions(loaded['actions'])


# ---------------------------------------------------------------- loads both formats
def load_policy(path, device: str = 'cpu'):
    blob = torch.load(Path(path), map_location=device, weights_only=True)
    if blob.get('format') == 'dcpg-v1':                  # PPO / DDCPG checkpoint from dcpg_train.py
        from dcpg_model import Policy, build_model
        model = build_model(blob['cfg']).to(device)
        model.load_state_dict(blob['state_dict'])
        model.eval()
        return Policy(model, validate_actions(blob['actions']), greedy=True, device=device)
    agent, actions = load_agent(path, device=device)     # course Double-DQN checkpoint (original behaviour)
    agent.net.eval()
    return GreedyPolicy(agent, actions)
