"""Submission interface used by verify.py: load_policy(path) returns an object with .actions, .reset() and .act(obs).

If you replace the algorithm, keep this interface.
"""
from pathlib import Path

import torch

from ddqn import AgentConfig, DDQNAgent
from mario_env import COURSE_MOVEMENT, validate_actions

ACTIONS = [list(a) for a in COURSE_MOVEMENT]


class GreedyPolicy:
    def __init__(self, agent: DDQNAgent, actions=None):
        self.agent = agent
        self.actions = validate_actions(ACTIONS if actions is None else actions)
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    def act(self, obs):
        self.prev_action = self.agent.select_action(obs, self.prev_action, step=0, exploit_only=True)
        return self.prev_action


def save_policy(agent: DDQNAgent, path, actions=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dim': tuple(agent.state_dim), 'action_dim': int(agent.action_dim),
                'actions': validate_actions(ACTIONS if actions is None else actions),
                'agent_cfg': vars(agent.cfg), 'online_state_dict': agent.net.online.state_dict()}, path)


def load_agent(path, cfg: AgentConfig | None = None, device: str = 'cpu') -> tuple[DDQNAgent, list]:
    """Rebuild the agent from a checkpoint (for example pretrained.pt); cfg replaces the saved training settings."""
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = cfg or AgentConfig(**dict(loaded['agent_cfg'], device=device))
    agent = DDQNAgent(tuple(loaded['state_dim']), int(loaded['action_dim']), cfg)
    agent.net.online.load_state_dict(loaded['online_state_dict'])
    agent.sync_target()
    return agent, validate_actions(loaded['actions'])


# Dispatch according to the checkpoint format; verify.py needs no changes.
def load_policy(path, device='cpu'):
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    if loaded.get('algorithm') == 'dcpg':
        from dcpg import dcpg_policy_from_checkpoint

        return dcpg_policy_from_checkpoint(loaded, device)
    agent, actions = load_agent(path, device=device)
    agent.net.eval()
    return GreedyPolicy(agent, actions)
