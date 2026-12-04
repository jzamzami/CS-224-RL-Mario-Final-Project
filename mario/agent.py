"""Policy/checkpoint helpers for Separate DCPG."""
from pathlib import Path
import torch

from mario.ddqn import AgentConfig, DDQNAgent
from mario.mario_env import COURSE_MOVEMENT, validate_actions
from mario.algorithms.models import PPOModel, SeparateValueNetwork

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


class SeparateDCPGPolicy:
    def __init__(self, actor_critic, actions):
        self.actor_critic = actor_critic
        self.actions = validate_actions(actions)
        self.prev_action = 0
        self.actor_critic.eval()

    def reset(self):
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs):
        device = next(self.actor_critic.parameters()).device
        obs = torch.as_tensor(obs, dtype=torch.uint8, device=device).unsqueeze(0)
        prev_action = torch.tensor([self.prev_action], dtype=torch.long, device=device)
        action = self.actor_critic.forward_actor(obs, prev_action)["dist"].mode()
        self.prev_action = int(action.item())
        return self.prev_action


def save_policy(agent: DDQNAgent, path, actions=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    actions = validate_actions(ACTIONS if actions is None else actions)
    torch.save({"state_dim": tuple(agent.state_dim), "action_dim": int(agent.action_dim),
                "actions": actions, "agent_cfg": vars(agent.cfg),
                "online_state_dict": agent.net.online.state_dict()}, path)


def save_separate_policy(actor_critic, separate_value_network, path, actions=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    actions = validate_actions(ACTIONS if actions is None else actions)
    torch.save({
        "algorithm": "separate_dcpg",
        "obs_shape": (4, 64, 84),
        "num_actions": len(actions),
        "actions": actions,
        "actor_critic_state_dict": actor_critic.state_dict(),
        "separate_value_state_dict": separate_value_network.state_dict(),
    }, path)


def load_agent(path, cfg: AgentConfig | None = None, device: str = "cpu"):
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = cfg or AgentConfig(**dict(loaded["agent_cfg"], device=device))
    agent = DDQNAgent(tuple(loaded["state_dim"]), int(loaded["action_dim"]), cfg)
    agent.net.online.load_state_dict(loaded["online_state_dict"])
    agent.sync_target()
    return agent, validate_actions(loaded["actions"])


def load_policy(path, device="cpu"):
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    if loaded.get("algorithm") == "separate_dcpg":
        actions = validate_actions(loaded["actions"])
        actor_critic = PPOModel(loaded["obs_shape"], len(actions)).to(device)
        separate_value_network = SeparateValueNetwork(loaded["obs_shape"], len(actions)).to(device)
        actor_critic.load_state_dict(loaded["actor_critic_state_dict"])
        separate_value_network.load_state_dict(loaded["separate_value_state_dict"])
        return SeparateDCPGPolicy(actor_critic, actions)
    agent, actions = load_agent(path, device=device)
    agent.net.eval()
    return GreedyPolicy(agent, actions)