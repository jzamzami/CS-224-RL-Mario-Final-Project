# from typing import Sequence

# import torch
# from torch import Tensor
# import torch.nn as nn
# import torch.nn.functional as F

# from .distributions import Categorical
# from .utils import init


# def init_linear(module, gain=1.0):
#     return init(
#         module,
#         nn.init.orthogonal_,
#         lambda x: nn.init.constant_(x, 0),
#         gain=gain,
#     )


# class MarioEncoder(nn.Module):

#     def __init__(self, obs_shape: Sequence[int], feature_dim=512):
#         super().__init__()

#         channels, height, width = obs_shape

#         self.cnn = nn.Sequential(
#             nn.Conv2d(channels, 32, kernel_size=8, stride=4),
#             nn.ReLU(),
#             nn.Conv2d(32, 64, kernel_size=4, stride=2),
#             nn.ReLU(),
#             nn.Conv2d(64, 64, kernel_size=3, stride=1),
#             nn.ReLU(),
#             nn.Flatten(),
#         )

#         with torch.no_grad():
#             n_features = self.cnn(
#                 torch.zeros(1, *obs_shape)
#             ).shape[1]

#         self.fc = nn.Sequential(
#             init_linear(nn.Linear(n_features, feature_dim)),
#             nn.ReLU(),
#         )

#         self.feature_dim = feature_dim

#     def forward(self, obs: Tensor) -> Tensor:

#         if obs.dtype == torch.uint8:
#             obs = obs.float() / 255.0
#         else:
#             obs = obs.float()

#         return self.fc(self.cnn(obs))


# class PPOModel(nn.Module):

#     def __init__(
#         self,
#         obs_shape: Sequence[int],
#         num_actions: int,
#         shared: bool = True,
#         feature_dim: int = 512,
#     ):
#         super().__init__()

#         self.encoder = MarioEncoder(obs_shape, feature_dim)

#         self.actor_head = Categorical(
#             feature_dim + num_actions,
#             num_actions,
#         )

#         self.critic_head = init_linear(
#             nn.Linear(feature_dim + num_actions, 1)
#         )

#         self.num_actions = num_actions

#     def get_features(self, obs, prev_actions):

#         features = self.encoder(obs)

#         prev_actions = prev_actions.long().view(-1)

#         previous_action_onehot = F.one_hot(
#             prev_actions,
#             self.num_actions,
#         ).float()

#         return torch.cat(
#             [features, previous_action_onehot],
#             dim=-1,
#         )

#     def forward_actor(self, obs, prev_actions):

#         features = self.get_features(obs, prev_actions)

#         return {
#             "dist": self.actor_head(features)
#         }

#     def forward_critic(self, obs, prev_actions):

#         features = self.get_features(obs, prev_actions)

#         return {
#             "value": self.critic_head(features)
#         }

#     def forward(self, obs, prev_actions):

#         return (
#             self.forward_actor(obs, prev_actions),
#             self.forward_critic(obs, prev_actions),
#         )

#     def act(self, obs, prev_actions, deterministic=False):

#         actor_outputs, critic_outputs = self.forward(
#             obs, prev_actions
#         )

#         dist = actor_outputs["dist"]

#         actions = (
#             dist.mode()
#             if deterministic
#             else dist.sample()
#         )

#         action_log_probs = dist.log_probs(actions)

#         values = critic_outputs["value"]

#         return actions, action_log_probs, values


# class SeparateValueNetwork(nn.Module):

#     def __init__(
#         self,
#         obs_shape: Sequence[int],
#         num_actions: int,
#         feature_dim: int = 512,
#     ):
#         super().__init__()

#         self.encoder = MarioEncoder(obs_shape, feature_dim)

#         self.value_head = init_linear(
#             nn.Linear(feature_dim + num_actions, 1)
#         )

#         self.num_actions = num_actions

#     def forward_critic(self, obs, prev_actions):

#         features = self.encoder(obs)

#         prev_actions = prev_actions.long().view(-1)

#         previous_action_onehot = F.one_hot(
#             prev_actions,
#             self.num_actions,
#         ).float()

#         features = torch.cat(
#             [features, previous_action_onehot],
#             dim=-1,
#         )

#         return {
#             "value": self.value_head(features)
#         }

from typing import Sequence

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .distributions import Categorical


def init_linear(module, gain=1.0):
    nn.init.orthogonal_(module.weight, gain=gain)
    nn.init.constant_(module.bias, 0)
    return module


class MarioEncoder(nn.Module):
    """DDQN-compatible CNN and 512-unit trunk, including previous-action input."""

    def __init__(self, obs_shape: Sequence[int], num_actions: int, feature_dim: int = 512):
        super().__init__()
        channels, height, width = obs_shape
        self.num_actions = num_actions
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_features = self.cnn(torch.zeros(1, *obs_shape)).shape[1]
        self.trunk = nn.Sequential(
            init_linear(nn.Linear(n_features + num_actions, feature_dim), gain=2 ** 0.5),
            nn.ReLU(),
        )
        self.feature_dim = feature_dim

    def forward(self, obs: Tensor, prev_actions: Tensor) -> Tensor:
        if obs.dtype == torch.uint8:
            obs = obs.float().div(255.0)
        else:
            obs = obs.float()
        features = self.cnn(obs)
        prev_actions = prev_actions.long().view(-1)
        prev_onehot = F.one_hot(prev_actions, self.num_actions).to(features.dtype)
        return self.trunk(torch.cat((features, prev_onehot), dim=-1))

    def load_ddqn_pretrained(self, state_dict):
        """Copy the DDQN convolutional layers and first FC layer; intentionally omit Q output."""
        with torch.no_grad():
            for layer_index in (0, 2, 4):
                self.cnn[layer_index].weight.copy_(state_dict[f"cnn.{layer_index}.weight"])
                self.cnn[layer_index].bias.copy_(state_dict[f"cnn.{layer_index}.bias"])
            self.trunk[0].weight.copy_(state_dict["head.0.weight"])
            self.trunk[0].bias.copy_(state_dict["head.0.bias"])


class PPOModel(nn.Module):
    def __init__(self, obs_shape: Sequence[int], num_actions: int, shared: bool = True, feature_dim: int = 512):
        super().__init__()
        self.encoder = MarioEncoder(obs_shape, num_actions, feature_dim)
        self.actor_head = Categorical(feature_dim, num_actions)
        self.critic_head = init_linear(nn.Linear(feature_dim, 1), gain=1.0)
        self.num_actions = num_actions

    def forward_actor(self, obs, prev_actions):
        return {"dist": self.actor_head(self.encoder(obs, prev_actions))}

    def forward_critic(self, obs, prev_actions):
        return {"value": self.critic_head(self.encoder(obs, prev_actions))}

    def forward(self, obs, prev_actions):
        features = self.encoder(obs, prev_actions)
        return ({"dist": self.actor_head(features)}, {"value": self.critic_head(features)})

    def act(self, obs, prev_actions, deterministic=False):
        actor_outputs, critic_outputs = self.forward(obs, prev_actions)
        dist = actor_outputs["dist"]
        actions = dist.mode() if deterministic else dist.sample()
        return actions, dist.log_probs(actions), critic_outputs["value"]


class SeparateValueNetwork(nn.Module):
    def __init__(self, obs_shape: Sequence[int], num_actions: int, feature_dim: int = 512):
        super().__init__()
        self.encoder = MarioEncoder(obs_shape, num_actions, feature_dim)
        self.value_head = init_linear(nn.Linear(feature_dim, 1), gain=1.0)
        self.num_actions = num_actions

    def forward_critic(self, obs, prev_actions):
        return {"value": self.value_head(self.encoder(obs, prev_actions))}