import torch
from torch import Tensor
import torch.nn as nn

from .utils import init


class FixedCategorical(torch.distributions.Categorical):

    def sample(self):
        return super().sample().unsqueeze(-1)

    def log_probs(self, actions: Tensor) -> Tensor:
        log_probs = super().log_prob(actions.squeeze(-1))
        return log_probs.view(actions.size(0), -1).sum(-1).unsqueeze(-1)

    def mode(self) -> Tensor:
        return self.probs.argmax(dim=-1, keepdim=True)


class Categorical(nn.Module):

    def __init__(self, feature_dim: int, num_actions: int):
        super().__init__()

        self.linear = init(
            nn.Linear(feature_dim, num_actions),
            nn.init.orthogonal_,
            lambda x: nn.init.constant_(x, 0),
            gain=0.01,
        )

    def forward(self, x: Tensor) -> FixedCategorical:
        return FixedCategorical(logits=self.linear(x))