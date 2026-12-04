from typing import Iterator, Sequence

import torch
from torch.utils.data.sampler import (
    BatchSampler,
    SubsetRandomSampler,
)


class SeparateRolloutStorage:

    def __init__(
        self,
        num_steps: int,
        num_processes: int,
        obs_shape: Sequence[int],
        device,
    ):

        self.device = torch.device(device)

        self.obs = torch.zeros(
            num_steps + 1,
            num_processes,
            *obs_shape,
            dtype=torch.uint8,
            device=device,
        )

        self.prev_actions = torch.zeros(
            num_steps + 1,
            num_processes,
            1,
            dtype=torch.long,
            device=device,
        )

        self.actions = torch.zeros(
            num_steps,
            num_processes,
            1,
            dtype=torch.long,
            device=device,
        )

        self.action_log_probs = torch.zeros(
            num_steps,
            num_processes,
            1,
            device=device,
        )

        self.rewards = torch.zeros(
            num_steps,
            num_processes,
            1,
            device=device,
        )

        self.value_preds_theta = torch.zeros(
            num_steps + 1,
            num_processes,
            1,
            device=device,
        )

        self.value_preds_phi = torch.zeros(
            num_steps + 1,
            num_processes,
            1,
            device=device,
        )

        self.returns_theta = torch.zeros_like(
            self.value_preds_theta
        )

        self.returns_phi = torch.zeros_like(
            self.value_preds_phi
        )

        self.masks = torch.ones(
            num_steps + 1,
            num_processes,
            1,
            device=device,
        )

        self.num_steps = num_steps
        self.step = 0

        self.advantages_phi = None

    def __getitem__(self, key):
        return getattr(self, key)

    def insert(
        self,
        obs,
        actions,
        action_log_probs,
        rewards,
        value_preds_theta,
        value_preds_phi,
        masks,
    ):

        self.obs[self.step + 1].copy_(obs)
        self.prev_actions[self.step + 1].copy_(actions)

        self.actions[self.step].copy_(actions)
        self.action_log_probs[self.step].copy_(
            action_log_probs
        )

        self.rewards[self.step].copy_(rewards)

        self.value_preds_theta[self.step].copy_(
            value_preds_theta
        )

        self.value_preds_phi[self.step].copy_(
            value_preds_phi
        )

        self.masks[self.step + 1].copy_(masks)

        self.step = (self.step + 1) % self.num_steps

    def after_update(self):

        self.obs[0].copy_(self.obs[-1])
        self.prev_actions[0].copy_(self.prev_actions[-1])
        self.masks[0].copy_(self.masks[-1])

    def compute_returns(
        self,
        next_value_theta,
        next_value_phi,
        gamma,
        gae_lambda,
    ):

        self.value_preds_theta[-1] = next_value_theta
        self.value_preds_phi[-1] = next_value_phi

        gae_theta = torch.zeros_like(next_value_theta)
        gae_phi = torch.zeros_like(next_value_phi)

        for step in reversed(range(self.num_steps)):

            mask = self.masks[step + 1]

            delta_theta = (
                self.rewards[step]
                + gamma * self.value_preds_theta[step + 1] * mask
                - self.value_preds_theta[step]
            )

            delta_phi = (
                self.rewards[step]
                + gamma * self.value_preds_phi[step + 1] * mask
                - self.value_preds_phi[step]
            )

            gae_theta = (
                delta_theta
                + gamma * gae_lambda * mask * gae_theta
            )

            gae_phi = (
                delta_phi
                + gamma * gae_lambda * mask * gae_phi
            )

            self.returns_theta[step] = (
                gae_theta + self.value_preds_theta[step]
            )

            self.returns_phi[step] = (
                gae_phi + self.value_preds_phi[step]
            )

    def compute_advantages(self):

        self.advantages_phi = (
            self.returns_phi[:-1]
            - self.value_preds_phi[:-1]
        )

        self.advantages_phi = (
            self.advantages_phi
            - self.advantages_phi.mean()
        ) / (self.advantages_phi.std() + 1e-5)

    def feed_forward_generator(
        self,
        num_mini_batch=None,
        mini_batch_size=None,
    ):

        batch_size = self.num_steps * self.obs.size(1)

        if mini_batch_size is None:
            assert batch_size >= num_mini_batch
            mini_batch_size = batch_size // num_mini_batch

        sampler = BatchSampler(
            SubsetRandomSampler(range(batch_size)),
            mini_batch_size,
            drop_last=True,
        )

        for indices in sampler:

            obs_batch = self.obs[:-1].reshape(
                -1, *self.obs.shape[2:]
            )[indices]

            prev_actions_batch = self.prev_actions[:-1].reshape(
                -1, 1
            )[indices]

            actions_batch = self.actions.reshape(
                -1, 1
            )[indices]

            old_action_log_probs_batch = (
                self.action_log_probs.reshape(-1, 1)[indices]
            )

            returns_theta_batch = (
                self.returns_theta[:-1].reshape(-1, 1)[indices]
            )

            returns_phi_batch = (
                self.returns_phi[:-1].reshape(-1, 1)[indices]
            )

            adv_phi_batch = (
                self.advantages_phi.reshape(-1, 1)[indices]
            )

            yield (
                obs_batch,
                prev_actions_batch,
                actions_batch,
                old_action_log_probs_batch,
                returns_theta_batch,
                returns_phi_batch,
                adv_phi_batch,
            )