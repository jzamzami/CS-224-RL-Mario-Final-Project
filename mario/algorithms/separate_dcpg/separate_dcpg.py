from collections import deque
import copy

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data.sampler import (
    BatchSampler,
    SubsetRandomSampler,
)


def _finite_optimizer_step(
    loss,
    optimizer,
    parameters,
    max_grad_norm,
    name,
    stats=None,
):
    parameters = list(parameters)
    optimizer.zero_grad(set_to_none=True)

    if stats is not None:
        stats["attempted"] += 1

    if not torch.isfinite(loss).all():
        if stats is not None:
            stats["skipped_loss"] += 1
        print(f"Skipping {name}: non-finite loss", flush=True)
        return False

    loss.backward()

    grads = [p.grad for p in parameters if p.grad is not None]

    if not grads:
        if stats is not None:
            stats["skipped_no_grad"] += 1
        optimizer.zero_grad(set_to_none=True)
        return False

    if not all(torch.isfinite(grad).all() for grad in grads):
        if stats is not None:
            stats["skipped_grad"] += 1
        print(f"Skipping {name}: non-finite gradients", flush=True)
        optimizer.zero_grad(set_to_none=True)
        return False

    squared_norm = torch.zeros(
        (),
        dtype=torch.float64,
        device=grads[0].device,
    )

    for grad in grads:
        squared_norm += torch.sum(
            grad.detach().double().pow(2)
        )

    total_norm = torch.sqrt(squared_norm)

    if not torch.isfinite(total_norm):
        if stats is not None:
            stats["skipped_norm"] += 1
        optimizer.zero_grad(set_to_none=True)
        return False

    clip_coefficient = max_grad_norm / (total_norm + 1e-6)

    if clip_coefficient < 1.0:
        for grad in grads:
            grad.mul_(
                clip_coefficient.to(dtype=grad.dtype)
            )

    optimizer.step()

    if not all(
        torch.isfinite(parameter).all()
        for parameter in parameters
    ):
        raise FloatingPointError(
            f"{name} parameters became non-finite after optimizer step"
        )

    if stats is not None:
        stats["applied"] += 1

    return True


class Buffer:

    def __init__(self, buffer_size, device):
        self.segs = deque(maxlen=buffer_size)
        self.device = device

    def __len__(self):
        return len(self.segs)

    def insert(self, seg):
        self.segs.append(seg)

    def feed_forward_generator(
        self,
        num_mini_batch=None,
        mini_batch_size=None,
    ):

        obs = torch.cat(
            [
                seg["obs"][:-1].reshape(
                    -1, *seg["obs"].shape[2:]
                )
                for seg in self.segs
            ],
            dim=0,
        )

        prev_actions = torch.cat(
            [
                seg["prev_actions"][:-1].reshape(-1, 1)
                for seg in self.segs
            ],
            dim=0,
        )

        returns_theta = torch.cat(
            [
                seg["returns_theta"][:-1].reshape(-1, 1)
                for seg in self.segs
            ],
            dim=0,
        )

        returns_phi = torch.cat(
            [
                seg["returns_phi"][:-1].reshape(-1, 1)
                for seg in self.segs
            ],
            dim=0,
        )

        batch_size = obs.size(0)

        if mini_batch_size is None:
            assert batch_size >= num_mini_batch
            mini_batch_size = batch_size // num_mini_batch

        sampler = BatchSampler(
            SubsetRandomSampler(range(batch_size)),
            mini_batch_size,
            drop_last=True,
        )

        for indices in sampler:
            yield (
                obs[indices].to(self.device),
                prev_actions[indices].to(self.device),
                returns_theta[indices].to(self.device),
                returns_phi[indices].to(self.device),
            )


class SeparateDCPG:

    def __init__(
        self,
        actor_critic,
        separate_value_network,
        clip_param=0.2,
        ppo_epoch=4,
        num_mini_batch=4,
        entropy_coef=0.01,
        lr=2.5e-4,
        eps=1e-5,
        max_grad_norm=0.5,
        buffer_size=32,
        aux_epoch=6,
        aux_freq=32,
        aux_num_mini_batch=4,
        policy_dist_coef=1.0,
        value_dist_coef=1.0,
        device="cpu",
    ):

        self.actor_critic = actor_critic
        self.separate_value_network = separate_value_network

        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.num_mini_batch = num_mini_batch
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        self.buffer = Buffer(buffer_size, device)

        self.aux_epoch = aux_epoch
        self.aux_freq = aux_freq
        self.aux_num_mini_batch = aux_num_mini_batch

        self.policy_dist_coef = policy_dist_coef
        self.value_dist_coef = value_dist_coef

        self.num_policy_updates = 0
        self.device = device

        self.policy_optimizer = optim.Adam(
            actor_critic.parameters(),
            lr=lr,
            eps=eps,
        )

        self.aux_optimizer = optim.Adam(
            actor_critic.parameters(),
            lr=lr,
            eps=eps,
        )

        self.separate_optimizer = optim.Adam(
            separate_value_network.parameters(),
            lr=lr,
            eps=eps,
        )

    def update(self, rollouts):

        self.optimizer_stats = {
            name: {
                "attempted": 0,
                "applied": 0,
                "skipped_loss": 0,
                "skipped_grad": 0,
                "skipped_no_grad": 0,
                "skipped_norm": 0,
            }
            for name in (
                "policy",
                "separate_value",
                "auxiliary",
                "auxiliary_separate_value",
            )
        }

        seg = {
            "obs": rollouts.obs.detach().cpu(),
            "prev_actions": rollouts.prev_actions.detach().cpu(),
            "returns_theta": rollouts.returns_theta.detach().cpu(),
            "returns_phi": rollouts.returns_phi.detach().cpu(),
        }

        self.buffer.insert(seg)

        action_loss_epoch = 0
        dist_entropy_epoch = 0
        value_dist_epoch = 0
        separate_value_loss_epoch = 0
        policy_updates = 0

        old_actor_critic = copy.deepcopy(self.actor_critic)
        old_actor_critic.eval()

        # --------------------------------------------------
        # Policy phase
        # --------------------------------------------------

        for _ in range(self.ppo_epoch):

            generator = rollouts.feed_forward_generator(
                num_mini_batch=self.num_mini_batch
            )

            for sample in generator:

                (
                    obs_batch,
                    prev_actions_batch,
                    actions_batch,
                    old_action_log_probs_batch,
                    _,
                    returns_phi_batch,
                    adv_phi_batch,
                ) = sample

                actor_outputs, critic_outputs = self.actor_critic(
                    obs_batch,
                    prev_actions_batch,
                )

                dists = actor_outputs["dist"]
                values = critic_outputs["value"]

                with torch.no_grad():
                    old_values = old_actor_critic.forward_critic(
                        obs_batch,
                        prev_actions_batch,
                    )["value"]

                action_log_probs = dists.log_probs(actions_batch)

                ratio = torch.exp(
                    action_log_probs - old_action_log_probs_batch
                )

                ratio_clipped = torch.clamp(
                    ratio,
                    1.0 - self.clip_param,
                    1.0 + self.clip_param,
                )

                surr1 = ratio * adv_phi_batch
                surr2 = ratio_clipped * adv_phi_batch

                action_loss = -torch.min(surr1, surr2).mean()
                dist_entropy = dists.entropy().mean()

                value_dist = 0.5 * (
                    values - old_values
                ).pow(2).mean()

                loss = (
                    action_loss
                    - dist_entropy * self.entropy_coef
                    + value_dist * self.value_dist_coef
                )

                _finite_optimizer_step(
                    loss,
                    self.policy_optimizer,
                    self.actor_critic.parameters(),
                    self.max_grad_norm,
                    "policy-phase actor-critic",
                    self.optimizer_stats["policy"],
                )

                # Separate value network: policy optimization target.

                separate_values = (
                    self.separate_value_network.forward_critic(
                        obs_batch,
                        prev_actions_batch,
                    )["value"]
                )

                if not torch.isfinite(separate_values).all():
                    raise FloatingPointError(
                        "Non-finite policy-phase separate value predictions"
                    )

                if not torch.isfinite(returns_phi_batch).all():
                    raise FloatingPointError(
                        "Non-finite policy-phase separate value targets"
                    )

                separate_value_loss = 0.5 * (
                    separate_values.double()
                    - returns_phi_batch.double()
                ).pow(2).mean()

                _finite_optimizer_step(
                    separate_value_loss,
                    self.separate_optimizer,
                    self.separate_value_network.parameters(),
                    self.max_grad_norm,
                    "policy-phase separate value",
                    self.optimizer_stats["separate_value"],
                )

                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()
                value_dist_epoch += value_dist.item()
                separate_value_loss_epoch += separate_value_loss.item()

                policy_updates += 1

        if policy_updates == 0:
            raise RuntimeError(
                "No policy minibatches were generated."
            )

        action_loss_epoch /= policy_updates
        dist_entropy_epoch /= policy_updates
        value_dist_epoch /= policy_updates
        separate_value_loss_epoch /= policy_updates

        self.num_policy_updates += 1

        value_loss_epoch = 0
        policy_dist_epoch = 0
        separate_value_loss_aux_epoch = 0

        # --------------------------------------------------
        # Auxiliary phase
        # --------------------------------------------------

        if self.num_policy_updates % self.aux_freq == 0:

            aux_updates = 0

            old_actor_critic = copy.deepcopy(self.actor_critic)
            old_actor_critic.eval()

            for _ in range(self.aux_epoch):

                generator = self.buffer.feed_forward_generator(
                    num_mini_batch=self.aux_num_mini_batch
                )

                for sample in generator:

                    (
                        obs_batch,
                        prev_actions_batch,
                        returns_theta_batch,
                        returns_phi_batch,
                    ) = sample

                    actor_outputs, critic_outputs = self.actor_critic(
                        obs_batch,
                        prev_actions_batch,
                    )

                    dists = actor_outputs["dist"]
                    values = critic_outputs["value"]

                    with torch.no_grad():
                        old_dists = old_actor_critic.forward_actor(
                            obs_batch,
                            prev_actions_batch,
                        )["dist"]

                    if not torch.isfinite(values).all():
                        raise FloatingPointError(
                            "Non-finite auxiliary critic values"
                        )

                    if not torch.isfinite(returns_theta_batch).all():
                        raise FloatingPointError(
                            "Non-finite auxiliary original-value returns"
                        )

                    if not torch.isfinite(returns_phi_batch).all():
                        raise FloatingPointError(
                            "Non-finite auxiliary separate-value returns"
                        )

                    if not torch.isfinite(dists.logits).all():
                        raise FloatingPointError(
                            "Non-finite current policy logits"
                        )

                    if not torch.isfinite(old_dists.logits).all():
                        raise FloatingPointError(
                            "Non-finite old policy logits"
                        )

                    # Original value network objective.

                    value_loss = 0.5 * (
                        values.double()
                        - returns_theta_batch.double()
                    ).pow(2).mean()

                    if not torch.isfinite(value_loss):
                        raise FloatingPointError(
                            "Non-finite auxiliary value loss"
                        )

                    # Numerically stable policy KL regularizer.

                    old_log_probs = F.log_softmax(
                        old_dists.logits.double(),
                        dim=-1,
                    )

                    new_log_probs = F.log_softmax(
                        dists.logits.double(),
                        dim=-1,
                    )

                    old_probs = old_log_probs.exp()

                    policy_dist = (
                        old_probs
                        * (old_log_probs - new_log_probs)
                    ).sum(dim=-1).mean()

                    policy_dist = policy_dist.clamp_min(0.0)

                    if not torch.isfinite(policy_dist):
                        raise FloatingPointError(
                            "Non-finite auxiliary policy KL"
                        )

                    loss = (
                        value_loss
                        + policy_dist * self.policy_dist_coef
                    )

                    _finite_optimizer_step(
                        loss,
                        self.aux_optimizer,
                        self.actor_critic.parameters(),
                        self.max_grad_norm,
                        "auxiliary actor-critic",
                        self.optimizer_stats["auxiliary"],
                    )

                    # Separate value network objective.

                    separate_values = (
                        self.separate_value_network.forward_critic(
                            obs_batch,
                            prev_actions_batch,
                        )["value"]
                    )

                    if not torch.isfinite(separate_values).all():
                        raise FloatingPointError(
                            "Non-finite auxiliary separate value predictions"
                        )

                    separate_value_loss = 0.5 * (
                        separate_values.double()
                        - returns_phi_batch.double()
                    ).pow(2).mean()

                    if not torch.isfinite(separate_value_loss):
                        raise FloatingPointError(
                            "Non-finite auxiliary separate value loss"
                        )

                    _finite_optimizer_step(
                        separate_value_loss,
                        self.separate_optimizer,
                        self.separate_value_network.parameters(),
                        self.max_grad_norm,
                        "auxiliary separate value",
                        self.optimizer_stats["auxiliary_separate_value"],
                    )

                    value_loss_epoch += value_loss.item()
                    policy_dist_epoch += policy_dist.item()

                    separate_value_loss_aux_epoch += (
                        separate_value_loss.item()
                    )

                    aux_updates += 1

            if aux_updates == 0:
                raise RuntimeError(
                    "No auxiliary minibatches were generated."
                )

            value_loss_epoch /= aux_updates
            policy_dist_epoch /= aux_updates
            separate_value_loss_aux_epoch /= aux_updates

        return {
            "action_loss": action_loss_epoch,
            "dist_entropy": dist_entropy_epoch,
            "value_dist": value_dist_epoch,
            "separate_value_loss": separate_value_loss_epoch,
            "value_loss": value_loss_epoch,
            "policy_dist": policy_dist_epoch,
            "separate_value_loss_aux": separate_value_loss_aux_epoch,
            "optimizer_stats": self.optimizer_stats,
        }


