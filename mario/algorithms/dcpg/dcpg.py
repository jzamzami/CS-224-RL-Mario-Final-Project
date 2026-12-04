"""Delayed-Critic Policy Gradient for the CS 224 Mario environment.

Train with python dcpg.py train. Evaluate with python dcpg.py eval.
The learner follows Moon, Lee and Song (NeurIPS 2022) and their MIT-licensed
implementation at https://github.com/snu-mllab/DCPG. See LICENSE-DCPG.
"""
import argparse
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from gymnasium.wrappers.utils import RunningMeanStd
from torch import nn, optim
from torch.distributions import Categorical
import torch.nn.functional as F

from mario_env import COURSE_MOVEMENT, DEVICE, current_life, make_env, seed_everything, validate_actions

ACTIONS = [list(action) for action in COURSE_MOVEMENT]

# Initial Mario-specific hyperparameters, not claimed to reproduce Procgen results.
GAMMA = 0.999
GAE_LAMBDA = 0.95
ROLLOUT_STEPS = 256
NUM_ENVS = 8
MINI_BATCH_SIZE = 256
PPO_EPOCH = 3
AUX_EPOCH = 6
AUX_FREQ = 32
LR = 0.0005
ADAM_EPS = 1e-5
CLIP_PARAM = 0.2
ENTROPY_COEF = 0.01
VALUE_DIST_COEF = 1.0
POLICY_DIST_COEF = 1.0
MAX_GRAD_NORM = 0.5


# Mario network and checkpoints

class MarioActorCritic(nn.Module):
    def __init__(self, action_dim, input_dim=(4, 64, 84)):
        super().__init__()
        self.action_dim = action_dim
        self.input_dim = tuple(input_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(input_dim[0], 64, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_features = self.cnn(torch.zeros(1, *input_dim)).shape[1]
        self.shared = nn.Sequential(nn.Linear(n_features + action_dim, 512), nn.ReLU())
        self.actor = nn.Linear(512, action_dim)
        self.critic = nn.Linear(512, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def features(self, obs, prev_action):
        x = obs.float() / 255.0 if obs.dtype == torch.uint8 else obs.float()
        prev = F.one_hot(prev_action.long().reshape(-1), self.action_dim).to(x.dtype)
        return self.shared(torch.cat((self.cnn(x), prev), dim=1))

    def forward(self, obs, prev_action):
        features = self.features(obs, prev_action)
        return {'dist': Categorical(logits=self.actor(features))}, {'value': self.critic(features)}

    def forward_actor(self, obs, prev_action):
        return {'dist': Categorical(logits=self.actor(self.features(obs, prev_action)))}

    def forward_critic(self, obs, prev_action):
        return {'value': self.critic(self.features(obs, prev_action))}

    @torch.no_grad()
    def act(self, obs, prev_action, deterministic=False):
        device = next(self.parameters()).device
        obs = torch.as_tensor(obs, device=device).unsqueeze(0)
        prev = torch.tensor([prev_action], device=device)
        actor, critic = self(obs, prev)
        dist = actor['dist']
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(critic['value'].item())


def initial_prev_action(actions):
    """Use a no-button action at reset, or index zero if the set has none."""
    for index, buttons in enumerate(actions):
        if set(buttons).issubset({'NOOP'}):
            return index
    return 0


def _validate_dcpg_actions(actions, action_dim):
    actions = validate_actions(ACTIONS if actions is None else actions)
    if len(actions) != action_dim:
        raise ValueError(f'DCPG model expects {action_dim} actions but received {len(actions)}')
    return actions


def load_dcpg_from_ddqn(path):
    """Build a DCPG model with the course DDQN's online feature weights."""
    loaded = torch.load(Path(path), map_location='cpu', weights_only=True)
    required = {'state_dim', 'action_dim', 'actions', 'online_state_dict'}
    if not isinstance(loaded, dict) or not required.issubset(loaded):
        raise ValueError('Warm-start training requires a course DDQN checkpoint')
    input_dim = tuple(loaded['state_dim'])
    if input_dim != (4, 64, 84):
        raise ValueError(f'DDQN checkpoint has observation shape {input_dim}, expected (4, 64, 84)')

    action_dim = int(loaded['action_dim'])
    # The first dense layer has one input column for each previous action.
    actions = _validate_dcpg_actions(loaded['actions'], action_dim)
    model = MarioActorCritic(action_dim, input_dim)
    online = loaded['online_state_dict']
    model.cnn.load_state_dict({
        name.removeprefix('cnn.'): tensor
        for name, tensor in online.items() if name.startswith('cnn.')
    })
    model.shared.load_state_dict({
        name.removeprefix('head.'): tensor
        for name, tensor in online.items() if name.startswith('head.0.')
    })
    return model, actions


class DCPGPolicy:
    def __init__(self, model, actions=None):
        self.model = model
        self.actions = _validate_dcpg_actions(actions, model.action_dim)
        self.initial_prev_action = initial_prev_action(self.actions)
        self.reset()

    def reset(self):
        self.prev_action = self.initial_prev_action

    def act(self, obs):
        action, _, _ = self.model.act(obs, self.prev_action, deterministic=True)
        self.prev_action = action
        return action


def save_dcpg_policy(model, path, actions=None):
    actions = _validate_dcpg_actions(actions, model.action_dim)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'algorithm': 'dcpg', 'state_dim': model.input_dim,
                'action_dim': model.action_dim,
                'actions': actions,
                'model_state_dict': model.state_dict()}, path)


def dcpg_policy_from_checkpoint(checkpoint, device='cpu'):
    """Build the greedy policy expected by the course verifier."""
    model = MarioActorCritic(int(checkpoint['action_dim']), tuple(checkpoint['state_dim'])).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return DCPGPolicy(model, checkpoint['actions'])


# Rollout storage and generalized advantage estimation

class RunningRewardNormalizer:
    """Scale training rewards with shared statistics of per-environment discounted returns."""
    def __init__(self, num_envs, gamma):
        self.gamma = gamma
        self.discounted_returns = np.zeros(num_envs, dtype=np.float64)
        self.return_stats = RunningMeanStd()

    def normalize(self, rewards, continue_trace):
        rewards = np.asarray(rewards, dtype=np.float64)
        # Only the active environments contribute on a partial vector step.
        returns = self.discounted_returns[:len(rewards)]
        returns *= self.gamma
        returns += rewards
        self.return_stats.update(returns)
        # Include the terminal reward before clearing the completed trace.
        returns[~np.asarray(continue_trace, dtype=bool)] = 0.0
        return np.clip(rewards / np.sqrt(self.return_stats.var + 1e-8), -10.0, 10.0)


class Rollout:
    def __init__(self, steps, device, input_dim=(4, 64, 84), *, num_envs=1):
        self.device = device
        self.num_envs = num_envs
        self.obs = torch.empty((steps, *input_dim), dtype=torch.uint8)
        self.prev_actions = torch.empty(steps, dtype=torch.long)
        self.actions = torch.empty(steps, dtype=torch.long)
        self.log_probs = torch.empty(steps, 1)
        self.values = torch.empty(steps, 1)
        self.rewards = torch.empty(steps, 1)
        self.training_rewards = torch.empty(steps, 1)
        self.next_values = torch.empty(steps, 1)
        self.continue_trace = torch.empty(steps, 1)
        self.size = 0

    def add(self, obs, prev_action, action, log_prob, value, reward, next_value, continue_trace):
        self.add_batch(torch.as_tensor(obs).unsqueeze(0), [prev_action], [action],
                       [log_prob], [value], [reward], [next_value], [continue_trace])

    def add_batch(self, obs, prev_actions, actions, log_probs, values, rewards, next_values, continue_trace,
                  *, training_rewards=None):
        """Store one vector step in environment order. Only the final step may be partial."""
        end = self.size + len(actions)
        batch = slice(self.size, end)
        self.obs[batch] = obs
        self.prev_actions[batch] = torch.as_tensor(prev_actions)
        self.actions[batch] = torch.as_tensor(actions)
        self.log_probs[batch] = torch.as_tensor(log_probs).reshape(-1, 1)
        self.values[batch] = torch.as_tensor(values).reshape(-1, 1)
        self.rewards[batch] = torch.as_tensor(rewards).reshape(-1, 1)
        self.training_rewards[batch] = (self.rewards[batch] if training_rewards is None
                                        else torch.as_tensor(training_rewards).reshape(-1, 1))
        self.next_values[batch] = torch.as_tensor(next_values).reshape(-1, 1)
        self.continue_trace[batch] = torch.as_tensor(continue_trace).reshape(-1, 1)
        self.size = end

    def finish(self, gamma, gae_lambda):
        # next_value is zero at true terminals (including life loss); at truncations
        # it is the value of the last observation, but the GAE trace still stops.
        self.advantages = torch.empty((self.size, 1))
        gae = torch.zeros(self.num_envs, 1)
        for start in reversed(range(0, self.size, self.num_envs)):
            end = min(start + self.num_envs, self.size)
            batch = slice(start, end)
            active = gae[:end - start]
            delta = self.training_rewards[batch] + gamma * self.next_values[batch] - self.values[batch]
            active.copy_(delta + gamma * gae_lambda * self.continue_trace[batch] * active)
            self.advantages[batch] = active
        self.returns = self.advantages + self.values[:self.size]
        # Centering a single advantage would erase the policy gradient.
        if self.size > 1:
            self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std(unbiased=False) + 1e-8)

    def __getitem__(self, key):
        return getattr(self, key)[:self.size]

    def feed_forward_generator(self, mini_batch_size):
        for indices in torch.randperm(self.size).split(mini_batch_size):
            yield tuple(self[key][indices].to(self.device) for key in
                        ('obs', 'prev_actions', 'actions', 'log_probs', 'advantages'))


# DCPG policy and auxiliary updates

def _policy_kl(old_dist, new_dist):
    # Categorical.logits are normalized log probabilities. Keep the new policy
    # in log space so softmax underflow cannot replace a finite term with inf.
    return (old_dist.probs * (old_dist.logits - new_dist.logits)).sum(dim=-1).mean()


class Buffer:
    def __init__(self, buffer_size, device):
        self.segs = deque(maxlen=buffer_size)
        self.device = device

    def __len__(self):
        return len(self.segs)

    def insert(self, seg):
        self.segs.append(seg)

    def feed_forward_generator(self, mini_batch_size):
        # Sample individual transitions rather than Procgen process/segment pairs.
        # Only concatenate scalar indices; keep the image storage on the CPU.
        lengths = [len(seg["obs"]) for seg in self.segs]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        for indices in torch.randperm(offsets[-1]).split(mini_batch_size):
            samples = []
            for idx in indices.tolist():
                j = bisect_right(offsets, idx) - 1
                k = idx - offsets[j]
                seg = self.segs[j]
                samples.append((seg["obs"][k], seg["prev_actions"][k], seg["returns"][k]))
            yield tuple(torch.stack(items).to(self.device) for items in zip(*samples))


class DCPG:
    """
    Delayed Critic Policy Gradient (DCPG)
    """

    def __init__(
        self,
        actor_critic,
        # PPO params
        clip_param,
        ppo_epoch,
        mini_batch_size,
        entropy_coef,
        lr=None,
        eps=None,
        max_grad_norm=None,
        # Aux params
        buffer_size=None,
        aux_epoch=None,
        aux_freq=None,
        aux_mini_batch_size=None,
        policy_dist_coef=None,
        value_dist_coef=None,
        # Misc
        device=None,
        **kwargs
    ):
        # Actor-critic
        self.actor_critic = actor_critic

        # PPO params
        self.clip_param = clip_param
        self.ppo_epoch = ppo_epoch
        self.mini_batch_size = mini_batch_size
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        # Aux params
        self.buffer = Buffer(buffer_size=buffer_size, device=device)

        self.aux_epoch = aux_epoch
        self.aux_freq = aux_freq
        self.aux_mini_batch_size = aux_mini_batch_size

        self.policy_dist_coef = policy_dist_coef
        self.value_dist_coef = value_dist_coef

        self.num_policy_updates = 0

        self.prev_value_loss_epoch = 0
        self.prev_policy_dist_epoch = 0

        # Optimizers
        self.policy_optimizer = optim.Adam(actor_critic.parameters(), lr=lr, eps=eps)
        self.aux_optimizer = optim.Adam(actor_critic.parameters(), lr=lr, eps=eps)

    def update(self, rollouts):
        # Add obs and returns to buffer
        seg = {key: rollouts[key].detach().cpu().clone() for key in ["obs", "prev_actions", "returns"]}
        self.buffer.insert(seg)

        # PPO phase
        action_loss_epoch = 0
        dist_entropy_epoch = 0
        value_dist_epoch = 0

        # Clone actor-critic
        old_actor_critic = copy.deepcopy(self.actor_critic)

        num_updates = 0
        for _ in range(self.ppo_epoch):
            data_generator = rollouts.feed_forward_generator(
                mini_batch_size=self.mini_batch_size
            )

            for sample in data_generator:
                # Sample batch
                obs_batch, prev_actions, actions_batch, old_action_log_probs_batch, adv_targs = sample

                # Feed batch to actor-critic
                actor_outputs, critic_outputs = self.actor_critic(obs_batch, prev_actions)
                dists = actor_outputs["dist"]
                values = critic_outputs["value"]

                # Feed batch to old actor-critic
                with torch.no_grad():
                    old_critic_outputs = old_actor_critic.forward_critic(obs_batch, prev_actions)
                old_values = old_critic_outputs["value"]

                # Compute action loss
                action_log_probs = dists.log_prob(actions_batch).unsqueeze(-1)
                ratio = torch.exp(action_log_probs - old_action_log_probs_batch)
                ratio_clipped = torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surr1 = ratio * adv_targs
                surr2 = ratio_clipped * adv_targs
                action_loss = -torch.min(surr1, surr2).mean()
                dist_entropy = dists.entropy().mean()

                # Compute value dist
                value_dist = 0.5 * (values - old_values).pow(2).mean()

                # Update parameters  
                self.policy_optimizer.zero_grad()
                loss = (
                    action_loss
                    - dist_entropy * self.entropy_coef
                    + value_dist * self.value_dist_coef
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss in the DCPG policy phase")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), self.max_grad_norm, error_if_nonfinite=True
                )
                self.policy_optimizer.step()

                action_loss_epoch += action_loss.item()
                dist_entropy_epoch += dist_entropy.item()
                value_dist_epoch += value_dist.item()
                num_updates += 1

        action_loss_epoch /= num_updates
        dist_entropy_epoch /= num_updates
        value_dist_epoch /= num_updates

        self.num_policy_updates += 1

        # Aux phase
        if self.num_policy_updates % self.aux_freq == 0:
            value_loss_epoch = 0
            policy_dist_epoch = 0

            # Clone actor-critic
            old_actor_critic = copy.deepcopy(self.actor_critic)

            num_updates = 0
            for _ in range(self.aux_epoch):
                data_generator = self.buffer.feed_forward_generator(
                    mini_batch_size=self.aux_mini_batch_size
                )

                for sample in data_generator:
                    # Sample batch
                    obs_batch, prev_actions, returns_batch = sample

                    # Feed batch to actor-critic
                    actor_outputs, critic_outputs = self.actor_critic(obs_batch, prev_actions)
                    dists = actor_outputs["dist"]
                    values = critic_outputs["value"]

                    # Feed batch to old actor-critic
                    with torch.no_grad():
                        old_actor_outputs = old_actor_critic.forward_actor(obs_batch, prev_actions)
                    old_dists = old_actor_outputs["dist"]

                    # Compute value loss
                    value_loss = 0.5 * (values - returns_batch).pow(2).mean()

                    # Compute policy dist
                    policy_dist = _policy_kl(old_dists, dists)

                    # Update parameters
                    self.aux_optimizer.zero_grad()
                    loss = value_loss + policy_dist * self.policy_dist_coef
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite loss in the DCPG auxiliary phase")
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.actor_critic.parameters(), self.max_grad_norm, error_if_nonfinite=True
                    )
                    self.aux_optimizer.step()

                    value_loss_epoch += value_loss.item()
                    policy_dist_epoch += policy_dist.item()
                    num_updates += 1

            value_loss_epoch /= num_updates
            policy_dist_epoch /= num_updates

            self.prev_value_loss_epoch = value_loss_epoch
            self.prev_policy_dist_epoch = policy_dist_epoch
        else:
            value_loss_epoch = self.prev_value_loss_epoch
            policy_dist_epoch = self.prev_policy_dist_epoch

        train_statistics = {
            "aux_ran": self.num_policy_updates % self.aux_freq == 0,
            "action_loss": action_loss_epoch,
            "dist_entropy": dist_entropy_epoch,
            "value_loss": value_loss_epoch,
            "policy_dist": policy_dist_epoch,
            "value_dist": value_dist_epoch,
        }

        return train_statistics


# Mario environment collection and training

class MarioTrajectory:
    """Own one emulator, its previous action, and its episode RNG."""
    def __init__(self, stages, actions, one_stage, seed):
        self.stages = stages
        self.actions = actions
        self.initial_prev_action = initial_prev_action(self.actions)
        self.one_stage = one_stage
        self.rng = np.random.default_rng(seed)
        self.env = None
        self.stage = None

    def reset(self):
        stage = str(self.rng.choice(self.stages))
        if self.env is None or stage != self.stage:
            self.close()
            self.env = make_env(start=stage, one_stage=self.one_stage, actions=self.actions)
            self.stage = stage
        obs, _ = self.env.reset(seed=int(self.rng.integers(2**32)))
        self.obs = np.asarray(obs).copy()
        self.prev_action = self.initial_prev_action

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def step(self, action):
        life_before = current_life(self.env)
        obs, reward, terminated, truncated, _ = self.env.step(action)
        life_after = current_life(self.env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        terminal = terminated or life_lost
        next_obs = np.asarray(obs).copy()
        if terminated or truncated:
            self.reset()
        else:
            self.obs, self.prev_action = next_obs, action
        return next_obs, reward, terminal, truncated


class MarioCollector:
    """Step independent emulators concurrently and batch their model inference."""
    def __init__(self, stages, actions, one_stage=True, *, num_envs=1, seed=None):
        if num_envs < 1:
            raise ValueError('number of environments must be positive')
        self.trajectories = []
        self.workers = ThreadPoolExecutor(max_workers=num_envs) if num_envs > 1 else None
        actions = ACTIONS if actions is None else actions
        try:
            for env_seed in np.random.SeedSequence(seed).spawn(num_envs):
                trajectory = MarioTrajectory(stages, actions, one_stage, env_seed)
                self.trajectories.append(trajectory)
                trajectory.reset()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.workers is not None:
            self.workers.shutdown(wait=True)
        for trajectory in self.trajectories:
            trajectory.close()

    @torch.no_grad()
    def collect(self, model, steps, device, gamma=GAMMA, gae_lambda=GAE_LAMBDA, *, reward_normalizer=None):
        num_envs = len(self.trajectories)
        rollout = Rollout(steps, device, num_envs=num_envs)
        step_envs = self.workers.map if self.workers is not None else map
        for start in range(0, steps, num_envs):
            # A final partial vector step preserves the exact training budget.
            active = self.trajectories[:steps - start]
            observations = torch.from_numpy(np.stack([env.obs for env in active]))
            prev_actions = torch.tensor([env.prev_action for env in active])
            actor, critic = model(observations.to(device), prev_actions.to(device))
            dist = actor['dist']
            sampled = dist.sample()
            actions = sampled.cpu()
            next_obs, rewards, terminals, truncations = zip(
                *step_envs(MarioTrajectory.step, active, actions.tolist())
            )
            bootstrap = torch.tensor([not terminal for terminal in terminals])
            next_values = torch.zeros(len(active), 1)
            if bootstrap.any():
                # Use the pre-reset observation for time-limit truncations.
                x = torch.from_numpy(np.stack([obs for obs, terminal in zip(next_obs, terminals)
                                               if not terminal])).to(device)
                a = actions[bootstrap].to(device)
                next_values[bootstrap] = model.forward_critic(x, a)['value'].cpu()
            continue_trace = [not (terminal or truncated) for terminal, truncated in zip(terminals, truncations)]
            training_rewards = None if reward_normalizer is None else reward_normalizer.normalize(rewards, continue_trace)
            rollout.add_batch(observations, prev_actions, actions, dist.log_prob(sampled).cpu(),
                              critic['value'].cpu(), rewards, next_values, continue_trace,
                              training_rewards=training_rewards)
        rollout.finish(gamma, gae_lambda)
        return rollout


def train(args):
    num_envs = getattr(args, 'num_envs', NUM_ENVS)
    if min(args.steps, args.rollout_steps, args.aux_freq, args.snapshot_every, num_envs) < 1:
        raise ValueError('step counts, auxiliary frequency, snapshot interval and number of environments must be positive')
    batch_size = getattr(args, 'mini_batch_size', MINI_BATCH_SIZE)
    ppo_epochs = getattr(args, 'ppo_epochs', PPO_EPOCH)
    aux_epochs = getattr(args, 'aux_epochs', AUX_EPOCH)
    gamma = getattr(args, 'gamma', GAMMA)
    gae_lambda = getattr(args, 'gae_lambda', GAE_LAMBDA)
    if min(batch_size, ppo_epochs, aux_epochs) < 1:
        raise ValueError('minibatch size and epoch counts must be positive')
    if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError('gamma and GAE lambda must be between zero and one')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Output directory {out} is occupied. Choose a new or empty --out directory.')

    seed_everything(args.seed)
    device = args.device
    pretrained_ddqn = getattr(args, 'pretrained_ddqn', None)
    if pretrained_ddqn is None:
        actions = ACTIONS
        model = MarioActorCritic(len(actions))
    else:
        model, actions = load_dcpg_from_ddqn(pretrained_ddqn)
        print(f'Initialized DCPG features from {Path(pretrained_ddqn).resolve()} with {len(actions)} actions', flush=True)
    model.to(device)
    algorithm = DCPG(
        model, clip_param=getattr(args, 'clip_param', CLIP_PARAM), ppo_epoch=ppo_epochs,
        mini_batch_size=batch_size, entropy_coef=getattr(args, 'entropy_coef', ENTROPY_COEF),
        lr=getattr(args, 'lr', LR), eps=getattr(args, 'adam_eps', ADAM_EPS),
        max_grad_norm=getattr(args, 'max_grad_norm', MAX_GRAD_NORM),
        buffer_size=args.aux_freq, aux_epoch=aux_epochs, aux_freq=args.aux_freq,
        aux_mini_batch_size=batch_size, policy_dist_coef=getattr(args, 'policy_dist_coef', POLICY_DIST_COEF),
        value_dist_coef=getattr(args, 'value_dist_coef', VALUE_DIST_COEF), device=device,
    )
    reward_normalizer = RunningRewardNormalizer(num_envs, gamma) if getattr(args, 'normalize_reward', True) else None
    collector = MarioCollector(args.stages, actions, one_stage=not args.full_game,
                               num_envs=num_envs, seed=args.seed)
    transitions_per_rollout = args.rollout_steps * num_envs
    total_steps = 0
    next_snapshot = args.snapshot_every
    try:
        with (out / 'training.csv').open('x', newline='') as f:
            writer = None
            while total_steps < args.steps:
                steps = min(transitions_per_rollout, args.steps - total_steps)
                rollout = collector.collect(model, steps, device, gamma, gae_lambda,
                                            reward_normalizer=reward_normalizer)
                metrics = algorithm.update(rollout)
                total_steps += steps
                row = {'step': total_steps, 'mean_reward': rollout['rewards'].mean().item(), **metrics}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                if algorithm.num_policy_updates % args.aux_freq == 0 or total_steps == args.steps:
                    print(f"[step {total_steps:>8}] reward={row['mean_reward']:.3f} "
                          f"value_loss={metrics['value_loss']:.3f} aux={metrics['aux_ran']}", flush=True)
                if total_steps >= next_snapshot:
                    save_dcpg_policy(model, out / f'step_{total_steps:09d}.pt', actions)
                    while next_snapshot <= total_steps:
                        next_snapshot += args.snapshot_every
    finally:
        collector.close()
    save_dcpg_policy(model, out / 'final.pt', actions)
    print('Saved', (out / 'final.pt').resolve())


# Stage evaluation and command-line entry points

def evaluate(policy, stage, max_steps):
    from mario_env import StageTracker

    env = make_env(start=stage, one_stage=True, actions=policy.actions, shaped=False)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker = StageTracker(info)
        furthest = tracker.max_x
        for step in range(1, max_steps + 1):
            obs, _, terminated, truncated, info = env.step(policy.act(np.asarray(obs)))
            tracker.update(info)
            furthest = max(furthest, tracker.max_x)
            if tracker.cleared or terminated or truncated:
                break
        return dict(stage=stage, max_x=furthest, completed=bool(tracker.cleared), steps=step)
    finally:
        env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train or evaluate Mario DCPG')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('train', help='Train a DCPG policy',
                            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--steps', type=int, default=1_000_000)
    p.add_argument('--num-envs', type=int, default=NUM_ENVS, help='Parallel Mario environments')
    p.add_argument('--rollout-steps', type=int, default=ROLLOUT_STEPS, help='Transitions per environment per policy update')
    p.add_argument('--aux-freq', type=int, default=AUX_FREQ, help='Rollouts between auxiliary phases')
    p.add_argument('--gamma', type=float, default=GAMMA, help='Reward discount')
    p.add_argument('--normalize-reward', action=argparse.BooleanOptionalAction, default=True,
                   help='Scale training rewards by the running discounted-return standard deviation')
    p.add_argument('--gae-lambda', type=float, default=GAE_LAMBDA, help='GAE trace decay')
    p.add_argument('--mini-batch-size', type=int, default=MINI_BATCH_SIZE, help='Minibatch size in both phases')
    p.add_argument('--ppo-epochs', type=int, default=PPO_EPOCH, help='Epochs per policy phase')
    p.add_argument('--aux-epochs', type=int, default=AUX_EPOCH, help='Epochs per auxiliary phase')
    p.add_argument('--lr', type=float, default=LR, help='Adam learning rate in both phases')
    p.add_argument('--adam-eps', type=float, default=ADAM_EPS, help='Adam epsilon in both phases')
    p.add_argument('--clip-param', type=float, default=CLIP_PARAM, help='PPO ratio clipping width')
    p.add_argument('--entropy-coef', type=float, default=ENTROPY_COEF, help='Policy entropy coefficient')
    p.add_argument('--value-dist-coef', type=float, default=VALUE_DIST_COEF, help='Policy-phase value regularizer')
    p.add_argument('--policy-dist-coef', type=float, default=POLICY_DIST_COEF, help='Auxiliary-phase policy KL coefficient')
    p.add_argument('--max-grad-norm', type=float, default=MAX_GRAD_NORM, help='Gradient clipping norm')
    p.add_argument('--seed', type=int, default=2)
    p.add_argument('--pretrained-ddqn', type=Path, help='Course DDQN checkpoint for the CNN and shared feature layer')
    p.add_argument('--stages', nargs='+', default=['1-1'])
    p.add_argument('--full-game', action='store_true', help='Continue beyond the starting stage')
    p.add_argument('--snapshot-every', type=int, default=50_000)
    p.add_argument('--out', default='runs/dcpg', help='New or empty run directory')
    p.add_argument('--device', default=DEVICE)

    evaluation = commands.add_parser('eval', help='Evaluate a checkpoint on selected stages')
    evaluation.add_argument('checkpoint', type=Path)
    evaluation.add_argument('--stages', nargs='+', required=True)
    evaluation.add_argument('--max-steps', type=int, default=5000)
    evaluation.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == 'eval' and args.max_steps <= 0:
        evaluation.error('--max-steps must be positive')
    return args


def main():
    args = parse_args()
    if args.command == 'train':
        train(args)
        return

    seed_everything(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('algorithm') == 'dcpg':
        policy = dcpg_policy_from_checkpoint(checkpoint)
    else:
        from agent import load_policy
        policy = load_policy(args.checkpoint)
    for stage in args.stages:
        print(json.dumps(evaluate(policy, stage, args.max_steps)))


if __name__ == '__main__':
    main()
