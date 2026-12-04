"""PPG (Phasic Policy Gradient) for the Mario final project: the PPG baseline of the DCPG paper.

This is the script that produced the submitted checkpoints. The FINAL-RUN settings are the defaults, so
`python ppg.py --seed N` reproduces the final runs (seeds 2, 3, 4) with no other flags: Adam lr 5e-4, gamma 0.999, 8 envs, N_pi 32, 3 policy epochs, 5M env steps,
every episode starts at 1-1 (--schedule start), evals every 100k steps, DDQN CNN from pretrained.pt,
out-dir runs/ppg_s<seed>.

Cobbe et al., "Phasic Policy Gradient", ICML 2021, as used as a baseline in Moon, Lee & Song, "Rethinking Value
Function Learning for Generalization in Reinforcement Learning" (NeurIPS 2022), and as implemented in the paper's
official code (github.com/snu-mllab/DCPG: configs/ppg.yaml, dcpg/algos/ppg.py, PPGModel with shared=False).

Two SEPARATE networks (no shared encoder):
    policy network  pi_theta: CNN -> trunk -> policy head pi(a|s)  + auxiliary value head V_aux(s)
    value network   V_phi:    CNN -> trunk -> value head V(s)
Training alternates two phases:

  Policy phase (after every rollout, N_pi = 32 times):
      L = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A) - ent_coef * entropy + vf_coef * 1/2 (V - R_hat)^2
      PPO's clipped objective trains the policy network, the value loss trains the separate value network.
      (obs, R_hat) of the rollout go into buffer B.
  Auxiliary phase (after N_pi rollouts, on all of B, E_aux = 6 epochs):
      L = 1/2 (V_aux - R_hat)^2  +  1/2 (V - R_hat)^2  +  beta_clone * KL(pi_old || pi)
      The aux value head distils value knowledge into the policy network's features, the KL term keeps the policy
      unchanged while it does, and the value network gets extra training on all of B.

How this relates to the other files:
    ppo.py  = shared network, value fitted every rollout (3 epochs).
    ppg.py  = separate networks, auxiliary value head on the policy network, auxiliary phase every 32 rollouts.
    dcpg.py = shared network, value HELD BACK during the policy phase and fitted only in the auxiliary phase
              (DCPG's point: PPG's benefit comes from the delayed value training, without a second network).

TRAINING SCHEDULE (--schedule, see SCHEDULES below), 5M environment steps in each:
    start      (default): every episode starts at 1-1, for all 5M steps.
    random     (same as the project copy of ppo.py): every episode starts on a random stage from all 32.
    curriculum: the first 2M steps start every episode at 1-1, the next 3M on a random stage from all 32.
In all of them, the game plays on into the following stages until game over.

Run:
    python ppg.py --seed 2            # train with the final-run settings, checkpoints in runs/ppg_s2/
    python ppg.py --schedule random --out-dir runs/ppg_random           # random stages from step 0
    python ppg.py --schedule curriculum --out-dir runs/ppg_curriculum   # 2M on 1-1, then 3M random
    python ppg.py --selftest          # quick shape / math / tiny-training checks
    python verify.py runs/ppg_s2/final.pt

SUBMISSION: verify.py calls agent.load_policy(path), which calls load_policy(path) in this file
(interface: .actions, .reset(), .act(obs)). Only the policy network is needed to play.

ASSUMPTIONS (choices not fixed by the paper, or changed for Mario) are marked with "ASSUMPTION" below.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mario_env import (COURSE_MOVEMENT, StageTracker, current_life, make_env, play_game, seed_everything,
                       validate_actions)

ACTIONS = [list(a) for a in COURSE_MOVEMENT]
OBS_SHAPE = (4, 64, 84)


# ---------------------------------------------------------------------------
# Configuration. Shared settings are the ones of ppo.py; PPG-only settings are from the DCPG paper / configs/ppg.yaml.
# ---------------------------------------------------------------------------

@dataclass
class PPGConfig:
    # --- same as ppo.py
    num_envs: int = 8              # DCPG paper: 64. ASSUMPTION: fewer, each Mario env is a full NES emulator.
    num_steps: int = 256           # steps per env per rollout (paper: 256)
    gamma: float = 0.999           # paper: 0.999. Final runs: 0.999 (long horizon, plays on through later stages).
    gae_lambda: float = 0.95
    normalize_reward: bool = True  # divide rewards by the running std of the discounted return (paper: yes)
    lr: float = 5e-4               # paper: 5e-4. Final runs: 5e-4.
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.5
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5           # ppo.py's value weight. The official PPG code uses 1.0; with separate networks and
                                   # Adam this mostly rescales nothing (only the joint grad-norm clip sees it).
    minibatches: int = 8           # policy-phase minibatches per epoch (paper: 8)
    # --- PPG only (DCPG paper Table 4 / configs/ppg.yaml)
    policy_epochs: int = 3         # E_pi. Final runs: 3, as ppo.py (the PPG paper uses 1 and reuses the data in the aux phase).
    n_pi: int = 32                 # N_pi, rollouts (policy phases) per auxiliary phase (aux_freq = buffer_size = 32). Final runs: 32.
    aux_epochs: int = 6            # E_aux
    aux_minibatches_per_rollout: int = 16  # same meaning as in dcpg.py, see aux_phase
    clone_coef: float = 1.0        # beta_clone, weight of KL(pi_old || pi) (policy_dist_coef)
    device: str = 'cpu'


INIT = 'pretrained.pt'   # a PPG checkpoint (resume everything) or a DDQN checkpoint (copy the CNN into both networks)
ONE_STAGE = False        # False: after clearing a stage the game goes on into the next one, until game over
ALL_STAGES = [f'{w}-{s}' for w in range(1, 9) for s in range(1, 5)]
EXCLUDE_STAGES = []
TRAIN_STAGES = [s for s in ALL_STAGES if s not in EXCLUDE_STAGES]
# Stage schedule: (environment steps, start stages). Every episode starts on a random stage from the list of the
# current block and, with ONE_STAGE = False, plays on into the following stages until game over.
# A list with more stages than envs is split over the envs: env i draws from stages[i::num_envs], so with 8 envs each
# env holds 4 of the 32 stages (one emulator per stage) and all 32 are drawn equally often overall.
# The switch happens at the first rollout boundary at or after 2M steps; an episode already running finishes first,
# the new stages apply from each env's next reset.
SCHEDULES = {
    'start': [(5_000_000, ['1-1'])],
    'random': [(5_000_000, TRAIN_STAGES)],                          # same as ppo.py
    'curriculum': [(2_000_000, ['1-1']), (3_000_000, TRAIN_STAGES)],
}
STAGE_SCHEDULE = SCHEDULES['start']
TOTAL_STEPS = sum(n for n, _ in STAGE_SCHEDULE)  # 5M environment steps over all envs
SEED = 2
EVAL_EVERY = 100_000     # in-training eval every 100k env steps (final runs)
SNAPSHOT_EVERY = 250_000
OUT_DIR = None           # default: runs/ppg_s<seed>


# ---------------------------------------------------------------------------
# Networks. The CNN has exactly the layout of ddqn.py so the DDQN pretrained CNN can be copied in. As in ppo.py,
# the one-hot previous action is appended to the CNN features (A must be released to jump again in Mario).
# ---------------------------------------------------------------------------

def _init(layer: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Encoder(nn.Module):
    """CNN (ddqn.py layout) + trunk on [CNN features, one-hot previous action] -> 512 features."""

    def __init__(self, action_dim: int, obs_shape=OBS_SHAPE):
        super().__init__()
        self.action_dim = action_dim
        self.cnn = nn.Sequential(
            _init(nn.Conv2d(obs_shape[0], 64, kernel_size=8, stride=4)), nn.ReLU(),
            _init(nn.Conv2d(64, 64, kernel_size=4, stride=2)), nn.ReLU(),
            _init(nn.Conv2d(64, 64, kernel_size=2, stride=1)), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_features = self.cnn(torch.zeros(1, *obs_shape)).shape[1]
        self.trunk = nn.Sequential(_init(nn.Linear(n_features + action_dim, 512)), nn.ReLU())

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        z = self.cnn(x)
        return self.trunk(torch.cat([z, F.one_hot(prev_action, self.action_dim).to(z.dtype)], dim=1))


class PolicyNet(nn.Module):
    """pi_theta: encoder -> policy head + auxiliary value head."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.enc = Encoder(action_dim)
        self.pi = _init(nn.Linear(512, action_dim), gain=0.01)
        self.aux_v = _init(nn.Linear(512, 1), gain=1.0)

    def forward(self, x, prev_action):
        """Returns (policy logits, auxiliary value)."""
        h = self.enc(x, prev_action)
        return self.pi(h), self.aux_v(h).squeeze(1)


class ValueNet(nn.Module):
    """V_phi: its own encoder -> value head."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.enc = Encoder(action_dim)
        self.v = _init(nn.Linear(512, 1), gain=1.0)

    def forward(self, x, prev_action):
        return self.v(self.enc(x, prev_action)).squeeze(1)


class PPGNet(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.actor = PolicyNet(action_dim)
        self.critic = ValueNet(action_dim)

    def forward(self, x, prev_action):
        """Returns (policy logits, auxiliary value, value)."""
        logits, aux_v = self.actor(x, prev_action)
        return logits, aux_v, self.critic(x, prev_action)


# ---------------------------------------------------------------------------
# Vectorised Mario environments (one subprocess per env), with automatic reset and life-loss detection.
# Same as ppo.py / dcpg.py, plus a 'set_stages' command for the stage schedule.
# ---------------------------------------------------------------------------

class MultiStageEnv:
    """Starts each episode on a random stage from `stages`. One make_env per stage, built the first time it is drawn."""

    def __init__(self, stages, seed=0, **env_kwargs):
        self.stages, self.env_kwargs = list(stages), env_kwargs
        self.rng = np.random.default_rng(seed)
        self.envs, self.env, self.stage = {}, None, None

    def set_stages(self, stages):
        """New start stages, used from the next reset on (the running episode is not interrupted)."""
        self.stages = list(stages)

    def reset(self):
        self.stage = self.stages[self.rng.integers(len(self.stages))]
        if self.stage not in self.envs:
            self.envs[self.stage] = make_env(start=self.stage, **self.env_kwargs)
        self.env = self.envs[self.stage]
        obs, info = self.env.reset()
        self.tracker = StageTracker(info)   # stages cleared / last stage / max x of the running episode (for the log)
        return obs, info

    def step(self, action):
        return self.env.step(action)

    def life(self) -> int:
        return current_life(self.env)

    def close(self):
        for env in self.envs.values():
            env.close()


def _step_env(env, action):
    life_before = env.life()
    obs, reward, terminated, truncated, info = env.step(int(action))
    life_after = env.life()
    life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
    env.tracker.update(info)
    out = {k: int(info[k]) for k in ('x_pos', 'world', 'stage', 'flag_get', 'score') if k in info}
    if terminated or truncated:
        t = env.tracker
        out['episode'] = dict(score=int(info.get('score', -1)), stages_cleared=t.cleared, last_stage=t.stage_name(),
                              final_x_pos=int(info.get('x_pos', -1)), max_x=t.max_x)
        obs, _ = env.reset()
    info = out
    return np.asarray(obs), float(reward), bool(terminated), bool(truncated), bool(life_lost), info


def _worker(remote, env_kwargs):
    env = MultiStageEnv(**env_kwargs)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                remote.send(_step_env(env, data))
            elif cmd == 'reset':
                obs, _ = env.reset()
                remote.send(np.asarray(obs))
            elif cmd == 'set_stages':
                env.set_stages(data)
                remote.send(None)
            elif cmd == 'close':
                break
    finally:
        env.close()
        remote.close()


class VecMario:
    def __init__(self, num_envs: int, env_kwargs, subprocess: bool = True):
        """env_kwargs: one dict of MultiStageEnv arguments for all envs, or a list with one dict per env."""
        self.num_envs, self.subprocess = num_envs, subprocess
        kwargs = env_kwargs if isinstance(env_kwargs, list) else [env_kwargs] * num_envs
        if subprocess:
            ctx = mp.get_context('fork' if os.name == 'posix' else 'spawn')
            self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(num_envs)])
            self.procs = [ctx.Process(target=_worker, args=(wr, kw), daemon=True)
                          for wr, kw in zip(work_remotes, kwargs)]
            for p in self.procs:
                p.start()
            for wr in work_remotes:
                wr.close()
        else:
            self.envs = [MultiStageEnv(**kw) for kw in kwargs]

    def reset(self) -> np.ndarray:
        if self.subprocess:
            for r in self.remotes:
                r.send(('reset', None))
            return np.stack([r.recv() for r in self.remotes])
        return np.stack([np.asarray(e.reset()[0]) for e in self.envs])

    def set_stages(self, per_env_stages):
        if self.subprocess:
            for r, s in zip(self.remotes, per_env_stages):
                r.send(('set_stages', list(s)))
            for r in self.remotes:
                r.recv()
        else:
            for e, s in zip(self.envs, per_env_stages):
                e.set_stages(s)

    def step(self, actions):
        if self.subprocess:
            for r, a in zip(self.remotes, actions):
                r.send(('step', int(a)))
            results = [r.recv() for r in self.remotes]
        else:
            results = [_step_env(e, a) for e, a in zip(self.envs, actions)]
        obs, rew, term, trunc, life, info = zip(*results)
        return np.stack(obs), np.array(rew, np.float32), np.array(term), np.array(trunc), np.array(life), info

    def close(self):
        if self.subprocess:
            for r in self.remotes:
                try:
                    r.send(('close', None))
                except (BrokenPipeError, EOFError):
                    pass
            for p in self.procs:
                p.join(timeout=5)
        else:
            for e in self.envs:
                e.close()


def split_stages(stages, num_envs):
    """env i gets stages[i::num_envs]; with fewer stages than envs every env gets all of them."""
    stages = list(stages)
    return [stages[i::num_envs] or stages for i in range(num_envs)]


class RewardNormalizer:
    """Divides rewards by the running std of the discounted return."""

    def __init__(self, num_envs: int, gamma: float, clip: float = 10.0):
        self.ret = np.zeros(num_envs, np.float64)
        self.gamma, self.clip = gamma, clip
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + reward
        b_mean, b_var, b_count = self.ret.mean(), self.ret.var(), len(self.ret)
        delta, total = b_mean - self.mean, self.count + b_count
        self.mean += delta * b_count / total
        self.var = (self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / total) / total
        self.count = total
        self.ret[done] = 0.0
        return np.clip(reward / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


TRAIN_LOG_COLS = ['step', 'episode', 'env_id', 'score', 'return', 'stages_cleared', 'last_stage', 'final_x_pos',
                  'max_x']
EVAL_LOG_COLS = ['step', 'stages_cleared', 'last_stage', 'score', 'distance', 'game_steps']


class CSVLog:
    """Appends rows to a CSV file and flushes after every row, so a running job's log is readable."""

    def __init__(self, path, cols):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, 'w', newline='')
        self.w = csv.DictWriter(self.f, fieldnames=cols)
        self.w.writeheader()
        self.f.flush()

    def write(self, **row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


def compute_gae(rewards, values, dones, gamma, lam):
    """rewards, dones: (T, N); values: (T + 1, N). dones[t] = 1 means no bootstrap from values[t + 1]."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], np.float32)
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values[:-1]


# ---------------------------------------------------------------------------
# Buffer B: the N_pi rollouts of one auxiliary phase. Slot k is also the rollout of policy phase k.
# Kept on the CPU as uint8: 32 x 256 x 8 x 4x64x84 bytes ~ 1.4 GB (as in dcpg.py).
# ---------------------------------------------------------------------------

class PhaseBuffer:
    def __init__(self, cfg: PPGConfig, action_dim: int):
        k, t, n = cfg.n_pi, cfg.num_steps, cfg.num_envs
        self.obs = np.zeros((k, t, n, *OBS_SHAPE), np.uint8)
        self.prev = np.zeros((k, t, n), np.int64)
        self.actions = np.zeros((k, t, n), np.int64)
        self.log_probs = np.zeros((k, t, n), np.float32)
        self.values = np.zeros((k, t + 1, n), np.float32)
        self.rewards = np.zeros((k, t, n), np.float32)
        self.dones = np.zeros((k, t, n), np.float32)
        self.returns = np.zeros((k, t, n), np.float32)          # R_hat, computed once at rollout time (as the repo)
        self.advantages = np.zeros((k, t, n), np.float32)
        self.old_logits = np.zeros((k, t, n, action_dim), np.float32)  # pi_old, filled before the aux phase


# ---------------------------------------------------------------------------
# PPG agent
# ---------------------------------------------------------------------------

class PPGAgent:
    def __init__(self, action_dim: int, cfg: PPGConfig):
        self.cfg, self.action_dim = cfg, action_dim
        self.device = torch.device(cfg.device)
        self.net = PPGNet(action_dim).to(self.device)
        # As in the official code: one Adam over both networks per phase, with separate optimizer states.
        self.policy_optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.aux_optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    def _t(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    @torch.no_grad()
    def act(self, obs: np.ndarray, prev: np.ndarray):
        o, p = self._t(obs), self._t(prev, torch.int64)
        logits, _ = self.net.actor(o, p)
        value = self.net.critic(o, p)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu().numpy(), dist.log_prob(action).cpu().numpy(), value.cpu().numpy()

    @torch.no_grad()
    def value(self, obs, prev) -> np.ndarray:
        return self.net.critic(self._t(obs), self._t(prev, torch.int64)).cpu().numpy()

    def _step(self, optimizer, loss: torch.Tensor):
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        optimizer.step()

    # --- Policy phase: PPO clipped objective on the policy network + value loss on the value network
    def policy_phase(self, B: PhaseBuffer, k: int) -> dict:
        cfg = self.cfg
        T, N = cfg.num_steps, cfg.num_envs
        size = T * N
        obs = B.obs[k].reshape(size, *OBS_SHAPE)
        prev, act = B.prev[k].reshape(-1), B.actions[k].reshape(-1)
        old_logp, ret = B.log_probs[k].reshape(-1), B.returns[k].reshape(-1)
        adv = B.advantages[k].reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        mb = max(1, size // cfg.minibatches)
        stats = []
        for _ in range(cfg.policy_epochs):
            perm = np.random.permutation(size)
            for start in range(0, size, mb):
                i = perm[start:start + mb]
                o, p = self._t(obs[i]), self._t(prev[i])
                logits, _ = self.net.actor(o, p)
                v = self.net.critic(o, p)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(self._t(act[i]))
                ratio = torch.exp(logp - self._t(old_logp[i]))
                a = self._t(adv[i])
                pg_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a).mean()
                entropy = dist.entropy().mean()
                value_loss = 0.5 * (v - self._t(ret[i])).pow(2).mean()   # unclipped, as ppo.py and the repo
                loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * value_loss
                self._step(self.policy_optimizer, loss)
                with torch.no_grad():
                    approx_kl = (self._t(old_logp[i]) - logp).mean()
                    clip_frac = ((ratio - 1).abs() > cfg.clip_eps).float().mean()
                stats.append(torch.stack([pg_loss, value_loss, entropy, approx_kl, clip_frac]).detach())
        s = torch.stack(stats).mean(0).cpu().tolist()
        return dict(pg_loss=s[0], value_loss=s[1], entropy=s[2], approx_kl=s[3], clip_frac=s[4])

    # --- Auxiliary phase: aux value loss + value loss + beta_clone * KL(pi_old || pi), on all of B
    def aux_phase(self, B: PhaseBuffer) -> dict:
        cfg = self.cfg
        K, T, N = cfg.n_pi, cfg.num_steps, cfg.num_envs
        total = K * T * N
        # pi_old: the policy right before the auxiliary phase (the repo deep-copies the network; same thing).
        with torch.no_grad():
            flat_obs = B.obs.reshape(K * T, N, *OBS_SHAPE)
            flat_prev = B.prev.reshape(K * T, N)
            out = np.empty((K * T, N, self.action_dim), np.float32)
            chunk = max(1, 2048 // N)
            for s in range(0, K * T, chunk):
                o = flat_obs[s:s + chunk].reshape(-1, *OBS_SHAPE)
                p = flat_prev[s:s + chunk].reshape(-1)
                out[s:s + chunk] = self.net.actor(self._t(o), self._t(p))[0].cpu().numpy().reshape(-1, N,
                                                                                                    self.action_dim)
            B.old_logits[:] = out.reshape(K, T, N, self.action_dim)

        # ASSUMPTION: random (k, t, n) minibatches of total / (16 * K) = 128 samples, exactly like dcpg.py's auxiliary
        # phase, so PPG and DCPG differ only in the algorithm. (The official code instead takes 16 minibatches per
        # epoch, each holding whole rollouts of num_processes / 16 envs; that needs >= 16 envs.)
        mb = max(2, total // (cfg.aux_minibatches_per_rollout * K))
        stats = []
        for _ in range(cfg.aux_epochs):
            perm = np.random.permutation(total)
            for start in range(0, total, mb):
                i = perm[start:start + mb]
                k, t, n = i // (T * N), (i // N) % T, i % N
                logits, aux_v, v = self.net(self._t(B.obs[k, t, n]), self._t(B.prev[k, t, n]))
                ret = self._t(B.returns[k, t, n])
                aux_value_loss = 0.5 * (aux_v - ret).pow(2).mean()           # distil V into the policy network
                value_loss = 0.5 * (v - ret).pow(2).mean()                   # extra value-network training
                old_logp = F.log_softmax(self._t(B.old_logits[k, t, n]), dim=1)
                kl = (old_logp.exp() * (old_logp - F.log_softmax(logits, dim=1))).sum(1).mean()  # KL(pi_old || pi)
                loss = aux_value_loss + value_loss + cfg.clone_coef * kl
                self._step(self.aux_optimizer, loss)
                stats.append(torch.stack([aux_value_loss, value_loss, kl]).detach())
        s = torch.stack(stats).mean(0).cpu().tolist()
        return dict(aux_value_loss=s[0], value_loss=s[1], kl=s[2])


# ---------------------------------------------------------------------------
# Submission interface: same as agent.py (load_policy(path) -> .actions, .reset(), .act(obs))
# ---------------------------------------------------------------------------

class PPGPolicy:
    def __init__(self, actor: PolicyNet, actions, greedy: bool = False):
        self.actor, self.actions, self.greedy = actor, validate_actions(actions), greedy
        self.device = next(actor.parameters()).device
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(np.asarray(obs), device=self.device).unsqueeze(0)
        logits, _ = self.actor(x, torch.tensor([self.prev_action], device=self.device))
        if self.greedy:
            action = int(logits.argmax(1).item())
        else:
            action = int(torch.distributions.Categorical(logits=logits).sample().item())
        self.prev_action = action
        return action


def save_policy(agent: PPGAgent, path, actions, step: int | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'algo': 'ppg', 'state_dim': OBS_SHAPE, 'action_dim': agent.action_dim,
                'actions': validate_actions(actions), 'cfg': asdict(agent.cfg), 'step': step,
                'model_state_dict': agent.net.state_dict()}, path)


def load_policy(path, device: str = 'cpu', greedy: bool = False) -> PPGPolicy:
    """greedy=False (default) samples each action from the policy, as PPO-style policies are usually evaluated;
    the greedy argmax policy can get stuck repeating one action. verify.py seeds torch, so a sampled game is still
    repeatable for a given seed. greedy=True plays the most likely action."""
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    net = PPGNet(int(loaded['action_dim'])).to(device)
    net.load_state_dict(loaded['model_state_dict'])
    net.eval()
    return PPGPolicy(net.actor, loaded['actions'], greedy=greedy)


def init_from(agent: PPGAgent, path) -> list:
    """Resume a PPG checkpoint, or copy the CNN of a DDQN checkpoint (e.g. pretrained.pt) into BOTH networks.
    Returns the actions."""
    loaded = torch.load(Path(path), map_location=agent.device, weights_only=True)
    if loaded.get('algo') == 'ppg':
        agent.net.load_state_dict(loaded['model_state_dict'])
        print(f'Resumed PPG networks from {path}')
    else:
        cnn = {k[len('cnn.'):]: v for k, v in loaded['online_state_dict'].items() if k.startswith('cnn.')}
        agent.net.actor.enc.cnn.load_state_dict(cnn)
        agent.net.critic.enc.cnn.load_state_dict(cnn)
        print(f'Copied the DDQN CNN encoder from {path} into the policy and value networks; heads start from scratch')
    actions = validate_actions(loaded['actions'])
    if len(actions) != agent.action_dim:
        raise ValueError(f'checkpoint has {len(actions)} actions, the agent was built with {agent.action_dim}')
    return actions


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def stages_at(step: int, schedule):
    """Start stages of the schedule block that contains `step` (the last block after the schedule ends)."""
    edge = 0
    for n, stages in schedule:
        edge += n
        if step < edge:
            return list(stages)
    return list(schedule[-1][1])


def train(cfg: PPGConfig, total_steps: int = TOTAL_STEPS, init=INIT, schedule=STAGE_SCHEDULE, one_stage=ONE_STAGE,
          out_dir=OUT_DIR, eval_every=EVAL_EVERY, snapshot_every=SNAPSHOT_EVERY, subprocess=True, evaluate=True):
    actions = ACTIONS
    if init and Path(init).is_file():
        # Use the checkpoint's action set (it can differ from COURSE_MOVEMENT), as train.py does.
        actions = validate_actions(torch.load(Path(init), map_location='cpu', weights_only=True)['actions'])
    agent = PPGAgent(len(actions), cfg)
    if init and Path(init).is_file():
        init_from(agent, init)
    current = stages_at(0, schedule)
    env_kwargs = [dict(stages=s, seed=SEED * 1000 + i, one_stage=one_stage, actions=actions)
                  for i, s in enumerate(split_stages(current, cfg.num_envs))]
    print(f'[schedule] step 0: start stages {current}', flush=True)
    envs = VecMario(cfg.num_envs, env_kwargs, subprocess=subprocess)
    B = PhaseBuffer(cfg, len(actions))
    normalizer = RewardNormalizer(cfg.num_envs, cfg.gamma) if cfg.normalize_reward else None
    T, N = cfg.num_steps, cfg.num_envs
    n_params = [sum(p.numel() for p in m.parameters()) for m in (agent.net.actor, agent.net.critic)]
    print(f'policy network {n_params[0]:,} params, value network {n_params[1]:,} params', flush=True)

    obs = envs.reset()
    prev = np.zeros(N, np.int64)
    ep_return, ep_returns, ep_x = np.zeros(N), [], []
    train_log = CSVLog(Path(out_dir) / 'train_log.csv', TRAIN_LOG_COLS)
    eval_log = CSVLog(Path(out_dir) / 'eval_log.csv', EVAL_LOG_COLS)
    n_episodes = 0
    step, phase, t0 = 0, 0, time.time()
    next_eval, next_snap = eval_every, snapshot_every
    try:
        while step < total_steps:
            phase += 1
            # ---------------- policy phases ----------------
            for k in range(cfg.n_pi):
                wanted = stages_at(step, schedule)
                if wanted != current:
                    current = wanted
                    envs.set_stages(split_stages(current, N))
                    print(f'[schedule] step {step}: start stages {current} '
                          f'(env i draws from stages[i::{N}], from its next reset)', flush=True)
                agent.net.eval()
                for t in range(T):
                    B.obs[k, t], B.prev[k, t] = obs, prev
                    action, logp, value = agent.act(obs, prev)
                    obs, reward, term, trunc, life_lost, info = envs.step(action)
                    reset = term | trunc
                    ep_return += reward
                    for e in np.flatnonzero(reset):
                        ep = info[e]['episode']
                        n_episodes += 1
                        train_log.write(step=step + (t + 1) * N, episode=n_episodes, env_id=int(e),
                                        score=ep['score'], **{'return': round(float(ep_return[e]), 2)},
                                        stages_cleared=ep['stages_cleared'], last_stage=ep['last_stage'],
                                        final_x_pos=ep['final_x_pos'], max_x=ep['max_x'])
                        ep_returns.append(ep_return[e])
                        ep_x.append(info[e].get('x_pos', 0))
                        ep_return[e] = 0.0
                    if normalizer is not None:
                        reward = normalizer(reward, reset)
                    B.actions[k, t], B.log_probs[k, t], B.values[k, t] = action, logp, value
                    B.rewards[k, t] = reward
                    # A lost life is terminal for the value (lives are not in the observation), as in train.py.
                    # ASSUMPTION: truncation is also treated as terminal (no bootstrap), for simplicity.
                    B.dones[k, t] = (reset | life_lost).astype(np.float32)
                    prev = np.where(reset, 0, action)
                B.values[k, T] = agent.value(obs, prev)
                B.advantages[k], B.returns[k] = compute_gae(B.rewards[k], B.values[k], B.dones[k],
                                                            cfg.gamma, cfg.gae_lambda)
                agent.net.train()
                s = agent.policy_phase(B, k)
                step += T * N

                if ep_returns:
                    print(f'[step {step:>9}] phase {phase} iter {k + 1}/{cfg.n_pi} '
                          f'ep_return={np.mean(ep_returns[-20:]):8.1f} ep_max_x={np.mean(ep_x[-20:]):6.0f} '
                          f'pg={s["pg_loss"]:+.3f} vf={s["value_loss"]:.4f} ent={s["entropy"]:.3f} '
                          f'kl={s["approx_kl"]:.4f} clip={s["clip_frac"]:.3f} '
                          f'sps={step / (time.time() - t0):.0f}', flush=True)
                if evaluate and step >= next_eval:
                    next_eval += eval_every
                    agent.net.eval()
                    e = play_game(PPGPolicy(agent.net.actor, actions), actions)
                    print(f'[eval {step:>9}] stages_cleared={e["stages_cleared"]} last_stage={e["last_stage"]} '
                          f'max_x={e["max_x"]} score={e["game_score"]} game_steps={e["steps"]}', flush=True)
                    eval_log.write(step=step, stages_cleared=e['stages_cleared'], last_stage=e['last_stage'],
                                   score=e['game_score'], distance=e['max_x'], game_steps=e['steps'])
                if step >= next_snap:
                    next_snap += snapshot_every
                    save_policy(agent, Path(out_dir) / f'step_{step:09d}.pt', actions, step)
                if step >= total_steps:
                    break
            # ---------------- auxiliary phase ----------------
            if k + 1 < cfg.n_pi:
                break   # budget ran out mid-phase: B is only partly filled
            agent.net.train()
            a = agent.aux_phase(B)
            print(f'[aux {phase}] aux_V={a["aux_value_loss"]:.4f} V={a["value_loss"]:.4f} KL={a["kl"]:.5f}',
                  flush=True)
    finally:
        envs.close()
        train_log.close()
        eval_log.close()
    return agent, actions


# ---------------------------------------------------------------------------
# Self-test: python ppg.py --selftest
# ---------------------------------------------------------------------------

def selftest():
    seed_everything(0)
    A = len(ACTIONS)
    net = PPGNet(A)
    x = torch.randint(0, 256, (5, *OBS_SHAPE), dtype=torch.uint8)
    logits, aux_v, v = net(x, torch.arange(5) % A)
    assert logits.shape == (5, A) and aux_v.shape == (5,) and v.shape == (5,)
    assert not set(map(id, net.actor.parameters())) & set(map(id, net.critic.parameters())), 'networks share weights'
    print('PPGNet shapes + separate networks passed.')

    adv, ret = compute_gae(np.ones((3, 1), np.float32), np.zeros((4, 1), np.float32),
                           np.array([[0], [0], [1]], np.float32), 1.0, 1.0)
    assert np.allclose(ret[:, 0], [3, 2, 1]), ret
    print('GAE toy test passed.')

    sched = [(100, ['1-1']), (200, ALL_STAGES)]
    assert stages_at(0, sched) == ['1-1'] and stages_at(99, sched) == ['1-1']
    assert stages_at(100, sched) == ALL_STAGES and stages_at(10 ** 9, sched) == ALL_STAGES
    split = split_stages(ALL_STAGES, 8)
    assert sorted(sum(split, [])) == sorted(ALL_STAGES) and all(len(s) == 4 for s in split)
    assert split_stages(['1-1'], 8) == [['1-1']] * 8
    print('Stage schedule test passed.')

    # Tiny run: 2 envs x 16 steps, aux phase every 2 rollouts, schedule switches after 64 steps.
    cfg = PPGConfig(num_envs=2, num_steps=16, minibatches=2, n_pi=2, aux_epochs=1, device='cpu')
    agent, actions = train(cfg, total_steps=4 * 16 * 2, init=None, schedule=[(64, ['1-1']), (64, ['1-2', '1-3'])],
                           out_dir=Path('selftest_out'), snapshot_every=10 ** 9, subprocess=True, evaluate=False)
    path = Path('selftest_out') / 'ppg.pt'
    save_policy(agent, path, actions)
    policy = load_policy(path)
    policy.reset()
    a = policy.act(np.zeros(OBS_SHAPE, np.uint8))
    assert type(a) is int and 0 <= a < len(policy.actions)
    print('PPG tiny training run (2 aux phases, schedule switch) + save/load passed.')
    for log, cols in (('train_log.csv', TRAIN_LOG_COLS), ('eval_log.csv', EVAL_LOG_COLS)):
        lines = (Path('selftest_out') / log).read_text().splitlines()
        assert lines[0].split(',') == cols, lines[:1]
        print(f'{log}: header ok, {len(lines) - 1} rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--total-steps', type=int, default=TOTAL_STEPS)
    parser.add_argument('--num-envs', type=int, default=PPGConfig.num_envs)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR, help='default: runs/ppg_s<seed>')
    parser.add_argument('--schedule', choices=sorted(SCHEDULES), default='start',
                        help='start: every episode from 1-1 (default, final runs); random: random stages from step 0; '
                             'curriculum: 2M on 1-1, then 3M random')
    parser.add_argument('--policy-epochs', type=int, default=PPGConfig.policy_epochs,
                        help='E_pi, PPO epochs per rollout in the policy phase (paper: 1; final runs and ppo.py: 3)')
    parser.add_argument('--lr', type=float, default=PPGConfig.lr, help='Adam learning rate (both phases)')
    parser.add_argument('--gamma', type=float, default=PPGConfig.gamma,
                        help='discount, used by GAE and by the reward normalizer')
    parser.add_argument('--n-pi', type=int, default=PPGConfig.n_pi,
                        help='N_pi, rollouts (policy phases) per auxiliary phase')
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY, help='env steps between in-training evals')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        from mario_env import DEVICE
        SEED = args.seed
        if args.out_dir is None:
            args.out_dir = Path(f'runs/ppg_s{SEED}')
        seed_everything(SEED)
        config = PPGConfig(num_envs=args.num_envs, policy_epochs=args.policy_epochs, lr=args.lr, gamma=args.gamma,
                           n_pi=args.n_pi, device=DEVICE)
        print(f'PPG config: {asdict(config)}, seed {SEED}, schedule: {args.schedule}, '
              f'total_steps {args.total_steps}, eval_every {args.eval_every}, out: {args.out_dir}', flush=True)
        agent, actions = train(config, args.total_steps, schedule=SCHEDULES[args.schedule], out_dir=args.out_dir,
                               eval_every=args.eval_every)
        save_policy(agent, args.out_dir / 'final.pt', actions, args.total_steps)
        print('Saved', (args.out_dir / 'final.pt').resolve())
