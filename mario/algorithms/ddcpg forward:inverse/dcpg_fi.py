"""DCPG+FI for Super Mario: Delayed-Critic Policy Gradient + forward and inverse dynamics learned by two SEPARATE
discriminators (Moon, Lee, Song, "Rethinking Value Function Learning for Generalization in RL", NeurIPS 2022,
Sec. 4.1 + App. F.2). One file, same layout and conventions as the group's ppg.py (shared settings = ppo.py).

Needs only mario_env.py (and pretrained.pt for the CNN initialisation) next to this file.
    python dcpg_fi.py --selftest                     # quick checks (shapes, losses, toy discriminator, tiny run)
    python dcpg_fi.py --seed 1                       # final run: 5M steps, every episode from 1-1
    python dcpg_fi.py --seed 1 --schedule curriculum # 2M on 1-1, then 3M on random stages
    python dcpg_fi.py --plot out_s1 out_s2 out_s3    # learning curves over seeds -> dcpg_fi_curves.png
Outputs in --out-dir: run.log (everything printed), train_log.csv (one row per training episode, with score),
eval_log.csv (verify.py-style game from 1-1 every 100k steps: stages, score, distance), aux_log.csv (losses and
discriminator diagnostics per auxiliary phase), step_*.pt snapshots and final.pt (load_policy format).

----------------------------------------------------------------------------------------------------------------
SYMBOL -> CODE
  pi_theta, V_theta           DCPGFINet.forward -> (policy logits, value); ONE shared encoder (Fig. 1c)
  f_theta  (forward disc.)    DCPGFINet.discriminate(..., 'fwd')   real (s,a,s') -> 1, (s,a,s_hat') -> 0
  f~_theta (inverse disc.)    DCPGFINet.discriminate(..., 'inv')   real (s,a,s') -> 1, (s,a_hat,s') -> 0
  C_V  = 1/2 (V - V_old)^2    policy phase: keeps the value head where it was (the "delayed" critic)
  J_V  = 1/2 (V - R_hat)^2    auxiliary phase: the critic finally learns, on all N_pi rollouts in B
  C_pi = KL(pi_old || pi)     auxiliary phase: keeps the policy where it was
  J_f  (App. F.2)             E[log f(s,a,s') + log(1-f(s,a,s_hat'))] + eta E[log f~(s,a,s') + log(1-f~(s,a_hat,s'))]
  Policy phase loss           -J_pi - ent_coef * H + beta_v * C_V
  Auxiliary phase loss        J_V + beta_pi * C_pi - beta_f * J_f
  ood_actions (Table 10)      wrong actions the forward disc. f accepts for a real transition (0 best, A-1 worst)
----------------------------------------------------------------------------------------------------------------
ASSUMPTIONS / CHANGES (never silently changed elsewhere)
  A1  Encoder = the group's ppo.py/ppg.py encoder (ddqn.py CNN + trunk on [CNN features, one-hot previous action]
      -> 512), not the paper's IMPALA ResNet. The CNN can be initialised from pretrained.pt (INIT), as in ppg.py.
  A2  The discriminators read the CNN features (before the trunk), not the 512 trunk features: the trunk input
      contains the previous action, so trunk(s_{t+1}) would contain a_t and the inverse task would be trivial.
      The CNN is shared with the policy and value heads, so J_f still shapes the shared representation.
  A3  Discriminator = MLP [256, 256] (App. D) on concat(cnn(s), one_hot(a), cnn(s')); f~ has the same shape.
  A4  Negatives: s_hat' = next state of a transition drawn uniformly from B; a_hat = action of a transition drawn
      uniformly from B; a draw equal to the true one is masked out (= samples from B \\ {s'} and B \\ {a}).
  A5  Transitions whose next frame is not a real successor (episode reset, life lost, stage change) are left out
      of J_f.
  A6  A lost life is terminal for the value; truncation is treated as terminal (as ppg.py / train.py).
  A7  Two Adam optimizers with separate states, one per phase (as ppg.py and the official code).
  A8  Group settings (ppo.py / ppg.py) where the paper differs: 8 envs (paper 64), E_pi = 3 (paper 1),
      starting from 1-1 with one_stage=False (the game plays on until game over). eta = 1.0 (App. F.2).
  A9  The policy is evaluated stochastically (actions sampled), as ppg.py; greedy=True plays the argmax.
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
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
# Configuration. Shared settings are the ones of ppo.py / ppg.py; DCPG(+FI)-only settings are from the paper.
# ---------------------------------------------------------------------------

@dataclass
class DCPGFIConfig:
    # --- same as ppo.py / ppg.py
    num_envs: int = 8              # paper: 64. Each Mario env is a full NES emulator.
    num_steps: int = 256           # steps per env per rollout (paper: 256)
    gamma: float = 0.999           # paper: 0.999
    gae_lambda: float = 0.95
    normalize_reward: bool = True  # divide rewards by the running std of the discounted return (paper: yes)
    lr: float = 5e-4               # paper: 5e-4
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.5
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    minibatches: int = 8           # policy-phase minibatches per epoch (paper: 8) -> 2048 / 8 = 256 samples
    policy_epochs: int = 3         # E_pi. Group final runs: 3 (paper: 1)
    n_pi: int = 32                 # N_pi, rollouts (policy phases) per auxiliary phase (paper: 32)
    aux_epochs: int = 6            # E_aux (paper: 6)
    aux_minibatches_per_rollout: int = 16  # paper: 16 -> minibatches of 2048 / 16 = 128 samples
    # --- DCPG
    beta_v: float = 1.0            # weight of C_V in the policy phase (paper: 1.0)
    beta_pi: float = 1.0           # weight of C_pi = KL(pi_old || pi) in the auxiliary phase (paper: 1.0)
    # --- DCPG+FI dynamics learning (App. D, F.2)
    beta_f: float = 1.0            # weight of J_f (paper: 1.0)
    eta: float = 1.0               # weight of the inverse-dynamics term (App. F.2: 1.0 for DCPG+FI)
    disc_hidden: int = 256         # discriminator MLP [256, 256]
    device: str = 'cpu'


INIT = 'pretrained.pt'   # a DCPG+FI checkpoint (resume everything) or a DDQN checkpoint (copy its CNN)
ONE_STAGE = False        # False: after clearing a stage the game goes on into the next one, until game over
ALL_STAGES = [f'{w}-{s}' for w in range(1, 9) for s in range(1, 5)]
EXCLUDE_STAGES = []
TRAIN_STAGES = [s for s in ALL_STAGES if s not in EXCLUDE_STAGES]
SCHEDULES = {
    'start': [(5_000_000, ['1-1'])],
    'random': [(5_000_000, TRAIN_STAGES)],
    'curriculum': [(2_000_000, ['1-1']), (3_000_000, TRAIN_STAGES)],
}
STAGE_SCHEDULE = SCHEDULES['start']
TOTAL_STEPS = sum(n for n, _ in STAGE_SCHEDULE)  # 5M environment steps over all envs
SEED = 1
EVAL_EVERY = 100_000
SNAPSHOT_EVERY = 250_000
OUT_DIR = Path('submission_dcpg_fi_final')


# ---------------------------------------------------------------------------
# Networks: ONE shared encoder with policy, value and two discriminator heads (Fig. 1c, two discriminators).
# ---------------------------------------------------------------------------

def _init(layer: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Encoder(nn.Module):
    """CNN (ddqn.py layout) + trunk on [CNN features, one-hot previous action] -> 512 features (as ppg.py)."""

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
            self.n_features = self.cnn(torch.zeros(1, *obs_shape)).shape[1]
        self.trunk = nn.Sequential(_init(nn.Linear(self.n_features + action_dim, 512)), nn.ReLU())

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """CNN features of the frames only (no previous action): the discriminators' input (A2)."""
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return self.cnn(x)

    def trunk_from(self, z: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([z, F.one_hot(prev_action, self.action_dim).to(z.dtype)], dim=1))


def _disc(in_dim: int, hidden: int) -> nn.Module:
    return nn.Sequential(_init(nn.Linear(in_dim, hidden)), nn.ReLU(),
                         _init(nn.Linear(hidden, hidden)), nn.ReLU(),
                         _init(nn.Linear(hidden, 1), gain=1.0))


class DCPGFINet(nn.Module):
    def __init__(self, action_dim: int, disc_hidden: int = 256):
        super().__init__()
        self.action_dim = action_dim
        self.enc = Encoder(action_dim)
        self.pi = _init(nn.Linear(512, action_dim), gain=0.01)
        self.v = _init(nn.Linear(512, 1), gain=1.0)
        d_in = 2 * self.enc.n_features + action_dim
        self.disc_f = _disc(d_in, disc_hidden)      # f:  forward dynamics (wrong next state)
        self.disc_inv = _disc(d_in, disc_hidden)    # f~: inverse dynamics (wrong action), separate weights

    def heads(self, z, prev_action):
        h = self.enc.trunk_from(z, prev_action)
        return self.pi(h), self.v(h).squeeze(1)

    def forward(self, x, prev_action):
        """Returns (policy logits, value)."""
        return self.heads(self.enc.features(x), prev_action)

    def discriminate(self, z, action, z_next, which: str = 'fwd') -> torch.Tensor:
        """Logit of 'this transition is real'; which='fwd' -> f, 'inv' -> f~."""
        a = F.one_hot(action, self.action_dim).to(z.dtype)
        head = self.disc_f if which == 'fwd' else self.disc_inv
        return head(torch.cat([z, a, z_next], dim=1)).squeeze(1)


# ---------------------------------------------------------------------------
# Vectorised Mario environments (one subprocess per env), automatic reset, life-loss detection, stage schedule.
# Same behaviour as ppg.py.
# ---------------------------------------------------------------------------

class MultiStageEnv:
    """Starts each episode on a random stage from `stages`. One make_env per stage, built the first time it is drawn."""

    def __init__(self, stages, seed=0, **env_kwargs):
        self.stages, self.env_kwargs = list(stages), env_kwargs
        self.rng = np.random.default_rng(seed)
        self.envs, self.env, self.stage = {}, None, None

    def set_stages(self, stages):
        self.stages = list(stages)

    def reset(self):
        self.stage = self.stages[self.rng.integers(len(self.stages))]
        if self.stage not in self.envs:
            self.envs[self.stage] = make_env(start=self.stage, **self.env_kwargs)
        self.env = self.envs[self.stage]
        obs, info = self.env.reset()
        self.tracker = StageTracker(info)
        return obs, info

    def step(self, action):
        return self.env.step(action)

    def life(self) -> int:
        return current_life(self.env)

    def close(self):
        for env in self.envs.values():
            env.close()


def _step_env(env, action):
    life_before, stage_before = env.life(), env.tracker.stage
    obs, reward, terminated, truncated, info = env.step(int(action))
    life_after = env.life()
    life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
    env.tracker.update(info)
    out = {k: int(info[k]) for k in ('x_pos', 'world', 'stage', 'flag_get', 'score') if k in info}
    out['stage_changed'] = env.tracker.stage != stage_before          # A5: no real successor across a stage change
    if terminated or truncated:
        t = env.tracker
        out['episode'] = dict(score=int(info.get('score', -1)), stages_cleared=t.cleared, last_stage=t.stage_name(),
                              final_x_pos=int(info.get('x_pos', -1)), max_x=t.max_x)
        obs, _ = env.reset()
    return np.asarray(obs), float(reward), bool(terminated), bool(truncated), bool(life_lost), out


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
AUX_LOG_COLS = ['step', 'phase', 'pg_loss', 'cv_loss', 'entropy', 'approx_kl', 'clip_frac', 'value_loss', 'kl',
                'jf_loss', 'd_acc_pos', 'd_acc_neg_s', 'd2_acc_pos', 'd_acc_neg_a', 'ood_actions', 'value_mean',
                'return_mean', 'sps']


class CSVLog:
    """Appends rows to a CSV file and flushes after every row, so a running job's log is readable."""

    def __init__(self, path, cols):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, 'w', newline='')
        self.w = csv.DictWriter(self.f, fieldnames=cols, extrasaction='ignore')
        self.w.writeheader()
        self.f.flush()

    def write(self, **row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


class Tee:
    """Copies everything printed to the console into run.log (the one human-readable log of the run)."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f, self.stdout = open(path, 'a'), sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stdout.flush()
        self.f.flush()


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
# obs[k, t] = s_t and obs[k, t + 1] = s_{t+1} (T + 1 frames per slot). uint8 on the CPU: 32 x 257 x 8 frames ~ 1.4 GB.
# ---------------------------------------------------------------------------

class PhaseBuffer:
    def __init__(self, cfg: DCPGFIConfig, action_dim: int):
        k, t, n = cfg.n_pi, cfg.num_steps, cfg.num_envs
        self.obs = np.zeros((k, t + 1, n, *OBS_SHAPE), np.uint8)
        self.prev = np.zeros((k, t + 1, n), np.int64)
        self.actions = np.zeros((k, t, n), np.int64)
        self.log_probs = np.zeros((k, t, n), np.float32)
        self.values = np.zeros((k, t + 1, n), np.float32)   # V_old: the values at rollout time (used by C_V)
        self.rewards = np.zeros((k, t, n), np.float32)
        self.dones = np.zeros((k, t, n), np.float32)
        self.valid = np.zeros((k, t, n), bool)               # s_{t+1} is a real successor of (s_t, a_t) (A5)
        self.returns = np.zeros((k, t, n), np.float32)       # R_hat, computed once at rollout time
        self.advantages = np.zeros((k, t, n), np.float32)
        self.old_logits = np.zeros((k, t, n, action_dim), np.float32)  # pi_old, filled before the aux phase


# ---------------------------------------------------------------------------
# Losses (small functions so --selftest can check them)
# ---------------------------------------------------------------------------

def _masked_bce(logit, target: float, mask):
    if mask.sum() == 0:
        return logit.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logit[mask], torch.full_like(logit[mask], target))


def _acc(logit, mask, real: bool) -> float:
    hit = (logit > 0) if real else (logit < 0)
    return ((hit & mask).float().sum() / mask.float().sum().clamp(min=1)).item()


def dynamics_loss(net, z, act, z_next, z_neg_next, neg_act, valid, valid_s, valid_a, eta):
    """-J_f of DCPG+FI (App. F.2) as binary cross-entropy:
       f : (s, a, s') -> 1, (s, a, s_hat') -> 0          forward dynamics
       f~: (s, a, s') -> 1, (s, a_hat, s') -> 0, x eta   inverse dynamics, separate discriminator"""
    pos = net.discriminate(z, act, z_next, 'fwd')
    neg_s = net.discriminate(z, act, z_neg_next, 'fwd')
    pos2 = net.discriminate(z, act, z_next, 'inv')
    neg_a = net.discriminate(z, neg_act, z_next, 'inv')
    loss = (_masked_bce(pos, 1.0, valid) + _masked_bce(neg_s, 0.0, valid_s)
            + eta * (_masked_bce(pos2, 1.0, valid) + _masked_bce(neg_a, 0.0, valid_a)))
    stats = dict(jf_loss=loss.item(), d_acc_pos=_acc(pos, valid, True), d_acc_neg_s=_acc(neg_s, valid_s, False),
                 d2_acc_pos=_acc(pos2, valid, True), d_acc_neg_a=_acc(neg_a, valid_a, False))
    return loss, stats


@torch.no_grad()
def ood_action_count(net, z, act, z_next, valid) -> float:
    """Table 10: sum over a_hat != a_t of 1[f(s_t, a_hat, s_{t+1}) > 0.5], averaged over valid transitions."""
    if valid.sum() == 0:
        return float('nan')
    z, act, z_next = z[valid], act[valid], z_next[valid]
    count = torch.zeros(len(z), device=z.device)
    for b in range(net.action_dim):
        other = torch.full_like(act, b)
        count += ((net.discriminate(z, other, z_next, 'fwd') > 0) & (other != act)).float()
    return count.mean().item()


def kl_old_new(old_logits, new_logits):
    old_logp = F.log_softmax(old_logits, dim=1)
    return (old_logp.exp() * (old_logp - F.log_softmax(new_logits, dim=1))).sum(1).mean()


# ---------------------------------------------------------------------------
# DCPG+FI agent
# ---------------------------------------------------------------------------

class DCPGFIAgent:
    def __init__(self, action_dim: int, cfg: DCPGFIConfig):
        self.cfg, self.action_dim = cfg, action_dim
        self.device = torch.device(cfg.device)
        self.net = DCPGFINet(action_dim, cfg.disc_hidden).to(self.device)
        # A7: one Adam over the whole network per phase, with separate optimizer states (as ppg.py).
        self.policy_optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.aux_optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    def _t(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    @torch.no_grad()
    def act(self, obs: np.ndarray, prev: np.ndarray):
        logits, value = self.net(self._t(obs), self._t(prev, torch.int64))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu().numpy(), dist.log_prob(action).cpu().numpy(), value.cpu().numpy()

    @torch.no_grad()
    def value(self, obs, prev) -> np.ndarray:
        return self.net(self._t(obs), self._t(prev, torch.int64))[1].cpu().numpy()

    def _step(self, optimizer, loss: torch.Tensor):
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        optimizer.step()

    # --- Policy phase (Alg. 1 lines 5-7): -J_pi - ent * H + beta_v * C_V. Only the policy learns; C_V holds V still.
    def policy_phase(self, B: PhaseBuffer, k: int) -> dict:
        cfg = self.cfg
        T, N = cfg.num_steps, cfg.num_envs
        size = T * N
        obs = B.obs[k, :T].reshape(size, *OBS_SHAPE)
        prev, act = B.prev[k, :T].reshape(-1), B.actions[k].reshape(-1)
        old_logp, old_v = B.log_probs[k].reshape(-1), B.values[k, :T].reshape(-1)
        adv = B.advantages[k].reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        mb = max(1, size // cfg.minibatches)
        stats = []
        for _ in range(cfg.policy_epochs):
            perm = np.random.permutation(size)
            for start in range(0, size, mb):
                i = perm[start:start + mb]
                logits, v = self.net(self._t(obs[i]), self._t(prev[i]))
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(self._t(act[i]))
                ratio = torch.exp(logp - self._t(old_logp[i]))
                a = self._t(adv[i])
                pg_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a).mean()
                entropy = dist.entropy().mean()
                cv_loss = 0.5 * (v - self._t(old_v[i])).pow(2).mean()                         # C_V
                loss = pg_loss - cfg.ent_coef * entropy + cfg.beta_v * cv_loss
                self._step(self.policy_optimizer, loss)
                with torch.no_grad():
                    approx_kl = (self._t(old_logp[i]) - logp).mean()
                    clip_frac = ((ratio - 1).abs() > cfg.clip_eps).float().mean()
                stats.append(torch.stack([pg_loss, cv_loss, entropy, approx_kl, clip_frac]).detach())
        s = torch.stack(stats).mean(0).cpu().tolist()
        return dict(pg_loss=s[0], cv_loss=s[1], entropy=s[2], approx_kl=s[3], clip_frac=s[4])

    # --- Auxiliary phase (Alg. 1 lines 10-12): J_V + beta_pi * C_pi - beta_f * J_f, on all of B
    def aux_phase(self, B: PhaseBuffer, n_filled: int | None = None) -> dict:
        cfg = self.cfg
        K, T, N = (n_filled or cfg.n_pi), cfg.num_steps, cfg.num_envs
        total = K * T * N
        with torch.no_grad():                         # pi_old: the policy right before the auxiliary phase
            for k in range(K):
                for t0 in range(0, T, max(1, 2048 // N)):
                    t1 = min(T, t0 + max(1, 2048 // N))
                    o = B.obs[k, t0:t1].reshape(-1, *OBS_SHAPE)
                    p = B.prev[k, t0:t1].reshape(-1)
                    B.old_logits[k, t0:t1] = self.net(self._t(o), self._t(p))[0].cpu().numpy().reshape(
                        t1 - t0, N, self.action_dim)
        mb = max(2, total // (cfg.aux_minibatches_per_rollout * K))   # = T * N / 16 = 128 samples
        stats = []
        for _ in range(cfg.aux_epochs):
            perm = np.random.permutation(total)
            for start in range(0, total, mb):
                i = perm[start:start + mb]
                k, t, n = i // (T * N), (i // N) % T, i % N
                z = self.net.enc.features(self._t(B.obs[k, t, n]))
                logits, v = self.net.heads(z, self._t(B.prev[k, t, n]))
                ret = self._t(B.returns[k, t, n])
                value_loss = 0.5 * (v - ret).pow(2).mean()                                  # J_V
                kl = kl_old_new(self._t(B.old_logits[k, t, n]), logits)                     # C_pi
                # dynamics: real next state, a random next state from B, a random action from B (A4, A5)
                act = self._t(B.actions[k, t, n])
                z_next = self.net.enc.features(self._t(B.obs[k, t + 1, n]))
                j = np.random.randint(0, total, len(i))
                kj, tj, nj = j // (T * N), (j // N) % T, j % N
                z_neg = self.net.enc.features(self._t(B.obs[kj, tj + 1, nj]))
                neg_act = self._t(B.actions[np.random.randint(0, K, len(i)), np.random.randint(0, T, len(i)),
                                            np.random.randint(0, N, len(i))])
                valid = self._t(B.valid[k, t, n])
                valid_s = valid & self._t(j != i)
                valid_a = valid & (neg_act != act)
                jf_loss, dst = dynamics_loss(self.net, z, act, z_next, z_neg, neg_act, valid, valid_s, valid_a,
                                             cfg.eta)
                loss = value_loss + cfg.beta_pi * kl + cfg.beta_f * jf_loss
                self._step(self.aux_optimizer, loss)
                dst.update(value_loss=value_loss.item(), kl=kl.item(), value_mean=v.mean().item(),
                           return_mean=ret.mean().item(),
                           ood_actions=ood_action_count(self.net, z.detach(), act, z_next.detach(), valid))
                stats.append(dst)
        return {key: float(np.nanmean([s[key] for s in stats])) for key in stats[0]}


# ---------------------------------------------------------------------------
# Submission interface: same as agent.py (load_policy(path) -> .actions, .reset(), .act(obs))
# ---------------------------------------------------------------------------

class DCPGFIPolicy:
    def __init__(self, net: DCPGFINet, actions, greedy: bool = False):
        self.net, self.actions, self.greedy = net, validate_actions(actions), greedy
        self.device = next(net.parameters()).device
        self.prev_action = 0

    def reset(self):
        self.prev_action = 0

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(np.asarray(obs), device=self.device).unsqueeze(0)
        logits, _ = self.net(x, torch.tensor([self.prev_action], device=self.device))
        if self.greedy:
            action = int(logits.argmax(1).item())
        else:
            action = int(torch.distributions.Categorical(logits=logits).sample().item())
        self.prev_action = action
        return action


def save_policy(agent: DCPGFIAgent, path, actions, step: int | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'algo': 'dcpg_fi', 'state_dim': OBS_SHAPE, 'action_dim': agent.action_dim,
                'actions': validate_actions(actions), 'cfg': asdict(agent.cfg), 'step': step,
                'model_state_dict': agent.net.state_dict()}, path)


def load_policy(path, device: str = 'cpu', greedy: bool = False) -> DCPGFIPolicy:
    """greedy=False (default) samples each action from the policy; verify.py seeds torch, so a game is repeatable."""
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    net = DCPGFINet(int(loaded['action_dim']), int(loaded.get('cfg', {}).get('disc_hidden', 256))).to(device)
    net.load_state_dict(loaded['model_state_dict'])
    net.eval()
    return DCPGFIPolicy(net, loaded['actions'], greedy=greedy)


def init_from(agent: DCPGFIAgent, path) -> list:
    """Resume a DCPG+FI checkpoint, or copy the CNN of a DDQN checkpoint (pretrained.pt). Returns the actions."""
    loaded = torch.load(Path(path), map_location=agent.device, weights_only=True)
    if loaded.get('algo') == 'dcpg_fi':
        agent.net.load_state_dict(loaded['model_state_dict'])
        print(f'Resumed DCPG+FI network from {path}')
    else:
        cnn = {k[len('cnn.'):]: v for k, v in loaded['online_state_dict'].items() if k.startswith('cnn.')}
        agent.net.enc.cnn.load_state_dict(cnn)
        print(f'Copied the DDQN CNN encoder from {path}; trunk, heads and discriminators start from scratch')
    actions = validate_actions(loaded['actions'])
    if len(actions) != agent.action_dim:
        raise ValueError(f'checkpoint has {len(actions)} actions, the agent was built with {agent.action_dim}')
    return actions


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def stages_at(step: int, schedule):
    edge = 0
    for n, stages in schedule:
        edge += n
        if step < edge:
            return list(stages)
    return list(schedule[-1][1])


def train(cfg: DCPGFIConfig, total_steps: int = TOTAL_STEPS, init=INIT, schedule=STAGE_SCHEDULE, one_stage=ONE_STAGE,
          out_dir=OUT_DIR, eval_every=EVAL_EVERY, snapshot_every=SNAPSHOT_EVERY, subprocess=True, evaluate=True,
          seed=SEED):
    actions = ACTIONS
    if init and Path(init).is_file():
        actions = validate_actions(torch.load(Path(init), map_location='cpu', weights_only=True)['actions'])
    agent = DCPGFIAgent(len(actions), cfg)
    if init and Path(init).is_file():
        init_from(agent, init)
    current = stages_at(0, schedule)
    env_kwargs = [dict(stages=s, seed=seed * 1000 + i, one_stage=one_stage, actions=actions)
                  for i, s in enumerate(split_stages(current, cfg.num_envs))]
    print(f'[schedule] step 0: start stages {current}', flush=True)
    envs = VecMario(cfg.num_envs, env_kwargs, subprocess=subprocess)
    B = PhaseBuffer(cfg, len(actions))
    normalizer = RewardNormalizer(cfg.num_envs, cfg.gamma) if cfg.normalize_reward else None
    T, N = cfg.num_steps, cfg.num_envs
    print(f'DCPG+FI network {sum(p.numel() for p in agent.net.parameters()):,} params; buffer '
          f'{B.obs.nbytes / 1e9:.2f} GB; critic update every {cfg.n_pi * T * N:,} steps', flush=True)

    obs = envs.reset()
    prev = np.zeros(N, np.int64)
    ep_return, ep_returns, ep_x, ep_scores = np.zeros(N), [], [], []
    out_dir = Path(out_dir)
    train_log = CSVLog(out_dir / 'train_log.csv', TRAIN_LOG_COLS)
    eval_log = CSVLog(out_dir / 'eval_log.csv', EVAL_LOG_COLS)
    aux_log = CSVLog(out_dir / 'aux_log.csv', AUX_LOG_COLS)
    n_episodes = 0
    step, phase, t0 = 0, 0, time.time()
    next_eval, next_snap = eval_every, snapshot_every
    try:
        while step < total_steps:
            phase += 1
            pstats, n_filled = [], 0
            # ---------------- policy phases ----------------
            for k in range(cfg.n_pi):
                wanted = stages_at(step, schedule)
                if wanted != current:
                    current = wanted
                    envs.set_stages(split_stages(current, N))
                    print(f'[schedule] step {step}: start stages {current}', flush=True)
                agent.net.eval()
                B.obs[k, 0], B.prev[k, 0] = obs, prev
                for t in range(T):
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
                        ep_x.append(ep['max_x'])
                        ep_scores.append(ep['score'])
                        ep_return[e] = 0.0
                    if normalizer is not None:
                        reward = normalizer(reward, reset)
                    stage_changed = np.array([inf.get('stage_changed', False) for inf in info])
                    B.actions[k, t], B.log_probs[k, t], B.values[k, t] = action, logp, value
                    B.rewards[k, t] = reward
                    B.dones[k, t] = (reset | life_lost).astype(np.float32)             # A6
                    B.valid[k, t] = ~(reset | life_lost | stage_changed)               # A5
                    prev = np.where(reset, 0, action)
                    B.obs[k, t + 1], B.prev[k, t + 1] = obs, prev
                B.values[k, T] = agent.value(obs, prev)
                B.advantages[k], B.returns[k] = compute_gae(B.rewards[k], B.values[k], B.dones[k],
                                                            cfg.gamma, cfg.gae_lambda)
                agent.net.train()
                s = agent.policy_phase(B, k)
                pstats.append(s)
                step += T * N
                n_filled = k + 1

                if ep_returns:
                    print(f'[step {step:>9}] phase {phase} iter {k + 1}/{cfg.n_pi} '
                          f'ep_return={np.mean(ep_returns[-20:]):8.1f} ep_score={np.mean(ep_scores[-20:]):7.0f} '
                          f'ep_max_x={np.mean(ep_x[-20:]):6.0f} pg={s["pg_loss"]:+.3f} cv={s["cv_loss"]:.4f} '
                          f'ent={s["entropy"]:.3f} kl={s["approx_kl"]:.4f} clip={s["clip_frac"]:.3f} '
                          f'sps={step / (time.time() - t0):.0f}', flush=True)
                if evaluate and step >= next_eval:
                    next_eval += eval_every
                    agent.net.eval()
                    e = play_game(DCPGFIPolicy(agent.net, actions), actions)
                    print(f'[eval {step:>9}] stages_cleared={e["stages_cleared"]} last_stage={e["last_stage"]} '
                          f'max_x={e["max_x"]} score={e["game_score"]} game_steps={e["steps"]}', flush=True)
                    eval_log.write(step=step, stages_cleared=e['stages_cleared'], last_stage=e['last_stage'],
                                   score=e['game_score'], distance=e['max_x'], game_steps=e['steps'])
                if step >= next_snap:
                    next_snap += snapshot_every
                    save_policy(agent, out_dir / f'step_{step:09d}.pt', actions, step)
                if step >= total_steps:
                    break
            # ---------------- auxiliary phase (also on a partly filled buffer at the end of the budget) ----------------
            agent.net.train()
            a = agent.aux_phase(B, n_filled)
            p = {key: float(np.mean([x[key] for x in pstats])) for key in pstats[0]}
            aux_log.write(step=step, phase=phase, **p, **a, sps=round(step / (time.time() - t0)))
            print(f'[aux {phase}] V={a["value_loss"]:.4f} KL={a["kl"]:.5f} Jf={a["jf_loss"]:.3f} '
                  f'acc(real={a["d_acc_pos"]:.2f}, wrong_s\'={a["d_acc_neg_s"]:.2f}, wrong_a={a["d_acc_neg_a"]:.2f}) '
                  f'ood_actions={a["ood_actions"]:.2f} V_mean={a["value_mean"]:.3f} R_mean={a["return_mean"]:.3f}',
                  flush=True)
    finally:
        envs.close()
        train_log.close()
        eval_log.close()
        aux_log.close()
    return agent, actions


# ---------------------------------------------------------------------------
# Plots over seeds (line = mean, band = min-max across seeds)
# ---------------------------------------------------------------------------

def plot(run_dirs, out='dcpg_fi_curves.png', bin_steps=100_000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    def band(ax, series, label, marker=None):
        df = pd.concat(series, axis=1).sort_index()
        x = df.index.values / 1e6
        ax.plot(x, df.mean(axis=1), color='#ff7f0e', lw=2, marker=marker, ms=4, label=f'{label} (n={df.shape[1]})')
        if df.shape[1] > 1:
            ax.fill_between(x, df.min(axis=1), df.max(axis=1), color='#ff7f0e', alpha=0.2, lw=0)

    tr, ev, ax_log = [], [], []
    for d in map(Path, run_dirs):
        t = pd.read_csv(d / 'train_log.csv')
        t['bin'] = (t['step'] // bin_steps + 1) * bin_steps
        t = t[t['bin'] <= t['step'].max()]
        tr.append(t.groupby('bin')[['stages_cleared', 'score']].mean().rolling(3, min_periods=1).mean())
        ev.append(pd.read_csv(d / 'eval_log.csv').set_index('step'))
        ax_log.append(pd.read_csv(d / 'aux_log.csv').set_index('step'))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [(axes[0, 0], [x['stages_cleared'] for x in tr], '(a) Training: stages cleared per episode', 'stages'),
              (axes[0, 1], [x['score'] for x in tr], '(b) Training: game score per episode', 'score'),
              (axes[1, 0], [x['stages_cleared'] for x in ev], '(c) verify.py game from 1-1: stages cleared', 'stages'),
              (axes[1, 1], [x['score'] for x in ev], '(d) verify.py game from 1-1: game score', 'score')]
    for i, (ax, series, title, ylab) in enumerate(panels):
        band(ax, series, 'DCPG+FI', marker='o' if i >= 2 else None)
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_xlabel('training steps (millions)')
        ax.set_ylabel(ylab)
        ax.grid(True, color='#e6e6e6')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[1, 0].axhline(2, color='#555555', ls=':', lw=1.5, label='Course DDQN pretrained.pt: 2 stages')
    axes[1, 0].legend(frameon=False, fontsize=9)
    fig.suptitle('DCPG+FI (two separate discriminators) on Super Mario Bros: line = mean over seeds, band = min-max',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print('saved', out)
    # diagnostics figure: value lag (Fig. 4 claim) and the forward discriminator's action blindness (Table 10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    band(axes[0], [x['return_mean'] - x['value_mean'] for x in ax_log], 'R_hat - V (value lag)')
    axes[0].axhline(0, color='#555555', lw=1)
    axes[0].set_title('Value target minus value estimate, auxiliary phase', loc='left', fontsize=11)
    band(axes[1], [x['ood_actions'] for x in ax_log], 'ood_actions')
    axes[1].set_title('Wrong actions accepted by the forward discriminator', loc='left', fontsize=11)
    for ax in axes:
        ax.set_xlabel('training steps (millions)')
        ax.grid(True, color='#e6e6e6')
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out2 = str(Path(out).with_name(Path(out).stem + '_diagnostics.png'))
    fig.savefig(out2, dpi=200)
    print('saved', out2)


# ---------------------------------------------------------------------------
# Self-test: shapes, losses, a toy dynamics task, and a tiny training run (no subprocesses)
# ---------------------------------------------------------------------------

def selftest():
    torch.manual_seed(0)
    np.random.seed(0)
    A = len(ACTIONS)
    net = DCPGFINet(A)
    x = torch.randint(0, 256, (5, *OBS_SHAPE), dtype=torch.uint8)
    prev = torch.randint(0, A, (5,))
    logits, v = net(x, prev)
    z = net.enc.features(x)
    assert logits.shape == (5, A) and v.shape == (5,) and net.discriminate(z, prev, z).shape == (5,)
    print('ok  shapes')
    assert kl_old_new(logits, logits).abs() < 1e-6 and kl_old_new(logits, logits + torch.randn_like(logits)) > 0
    adv, ret = compute_gae(np.array([[2.0]], np.float32), np.array([[0.5], [9.0]], np.float32),
                           np.array([[1.0]], np.float32), 0.99, 0.95)
    assert np.allclose(adv, 1.5) and np.allclose(ret, 2.0)
    print('ok  KL and GAE')
    # toy world: next state = state shifted along the action's dimension; both discriminators must learn
    net = DCPGFINet(A)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n, d = 128, net.enc.n_features
    for _ in range(600):
        s = torch.zeros(n, d)
        s[:, :32] = torch.randn(n, 32)                     # low-dimensional toy states (fast to learn)
        a = torch.randint(0, A, (n,))
        s_next = s + F.one_hot(a, d).float() * 3.0
        neg_a = (a + torch.randint(1, A, (n,))) % A
        ones = torch.ones(n, dtype=torch.bool)
        loss, st = dynamics_loss(net, s, a, s_next, s_next[torch.randperm(n)], neg_a, ones, ones, ones, 1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert min(st['d_acc_pos'], st['d_acc_neg_s'], st['d2_acc_pos'], st['d_acc_neg_a']) > 0.85, st
    print('ok  toy dynamics task', {k: round(v, 2) for k, v in st.items()})
    # tiny run: 2 envs x 32 steps, aux phase every 2 rollouts, then load the checkpoint like verify.py
    out = Path('selftest_dcpg_fi')
    cfg = DCPGFIConfig(num_envs=2, num_steps=32, n_pi=2, aux_epochs=1, policy_epochs=1)
    agent, actions = train(cfg, total_steps=256, schedule=[(256, ['1-1'])], out_dir=out, eval_every=10 ** 9,
                           snapshot_every=10 ** 9, subprocess=False, evaluate=False)
    save_policy(agent, out / 'final.pt', actions, 256)
    pol = load_policy(out / 'final.pt')
    pol.reset()
    assert 0 <= pol.act(np.zeros(OBS_SHAPE, np.uint8)) < len(pol.actions)
    print('ok  tiny training run + load_policy;', len(open(out / 'aux_log.csv').readlines()) - 1, 'aux phases logged')
    print('SELFTEST PASSED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true', help='quick checks + a tiny run, then exit')
    parser.add_argument('--plot', nargs='+', metavar='RUN_DIR', help='make learning curves from finished runs')
    parser.add_argument('--total-steps', type=int, default=TOTAL_STEPS)
    parser.add_argument('--num-envs', type=int, default=DCPGFIConfig.num_envs)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--out-dir', type=Path, default=None, help='default: submission_dcpg_fi_final_s<seed>')
    parser.add_argument('--schedule', choices=sorted(SCHEDULES), default='start',
                        help='start: every episode from 1-1 (final runs); random: random stages from step 0; '
                             'curriculum: 2M on 1-1, then 3M random')
    parser.add_argument('--policy-epochs', type=int, default=DCPGFIConfig.policy_epochs)
    parser.add_argument('--lr', type=float, default=DCPGFIConfig.lr)
    parser.add_argument('--gamma', type=float, default=DCPGFIConfig.gamma)
    parser.add_argument('--n-pi', type=int, default=DCPGFIConfig.n_pi)
    parser.add_argument('--eta', type=float, default=DCPGFIConfig.eta)
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY)
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.plot:
        plot(args.plot)
    else:
        from mario_env import DEVICE
        SEED = args.seed
        seed_everything(SEED)
        out_dir = args.out_dir or Path(f'{OUT_DIR}_s{SEED}')
        sys.stdout = Tee(out_dir / 'run.log')
        config = DCPGFIConfig(num_envs=args.num_envs, policy_epochs=args.policy_epochs, lr=args.lr, gamma=args.gamma,
                              n_pi=args.n_pi, eta=args.eta, device=DEVICE)
        print(f'DCPG+FI config: {asdict(config)}, seed {SEED}, schedule: {args.schedule}, '
              f'total_steps {args.total_steps}, eval_every {args.eval_every}, out: {out_dir}', flush=True)
        agent, actions = train(config, args.total_steps, schedule=SCHEDULES[args.schedule], out_dir=out_dir,
                               eval_every=args.eval_every, seed=SEED)
        save_policy(agent, out_dir / 'final.pt', actions, args.total_steps)
        print('Saved', (out_dir / 'final.pt').resolve())
