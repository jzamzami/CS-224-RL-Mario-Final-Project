"""Plain PPO for the Mario final project (the baseline for DCPG/DDCPG in dcpg.py).

This is the script that produced the submitted checkpoints. The FINAL-RUN settings are the defaults, so
`python ppo.py --seed N` reproduces the final runs (seeds 2, 3, 4) with no other flags: Adam lr 5e-4, gamma 0.999, 8 envs, 3 epochs, 5M env steps, every episode
starts at 1-1 (--stages start), evals every 100k steps, DDQN CNN from pretrained.pt, out-dir runs/ppo_s<seed>.

Schulman et al., "Proximal Policy Optimization Algorithms", 2017. Settings follow the PPO baseline of the DCPG paper
(Moon et al., NeurIPS 2022, Table 4) where they fit Mario, so ppo.py and dcpg.py differ only in the DCPG parts.

One shared network: CNN encoder -> policy head + value head. Each iteration:
  1. collect num_steps x num_envs transitions with the current policy,
  2. compute advantages with GAE and value targets R_hat = A_hat + V_old(s),
  3. for `epochs` epochs over minibatches, minimise
         L = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)  -  ent_coef * entropy  +  vf_coef * 1/2 (V - R_hat)^2
     with ratio = pi(a|s) / pi_old(a|s).
(In DCPG the value term is replaced by 1/2 (V - V_old)^2 and V is fitted later in an auxiliary phase.)

Run:
    python ppo.py --seed 2            # train with the final-run settings, checkpoints in runs/ppo_s2/
    python ppo.py --selftest          # quick shape / math / tiny-training checks
    python verify.py runs/ppo_s2/final.pt

SUBMISSION: verify.py calls agent.load_policy(path), which calls load_policy(path) in this file
(interface: .actions, .reset(), .act(obs)).

ASSUMPTIONS (choices not fixed by the PPO paper, or changed for Mario) are marked with "ASSUMPTION" below.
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


@dataclass
class PPOConfig:
    num_envs: int = 8              # DCPG paper: 64. ASSUMPTION: fewer, each Mario env is a full NES emulator.
    num_steps: int = 256           # steps per env per rollout (paper: 256)
    gamma: float = 0.999          # paper: 0.999. Final runs: 0.999 (long horizon, plays on through later stages).
    gae_lambda: float = 0.95
    normalize_reward: bool = True  # divide rewards by the running std of the discounted return (paper: yes)
    lr: float = 5e-4               # paper: 5e-4. Final runs: 5e-4.
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.5
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5           # weight of the value loss in the shared-network loss
    epochs: int = 3                # paper: 3 epochs per rollout. Final runs: 3.
    minibatches: int = 8           # paper: 8 minibatches per epoch
    device: str = 'cpu'


INIT = 'pretrained.pt'   # a PPO checkpoint (resume everything) or a DDQN checkpoint (copy the CNN only); None = scratch
START = '1-1'
ONE_STAGE = False        # False: after clearing a stage the game goes on into the next one, until game over
# Training stages. Every episode of every env starts on a random stage from this list (and, with ONE_STAGE = False,
# plays on into the following stages). The stages are split over the envs: env i draws from TRAIN_STAGES[i::num_envs],
# so with 8 envs each env holds 4 stages and all 32 are covered. Put stages in EXCLUDE_STAGES to leave them out.
# TRAIN_STAGES = None: every episode starts at START, as before.
ALL_STAGES = [f'{w}-{s}' for w in range(1, 9) for s in range(1, 5)]
EXCLUDE_STAGES = []
TRAIN_STAGES = [s for s in ALL_STAGES if s not in EXCLUDE_STAGES]
TOTAL_STEPS = 5_000_000   # environment steps over all envs (final runs: 5M)
SEED = 2
EVAL_EVERY = 100_000     # in-training eval every 100k env steps (final runs)
SNAPSHOT_EVERY = 1_000_000
OUT_DIR = None           # default: runs/ppo_s<seed>


# ---------------------------------------------------------------------------
# Network. The CNN has exactly the layout of ddqn.py so the DDQN pretrained CNN can be copied in. As in ddqn.py,
# the one-hot previous action is appended to the CNN features (A must be released to jump again in Mario).
# ---------------------------------------------------------------------------

def _init(layer: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class PPONet(nn.Module):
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
        self.pi = _init(nn.Linear(512, action_dim), gain=0.01)
        self.v = _init(nn.Linear(512, 1), gain=1.0)

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor):
        """Returns (policy logits, value)."""
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        z = self.cnn(x)
        h = self.trunk(torch.cat([z, F.one_hot(prev_action, self.action_dim).to(z.dtype)], dim=1))
        return self.pi(h), self.v(h).squeeze(1)


# ---------------------------------------------------------------------------
# Vectorised Mario environments (one subprocess per env), with automatic reset and life-loss detection.
# ---------------------------------------------------------------------------

class MultiStageEnv:
    """Starts each episode on a random stage from `stages`. One make_env per stage, built the first time it is drawn."""

    def __init__(self, stages, seed=0, **env_kwargs):
        self.stages, self.env_kwargs = list(stages), env_kwargs
        self.rng = np.random.default_rng(seed)
        self.envs, self.env, self.stage = {}, None, None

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


class Rollout:
    def __init__(self, cfg: PPOConfig):
        t, n = cfg.num_steps, cfg.num_envs
        self.obs = np.zeros((t, n, *OBS_SHAPE), np.uint8)
        self.prev = np.zeros((t, n), np.int64)
        self.actions = np.zeros((t, n), np.int64)
        self.log_probs = np.zeros((t, n), np.float32)
        self.values = np.zeros((t + 1, n), np.float32)
        self.rewards = np.zeros((t, n), np.float32)
        self.dones = np.zeros((t, n), np.float32)
        self.advantages = np.zeros((t, n), np.float32)
        self.returns = np.zeros((t, n), np.float32)


# ---------------------------------------------------------------------------
# PPO agent
# ---------------------------------------------------------------------------

class PPOAgent:
    def __init__(self, action_dim: int, cfg: PPOConfig):
        self.cfg, self.action_dim = cfg, action_dim
        self.device = torch.device(cfg.device)
        self.net = PPONet(action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    def _t(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    @torch.no_grad()
    def act(self, obs: np.ndarray, prev: np.ndarray):
        logits, value = self.net(self._t(obs), self._t(prev, torch.int64))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu().numpy(), dist.log_prob(action).cpu().numpy(), value.cpu().numpy()

    def update(self, R: Rollout) -> dict:
        cfg = self.cfg
        size = cfg.num_steps * cfg.num_envs
        obs = R.obs.reshape(size, *OBS_SHAPE)
        prev, act = R.prev.reshape(-1), R.actions.reshape(-1)
        old_logp, ret = R.log_probs.reshape(-1), R.returns.reshape(-1)
        adv = R.advantages.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        mb = max(1, size // cfg.minibatches)
        stats = []
        for _ in range(cfg.epochs):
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
                # ASSUMPTION: unclipped value loss (the DCPG paper's J_V); some PPO codebases also clip it.
                value_loss = 0.5 * (v - self._t(ret[i])).pow(2).mean()
                loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * value_loss
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = (self._t(old_logp[i]) - logp).mean()
                    clip_frac = ((ratio - 1).abs() > cfg.clip_eps).float().mean()
                stats.append(torch.stack([pg_loss, value_loss, entropy, approx_kl, clip_frac]).detach())
        s = torch.stack(stats).mean(0).cpu().tolist()
        return dict(pg_loss=s[0], value_loss=s[1], entropy=s[2], approx_kl=s[3], clip_frac=s[4])


# ---------------------------------------------------------------------------
# Submission interface: same as agent.py (load_policy(path) -> .actions, .reset(), .act(obs))
# ---------------------------------------------------------------------------

class PPOPolicy:
    def __init__(self, net: PPONet, actions, greedy: bool = False):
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


def save_policy(agent: PPOAgent, path, actions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'algo': 'ppo', 'state_dim': OBS_SHAPE, 'action_dim': agent.action_dim,
                'actions': validate_actions(actions), 'cfg': asdict(agent.cfg),
                'model_state_dict': agent.net.state_dict()}, path)


def load_policy(path, device: str = 'cpu', greedy: bool = False) -> PPOPolicy:
    """greedy=False (default) samples each action from the policy, as PPO-style policies are usually evaluated;
    the greedy argmax policy can get stuck repeating one action. verify.py seeds torch, so a sampled game is still
    repeatable for a given seed. greedy=True plays the most likely action."""
    loaded = torch.load(Path(path), map_location=device, weights_only=True)
    net = PPONet(int(loaded['action_dim'])).to(device)
    net.load_state_dict(loaded['model_state_dict'])
    net.eval()
    return PPOPolicy(net, loaded['actions'], greedy=greedy)


def init_from(agent: PPOAgent, path) -> list:
    """Resume a PPO checkpoint, or copy the CNN of a DDQN checkpoint (e.g. pretrained.pt). Returns the actions."""
    loaded = torch.load(Path(path), map_location=agent.device, weights_only=True)
    if loaded.get('algo') == 'ppo':
        agent.net.load_state_dict(loaded['model_state_dict'])
        print(f'Resumed PPO network from {path}')
    else:
        cnn = {k[len('cnn.'):]: v for k, v in loaded['online_state_dict'].items() if k.startswith('cnn.')}
        agent.net.cnn.load_state_dict(cnn)
        print(f'Copied the DDQN CNN encoder from {path}; heads start from scratch')
    actions = validate_actions(loaded['actions'])
    if len(actions) != agent.action_dim:
        raise ValueError(f'checkpoint has {len(actions)} actions, the agent was built with {agent.action_dim}')
    return actions


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(cfg: PPOConfig, total_steps: int, init=INIT, start=START, one_stage=ONE_STAGE, out_dir=OUT_DIR,
          eval_every=EVAL_EVERY, snapshot_every=SNAPSHOT_EVERY, subprocess=True, evaluate=True):
    actions = ACTIONS
    if init and Path(init).is_file():
        # Use the checkpoint's action set (it can differ from COURSE_MOVEMENT), as train.py does.
        actions = validate_actions(torch.load(Path(init), map_location='cpu', weights_only=True)['actions'])
    agent = PPOAgent(len(actions), cfg)
    if init and Path(init).is_file():
        init_from(agent, init)
    stages = list(TRAIN_STAGES or [start])
    env_kwargs = [dict(stages=stages[i::cfg.num_envs] or stages, seed=SEED * 1000 + i, one_stage=one_stage,
                       actions=actions) for i in range(cfg.num_envs)]
    for i, kw in enumerate(env_kwargs):
        print(f'env {i} start stages: {kw["stages"]}')
    envs = VecMario(cfg.num_envs, env_kwargs, subprocess=subprocess)
    R = Rollout(cfg)
    normalizer = RewardNormalizer(cfg.num_envs, cfg.gamma) if cfg.normalize_reward else None
    T, N = cfg.num_steps, cfg.num_envs

    obs = envs.reset()
    prev = np.zeros(N, np.int64)
    ep_return, ep_returns, ep_x = np.zeros(N), [], []
    train_log = CSVLog(Path(out_dir) / 'train_log.csv', TRAIN_LOG_COLS)
    eval_log = CSVLog(Path(out_dir) / 'eval_log.csv', EVAL_LOG_COLS)
    n_episodes = 0
    step, it, t0 = 0, 0, time.time()
    next_eval, next_snap = eval_every, snapshot_every
    try:
        while step < total_steps:
            it += 1
            agent.net.eval()
            for t in range(T):
                R.obs[t], R.prev[t] = obs, prev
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
                R.actions[t], R.log_probs[t], R.values[t], R.rewards[t] = action, logp, value, reward
                # A lost life is terminal for the value (lives are not in the observation), as in train.py.
                # ASSUMPTION: truncation is also treated as terminal (no bootstrap), for simplicity.
                R.dones[t] = (reset | life_lost).astype(np.float32)
                prev = np.where(reset, 0, action)
            with torch.no_grad():
                R.values[T] = agent.net(agent._t(obs), agent._t(prev))[1].cpu().numpy()
            R.advantages, R.returns = compute_gae(R.rewards, R.values, R.dones, cfg.gamma, cfg.gae_lambda)
            agent.net.train()
            s = agent.update(R)
            step += T * N

            if ep_returns:
                print(f'[step {step:>9}] iter {it} ep_return={np.mean(ep_returns[-20:]):8.1f} '
                      f'ep_max_x={np.mean(ep_x[-20:]):6.0f} pg={s["pg_loss"]:+.3f} vf={s["value_loss"]:.4f} '
                      f'ent={s["entropy"]:.3f} kl={s["approx_kl"]:.4f} clip={s["clip_frac"]:.3f} '
                      f'sps={step / (time.time() - t0):.0f}', flush=True)
            if evaluate and step >= next_eval:
                next_eval += eval_every
                agent.net.eval()
                e = play_game(PPOPolicy(agent.net, actions), actions)
                print(f'[eval {step:>9}] stages_cleared={e["stages_cleared"]} last_stage={e["last_stage"]} '
                      f'max_x={e["max_x"]} score={e["game_score"]} game_steps={e["steps"]}', flush=True)
                eval_log.write(step=step, stages_cleared=e['stages_cleared'], last_stage=e['last_stage'],
                               score=e['game_score'], distance=e['max_x'], game_steps=e['steps'])
            if step >= next_snap:
                next_snap += snapshot_every
                save_policy(agent, Path(out_dir) / f'step_{step:09d}.pt', actions)
    finally:
        envs.close()
        train_log.close()
        eval_log.close()
    return agent, actions


# ---------------------------------------------------------------------------
# Self-test: python ppo.py --selftest
# ---------------------------------------------------------------------------

def selftest():
    seed_everything(0)
    A = len(ACTIONS)
    net = PPONet(A)
    x = torch.randint(0, 256, (5, *OBS_SHAPE), dtype=torch.uint8)
    logits, v = net(x, torch.arange(5) % A)
    assert logits.shape == (5, A) and v.shape == (5,)
    print('PPONet shapes passed.')

    adv, ret = compute_gae(np.ones((3, 1), np.float32), np.zeros((4, 1), np.float32),
                           np.array([[0], [0], [1]], np.float32), 1.0, 1.0)
    assert np.allclose(ret[:, 0], [3, 2, 1]), ret
    print('GAE toy test passed.')

    cfg = PPOConfig(num_envs=2, num_steps=16, epochs=2, minibatches=2, device='cpu')
    agent, actions = train(cfg, total_steps=2 * 16 * 2, init=None, out_dir=Path('selftest_out'),
                           snapshot_every=10 ** 9, subprocess=True, evaluate=False)
    path = Path('selftest_out') / 'ppo.pt'
    save_policy(agent, path, actions)
    policy = load_policy(path)
    policy.reset()
    a = policy.act(np.zeros(OBS_SHAPE, np.uint8))
    assert type(a) is int and 0 <= a < len(policy.actions)
    print('PPO tiny training run + save/load passed.')
    for log, cols in (('train_log.csv', TRAIN_LOG_COLS), ('eval_log.csv', EVAL_LOG_COLS)):
        lines = (Path('selftest_out') / log).read_text().splitlines()
        assert lines[0].split(',') == cols, lines[:1]
        print(f'{log}: header ok, {len(lines) - 1} rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--total-steps', type=int, default=TOTAL_STEPS)
    parser.add_argument('--num-envs', type=int, default=PPOConfig.num_envs)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR, help='default: runs/ppo_s<seed>')
    parser.add_argument('--stages', choices=['random', 'start'], default='start',
                        help='random: every episode starts on a random stage from TRAIN_STAGES; '
                             'start: every episode starts at START (1-1) (default, final runs)')
    parser.add_argument('--lr', type=float, default=PPOConfig.lr, help='Adam learning rate')
    parser.add_argument('--gamma', type=float, default=PPOConfig.gamma,
                        help='discount, used by GAE and by the reward normalizer')
    parser.add_argument('--epochs', type=int, default=PPOConfig.epochs, help='PPO epochs per rollout')
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY, help='env steps between in-training evals')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        from mario_env import DEVICE
        SEED = args.seed
        if args.out_dir is None:
            args.out_dir = Path(f'runs/ppo_s{SEED}')
        if args.stages == 'start':
            TRAIN_STAGES = None   # train() then starts every episode at START
        seed_everything(SEED)
        config = PPOConfig(num_envs=args.num_envs, lr=args.lr, gamma=args.gamma, epochs=args.epochs, device=DEVICE)
        print(f'PPO config: {asdict(config)}, seed {SEED}, stages: {args.stages}, total_steps {args.total_steps}, '
              f'eval_every {args.eval_every}, out: {args.out_dir}', flush=True)
        agent, actions = train(config, args.total_steps, out_dir=args.out_dir, eval_every=args.eval_every)
        save_policy(agent, args.out_dir / 'final.pt', actions)
        print('Saved', (args.out_dir / 'final.pt').resolve())
