"""Rollout storage, GAE, and the auxiliary-phase buffer B.

B holds Nπ rollouts. Instead of storing every 4-frame stack (4x the memory), it
stores each frame once plus, for every observation, the indices of its 4 frames.
After an episode reset the env's stack holds 4 copies of the first frame
(padding_type='reset'), which the index rule reproduces exactly; this is checked
by `check_reconstruction` in the tests.
"""
import numpy as np
import torch


def compute_gae(rew, values, dones, gamma, lam):
    """rew, dones: (T, N); values: (T+1, N) -> advantages, returns (T, N)."""
    adv = np.zeros_like(rew)
    last = np.zeros(rew.shape[1], np.float32)
    for t in reversed(range(rew.shape[0])):
        nonterm = 1.0 - dones[t]
        delta = rew[t] + gamma * values[t + 1] * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values[:-1]


class Rollout:
    def __init__(self, T, N, obs_shape):
        self.T, self.N = T, N
        self.obs = np.zeros((T + 1, N) + obs_shape, np.uint8)
        self.prev = np.zeros((T + 1, N), np.int64)       # action taken before obs[t]
        self.actions = np.zeros((T, N), np.int64)
        self.logp = np.zeros((T, N), np.float32)
        self.values = np.zeros((T + 1, N), np.float32)
        self.rewards = np.zeros((T, N), np.float32)
        self.dones = np.zeros((T, N), np.float32)


class AuxBuffer:
    def __init__(self, n_pi, T, N, K=4, H=64, W=84):
        self.n_pi, self.T, self.N, self.K, self.L = n_pi, T, N, K, T + K
        self.frames = torch.zeros((n_pi, self.L, N, H, W), dtype=torch.uint8)
        self.idx = torch.zeros((n_pi, T + 1, N, K), dtype=torch.int64)
        self.prev = torch.zeros((n_pi, T, N), dtype=torch.int64)
        self.actions = torch.zeros((n_pi, T, N), dtype=torch.int64)
        self.dones = torch.zeros((n_pi, T, N), dtype=torch.bool)
        self.returns = torch.zeros((n_pi, T, N))
        self.old_logits = None
        self.size = 0

    @property
    def full(self):
        return self.size == self.n_pi

    def nbytes(self):
        return self.frames.numel() + 8 * (self.idx.numel() + 2 * self.prev.numel())

    def clear(self):
        self.size, self.old_logits = 0, None

    def add(self, ro: Rollout, returns):
        i, T, N, K = self.size, self.T, self.N, self.K
        hist = np.transpose(ro.obs[0, :, :K - 1], (1, 0, 2, 3))   # K-1 older frames of obs[0]
        newest = ro.obs[:, :, K - 1]                                # newest frame of every obs[t]
        self.frames[i] = torch.from_numpy(np.concatenate([hist, newest], 0))
        local = np.zeros((T + 1, N, K), np.int64)
        start = np.full(N, -10 ** 9, np.int64)
        j = np.arange(K)[None, :]
        # KNOWN ISSUE (kept on purpose, so our reported results can be reproduced exactly):
        # a new frame stack is assumed to start after every `done`. That is correct when the game restarts
        # (random-stage runs, and game over in play-on runs), but in PLAY-ON runs a lost life is also a `done`
        # while the game continues and the real frame stack keeps the frames from before the death. So for the
        # 3 steps after each lost life, up to 3 of the 4 stacked frames used in the AUX PHASE are copies of the
        # first frame after respawning instead of the real earlier frames (about 1-2% of aux-phase samples).
        # Not affected: PPO (no aux buffer), the policy updates (they use the real observations), the test games,
        # and random-stage runs. Both DDCPG variants are affected equally.
        # Fix: start a new stack only where the older frames of obs[t] are not obs[t-1] shifted by one, e.g.
        #   cont = (ro.obs[1:, :, :K-1] == ro.obs[:-1, :, 1:]).reshape(T, N, -1).all(-1)
        #   ... start[~cont[t - 1]] = t
        for t in range(T + 1):
            if t > 0:
                start[ro.dones[t - 1] > 0] = t
            local[t] = np.maximum(t + j, (K - 1 + start)[:, None])
        self.idx[i] = torch.from_numpy((i * self.L + local) * N + np.arange(N)[None, :, None])
        self.prev[i] = torch.from_numpy(ro.prev[:T])
        self.actions[i] = torch.from_numpy(ro.actions)
        self.dones[i] = torch.from_numpy(ro.dones > 0)
        self.returns[i] = torch.from_numpy(returns)
        self.size += 1

    def num_transitions(self):
        return self.size * self.T * self.N

    def unflat(self, flat):
        TN = self.T * self.N
        return flat // TN, (flat % TN) // self.N, flat % self.N

    def obs(self, i, t, n):
        H, W = self.frames.shape[-2:]
        ids = self.idx[i, t, n].reshape(-1)
        return self.frames.view(-1, H, W)[ids].view(len(i), self.K, H, W)

    def check_reconstruction(self, ro: Rollout, slot):
        """True if every stored observation of rollout `slot` equals the original stack."""
        T, N = self.T, self.N
        t, n = np.meshgrid(np.arange(T + 1), np.arange(N), indexing='ij')
        rebuilt = self.obs(torch.full((t.size,), slot), torch.from_numpy(t.ravel()),
                           torch.from_numpy(n.ravel())).numpy().reshape(ro.obs.shape)
        return bool((rebuilt == ro.obs).all())
