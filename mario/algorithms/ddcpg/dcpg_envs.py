"""Parallel training environments built on the professor's mario_env.make_env.

Each logical env is a "multi-stage" env: on every reset it picks a stage from the
training list and plays that one stage (one_stage=True: the episode ends at the flag
or at the first death). This is the paper's multi-environment setting: many visually
different levels that share the same dynamics. The professor's training reward is
used unchanged (dx - time - death, +500 per cleared stage, stall kill after 15 steps).

One emulator per stage is kept in each env (32 emulators cost ~45 MB and ~2 s to
build), so switching stage on reset is free. Envs run in subprocesses, several per
process, and auto-reset.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

ALL_STAGES = [f'{w}-{s}' for w in range(1, 9) for s in range(1, 5)]


def parse_stages(spec: str) -> list[str]:
    """'all' | '1-1,1-2' | '1-1:2-4' (inclusive range in game order) | mixtures."""
    out = []
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if tok == 'all':
            out += ALL_STAGES
        elif ':' in tok:
            a, b = tok.split(':')
            out += ALL_STAGES[ALL_STAGES.index(a):ALL_STAGES.index(b) + 1]
        else:
            assert tok in ALL_STAGES, f'unknown stage {tok}'
            out.append(tok)
    return list(dict.fromkeys(out))


class MultiStageEnv:
    def __init__(self, stages, seed, actions, play_on=False):
        self.stages, self.actions, self.play_on = list(stages), actions, play_on
        self.rng = np.random.default_rng(seed)
        self.envs, self.env, self.stage = {}, None, None

    def _get(self, stage):
        if stage not in self.envs:
            from mario_env import make_env
            self.envs[stage] = make_env(start=stage, one_stage=True, actions=self.actions)
        return self.envs[stage]

    def reset(self):
        if self.play_on:
            return self._reset_play_on()
        self.stage = self.stages[int(self.rng.integers(len(self.stages)))]
        self.env = self._get(self.stage)
        obs, info = self.env.reset()
        self.ret, self.len, self.xmax = 0.0, 0, int(info.get('x_pos', 0))
        return np.asarray(obs)

    # --- play-on mode: exactly the professor's train.py / verify.py situation -------------
    # Every episode starts at 1-1 and goes on through the next stages until game over
    # (3 lives). A lost life ends the trajectory for learning (done=True, as train.py stores
    # it as terminal because lives are not in the observation) but the game continues.
    def _reset_play_on(self):
        from mario_env import StageTracker
        if self.env is None:
            from mario_env import make_env
            self.env = make_env(start='1-1', one_stage=False, actions=self.actions)
        obs, info = self.env.reset()
        from dcpg_eval import DistanceCounter
        self.tracker, self.dist = StageTracker(info), DistanceCounter()
        self.ret, self.len = 0.0, 0
        return np.asarray(obs)

    def _step_play_on(self, action):
        from mario_env import current_life
        life_before = current_life(self.env)
        obs, r, term, trunc, info = self.env.step(int(action))
        life_after = current_life(self.env)
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        self.dist.update(self.tracker, info)
        self.ret += float(r)
        self.len += 1
        over = bool(term or trunc or self.tracker.finished)
        out = {}
        if over:
            out['episode'] = dict(r=self.ret, l=self.len, x=self.tracker.max_x, stage=self.tracker.stage_name(),
                                  clear=self.tracker.cleared, stall=bool(info.get('killed_by_stall', False)),
                                  dist=self.dist.total(self.tracker), score=int(info.get('score', 0)))
            obs = self._reset_play_on()
        return np.asarray(obs), float(r), bool(over or life_lost), out

    def step(self, action):
        if self.play_on:
            return self._step_play_on(action)
        obs, r, term, trunc, info = self.env.step(int(action))
        self.ret += float(r)
        self.len += 1
        self.xmax = max(self.xmax, int(info.get('x_pos', 0)))
        done = bool(term or trunc)
        out = {}
        if done:
            out['episode'] = dict(r=self.ret, l=self.len, x=self.xmax, stage=self.stage,
                                  clear=int(info.get('stages_cleared', 0)) > 0,
                                  stall=bool(info.get('killed_by_stall', False)),
                                  dist=self.xmax, score=int(info.get('score', 0)))
            obs = self.reset()
        return np.asarray(obs), float(r), done, out

    def close(self):
        for e in self.envs.values():
            e.close()
        if self.play_on and self.env is not None:
            self.env.close()


def _worker(remote, kws):
    envs = [MultiStageEnv(**kw) for kw in kws]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'reset':
                remote.send(np.stack([e.reset() for e in envs]))
            elif cmd == 'step':
                res = [e.step(a) for e, a in zip(envs, data)]
                o, r, d, i = zip(*res)
                remote.send((np.stack(o), np.array(r, np.float32), np.array(d, np.bool_), list(i)))
            elif cmd == 'close':
                for e in envs:
                    e.close()
                remote.close()
                return
    except (KeyboardInterrupt, EOFError):
        pass


class VecEnv:
    def __init__(self, stages, num_envs, seed, actions, num_workers=None, play_on=False):
        num_workers = max(1, min(num_envs, num_workers or mp.cpu_count()))
        ctx = mp.get_context('spawn')
        chunks = np.array_split(np.arange(num_envs), num_workers)
        self.num_envs, self.remotes, self.procs, self.sizes = num_envs, [], [], []
        for ch in chunks:
            kws = [dict(stages=stages, seed=seed * 10007 + int(i), actions=actions, play_on=play_on) for i in ch]
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, kws), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
            self.sizes.append(len(ch))

    def reset(self):
        for r in self.remotes:
            r.send(('reset', None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step(self, actions):
        i = 0
        for r, n in zip(self.remotes, self.sizes):
            r.send(('step', actions[i:i + n]))
            i += n
        o, rw, d, inf = [], [], [], []
        for r in self.remotes:
            a, b, c, e = r.recv()
            o.append(a); rw.append(b); d.append(c); inf += e
        return np.concatenate(o), np.concatenate(rw), np.concatenate(d), inf

    def close(self):
        for r in self.remotes:
            try:
                r.send(('close', None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


class RewardNormalizer:
    """Divide rewards by the running std of the discounted return (PPO/PPG Procgen practice)."""

    def __init__(self, num_envs, gamma, clip=10.0):
        self.gamma, self.clip = gamma, clip
        self.ret = np.zeros(num_envs)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, rew, done):
        self.ret = self.ret * self.gamma + rew
        bm, bv, bc = self.ret.mean(), self.ret.var(), self.ret.size
        d, tot = bm - self.mean, self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot
        self.ret[done] = 0.0
        return np.clip(rew / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)
