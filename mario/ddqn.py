"""Baseline agent: the HW6 Double DQN (Q-network, replay buffer, agent); the Q-network also receives the previous
action.

You may change this file or replace it with your own algorithm.
Check it with:  python ddqn.py   (runs the sanity checks at the bottom of this file)
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mario.mario_env import DEVICE


# ---------------------------------------------------------------------------
# Q-network
#
# A minimal CNN Q-network that also receives the previous action.
#
# The 4 stacked frames do not show which buttons are held, and in Mario holding A does not jump again: A must be
# released and pressed again. So the Q-network also receives the previous action, one-hot encoded and concatenated
# to the CNN features (this part is given in `QBranch`). At the start of an episode the previous action is 0 (NOOP).
#
# - inputs: frames of shape `(batch_size, C, H, W)`, expected to be `(batch_size, 4, 64, 84)`, and the previous
#   actions, shape `(batch_size,)`, integers in `[0, action_dim)`
# - output shape: `(batch_size, action_dim)`
# - two networks are built: `online` and `target`
# - `target` is initialized by copying the parameters of `online`
# - the parameters of `target` are frozen, so they are not updated by gradients
#
# `_build_cnn` (3 convolutional layers, each followed by a ReLU, then a flatten) and `_build_head`
# (2 fully connected layers with a ReLU between them and no activation after the last one).
#
# - First convolutional layer: 64 outputs, 8x8 filters, filters move by 4 pixels at a time
# - Second convolutional layer: 64 outputs, 4x4 filters, filters move by 2 pixels at a time
# - Third convolutional layer: 64 outputs, 2x2 filters, filters move by 1 pixel at a time
# - First fully connected layer: `in_features` inputs (CNN features + one-hot previous action), 512 outputs
# - Second fully connected layer: action_dim outputs
# ---------------------------------------------------------------------------

class QBranch(nn.Module):
    """One Q-network: CNN features of the frames, concatenated with the one-hot previous action, then the head."""

    def __init__(self, cnn: nn.Module, head: nn.Module, action_dim: int):
        super().__init__()
        self.cnn, self.head, self.action_dim = cnn, head, action_dim

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        prev = F.one_hot(prev_action, self.action_dim).to(x.dtype)
        return self.head(torch.cat([self.cnn(x), prev], dim=1))


class MarioQNet(nn.Module):
    def __init__(self, input_dim: tuple[int, int, int], action_dim: int):
        super().__init__()
        c, h, w = input_dim
        assert (h, w) == (64, 84), f"Expected spatial size 64x84, got {h}x{w}"

        self.online = self._build_branch(input_dim, action_dim)
        self.target = self._build_branch(input_dim, action_dim)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad = False

    def _build_branch(self, input_dim: tuple[int, int, int], action_dim: int) -> QBranch:
        cnn = self._build_cnn(input_dim[0])
        with torch.no_grad():
            n_features = cnn(torch.zeros(1, *input_dim)).shape[1]
        return QBranch(cnn, self._build_head(n_features + action_dim, action_dim), action_dim)

    def _build_cnn(self, c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, 64, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

    def _build_head(self, in_features: int, action_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )

    def forward(self, x: torch.Tensor, prev_action: torch.Tensor, model: str = "online") -> torch.Tensor:
        if model == "online":
            return self.online(x, prev_action)
        if model == "target":
            return self.target(x, prev_action)
        raise ValueError(f"Unknown model={model}")


# ---------------------------------------------------------------------------
# Replay Buffer
#
# A minimal replay buffer written by hand.
#
# - each transition must contain at least `state`, `prev_action`, `action`, `reward`, `next_state`, `done`
#   (`prev_action` is the action taken just before `state`; the action taken just before `next_state` is `action`)
# - the buffer keeps at most `capacity` transitions; when it is full, adding a transition drops the oldest one
# - `sample(batch_size, device)` draws `batch_size` stored transitions uniformly at random and returns the tensors
#   `(state, prev_action, action, reward, next_state, done)`, in this order, on `device`:
#   - `state`, `next_state`: uint8, shape `(batch_size, 4, 64, 84)`
#   - `prev_action`, `action`: int64, shape `(batch_size,)`
#   - `reward`, `done` (1.0 if the episode ended, else 0.0): float32, shape `(batch_size,)`
# ---------------------------------------------------------------------------

RECORD_DTYPE = np.dtype([('slot', np.int64), ('indices', np.int64, 8),
                         ('actions', np.int64, 2), ('scalars', np.float32, 2)])


class ReplayBuffer:
    def __init__(self, capacity: int, device: str = DEVICE):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity, self.device = capacity, torch.device(device)
        self.count = self.cursor = 0
        self.frames = torch.empty((capacity + 8, 64, 84), dtype=torch.uint8, device=device)
        self.refs = np.zeros(capacity + 8, np.int64)
        self.free = deque(range(capacity + 8))
        self.indices = np.empty((capacity, 8), np.int64)
        self.frame_indices = torch.empty((capacity, 8), dtype=torch.long, device=device)
        self.actions = torch.empty((capacity, 2), dtype=torch.uint8, device=device)
        self.scalars = torch.empty((capacity, 2), dtype=torch.float32, device=device)
        self.current = self.current_ids = None
        self.previous_actions = torch.arange(256, device=device)
        self.records = np.empty(capacity, dtype=RECORD_DTYPE)
        self.pending = set()

    def __len__(self) -> int:
        return self.count

    def _release(self, ids):
        for i in ids:
            self.refs[i] -= 1
            if self.refs[i] == 0:
                self.free.append(int(i))

    def _retain(self, ids):
        np.add.at(self.refs, ids, 1)

    def _write(self, frames):
        if len(self.free) < len(frames):
            extra = max(8, self.capacity // 100)
            old = len(self.frames)
            grown = torch.empty((old + extra, 64, 84), dtype=torch.uint8, device=self.device)
            grown[:old].copy_(self.frames)
            self.frames = grown
            self.refs = np.pad(self.refs, (0, extra))
            self.free.extend(range(old, old + extra))
        ids = np.array([self.free.popleft() for _ in frames], np.int64)
        uploaded = torch.as_tensor(frames).to(self.device)
        for i, frame in zip(ids, uploaded.unbind()):
            self.frames[int(i)].copy_(frame)
        return ids

    def observe(self, state):
        """Share the current device frames between action selection and storage."""
        state = np.asarray(state)
        if state.dtype != np.uint8:
            raise TypeError("replay observations must be uint8")
        if state.shape != (4, 64, 84):
            raise ValueError("replay observations must have shape (4, 64, 84)")
        if self.current is not None and np.array_equal(state, self.current):
            return self.current_ids
        if self.current is not None and np.array_equal(state[:3], self.current[1:]):
            ids = np.concatenate((self.current_ids[1:], self._write(state[3:])))
        else:
            ids = self._write(state)
        self._retain(ids)
        if self.current_ids is not None:
            self._release(self.current_ids)
        self.current, self.current_ids = state.copy(), ids
        return ids

    def action_inputs(self, state, prev_action):
        """Reuse stored frames and a device-side previous-action lookup."""
        ids = self.observe(state)
        stack = torch.stack([self.frames[int(i)] for i in ids]).unsqueeze(0)
        return stack, self.previous_actions[prev_action:prev_action + 1]

    def add(
        self,
        state: np.ndarray,
        prev_action: int,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        if not (0 <= int(prev_action) <= 255 and 0 <= int(action) <= 255):
            raise ValueError("replay actions must fit in uint8")
        state, next_state = np.asarray(state), np.asarray(next_state)
        if state.dtype != np.uint8 or next_state.dtype != np.uint8:
            raise TypeError("replay observations must be uint8")
        if state.shape != (4, 64, 84) or next_state.shape != (4, 64, 84):
            raise ValueError("replay observations must have shape (4, 64, 84)")
        slot = self.cursor
        if self.count == self.capacity:
            self._release(self.indices[slot])
        first = self.observe(state).copy()
        self._retain(first)
        second = self.observe(next_state).copy()
        self._retain(second)
        ids = np.concatenate((first, second))
        self.indices[slot] = ids
        self.records['slot'][slot] = slot
        self.records['indices'][slot] = ids
        self.records['actions'][slot] = (prev_action, action)
        self.records['scalars'][slot] = (reward, done)
        self.pending.add(slot)
        self.cursor = (slot + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def sample(self, batch_size: int, device: str = DEVICE):
        if self.records.dtype != RECORD_DTYPE:
            raise ValueError("replay records do not match RECORD_DTYPE")
        idx = np.random.randint(len(self), size=batch_size)
        start = self.cursor if self.count == self.capacity else 0
        # Send changed records and sample indices together, rather than one copy per field.
        changed = self.records[list(self.pending)]
        sample = ((idx + start) % self.capacity).astype(np.int64)
        packed = np.concatenate((changed.view(np.uint8), sample.view(np.uint8)))
        uploaded = torch.from_numpy(packed).to(self.device)
        records = uploaded[:changed.nbytes].reshape(len(changed), RECORD_DTYPE.itemsize)

        def field(name):
            dtype, offset = RECORD_DTYPE.fields[name]
            tensor_dtype = torch.from_numpy(np.empty(0, dtype=dtype.base)).dtype
            return records[:, offset:offset + dtype.itemsize].view(tensor_dtype).reshape(len(changed), *dtype.shape)

        slots = field('slot')
        self.frame_indices[slots] = field('indices')
        self.actions[slots] = field('actions').to(torch.uint8)
        self.scalars[slots] = field('scalars')
        self.pending.clear()
        slots = uploaded[changed.nbytes:].view(torch.int64)
        ids = self.frame_indices[slots]
        states = self.frames[ids]
        actions = self.actions[slots].long()
        scalars = self.scalars[slots]
        return tuple(t.to(device) for t in (states[:, :4], actions[:, 0], actions[:, 1],
                                            scalars[:, 0], states[:, 4:], scalars[:, 1]))


# ---------------------------------------------------------------------------
# DDQN core
#
# Given that
# - the online network chooses argmax_a Q_online(s', a)
# - the target network evaluates the value of that chosen action
# the target is
#
#     a' = argmax_a Q_online(s', a)
#     NEWVALUE_target^DDQN = r + (1 - d) * gamma * Q_target(s', a')
#
# where `d` is the done indicator.
# ---------------------------------------------------------------------------

def ddqn_target_from_q_values(
    reward: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    next_q_online: torch.Tensor,
    next_q_target: torch.Tensor,
) -> torch.Tensor:
    best_action = next_q_online.argmax(dim=1, keepdim=True)
    next_q = next_q_target.gather(1, best_action).squeeze(1)
    return reward + (1.0 - done) * gamma * next_q


# ---------------------------------------------------------------------------
# Agent design
#
# Epsilon-greedy action selection in `DDQNAgent.select_action`: with probability `eps` return an action
# drawn uniformly at random, otherwise the action with the largest online Q-value.
#
# - inputs: `state`, a numpy array of shape `(4, 64, 84)`, and `prev_action`, an int
# - the network expects batched tensors on `self.cfg.device`: frames uint8 of shape `(1, 4, 64, 84)` and previous
#   actions int64 of shape `(1,)`
# - return a Python `int`
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    gamma: float = 0.90
    lr: float = 3e-4
    batch_size: int = 32
    buffer_capacity: int = 15000
    min_buffer_size: int = 32
    learn_every: int = 1
    sync_every: int = 10000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: float = 0.99995
    grad_clip: float = 10.0
    device: str = DEVICE


class DDQNAgent:
    def __init__(self, state_dim: tuple[int, int, int], action_dim: int, cfg: AgentConfig):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cfg = cfg

        self.net = MarioQNet(state_dim, action_dim).to(cfg.device)
        self.buffer = ReplayBuffer(cfg.buffer_capacity, cfg.device)
        self.optimizer = torch.optim.Adam(self.net.online.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.num_updates = 0

    def epsilon(self, step: int) -> float:
        eps = self.cfg.eps_start * (self.cfg.eps_decay ** max(0, int(step)))
        return float(max(self.cfg.eps_end, eps))

    @torch.no_grad()
    def select_action(self, state: np.ndarray, prev_action: int, step: int, exploit_only: bool = False) -> int:
        eps = 0.0 if exploit_only else self.epsilon(step)
        if np.random.rand() < eps:
            return int(np.random.randint(self.action_dim))
        state_t, prev_t = self.buffer.action_inputs(state, prev_action)
        action = self.net(state_t, prev_t, model="online").argmax(dim=1).to(torch.uint8)
        return int(action.item())

    def td_estimate(self, state: torch.Tensor, prev_action: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q = self.net(state, prev_action, model="online")
        return q.gather(1, action.unsqueeze(1)).squeeze(1)

    @torch.no_grad()
    def td_target(self, reward: torch.Tensor, next_state: torch.Tensor, action: torch.Tensor,
                  done: torch.Tensor) -> torch.Tensor:
        # The previous action of `next_state` is `action`.
        next_q_online = self.net(next_state, action, model="online")
        next_q_target = self.net(next_state, action, model="target")
        return ddqn_target_from_q_values(reward, done, self.cfg.gamma, next_q_online, next_q_target)

    def update_online(self, td_est: torch.Tensor, td_tgt: torch.Tensor) -> torch.Tensor:
        loss = self.loss_fn(td_est, td_tgt)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.online.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        return loss.detach()

    def sync_target(self) -> None:
        self.net.target.load_state_dict(self.net.online.state_dict())

    def store(self, state, prev_action, action, reward, next_state, done) -> None:
        self.buffer.add(state, prev_action, action, reward, next_state, done)

    def learn(self) -> dict[str, float] | None:
        if len(self.buffer) < max(self.cfg.min_buffer_size, self.cfg.batch_size):
            return None

        state, prev_action, action, reward, next_state, done = self.buffer.sample(self.cfg.batch_size,
                                                                                  device=self.cfg.device)
        td_est = self.td_estimate(state, prev_action, action)
        td_tgt = self.td_target(reward, next_state, action, done)
        loss = self.update_online(td_est, td_tgt)

        self.num_updates += 1
        if self.num_updates % self.cfg.sync_every == 0:
            self.sync_target()

        metrics = torch.stack((loss, td_est.mean().detach(), td_tgt.mean()))
        return dict(zip(("loss", "q_mean", "target_mean"), metrics.cpu().tolist()))


# ---------------------------------------------------------------------------
# Sanity checks:  python ddqn.py  (four `passed` lines)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from mario.mario_env import COURSE_MOVEMENT as TRAIN_ACTIONS
    from mario.mario_env import seed_everything

    seed_everything(42)  # only makes these checks repeatable

    # Q-network
    dummy = torch.randint(0, 256, (8, 4, 64, 84), dtype=torch.uint8)
    dummy_prev = torch.arange(8) % len(TRAIN_ACTIONS)
    net = MarioQNet((4, 64, 84), action_dim=len(TRAIN_ACTIONS))
    with torch.no_grad():
        q_online = net(dummy, dummy_prev, model="online")
        q_target = net(dummy, dummy_prev, model="target")
    assert q_online.shape == (8, len(TRAIN_ACTIONS)), f"Expected (8, {len(TRAIN_ACTIONS)}), got {q_online.shape}"
    assert q_target.shape == (8, len(TRAIN_ACTIONS)), f"Expected (8, {len(TRAIN_ACTIONS)}), got {q_target.shape}"
    assert (q_online < 0).any(), "Q-values are never negative: there must be no activation after the last layer."
    assert all(not p.requires_grad for p in net.target.parameters()), "Target network should be frozen."
    print("MarioQNet sanity check passed.")

    # Replay buffer: transition i has state i, next_state i+1, prev_action (i+1)%2, action i%2, reward i
    def add_transition(buffer, i):
        s = np.full((4, 64, 84), i, dtype=np.uint8)
        ns = np.full((4, 64, 84), i + 1, dtype=np.uint8)
        buffer.add(s, (i + 1) % 2, i % 2, float(i), ns, i % 3 == 0)

    buffer = ReplayBuffer(capacity=10)
    for i in range(6):
        add_transition(buffer, i)
    assert len(buffer) == 6, f"Expected len(buffer)=6, got {len(buffer)}"
    state, prev_action, action, reward, next_state, done = buffer.sample(batch_size=4, device="cpu")
    assert state.shape == (4, 4, 64, 84), f"Unexpected state shape: {state.shape}"
    assert next_state.shape == (4, 4, 64, 84), f"Unexpected next_state shape: {next_state.shape}"
    assert prev_action.shape == (4,), f"Unexpected prev_action shape: {prev_action.shape}"
    assert action.shape == (4,), f"Unexpected action shape: {action.shape}"
    assert reward.shape == (4,), f"Unexpected reward shape: {reward.shape}"
    assert done.shape == (4,), f"Unexpected done shape: {done.shape}"
    for t in (state, next_state):
        assert t.dtype == torch.uint8
    for name, t in (("reward", reward), ("done", done)):
        assert t.dtype == torch.float32, f"{name} should be float32, got {t.dtype}"
    for name, t in (("prev_action", prev_action), ("action", action)):
        assert t.dtype == torch.int64, f"{name} should be int64, got {t.dtype}"
    i = reward.long()
    assert torch.equal(state[:, 0, 0, 0].long(), i), "state does not match the sampled transitions"
    assert torch.equal(next_state[:, 0, 0, 0].long(), i + 1), "next_state does not match the sampled transitions"
    assert torch.equal(prev_action, (i + 1) % 2), "prev_action does not match the sampled transitions"
    assert torch.equal(action, i % 2), "action does not match the sampled transitions"
    assert torch.equal(done, (i % 3 == 0).float()), "done does not match the sampled transitions"
    for i in range(6, 12):
        add_transition(buffer, i)
    assert len(buffer) == 10, f"The buffer should keep at most capacity=10 transitions, got {len(buffer)}"
    reward = buffer.sample(batch_size=64, device="cpu")[3]
    assert reward.min() >= 2, "When the buffer is full, adding a transition should drop the oldest one"
    print("ReplayBuffer sanity check passed.")

    # DDQN target
    reward = torch.tensor([2.0, -1.0])
    done = torch.tensor([0.0, 1.0])
    next_q_online = torch.tensor([[3.0, 5.0], [7.0, 1.0]])
    next_q_target = torch.tensor([[10.0, 1.0], [2.0, 8.0]])
    target = ddqn_target_from_q_values(reward, done, 0.9, next_q_online, next_q_target)
    expected = torch.tensor([2.0 + 0.9 * 1.0, -1.0])
    assert torch.allclose(target, expected), f"Expected {expected}, got {target}"
    print("DDQN target toy test passed.")

    # Agent
    cfg = AgentConfig()
    agent = DDQNAgent(state_dim=(4, 64, 84), action_dim=len(TRAIN_ACTIONS), cfg=cfg)
    assert agent.epsilon(0) >= agent.epsilon(10_000) >= agent.epsilon(60_000) >= cfg.eps_end
    for p in agent.net.online.parameters():
        with torch.no_grad():
            p.add_(torch.randn_like(p) * 0.01)
    agent.sync_target()
    for p_online, p_target in zip(agent.net.online.parameters(), agent.net.target.parameters()):
        assert torch.allclose(p_online, p_target), "target should match online after sync"
    state = np.random.randint(0, 256, (4, 64, 84), dtype=np.uint8)
    for prev in range(agent.action_dim):
        greedy = agent.select_action(state, prev, step=0, exploit_only=True)
        assert type(greedy) is int and 0 <= greedy < agent.action_dim, f"Expected a Python int action, got {greedy!r}"
        with torch.no_grad():
            q = agent.net(torch.as_tensor(state, device=cfg.device).unsqueeze(0),
                          torch.tensor([prev], device=cfg.device))
        assert greedy == int(q.argmax(dim=1).item()), \
            "With exploit_only=True, return the argmax of the online Q-values of (state, prev_action)"
    explored = {agent.select_action(state, 2, step=0) for _ in range(200)}  # epsilon is 1 at step 0
    assert explored == set(range(agent.action_dim)), f"With epsilon 1 every action should appear, got {sorted(explored)}"
    for i in range(cfg.batch_size):
        agent.store(np.random.randint(0, 256, (4, 64, 84), dtype=np.uint8), i % agent.action_dim, (i + 1) % agent.action_dim,
                    1.0, np.random.randint(0, 256, (4, 64, 84), dtype=np.uint8), i % 5 == 0)
    out = agent.learn()
    assert out is not None and np.isfinite(out["loss"]), f"learn() should return a finite loss, got {out}"
    print("Agent sanity checks passed.")
