"""Mario environment for the final project.

make_env(start=...) builds the training environment; play_game(...) plays one evaluation game.
Observations are uint8 arrays of shape (4, 64, 84); the model divides by 255.
"""
import random

import numpy as np
from nes_py.course_state import CourseFrameStack, get_emulator
from nes_py.fastmario import COURSE_MOVEMENT, FastMarioEnv

NUM_STAGES = 32


def seed_everything(seed: int = 42) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def __getattr__(name):
    # DEVICE is computed on first use, so verify.py can hide the GPU first.
    if name == 'DEVICE':
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    raise AttributeError(name)


def validate_actions(actions):
    allowed = {'NOOP', 'right', 'left', 'down', 'up', 'A', 'B'}
    if not isinstance(actions, (list, tuple)) or not actions:
        raise ValueError('actions must be a nonempty list of button combinations')
    for buttons in actions:
        if not isinstance(buttons, (list, tuple)) or any(b not in allowed for b in buttons):
            raise ValueError(f'invalid buttons (start and select are not allowed): {buttons}')
    return [list(b) for b in actions]


def parse_stage(stage: str) -> tuple[int, int]:
    world, level = (int(v) for v in stage.split('-'))
    return world, level


def make_env(start: str = '1-1', one_stage: bool = False, actions=None,
             frame_stack: int = 4, shaped: bool = True, *, skip_animations: bool = True,
             render_mode: str | None = None):
    """start: the stage where every episode starts, e.g. '1-3'.
    one_stage=False: the game goes on through the next stages until game over (3 lives), and the next episode
    starts again at `start`. one_stage=True: the episode ends at the flag or at the first death.
    shaped=False turns off the training-only reward bonuses and the stall kill."""
    actions = validate_actions(COURSE_MOVEMENT if actions is None else actions)
    target = None if start == '1-1' and not one_stage else parse_stage(start)
    env = FastMarioEnv(actions=actions, target=target,
                       native_grayscale=True, native_resize=True, skip_hidden_pixels=render_mode is None,
                       native_frameskip=True, course_reward=True, shaped=shaped, uint8_observation=True,
                       skip_animations=skip_animations, render_mode=render_mode, fast_ppu=True)
    if target and not one_stage:
        # The start state was saved at `start` while building the env; without a target the game plays on.
        base = env.unwrapped
        base._target_world = base._target_stage = base._target_area = None
    return CourseFrameStack(env, stack_size=frame_stack, padding_type='reset')


def current_life(env) -> int:
    return get_emulator(env).life


class StageTracker:
    """Counts cleared stages and the furthest x reached in the current stage."""

    def __init__(self, info=None):
        self.cleared, self.stage, self.max_x = 0, 0, 0
        if info is not None:
            self.stage = (int(info['world']) - 1) * 4 + int(info['stage']) - 1
        self.finished = False
        self._completion_blocked = False
        self._completed = set()
        self._previous_x = self._pending_x = None

    def _x(self, info: dict) -> int:
        # x_pos can jump for one frame during a stage change; accept a jump over 20 px only if the next frame agrees.
        raw_x = int(info['x_pos'])
        x = max(0, raw_x - 65536 if raw_x >= 32768 else raw_x)
        pending, self._pending_x = self._pending_x, None
        if pending is not None and raw_x < 32768 and abs(x - pending) <= 20:
            x = max(x, pending)
        elif self._previous_x is not None and x - self._previous_x > 20:
            self._pending_x, x = x, self._previous_x
        self._previous_x = x
        return x

    def update(self, info: dict) -> None:
        stage = (int(info['world']) - 1) * 4 + int(info['stage']) - 1
        entered = stage != self.stage
        if entered:
            # A transition to the next stage can omit the completion frame.
            if stage == self.stage + 1 or (self.stage == NUM_STAGES - 1 and stage == 0):
                self._completed.add(self.stage)
                self.finished = self.stage == NUM_STAGES - 1
            self.stage, self.max_x = stage, 0
            self._previous_x = self._pending_x = None
            self._completion_blocked = bool(info.get('flag_get', False))
        if not info.get('flag_get', False):
            self._completion_blocked = False
        if info.get('flag_get', False) and not entered and not self._completion_blocked:
            self._completed.add(self.stage)
            self.finished = self.stage == NUM_STAGES - 1
        self.cleared = len(self._completed)
        self.max_x = max(self.max_x, self._x(info))

    def stage_name(self) -> str:
        return f'{self.stage // 4 + 1}-{self.stage % 4 + 1}'


def play_game(policy, actions, *, skip_animations: bool = True) -> dict:
    """Play from 1-1 until game over or completion of 8-4.
    policy.act receives the uint8 (4, 64, 84) observation and returns an index into `actions`."""
    actions = validate_actions(actions)
    env = make_env(actions=actions, shaped=False, skip_animations=skip_animations)
    try:
        return run_game(env, policy, actions)
    finally:
        env.close()


def run_game(env, policy, actions) -> dict:
    """Run a policy in an evaluation environment; the caller owns the environment."""
    obs, info = env.reset()
    policy.reset()
    tracker, steps, done = StageTracker(info), 0, False
    while not done and not tracker.finished:
        action = int(policy.act(np.asarray(obs)))
        if not 0 <= action < len(actions):
            raise ValueError(f'action {action} is not in [0, {len(actions)})')
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        tracker.update(info)
        steps += 1
    return {'stages_cleared': tracker.cleared, 'game_score': int(info['score']),
            'last_stage': tracker.stage_name(), 'max_x': tracker.max_x, 'steps': steps}


if __name__ == '__main__':
    env = make_env()
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(1)
    assert obs.shape == (4, 64, 84) and obs.dtype == np.uint8
    env.close()
    for one_stage in (False, True):
        env = make_env(start='1-3', one_stage=one_stage)
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(1)
        assert (info['world'], info['stage']) == (1, 3), info
        env.close()
    print('MARIO_ENV_OK')
