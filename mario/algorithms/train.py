"""Train the HW6 Double DQN: each episode starts at START (default 1-1) and goes on, stage after stage, until game
over. By default training continues from pretrained.pt. Change anything in this file.

Run:  python train.py        outputs in submission/: step_XXXXXXX.pt, final.pt
Then: python verify.py submission/final.pt
"""
from pathlib import Path

import numpy as np
import torch

from mario.agent import ACTIONS, GreedyPolicy, load_agent, save_policy
from mario.ddqn import AgentConfig, DDQNAgent
from mario.mario_env import DEVICE, current_life, make_env, play_game, seed_everything

CONFIG = AgentConfig(
    gamma=0.9,
    lr=2.5e-4,
    batch_size=32,
    buffer_capacity=30_000,
    min_buffer_size=5_000,
    learn_every=1,
    sync_every=2_000,
    eps_start=0.1,        # 1.0 when training from scratch (INIT = None)
    eps_end=0.05,
    eps_decay=0.99999,
    grad_clip=10.0,
    device=DEVICE,
)
INIT = "pretrained.pt"    # None = random initial weights
START = "1-1"             # stage where every training episode starts, e.g. "1-3"
ONE_STAGE = False         # True: an episode is one stage (ends at the flag or death); False: play on until game over
TOTAL_STEPS = 1_000_000
SEED = 2
EVAL_EVERY = 50_000
SNAPSHOT_EVERY = 50_000
OUT_DIR = Path("submission")


def train_agent(cfg: AgentConfig, total_steps: int):
    if INIT:
        agent, actions = load_agent(INIT, cfg, device=cfg.device)
    else:
        agent, actions = DDQNAgent((4, 64, 84), len(ACTIONS), cfg), ACTIONS
    env = make_env(start=START, one_stage=ONE_STAGE, actions=actions)
    obs, info = env.reset()
    state, prev_action = np.asarray(obs), 0
    logs = {"step": [], "stages_cleared": [], "max_x": []}

    for step in range(1, total_steps + 1):
        action = agent.select_action(state, prev_action, step=step)
        life_before = current_life(env)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = np.asarray(obs)
        life_after = current_life(env)
        # A lost life is stored as terminal: the lives are not in the observation.
        life_lost = life_after != life_before and (life_after == 255 or life_after < life_before)
        agent.store(state, prev_action, action, reward, next_state, terminated or life_lost)
        state, prev_action = next_state, action

        if step % cfg.learn_every == 0:
            agent.learn()
        if terminated or truncated:
            obs, info = env.reset()
            state, prev_action = np.asarray(obs), 0

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                e = play_game(GreedyPolicy(agent, actions), actions)
            for key in logs:
                logs[key].append(step if key == "step" else e[key])
            print(f"[step {step:>7}] stages_cleared={e['stages_cleared']} last_stage={e['last_stage']} "
                  f"max_x={e['max_x']} game_steps={e['steps']}", flush=True)
        if step % SNAPSHOT_EVERY == 0:
            save_policy(agent, OUT_DIR / f"step_{step:07d}.pt", actions)

    env.close()
    return agent, actions, logs


if __name__ == "__main__":
    seed_everything(SEED)
    agent, actions, logs = train_agent(CONFIG, TOTAL_STEPS)
    save_policy(agent, OUT_DIR / "final.pt", actions)
    print("Saved", (OUT_DIR / "final.pt").resolve())
