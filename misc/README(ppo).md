# Super Mario Bros: PPO agent (CS-224 final project)

Plain PPO (Schulman et al., 2017) used as the baseline for our DCPG study (Moon et al., NeurIPS 2022).
One shared network: the DDQN-style CNN from the course code (initialised from `pretrained.pt`), whose
features plus a one-hot of the previous action feed a policy head and a value head. Settings follow the PPO
baseline of the DCPG paper where they fit Mario.

## Files

| File | Description |
|---|---|
| `ppo.py` | PPO training script (the one that produced the checkpoints below) and its `load_policy`. |
| `agent.py` | Submission interface: `load_policy(path)` returns an object with `.actions`, `.reset()`, `.act(obs)`. |
| `verify.py` | Plays one game from 1-1 and prints stages cleared and the game score (course verifier). |
| `mario_env.py` | Course environment, unchanged (version 1.1). |
| `pretrained.pt` | Course DDQN checkpoint; its CNN initialises the PPO network at the start of training. |
| `checkpoints/ppo_seed{2,3,4}.pt` | Final policies after 5M environment steps, one per training seed. |

The policy samples each action from its action distribution (it is not greedy). `verify.py` seeds torch, so a
given checkpoint always plays the same game.

## Requirements

Python 3.13 with the course packages:

```sh
uv venv --python 3.13
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
```

`wheels/` is the folder of nes-py wheels shipped with the course project (version 1.1).

## Evaluate the trained models

Run from this folder. One command per training seed:

```sh
python verify.py checkpoints/ppo_seed2.pt
python verify.py checkpoints/ppo_seed3.pt
python verify.py checkpoints/ppo_seed4.pt
```

`python verify.py` with no argument evaluates `checkpoints/ppo_seed2.pt`. Each run prints:

```
STAGES CLEARED: <n>
GAME SCORE: <score>
```

Output we got on CPU:

| Checkpoint | Stages cleared | Game score |
|---|---|---|
| `ppo_seed2.pt` | 3 | 49450 |
| `ppo_seed3.pt` | 2 | 36300 |
| `ppo_seed4.pt` | 2 | 35650 |

## Train

```sh
python ppo.py --seed 2      # repeat with --seed 3 and --seed 4
```

The defaults are the final-run settings, so no other flags are needed: 5M environment steps, 8 parallel
environments, 256 steps per environment per rollout, Adam lr 5e-4, gamma 0.999, GAE lambda 0.95, clip 0.2,
entropy 0.01, value coefficient 0.5, 3 epochs x 8 minibatches per rollout, reward normalisation. Every training
episode starts at 1-1 and plays on into the next stages until game over. A GPU is used when available.

Outputs go to `runs/ppo_s<seed>/`: `final.pt`, snapshots every 1M steps, `train_log.csv` (one row per episode)
and `eval_log.csv` (one sampled game from 1-1 every 100k steps). Evaluate a new run with
`python verify.py runs/ppo_s2/final.pt`.

`python ppo.py --selftest` runs quick shape and tiny-training checks. `python ppo.py --help` lists the options
(`--total-steps`, `--num-envs`, `--lr`, `--gamma`, `--epochs`, `--stages`, `--eval-every`, `--out-dir`).
