# Super Mario Bros: PPG agent (CS-224 final project)

Phasic Policy Gradient (Cobbe et al., ICML 2021) as used as a baseline in the DCPG paper (Moon et al.,
NeurIPS 2022) and its official code. Two separate networks, each with the DDQN-style CNN from the course code
(initialised from `pretrained.pt`) plus a one-hot of the previous action:

- policy network: policy head and an auxiliary value head;
- value network: value head.

Training alternates a policy phase (PPO clipped objective after every rollout) with an auxiliary phase every
32 rollouts, which distils the value into the policy network's features while a KL term keeps the policy fixed.
Only the policy network is needed to play.

## Files

| File | Description |
|---|---|
| `ppg.py` | PPG training script (the one that produced the checkpoints below) and its `load_policy`. |
| `agent.py` | Submission interface: `load_policy(path)` returns an object with `.actions`, `.reset()`, `.act(obs)`. |
| `verify.py` | Plays one game from 1-1 and prints stages cleared and the game score (course verifier). |
| `mario_env.py` | Course environment, unchanged (version 1.1). |
| `pretrained.pt` | Course DDQN checkpoint; its CNN initialises both PPG networks at the start of training. |
| `checkpoints/ppg_seed{2,3,4}.pt` | Final policies after 5M environment steps, one per training seed. |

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
python verify.py checkpoints/ppg_seed2.pt
python verify.py checkpoints/ppg_seed3.pt
python verify.py checkpoints/ppg_seed4.pt
```

`python verify.py` with no argument evaluates `checkpoints/ppg_seed2.pt`. Each run prints:

```
STAGES CLEARED: <n>
GAME SCORE: <score>
```

Output we got on CPU:

| Checkpoint | Stages cleared | Game score |
|---|---|---|
| `ppg_seed2.pt` | 3 | 52700 |
| `ppg_seed3.pt` | 4 | 60850 |
| `ppg_seed4.pt` | 1 | 19300 |

## Train

```sh
python ppg.py --seed 2      # repeat with --seed 3 and --seed 4
```

The defaults are the final-run settings, so no other flags are needed: 5M environment steps, 8 parallel
environments, 256 steps per environment per rollout, Adam lr 5e-4, gamma 0.999, GAE lambda 0.95, clip 0.2,
entropy 0.01, 3 policy epochs x 8 minibatches per rollout, auxiliary phase every N_pi = 32 rollouts with
E_aux = 6 epochs and beta_clone = 1, reward normalisation. Every training episode starts at 1-1 and plays on
into the next stages until game over. A GPU is used when available.

Outputs go to `runs/ppg_s<seed>/`: `final.pt`, snapshots every 250k steps, `train_log.csv` (one row per
episode) and `eval_log.csv` (one sampled game from 1-1 every 100k steps). Evaluate a new run with
`python verify.py runs/ppg_s2/final.pt`.

`python ppg.py --selftest` runs quick shape and tiny-training checks. `python ppg.py --help` lists the options
(`--total-steps`, `--num-envs`, `--lr`, `--gamma`, `--policy-epochs`, `--n-pi`, `--schedule`, `--eval-every`,
`--out-dir`).
