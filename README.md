# Training Instructions for Super Mario Bros

# A. PPO agent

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

# B. PPG agent 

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

# C. Separate DCPG

## 1. Overview

This project implements the Separate Delayed-Critic Policy Gradient (Separate DCPG) algorithm for Super Mario Bros.

The training procedure uses three independent random seeds:

- Seed 2
- Seed 3
- Seed 4

Each seed starts independently from the same pretrained Double DQN (DDQN) checkpoint. The actor-critic network and separate value network are initialized using the pretrained DDQN encoder.

Each training run targets **5,000,000 environment steps**.

The optimized training implementation uses parallel environments to accelerate training.

## 2. Training Configuration

The optimized training script uses the following configuration:

| Parameter | Value |
|---|---:|
| Random seeds | 2, 3, 4 |
| Environment steps per seed | 5,000,000 |
| Parallel environments | 8 |
| Rollout steps | 256 |
| Total rollout batch | 2,048 |
| PPO epochs | 3 |
| Mini-batch size | 256 |
| Learning rate | 0.0005 |
| Discount factor (γ) | 0.999 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.05 |
| Maximum gradient norm | 0.5 |
| PPO clipping parameter | 0.2 |
| Auxiliary frequency | 32 |
| Auxiliary epochs | 6 |
| Auxiliary mini-batches | 16 |
| Reward normalization | Enabled |

Each seed starts from the pretrained DDQN checkpoint rather than from the parameters of another seed.

## 3. Running Training

Navigate to the `mario` directory:

```bash
cd /path/to/CS-224-RL-Mario-Final-Project/mario
```

Activate the virtual environment if necessary.

Run the optimized training script:

```bash
PYTHONPATH=.. python algorithms/separate_dcpg/training/optimized_train_separate_dcpg.py
```

## 4. Training Outputs

The results are saved in:

```text
submission_separate_dcpg_5M_optimized/
│
├── seed_2/
│   ├── best.pt
│   ├── final.pt
│   ├── scores.csv
│   └── score_vs_environment_steps.png
│
├── seed_3/
│   ├── best.pt
│   ├── final.pt
│   ├── scores.csv
│   └── score_vs_environment_steps.png
│
├── seed_4/
│   ├── best.pt
│   ├── final.pt
│   ├── scores.csv
│   └── score_vs_environment_steps.png
│
├── combined_scores.csv
└── combined_score_vs_environment_steps.png
```

Additional periodic checkpoints are saved throughout training.

### Checkpoint descriptions

- `best.pt`: Best-performing policy according to evaluation game score.
- `final.pt`: Policy saved at the end of training.
- `step_XXXXXXX.pt`: Periodic training checkpoint.

### Evaluation CSV

Each seed produces a `scores.csv` file containing:

- Environment steps
- Game score
- Stages cleared
- Last stage reached
- Maximum horizontal position
- Number of game steps

The combined CSV contains the individual seed scores, mean score, and standard deviation at each shared evaluation step.

## 5. Evaluating a Trained Policy

To evaluate a saved checkpoint, navigate to the repository root and run:

```bash
PYTHONPATH=. python mario/verify.py mario/submission_separate_dcpg_5M_optimized/seed_2/best.pt
```

For the other seeds, replace `seed_2` with `seed_3` or `seed_4`.

The evaluation reports:

- Number of stages cleared
- Game score

The verification script evaluates the saved policy using the provided Mario environment.

## 6. Generating Moving-Average Graphs

The evaluation CSV files can be used to generate moving-average learning curves without retraining the algorithm.

The plotting script uses a window of five consecutive evaluations.

For an individual seed, the moving average is:

$MA_t = \frac{1}{5}\sum_{i=0}^{4} R_{t-i}$

where $R_t$ is the evaluation game score.

The plotting script generates:

- Individual moving-average graphs for seeds 2, 3, and 4.
- A combined mean-score graph.
- A combined five-evaluation moving-average graph.


To generate the graphs, run:

```bash
python plot_moving_averages.py
```

The plotting script requires the corresponding `scores.csv` files.

# D. DCPG

To train the original Delayed-Critic Policy Gradient (DCPG) algorithm, navigate to the `mario` directory and run:

```bash
PYTHONPATH=.. python algorithms/dcpg/dcpg.py train
```

The algorithm initializes from the pretrained DDQN checkpoint and saves its training checkpoints and evaluation results in its output directory.

To evaluate a trained policy, use the corresponding evaluation command:

```bash
PYTHONPATH=.. python algorithms/dcpg/dcpg.py eval
```

## E. DCPG Forward-Inverse (DCPG+FI)

To train DCPG with forward and inverse dynamics, navigate to the `mario` directory and run:

```bash
python "algorithms/ddcpg forward:inverse/dcpg_fi.py" --seed 1
```

This runs the default 5-million-step training configuration using the pretrained DDQN checkpoint.

To run the self-test before training:

```bash
python "algorithms/ddcpg forward:inverse/dcpg_fi.py" --selftest
```

Training logs, evaluation results, auxiliary losses, checkpoints, and the final policy are saved in the configured output directory.