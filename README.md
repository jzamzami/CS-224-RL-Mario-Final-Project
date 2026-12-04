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


This submission adapts Delayed-Critic Policy Gradient (DCPG) to the CS 224 Mario environment. It includes the training and evaluation code, the course environment wheels, the course DDQN initialization, and the checkpoints and evaluation records behind the included learning curves.

## Set up

From the repository root, create a **CPython 3.13** virtual environment with [uv](https://docs.astral.sh/uv/). The supplied wheels support Windows x86-64 and Linux x86-64.

```sh
uv venv --python 3.13
uv pip install --only-binary :all: --find-links wheels -r requirements.txt
```

Install the PyTorch build for your use case. For CPU evaluation and the short smoke test:

```sh
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
```

For NVIDIA GPU training, install the CUDA 12.6 build in place of the CPU build:

```sh
uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1"
```

Activate the virtual environment before using the `python` commands below. Use `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` directly. For CUDA training, check that `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.

## Run the submitted agent

The default checkpoint at `submission/final.pt` is the final full-game policy from training seed 4. The professor's original verifier runs greedily on CPU, starts at World 1-1, and reports stages cleared and in-game points.

```sh
python verify.py
python dcpg.py eval submission/final.pt --stages 1-1 1-2 --max-steps 5000
```

To start the agent at a particular stage, change the stage after `--stages`. The stage evaluator reports furthest x-position, whether the stage was completed, and the number of environment steps. To check the held-out World 1-4 result, use a checkpoint trained only on World 1-1:

```sh
python dcpg.py eval results/single-stage/seed-2/final.pt --stages 1-4 --max-steps 5000
```

## Train

The fast CPU smoke test uses a reduced rollout and runs one policy phase and one auxiliary phase with the real emulator. It saves a checkpoint in a new output directory.

```sh
python test_dcpg.py
python dcpg.py train --device cpu --seed 4 --steps 16 --num-envs 2 --rollout-steps 8 --aux-freq 1 --mini-batch-size 16 --ppo-epochs 1 --aux-epochs 1 --snapshot-every 16 --stages 1-1 --full-game --normalize-reward --pretrained-ddqn pretrained.pt --out reproduced/smoke
```

The commands below reproduce the two experimental protocols. Run three full-game seeds and two single-stage seeds. The full-game environment starts at World 1-1 and proceeds through later stages after each clear. Single-stage training stays in World 1-1 and uses World 1-4 for held-out evaluation. Each run uses **5,000,000 environment transitions** across all parallel environments.

```bash
for seed in 2 3 4; do
  python dcpg.py train --device cuda --seed "$seed" --steps 5000000 \
    --stages 1-1 --full-game --normalize-reward --pretrained-ddqn pretrained.pt \
    --snapshot-every 50000 --out "reproduced/full-game/seed-$seed"
done

for seed in 2 3; do
  python dcpg.py train --device cuda --seed "$seed" --steps 5000000 \
    --stages 1-1 --normalize-reward --pretrained-ddqn pretrained.pt \
    --snapshot-every 50000 --out "reproduced/single-stage/seed-$seed"
done
```

In PowerShell, run each `python dcpg.py train` command on one line, replacing `$seed` with the desired integer. Use a fresh `--out` path for each run. Checkpoints save the policy and critic parameters for evaluation. They do not carry optimizer or emulator state for exact training resumption.

The DCPG settings used here are eight environments, 256 steps per environment per rollout, minibatches of 256, three policy epochs, six auxiliary epochs, and an auxiliary phase every 32 policy updates. The discount is 0.999, GAE decay is 0.95, PPO ratio clipping is 0.2, entropy coefficient is 0.01, both distillation coefficients are 1.0, and gradient norm clipping is 0.5. Adam uses a learning rate of 0.0005 and epsilon of 1e-5 in both phases. Running reward normalization is enabled in training. Game scores and evaluation metrics are recorded in their original units.

The reference jobs ran on an NVIDIA A100 with PyTorch 2.14.1 and CUDA 12.6. Seeded retraining fixes the experiment settings. Exact training trajectories can vary with hardware and numerical kernels.

### Run on Ibex

On Ibex, copy the extracted repository to a directory under your own account. From that directory, create the log directory and submit setup before training. Use the Slurm compute allocation for training.

```bash
root="/ibex/user/$USER/CS224/Mario"
mkdir -p "$root/logs"
sbatch --output="$root/logs/setup-%j.out" ibex/setup.slurm
```

After setup completes, submit the full-game jobs as an array with one concurrent GPU allocation:

```bash
sbatch --array=2-4%1 --time=06:00:00 --output="$root/logs/%A_%a.out" ibex/train.slurm \
  --steps 5000000 --stages 1-1 --full-game --normalize-reward \
  --pretrained-ddqn "$PWD/pretrained.pt" --snapshot-every 50000
```

For the reference single-stage configuration, use `--array=2-3%1` and omit `--full-game`. The Slurm scripts save runs under `$root/runs/`. To feed the plotting and evaluation tools, put each run under a directory named `seed-N` inside a common experiment directory and pass that parent directory to `--runs`.

## Recreate the figures and evaluation logs

The supplied CSVs are enough to regenerate both sets of plots. Install Matplotlib, then plot:

```sh
uv pip install -r requirements-plot.txt
python tools/plot_full_game.py --out reproduced/full-game-plots
python tools/plot_single_stage.py --out reproduced/single-stage-plots
```

To rerun the evaluations from the supplied checkpoints on CPU:

```sh
python tools/evaluate_checkpoints.py full-game --out reproduced/full-game-eval
python tools/evaluate_checkpoints.py single-stage --out reproduced/single-stage-eval
python tools/plot_full_game.py --evaluations reproduced/full-game-eval --out reproduced/full-game-replot
python tools/plot_single_stage.py --evaluations reproduced/single-stage-eval --out reproduced/single-stage-replot
```

The evaluator uses 12 milestones per seed. At each milestone it runs one greedy episode and 10 sampled episodes with evaluation seeds 0 through 9. Single-stage evaluation uses World 1-1 and World 1-4 with a 5,000-step cap. Full-game evaluation uses course scoring from World 1-1 until game over or game completion. The across-seed bands show one sample standard deviation of the per-seed episode means. Pass `--runs reproduced/full-game` or `--runs reproduced/single-stage` to evaluate or plot freshly trained checkpoints. For a quick check, pass `--seeds 4 --milestones 5000000` to the full-game evaluator.

## Included results

| Experiment | Ibex jobs | Saved results |
| --- | --- | --- |
| Full-game training | 57058694, 57058695, 57058696 (seeds 2, 3, 4) | [Curves](results/full-game/learning_curves.png), [summary CSV](results/full-game/checkpoint_summary.csv), per-seed checkpoints and evaluation logs |
| Train on World 1-1, evaluate on Worlds 1-1 and 1-4 | 57023841 and 57023842 (seeds 2 and 3) | [Curves](results/single-stage/learning_curves.png), [summary CSV](results/single-stage/checkpoint_summary.csv), [episode CSV](results/single-stage/checkpoint_evaluation.csv), per-seed checkpoints |

The final full-game checkpoints cleared World 1-1 in all 30 sampled episodes. Seed 4 cleared World 1-2 in 7 of its 10 final sampled episodes. All three final greedy policies cleared one stage each. In the two-seed single-stage experiment, the final sampled mean distance on held-out World 1-4 was 412.65 pixels and the clearance rate was zero. The full-game experiment measures progression, and the separate single-stage experiment supplies the held-out evaluation.

Each result folder includes the training log and the 12 checkpoints used for the curves. Account names in the Slurm log paths have been replaced with `ACCOUNT`. The course DDQN checkpoint is the initialization for these DCPG runs. This archive contains the DCPG results and the original course DDQN materials. A matched baseline and ablation are separate report deliverables.

## Sources and entry points

- `dcpg.py` contains the Mario actor–critic, rollout collector, DCPG optimizers, and stage evaluation CLI.
- `agent.py` loads DCPG and DDQN checkpoints through the course policy interface. `verify.py`, `mario_env.py`, `ddqn.py`, and `train.py` include the original course evaluation and DDQN support. See [course instructions](COURSE_README.md).
- DCPG follows Moon, Lee, and Song, *Rethinking Value Function Learning for Generalization in Reinforcement Learning* (NeurIPS 2022). The [authors' implementation](https://github.com/snu-mllab/DCPG) is represented by `dcpg_original.py` with its [MIT license](LICENSE-DCPG).
```

# E. DCPG Forward-Inverse (DCPG+FI)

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