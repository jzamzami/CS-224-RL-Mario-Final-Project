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

# F. PPO, DDCPG (shared) and DDCPG (separate) on Super Mario Bros

This folder holds the code that produced our PPO / DDCPG results and figures for the CS-224 final project. It implements
the delayed-critic policy gradient with a dynamics discriminator from Moon, Lee & Song, *Rethinking Value Function
Learning for Generalization in Reinforcement Learning* (NeurIPS 2022), on the course's Super Mario Bros environment.
We compare it with PPO and with the course DDQN baseline (`pretrained.pt`).

**Discount factor:** all experiments use **γ = 0.999** (the paper's value), **except** the preliminary set-up
selection (CNN vs. ResNet × 32 vs. 8 parallel environments, experiment 1 below), which used **γ = 0.99**. That test
was run before switching to the paper's settings, only to choose the network and the number of parallel
environments; all its runs share the same γ, so they are compared fairly with each other. `dcpg_train.py` defaults
to γ = 0.999, so only the set-up selection commands pass `--gamma 0.99`.

| Name in figures | `--algo` | What it is |
|---|---|---|
| PPO | `ppo` | Actor and critic in one network; the critic is trained every rollout |
| DDCPG (shared) | `ddcpg` | Delayed critic + forward and inverse dynamics on **one shared** discriminator (paper's DDCPG, η = 0.5) |
| DDCPG (separate) | `dcpg_fi` | Delayed critic + forward and inverse dynamics on **two separate** discriminators (paper's "DCPG+FI", η = 1.0) |

## Files

**Algorithm and training**

| File | Contents |
|---|---|
| `dcpg_train.py` | Entry point: every hyperparameter (`get_args`) and the training loop. Logs `progress.csv`, saves `best.pt` / `final.pt` |
| `dcpg_algos.py` | PPO update, DCPG policy phase, aux phase (value distillation, KL, dynamics discriminator), wrong-action probe |
| `dcpg_model.py` | Encoders (CNN, ResNet), actor-critic heads, discriminator(s), checkpoint format |
| `dcpg_storage.py` | Rollout storage, GAE, the aux-phase buffer |
| `dcpg_envs.py` | Parallel training games: every episode starts at 1-1 and plays on until game over |
| `dcpg_eval.py` | `verify.py`'s game plus a distance counter (the test game played during training) |
| `agent.py` | Replaces the course `agent.py`: the professor's code unchanged, plus loading of our PPO / DDCPG checkpoints. `verify.py` then runs on both our networks and `pretrained.pt`, and course code importing `ACTIONS`, `GreedyPolicy`, `load_agent`, `save_policy` still works |

**Experiment settings (Ibex Slurm scripts)**

| File | Contents |
|---|---|
| `ibex_job_playon.sh` | Play-on runs: every episode starts at 1-1 and plays until game over (like `verify.py`) |

**Figures**

| File | Makes |
|---|---|
| `analyze_results.py` | Figures `00`–`17` and `results_table.md` for one experiment, e.g. the 5M experiment (curves, verify.py results, discriminator, critic loss, time) |
| `compare_configs.py` | Experiment 1: collects all set-up comparison runs (CNN vs ResNet × 32 vs 8 parallel games) and makes their figures and `grid_table.md` (uses the run-reading code of `analyze_results.py`) |
| `export_results.py` | Packs finished runs (curves, settings, verify.py results) into one `.pt` file + CSVs, to combine runs from several people in one plot |

**Not included (course files):** `mario_env.py`, `verify.py`, `ddqn.py`, `train.py`, `pretrained.pt` and the
`nes-py` wheel. Put these files next to them in the course project folder.

## Networks

- **CNN** (`--encoder nature`): the 3-layer CNN of the DDQN baseline (64@8×8 stride 4, 64@4×4 stride 2, 64@2×2 stride 1), then FC 256.
- **ResNet** (`--encoder impala`): the IMPALA ResNet used in the paper (16-32-32 channels; each stage is a conv, a max-pool and 2 residual blocks), then FC 256.
- **Heads:** previous action (one-hot) + features → FC 256 → policy and value heads.
- **Discriminator:** [z, one-hot a, z′] → 256 → 256 → 1.

## Hyperparameters (defaults in `dcpg_train.py`)

| Setting | Value |
|---|---|
| Optimiser | Adam, lr 5e-4, eps 1e-5, max grad norm 0.5 |
| Discount γ / GAE λ | γ = 0.999 (the `dcpg_train.py` default) in experiment 2; 0.99 in experiment 1 (`--gamma 0.99`); λ = 0.95 |
| Rollout | 256 steps × number of parallel games |
| PPO | 3 epochs, 8 minibatches, clip 0.2, entropy 0.01, value coefficient 0.5 |
| DCPG policy phase | 1 epoch, 8 minibatches, clip 0.2, entropy 0.01, value regulariser β_V = 1 |
| DCPG aux phase | every N_π = 32 rollouts, 6 epochs, 16 minibatches per epoch per rollout; β_π = 1 (KL), β_f = 1 (dynamics) |
| Inverse-dynamics weight η | 0.5 (shared), 1.0 (separate) |
| Reward | course shaped reward, normalised by the running std of the discounted return, clipped to ±10 |
| Test game | `verify.py`'s game every `--eval-every` steps and at the end; `best.pt` = best (stages, score, furthest x) |

## Reproducing the experiments on Ibex

These are the exact settings behind the figures in our report:

| Experiment | Algorithms | Network, games | Steps | γ | Runs per algorithm | Folder |
|---|---|---|---|---|---|---|
| 1. Set-up selection | PPO, DDCPG (shared), DDCPG (separate) | CNN / ResNet, 32 / 8 | 1M | 0.99 | 1 | `runs_grid/...` |
| 2. Main: play-on, 5M steps | DDCPG (shared), DDCPG (separate) | CNN, 8 | 5M | 0.999 | 3 | `runs_n8_5m_g999` |

Experiment 1 is a preliminary search over the network and the number of parallel games (all runs at γ = 0.99, so
they are compared with each other at equal γ). Its best set-up, the CNN with 8 parallel games, is the one used in
experiment 2, which uses γ = 0.999 (the paper's value). The test game (`verify.py`'s game during training) was
played every 100k steps in experiment 1 and every 250k steps in experiment 2. All runs: E_π = 1, the other
hyperparameters as in the table above.

**Note on the report:** the report states that the agent was evaluated every 1M steps. The runs in this folder were
in fact evaluated every 100k steps (experiment 1) and every 250k steps (experiment 2), as recorded in each run's
`config.json`. This only changes how often the test game was played and `best.pt` selected (Figure 2 uses the final
networks, so it is not affected); it does not affect training, and all runs within each experiment used the same frequency, so the comparisons are unaffected.

### Quick start

**1. Put the files in place.** Copy every file of this folder into the course project folder, next to
`mario_env.py`, `verify.py`, `ddqn.py`, `pretrained.pt` and the `wheels/` folder. Let our `agent.py` **replace** the
course `agent.py` (it contains the course code unchanged, so course code and `pretrained.pt` keep working).

**2. Install once** (on the Ibex login node, in the project folder):

```sh
uv venv --python 3.13 && source .venv/bin/activate
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow pandas matplotlib
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
mkdir -p logs
```

**3. Check that everything works** (a few minutes; run it on a compute node, e.g. `srun --gpus=1 --cpus-per-task=4 --time=0:30:00 --pty bash`):

```sh
source .venv/bin/activate
python verify.py pretrained.pt          # must print STAGES CLEARED: 2 and GAME SCORE: 38650
python dcpg_train.py --algo ddcpg --play-on --num-envs 2 --num-workers 2 --num-steps 32 --total-steps 256 \
    --n-pi 2 --aux-minibatches 2 --aux-epochs 1 --num-minibatches 2 --device cpu --eval-every 128 --out runs_test
python verify.py runs_test/ddcpg_s0/best.pt   # a tiny untrained agent: 0 stages, but it must load and play
```

**4. Compute.** Every job uses 1 GPU and 9 CPUs (8 parallel games) or 16 CPUs (32 games). Without a PI allocation,
Ibex runs only one GPU job per user at a time, so the jobs below run one after another. Approximate times: experiment 1
about 7 hours in total, experiment 2 about 8–9 hours per job (two jobs). Check jobs with
`squeue -u $USER` and `tail -f logs/<job name>-<job id>.out`.

Each run writes to its own sub-folder `<folder>/<run>/`: `config.json` (every setting, including γ), `progress.csv` (every
logged number), `best.pt` (the network with the best `verify.py` game during training), `final.pt` (the last network).
`python verify.py <folder>/<run>/best.pt` gives the official result of any run.

### 1. Set-up selection: {CNN, ResNet} × {32, 8 parallel games}, 1M steps, γ = 0.99, play-on

```sh
ALGOS="ppo ddcpg dcpg_fi" SEEDS=0 STEPS=1e6 ENCODER=nature NUM_ENVS=32 RUNS=runs_grid/nature32 EVAL_EVERY=100000 EXTRA="--gamma 0.99" sbatch --job-name=grid-n32 ibex_job_playon.sh
ALGOS="ppo ddcpg dcpg_fi" SEEDS=0 STEPS=1e6 ENCODER=nature NUM_ENVS=8  RUNS=runs_grid/nature8  EVAL_EVERY=100000 EXTRA="--gamma 0.99" sbatch --job-name=grid-n8  --cpus-per-task=9 ibex_job_playon.sh
ALGOS="ppo ddcpg dcpg_fi" SEEDS=0 STEPS=1e6 ENCODER=impala NUM_ENVS=32 RUNS=runs_grid/impala32 EVAL_EVERY=100000 EXTRA="--gamma 0.99" sbatch --job-name=grid-i32 ibex_job_playon.sh
ALGOS="ppo ddcpg dcpg_fi" SEEDS=0 STEPS=1e6 ENCODER=impala NUM_ENVS=8  RUNS=runs_grid/impala8  EVAL_EVERY=100000 EXTRA="--gamma 0.99" sbatch --job-name=grid-i8  --cpus-per-task=9 ibex_job_playon.sh
python compare_configs.py            # collects all 12 runs, makes the figures + grid_table.md -> results_grid/
```

In our figures, the DCPG+FI run of "ResNet, 8 games" came from a separate folder, `runs_impala8_1m`; the PPO and DDCPG
runs of that set-up are in `runs_grid/impala8`. `compare_configs.py` reads `runs_grid/impala8 + runs_impala8_1m` by
default. The command above puts all three runs in `runs_grid/impala8`.

### 2. Main experiment: play-on, 5M steps, CNN, 8 parallel games, γ = 0.999, 3 runs

```sh
ALGO=ddcpg   NUM_ENVS=8 EVAL_EVERY=250000 RUNS=runs_n8_5m_g999 sbatch --job-name=n8-5m-sh --cpus-per-task=9 ibex_job_playon.sh
ALGO=dcpg_fi NUM_ENVS=8 EVAL_EVERY=250000 RUNS=runs_n8_5m_g999 sbatch --job-name=n8-5m-se --cpus-per-task=9 ibex_job_playon.sh
python analyze_results.py --runs runs_n8_5m_g999 --extra --out results_n8_5m_g999
```

Each job trains 3 runs of 5M steps, one after another, and takes about 8–9 hours. Here DDCPG (shared) cleared 4 stages
in all 3 runs in verify.py (score 55.7k ± 4.6k), against 2 stages for DDCPG (separate) and for the DDQN baseline.

### Sharing results

```sh
python export_results.py runs_n8_5m_g999      # curves + verify.py results of every run -> one .pt file + CSVs
```

### Who did what, and where each result in the report comes from

Both experiments in this folder were run by Rayan Alahdal with the code in this folder.

| Experiment | Run by | Analysed by | In the report |
|---|---|---|---|
| 1. Set-up selection (CNN vs. ResNet × 32 vs. 8 parallel environments, γ = 0.99) | Rayan, this folder | Rayan, this folder: `compare_configs.py` → `results_grid/` | Section 7 (Design Variations), Figure 4 (`results_grid/03_train_game_score_per_episode.png`) |
| 2. Main 5M experiment (DDCPG and DCPG+FI, γ = 0.999) | Rayan, this folder | a group member's script in the group repository, using this experiment's exported results and trained networks | Figure 1 (Result vs Baseline: the DDCPG and DCPG+FI curves) and Figure 2 (Relative Distance Completed across different worlds), which combine all group members' algorithms; used in Sections 4, 5 (ablation 2) and 6 |

**Experiment 1** was carried out and analysed entirely in this folder: the runs come from `ibex_job_playon.sh` /
`dcpg_train.py`, and `compare_configs.py` collects them and writes all their figures and `grid_table.md` to the
folder `results_grid/`. Figure 4 of the report (training score for the CNN and ResNet encoders with 8 and 32
parallel games) is the file `results_grid/03_train_game_score_per_episode.png` from that folder.

**Experiment 2** was trained in this folder. Its results (training curves and `verify.py` results, exported with
`export_results.py`) and its trained networks (for each run both `best.pt`, the best checkpoint by the `verify.py`
game, and `final.pt`, the network at the end of training; copied as shown below)
were then evaluated by a group member's script, which produced the report's figures comparing all group members'
algorithms: the DDCPG and DCPG+FI curves of Figure 1 ("Result vs Baseline") come from these runs, and Figure 2
("Relative Distance Completed across different worlds") was made by evaluating the **final 5M networks**
(`final.pt`) on all 32 stages, so no checkpoint selection is involved in that figure.

Copying the 5M networks, two files per run:

```sh
mkdir -p networks_n8_5m
for a in ddcpg:ddcpg_shared dcpg_fi:ddcpg_separate; do
  n=1; for d in runs_n8_5m_g999/${a%%:*}_s*/; do
    cp "$d/best.pt"  networks_n8_5m/${a##*:}_run${n}_best.pt
    cp "$d/final.pt" networks_n8_5m/${a##*:}_run${n}_final.pt
    n=$((n+1)); done
done
```

These load with `verify.py` (through our `agent.py`) like `pretrained.pt`: `python verify.py networks_n8_5m/ddcpg_shared_run1_final.pt`.

### Useful options

- `python analyze_results.py ... --include-running` also plots runs that have not finished, up to their current step.
- `python verify.py networks_n8_5m/ddcpg_shared_run1_best.pt` prints the official result of any checkpoint.
- `python dcpg_train.py -h` lists every training option.