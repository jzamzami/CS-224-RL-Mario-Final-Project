# PPO, DDCPG (shared) and DDCPG (separate) on Super Mario Bros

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
