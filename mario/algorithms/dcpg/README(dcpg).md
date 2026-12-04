# CS 224 · Super Mario Bros. with DCPG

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

