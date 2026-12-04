# Assignment 6: Super Mario Bros with Double DQN (DDQN)

You implement Double DQN and train it to play level 1-1 of Super Mario Bros from pixels. Understand all the code,
not only your TODO parts: the final project uses the same game and the same wrappers.

You need a GPU (use the Ibex GPUs). Post questions on Piazza.

## Files

| File | Contents | You |
|---|---|---|
| `mario_env.py` | environment and wrappers; `python mario_env.py` checks your setup | read, do not change |
| `ddqn.py` | Q-network, replay buffer, DDQN target, agent; `python ddqn.py` runs the sanity checks | **implement the TODOs** |
| `train.py` | training loop, learning curve, checkpoint | **tune the hyperparameters** at the top |
| `verify.py` | greedy evaluation of a saved checkpoint on level 1-1 | read, do not change |

## Setup

Install [uv](https://docs.astral.sh/uv/) once if you do not have it:
`curl -LsSf https://astral.sh/uv/install.sh | sh`. Then, in this directory:

```
uv venv --python 3.10
source .venv/bin/activate
uv pip install numpy==1.26.4 matplotlib==3.8.4 pillow==10.4.0 gym==0.26.2 gym-super-mario-bros==7.4.0
uv pip install torch --index-url https://download.pytorch.org/whl/cu126
python mario_env.py        # must end with MARIO_ENV_OK
```

In a new shell, run `source .venv/bin/activate` again before any `python` command.

## What to do

Run every command from this directory.

1. In `ddqn.py`, replace every `raise NotImplementedError("TODO ...")` with your implementation:
   the CNN in `MarioQNet._build_cnn` and `MarioQNet._build_head`, the `ReplayBuffer`, `ddqn_target_from_q_values`,
   and the epsilon-greedy `DDQNAgent.select_action`. The comments above each part give the requirements. Besides the
   4 frames, the Q-network also receives the previous action (the comment above `MarioQNet` explains why).
2. `python ddqn.py` must print four `passed` lines.
3. `python train.py` trains (300k steps by default), saves the learning curve and the
   network after the last training step to `submission_artifacts/`, then reloads the checkpoint and prints
   `LEVEL 1-1 CLEARED: YES/NO`.
   You may tune `CONFIG` and `TOTAL_STEPS` in `train.py` to try to clear the level.

**Do not change the random seed.** Everyone trains with the same seed, `TRAIN_SEED = 3` in `verify.py`. `train.py`
records it in the checkpoint, and `verify.py` prints `Training seed: 3 (OK)`, or `SEED MISMATCH` if your checkpoint
was trained with another seed.

## What to submit

1. `ddqn.py` and `train.py`
2. `submission_artifacts/learning_curve.png`
3. `submission_artifacts/level11_ddqn.pt`

## Grading

You are graded on the correctness of your DDQN implementation in `ddqn.py`. Clearing level 1-1 is not required.

The TAs put your submitted files next to the original `mario_env.py` and `verify.py` and run:

```
python ddqn.py                                           # sanity checks
python verify.py submission_artifacts/level11_ddqn.pt    # seed check and greedy evaluation of your checkpoint
```

and read your code and learning curve.