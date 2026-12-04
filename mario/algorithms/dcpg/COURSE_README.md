# CS-224 Final Project: Super Mario Bros (version 1.1)

Train an agent to play Super Mario Bros.

Version 1.1 (13 November 2026) fixes an emulator bug (nes-py `9.0.1+cs224f26.4`) that could freeze a game
at the axe of a castle level. The rules, reward, scoring, code and `pretrained.pt` are unchanged.

## Files

| File | Description |
|---|---|
| `mario_env.py` | Environment and game evaluation. |
| `ddqn.py` | HW6-based Double DQN. |
| `agent.py` | Checkpoint loading, saving and policy interface. |
| `train.py` | Example trainer. |
| `pretrained.pt` | Double DQN trained for 1M steps, clearing stages 1-1 and 1-2. |
| `verify.py` | Plays one game and reports stages cleared and game score. |

## Setup

Train on a GPU (e.g. Ibex). Install uv if needed.

Linux:
```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Follow the installer's PATH instructions, then create the environment:
```sh
uv venv --python 3.13
```

Activate it:

- Linux: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Windows cmd: `.venv\Scripts\activate.bat`

If PowerShell blocks activation, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` and retry.

Install the dependencies:
```sh
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" "numpy==2.3.5" pillow
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
```

Check the installation:
```sh
python mario_env.py
python ddqn.py
python verify.py pretrained.pt
```

## Training

```sh
python train.py
```

Training continues from `pretrained.pt` by default. Set `INIT = None` to train
from scratch. `START` selects the starting stage. With `ONE_STAGE = True`,
each episode ends when that stage is completed or a life is lost.

The supplied training reward includes a bonus of 500 for each stage completed.

You may change the training algorithm, network, reward, action set and starting stage.

## Evaluation

```sh
python verify.py submission/final.pt
```

The agent starts at 1-1 and plays until Game Over or completion of 8-4.
The verifier reports stages cleared and the game's score.

## Submission

Submit a checkpoint, `agent.py`, and any model files it imports.

`load_policy(path)` must return an object with:

- `actions`: a list of button combinations;
- `reset()`: resets the policy's episode state;
- `act(obs)`: returns an index into `actions`.

Observations are uint8 arrays of shape `(4, 64, 84)`.
Start and select buttons are not allowed.
