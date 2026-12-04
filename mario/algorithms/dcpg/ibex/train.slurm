#!/bin/bash
#SBATCH --job-name=mario-dcpg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --time=00:10:00
#SBATCH --open-mode=append
#SBATCH --no-requeue

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch on Ibex}"
cd "${SLURM_SUBMIT_DIR:?}"
root="/ibex/user/$USER/CS224/Mario"
venv="$root/.venv"
python="$venv/bin/python"
if [[ ! -f "$venv/.ibex-ready" ]]; then
    echo "Complete ibex/setup.slurm before submitting training." >&2
    exit 1
fi
if (( $# == 0 )); then
    echo "Pass --smoke or supply training options such as --steps 1000000." >&2
    exit 2
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1
seed="${SLURM_ARRAY_TASK_ID:-2}"
run_name="job-$SLURM_JOB_ID"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run_name="array-${SLURM_ARRAY_JOB_ID}-task-${SLURM_ARRAY_TASK_ID}"
fi
out="$root/runs/$run_name"
smoke=false
if [[ "$1" == "--smoke" ]]; then
    if (( $# != 1 )); then
        echo "Pass only --smoke to check one delayed critic cycle with the trainer defaults." >&2
        exit 2
    fi
    smoke=true
    smoke_config=$("$python" -c 'from dcpg import parse_args; args = parse_args(["train"]); print(args.num_envs * args.rollout_steps * args.aux_freq, args.aux_freq)')
    read -r smoke_steps smoke_updates <<< "$smoke_config"
    set -- --steps "$smoke_steps" --snapshot-every "$smoke_steps"
fi

printf 'Source directory %s\n' "$PWD"
nvidia-smi --query-gpu=name,driver_version --format=csv
"$python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Slurm allocation")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
print(f"Allocated {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
print(f"CUDA tensor check {torch.ones(1, device='cuda').item()}")
PY

command=("$python" -u dcpg.py train --seed "$seed" --out "$out" "$@" --device cuda)
printf 'Training command'
printf ' %q' "${command[@]}"
printf '\n'
"${command[@]}"

if [[ "$smoke" == true ]]; then
    "$python" - "$out" "$smoke_steps" "$smoke_updates" <<'PY'
import csv
import sys
from pathlib import Path

out = Path(sys.argv[1])
steps, updates = map(int, sys.argv[2:])
with (out / "training.csv").open(newline="") as log:
    rows = list(csv.DictReader(log))
assert len(rows) == updates and rows[-1]["step"] == str(steps), rows
assert [row["aux_ran"] for row in rows] == ["False"] * (updates - 1) + ["True"], rows
assert (out / f"step_{steps:09d}.pt").is_file()
print(f"Confirmed {updates} policy updates, one auxiliary phase and the step checkpoint")
PY
    "$python" verify.py "$out/final.pt"
fi
