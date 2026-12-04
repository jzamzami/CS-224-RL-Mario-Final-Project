#!/bin/bash
#SBATCH --job-name=mario-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --open-mode=append

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch on Ibex}"
cd "${SLURM_SUBMIT_DIR:?}"
root="/ibex/user/$USER/CS224/Mario"
venv="$root/.venv"
python="$venv/bin/python"
wheel=wheels/nes_py-9.0.1+cs224f26.4-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl

[[ "$(uname -sm)" == "Linux x86_64" ]]
[[ -f "$wheel" ]]
glibc=$(getconf GNU_LIBC_VERSION)
echo "$glibc"
if [[ "$(printf '%s\n' 2.28 "${glibc#glibc }" | sort -V | head -n 1)" != 2.28 ]]; then
    echo "The CUDA-enabled PyTorch wheel needs glibc 2.28 or later." >&2
    exit 1
fi
export UV_CACHE_DIR="$root/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$root/.python"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1

if [[ ! -f "$venv/.ibex-ready" ]]; then
    uv="$root/.bin/uv"
    if [[ ! -x "$uv" ]]; then
        curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$root/.bin" sh
    fi
    if [[ ! -x "$python" ]]; then
        "$uv" venv --python 3.13 "$venv"
    fi
    "$uv" pip install --python "$python" --only-binary :all: \
        "$wheel" 'gym-super-mario-bros==9.1.0' 'gymnasium==1.4.0' 'numpy==2.3.5' 'pillow==13.0.0'
    "$uv" pip install --python "$python" --only-binary :all: \
        --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1'
    "$uv" pip check --python "$python"
    "$uv" pip freeze --python "$python" > "$venv/requirements-installed.txt"
fi

"$python" - <<'PY'
import sys
from importlib.metadata import version

import torch

assert sys.version_info[:2] == (3, 13), sys.version
assert version("nes-py") == "9.0.1+cs224f26.4"
assert torch.version.cuda == "12.6", torch.__version__
print(sys.version)
print(f"PyTorch {torch.__version__} with CUDA runtime {torch.version.cuda}")
PY
"$python" mario_env.py
"$python" ddqn.py
"$python" test_dcpg.py
touch "$venv/.ibex-ready"
echo "Environment ready at $venv"
