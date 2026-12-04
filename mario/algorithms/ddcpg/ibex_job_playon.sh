#!/bin/bash --login
# "Play-on" experiment: every training episode starts at 1-1 and plays on until game over (3 lives),
# exactly the situation verify.py tests and the professor's train.py trains on. One job = all seeds of one
# algorithm, so 4 jobs cover PPO, DDCPG, DCPG+FI and the course DDQN (fits the 5-job queue limit).
#
#   ALGO=ppo     sbatch --job-name=playon-ppo     ibex_job_playon.sh
#   ALGO=ddcpg   sbatch --job-name=playon-ddcpg   ibex_job_playon.sh
#   ALGO=dcpg_fi sbatch --job-name=playon-dcpgfi  ibex_job_playon.sh
#   ALGO=ddqn    sbatch --job-name=playon-ddqn    ibex_job_playon.sh   # professor's DDQN, same budget
#
# PPO / DDCPG / DCPG+FI: seeds one after another (each uses all CPUs for 32 parallel games).
# DDQN: one game per seed, so the 3 seeds run at the same time.
# Optional: ALGOS (several algorithms one after another, e.g. "ppo ddcpg dcpg_fi"), SEEDS ("0 1 2"), STEPS (5e6), ENCODER (nature), RUNS (runs_playon), NUM_ENVS (32),
#           EVAL_EVERY (500000), EXTRA (extra dcpg_train.py flags).
#SBATCH --job-name=playon
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

ALGO=${ALGO:-ddcpg}
ALGOS=${ALGOS:-$ALGO}                            # several algorithms in one job, e.g. ALGOS="ppo ddcpg dcpg_fi"
SEEDS=${SEEDS:-0 1 2}
STEPS=${STEPS:-5e6}
ENCODER=${ENCODER:-nature}
RUNS=${RUNS:-runs_playon}
NUM_ENVS=${NUM_ENVS:-32}
EVAL_EVERY=${EVAL_EVERY:-500000}
EXTRA=${EXTRA:-}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} - 1 ))
export OMP_NUM_THREADS=1
echo "[$(date)] [$ALGOS] seeds [$SEEDS], $STEPS steps each, $NUM_ENVS games, $ENCODER CNN, play-on from 1-1, on $(hostname)"

for ALGO in $ALGOS; do
    if [ "$ALGO" = "ddqn" ]; then
        for SEED in $SEEDS; do
            python ddqn_train_logged.py --seed "$SEED" --total-steps "$STEPS" --eval-every "$EVAL_EVERY" --out "$RUNS" \
                > "logs/playon-ddqn-s${SEED}-${SLURM_JOB_ID}.out" 2>&1 &
        done
        wait
    else
        for SEED in $SEEDS; do
            python dcpg_train.py --algo "$ALGO" --seed "$SEED" --play-on --total-steps "$STEPS" \
                --num-envs "$NUM_ENVS" --num-workers "$WORKERS" --num-steps 256 --encoder "$ENCODER" \
                --eval-every "$EVAL_EVERY" --out "$RUNS" $EXTRA
        done
    fi
done

for ALGO in $ALGOS; do
    for SEED in $SEEDS; do
        echo "[$(date)] verify.py on $RUNS/${ALGO}_s${SEED}/best.pt:"
        python verify.py "$RUNS/${ALGO}_s${SEED}/best.pt"
    done
done
