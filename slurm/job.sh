#!/usr/bin/env bash
set -euo pipefail
: "${TS_RELEASE_ROOT:?Use slurm/submit.sh}" "${TS_STAGE:?}"
cd "$TS_RELEASE_ROOT"
source "${TS_CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${TS_ENV:-tsocean}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
args=("$TS_STAGE")
case "$TS_STAGE" in
 preprocess) args+=(--config "${TS_CONFIG:-configs/preprocessing.local.json}" --cpus "$SLURM_CPUS_PER_TASK" --gpus "$TS_GPUS" --cpu-workers "$TS_WORKERS" --hours 23.75 --final-reserve-hours 2) ;;
 cache|legacy-audit) args+=(--workers "$TS_WORKERS") ;;
 legacy-train) args+=(--device cuda --hours "${TS_HOURS:-22}") ;;
 legacy-predict) args+=(--split validation --device cuda) ;;
 *) device=cpu; case "$TS_STAGE" in smoke|train-upstream|forecast|train-correctors|validate|learn|test|later) device=cuda ;; esac
    args+=(--workers "$TS_WORKERS" --hours "${TS_HOURS:-22}" --device "$device") ;;
esac
"${TS_RUNNER:-yhrun}" --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" python -u scripts/run.py "${args[@]}"
