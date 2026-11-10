#!/bin/bash
set -eo pipefail
module purge
case "$1" in
  gpu_preflight|figure2_*|table2_*) module load ALICE/default slurm CUDA/12.3.2 GCC/11.3.0 ;;
  cpu_preflight|aggregate) module load ALICE/default slurm ;;
  *) echo 'Unknown architecture stage' >&2; exit 2 ;;
esac
source ~/.bashrc
conda activate "${GAZE_CONDA_ENV:-MetaboliteRNA}"
set -u
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg PYTHONHASHSEED=42
case "$1" in
  cpu_preflight) python -u preflight.py ;;
  gpu_preflight) python -u preflight.py --gpu ;;
  figure2_*|table2_*) python -u worker.py --task "$(($2 + SLURM_ARRAY_TASK_ID))" ;;
  aggregate) python -u aggregate.py ;;
esac
