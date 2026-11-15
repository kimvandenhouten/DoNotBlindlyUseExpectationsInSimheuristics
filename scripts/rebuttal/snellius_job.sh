#!/bin/bash
# Runs one experiment of the paper on Snellius, split over the tasks of a Slurm job array (one full node per task).
#
# Usage, from the repository root (uv installed, `uv sync --frozen` done once):
#   sbatch --array=0-1 --export=ALL,EXPERIMENT=main_pfsp scripts/rebuttal/snellius_job.sh
#   sbatch --array=0 --export=ALL,EXPERIMENT=main_cvrp,BETAS=50000 scripts/rebuttal/snellius_job.sh   # trial run
# Afterwards, on the login node:
#   uv run python -m scripts.rebuttal.run_experiments merge --experiment main_pfsp
#   uv run python -m scripts.rebuttal.run_experiments compare --experiment main_pfsp
# Runs whose result file exists are skipped, so a job can simply be resubmitted after a time-out.

#SBATCH --job-name=simheuristics
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

# Identical results to the published ones require numpy without AVX-512 (Genoa nodes have it, Rome nodes do not)
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
# One thread per run; the parallelism comes from running many runs at once
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --frozen python -m scripts.rebuttal.run_experiments run \
    --experiment "$EXPERIMENT" \
    --task-id "$SLURM_ARRAY_TASK_ID" \
    --num-tasks "$SLURM_ARRAY_TASK_COUNT" \
    --workers "$SLURM_CPUS_PER_TASK" \
    ${BETAS:+--betas $BETAS}
