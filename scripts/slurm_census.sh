#!/bin/bash
#SBATCH --job-name=census
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=../logs/census-%a.out
#SBATCH --error=../logs/census-%a.err

set -euo pipefail
# shellcheck disable=SC1091
source ./env.sh
scripts_cd
activate_env

python "$REPO_ROOT/run_census.py" "$N" \
  --incidence-shard "${SLURM_ARRAY_TASK_ID}/64" \
  --resume \
  --output "$SHARD_DIR/census/n${N}-${SLURM_ARRAY_TASK_ID}.jsonl"
