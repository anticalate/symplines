#!/bin/bash
#SBATCH --job-name=bfp
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=../logs/bfp-%a.out
#SBATCH --error=../logs/bfp-%a.err

set -euo pipefail
# shellcheck disable=SC1091
source ./env.sh
scripts_cd
activate_env

python "$REPO_ROOT/run_realizability_screen.py" "$OUT_DIR/census_n${N}.jsonl" \
  --mode bfp \
  --record-shard "${SLURM_ARRAY_TASK_ID}/64" \
  --resume \
  --output "$SHARD_DIR/bfp/n${N}-bfp-${SLURM_ARRAY_TASK_ID}.jsonl"
