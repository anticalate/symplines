#!/bin/bash
#SBATCH --job-name=fp
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=../logs/fp-%a.out
#SBATCH --error=../logs/fp-%a.err

set -euo pipefail
# shellcheck disable=SC1091
source ./env.sh
scripts_cd
activate_env
resolve_scope fp

python "$REPO_ROOT/run_realizability_screen.py" "$OUT_DIR/census_n${N}.jsonl" \
  --mode fp \
  --scope "$SCOPE" \
  --prior "$OUT_DIR/screen_n${N}_bfp.jsonl" \
  --record-shard "${SLURM_ARRAY_TASK_ID}/64" \
  --attempts "${ATTEMPTS:-40}" \
  --resume \
  --output "$SHARD_DIR/fp/n${N}-fp-${SLURM_ARRAY_TASK_ID}.jsonl"
