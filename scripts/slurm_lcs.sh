#!/bin/bash
#SBATCH --job-name=lcs
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=../logs/lcs-%a.out
#SBATCH --error=../logs/lcs-%a.err

set -euo pipefail
# shellcheck disable=SC1091
source ./env.sh
scripts_cd
activate_env

DESIRED="${DESIRED:-$OUT_DIR/desired_n${N}.json}"
CENSUS="${CENSUS:-$OUT_DIR/census_n${N}.jsonl}"
INVARIANT="${INVARIANT:-lcs}"
HITS="${HITS:-desired}"
NQ_CLASS="${NQ_CLASS:-4}"
MODULUS="${MODULUS:-64}"
TAG="${TAG:-$INVARIANT}"

EXTRA=()
if [[ -n "${BURAU_SPECS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA+=(--burau-specs ${BURAU_SPECS})
fi

OUT="$SHARD_DIR/compinv/n${N}-${TAG}-${SLURM_ARRAY_TASK_ID}.jsonl"

python "$REPO_ROOT/run_component_invariants.py" \
  --desired "$DESIRED" \
  --census "$CENSUS" \
  --hits "$HITS" \
  --invariant "$INVARIANT" \
  --nq-class "$NQ_CLASS" \
  --record-shard "${SLURM_ARRAY_TASK_ID}/${MODULUS}" \
  --resume \
  "${EXTRA[@]}" \
  --output "$OUT"
