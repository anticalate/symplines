#!/bin/bash
# Full pipeline on one machine (no Slurm).
# N=9 NWORKERS=4 ./scripts/run.sh local
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
scripts_cd
activate_env

NWORKERS="${NWORKERS:-64}"
SCREEN_MODE="${SCREEN_MODE:-exact}"
resolve_scope "$SCREEN_MODE"

echo "=== local pipeline N=${N} workers=${NWORKERS} ==="

echo "[1/8] combinatorial census (${NWORKERS} workers)"
pids=()
for i in $(seq 0 $((NWORKERS - 1))); do
  python "$REPO_ROOT/run_census.py" "$N" \
    --incidence-shard "${i}/${NWORKERS}" \
    --resume \
    --output "$SHARD_DIR/census/n${N}-${i}.jsonl" \
    >"$LOG_DIR/n${N}-census-${i}.out" 2>"$LOG_DIR/n${N}-census-${i}.err" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

echo "[2/8] merge census"
bash "$SCRIPTS_DIR/merge_census.sh"

echo "[3/8] BFP screen (${NWORKERS} workers)"
pids=()
for i in $(seq 0 $((NWORKERS - 1))); do
  python "$REPO_ROOT/run_realizability_screen.py" "$OUT_DIR/census_n${N}.jsonl" \
    --mode bfp \
    --record-shard "${i}/${NWORKERS}" \
    --resume \
    --output "$SHARD_DIR/bfp/n${N}-bfp-${i}.jsonl" \
    >"$LOG_DIR/n${N}-bfp-${i}.out" 2>"$LOG_DIR/n${N}-bfp-${i}.err" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

echo "[4/8] merge BFP"
bash "$SCRIPTS_DIR/merge_bfp.sh"

echo "[5/8] ${SCREEN_MODE} screen (${NWORKERS} workers; scope=${SCOPE})"
pids=()
if [[ "$SCREEN_MODE" == "fp" ]]; then
  shard_dir="$SHARD_DIR/fp"
  out_prefix="n${N}-fp"
else
  SCREEN_MODE=exact
  shard_dir="$SHARD_DIR/exact"
  out_prefix="n${N}-exact"
fi
for i in $(seq 0 $((NWORKERS - 1))); do
  python "$REPO_ROOT/run_realizability_screen.py" "$OUT_DIR/census_n${N}.jsonl" \
    --mode "$SCREEN_MODE" \
    --scope "$SCOPE" \
    --prior "$OUT_DIR/screen_n${N}_bfp.jsonl" \
    --record-shard "${i}/${NWORKERS}" \
    --attempts "${ATTEMPTS:-40}" \
    --resume \
    --output "${shard_dir}/${out_prefix}-${i}.jsonl" \
    >"$LOG_DIR/${out_prefix}-${i}.out" 2>"$LOG_DIR/${out_prefix}-${i}.err" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

echo "[6/8] merge screen + desired-hit report (mode=${SCREEN_MODE})"
SCREEN_MODE="$SCREEN_MODE" bash "$SCRIPTS_DIR/merge_screen.sh"

if [[ "${SKIP_LCS:-0}" == "1" ]]; then
  echo "[7/8] skip LCS (SKIP_LCS=1)"
  echo "[8/8] skip LCS merge"
else
  INVARIANT="${INVARIANT:-lcs}"
  HITS="${HITS:-desired}"
  NQ_CLASS="${NQ_CLASS:-4}"
  TAG="${TAG:-$INVARIANT}"
  DESIRED="${DESIRED:-$OUT_DIR/desired_n${N}.json}"
  CENSUS="${CENSUS:-$OUT_DIR/census_n${N}.jsonl}"
  EXTRA=()
  if [[ -n "${BURAU_SPECS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA+=(--burau-specs ${BURAU_SPECS})
  fi

  echo "[7/8] LCS / component invariants (${NWORKERS} workers; invariant=${INVARIANT})"
  pids=()
  for i in $(seq 0 $((NWORKERS - 1))); do
    python "$REPO_ROOT/run_component_invariants.py" \
      --desired "$DESIRED" \
      --census "$CENSUS" \
      --hits "$HITS" \
      --invariant "$INVARIANT" \
      --nq-class "$NQ_CLASS" \
      --record-shard "${i}/${NWORKERS}" \
      --resume \
      "${EXTRA[@]}" \
      --output "$SHARD_DIR/compinv/n${N}-${TAG}-${i}.jsonl" \
      >"$LOG_DIR/n${N}-${TAG}-${i}.out" 2>"$LOG_DIR/n${N}-${TAG}-${i}.err" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done

  echo "[8/8] merge LCS"
  bash "$SCRIPTS_DIR/merge_lcs.sh"
fi

echo "DONE (N=${N})"
