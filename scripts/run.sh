#!/bin/bash
# Master entry point for the pseudoline census pipeline.
#
# Default: full Slurm pipeline with sbatch --wait (N=11 by default).
#
#   N=9 ./scripts/run.sh
#   N=11 ./scripts/run.sh
#   SCOPE=bfp-sibling N=11 ./scripts/run.sh
#   SCREEN_MODE=fp ALL=1 ./scripts/run.sh
#   SKIP_LCS=1 ./scripts/run.sh
#   ./scripts/run.sh local
#   ./scripts/run.sh stages
#
# Env: N  SCREEN_MODE=exact|fp  SCOPE=all|bfp-sibling  ALL=1  NWORKERS
#      INVARIANT=lcs  ATTEMPTS=40  SKIP_LCS=1
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPTS_DIR/env.sh"

cmd="${1:-pipeline}"
if [[ $# -gt 0 ]]; then
  shift
fi

print_stages() {
  cat <<EOF
n=${N} pipeline (workdir: scripts/)
-----------------------------
1) sbatch --wait slurm_census.sh
2) merge census
3) sbatch --wait slurm_bfp.sh
4) merge bfp
5) sbatch --wait slurm_exact.sh   (or slurm_fp.sh if SCREEN_MODE=fp)
6) merge screen → output/desired_n${N}.json
7) sbatch --wait slurm_lcs.sh     (skip with SKIP_LCS=1)
8) merge lcs

Local (no Slurm): same 8 stages, N=${N} ./scripts/run.sh local
EOF
}

usage() {
  cat <<'EOF'
Usage: N=<lines> ./scripts/run.sh [command]

Commands:
  pipeline   (default) full Slurm pipeline with sbatch --wait
  local                full pipeline with local workers (no Slurm)
  stages               print ordered stages
  help                 show this help

Examples:
  N=9 ./scripts/run.sh
  N=11 ./scripts/run.sh
  SCOPE=bfp-sibling ./scripts/run.sh
  SCREEN_MODE=fp ALL=1 ./scripts/run.sh
  SKIP_LCS=1 ./scripts/run.sh
  N=9 NWORKERS=4 ./scripts/run.sh local
EOF
}

run_pipeline() {
  scripts_cd
  activate_env

  local screen_mode="${SCREEN_MODE:-exact}"
  local screen_slurm="$SCRIPTS_DIR/slurm_exact.sh"
  if [[ "$screen_mode" == "fp" ]]; then
    screen_slurm="$SCRIPTS_DIR/slurm_fp.sh"
  else
    screen_mode=exact
  fi

  echo "=== pipeline N=${N} ==="

  echo "[1/8] census"
  sbatch --wait --export=ALL "$SCRIPTS_DIR/slurm_census.sh"

  echo "[2/8] merge census"
  bash "$SCRIPTS_DIR/merge_census.sh"

  echo "[3/8] BFP"
  sbatch --wait --export=ALL "$SCRIPTS_DIR/slurm_bfp.sh"

  echo "[4/8] merge BFP"
  bash "$SCRIPTS_DIR/merge_bfp.sh"

  echo "[5/8] ${screen_mode} screen (SCOPE=${SCOPE:-default})"
  sbatch --wait --export=ALL "$screen_slurm"

  echo "[6/8] merge screen + desired report"
  SCREEN_MODE="$screen_mode" bash "$SCRIPTS_DIR/merge_screen.sh"

  if [[ "${SKIP_LCS:-0}" == "1" ]]; then
    echo "[7/8] skip LCS (SKIP_LCS=1)"
    echo "[8/8] skip LCS merge"
  else
    echo "[7/8] LCS / component invariants"
    sbatch --wait --export=ALL "$SCRIPTS_DIR/slurm_lcs.sh"

    echo "[8/8] merge LCS"
    bash "$SCRIPTS_DIR/merge_lcs.sh"
  fi

  echo "DONE (N=${N})"
}

case "$cmd" in
  help|-h|--help) usage ;;
  stages) print_stages ;;
  local) bash "$SCRIPTS_DIR/local64.sh" "$@" ;;
  pipeline|run|all)
    run_pipeline
    ;;
  *)
    echo "unknown command: $cmd" >&2
    usage >&2
    exit 1
    ;;
esac
