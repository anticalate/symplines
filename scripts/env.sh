#!/bin/bash
# Shared env for pipeline scripts. Source from scripts in this directory.
# shellcheck disable=SC2034
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPTS_DIR/.." && pwd)"
OUT_DIR="$REPO_ROOT/output"
SHARD_DIR="$REPO_ROOT/shards"
LOG_DIR="$REPO_ROOT/logs"

# Line count for the census / screen / LCS pipeline.
N="${N:-11}"

activate_env() {
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if conda env list | grep -qE '^symplines\s'; then
    conda activate symplines
  elif conda env list | grep -qE '^sage\s'; then
    conda activate sage
  elif conda env list | grep -qE '^math\s'; then
    conda activate math
  fi
}

resolve_scope() {
  # Sets SCOPE from env. Defaults: exact→all, fp→bfp-sibling.
  local mode="${1:-exact}"
  if [[ "$mode" == "fp" ]]; then
    SCOPE="${SCOPE:-bfp-sibling}"
  else
    SCOPE="${SCOPE:-all}"
  fi
  if [[ "${ALL:-0}" == "1" || "${FP_ALL:-0}" == "1" ]]; then
    SCOPE=all
  fi
}

scripts_cd() {
  # Slurm jobs inherit this cwd; keep it as scripts/ so ./env.sh resolves.
  cd "$SCRIPTS_DIR"
  mkdir -p \
    "$LOG_DIR" \
    "$SHARD_DIR"/census "$SHARD_DIR"/bfp "$SHARD_DIR"/exact \
    "$SHARD_DIR"/fp "$SHARD_DIR"/compinv \
    "$OUT_DIR"
  export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export N OUT_DIR SHARD_DIR LOG_DIR REPO_ROOT SCRIPTS_DIR
}
