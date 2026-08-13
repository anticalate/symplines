#!/bin/bash
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
scripts_cd
activate_env

INVARIANT="${INVARIANT:-lcs}"
TAG="${TAG:-$INVARIANT}"
OUT="${OUT:-$OUT_DIR/component_invariants_n${N}_${TAG}.jsonl}"
SHARD_GLOB="${SHARD_GLOB:-$SHARD_DIR/compinv/n${N}-${TAG}-*.jsonl}"

shopt -s nullglob
shards=($SHARD_GLOB)
if [[ ${#shards[@]} -eq 0 ]]; then
  echo "no shards matching $SHARD_GLOB" >&2
  exit 1
fi

python "$REPO_ROOT/run_component_invariants.py" \
  --merge-shards "${shards[@]}" \
  --output "$OUT"
echo "wrote $OUT"
