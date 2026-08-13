#!/bin/bash
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
scripts_cd
activate_env

shopt -s nullglob
shards=("$SHARD_DIR/census/n${N}-"*.jsonl)
if [[ ${#shards[@]} -eq 0 ]]; then
  echo "no census shards matching $SHARD_DIR/census/n${N}-*.jsonl" >&2
  exit 1
fi

python "$REPO_ROOT/run_census.py" \
  --merge-shards "${shards[@]}" \
  --output "$OUT_DIR/census_n${N}.jsonl"

python "$REPO_ROOT/run_census.py" --summarize "$OUT_DIR/census_n${N}.jsonl" \
  | tee "$OUT_DIR/census_n${N}_summary.json"
echo "wrote $OUT_DIR/census_n${N}.jsonl"
