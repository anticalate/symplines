#!/bin/bash
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
scripts_cd
activate_env

shopt -s nullglob
shards=("$SHARD_DIR/bfp/n${N}-bfp-"*.jsonl)
if [[ ${#shards[@]} -eq 0 ]]; then
  echo "no BFP shards matching $SHARD_DIR/bfp/n${N}-bfp-*.jsonl" >&2
  exit 1
fi

python "$REPO_ROOT/run_realizability_screen.py" \
  --merge-shards "${shards[@]}" \
  --output "$OUT_DIR/screen_n${N}_bfp.jsonl"

python - <<PY
import json
from collections import Counter
rows=[json.loads(l) for l in open("${OUT_DIR}/screen_n${N}_bfp.jsonl")]
print('OM rows', len(rows))
print('statuses', dict(Counter(r['status'] for r in rows)))
nr=sum(1 for r in rows if r['status']=='nonrealizable')
incs={r['incidence_id'] for r in rows if r['status']=='nonrealizable'}
print('BFP-nonrealizable OMs', nr, 'incidences', len(incs))
PY
echo "wrote $OUT_DIR/screen_n${N}_bfp.jsonl"
