#!/bin/bash
# Merge screen shards + write $OUT_DIR/desired_n${N}.json.
# SCREEN_MODE=exact (default) or fp.
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
scripts_cd
activate_env

SCREEN_MODE="${SCREEN_MODE:-exact}"
shopt -s nullglob
if [[ "$SCREEN_MODE" == "fp" ]]; then
  SHARDS=("$OUT_DIR/screen_n${N}_bfp.jsonl" "$SHARD_DIR/fp/n${N}-fp-"*.jsonl)
else
  SCREEN_MODE=exact
  SHARDS=("$OUT_DIR/screen_n${N}_bfp.jsonl" "$SHARD_DIR/exact/n${N}-exact-"*.jsonl)
fi
if [[ ${#SHARDS[@]} -lt 2 ]]; then
  echo "missing screen shards for mode=$SCREEN_MODE N=$N" >&2
  exit 1
fi

python "$REPO_ROOT/run_realizability_screen.py" \
  --merge-shards "${SHARDS[@]}" \
  --output "$OUT_DIR/screen_n${N}.jsonl"

export SCREEN_MODE N OUT_DIR
export PYTHONPATH
python - <<'PY'
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import run_realizability_screen as screen

mode = os.environ.get("SCREEN_MODE", "exact")
n = os.environ["N"]
out = Path(os.environ["OUT_DIR"])
records = screen.load_census_records(
    [out / f"census_n{n}.jsonl"], require_oms=True
)
statuses = defaultdict(dict)
status_counts = Counter()
with (out / f"screen_n{n}.jsonl").open() as handle:
    for line in handle:
        row = json.loads(line)
        statuses[row["incidence_id"]][row["chirotope"]] = row
        status_counts[row["status"]] += 1

summary = {
    "n": int(n),
    "mode": mode,
    "incidences_with_oms": len(records),
    "oriented_matroids_screened": sum(len(v) for v in statuses.values()),
    "status_counts": dict(status_counts),
    **screen.summarize_hits(records, statuses, mode=mode),
}
(out / f"desired_n{n}.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)

brief = {
    k: summary[k]
    for k in summary
    if k
    not in {
        "desired_hits",
        "potential_desired_hits",
        "potential_desired_only_hits",
    }
}
print(json.dumps(brief, indent=2, sort_keys=True))
print("certified desired hits:", summary["desired_hit_count"])
print(
    "potential desired hits:",
    summary["potential_desired_hit_count"],
    f"(of which {summary['potential_desired_only_count']} are not BFP-certified)",
)
PY

echo "wrote $OUT_DIR/screen_n${N}.jsonl and $OUT_DIR/desired_n${N}.json (mode=$SCREEN_MODE)"
