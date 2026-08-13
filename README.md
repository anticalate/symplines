# symplines

Standalone code for a **core pseudoline arrangement census**, a
**realizability screen**, and **LCS invariants** of arrangement complements.

Runtime: SageMath (GAP package `nq` for LCS), nauty's `genbg`, SciPy, `pycosat`.

## Setup

```bash
conda env create -f environment.yml
conda activate symplines
python -m pytest -q
```

Pipeline scripts also accept a conda env named `sage` or `math`.

## Pipeline

```text
census  →  screen (BFP, then exact)  →  invariants (LCS, …)
```

| Stage | CLI | Output |
| --- | --- | --- |
| Census | `run_census.py` | thin census JSONL |
| Screen | `run_realizability_screen.py` | thin status rows |
| Invariants | `run_component_invariants.py` | per-component LCS (default) |

Local and Slurm both run all three stages (eight steps with merges). Skip LCS
with `SKIP_LCS=1`.

### Census (combinatorial only)

```bash
python run_census.py 9 --output census_n9.jsonl
```

Records contain incidence id/blocks, OM words, and passage component
membership. No realizability, passage edges, or wirings.

Shard incidence generation:

```bash
N=11
python run_census.py "$N" --incidence-shard 0/64 \
  --output "shards/census/n${N}-0.jsonl" --resume
```

### Realizability screen

Default mode is **exact** (BFP → FMM / Gröbner / numerical lift to QQ/AA).
Statuses: `realizable` / `nonrealizable` / `unknown`.

Recommended two-pass (BFP is cheap; exact is not):

```bash
python run_realizability_screen.py census_n9.jsonl \
  --mode bfp --output screen_bfp.jsonl

python run_realizability_screen.py census_n9.jsonl \
  --mode exact --prior screen_bfp.jsonl \
  --output screen.jsonl --summary desired.json
```

Fast floating-point triage:

```bash
python run_realizability_screen.py census_n9.jsonl \
  --mode fp --output screen_fp.jsonl --summary desired_fp.json
```

`--scope` applies to both exact and fp:

- `all` (default): every OM
- `bfp-sibling`: only incidences with a BFP-NR OM; stop a component once
  one R witness is found

### LCS invariants

For each desired hit, recover a wiring for one OM in every passage component
(Goodman–Pollack from the chirotope), then compute braid monodromy and the
chosen invariant (default: GAP NQ LCS).

```bash
python run_component_invariants.py \
  --desired desired.json \
  --census census_n9.jsonl \
  --invariant lcs \
  --output component_invariants_lcs.jsonl
```

```python
from symplines.invariants import lcs_quotients

data = lcs_quotients(G, nilpotency_class=4)
```

## Package layout

| Module | Role |
| --- | --- |
| `symplines/incidence_enum.py` | Melchior-admissible incidence cores via `genbg` |
| `symplines/oriented_matroids.py` | Rank-3 OM enumeration + local-wall passages |
| `symplines/realizability.py` | BFP / FMM / Gröbner / numerical lift |
| `symplines/core_wiring.py` | Goodman–Pollack chirotope → wiring |
| `symplines/wiring.py` | Braid monodromy and projective π₁ |
| `symplines/invariants.py` | GAP NQ LCS, quotients, Alexander, … |
| `symplines/pipeline_io.py` | Shared census/screen JSONL + sharding helpers |

## Cluster / local pipeline

Everything lives under [`scripts/`](scripts/). Line count is `N` (default 11).
Both entry points run census → BFP → exact/fp screen → LCS:

```bash
N=9 NWORKERS=4 ./scripts/run.sh local    # no Slurm
N=11 ./scripts/run.sh                    # Slurm + sbatch --wait
SCOPE=bfp-sibling ./scripts/run.sh
SCREEN_MODE=fp ALL=1 ./scripts/run.sh    # FP instead of exact
SKIP_LCS=1 ./scripts/run.sh
./scripts/run.sh stages
```

`--scope all|bfp-sibling` is shared by exact and fp. `ALL=1` (alias `FP_ALL=1`)
forces `scope=all`. Products go under repo-root `output/`, `shards/`, and `logs/`.
