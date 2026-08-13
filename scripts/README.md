# Pipeline scripts

Master: [`run.sh`](run.sh). Line count is `N` (default 11).

Local and Slurm run the same eight stages: census, merge, BFP, merge, exact/fp
screen, merge + desired report, LCS, merge LCS. Skip the last two with
`SKIP_LCS=1`.

```bash
N=9 NWORKERS=4 ./scripts/run.sh local
N=11 ./scripts/run.sh
SCOPE=bfp-sibling ./scripts/run.sh
SCREEN_MODE=fp ALL=1 ./scripts/run.sh
SKIP_LCS=1 ./scripts/run.sh
./scripts/run.sh stages
```

Products: repo-root `output/`, `shards/`, and `logs/`.
