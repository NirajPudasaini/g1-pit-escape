#!/bin/bash
# The falls: plays every saved hero checkpoint (iterations 0 to 4,000, every 500) once from the crouch on
# motions/falls/plan.npz (the easier-leap plan from 3.6 s on, in a pit 13 m deep with round walls) and records each
# attempt as motions/falls/it<N>.npz.
# Usage: scripts/falls.sh <hero_first run dir> <hero_easier run dir>
# Needs the training checkpoints, which are not in the repo: iterations 0 to 2,500 come from the first plan's run,
# 3,000 to 4,000 from the easier leap's run (see REPRODUCE.md). The recorded attempts are in motions/falls/.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
PY=${PY:-$HOME/miniforge3/envs/supermimic/bin/python}
FIRST=$1; EASIER=$2
mkdir -p logs
for spec in 0:$FIRST 500:$FIRST 1000:$FIRST 1500:$FIRST 2000:$FIRST 2500:$FIRST 3000:$EASIER 3500:$EASIER 4000:$EASIER; do
  N=${spec%%:*}; D=${spec#*:}
  $PY -m g1b.rollout --checkpoint $D/model_$N.pt --motion motions/falls/plan.npz --out motions/falls/it$N.npz > logs/falls_it$N.log 2>&1
  echo "it $N exit $? $(date)"
done
echo "[falls] done"
