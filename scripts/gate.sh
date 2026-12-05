#!/bin/bash
# The stopping rule. Usage:
#   scripts/gate.sh <train_pid> <run_dir> <task> <motion> <first_iter> <every> <max_end_err> [max_arm_err]
# Plays each new checkpoint (>= first_iter, a multiple of every) once from t=0 and stops training (by PID) as soon as
# the robot never falls, keeps its hands latched >= 80 % of the time the plan says so and ends within max_end_err (m)
# of the plan (for the hero, standing on the rim). With max_arm_err (rad, used for the hero ending) the mean shoulder
# and elbow error from 9.2 s (the climb-out) to the end must also be below it.
# Each play is saved as logs/gate/<task>_it<N>.npz.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
PY=${PY:-$HOME/miniforge3/envs/supermimic/bin/python}
PID=$1; RUN=$2; TASK=$3; MOTION=$4; FIRST=$5; EVERY=$6; MAXERR=$7; MAXARM=$8
mkdir -p logs/gate
echo "[gate $TASK] pid $PID run $RUN $(date)"
seen=""
while kill -0 $PID 2>/dev/null; do
  for CK in $(ls $RUN/model_*.pt 2>/dev/null | sort -V); do
    N=$(basename $CK .pt | cut -d_ -f2)
    if [ "$N" -ge "$FIRST" ] && [ $((N % EVERY)) -eq 0 ] && [[ " $seen " != *" $N "* ]]; then
      seen="$seen $N"; sleep 20
      OUT=logs/gate/${TASK}_it$N.npz
      $PY -m g1b.rollout --task $TASK --checkpoint $CK --motion $MOTION --out $OUT > logs/gate/${TASK}_it$N.log 2>&1
      OK=$($PY -c "
import numpy as np, json
s=json.loads(str(np.load('$OUT', allow_pickle=True)['summary']))
ok = (not s['fell']) and s['latched_when_ref_grips']>0.8 and s['end_pelvis_err_m']<$MAXERR and s.get('on_rim_at_end', True)
arm = ''
if '$MAXARM':
  import mujoco
  from g1b.choreo_hero import build_model
  r = np.load('$OUT', allow_pickle=True); q = r['qpos']; fps = int(r['fps']); jp = np.load('$MOTION')['joint_pos']
  m = build_model(); names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, k) for k in range(1, m.njnt)]
  ids = [k for k, j in enumerate(names) if 'shoulder' in j or 'elbow' in j]
  a, b = int(9.2 * fps), min(len(q), len(jp)) - 1
  e = np.abs(q[a:b, 7:][:, ids] - jp[a:b][:, ids]).mean()
  ok = ok and e < float('$MAXARM'); arm = f'arm_err_mean={e:.3f} '
print(int(bool(ok)), arm + json.dumps({k: (round(v,3) if isinstance(v,float) else v) for k,v in s.items()}))" 2>/dev/null)
      echo "[gate $TASK] it $N -> $OK $(date)"
      if [ "${OK:0:1}" = "1" ]; then echo "[gate $TASK] success at $N, stopping pid $PID"; kill $PID; exit 0; fi
    fi
  done
  sleep 90
done
echo "[gate $TASK] training ended $(date)"
