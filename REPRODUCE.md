# Reproduce

Run from the repo root with `PY=~/miniforge3/envs/supermimic/bin/python` and `PYTHONPATH=.` (the scripts in
`scripts/` set both). Converting plans, training, playing a policy and the audit need a CUDA GPU. The final plans,
recorded runs and policies are in the repo (`motions/`, `checkpoints/`), so any step below can start from them.

## Planned motions

The hero set comes in two sizes: the first plan uses the defaults in `g1b/set_hero.py` (a 0.70 m gap and a rim
1.55 m above the slab); the easier leap (a 0.55 m gap and a rim at 1.45 m) is used from then on. `G1B_END=film` gives
the ending matched to the film's hero (lean, loose arms, turn, look up; motion to 14.6 s).

```bash
SET='{"gap":0.55,"lip_z":1.45,"f1_z":0.50,"f2_z":0.80,"f3_z":1.10}'
# hero, first plan
G1B_HERO_OUT=hero_first_plan_qpos.npz $PY -m g1b.choreo_hero
$PY -m g1b.to_npz motions/hero_first_plan_qpos.npz motions/hero_first_plan.npz hero
# hero, easier leap
G1B_HERO_SET="$SET" G1B_HERO_OUT=hero_easier_plan_qpos.npz $PY -m g1b.choreo_hero
G1B_HERO_SET="$SET" $PY -m g1b.to_npz motions/hero_easier_plan_qpos.npz motions/hero_easier_plan.npz hero
# hero, ending matched to the film: motions/hero_plan.npz
G1B_END=film G1B_HERO_SET="$SET" G1B_HERO_OUT=hero_plan_qpos.npz $PY -m g1b.choreo_hero
G1B_HERO_SET="$SET" $PY -m g1b.to_npz motions/hero_plan_qpos.npz motions/hero_plan.npz hero
# climb: motions/climb_plan.npz
$PY -m g1b.choreo_climb
$PY -m g1b.to_npz motions/climb_plan_qpos.npz motions/climb_plan.npz climb

# checks on a plan: overlap with the set (contact residuals are printed by choreo_*)
G1B_HERO_SET="$SET" MUJOCO_GL=glfw $PY -m g1b.check_ref motions/hero_plan_qpos.npz
```

`choreo_*` write the IK joint trajectory (`*_qpos.npz`); `to_npz` turns it into mjlab's motion file. The set
dimensions are stored in the motion file, so training and rollouts rebuild the same set.

## Training

```bash
# hero, first plan: stopped by hand after model_2500.pt (it does not learn the leap)
$PY -m g1b.train --motion motions/hero_first_plan.npz --num-envs 4096 --iters 10000 --run-name hero_first
# hero, easier leap, warm-started from the first plan at 2,500 (passed the gate at 4,000)
$PY -m g1b.train --motion motions/hero_easier_plan.npz --num-envs 4096 --iters 6000 --run-name hero_easier \
  --resume logs/rsl_rl/g1_hero/<hero_first run>/model_2500.pt
# hero, ending matched to the film: top-up from 4,000 with a checkpoint every 250 (passed at 5,000: checkpoints/hero.pt)
$PY -m g1b.train --motion motions/hero_plan.npz --num-envs 4096 --iters 2000 --run-name hero_ending \
  --resume logs/rsl_rl/g1_hero/<hero_easier run>/model_4000.pt --save-interval 250
# climb (passed at 1,500: checkpoints/climb.pt)
$PY -m g1b.train --task climb --motion motions/climb_plan.npz --num-envs 4096 --iters 6000 --run-name climb
```

Each run is written to `logs/rsl_rl/g1_<task>/<date>_<time>_<run name>/` (the `<... run>` folders above).

The stopping rule runs next to the training:
`scripts/gate.sh <train_pid> <run_dir> <task> <motion> <first_iter> <every> <max_end_err> [max_arm_err]` plays each
new checkpoint once from the start and stops the training by PID when the shot succeeds. The arguments used:

```bash
scripts/gate.sh <pid> <hero_easier run> hero motions/hero_easier_plan.npz 4000 500 0.35
scripts/gate.sh <pid> <hero_ending run> hero motions/hero_plan.npz 4250 250 0.15 0.12
scripts/gate.sh <pid> <climb run> climb motions/climb_plan.npz 1500 500 0.30
# for example, with the training started in the background just before:
sleep 60; scripts/gate.sh $! $(ls -d logs/rsl_rl/g1_climb/*_climb | tail -1) climb motions/climb_plan.npz 1500 500 0.30
```

Each play is saved as `logs/gate/<task>_it<N>.npz`. The hero run in the film (`motions/hero_run.npz`) is the gate's
play of iteration 5,000.

## Playing a policy once

```bash
$PY -m g1b.rollout --checkpoint checkpoints/hero.pt --motion motions/hero_plan.npz --out motions/hero_rollout.npz
$PY -m g1b.rollout --task climb --checkpoint checkpoints/climb.pt --motion motions/climb_plan.npz --out motions/climb_rollout.npz
# torques, joint speeds and hook latches of one replay
$PY -m g1b.physics_audit --task hero --checkpoint checkpoints/hero.pt --motion motions/hero_plan.npz
```

The summary printed at the end reports falls, latch time, the largest torso error and the distance from the planned
end point. `--video renders/preview/hero.mp4` adds a MuJoCo video (needs a display, and `FFMPEG` if ffmpeg is not on
the PATH). Replays of the same policy differ slightly; `motions/hero_run.npz` and `motions/climb_run.npz` are the
runs in the film.

## The falls

`scripts/falls.sh <hero_first run> <hero_easier run>` plays every saved hero checkpoint once (0 to 2,500 from the
first plan's run, 3,000 to 4,000 from the easier leap's run) on `motions/falls/plan.npz` and records
`motions/falls/it<N>.npz`. The plan is the easier-leap plan from 3.6 s (just before the crouch) to its end, in a pit
13 m deep with round walls (`floor_z` -11.9 and `shaft_ring` in its `set_params`). The training checkpoints are not
in the repo; the recorded attempts are.

## Exporting and rendering the film

```bash
scripts/render.sh        # Cycles at 32 samples; scripts/render.sh 64 for more
```

It exports the runs with `g1b.export_blender` (`exports/`), renders the climb, one failed attempt (iteration 1,000),
the nine grid panels and the hero shot with `blender/build_scene.py` and `blender/shots/*.json` (Blender 4.5,
Cycles), encodes them and cuts the film with `g1b.film` (`renders/pit_escape_graded.mp4`). Paths and settings are at
the top of the script. One shot by hand:

```bash
SET='{"gap":0.55,"lip_z":1.45,"f1_z":0.50,"f2_z":0.80,"f3_z":1.10}'   # the hero set, as in Planned motions
G1B_HERO_SET="$SET" $PY -m g1b.export_blender --qpos motions/hero_run.npz --task hero --out exports/hero
blender -b -P blender/build_scene.py -- --export exports/hero --shots blender/shots/hero.json --out renders/hero \
  --engine cycles --res 1920x1080 --samples 32 --frames 0:435
```

`export_blender` builds the hero set from `G1B_HERO_SET`, not from the run, so export each run with the set of its
plan (for the falls, add `"floor_z":-11.9,"shaft_ring":true`).
