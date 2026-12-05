# G1 pit escape

A Unitree G1 humanoid escapes a stone pit in simulation, inspired by the prison-pit scene of a well-known film:
it climbs the shaft wall, ducks as bats burst from the wall, leaps across a gap to catch the rim, climbs the last
stones and stands up outside. Every motion is a trained reinforcement-learning policy running in MuJoCo physics
with the G1's real motor limits.

## Results

Each policy was played once from the start of its shot, with no noise and no help.

| Shot | Policy | What it does |
| --- | --- | --- |
| Climb the shaft wall (9 s) | `checkpoints/climb.pt` (iteration 1,500) | Climbs two cycles (0.9 m) hand over hand on stones; torso within 5 cm of the plan throughout (3 cm on average); hands on their holds 100 % of the planned time; never falls. |
| Bats, leap, climb out (14.6 s) | `checkpoints/hero.pt` (iteration 5,000) | Ducks, rises, leaps a 0.55 m gap (planned takeoff 2.4 m/s), latches the rim 1.45 m above the slab at 4.74 s (planned 4.80 s), climbs three stones and steps out, then gets up the way the film's hero does (leans forward with the arms hanging loose, straightens, turns to its left and looks up). Ends 8 cm from the planned spot; hands latched 100 % of the planned time; torso within 16 cm of the plan at every moment (5 cm on average); arms within 0.10 rad of the plan on average after the climb-out; never falls. |

Learning the leap. The same leap, started from the crouch, played once by each saved checkpoint of the hero
policy (pit 13 m deep with round walls):

| Training iterations | 0 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Outcome | falls in | falls in | falls in | collapses on the slab | falls in | refuses to jump, sits back | catches the rim | catches the rim | catches the rim |

Training took about 3.5 hours in total on one laptop GPU (RTX 5080), 4,096 simulated robots in parallel, including a
1,000-iteration top-up for the new ending (below).

## Method

Every motion in the video comes from a reinforcement-learning policy driving the simulated robot. A planned motion
says where the body should be; the policy has to produce joint commands that make the real dynamics follow it.

```mermaid
flowchart TD
  subgraph PLAN["1. Plan the motion (no motion capture)"]
    KP["Key poses for the hips, torso, feet and palms"] --> IK["Whole-body inverse kinematics<br/>on the MuJoCo G1 model, 50 Hz"]
    BA["Exact ballistic arc of the centre of mass<br/>for the push-off and flight"] --> IK
    IK --> SET["Set built around the motion:<br/>slab, gap, stones, rim and holds"]
  end
  subgraph LEARN["2. Learn to perform it (reinforcement learning)"]
    SIM["4,096 simulated G1s in parallel (MuJoCo Warp)<br/>real masses, joint ranges and motor torque limits<br/>hands as hooks that latch onto holds"]
    POL["Tracking policy trained with PPO<br/>sees: the next frame of the plan, its own body state,<br/>which hands are latched<br/>outputs: joint position targets at 50 Hz"]
    SIM -- "body state, reward for staying close to the plan" --> POL
    POL -- "joint targets" --> SIM
  end
  IK -- "reference motion" --> SIM
  SET --> SIM
  POL --> GATE{"Stopping rule, every few hundred iterations:<br/>played once from the start with no noise:<br/>never falls, hands latched at least 80 %,<br/>ends near the planned spot"}
  GATE -- "not learned" --> EASE["Ease the plan (narrower gap, lower rim)<br/>and continue from the last policy"]
  EASE --> KP
  GATE -- "passes" --> RUN["One recorded run in physics"]
  RUN --> AUDIT["Physics audit: joint speeds against motor ratings,<br/>time at the torque limit, hook latches"]
  RUN -.-> VID["Shown as it is in the video"]
```

The hero policy was trained in three stages, each continuing from the previous one:

```mermaid
flowchart LR
  H1["First plan: 0.70 m gap, rim 1.55 m above the slab<br/>iterations 0 to 2,500<br/>learned to sit back instead of leaping"]
  H2["Easier leap: 0.55 m gap, rim 1.45 m<br/>iterations 2,500 to 4,000<br/>leap learned about 400 iterations in"]
  H3["Ending matched to the film's hero<br/>iterations 4,000 to 5,000<br/>passed the stopping rule at 5,000"]
  H1 --> H2 --> H3
```

**Robot and limits.** The G1 model from mjlab (29 joints, 33.3 kg) with position-controlled joints and Unitree's
effort limits: 25 Nm at the shoulders, elbows and wrist roll, 5 Nm at wrist pitch and yaw, 88 to 139 Nm at the hips
and knees, 50 Nm at the ankles. Two consequences shaped the whole design:

- A dead-hang pull-up needs about 43 Nm per elbow, so the arms alone cannot lift the robot. Every climb is driven by
  the legs from footholds, with the arms holding and steering, which is also how people climb.
- The G1 has no fingers that can carry its weight. Hands are modelled as hooks: a ball-joint constraint between the
  palm and a hold switches on when the planned motion says the hand is on that hold and the palm is within 10 cm of
  it, and switches off when the plan releases the hand. The arm motors still carry all the load. The policy sees
  whether each hand is latched.

**Planned motions (no motion capture).** Each shot is written as key poses for the hips, torso, feet and palms,
then solved into a 50 Hz joint trajectory with a whole-body inverse-kinematics solver on the MuJoCo model (damped
least squares, joints kept inside 90 % of their range, a term that keeps consecutive frames close). During push-off
and flight the centre of mass follows an exact ballistic arc between the takeoff pose and the catch pose, so the
leap is physically consistent before training starts. The set is then built around the motion: footholds where the
feet land, holds and the rim where the hands catch. Checks on the plan: centre of mass over the feet in every
pose on the slab, overlap with the set, joint speeds.

- Hero shot: stand on the slab, duck, rise, crouch, leap, latch the rim with both hands, feet onto a stone, lean back
  from the wall, step up three stones, step onto the rim, release, stand.
- Climb shot: a ladder pattern; with both hands latched the feet step up 0.45 m, then each hand re-latches 0.45 m
  higher (four holds per hand).

**Training.** Motion tracking in the style of BeyondMimic, as implemented in mjlab 1.2 (MuJoCo Warp), trained with
PPO (rsl_rl; actor and critic networks 512-256-128). The policy runs at 50 Hz (physics at 200 Hz) and outputs joint
position targets. It observes the next frame of the plan (joint angles and velocities, torso pose relative to its
own), its body velocities, joint states, last action and the latch state of each hand. The reward is for staying
close to the planned body positions, orientations and velocities, minus small penalties for jerky actions, joint
limits and self-collision. Episodes start at random moments of the plan with small pose and velocity noise, and
sampling favours the moments where episodes keep failing, with a uniform floor (mjlab's adaptive_uniform_ratio,
raised from 0.1 to 0.25) so no part is starved.
An episode ends when the torso or a hand or foot drifts more than 25 cm vertically from the plan, or the torso tilts
too far. Randomised: torso centre of mass, joint encoder offsets, foot friction (0.8 to 1.2). No random pushes.

**Stopping rule.** Every 500 iterations a checkpoint was played once from the start of its shot with no noise.
Training stopped as soon as the robot never fell, kept its hands latched at least 80 % of the planned time and
ended within 35 cm (hero) or 30 cm (climb) of the plan.

**What failed first, and the fix.** The first hero plan asked for a 0.70 m gap and a rim 1.55 m above the slab, a
2.97 m/s takeoff. Torque was not the limit (that takeoff needs about 64 Nm per knee on average against 139 Nm
available), but learning was. After 2,000 iterations the policy pushed off almost straight up (0.3 m/s forward
against the 1.47 m/s needed) and dropped into the gap. A leap-only test trained for 500 iterations on just the
crouch-to-catch clip learned to sit back down on the slab instead of jumping: a half jump ends in the gap, so not
jumping scored better. The second plan narrowed the gap to 0.55 m and lowered the rim to 1.45 m (a 2.42 m/s
takeoff), widened the catch window from 6 cm to 10 cm so near misses still latch, and raised the uniform floor of
episode starts. Warm-started from the first policy at 2,500 iterations, it learned the leap about 400 iterations
later and the whole shot from the first frame by iteration 3,500.

**The ending, redone to match the film.** In the first plan the robot snapped upright after the climb-out and held
still. The ending was re-planned from the film's hero: the robot rises leaning forward with its arms hanging loose
(the upper arms stay vertical as the torso leans), straightens, turns to its left and looks up, and keeps moving for
3 s more instead of holding a pose. Played as it was on the new plan, the iteration-4,000 policy ended 1.1 m from the
planned spot, close to the ground. It was topped up from iteration 4,000 on the new plan with the same stopping rule
(ending within 15 cm) plus one more condition: the arms must follow the new ending, with a mean shoulder and elbow
error under 0.12 rad from the climb-out to the end. It passed at iteration 5,000 (0.10 rad), 28 minutes of training.

## How physical is it

The robot's motion is physics: every frame comes from the policy driving a simulated G1 (real masses, inertias,
joint ranges and motor torque limits; MuJoCo contacts and friction against rigid stone). A replay audit of both
final runs (`g1b/physics_audit.py`) measured (two replays of the same policy differ slightly, so the hero
column gives the range over two replays):

| | Climb | Bats, leap, climb out |
| --- | --- | --- |
| Peak joint speed vs motor rating | elbow 17.2 of 37 rad/s, knee 8.5 of 20 | knee 19.4 to 21.3 of 20 rad/s at the takeoff (at or just over its rating), ankle 21 to 33 of 37 |
| Hips and knees at their torque limit | never | hips 0.1 % of the time (up to 80 ms), knees never |
| Wrists (5 Nm) at their torque limit | 24 % of the time, up to 2.1 s in a row (they yield while hanging) | 4 to 5 % of the time, up to 0.6 s |
| Palm distance from the hold when the hook engaged | 1.3 to 3.5 cm | 8 to 13.5 cm one step before the hook engaged at the leap catch |

What is idealised or missing:

- The hands are hooks, not fingers. A hook never slips or breaks, and when it engages it pulls the palm onto the
  hold: by up to 3.5 cm on the climb and by about 10 cm at the leap catch (the catch window is 10 cm because the
  leap did not learn with 6 cm).
- The policy reads its body velocity from the simulator (with training noise); a real robot would need state
  estimation. It does not see the scene; it follows the timed plan.
- Simulation only. Nothing here has run on hardware.

## Folders

- `g1b/`: method code. `choreo_hero.py`, `choreo_climb.py` (planned motions), `ik.py` (whole-body IK),
  `set_hero.py`, `set_climb.py` (the sets), `grip_task.py`, `hero_task.py`, `climb_task.py` (training tasks with
  hook grips), `to_npz.py` (plan to mjlab motion file), `train.py` (training), `rollout.py` (play a policy once),
  `check_ref.py` (checks on the plan), `physics_audit.py` (torques, speeds, hook latches of a run), `preview.py` and
  `pit_visual.py` (quick MuJoCo previews), `export_blender.py` (a run for Blender), `film.py` (the training grid and
  the film cut).
- `motions/`: the planned motions in mjlab's format (`hero_plan.npz`, `climb_plan.npz`) and the recorded runs
  (`hero_run.npz`, `climb_run.npz`). `motions/falls/`: the leap from the crouch (`plan.npz`) and its attempt by each
  saved checkpoint (`it0.npz` to `it4000.npz`).
- `checkpoints/`: the final policies, `hero.pt` and `climb.pt`.
- `blender/`: `build_scene.py` (the scene, keyed from an exported run), `realism/` (ground, pit, well head, fort and
  vegetation, and `integrate.py`, which fits them together), `shots/` (cameras, light and slow motion of each shot).
- `assets/`: stone and sand textures.
- `scripts/`: `gate.sh` (the stopping rule), `falls.sh` (the checkpoint attempts), `render.sh` (export, render and
  cut the film).
- Commands to reproduce: `REPRODUCE.md`.

Python env: `~/miniforge3/envs/supermimic` (mjlab 1.2.0, MuJoCo 3.16, MuJoCo Warp 3.8), used with `PYTHONPATH=.`.
