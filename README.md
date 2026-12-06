# G1 pit escape

<p align="center"><img src="assets/pit_escape.webp" width="800" alt="The simulated G1 climbs the shaft wall, leaps across the gap to the rim and stands outside the pit"></p>

A simulated Unitree G1 humanoid escapes a stone pit: it climbs the wall, ducks as bats burst out, leaps a gap to
catch the rim and climbs out. Every motion is a reinforcement-learning policy driving the robot in MuJoCo physics
with the G1's motor torque limits. Blender only renders the recorded runs.

## Results

| Shot | Policy | Result (played once from the start, no noise) |
| --- | --- | --- |
| Climb the wall (9 s) | `checkpoints/climb.pt`, 1,500 iterations | Climbs 0.9 m hand over hand, torso within 5 cm of the plan, never falls |
| Leap and climb out (14.6 s) | `checkpoints/hero.pt`, 5,000 iterations | Leaps a 0.55 m gap, catches the rim 1.45 m up, climbs out and stands, ends 8 cm from the plan, never falls |

The same leap, played by each saved checkpoint during training:

| Iterations | 0 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Outcome | falls in | falls in | falls in | collapses | falls in | won't jump | catches the rim | catches the rim | catches the rim |

Training: one laptop GPU (RTX 5080), 4,096 simulated robots in parallel, about 3 hours in total.

## Method

```mermaid
flowchart LR
  KP["Key poses<br/>hips, torso, feet, palms"] --> IK["Inverse kinematics<br/>+ ballistic arc for the flight"]
  IK --> REF["Reference motion<br/>50 Hz"]
  REF --> RL["RL tracking policy (PPO)<br/>4,096 G1s in MuJoCo Warp"]
  RL --> GATE{"Played once, no noise:<br/>no fall, hands latched,<br/>ends on the plan?"}
  GATE -- "no" --> EASE["Ease the plan,<br/>keep training"] --> KP
  GATE -- "yes" --> RUN["Recorded physics run"] --> BL["Rendered in Blender"]
```

- **Plan.** Each shot is a few key poses. Whole-body inverse kinematics turns them into a 50 Hz motion, and the leap
  follows the exact ballistic arc between takeoff and catch. The set (stones, rim, holds) is built around the motion.
- **Learn.** BeyondMimic-style motion tracking in [mjlab](https://github.com/mujocolab/mjlab). The policy sees the
  next frame of the plan, its own body state and which hands are latched, outputs joint targets at 50 Hz, and is
  rewarded for staying close to the plan.
- **Hands.** The G1's fingers cannot carry its weight, so each hand is a hook: it latches onto a hold when the plan
  puts it there and the palm is within 10 cm. The arm motors still carry the load.
- **Legs climb.** A pull-up needs about 43 Nm per elbow against 25 Nm available, so the legs drive every climb from
  footholds and the arms hold and steer.
- **What failed first.** A 0.70 m gap was never learned: the policy fell in, or learned not to jump at all. A 0.55 m
  gap with a lower rim was learned about 400 iterations later.

## Limits

A replay audit (`g1b/physics_audit.py`) of the final runs:

- The knees reach 19.4 to 21.3 rad/s at the takeoff, at or just over their 20 rad/s rating.
- Hips hit their torque limit 0.1 % of the time; the 5 Nm wrists saturate while hanging.
- Hooks never slip, and they pull the palm onto the hold (about 10 cm at the leap catch).
- The ankles are limited to 50 Nm as in mjlab's G1 model; Unitree's revised URDF lists 35 Nm.
- The policy reads its body velocity from the simulator and does not see the scene; it follows a timed plan.
- Simulation only. Nothing here has run on hardware.

## Repository

- `g1b/`: motion planning, inverse kinematics, training tasks, rollout and the physics audit
- `motions/`: planned motions, recorded runs, and the leap played by each checkpoint (`falls/`)
- `checkpoints/`: the final policies
- `blender/`: the scene, realism modules and camera shots
- `scripts/`: stopping rule, checkpoint attempts, rendering

Requires mjlab 1.2.0 (MuJoCo 3.16, MuJoCo Warp 3.8) and Blender 4.5. Commands are in [REPRODUCE.md](REPRODUCE.md).
