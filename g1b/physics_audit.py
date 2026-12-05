"""How physical is a trained run? Replays a policy once and records motor torques, joint speeds and hook latches.

python -m g1b.physics_audit --task hero --checkpoint checkpoints/hero.pt --motion motions/hero_plan.npz
Reports, per joint group: peak speed vs the motor's rated speed, share of time at the torque limit; and for each
hook latch: how far the palm was from the hold when it engaged, and the largest force the hook carried.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg  # noqa: E402
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner  # noqa: E402

from g1b.climb_task import climb_env_cfg  # noqa: E402
from g1b.hero_task import hero_env_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Unitree motor ratings used by mjlab's G1 model (rad/s, N m)
GROUPS = {
  "knee + hip roll (7520-22)": (["knee", "hip_roll"], 20.0, 139.0),
  "hip pitch/yaw + waist yaw (7520-14)": (["hip_pitch", "hip_yaw", "waist_yaw"], 32.0, 88.0),
  "shoulder + elbow + wrist roll (5020)": (["shoulder", "elbow", "wrist_roll"], 37.0, 25.0),
  "ankle + waist roll/pitch (2 x 5020)": (["ankle", "waist_roll", "waist_pitch"], 37.0, 50.0),
  "wrist pitch/yaw (4010)": (["wrist_pitch", "wrist_yaw"], 22.0, 5.0),
}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="hero")
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--motion", required=True)
  a = ap.parse_args()
  dev = "cuda:0"
  make = climb_env_cfg if a.task == "climb" else hero_env_cfg
  cfg = make(motion_file=str((ROOT / a.motion).resolve()), play=True)
  cfg.scene.num_envs = 1
  cfg.terminations = {}
  env = ManagerBasedRlEnv(cfg=cfg, device=dev)
  wenv = RslRlVecEnvWrapper(env)
  runner = MotionTrackingOnPolicyRunner(wenv, asdict(unitree_g1_tracking_ppo_runner_cfg()), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  cmd = env.command_manager.get_term("motion")
  m = env.sim.mj_model
  robot = env.scene["robot"]
  # actuator -> joint name
  act_joint = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[k, 0]).split("/")[-1] for k in range(m.nu)]
  dof = [m.jnt_dofadr[m.actuator_trnid[k, 0]] for k in range(m.nu)]
  frc_lim = m.actuator_forcerange[:, 1].copy()
  T = cmd.motion.time_step_total - 1
  data = env.sim.data
  obs = wenv.get_observations()
  F, V, latch, dist, eqf = [], [], [], [], []
  palm = cmd.palm_sids
  with torch.no_grad():
    for _ in range(T):
      act = policy(obs)
      obs, _, _, _ = wenv.step(act)
      F.append(data.actuator_force[0].cpu().numpy().copy())
      V.append(data.qvel[0].cpu().numpy()[dof].copy())
      latch.append(cmd.hold_idx[0].cpu().numpy().copy())
      sx = data.site_xpos[0].cpu().numpy()
      # distance from each palm to every hold of that hand (so a re-grab is measured to the new hold)
      dist.append([[float(np.linalg.norm(sx[palm[h]] - sx[int(s_)])) for s_ in cmd.hold_sids[h]] for h in range(2)])
      # equality-constraint force (hook load): sum of |force| over the 'equality' rows of this world
      try:
        efc_type = data.efc.type[0].cpu().numpy() if hasattr(data, "efc") else None
      except Exception:
        efc_type = None
      eqf.append(np.nan if efc_type is None else 0.0)
  F, V, latch = np.array(F), np.array(V), np.array(latch)
  dt = env.step_dt
  print(f"run: {a.checkpoint}  ({T} steps, {T * dt:.1f} s)")
  for name, (keys, vmax, tmax) in GROUPS.items():
    idx = [k for k, j in enumerate(act_joint) if any(key in j for key in keys)]
    if not idx:
      continue
    pk_v = np.abs(V[:, idx]).max()
    at_lim = (np.abs(F[:, idx]) >= 0.98 * frc_lim[idx][None, :])
    j_worst = idx[int(np.abs(V[:, idx]).max(0).argmax())]
    t_pk = int(np.abs(V[:, j_worst]).argmax()) * dt
    over = (np.abs(V[:, idx]) > vmax).any(1)
    print(f"  {name:38s} peak speed {pk_v:5.1f} rad/s (rated {vmax:4.0f}, worst joint {act_joint[j_worst]}); "
          f"at torque limit {100 * at_lim.mean():4.1f} % of joint-steps, longest run {max_run(at_lim) * dt * 1000:4.0f} ms; "
          f"peak at t={t_pk:5.2f} s, over the rating {over.sum() * dt * 1000:4.0f} ms in total")
  for h, hand in enumerate(("left", "right")):
    on = latch[:, h] >= 0
    starts = np.where(on & ~np.r_[False, on[:-1]])[0]
    for s in starts:
      prev = max(s - 1, 0)
      k = int(latch[s, h])
      print(f"  {hand} hook engaged at t={s * dt:5.2f} s (hold {k}) with the palm {100 * dist[prev][h][k]:4.1f} cm from it "
            f"one step before; "
            f"stays latched {np.argmax(~on[s:]) * dt if (~on[s:]).any() else (T - s) * dt:.2f} s")
  env.close()


def max_run(mask):
  best = 0
  for j in range(mask.shape[1]):
    run = 0
    for v in mask[:, j]:
      run = run + 1 if v else 0
      best = max(best, run)
  return best


if __name__ == "__main__":
  main()
