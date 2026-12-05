"""Convert an IK qpos reference into mjlab's motion npz (body states from mjlab itself).

python -m g1b.to_npz motions/hero_plan_qpos.npz motions/hero_plan.npz
Adds: grip (T, 2) bool, fps, set_params.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul

from g1b.climb_task import climb_env_cfg
from g1b.hero_task import hero_env_cfg


def main(src: str, dst: str, task: str = "hero", device: str = "cuda:0"):
  z = np.load(src, allow_pickle=True)
  qpos = torch.tensor(z["qpos"], dtype=torch.float32, device=device)
  fps = int(z["fps"])
  dt = 1.0 / fps
  T = qpos.shape[0]
  ts = np.arange(T) * dt
  if "grip" in z.files:
    grip = np.asarray(z["grip"])
  else:
    grip = ((ts >= float(z["grip_on"])) & (ts <= float(z["grip_off"])))
    grip = np.stack([grip, grip], 1)

  base_pos = qpos[:, 0:3]
  base_quat = qpos[:, 3:7]  # wxyz (MuJoCo order)
  dof_pos = qpos[:, 7:]
  base_lin_vel = torch.gradient(base_pos, spacing=dt, dim=0)[0]
  dof_vel = torch.gradient(dof_pos, spacing=dt, dim=0)[0]
  q_prev, q_next = base_quat[:-2], base_quat[2:]
  omega = axis_angle_from_quat(quat_mul(q_next, quat_conjugate(q_prev))) / (2 * dt)
  base_ang_vel = torch.cat([omega[:1], omega, omega[-1:]], 0)

  cfg = (climb_env_cfg if task == "climb" else hero_env_cfg)(motion_file="", play=True)
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = dt
  sim_cfg.nconmax = cfg.sim.nconmax
  sim_cfg.njmax = cfg.sim.njmax
  scene = Scene(cfg.scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  assert [n.split("/")[-1] for n in robot.joint_names] == [str(n) for n in z["joint_names"]], "joint order mismatch"

  log = {k: [] for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
  scene.reset()
  for i in range(T):
    root = robot.data.default_root_state.clone()
    root[:, 0:3] = base_pos[i]
    root[:, 3:7] = base_quat[i]
    root[:, 7:10] = base_lin_vel[i]
    root[:, 10:13] = base_ang_vel[i]
    robot.write_root_state_to_sim(root)
    jp = robot.data.default_joint_pos.clone()
    jv = robot.data.default_joint_vel.clone()
    jp[:] = dof_pos[i]
    jv[:] = dof_vel[i]
    robot.write_joint_state_to_sim(jp, jv)
    sim.forward()
    scene.update(dt)
    log["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
    log["joint_vel"].append(robot.data.joint_vel[0].cpu().numpy().copy())
    log["body_pos_w"].append(robot.data.body_link_pos_w[0].cpu().numpy().copy())
    log["body_quat_w"].append(robot.data.body_link_quat_w[0].cpu().numpy().copy())
    log["body_lin_vel_w"].append(robot.data.body_link_lin_vel_w[0].cpu().numpy().copy())
    log["body_ang_vel_w"].append(robot.data.body_link_ang_vel_w[0].cpu().numpy().copy())
  out = {k: np.stack(v, 0) for k, v in log.items()}
  out["fps"] = np.array([fps])
  out["grip"] = grip
  out["set_params"] = z["set_params"]
  np.savez(dst, **out)
  print("saved", dst, {k: v.shape for k, v in out.items() if hasattr(v, "shape")})
  print("body names:", robot.body_names)


if __name__ == "__main__":
  main(*sys.argv[1:])
