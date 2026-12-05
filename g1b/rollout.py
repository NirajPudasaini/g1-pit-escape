"""Roll a trained hero policy out once from t=0 (no noise, no pushes) and record it.

python -m g1b.rollout --checkpoint checkpoints/hero.pt \
    --motion motions/hero_plan.npz --out motions/hero_rollout.npz --video renders/preview/hero.mp4
Saves qpos (50 Hz), latch state, per-step tracking errors, and simple success checks.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg  # noqa: E402
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner  # noqa: E402

from g1b.climb_task import climb_env_cfg  # noqa: E402
from g1b.hero_task import hero_env_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rollout(checkpoint: str, motion: str, device: str = "cuda:0", task: str = "hero"):
  make = climb_env_cfg if task == "climb" else hero_env_cfg
  cfg = make(motion_file=str((ROOT / motion).resolve()), play=True)
  cfg.scene.num_envs = 1
  cfg.terminations = {}  # watch the whole performance, even if it goes wrong
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  wenv = RslRlVecEnvWrapper(env)
  agent = unitree_g1_tracking_ppo_runner_cfg()
  runner = MotionTrackingOnPolicyRunner(wenv, asdict(agent), device=device)
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd = env.command_manager.get_term("motion")
  T = cmd.motion.time_step_total
  robot = env.scene["robot"]
  obs = wenv.get_observations()
  qs, latched, err_anchor, err_body = [], [], [], []
  # env.reset() put the command at t=0 (sampling_mode='start'); record T-1 steps.
  with torch.no_grad():
    for i in range(T - 1):
      q = np.concatenate([robot.data.root_link_pos_w[0].cpu().numpy(),
                          robot.data.root_link_quat_w[0].cpu().numpy(),
                          robot.data.joint_pos[0].cpu().numpy()])
      qs.append(q)
      latched.append(cmd.latched[0].cpu().numpy().copy())
      err_anchor.append(float(torch.norm(cmd.anchor_pos_w[0] - cmd.robot_anchor_pos_w[0])))
      err_body.append(float(torch.norm(cmd.body_pos_relative_w[0] - cmd.robot_body_pos_w[0], dim=-1).mean()))
      act = policy(obs)
      obs, _, _, _ = wenv.step(act)
  qs = np.array(qs)
  latched = np.array(latched)
  err_anchor = np.array(err_anchor)
  ref = np.load(ROOT / motion)
  fps = int(ref["fps"][0])
  ts = np.arange(len(qs)) / fps
  pelvis_end = qs[-1, :3]
  grip = np.asarray(ref["grip"][: len(qs)])
  grip = grip >= 0 if grip.dtype != bool else grip  # int schedules: hold index, -1 = free
  summary = {
    "frames": int(len(qs)),
    "max_anchor_err_m": float(err_anchor.max()),
    "mean_anchor_err_m": float(err_anchor.mean()),
    "mean_body_err_m": float(np.mean(err_body)),
    "latched_when_ref_grips": float((latched & grip).sum() / max(grip.sum(), 1)),
    "first_latch_t": float(ts[np.argmax(latched.any(1))]) if latched.any() else None,
    "pelvis_end": pelvis_end.round(3).tolist(),
    "ref_pelvis_end": ref["body_pos_w"][len(qs) - 1, 0].round(3).tolist(),
    "fell": bool(qs[:, 2].min() < -0.5),
    "end_pelvis_err_m": float(np.linalg.norm(pelvis_end - ref["body_pos_w"][len(qs) - 1, 0])),
  }
  if task == "hero":
    summary["on_rim_at_end"] = bool(pelvis_end[2] > 1.55 + 0.5 and pelvis_end[0] > 0.70)
  env.close()
  return qs, latched, err_anchor, summary, fps


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--motion", default="motions/hero_plan.npz")
  ap.add_argument("--out", default="motions/hero_rollout.npz")
  ap.add_argument("--video", default="")
  ap.add_argument("--task", default="hero", choices=["hero", "climb"])
  a = ap.parse_args()
  qs, latched, err, summary, fps = rollout(a.checkpoint, a.motion, task=a.task)
  np.savez(ROOT / a.out, qpos=qs, latched=latched, anchor_err=err, fps=fps,
           checkpoint=a.checkpoint, summary=json.dumps(summary), task=a.task)
  print(json.dumps(summary, indent=1))
  if a.video:
    from g1b.preview import render

    def labels(t):
      i = min(int(round(t * fps)), len(latched) - 1)
      s = "L" if latched[i, 0] else "-"
      s += "R" if latched[i, 1] else "-"
      return f"latch {s}   anchor err {err[i] * 100:4.1f} cm"

    from g1b.preview import CLIMB_SHOTS, HERO_SHOTS, build_climb_preview_model

    if a.task == "climb":
      render(qs, ROOT / a.video, fps=fps, labels=labels, extra_text=Path(a.checkpoint).name,
             shots=CLIMB_SHOTS, w=1280, h=720, model=build_climb_preview_model())
    else:
      render(qs, ROOT / a.video, fps=fps, labels=labels, extra_text=Path(a.checkpoint).name,
             shots=HERO_SHOTS, w=1280, h=720)
    print("video", a.video)


if __name__ == "__main__":
  main()
