"""Train the tracking policy of a shot, hero or climb (mjlab, local tensorboard logging).

python -m g1b.train --motion motions/hero_plan.npz --num-envs 4096 --iters 6000 --run-name hero
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from mjlab.scripts.train import TrainConfig, run_train  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg  # noqa: E402
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner  # noqa: E402

from g1b.climb_task import climb_env_cfg  # noqa: E402
from g1b.hero_task import hero_env_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--motion", default="motions/hero_plan.npz")
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--iters", type=int, default=6000)
  ap.add_argument("--run-name", default="hero")
  ap.add_argument("--save-interval", type=int, default=500)
  ap.add_argument("--resume", default="", help="checkpoint .pt to warm-start from")
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--task", default="hero", choices=["hero", "climb"])
  a = ap.parse_args()

  motion = str((ROOT / a.motion).resolve())
  make = climb_env_cfg if a.task == "climb" else hero_env_cfg
  env_cfg = make(motion_file=motion)
  env_cfg.scene.num_envs = a.num_envs
  play_cfg = make(motion_file=motion, play=True)

  rl = unitree_g1_tracking_ppo_runner_cfg()
  rl.experiment_name = f"g1_{a.task}"
  rl.run_name = a.run_name
  rl.logger = "tensorboard"
  rl.max_iterations = a.iters
  rl.save_interval = a.save_interval
  rl.seed = a.seed
  if a.resume:
    rl.resume = True
    rl.load_run = str(Path(a.resume).resolve().parent.name)
    rl.load_checkpoint = Path(a.resume).name

  task_id = f"G1B-{a.task}"
  register_mjlab_task(task_id, env_cfg, play_cfg, rl, MotionTrackingOnPolicyRunner)
  log_dir = ROOT / "logs" / "rsl_rl" / f"g1_{a.task}" / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{a.run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)
  run_train(task_id, TrainConfig(env=env_cfg, agent=rl), log_dir)


if __name__ == "__main__":
  main()
