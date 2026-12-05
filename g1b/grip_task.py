"""Generic mjlab tracking task with hook grips (any number of holds per hand).

A hand latches to hold k only when the reference says "hand on hold k" (now, or within
latch_early_steps) AND its palm is within latch_radius of that hold's site. It releases as
soon as the reference moves that hand off the hold. Latch state (per hand, 0/1) is observed.
Reference format: npz['grip'] is (T, 2) bool (hold 0) or int (hold index, -1 = free).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.spec_config import CollisionCfg

GRIP_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim=3,
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (1.0,), ".*_collision": (0.8,)},
)


def add_grip_equalities(spec: mujoco.MjSpec, hold_sites: dict[str, list[str]], robot_prefix="robot/",
                        solref=(0.01, 1.0)) -> dict[str, list[str]]:
  """One inactive 'connect' (palm site -> hold site) per (hand, hold). Returns eq names."""
  out = {}
  for side, hand in (("L", "left"), ("R", "right")):
    names = []
    for k, site in enumerate(hold_sites[side]):
      eq = spec.add_equality()
      eq.name = f"grip_{side}" if len(hold_sites[side]) == 1 else f"grip_{side}_{k}"
      eq.type = mujoco.mjtEq.mjEQ_CONNECT
      eq.objtype = mujoco.mjtObj.mjOBJ_SITE
      eq.name1 = f"{robot_prefix}{hand}_palm"
      eq.name2 = site
      eq.active = False
      eq.solref = solref
      names.append(eq.name)
    out[side] = names
  return out


class GripMotionCommand(MotionCommand):
  cfg: "GripMotionCommandCfg"

  def __init__(self, cfg: "GripMotionCommandCfg", env):
    super().__init__(cfg, env)
    z = np.load(cfg.motion_file)
    g = np.asarray(z["grip"])
    g = np.where(g, 0, -1) if g.dtype == bool else g.astype(np.int64)
    self.grip_ref = torch.tensor(g, dtype=torch.long, device=self.device)  # (T, 2)
    m = env.sim.mj_model
    nid = lambda t, n: mujoco.mj_name2id(m, t, n)
    self.eq_ids = [torch.tensor([nid(mujoco.mjtObj.mjOBJ_EQUALITY, n) for n in cfg.eq_names[s]],
                                device=self.device) for s in ("L", "R")]
    self.hold_sids = [torch.tensor([nid(mujoco.mjtObj.mjOBJ_SITE, n) for n in cfg.hold_sites[s]],
                                   device=self.device) for s in ("L", "R")]
    self.palm_sids = [nid(mujoco.mjtObj.mjOBJ_SITE, "robot/left_palm"),
                      nid(mujoco.mjtObj.mjOBJ_SITE, "robot/right_palm")]
    for t in self.eq_ids + self.hold_sids:
      assert int(t.min()) >= 0, "grip names not found in model"
    self.hold_idx = torch.full((self.num_envs, 2), -1, dtype=torch.long, device=self.device)
    self.metrics["grip_latched"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["grip_missed"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def latched(self) -> torch.Tensor:
    return self.hold_idx >= 0

  def _write_eq(self):
    eq = self._env.sim.data.eq_active
    for h in range(2):
      ids = self.eq_ids[h]
      on = self.hold_idx[:, h:h + 1] == torch.arange(len(ids), device=self.device)[None, :]
      eq[:, ids] = on

  def _resample_command(self, env_ids: torch.Tensor):
    super()._resample_command(env_ids)
    self.hold_idx[env_ids] = self.grip_ref[self.time_steps[env_ids]]
    self._write_eq()

  def _update_command(self):
    super()._update_command()
    T = self.motion.time_step_total
    t = self.time_steps.clamp(max=T - 1)
    now = self.grip_ref[t]
    early = self.grip_ref[(t + self.cfg.latch_early_steps).clamp(max=T - 1)]
    allowed = torch.where(now >= 0, now, early)  # (N, 2)
    sx = self._env.sim.data.site_xpos
    for h in range(2):
      a = allowed[:, h]
      sids = self.hold_sids[h][a.clamp(min=0)]
      hold = sx[torch.arange(self.num_envs, device=self.device), sids]
      palm = sx[:, self.palm_sids[h]]
      close = torch.linalg.norm(palm - hold, dim=-1) < self.cfg.latch_radius
      cur = self.hold_idx[:, h]
      keep = (cur >= 0) & (cur == a)
      grab = (a >= 0) & close & ~keep
      self.hold_idx[:, h] = torch.where(keep | grab, a, torch.full_like(a, -1))
    self._write_eq()
    self.metrics["grip_latched"] = self.latched.float().mean(-1)
    self.metrics["grip_missed"] = ((now >= 0) & ~self.latched).float().mean(-1)


@dataclass(kw_only=True)
class GripMotionCommandCfg(MotionCommandCfg):
  latch_radius: float = 0.10
  latch_early_steps: int = 3
  eq_names: dict = field(default_factory=dict)
  hold_sites: dict = field(default_factory=dict)

  def build(self, env):
    return GripMotionCommand(self, env)


def grip_state(env, command_name: str) -> torch.Tensor:
  return env.command_manager.get_term(command_name).latched.float()


def make_env_cfg(motion_file: str, add_set: Callable[[mujoco.MjSpec], None],
                 hold_sites: dict[str, list[str]], play: bool = False, episode_s: float = 12.0):
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  robot = get_g1_robot_cfg()
  robot.collisions = (GRIP_COLLISION,)
  cfg.scene.entities = {"robot": robot}
  cfg.scene.terrain = None
  eq_names = {s: ([f"grip_{s}"] if len(v) == 1 else [f"grip_{s}_{k}" for k in range(len(v))])
              for s, v in hold_sites.items()}

  def spec_fn(spec: mujoco.MjSpec):
    add_set(spec)
    add_grip_equalities(spec, hold_sites)

  cfg.scene.spec_fn = spec_fn
  old = cfg.commands["motion"]
  assert isinstance(old, MotionCommandCfg)
  cfg.commands["motion"] = GripMotionCommandCfg(
    entity_name=old.entity_name,
    resampling_time_range=old.resampling_time_range,
    debug_vis=old.debug_vis,
    pose_range={} if play else {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.01, 0.01),
                                "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05), "yaw": (-0.1, 0.1)},
    velocity_range={} if play else {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.1, 0.1),
                                    "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.3, 0.3)},
    joint_position_range=(-0.05, 0.05),
    motion_file=motion_file,
    anchor_body_name=old.anchor_body_name,
    body_names=old.body_names,
    sampling_mode=old.sampling_mode,
    adaptive_uniform_ratio=0.25,
    eq_names=eq_names,
    hold_sites=hold_sites,
  )
  for group in ("actor", "critic"):
    cfg.observations[group].terms["grip_state"] = ObservationTermCfg(
      func=grip_state, params={"command_name": "motion"})
  cfg.events.pop("push_robot", None)
  cfg.events["foot_friction"].params["ranges"] = (0.8, 1.2)
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 700
  cfg.episode_length_s = episode_s
  return cfg
