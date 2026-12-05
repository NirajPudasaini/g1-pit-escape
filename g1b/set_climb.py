"""The climbing set: a vertical stone wall with foot stones and hand holds (ladder pattern).

Local frame: wall face is the plane x = 0 (robot in front, x < 0), feet start at z = 0.
Feet stones every LEVEL m on both sides (y = +-FOOT_Y); hand holds every LEVEL m (y = +-HAND_Y).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from g1b.set_hero import STONE_COLOR, WALL_COLOR, _box


@dataclass(frozen=True)
class ClimbSet:
  level: float = 0.45
  n_foot: int = 4  # foot stones per side: z = 0, .45, .90, 1.35
  n_hand: int = 4  # hand holds per side: z = hand0 + k*level
  hand0: float = 1.30
  foot_y: float = 0.12
  hand_y: float = 0.28
  foot_depth: float = 0.12
  hand_depth: float = 0.10
  palm_above: float = 0.04
  friction: float = 1.0

  def foot_z(self, k):
    return k * self.level

  def hand_z(self, k):
    return self.hand0 + k * self.level

  def foot_point(self, side, k):
    y = self.foot_y if side == "L" else -self.foot_y
    return np.array([-0.10, y, self.foot_z(k) + 0.002])

  def hold(self, side, k):
    y = self.hand_y if side == "L" else -self.hand_y
    return np.array([-0.06, y, self.hand_z(k) + self.palm_above])


def hold_site_names(c: ClimbSet = ClimbSet(), prefix="set_"):
  return {s: [f"{prefix}hold_{s}_{k}" for k in range(c.n_hand)] for s in ("L", "R")}


def add_climb_set(spec: mujoco.MjSpec, c: ClimbSet = ClimbSet(), prefix: str = "set_") -> None:
  wb = spec.worldbody
  _box(wb, f"{prefix}wall", (0.0, -1.5, -1.0), (1.0, 1.5, 4.2), WALL_COLOR, c.friction)
  _box(wb, f"{prefix}floor", (-4.0, -4.0, -3.4), (4.0, 4.0, -3.0), WALL_COLOR, c.friction)
  for side in ("L", "R"):
    sy = 1.0 if side == "L" else -1.0
    for k in range(c.n_foot):
      z = c.foot_z(k)
      y0, y1 = sorted((sy * (c.foot_y - 0.09), sy * (c.foot_y + 0.09)))
      _box(wb, f"{prefix}foot_{side}_{k}", (-c.foot_depth, y0, z - 0.10), (0.0, y1, z), STONE_COLOR, c.friction)
    for k in range(c.n_hand):
      z = c.hand_z(k)
      y0, y1 = sorted((sy * (c.hand_y - 0.10), sy * (c.hand_y + 0.10)))
      _box(wb, f"{prefix}hand_{side}_{k}", (-c.hand_depth, y0, z - 0.08), (0.0, y1, z), STONE_COLOR, c.friction)
      site = wb.add_site()
      site.name = f"{prefix}hold_{side}_{k}"
      site.pos = c.hold(side, k)
      site.size = (0.012, 0.012, 0.012)
      site.rgba = (1.0, 0.85, 0.1, 1.0)
