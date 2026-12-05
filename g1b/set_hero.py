"""The hero set: slab -> gap -> wall with footholds -> lip/rim on top.

World frame: x = leap direction, z = up, slab top at z = 0, its front edge at x = 0.
The wall face is the plane x = GAP, the lip (top edge) is at z = LIP_Z.
Everything is static geometry; the same function builds the preview model and the
mjlab training scene, so the robot always meets exactly the same set.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class HeroSet:
  gap: float = 0.70  # slab edge -> wall face
  lip_z: float = 1.55  # top of the wall (the rim) above the slab top
  stone_depth: float = 0.18  # how far each foothold sticks out of the wall
  f1_z: float = 0.60  # landing stone (both feet)
  f2_z: float = 0.90  # right-foot stone
  f3_z: float = 1.20  # left-foot stone
  hold_y: float = 0.24  # hands latch at y = +-hold_y on the lip
  palm_above: float = 0.04  # palm site sits this far above the lip (hand capsule radius)
  palm_over: float = 0.07  # and this far past the edge, over the top surface
  friction: float = 1.0
  floor_z: float = -3.0  # physics floor top (falls end here); -11.9 matches the rendered pit bottom
  shaft_ring: bool = False  # physical round shaft wall (radius shaft_r) for fall rollouts; off for training
  shaft_r: float = 3.5

  # Derived handy points ------------------------------------------------------
  def hold(self, side: str) -> np.ndarray:
    y = self.hold_y if side == "L" else -self.hold_y
    return np.array([self.gap + self.palm_over, y, self.lip_z + self.palm_above])

  def stone_foot(self, z: float, y: float) -> np.ndarray:
    """Sole-centre point for a foot standing on a stone whose top is at z."""
    return np.array([self.gap - 0.105, y, z])


def hero_set(params: dict | str | None = None) -> "HeroSet":
  """The hero set; overrides from `params` (dict/JSON) or the env var G1B_HERO_SET (JSON)."""
  if params is None:
    params = os.environ.get("G1B_HERO_SET")
  if isinstance(params, str):
    params = json.loads(params) if params else {}
  return HeroSet(**(params or {}))


STONE_COLOR = (0.42, 0.40, 0.37, 1.0)
WALL_COLOR = (0.36, 0.35, 0.33, 1.0)
SLAB_COLOR = (0.50, 0.48, 0.44, 1.0)


def _box(body, name, lo, hi, rgba, friction):
  lo, hi = np.asarray(lo, float), np.asarray(hi, float)
  g = body.add_geom()
  g.name = name
  g.type = mujoco.mjtGeom.mjGEOM_BOX
  g.size = (hi - lo) / 2.0
  g.pos = (hi + lo) / 2.0
  g.rgba = rgba
  g.friction = (friction, 0.005, 0.0001)
  g.condim = 3
  return g


def add_hero_set(spec: mujoco.MjSpec, s: HeroSet = HeroSet(), prefix: str = "set_") -> None:
  """Add the static set (and the two hold sites) to spec.worldbody."""
  wb = spec.worldbody
  G, H, D = s.gap, s.lip_z, s.stone_depth
  _box(wb, f"{prefix}slab", (-1.6, -0.8, -0.45), (0.0, 0.8, 0.0), SLAB_COLOR, s.friction)
  # Wall block whose top is the rim the robot ends on.
  _box(wb, f"{prefix}wall", (G, -1.6, -3.0), (G + 2.6, 1.6, H), WALL_COLOR, s.friction)
  # Footholds (stones). F1 is wide (both feet), F2 right side, F3 left side.
  _box(wb, f"{prefix}f1", (G - D, -0.32, s.f1_z - 0.14), (G, 0.32, s.f1_z), STONE_COLOR, s.friction)
  _box(wb, f"{prefix}f2", (G - D, -0.54, s.f2_z - 0.12), (G, -0.20, s.f2_z), STONE_COLOR, s.friction)
  _box(wb, f"{prefix}f3", (G - D, 0.20, s.f3_z - 0.12), (G, 0.54, s.f3_z), STONE_COLOR, s.friction)
  # Pit floor far below, so a fall ends somewhere.
  _box(wb, f"{prefix}floor", (-8.0, -5.0, s.floor_z - 0.4), (2.0, 5.0, s.floor_z), WALL_COLOR, s.friction)
  if s.shaft_ring:  # 64 boxes whose inner faces approximate the rendered shaft wall
    cx, n, th = G - s.shaft_r, 64, 0.3
    half_w = np.pi * s.shaft_r / n * 1.08
    for k in range(n):
      a = 2 * np.pi * k / n
      g = wb.add_geom()
      g.name = f"{prefix}ring_{k}"
      g.type = mujoco.mjtGeom.mjGEOM_BOX
      g.size = (th / 2, half_w, (H - s.floor_z) / 2)
      g.pos = (cx + (s.shaft_r + th / 2) * np.cos(a), (s.shaft_r + th / 2) * np.sin(a), (H + s.floor_z) / 2)
      g.quat = (np.cos(a / 2), 0, 0, np.sin(a / 2))
      g.rgba = WALL_COLOR
      g.friction = (s.friction, 0.005, 0.0001)
      g.condim = 3
  for side in ("L", "R"):
    site = wb.add_site()
    site.name = f"{prefix}hold_{side}"
    site.pos = s.hold(side)
    site.size = (0.012, 0.012, 0.012)
    site.rgba = (1.0, 0.85, 0.1, 1.0)


def add_grips(spec: mujoco.MjSpec, robot_prefix: str = "", set_prefix: str = "set_",
              solref=(0.01, 1.0)) -> list[str]:
  """Hook grips: one 'connect' equality per hand, palm site -> hold site, off by default.

  Returns the equality names in order [left, right].
  """
  names = []
  for side, hand in (("L", "left"), ("R", "right")):
    eq = spec.add_equality()
    eq.name = f"grip_{side}"
    eq.type = mujoco.mjtEq.mjEQ_CONNECT
    eq.objtype = mujoco.mjtObj.mjOBJ_SITE
    eq.name1 = f"{robot_prefix}{hand}_palm"
    eq.name2 = f"{set_prefix}hold_{side}"
    eq.active = False
    eq.solref = solref
    names.append(eq.name)
  return names
