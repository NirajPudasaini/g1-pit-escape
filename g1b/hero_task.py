"""mjlab tracking task for the hero shot (slab -> leap -> lip -> stones -> rim).

Thin wrapper around g1b.grip_task: the hero set has one hold per hand (set_hold_L/R),
latched with the 'connect' equalities grip_L / grip_R. See grip_task for the details.
"""

from __future__ import annotations

from g1b.grip_task import (  # noqa: F401  (re-exported for older imports)
  GripMotionCommand,
  GripMotionCommandCfg,
  grip_state,
  make_env_cfg,
)
import os

import numpy as np

from g1b.set_hero import HeroSet, add_hero_set, hero_set as _hero_set

HERO_HOLDS = {"L": ["set_hold_L"], "R": ["set_hold_R"]}


def set_from_motion(motion_file: str) -> HeroSet:
  if motion_file and os.path.exists(motion_file):
    z = np.load(motion_file, allow_pickle=True)
    if "set_params" in z.files:
      return _hero_set(str(z["set_params"]))
  return _hero_set()


def hero_env_cfg(motion_file: str, play: bool = False, hero_set: HeroSet | None = None):
  s = hero_set if hero_set is not None else set_from_motion(motion_file)
  return make_env_cfg(motion_file, lambda spec: add_hero_set(spec, s), HERO_HOLDS,
                      play=play, episode_s=12.0)
