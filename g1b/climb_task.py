"""mjlab tracking task for the climbing shot (ladder-pattern climb, 4 holds per hand)."""

from __future__ import annotations

from g1b.grip_task import make_env_cfg
from g1b.set_climb import ClimbSet, add_climb_set, hold_site_names


def climb_env_cfg(motion_file: str, play: bool = False, c: ClimbSet = ClimbSet()):
  return make_env_cfg(motion_file, lambda spec: add_climb_set(spec, c), hold_site_names(c),
                      play=play, episode_s=10.0)
