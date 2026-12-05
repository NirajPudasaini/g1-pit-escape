"""Climbing shot choreography: ladder-pattern climb on the stone wall (2 cycles, ~9 s).

Cycle: right foot up, legs push, left foot up, right hand up, left hand up (each limb +0.45 m).
Writes motions/climb_plan_qpos.npz (qpos at 50 Hz + per-hand hold schedule).
python -m g1b.choreo_climb
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter

from g1b.choreo_hero import pchip, ramp
from g1b.ik import G1IK, rpy_to_mat
from g1b.set_climb import ClimbSet, add_climb_set

ROOT = Path(__file__).resolve().parents[1]
C = ClimbSet()
FPS = 50
T0, CYC, NCYC = 0.6, 3.8, 2
T_END = T0 + NCYC * CYC + 0.8
P0 = 0.70  # pelvis height above the feet' stone at the start
PX = -0.33  # pelvis distance from the wall


def phases(c):
  t = T0 + c * CYC
  return dict(rf=(t, t + 0.8), push=(t + 0.7, t + 1.4), lf=(t + 1.0, t + 1.8),
              rh=(t + 2.0, t + 2.9), lh=(t + 2.9, t + 3.8))


def build_model():
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

  spec = get_spec()
  for hand in ("left", "right"):
    st = spec.body(f"{hand}_wrist_yaw_link").add_site()
    st.name = f"{hand}_tip"
    st.pos = (0.15, 0.0, 0.0)
  add_climb_set(spec, C)
  return spec.compile()


def limb_track(kind, side):
  """Keyframes for a foot ('F') or hand ('H') on one side; returns (pos(t), hold_index(t))."""
  key_name = ("rf" if side == "R" else "lf") if kind == "F" else ("rh" if side == "R" else "lh")
  pt = (lambda k: C.foot_point(side, k)) if kind == "F" else (lambda k: C.hold(side, k))
  out = -0.22 if kind == "F" else -0.13  # how far the limb swings away from the wall
  keys = [(0.0, pt(0))]
  moves = []
  for c in range(NCYC):
    a, b = phases(c)[key_name]
    p0, p1 = pt(c), pt(c + 1)
    keys += [(a, p0),
             (a + 0.15 * (b - a), p0 + np.array([0.7 * out, 0, 0.04])),
             (a + 0.40 * (b - a), p0 + np.array([out, 0, 0.55 * (p1[2] - p0[2]) + 0.06])),
             (a + 0.80 * (b - a), p1 + np.array([out * 0.6, 0, 0.07])),
             (b, p1)]
    moves.append((a, b, c + 1))
  keys.append((T_END, pt(NCYC)))
  f = pchip(keys)

  def hold_at(t):
    k = 0
    for a, b, k1 in moves:
      if t >= b:
        k = k1
      elif a < t < b:
        return -1
    return k

  return f, hold_at


FEET = {s: limb_track("F", s) for s in ("L", "R")}
HANDS = {s: limb_track("H", s) for s in ("L", "R")}


def pelvis_keys():
  keys = [(0.0, [PX, 0.0, P0])]
  for c in range(NCYC):
    ph = phases(c)
    z0 = C.foot_z(c) + P0
    z1 = C.foot_z(c + 1) + P0
    a = ph["rf"][0]
    keys += [(a + 0.05, [PX, 0.0, z0]),
             (a + 0.40, [PX - 0.03, 0.05, z0 - 0.01]),     # weight on left foot, lean back for the knee
             (ph["push"][1], [PX - 0.02, -0.03, 0.5 * (z0 + z1) + 0.02]),
             (ph["lf"][0] + 0.45, [PX - 0.03, -0.05, 0.5 * (z0 + z1) + 0.05]),
             (ph["lf"][1] + 0.15, [PX, 0.0, z1]),
             (ph["rh"][0] + 0.45, [PX + 0.01, 0.03, z1]),
             (ph["lh"][0] + 0.45, [PX + 0.01, -0.03, z1]),
             (ph["lh"][1], [PX, 0.0, z1])]
  keys.append((T_END, [PX, 0.0, C.foot_z(NCYC) + P0]))
  return pchip(keys)


PELVIS = pelvis_keys()


def in_stance(side, t):
  key = "rf" if side == "R" else "lf"
  return not any(phases(c)[key][0] < t < phases(c)[key][1] for c in range(NCYC))


class ClimbChoreo:
  def __init__(self):
    self.m = build_model()
    self.ik = G1IK(self.m)
    self.jn = self.ik.joint_names
    self.nominal = np.zeros(self.m.nq)
    for k, j in enumerate(self.jn):
      v = {"hip_pitch": -0.45, "knee": 0.9, "ankle_pitch": -0.35, "elbow": 1.2, "shoulder_pitch": -2.0}
      for key, val in v.items():
        if key in j:
          self.nominal[self.ik.qadr[k]] = val
      if "shoulder_roll" in j:
        self.nominal[self.ik.qadr[k]] = 0.3 if j.startswith("left") else -0.3

  def nominal_at(self, t, ppos):
    q = self.nominal.copy()
    for k, j in enumerate(self.jn):
      if any(a in j for a in ("shoulder_pitch", "elbow")):
        side = "L" if j.startswith("left") else "R"
        rel = HANDS[side][0](t)[2] - ppos[2]
        s = float(np.clip((0.70 - rel) / 0.45, 0, 1))  # 0 overhead, 1 at chest
        if "shoulder_pitch" in j:
          q[self.ik.qadr[k]] = (1 - s) * -2.3 + s * -1.1
        else:
          q[self.ik.qadr[k]] = (1 - s) * 1.45 + s * 0.35
    return q

  def tasks(self, t):
    ppos = PELVIS(t)
    tasks = [dict(kind="body_pos", name="pelvis", target=ppos, w=25.0),
             dict(kind="body_rot", name="pelvis", target=rpy_to_mat(0, 0.12, 0), w=30.0),
             dict(kind="body_rot", name="torso_link", target=rpy_to_mat(0, 0.06, 0), w=15.0)]
    for side, site, body in (("L", "left_foot", "left_ankle_roll_link"), ("R", "right_foot", "right_ankle_roll_link")):
      st = in_stance(side, t)
      tasks.append(dict(kind="site_pos", name=site, target=FEET[side][0](t), w=300.0 if st else 60.0))
      tasks.append(dict(kind="body_rot", name=body, target=np.eye(3), w=80.0 if st else 15.0))
    palm_w = {}
    for side, site, tip in (("L", "left_palm", "left_tip"), ("R", "right_palm", "right_tip")):
      held = HANDS[side][1](t) >= 0
      w = 400.0 if held else 60.0
      tasks.append(dict(kind="site_pos", name=site, target=HANDS[side][0](t), w=w))
      tasks.append(dict(kind="site_pos", name=tip, target=HANDS[side][0](t) + np.array([0.07, 0, 0]),
                        w=120.0 if held else 15.0))
      palm_w[side] = w
    pw = np.zeros(len(self.jn))
    for k, j in enumerate(self.jn):
      if "wrist" in j:
        pw[k] = 0.3
      elif "waist" in j:
        pw[k] = 1.0 if ("yaw" in j or "roll" in j) else 0.05
      elif any(a in j for a in ("shoulder", "elbow")):
        pw[k] = 0.06
      elif any(a in j for a in ("hip_yaw", "hip_roll", "ankle_roll")):
        pw[k] = 0.05
      else:
        pw[k] = 0.01
    return tasks, pw, ppos


def main():
  c = ClimbChoreo()
  ts = np.arange(0.0, T_END + 1e-9, 1.0 / FPS)
  q = np.zeros(c.m.nq)
  q[0:3] = [PX, 0, P0]
  q[3] = 1.0
  q[c.ik.qadr] = c.nominal[c.ik.qadr]
  tasks, pw, ppos = c.tasks(0.0)
  for _ in range(5):
    q = c.ik.solve(q, tasks, posture=c.nominal_at(0.0, ppos), posture_w=pw, iters=200)
  qs = []
  for t in ts:
    tasks, pw, ppos = c.tasks(t)
    q = c.ik.solve(q, tasks, posture=c.nominal_at(t, ppos), posture_w=pw, iters=60, prox_w=0.3)
    qs.append(q.copy())
  qs = np.array(qs)
  qs_s = qs.copy()
  qs_s[:, c.ik.qadr] = savgol_filter(qs[:, c.ik.qadr], 9, 3, axis=0)
  grip = np.array([[HANDS["L"][1](t), HANDS["R"][1](t)] for t in ts], dtype=np.int64)
  worst = {}
  for i, t in enumerate(ts):
    tasks, _, _ = c.tasks(t)
    for k, v in c.ik.residuals(qs[i], tasks).items():
      worst[k] = max(worst.get(k, 0), v)
  print("worst residuals (cm):", {k: round(v * 100, 1) for k, v in worst.items()})
  out = ROOT / "motions" / "climb_plan_qpos.npz"
  np.savez(out, qpos=qs_s, fps=FPS, joint_names=np.array(c.jn), grip=grip,
           set_params=json.dumps(C.__dict__))
  print("saved", out, qs_s.shape, "duration %.1f s" % ts[-1])


if __name__ == "__main__":
  main()
