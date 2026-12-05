"""Hero shot choreography: bats duck -> leap -> catch -> stone ladder -> stand on the rim.

Writes motions/hero_plan_qpos.npz (name from G1B_HERO_OUT) with the IK'd qpos at 50 Hz plus the grip schedule.
Run:  python -m g1b.choreo_hero
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator

from g1b.ik import G1IK, rpy_to_mat
from g1b.set_hero import HeroSet, add_hero_set, hero_set

ROOT = Path(__file__).resolve().parents[1]
S = hero_set()
G, H = S.gap, S.lip_z
F1, F2, F3 = S.f1_z, S.f2_z, S.f3_z
FPS = 50
GRAV = 9.81

# ---------------------------------------------------------------- timeline (s)
T_DUCK0, T_DUCK1, T_DUCK2, T_RISE, T_LOOK = 0.8, 1.3, 2.3, 3.0, 3.6
T_CROUCH, T_TAKEOFF, T_CATCH, T_LAND = 4.2, 4.5, 4.8, 4.92
T_ABSORB, T_SETTLE = 5.05, 5.7
T_S1A, T_S1B = 6.2, 6.8  # right foot -> F2 swing end, extend end
T_S2A, T_S2B = 7.3, 7.9  # left foot -> F3
T_S3A, T_S3B = 8.5, 9.2  # right foot -> rim
T_RELEASE = 8.62
T_LTOP, T_TALL, T_END = 9.7, 10.4, 11.6
# G1B_END=film: after it is out, move like the film's hero does (reference clip, 73.5-77.2 s): rise slowly with
# the torso leaning forward and the arms hanging loose in front, straighten up, turn toward its left (frame right
# in the end shot) and look up, then look around; 3 s more motion instead of a frozen hold.
END_STYLE = os.environ.get("G1B_END", "tall")
if END_STYLE == "film":
  T_END = 14.6
T_ARMS0, T_ARMS1 = 9.45, 9.95  # arms blend from the default carry pose to hanging loose
GRIP_ON, GRIP_OFF = T_CATCH, T_RELEASE


def build_model() -> mujoco.MjModel:
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

  spec = get_spec()
  for hand in ("left", "right"):
    b = spec.body(f"{hand}_wrist_yaw_link")
    st = b.add_site()
    st.name = f"{hand}_tip"
    st.pos = (0.15, 0.0, 0.0)
  add_hero_set(spec, S)
  return spec.compile()


def pchip(keys):
  ts = np.array([k[0] for k in keys], float)
  vs = np.array([k[1] for k in keys], float)
  f = PchipInterpolator(ts, vs, axis=0, extrapolate=False)

  def call(t):
    t = float(np.clip(t, ts[0], ts[-1]))
    return f(t)

  return call


def smooth01(s):
  s = np.clip(s, 0.0, 1.0)
  return s * s * s * (10 - 15 * s + 6 * s * s)


def ramp(t, t0, t1):
  return float(smooth01((t - t0) / (t1 - t0)))


def hermite(p0, v0, p1, v1, T, s):
  s2, s3 = s * s, s * s * s
  return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * T * v0
          + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * T * v1)


# ---------------------------------------------------------------- keyframe tracks
STAND = np.array([-0.15, 0.0, 0.755])
DUCK = json.loads(os.environ.get("G1B_DUCK", "{}"))
DUCK_Z = DUCK.get("z", 0.47)  # pelvis height in the bats duck
DUCK_DX = DUCK.get("dx", 0.0)
DUCK_PELVIS_PITCH = DUCK.get("pelvis_pitch", 0.50)
DUCK_TORSO_PITCH = DUCK.get("torso_pitch", 0.85)
SETTLE = np.array([G - 0.40, 0.0, F1 + 0.55])

pelvis_keys_pre = [
  (0.0, STAND), (T_DUCK0, STAND + [0, 0, 0.004]),
  (T_DUCK1, [-0.25 + DUCK_DX, 0.0, DUCK_Z]), (T_DUCK2, [-0.24 + DUCK_DX, 0.0, DUCK_Z + 0.005]),
  (T_RISE, STAND), (T_LOOK, STAND + [-0.01, 0, 0.0]),
  (T_CROUCH, [-0.31, 0.0, 0.50]),
]
pelvis_keys_post = [  # after the catch-absorb segment
  (T_SETTLE, SETTLE),
  (T_S1A, [G - 0.42, 0.05, F1 + 0.52]),
  (T_S1B, [G - 0.36, -0.07, F2 + 0.48]),
  (T_S2A, [G - 0.36, -0.06, F2 + 0.46]),
  (T_S2B, [G - 0.26, 0.06, F3 + 0.44]),
  (T_S3A, [G - 0.17, 0.0, F3 + 0.55]),
  (T_S3B, [G + 0.10, -0.05, H + 0.60]),
  (T_LTOP, [G + 0.16, 0.0, H + 0.63]),
] + ([
  (T_TALL, [G + 0.22, 0.0, H + 0.755]),
  (T_END, [G + 0.22, 0.0, H + 0.755]),
] if END_STYLE != "film" else [
  (10.0, [G + 0.19, 0.0, H + 0.665]),
  (10.45, [G + 0.215, 0.0, H + 0.72]),
  (10.7, [G + 0.22, 0.0, H + 0.74]),
  (11.2, [G + 0.22, 0.0, H + 0.75]),
  (12.5, [G + 0.215, 0.005, H + 0.75]),
  (T_END, [G + 0.215, 0.005, H + 0.748]),
])
pelvis_rpy = pchip([
  (0.0, [0, 0, 0]), (T_DUCK0, [0, 0, 0]), (T_DUCK1, [0, DUCK_PELVIS_PITCH, 0]), (T_DUCK2, [0, DUCK_PELVIS_PITCH - 0.02, 0]),
  (T_RISE, [0, 0.04, 0]), (T_LOOK, [0, -0.08, 0]), (T_CROUCH, [0, 0.45, 0]),
  (T_TAKEOFF, [0, 0.22, 0]), (T_CATCH, [0, 0.15, 0]), (T_SETTLE, [0, 0.35, 0]),
  (T_S1B, [0, 0.25, 0]), (T_S2B, [0, 0.25, 0]), (T_S3A, [0, 0.45, 0]),
  (T_S3B, [0, 0.25, 0]),
] + ([(T_TALL, [0, 0.0, 0]), (T_END, [0, 0.0, 0])] if END_STYLE != "film" else [
  (T_LTOP, [0, 0.33, 0]), (10.0, [0, 0.30, 0]), (10.45, [0, 0.20, 0]), (10.7, [0, 0.12, 0]),
  (11.2, [0, 0.04, 0.05]), (11.7, [0, 0.0, 0.12]), (12.5, [0, -0.02, 0.14]), (13.4, [0, -0.01, 0.06]),
  (T_END, [0, -0.01, -0.02]),
]))
torso_rpy = pchip([
  (0.0, [0, 0, 0]), (T_DUCK0, [0, 0, 0]), (T_DUCK1, [0, DUCK_TORSO_PITCH, 0]), (T_DUCK2, [0, DUCK_TORSO_PITCH - 0.03, 0]),
  (T_RISE, [0, 0.02, 0]), (T_LOOK, [0, -0.30, 0]), (T_CROUCH, [0, 0.62, 0]),
  (T_TAKEOFF, [0, 0.26, 0]), (T_CATCH, [0, 0.35, 0]), (T_SETTLE, [0, 0.75, 0]),
  (T_S1B, [0, 0.55, 0]), (T_S2B, [0, 0.55, 0]), (T_S3A, [0, 0.78, 0]),
  (T_S3B, [0, 0.35, 0]),
] + ([(T_TALL, [0, 0.0, 0]), (T_END, [0, 0.0, 0])] if END_STYLE != "film" else [
  (T_LTOP, [0, 0.62, 0]), (10.0, [0, 0.55, 0]), (10.45, [0, 0.40, 0]), (10.7, [0, 0.24, 0.02]),
  (11.2, [0, 0.06, 0.14]), (11.7, [0, -0.05, 0.32]), (12.5, [0, -0.08, 0.37]), (13.4, [0, -0.05, 0.15]),
  (T_END, [0, -0.06, -0.05]),
]))


def foot_track(side: str):
  sy = 1.0 if side == "L" else -1.0
  y = 0.11 * sy
  slab = [-0.13, y, 0.002]
  heel = [-0.12, y, 0.053]
  land = [G - 0.105, y, F1 + 0.002]
  keys = [(0.0, slab), (T_CROUCH + 0.22, slab), (T_TAKEOFF, heel),
          (T_TAKEOFF + 0.12, [0.15, y, 0.42]),
          (T_CATCH, [G - 0.13, y, F1 + 0.07]), (T_LAND, land)]
  if side == "R":
    f2 = [G - 0.105, -0.33, F2 + 0.002]
    top = [G + 0.22, -0.12, H + 0.002]
    keys += [(T_SETTLE, land),
             (T_SETTLE + 0.15, [G - 0.26, -0.20, F1 + 0.16]),
             (T_S1A - 0.15, [G - 0.24, -0.33, F2 + 0.12]), (T_S1A, f2),
             (T_S2B - 0.25, f2), (T_S2B, [G - 0.22, -0.28, F2 + 0.24]), (T_S2B + 0.15, [G - 0.24, -0.25, F2 + 0.36]),
             (T_S3A - 0.3, [G - 0.20, -0.18, H + 0.02]), (T_S3A - 0.15, [G - 0.04, -0.14, H + 0.08]),
             (T_S3A, top), (T_END, top)]
  else:
    f3 = [G - 0.105, 0.33, F3 + 0.002]
    top = [G + 0.30, 0.12, H + 0.002]
    keys += [(T_S1B - 0.30, land),
             (T_S1B, [G - 0.24, 0.16, F1 + 0.14]),
             (T_S1B + 0.15, [G - 0.27, 0.24, F1 + 0.30]),
             (T_S2A - 0.15, [G - 0.24, 0.33, F3 + 0.12]), (T_S2A, f3),
             (T_S3A + 0.10, f3), (T_S3A + 0.35, [G - 0.25, 0.20, F3 + 0.05]),
             (T_S3B, [G - 0.12, 0.17, H + 0.10]),
             (T_LTOP - 0.22, [G + 0.02, 0.14, H + 0.12]), (T_LTOP, top), (T_END, top)]
  return pchip(keys)


FOOT = {"L": foot_track("L"), "R": foot_track("R")}
FOOT_PITCH = pchip([(0.0, 0.0), (T_CROUCH + 0.22, 0.0), (T_TAKEOFF, 0.45),
                    (T_TAKEOFF + 0.12, 0.1), (T_CATCH, 0.0), (T_END, 0.0)])


def foot_in_stance(side, t):
  if t <= T_TAKEOFF:
    return True
  if t < T_LAND:
    return False
  if side == "R":
    return not (T_SETTLE < t < T_S1A or T_S2B - 0.25 < t < T_S3A)
  return not (T_S1B - 0.30 < t < T_S2A or T_S3A + 0.10 < t < T_LTOP)


# Palm "style" targets in the torso frame (when not latched).
def palm_style(side, t):
  sy = 1.0 if side == "L" else -1.0
  cover = np.array([0.10, 0.10 * sy, 0.40])
  back = np.array([-0.18, 0.21 * sy, -0.08])
  up = np.array([0.26, 0.22 * sy, 0.42])
  wide = np.array([0.05, 0.36 * sy, 0.02])
  if T_DUCK0 <= t <= T_RISE:
    w = ramp(t, T_DUCK0 - 0.1, T_DUCK0 + 0.45) * (1 - ramp(t, T_DUCK2, T_RISE))
    return cover, 30.0 * w
  if T_LOOK + 0.1 <= t <= T_CROUCH:
    return back, 25.0 * ramp(t, T_LOOK + 0.1, T_CROUCH - 0.2)
  if T_CROUCH < t <= T_TAKEOFF:
    s = ramp(t, T_CROUCH, T_TAKEOFF)
    return (1 - s) * back + s * up, 25.0
  if T_RELEASE <= t <= T_LTOP:
    return wide, 15.0 * ramp(t, T_RELEASE + 0.15, T_RELEASE + 0.35) * (1 - ramp(t, T_LTOP - 0.2, T_LTOP))
  return None, 0.0


# ---------------------------------------------------------------- per-frame solve
class Choreo:
  def __init__(self):
    self.m = build_model()
    self.ik = G1IK(self.m)
    m = self.m
    self.nominal = np.zeros(m.nq)
    jn = self.ik.joint_names
    nom = {"hip_pitch": -0.30, "knee": 0.60, "ankle_pitch": -0.30, "elbow": 1.20,
           "shoulder_pitch": 0.20}
    for k, j in enumerate(jn):
      for key, v in nom.items():
        if key in j:
          self.nominal[self.ik.qadr[k]] = v
      if j == "left_shoulder_roll_joint":
        self.nominal[self.ik.qadr[k]] = 0.15
      if j == "right_shoulder_roll_joint":
        self.nominal[self.ik.qadr[k]] = -0.15
    self.jn = jn
    self.com_override = None  # callable t -> com target, active in [T_CROUCH, T_CATCH]
    self.pelvis_override = None  # callable for the catch-absorb segment

  def posture_weights(self, t, palm_w):
    w = np.zeros(len(self.jn))
    for k, j in enumerate(self.jn):
      if "wrist" in j:
        latched = GRIP_ON <= t <= GRIP_OFF
        w[k] = 0.3 if latched else 2.0
      elif "waist_yaw" in j or "waist_roll" in j:
        w[k] = 1.0
      elif "waist_pitch" in j:
        w[k] = 0.02
      elif any(a in j for a in ("shoulder", "elbow")):
        side = "L" if j.startswith("left") else "R"
        latched = GRIP_ON <= t <= GRIP_OFF
        w[k] = (0.06 if latched else 0.02) if palm_w[side] > 1.0 else 0.4
        if END_STYLE == "film" and t >= T_ARMS0 and palm_w[side] <= 1.0:
          w[k] = 0.4 + 1.6 * ramp(t, T_ARMS0, T_ARMS1)
      elif "hip_yaw" in j or "hip_roll" in j or "ankle_roll" in j:
        w[k] = 0.05
      else:
        w[k] = 0.01
    return w

  def tasks(self, t, q_prev):
    d = self.ik.fk(q_prev)
    tasks = []
    # pelvis position
    if self.com_override is not None and T_CROUCH <= t <= T_CATCH:
      tasks.append(dict(kind="com", target=self.com_override(t), w=300.0))
      pw = 0.0
      ppos = np.zeros(3)
    else:
      ppos = self.pelvis_pos(t)
      pw = (25.0 if t >= T_S2B else 8.0) if GRIP_ON + 0.25 <= t <= GRIP_OFF else 60.0
    if pw > 0:
      tasks.append(dict(kind="body_pos", name="pelvis", target=ppos, w=pw))
    tasks.append(dict(kind="body_rot", name="pelvis", target=rpy_to_mat(*pelvis_rpy(t)), w=30.0))
    tasks.append(dict(kind="body_rot", name="torso_link", target=rpy_to_mat(*torso_rpy(t)), w=15.0))
    # feet
    for side, body in (("L", "left_ankle_roll_link"), ("R", "right_ankle_roll_link")):
      site = "left_foot" if side == "L" else "right_foot"
      st = foot_in_stance(side, t)
      fw = 300.0 if st else 60.0
      tasks.append(dict(kind="site_pos", name=site, target=FOOT[side](t), w=fw))
      fp = FOOT_PITCH(t) if t <= T_CATCH else 0.0
      tasks.append(dict(kind="body_rot", name=body, target=rpy_to_mat(0, fp, 0), w=80.0 if st else 10.0))
    # palms
    palm_w = {}
    ti = self.ik.bid("torso_link")
    R_t, p_t = d.xmat[ti].reshape(3, 3).copy(), d.xpos[ti].copy()
    for side in ("L", "R"):
      site = "left_palm" if side == "L" else "right_palm"
      if GRIP_ON <= t <= GRIP_OFF:
        tasks.append(dict(kind="site_pos", name=site, target=S.hold(side), w=400.0))
        tip = "left_tip" if side == "L" else "right_tip"
        tasks.append(dict(kind="site_pos", name=tip, target=S.hold(side) + np.array([0.07, 0, 0]), w=150.0))
        palm_w[side] = 400.0
      elif T_TAKEOFF < t < GRIP_ON:
        s = ramp(t, T_TAKEOFF, GRIP_ON)
        up = np.array([0.26, 0.22 * (1 if side == "L" else -1), 0.42])
        tgt = (1 - s) * (p_t + R_t @ up) + s * S.hold(side)
        tasks.append(dict(kind="site_pos", name=site, target=tgt, w=40.0 + 300.0 * s))
        palm_w[side] = 40.0 + 300.0 * s
      elif GRIP_OFF < t <= GRIP_OFF + 0.2:
        tasks.append(dict(kind="site_pos", name=site, target=S.hold(side) + np.array([0, 0, 0.01]), w=100.0))
        palm_w[side] = 100.0
      else:
        off, w = palm_style(side, t)
        if off is not None and w > 0:
          tasks.append(dict(kind="site_pos", name=site, target=p_t + R_t @ off, w=w))
        palm_w[side] = w
    return tasks, self.posture_weights(t, palm_w)

  def nominal_at(self, t):
    q = self.nominal.copy()
    if END_STYLE == "film" and t >= T_ARMS0:
      # Arms hang loose like the film's hero. On this model elbow 0 is a right-angle bend and ~1.57 a straight arm,
      # so 1.25 is a relaxed slight bend; shoulder pitch -torso_pitch keeps the upper arm vertical in the world while
      # the torso leans (negative pitch = arm forward). Hands pass outside the knees while it is crouched, then
      # swing a little, out of phase, while it turns; the right arm hangs a bit further forward during the turn.
      s = ramp(t, T_ARMS0, T_ARMS1)
      th = float(torso_rpy(t)[1])
      roll_out = 0.22 - 0.12 * ramp(t, 10.2, 10.8)
      win = ramp(t, 11.0, 11.4) * (1 - ramp(t, 12.8, 13.4))
      sw = 0.12 * np.sin(2 * np.pi * (t - 11.2) / 1.5) * win
      turn = ramp(t, 11.0, 11.6) * (1 - ramp(t, 13.2, 14.0))
      for k, j in enumerate(self.jn):
        side = 1.0 if j.startswith("left") else -1.0
        a = self.ik.qadr[k]
        if "shoulder_pitch" in j:
          tgt = -th - 0.06 + side * sw + (0.04 if side > 0 else -0.08) * turn
        elif "shoulder_roll" in j:
          tgt = side * roll_out
        elif "shoulder_yaw" in j or "wrist" in j:
          tgt = 0.0
        elif "elbow" in j:
          tgt = 1.25
        else:
          continue
        q[a] = (1 - s) * q[a] + s * tgt
    if GRIP_ON <= t <= GRIP_OFF:
      s = ramp(t, T_S1B, T_S2B)  # 0: hanging (arms up), 1: pressing (arms down)
      for k, j in enumerate(self.jn):
        side = 1.0 if j.startswith("left") else -1.0
        if "shoulder_pitch" in j:
          q[self.ik.qadr[k]] = (1 - s) * -2.3 + s * -0.7
        elif "shoulder_roll" in j:
          q[self.ik.qadr[k]] = side * ((1 - s) * 0.35 + s * 0.30)
        elif "elbow" in j:
          q[self.ik.qadr[k]] = (1 - s) * 1.45 + s * 0.9
    return q

  def pelvis_pos(self, t):
    if t <= T_CROUCH:
      return self._pre(t)
    if self.pelvis_override is not None and T_CATCH <= t <= T_ABSORB:
      return self.pelvis_override(t)
    if t >= T_ABSORB and self._post is not None:
      return self._post(t)
    # pass-1 guess between crouch and settle
    return self._guess(t)

  def solve_all(self, q_init, ts, iters=60):
    qs = []
    q = q_init.copy()
    for t in ts:
      tasks, pw = self.tasks(t, q)
      q = self.ik.solve(q, tasks, posture=self.nominal_at(t), posture_w=pw, iters=iters, prox_w=0.3)
      qs.append(q.copy())
    return np.array(qs)


def main():
  c = Choreo()
  m = c.m
  c._pre = pchip(pelvis_keys_pre)
  # Pass-1 guesses: takeoff and catch pelvis positions.
  guess = pchip([(T_CROUCH, [-0.31, 0, 0.50]), (T_TAKEOFF, [0.0, 0, 0.84]),
                 (T_CATCH, [G - 0.40, 0, H - 0.60]), (T_ABSORB, [G - 0.40, 0, H - 0.64]),
                 (T_SETTLE, SETTLE)])
  c._guess = guess
  c._post = None

  q0 = np.zeros(m.nq)
  q0[0:3] = STAND
  q0[3] = 1.0
  q0[c.ik.qadr] = c.nominal[c.ik.qadr]
  ts = np.arange(0.0, T_END + 1e-9, 1.0 / FPS)

  # ---- pass 1 (pelvis guesses everywhere) to get the CoM at crouch/takeoff/catch.
  q = q0.copy()
  for _ in range(3):  # settle the very first pose
    tasks, pw = c.tasks(0.0, q)
    q = c.ik.solve(q, tasks, posture=c.nominal, posture_w=pw, iters=200)
  key_ts = [T_CROUCH, T_TAKEOFF, T_CATCH]
  sub = ts[ts <= T_CATCH + 1e-9]
  qs1 = c.solve_all(q, sub)
  com = {}
  for kt in key_ts:
    i = int(round(kt * FPS))
    c.ik.fk(qs1[i])
    com[kt] = c.ik.d.subtree_com[1].copy()
  Tf = T_CATCH - T_TAKEOFF
  c_to, c_ca, c_cr = com[T_TAKEOFF], com[T_CATCH], com[T_CROUCH]
  v_to = (c_ca - c_to + np.array([0, 0, 0.5 * GRAV * Tf * Tf])) / Tf
  v_ca = v_to - np.array([0, 0, GRAV * Tf])
  print("CoM crouch", c_cr.round(3), "takeoff", c_to.round(3), "catch", c_ca.round(3))
  print("takeoff velocity", v_to.round(2), "|v|=%.2f" % np.linalg.norm(v_to),
        "apex rise %.2f m" % (v_to[2] ** 2 / (2 * GRAV)), "catch velocity", v_ca.round(2))
  Tp = T_TAKEOFF - T_CROUCH

  def com_traj(t):
    if t <= T_TAKEOFF:
      s = (t - T_CROUCH) / Tp
      return hermite(c_cr, np.zeros(3), c_to, v_to, Tp, s)
    tau = t - T_TAKEOFF
    return c_to + v_to * tau + np.array([0, 0, -0.5 * GRAV * tau * tau])

  c.com_override = com_traj

  # ---- pass 2: full solve with the ballistic CoM; then the post-catch pelvis path.
  qs_a = c.solve_all(q, ts[ts <= T_CATCH + 1e-9])
  c.ik.fk(qs_a[-1])
  p_catch = c.ik.d.xpos[c.ik.bid("pelvis")].copy()
  # pelvis moves with ~CoM velocity at the catch; absorb it over T_CATCH..T_ABSORB
  p_abs = p_catch + np.array([0.03, 0.0, -0.06])
  Ta = T_ABSORB - T_CATCH
  c.pelvis_override = lambda t: hermite(p_catch, v_ca, p_abs, np.zeros(3), Ta, (t - T_CATCH) / Ta)
  c._post = pchip([(T_ABSORB, p_abs)] + pelvis_keys_post)
  qs_b = c.solve_all(qs_a[-1], ts[ts > T_CATCH + 1e-9])
  qs = np.concatenate([qs_a, qs_b], 0)

  # Light smoothing of the joint tracks (not the base) to remove IK chatter.
  from scipy.signal import savgol_filter

  qs_s = qs.copy()
  qs_s[:, c.ik.qadr] = savgol_filter(qs[:, c.ik.qadr], 9, 3, axis=0)
  arm = [k for k, j in enumerate(c.jn) if any(a in j for a in ("shoulder", "elbow", "wrist"))]
  arm_q = c.ik.qadr[arm]
  # arms get a wider window outside the latched phase (style moves only)
  free = (np.arange(len(qs)) / FPS < GRIP_ON - 0.35) | (np.arange(len(qs)) / FPS > GRIP_OFF + 0.3)
  sm = savgol_filter(qs[:, arm_q], 21, 3, axis=0)
  tmp = qs_s[:, arm_q]
  tmp[free] = sm[free]
  qs_s[:, arm_q] = tmp

  # Report contact residuals at a few moments.
  for name, tt in [("stand", 0.5), ("duck", 1.8), ("crouch", T_CROUCH), ("takeoff", T_TAKEOFF),
                   ("catch", T_CATCH), ("settle", T_SETTLE), ("on F2", T_S1B), ("on F3", T_S2B),
                   ("rim", T_S3B), ("tall", T_TALL)]:
    i = int(round(tt * FPS))
    tasks, _ = c.tasks(tt, qs[i])
    r = c.ik.residuals(qs[i], tasks)
    print(f"{name:8s} t={tt:5.2f}  " + "  ".join(f"{k}:{v*100:.1f}cm" for k, v in r.items()))

  if END_STYLE == "film":
    for tt in (9.7, 10.0, 10.45, 10.7, 11.2, 11.7, 12.5, 13.4, T_END - 0.02):
      i = int(round(tt * FPS))
      c.ik.fk(qs_s[i])
      com = c.ik.d.subtree_com[1]
      fl = c.ik.d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")]
      fr = c.ik.d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")]
      mid = 0.5 * (fl + fr)
      print(f"end t={tt:5.2f}  CoM-minus-feet-centre x {100 * (com[0] - mid[0]):5.1f} cm  y {100 * (com[1] - mid[1]):5.1f} cm"
            f"  feet x {fl[0]:.2f}/{fr[0]:.2f}")
  out = ROOT / "motions" / os.environ.get("G1B_HERO_OUT", "hero_plan_qpos.npz")
  np.savez(out, qpos=qs_s, fps=FPS, joint_names=np.array(c.jn), grip_on=GRIP_ON, grip_off=GRIP_OFF,
           set_params=json.dumps(S.__dict__), takeoff_velocity=v_to, catch_velocity=v_ca)
  print("saved", out, qs_s.shape)


if __name__ == "__main__":
  main()
