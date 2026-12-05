"""Small whole-body IK for the G1 (damped least squares on MuJoCo Jacobians).

Tasks are soft (weighted). The floating base is part of the solve. Joints are kept inside
mjlab's soft limits (90 % of the range) so the reference never asks for a pose that the
tracking env would clip or penalise.
"""

from __future__ import annotations

import mujoco
import numpy as np


def rotvec_from_mat(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, R.reshape(-1))
  if q[0] < 0:
    q = -q
  v = q[1:]
  s = np.linalg.norm(v)
  if s < 1e-12:
    return np.zeros(3)
  ang = 2.0 * np.arctan2(s, q[0])
  return v / s * ang


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
  """Extrinsic roll(x) then pitch(y) then yaw(z): R = Rz(y) Ry(p) Rx(r)."""
  cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
  Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
  Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
  Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
  return Rz @ Ry @ Rx


class G1IK:
  def __init__(self, m: mujoco.MjModel, soft_factor: float = 0.9):
    self.m = m
    self.d = mujoco.MjData(m)
    self.nv = m.nv
    # Hinge joints (all but the free joint) -> qpos/dof addresses and soft limits.
    self.hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    self.qadr = np.array([m.jnt_qposadr[j] for j in self.hinge])
    self.dadr = np.array([m.jnt_dofadr[j] for j in self.hinge])
    lo, hi = m.jnt_range[self.hinge, 0], m.jnt_range[self.hinge, 1]
    c, h = (lo + hi) / 2, (hi - lo) / 2 * soft_factor
    self.lo, self.hi = c - h, c + h
    self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.hinge]
    self._jp = np.zeros((3, self.nv))
    self._jr = np.zeros((3, self.nv))

  def sid(self, name):
    return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name)

  def bid(self, name):
    return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)

  def fk(self, q):
    self.d.qpos[:] = q
    mujoco.mj_kinematics(self.m, self.d)
    mujoco.mj_comPos(self.m, self.d)
    return self.d

  def solve(self, q0, tasks, posture=None, posture_w=None, iters=40, damping=1e-3,
            max_step=0.25, tol=1e-6, prox_w=0.0):
    """tasks: list of dicts with keys
         kind: 'site_pos' | 'body_pos' | 'body_rot' | 'com'
         name (site/body), target (xyz or 3x3), w (weight)
    posture: full qpos-sized target for hinge joints (only hinge entries used)."""
    m, d = self.m, self.d
    q = q0.copy()
    for _ in range(iters):
      self.fk(q)
      Js, es, ws = [], [], []
      for t in tasks:
        k, w = t["kind"], t["w"]
        if w <= 0:
          continue
        if k == "site_pos":
          i = self.sid(t["name"])
          mujoco.mj_jacSite(m, d, self._jp, None, i)
          Js.append(self._jp.copy()); es.append(t["target"] - d.site_xpos[i]); ws.append(np.full(3, w))
        elif k == "body_pos":
          i = self.bid(t["name"])
          mujoco.mj_jacBody(m, d, self._jp, None, i)
          Js.append(self._jp.copy()); es.append(t["target"] - d.xpos[i]); ws.append(np.full(3, w))
        elif k == "body_rot":
          i = self.bid(t["name"])
          mujoco.mj_jacBody(m, d, None, self._jr, i)
          R = d.xmat[i].reshape(3, 3)
          e = rotvec_from_mat(t["target"] @ R.T)
          if "axes" in t:  # only some world axes matter (e.g. keep sole flat, free yaw)
            A = np.asarray(t["axes"], float)
            Js.append(A @ self._jr); es.append(A @ e); ws.append(np.full(A.shape[0], w))
          else:
            Js.append(self._jr.copy()); es.append(e); ws.append(np.full(3, w))
        elif k == "com":
          mujoco.mj_jacSubtreeCom(m, d, self._jp, 1)
          Js.append(self._jp.copy()); es.append(t["target"] - d.subtree_com[1]); ws.append(np.full(3, w))
        else:
          raise ValueError(k)
      J = np.vstack(Js) if Js else np.zeros((0, self.nv))
      e = np.concatenate(es) if es else np.zeros(0)
      W = np.concatenate(ws) if ws else np.zeros(0)
      H = J.T @ (W[:, None] * J) + damping * np.eye(self.nv)
      g = J.T @ (W * e)
      if posture is not None:
        pw = np.zeros(self.nv)
        pw[self.dadr] = posture_w
        H += np.diag(pw)
        g[self.dadr] += posture_w * (posture[self.qadr] - q[self.qadr])
      if prox_w > 0:  # stay close to the previous frame (no flips between frames)
        H[self.dadr, self.dadr] += prox_w
        g[self.dadr] += prox_w * (q0[self.qadr] - q[self.qadr])
      dq = np.linalg.solve(H, g)
      n = np.linalg.norm(dq)
      if n > max_step:
        dq *= max_step / n
      mujoco.mj_integratePos(m, q, dq, 1.0)
      q[self.qadr] = np.clip(q[self.qadr], self.lo, self.hi)
      q[3:7] /= np.linalg.norm(q[3:7])
      if n < tol:
        break
    self.fk(q)
    return q

  def residuals(self, q, tasks):
    d = self.fk(q)
    out = {}
    for t in tasks:
      if t["w"] <= 0:
        continue
      if t["kind"] == "site_pos":
        out[t["name"]] = float(np.linalg.norm(t["target"] - d.site_xpos[self.sid(t["name"])]))
      elif t["kind"] == "com":
        out["com"] = float(np.linalg.norm(t["target"] - d.subtree_com[1]))
    return out
