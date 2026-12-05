"""Export a MuJoCo rollout for Blender: robot meshes (compiled vertices) + per-frame geom poses.

python -m g1b.export_blender --qpos motions/hero_run.npz --task hero --out exports/hero
Writes <out>/meshes/*.obj (once per mesh), <out>/anim.npz (pos/quat per frame per robot geom),
<out>/set.json (static boxes of the physics set + hold sites), <out>/meta.json.
The hero set is built from G1B_HERO_SET, not read from the run: set it to the set of the run (see scripts/render.sh).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build(task: str):
  from g1b.preview import build_climb_preview_model, build_preview_model

  return build_climb_preview_model(pit=False) if task == "climb" else build_preview_model(pit=False)


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, normals: np.ndarray | None = None):
  with open(path, "w") as f:
    for v in verts:
      f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for fc in faces + 1:
      f.write(f"f {fc[0]} {fc[1]} {fc[2]}\n")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--qpos", required=True)
  ap.add_argument("--task", default="hero", choices=["hero", "climb"])
  ap.add_argument("--out", required=True)
  a = ap.parse_args()
  out = ROOT / a.out
  (out / "meshes").mkdir(parents=True, exist_ok=True)
  m = build(a.task)
  d = mujoco.MjData(m)
  z = np.load(ROOT / a.qpos, allow_pickle=True)
  Q = z["qpos"]
  fps = int(z["fps"])
  latched = z["latched"] if "latched" in z.files else None

  name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
  geoms = []
  for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_bodyid[g] == 0:
      continue
    if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0:
      continue
    mid = m.geom_dataid[g]
    mname = name(mujoco.mjtObj.mjOBJ_MESH, mid)
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    obj = out / "meshes" / f"{mname}.obj"
    if not obj.exists():
      write_obj(obj, m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn])
    rgba = m.geom_rgba[g]
    matid = m.geom_matid[g]
    mat = name(mujoco.mjtObj.mjOBJ_MATERIAL, matid) if matid >= 0 else ""
    dark = (mat == "black") or (matid >= 0 and m.mat_rgba[matid][0] < 0.4) or rgba[0] < 0.4
    geoms.append(dict(geom=g, mesh=mname, body=name(mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]),
                      material="dark" if dark else "shell"))
  gid = np.array([x["geom"] for x in geoms])
  P = np.zeros((len(Q), len(gid), 3), np.float32)
  R = np.zeros((len(Q), len(gid), 4), np.float32)
  qbuf = np.zeros(4)
  for i, q in enumerate(Q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    P[i] = d.geom_xpos[gid]
    for k, g in enumerate(gid):
      mujoco.mju_mat2Quat(qbuf, d.geom_xmat[g])
      R[i, k] = qbuf
  np.savez_compressed(out / "anim.npz", pos=P, quat=R, fps=fps,
                      latched=latched if latched is not None else np.zeros((len(Q), 2), bool))
  boxes, sites = [], []
  for g in range(m.ngeom):
    n = name(mujoco.mjtObj.mjOBJ_GEOM, g)
    if n.startswith("set_") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
      boxes.append(dict(name=n, pos=m.geom_pos[g].tolist(), size=m.geom_size[g].tolist()))
  for s_ in range(m.nsite):
    n = name(mujoco.mjtObj.mjOBJ_SITE, s_)
    if n.startswith("set_hold"):
      sites.append(dict(name=n, pos=m.site_pos[s_].tolist()))
  json.dump(dict(boxes=boxes, holds=sites), open(out / "set.json", "w"), indent=1)
  json.dump(dict(task=a.task, fps=fps, frames=len(Q), geoms=geoms, source=a.qpos), open(out / "meta.json", "w"), indent=1)
  print("exported", out, len(Q), "frames,", len(geoms), "robot geoms,", len(boxes), "set boxes")


if __name__ == "__main__":
  main()
