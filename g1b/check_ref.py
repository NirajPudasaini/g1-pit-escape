"""Report robot-vs-set penetrations (>1 cm) and self-penetrations along a qpos reference."""
import sys
import mujoco
import numpy as np
from g1b.preview import build_climb_preview_model, build_preview_model


def main(path="motions/hero_plan_qpos.npz", thresh=0.01):
  thresh = float(thresh)
  m = build_climb_preview_model(pit=False) if "climb" in path else build_preview_model(pit=False)
  d = mujoco.MjData(m)
  z = np.load(path); Q = z["qpos"]; fps = int(z["fps"])
  name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
  setg = {i for i in range(m.ngeom) if name(i).startswith("set_")}
  worst, selfw = {}, {}
  for i, q in enumerate(Q):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    for c in d.contact[:d.ncon]:
      a, b = c.geom1, c.geom2
      if (a in setg) and (b in setg):
        continue
      key = (name(a), name(b))
      tgt = worst if ((a in setg) or (b in setg)) else selfw
      if c.dist < -thresh and (key not in tgt or c.dist < tgt[key][0]):
        tgt[key] = (c.dist, i / fps)
  for title, w in (("robot x set", worst), ("self", selfw)):
    print(f"--- {title}: {len(w)} pairs > {thresh*100:.0f} cm")
    for k, (dist, t) in sorted(w.items(), key=lambda kv: kv[1][0])[:25]:
      print(f"  {k[0]:28s} x {k[1]:28s} {-dist*100:5.1f} cm at t={t:.2f}")


if __name__ == "__main__":
  main(*sys.argv[1:])
