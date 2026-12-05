"""Quick MuJoCo preview of a qpos sequence on the hero set (two camera views + labels).

python -m g1b.preview motions/hero_plan_qpos.npz renders/preview/hero_plan.mp4 [--cine | --climb]
Needs MUJOCO_GL=glfw and a DISPLAY (offscreen buffer only), and ffmpeg (set FFMPEG if it is not on the PATH).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from g1b.set_hero import HeroSet, add_hero_set, hero_set

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


def build_preview_model(s: HeroSet | None = None, pit: bool = True) -> mujoco.MjModel:
  s = s if s is not None else hero_set()
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

  spec = get_spec()
  for b in spec.bodies:  # drop the robot's own tracking light
    for l in list(b.lights):
      spec.delete(l)
  add_hero_set(spec, s)
  spec.visual.global_.offwidth = 1920
  spec.visual.global_.offheight = 1080
  if pit:
    from g1b.pit_visual import dress_pit

    dress_pit(spec, s)
    spec.stat.extent = 6.0
    spec.visual.map.fogstart = 1.2
    spec.visual.map.fogend = 4.0
  else:
    spec.visual.quality.shadowsize = 4096
    light = spec.worldbody.add_light()
    light.pos = (0.3, -1.0, 6.0)
    light.dir = (0.0, 0.15, -1.0)
    light.castshadow = True
    light.diffuse = (0.8, 0.78, 0.72)
    tex = spec.add_texture()
    tex.name = "sky"
    tex.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    tex.rgb1 = (0.55, 0.62, 0.70)
    tex.rgb2 = (0.08, 0.08, 0.10)
    tex.width = 512
    tex.height = 3072
  return spec.compile()


def build_climb_preview_model(pit: bool = True, depth: float = 6.0) -> mujoco.MjModel:
  """G1 + climbing wall; with pit=True the wall is part of the shaft, 'depth' m below the rim."""
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

  from g1b.set_climb import ClimbSet, add_climb_set

  spec = get_spec()
  for b in spec.bodies:
    for l in list(b.lights):
      spec.delete(l)
  add_climb_set(spec, ClimbSet())
  spec.visual.global_.offwidth = 1920
  spec.visual.global_.offheight = 1080
  if pit:
    from g1b.pit_visual import dress_pit

    dress_pit(spec, wall_x=0.0, rim_z=depth, beam=False, bottom=-8.0)
    spec.stat.extent = 6.0
  return spec.compile()


CLIMB_SHOTS = [
  (0.0, 3.0, (-1.6, -0.9, -1.6), (0.0, 0.0, 1.6), 0.3),    # from below: climbing toward the light
  (3.0, 6.0, (-1.9, -1.4, 1.4), (0.0, 0.0, 1.5), 0.6),     # side
  (6.0, 99.0, (-1.2, 0.6, 4.6), (0.0, 0.0, 1.5), 0.6),     # from above, looking down the shaft
]


def look(cam, pos, at):
  pos, at = np.asarray(pos, float), np.asarray(at, float)
  v = at - pos
  dist = np.linalg.norm(v)
  cam.lookat[:] = at
  cam.distance = dist
  cam.azimuth = np.degrees(np.arctan2(v[1], v[0]))
  cam.elevation = np.degrees(np.arcsin(v[2] / dist))


# Film-style shot list for the hero timeline: (t0, t1, camera position, look-at, follow-pelvis weight)
HERO_SHOTS = [
  (0.0, 2.4, (0.40, -1.05, -2.3), (-0.12, 0.0, 1.0), 0.0),    # from the depths, up at the slab edge
  (2.4, 4.4, (-0.55, -2.4, 0.75), (0.25, 0.0, 0.95), 0.3),   # side, slab level: the gap and the lip
  (4.4, 5.7, (0.30, -1.9, -1.25), (0.35, 0.0, 1.25), 0.4),   # under the gap: the leap against the sky
  (5.7, 8.5, (-0.25, -1.85, 0.55), (0.45, 0.0, 1.35), 0.5),  # the stones
  (8.5, 99.0, (2.7, -1.7, 1.85), (0.75, 0.0, 2.05), 0.5),    # from the rim outside: climbing out
]

VIEWS = {
  # name: (lookat, distance, azimuth, elevation)
  "side": (np.array([0.35, 0.0, 1.0]), 4.6, 90.0, -8.0),
  "low": (np.array([0.45, 0.0, 1.0]), 3.4, 72.0, 38.0),
  "back": (np.array([0.45, 0.0, 1.0]), 3.6, 25.0, -12.0),
}


def render(qpos: np.ndarray, out: Path, fps: int = 50, labels=None, s: HeroSet | None = None,
           w: int = 960, h: int = 540, views=("side", "low"), follow: bool = True,
           extra_text=None, shots=None, pit: bool = True, model=None):
  """views=panels side by side; or shots=[(t0,t1,pos,at,follow_w),...] for one cut camera."""
  if shots is not None:
    views = ("cine",)
  m = model if model is not None else build_preview_model(s, pit=pit)
  d = mujoco.MjData(m)
  r = mujoco.Renderer(m, h, w)
  opt = mujoco.MjvOption()
  frames_dir = out.with_suffix("")
  out.parent.mkdir(parents=True, exist_ok=True)
  cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{w * len(views)}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", str(out)]
  proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
  cam = mujoco.MjvCamera()
  pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  for i, q in enumerate(qpos):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    panels = []
    for v in views:
      if v == "cine":
        t = i / fps
        sh = next(x for x in shots if x[0] <= t < x[1]) if any(x[0] <= t < x[1] for x in shots) else shots[-1]
        at = np.asarray(sh[3], float)
        at = (1 - sh[4]) * at + sh[4] * d.xpos[pelvis]
        look(cam, sh[2], at)
      else:
        lookat, dist, az, el = VIEWS[v]
        cam.lookat[:] = lookat
        if follow:
          cam.lookat[:] = 0.5 * lookat + 0.5 * d.xpos[pelvis]
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
      r.update_scene(d, cam, opt)
      panels.append(r.render())
    img = Image.fromarray(np.concatenate(panels, 1))
    dr = ImageDraw.Draw(img)
    txt = f"t = {i / fps:5.2f} s"
    if labels is not None:
      txt += "   " + labels(i / fps)
    if extra_text:
      txt += "   " + extra_text
    dr.text((12, 10), txt, fill=(255, 255, 255))
    proc.stdin.write(np.asarray(img).tobytes())
  proc.stdin.close()
  proc.wait()
  r.close()
  return out


def main():
  src, dst = Path(sys.argv[1]), Path(sys.argv[2])
  z = np.load(src, allow_pickle=True)
  qpos = z["qpos"]
  fps = int(z["fps"]) if "fps" in z else 50
  g_on = float(z["grip_on"]) if "grip_on" in z else None
  g_off = float(z["grip_off"]) if "grip_off" in z else None

  def labels(t):
    if g_on is not None and g_on <= t <= g_off:
      return "hands latched"
    return ""

  if "--climb" in sys.argv:
    render(qpos, dst, fps=fps, labels=lambda t: "", shots=CLIMB_SHOTS, w=1280, h=720,
           model=build_climb_preview_model())
  elif "--cine" in sys.argv:
    render(qpos, dst, fps=fps, labels=labels, shots=HERO_SHOTS, w=1280, h=720)
  else:
    render(qpos, dst, fps=fps, labels=labels)
  print("wrote", dst)


if __name__ == "__main__":
  main()
