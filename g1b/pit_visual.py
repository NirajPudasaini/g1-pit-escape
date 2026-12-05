"""Film-look dressing for MuJoCo previews: a round stone shaft, sky, sand, sun and fog.

Visual only (contype/conaffinity 0). The physics set (set_hero) is unchanged; the flat
physics wall box is hidden and the round shaft wall passes through its face at the robot.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from g1b.set_hero import HeroSet, hero_set

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PIT_R = 3.5
PIT_BOTTOM = -12.0


def _smooth_noise(h, w, scale, rng):
  small = rng.random((max(2, h // scale), max(2, w // scale)))
  img = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
  return np.asarray(img, np.float32) / 255.0


def make_stone_texture(path: Path, size=1024, seed=0):
  """Layered dry-stone courses, sandy grey-brown, tileable left-right."""
  rng = np.random.default_rng(seed)
  H = W = size
  img = np.zeros((H, W, 3), np.float32)
  base = np.array([0.56, 0.51, 0.43])
  mortar = np.array([0.16, 0.14, 0.12])
  y = 0
  fine = 0.55 * _smooth_noise(H, W, 4, rng) + 0.45 * _smooth_noise(H, W, 16, rng)
  while y < H:
    rh = int(rng.integers(34, 78))
    x0 = int(rng.integers(0, 200))
    x = 0
    widths = []
    while x < W:
      bw = int(rng.integers(90, 300))
      widths.append(bw)
      x += bw
    xs = np.cumsum([0] + widths)
    for k in range(len(widths)):
      a, b = xs[k], min(xs[k + 1], W + 400)
      tint = base * rng.uniform(0.70, 1.10) * np.array([1.0, 1.0, 1.0 + rng.uniform(-0.04, 0.04)])
      cols = (np.arange(a, b) + x0) % W
      rows = np.arange(y, min(y + rh, H))
      block = np.ones((len(rows), len(cols), 1)) * tint
      # edge darkening (rounded stone look)
      ry = np.minimum(rows - y, y + rh - 1 - rows)[:, None]
      rx = np.minimum(np.arange(len(cols)), len(cols) - 1 - np.arange(len(cols)))[None, :]
      edge = np.clip(np.minimum(ry / 7.0, rx / 9.0), 0, 1)
      block = block * (0.55 + 0.45 * edge[..., None])
      img[np.ix_(rows, cols)] = block
      # mortar
      img[np.ix_(rows, cols[:3])] = mortar
    img[y:y + 3, :] = mortar
    y += rh
  img *= (0.75 + 0.5 * fine[..., None])
  # vertical weathering streaks
  streak = _smooth_noise(H // 8, W, 6, rng)
  streak = np.asarray(Image.fromarray((streak * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
  img *= (0.85 + 0.25 * streak[..., None])
  img = np.clip(img, 0, 1)
  Image.fromarray((img * 255).astype(np.uint8)).save(path)


def make_sand_texture(path: Path, size=512, seed=1):
  rng = np.random.default_rng(seed)
  n = 0.5 * _smooth_noise(size, size, 3, rng) + 0.5 * _smooth_noise(size, size, 24, rng)
  base = np.array([0.80, 0.69, 0.52])
  img = base[None, None, :] * (0.8 + 0.35 * n[..., None])
  Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def ensure_textures():
  ASSETS.mkdir(exist_ok=True)
  st, sa = ASSETS / "stone_courses.png", ASSETS / "sand.png"
  if not st.exists():
    make_stone_texture(st)
  if not sa.exists():
    make_sand_texture(sa)
  return st, sa


def _shaft_mesh(spec, name, cx, cy, r, z0, z1, n=128, nz=40, tile=2.0):
  circ = 2 * np.pi * r
  ntile = max(1, round(circ / tile))
  verts, norms, uvs, faces = [], [], [], []
  zs = np.linspace(z0, z1, nz + 1)
  for k, z in enumerate(zs):
    for j in range(n + 1):
      th = 2 * np.pi * j / n
      verts.append([cx + r * np.cos(th), cy + r * np.sin(th), z])
      norms.append([-np.cos(th), -np.sin(th), 0.0])
      uvs.append([ntile * j / n, (z - z0) / tile * 0.5])
  W = n + 1
  for k in range(nz):
    for j in range(n):
      a, b, c, d = k * W + j, k * W + j + 1, (k + 1) * W + j, (k + 1) * W + j + 1
      faces += [a, c, b, b, c, d]  # wound to face the axis
  m = spec.add_mesh()
  m.name = name
  m.uservert = np.asarray(verts, float).ravel().tolist()
  m.usernormal = np.asarray(norms, float).ravel().tolist()
  m.usertexcoord = np.asarray(uvs, float).ravel().tolist()
  m.userface = faces
  m.userfacetexcoord = faces
  m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  return m


def _ring_mesh(spec, name, cx, cy, r0, r1, z, n=128, tile=3.0):
  verts, norms, uvs, faces = [], [], [], []
  for j in range(n + 1):
    th = 2 * np.pi * j / n
    for r in (r0, r1):
      x, y = cx + r * np.cos(th), cy + r * np.sin(th)
      verts.append([x, y, z])
      norms.append([0, 0, 1.0])
      uvs.append([x / tile, y / tile])
  for j in range(n):
    a, b, c, d = 2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 3
    faces += [a, b, c, c, b, d]
  m = spec.add_mesh()
  m.name = name
  m.uservert = np.asarray(verts, float).ravel().tolist()
  m.usernormal = np.asarray(norms, float).ravel().tolist()
  m.usertexcoord = np.asarray(uvs, float).ravel().tolist()
  m.userface = faces
  m.userfacetexcoord = faces
  m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  return m


def dress_pit(spec: mujoco.MjSpec, s: HeroSet | None = None, wall_x: float | None = None,
              rim_z: float | None = None, beam: bool = True, bottom: float = PIT_BOTTOM):
  """wall_x: x of the shaft wall at y=0 (default: hero wall face); rim_z: ground level."""
  s = s if s is not None else hero_set()
  stone_png, sand_png = ensure_textures()
  wall_x = s.gap if wall_x is None else wall_x
  rim_z = s.lip_z if rim_z is None else rim_z
  cx, cy = wall_x - PIT_R, 0.0

  def tex2d(name, file):
    t = spec.add_texture()
    t.name = name
    t.type = mujoco.mjtTexture.mjTEXTURE_2D
    t.file = str(file)
    return t

  tex2d("stone", stone_png)
  tex2d("sand", sand_png)
  mat = spec.add_material()
  mat.name = "pit_stone"
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "stone"
  mat.specular = 0.05
  mat.shininess = 0.05
  mat.rgba = (1, 1, 1, 1)
  matb = spec.add_material()
  matb.name = "block_stone"
  matb.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "stone"
  matb.texuniform = True
  matb.texrepeat = (1.2, 1.2)
  matb.specular = 0.05
  mats = spec.add_material()
  mats.name = "sand"
  mats.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "sand"
  mats.specular = 0.02

  _shaft_mesh(spec, "shaft", cx, cy, PIT_R, bottom, rim_z, nz=int(max(8, (rim_z - bottom) / 0.35)))
  _ring_mesh(spec, "ground", cx, cy, PIT_R - 0.001, 45.0, rim_z)
  wb = spec.worldbody
  for name, mesh, mt in (("vis_shaft", "shaft", "pit_stone"), ("vis_ground", "ground", "sand")):
    g = wb.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = mesh
    g.material = mt
    g.contype = 0
    g.conaffinity = 0
    g.group = 1
  # Pit floor (dark, far below) and the slab's beam running back into the wall.
  boxes = [("vis_floor", (PIT_R + 0.5, PIT_R + 0.5, 0.1), (cx, cy, bottom))]
  if beam:
    boxes.append(("vis_beam", (0.8, 1.35, 0.225), (-0.8, 2.15, -0.225)))
  for name, size, pos in boxes:
    g = wb.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = size
    g.pos = pos
    g.material = "block_stone"
    g.contype = 0
    g.conaffinity = 0
    g.group = 1
  # Physics set: stone look; hide the flat wall box (the round shaft stands in for it).
  for g in list(spec.geoms):
    if g.name.startswith("set_"):
      if g.name in ("set_wall", "set_floor"):
        spec.delete(g)
      else:
        g.material = "block_stone"
        g.rgba = (1, 1, 1, 1)
  for st in spec.sites:
    if st.name.startswith("set_hold"):
      st.rgba = (0, 0, 0, 0)

  # Sky: bright, warm near the zenith.
  sky = spec.add_texture()
  sky.name = "skybox"
  sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
  sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
  sky.rgb1 = (0.97, 0.95, 0.88)
  sky.rgb2 = (0.62, 0.70, 0.78)
  sky.width = 512
  sky.height = 3072
  # Sun shaft from above + a weak bounce light from the bright opening.
  sun = wb.add_light()
  sun.name = "sun"
  sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
  sun.pos = (cx - 2.0, cy - 1.0, 8.0)
  sun.dir = (0.55, 0.30, -1.0)
  sun.castshadow = True
  sun.diffuse = (1.0, 0.93, 0.80)
  sun.specular = (0.15, 0.15, 0.15)
  fill = wb.add_light()
  fill.name = "fill"
  fill.pos = (cx, cy, rim_z + 2.0)
  fill.dir = (0, 0, -1)
  fill.castshadow = False
  fill.diffuse = (0.30, 0.29, 0.27)
  spec.visual.headlight.ambient = (0.16, 0.15, 0.13)
  spec.visual.headlight.diffuse = (0.20, 0.20, 0.19)
  spec.visual.headlight.specular = (0, 0, 0)
  spec.visual.rgba.fog = (0.05, 0.045, 0.04, 1.0)
  spec.visual.rgba.haze = (0.9, 0.88, 0.8, 1.0)
  spec.visual.quality.shadowsize = 8192
  spec.visual.map.znear = 0.01
  spec.visual.map.zfar = 80.0
