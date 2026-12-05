"""Build and render the pit-escape scene in Blender from a MuJoCo export.

blender -b -P blender/build_scene.py -- --export exports/hero --shots blender/shots/hero.json \
    --out renders/hero [--engine eevee|cycles] [--res 1920x1080] [--frames 0:100] [--save scene.blend]

Shot file (JSON): {"pit": {...}, "bats": {...} | null, "timewarp": [[t0, t1, speed], ...],
                   "shots": [{"t0":..,"t1":..,"pos":[..],"at":[..],"follow":0.5,"lens":35,"fstop":2.8}, ...]}
The robot is keyed from <export>/anim.npz (MuJoCo geom poses), so Blender shows exactly the
simulated motion. Bats are a flapping swarm generated here (render-only).
"""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]


def args():
  argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
  a = dict(export=None, shots=None, out=None, engine="eevee", res="1920x1080", frames=None, save=None,
           samples="64", render="1", debug_frame=None, frame_list=None)
  i = 0
  while i < len(argv):
    k = argv[i].lstrip("-").replace("-", "_")
    a[k] = argv[i + 1]
    i += 2
  return a


A = args()
EXP = ROOT / A["export"]
SH = json.load(open(ROOT / A["shots"]))
META = json.load(open(EXP / "meta.json"))
SET = json.load(open(EXP / "set.json"))
ANIM = np.load(EXP / "anim.npz")
SIM_FPS = int(ANIM["fps"])
FPS = 24

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS


# ------------------------------------------------------------------ time warp (slow motion)
def make_warp(segs):
  """segs: [[t0,t1,speed],...] in sim seconds; elsewhere speed 1. Returns t->frame and inverse."""
  segs = sorted(segs)
  knots_t, knots_f = [0.0], [0.0]
  t, f = 0.0, 0.0
  for t0, t1, sp in segs:
    if t0 > t:
      f += (t0 - t) * FPS
      t = t0
      knots_t.append(t)
      knots_f.append(f)
    f += (t1 - t0) * FPS / sp
    t = t1
    knots_t.append(t)
    knots_f.append(f)
  knots_t.append(1e4)
  knots_f.append(f + (1e4 - t) * FPS)
  kt, kf = np.array(knots_t), np.array(knots_f)
  return (lambda tt: np.interp(tt, kt, kf)), (lambda ff: np.interp(ff, kf, kt))


T2F, F2T = make_warp(SH.get("timewarp", []))
T_ANIM_END = (ANIM["pos"].shape[0] - 1) / SIM_FPS
T_SIM_END = T_ANIM_END + SH.get("tail_s", 0.0)  # hold the last pose for a closing beat


# ------------------------------------------------------------------ materials
def principled(name, base, rough=0.5, metal=0.0, coat=0.0):
  m = bpy.data.materials.new(name)
  m.use_nodes = True
  b = m.node_tree.nodes["Principled BSDF"]
  b.inputs["Base Color"].default_value = (*base, 1)
  b.inputs["Roughness"].default_value = rough
  b.inputs["Metallic"].default_value = metal
  if "Coat Weight" in b.inputs:
    b.inputs["Coat Weight"].default_value = coat
  return m


def stone_material(name="stone", scale=1.0, tint=(1.0, 1.0, 1.0)):
  img_path = ROOT / "assets" / "stone_courses.png"
  img = bpy.data.images.load(str(img_path), check_existing=True)
  m = bpy.data.materials.new(name)
  m.use_nodes = True
  N, L = m.node_tree.nodes, m.node_tree.links
  bsdf = N["Principled BSDF"]
  tc = N.new("ShaderNodeTexCoord")
  mp = N.new("ShaderNodeMapping")
  mp.inputs["Scale"].default_value = (0.5 * scale, 0.25 * scale, 1.0)  # 1 image = 2 m x 4 m
  L.new(tc.outputs["UV"], mp.inputs["Vector"])
  it = N.new("ShaderNodeTexImage")
  it.image = img
  it.interpolation = "Cubic"
  L.new(mp.outputs["Vector"], it.inputs["Vector"])
  grime = N.new("ShaderNodeTexNoise")
  grime.inputs["Scale"].default_value = 1.5
  grime.inputs["Detail"].default_value = 6.0
  L.new(mp.outputs["Vector"], grime.inputs["Vector"])
  gr = N.new("ShaderNodeValToRGB")
  gr.color_ramp.elements[0].position = 0.3
  gr.color_ramp.elements[0].color = (0.55, 0.52, 0.48, 1)
  gr.color_ramp.elements[1].position = 0.75
  gr.color_ramp.elements[1].color = (1.0, 0.97, 0.92, 1)
  L.new(grime.outputs["Fac"], gr.inputs["Fac"])
  mul = N.new("ShaderNodeMix")
  mul.data_type = "RGBA"
  mul.blend_type = "MULTIPLY"
  mul.inputs["Factor"].default_value = 1.0
  L.new(it.outputs["Color"], mul.inputs["A"])
  L.new(gr.outputs["Color"], mul.inputs["B"])
  hsv = N.new("ShaderNodeHueSaturation")
  hsv.inputs["Saturation"].default_value = 0.85
  hsv.inputs["Value"].default_value = 0.78 * tint[0] * SH["pit"].get("stone_value", 1.0)
  L.new(mul.outputs["Result"], hsv.inputs["Color"])
  L.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.9
  fine = N.new("ShaderNodeTexNoise")
  fine.inputs["Scale"].default_value = 40.0
  fine.inputs["Detail"].default_value = 8.0
  L.new(mp.outputs["Vector"], fine.inputs["Vector"])
  bw = N.new("ShaderNodeRGBToBW")
  L.new(it.outputs["Color"], bw.inputs["Color"])
  hsum = N.new("ShaderNodeMath")
  hsum.operation = "MULTIPLY_ADD"
  L.new(fine.outputs["Fac"], hsum.inputs[0])
  hsum.inputs[1].default_value = 0.25
  L.new(bw.outputs["Val"], hsum.inputs[2])
  bump = N.new("ShaderNodeBump")
  bump.inputs["Strength"].default_value = 0.7
  bump.inputs["Distance"].default_value = 0.03
  L.new(hsum.outputs[0], bump.inputs["Height"])
  L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
  return m


def sand_material():
  m = bpy.data.materials.new("sand")
  m.use_nodes = True
  N, L = m.node_tree.nodes, m.node_tree.links
  bsdf = N["Principled BSDF"]
  noise = N.new("ShaderNodeTexNoise")
  noise.inputs["Scale"].default_value = 3.0
  noise.inputs["Detail"].default_value = 8.0
  ramp = N.new("ShaderNodeValToRGB")
  sv = SH["pit"].get("sand_value", 1.0)
  ramp.color_ramp.elements[0].color = (0.36 * sv, 0.26 * sv, 0.16 * sv, 1)
  ramp.color_ramp.elements[1].color = (0.55 * sv, 0.42 * sv, 0.27 * sv, 1)
  L.new(noise.outputs["Fac"], ramp.inputs["Fac"])
  L.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.95
  bump = N.new("ShaderNodeBump")
  bump.inputs["Strength"].default_value = 0.25
  fine = N.new("ShaderNodeTexNoise")
  fine.inputs["Scale"].default_value = 60.0
  L.new(fine.outputs["Fac"], bump.inputs["Height"])
  L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
  return m


MAT_SHELL = principled("g1_shell", (0.80, 0.80, 0.82), rough=0.30, metal=0.15, coat=0.4)
MAT_DARK = principled("g1_dark", (0.035, 0.035, 0.04), rough=0.42, metal=0.2)
MAT_STONE = stone_material("stone_shaft")
MAT_BLOCK = stone_material("stone_block", tint=(1.05, 1.03, 1.0))
MAT_SAND = sand_material()
MAT_BAT = principled("bat", (0.015, 0.012, 0.012), rough=0.7)
MAT_FLOOR = principled("pit_floor", (0.05, 0.045, 0.04), rough=1.0)


def new_obj(name, me, mat=None):
  ob = bpy.data.objects.new(name, me)
  scene.collection.objects.link(ob)
  if mat is not None:
    ob.data.materials.append(mat)
  return ob


# ------------------------------------------------------------------ the pit
PIT = SH["pit"]
CX, CY, R = PIT["cx"], PIT["cy"], PIT["r"]
RIM, BOT = PIT["rim"], PIT["bottom"]


def shaft():
  bm = bmesh.new()
  n, nz = 256, int((RIM - BOT) / 0.25)
  uv_layer = bm.loops.layers.uv.new()
  verts = [[bm.verts.new((CX + R * math.cos(2 * math.pi * j / n), CY + R * math.sin(2 * math.pi * j / n),
                           BOT + (RIM - BOT) * k / nz)) for j in range(n)] for k in range(nz + 1)]
  circ = 2 * math.pi * R
  for k in range(nz):
    for j in range(n):
      j2 = (j + 1) % n
      f = bm.faces.new((verts[k][j], verts[k + 1][j], verts[k + 1][j2], verts[k][j2]))
      for loop, (jj, kk) in zip(f.loops, ((j, k), (j, k + 1), (j + 1, k + 1), (j + 1, k))):
        loop[uv_layer].uv = (circ * jj / n, BOT + (RIM - BOT) * kk / nz)
  me = bpy.data.meshes.new("shaft")
  bm.to_mesh(me)
  bm.free()
  ob = new_obj("shaft", me, MAT_STONE)
  for p in me.polygons:
    p.use_smooth = True
  # a little geometric roughness on the wall
  disp_tex = bpy.data.textures.new("wall_disp", type="CLOUDS")
  disp_tex.noise_scale = 0.35
  mod = ob.modifiers.new("disp", "DISPLACE")
  mod.texture = disp_tex
  mod.strength = -0.05
  mod.direction = "NORMAL"
  return ob


def ground():
  bm = bmesh.new()
  n = 256
  uv_layer = bm.loops.layers.uv.new()
  rings = [R, R + 0.6, R + 2.0, R + 6.0, R + 20.0, 120.0]
  verts = [[bm.verts.new((CX + r * math.cos(2 * math.pi * j / n), CY + r * math.sin(2 * math.pi * j / n), RIM))
            for j in range(n)] for r in rings]
  for k in range(len(rings) - 1):
    for j in range(n):
      j2 = (j + 1) % n
      f = bm.faces.new((verts[k][j], verts[k][j2], verts[k + 1][j2], verts[k + 1][j]))
      for loop in f.loops:
        loop[uv_layer].uv = (loop.vert.co.x * 0.25, loop.vert.co.y * 0.25)
  me = bpy.data.meshes.new("ground")
  bm.to_mesh(me)
  bm.free()
  return new_obj("ground", me, MAT_SAND)


def box(name, pos, size, mat, yaw=0.0):
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  c, s_ = math.cos(yaw), math.sin(yaw)
  for v in bm.verts:
    lx, ly, lz = v.co.x * 2 * size[0], v.co.y * 2 * size[1], v.co.z * 2 * size[2]
    v.co = Vector((c * lx - s_ * ly + pos[0], s_ * lx + c * ly + pos[1], lz + pos[2]))
  uv_layer = bm.loops.layers.uv.new()
  for f in bm.faces:
    nrm = f.normal
    for loop in f.loops:
      co = loop.vert.co
      if abs(nrm.z) > 0.5:
        loop[uv_layer].uv = (co.x, co.y)
      elif abs(nrm.x) > 0.5:
        loop[uv_layer].uv = (co.y, co.z)
      else:
        loop[uv_layer].uv = (co.x, co.z)
  me = bpy.data.meshes.new(name)
  bm.to_mesh(me)
  bm.free()
  ob = new_obj(name, me, mat)
  bev = ob.modifiers.new("bevel", "BEVEL")
  bev.width = 0.012
  bev.segments = 2
  return ob


shaft()
if PIT.get("ground_style", "ring") != "none":
  ground()
box("pit_floor", (CX, CY, BOT - 0.1), (R + 0.3, R + 0.3, 0.1), MAT_FLOOR)
for b in SET["boxes"]:
  if b["name"] in ("set_wall", "set_floor") or b["name"].startswith("set_ring_"):
    continue
  box(b["name"], b["pos"], b["size"], MAT_BLOCK)
for b in PIT.get("extra_boxes", []):
  box(b["name"], b["pos"], b["size"], MAT_BLOCK)
# distant fortress on the horizon
def stone_box_material(name, scale=0.15, tint=(1.0, 1.0, 1.0), value=0.8, bump=0.6, flat=0.0):
  """Stone image with box projection in object space (works on any mesh, no UVs needed)."""
  img = bpy.data.images.load(str(ROOT / "assets" / "stone_courses.png"), check_existing=True)
  m = bpy.data.materials.new(name)
  m.use_nodes = True
  N, L = m.node_tree.nodes, m.node_tree.links
  bsdf = N["Principled BSDF"]
  tc = N.new("ShaderNodeTexCoord")
  mp = N.new("ShaderNodeMapping")
  mp.inputs["Scale"].default_value = (scale, scale, scale * 0.5)
  L.new(tc.outputs["Object"], mp.inputs["Vector"])
  it = N.new("ShaderNodeTexImage")
  it.image = img
  it.projection = "BOX"
  it.projection_blend = 0.25
  L.new(mp.outputs["Vector"], it.inputs["Vector"])
  grime = N.new("ShaderNodeTexNoise")
  grime.inputs["Scale"].default_value = 0.08 / max(scale, 1e-3)
  grime.inputs["Detail"].default_value = 6.0
  L.new(tc.outputs["Object"], grime.inputs["Vector"])
  gr = N.new("ShaderNodeValToRGB")
  gr.color_ramp.elements[0].position = 0.3
  gr.color_ramp.elements[0].color = (0.62, 0.55, 0.50, 1)
  gr.color_ramp.elements[1].position = 0.75
  gr.color_ramp.elements[1].color = (1.0, 0.97, 0.93, 1)
  L.new(grime.outputs["Fac"], gr.inputs["Fac"])
  mul = N.new("ShaderNodeMix")
  mul.data_type = "RGBA"
  mul.blend_type = "MULTIPLY"
  mul.inputs["Factor"].default_value = 1.0
  L.new(it.outputs["Color"], mul.inputs["A"])
  L.new(gr.outputs["Color"], mul.inputs["B"])
  tintn = N.new("ShaderNodeMix")
  tintn.data_type = "RGBA"
  tintn.blend_type = "MULTIPLY"
  tintn.inputs["Factor"].default_value = 1.0
  tintn.inputs["B"].default_value = (tint[0] * value, tint[1] * value, tint[2] * value, 1)
  L.new(mul.outputs["Result"], tintn.inputs["A"])
  flatn = N.new("ShaderNodeMix")
  flatn.data_type = "RGBA"
  flatn.inputs["Factor"].default_value = flat
  flatn.inputs["B"].default_value = (0.62 * tint[0] * value, 0.55 * tint[1] * value, 0.46 * tint[2] * value, 1)
  L.new(tintn.outputs["Result"], flatn.inputs["A"])
  L.new(flatn.outputs["Result"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.92
  bw = N.new("ShaderNodeRGBToBW")
  L.new(it.outputs["Color"], bw.inputs["Color"])
  bp = N.new("ShaderNodeBump")
  bp.inputs["Strength"].default_value = bump
  L.new(bw.outputs["Val"], bp.inputs["Height"])
  L.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
  return m


def mesh_obj(name, verts, faces, mat, smooth=False):
  me = bpy.data.meshes.new(name)
  me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
  me.validate()
  for pl in me.polygons:
    pl.use_smooth = smooth
  return new_obj(name, me, mat)


def build_blocks_fort():
  MAT_FORT = stone_material("stone_fort", scale=0.25, tint=(1.15, 1.0, 1.0))
  rng = np.random.default_rng(3)
  fort_center = math.radians(PIT.get("fort_azimuth", 20))
  for k in range(9):
    th = fort_center + (k - 4) * 0.16
    rr = 60.0 + rng.uniform(-4, 4)
    cx_, cy_ = CX + rr * math.cos(th), CY + rr * math.sin(th)
    yaw = th + math.pi / 2
    L_, H_ = rng.uniform(7, 10), rng.uniform(9, 15)
    box(f"fort_wall_{k}", (cx_, cy_, RIM + H_ / 2), (L_ / 2, 1.5, H_ / 2), MAT_FORT, yaw)
    for j in range(int(L_ / 1.2)):
      off = -L_ / 2 + 0.6 + j * 1.2
      box(f"fort_cren_{k}_{j}", (cx_ + off * math.cos(yaw), cy_ + off * math.sin(yaw), RIM + H_ + 0.45),
          (0.35, 1.5, 0.45), MAT_FORT, yaw)
    if k % 2 == 0:
      TH = H_ + rng.uniform(4, 8)
      box(f"fort_tower_{k}", (cx_ + L_ / 2 * math.cos(yaw), cy_ + L_ / 2 * math.sin(yaw), RIM + TH / 2),
          (2.4, 2.4, TH / 2), MAT_FORT, yaw)


def build_palace_fort():
  """A hill fort: rocky mound, battered curtain walls, round bastions, a many-windowed palace on top."""
  az = math.radians(PIT.get("fort_azimuth", 150))
  D = PIT.get("fort_distance", 75.0)
  u = np.array([-math.sin(az), math.cos(az), 0.0])   # along the front
  v = np.array([math.cos(az), math.sin(az), 0.0])    # away from the pit
  C = np.array([CX, CY, RIM]) + D * v
  yaw_front = math.atan2(u[1], u[0])

  def W(x, y, z):
    return C + x * u + y * v + np.array([0, 0, z])

  MAT_F = stone_box_material("fort_sandstone", scale=0.06, tint=(1.30, 1.0, 0.78), value=0.95, bump=0.35, flat=0.5)
  MAT_ROCK = stone_box_material("fort_rock", scale=0.05, tint=(1.15, 0.92, 0.74), value=0.62, bump=1.0)
  MAT_WIN = principled("fort_window", (0.018, 0.014, 0.012), rough=0.6)
  MAT_BAL = stone_box_material("fort_balcony", scale=0.3, tint=(1.32, 1.08, 0.88), value=1.05, flat=0.6)
  rng = np.random.default_rng(11)

  # rocky mound the fort stands on
  bm = bmesh.new()
  bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0)
  for vt in bm.verts:
    x, y, z = vt.co
    p = W(x * 62.0, 14.0 + y * 24.0, -4.0 + z * 11.0)
    vt.co = Vector(p.tolist())
  me = bpy.data.meshes.new("fort_hill")
  bm.to_mesh(me)
  bm.free()
  hill = new_obj("fort_hill", me, MAT_ROCK)
  for pl in me.polygons:
    pl.use_smooth = True
  tex = bpy.data.textures.new("hill_disp", type="CLOUDS")
  tex.noise_scale = 6.0
  md = hill.modifiers.new("disp", "DISPLACE")
  md.texture = tex
  md.strength = 3.0
  md.texture_coords = "GLOBAL"

  def prism(name, x0, x1, z0, z1, yb, yt, depth, mat):
    """Battered wall: front leans back from yb (bottom) to yt (top)."""
    P = [W(x0, yb, z0), W(x1, yb, z0), W(x1, yt, z1), W(x0, yt, z1),
         W(x0, yb + depth, z0), W(x1, yb + depth, z0), W(x1, yt + depth * 0.6, z1), W(x0, yt + depth * 0.6, z1)]
    F = [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]
    return mesh_obj(name, P, F, mat)

  def merlons(prefix, x0, x1, y, z, step=1.7):
    n = int((x1 - x0) / step)
    for j in range(n):
      x = x0 + (j + 0.5) * step
      box(f"{prefix}_{j}", W(x, y + 0.4, z + 0.55).tolist(), (0.45, 0.45, 0.55), MAT_F, yaw_front)

  def window_grid(prefix, x0, x1, z0, z1, y, colw=2.3, rowh=3.1, w=1.0, h=1.7, balconies=True):
    verts, faces = [], []
    cols = int((x1 - x0) / colw)
    rows = int((z1 - z0) / rowh)
    for r in range(rows):
      for c in range(cols):
        xc = x0 + (c + 0.5) * (x1 - x0) / cols
        zc = z0 + (r + 0.5) * (z1 - z0) / rows
        if rng.random() < 0.08:
          continue
        k = len(verts)
        for dx, dz in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
          verts.append(W(xc + dx, y - 0.06, zc + dz))
        faces.append((k, k + 1, k + 2, k + 3))
        if balconies and r % 2 == 1 and c % 3 == 1:
          box(f"{prefix}_bal_{r}_{c}", W(xc, y - 0.55, zc - h / 2 - 0.35).tolist(), (w * 0.95, 0.55, 0.35), MAT_BAL, yaw_front)
          box(f"{prefix}_roof_{r}_{c}", W(xc, y - 0.45, zc + h / 2 + 0.25).tolist(), (w * 0.85, 0.45, 0.12), MAT_BAL, yaw_front)
    if faces:
      mesh_obj(f"{prefix}_windows", verts, faces, MAT_WIN)

  # curtain walls between bastions
  bast_x = [-46.0, -17.0, 13.0, 44.0]
  for k in range(len(bast_x) - 1):
    x0, x1 = bast_x[k] + 5.0, bast_x[k + 1] - 5.0
    top = 19.0 + rng.uniform(-2, 2)
    prism(f"fort_curtain_{k}", x0, x1, 1.5, top, 0.0, 2.6, 7.0, MAT_F)
    merlons(f"fort_curtain_merlon_{k}", x0, x1, 2.6, top)
    window_grid(f"fort_curtain_{k}", x0 + 2, x1 - 2, top - 4.5, top - 1.5, 2.45, colw=3.2, rowh=3.0,
                w=0.5, h=1.0, balconies=False)
  # round, battered bastions
  for k, bx in enumerate(bast_x):
    h = 22.0 + rng.uniform(-2, 3)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=7.5, radius2=6.0, depth=h)
    for vt in bm.verts:
      x, y, z = vt.co
      vt.co = Vector(W(bx + x, 1.5 + y, 1.0 + h / 2 + z).tolist())
    me = bpy.data.meshes.new(f"fort_bastion_{k}")
    bm.to_mesh(me)
    bm.free()
    ob = new_obj(f"fort_bastion_{k}", me, MAT_F)
    for pl in me.polygons:
      pl.use_smooth = True
    for j in range(28):
      a = 2 * math.pi * j / 28
      if math.sin(a) > 0.55:
        continue  # back side, unseen
      p = W(bx + 6.0 * math.cos(a), 1.5 + 6.0 * math.sin(a), 1.0 + h + 0.55)
      box(f"fort_bastion_{k}_m{j}", p.tolist(), (0.45, 0.4, 0.55), MAT_F, yaw_front + a + math.pi / 2)
  # palace blocks on top, with rows of windows and balconies
  palace = [(-24.0, 6.0, 18.0, 40.0, 9.0), (6.0, 20.0, 18.0, 33.0, 11.0), (-15.0, -2.0, 40.0, 46.0, 12.0),
            (20.0, 30.0, 18.0, 27.0, 12.5)]
  for k, (x0, x1, z0, z1, yf) in enumerate(palace):
    box(f"fort_palace_{k}", W((x0 + x1) / 2, yf + 5.0, (z0 + z1) / 2).tolist(), ((x1 - x0) / 2, 5.0, (z1 - z0) / 2),
        MAT_F, yaw_front)
    window_grid(f"fort_palace_{k}", x0 + 1.0, x1 - 1.0, z0 + 1.5, z1 - 1.0, yf)
    merlons(f"fort_palace_merlon_{k}", x0, x1, yf, z1, step=1.4)
  # ground dressing: rocks and a few dry bushes between the pit and the fort
  MAT_BUSH = principled("bush", (0.045, 0.06, 0.022), rough=0.9)
  for k in range(40):
    a = math.radians(rng.uniform(70, 230))
    r = R + rng.uniform(2.5, 30.0)
    p = np.array([CX + r * math.cos(a), CY + r * math.sin(a), RIM])
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    sc = rng.uniform(0.15, 0.6) * (1 + r / 40)
    for vt in bm.verts:
      x, y, z = vt.co
      j = 1 + rng.uniform(-0.25, 0.25)
      vt.co = Vector((p[0] + x * sc * 1.3 * j, p[1] + y * sc * j, p[2] + max(z, -0.3) * sc * 0.7))
    me = bpy.data.meshes.new(f"rock_{k}")
    bm.to_mesh(me)
    bm.free()
    new_obj(f"rock_{k}", me, MAT_ROCK)
  for k in range(4):
    a = math.radians(rng.uniform(120, 190))
    r = R + rng.uniform(12.0, 40.0)
    p = np.array([CX + r * math.cos(a), CY + r * math.sin(a), RIM])
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    sc = rng.uniform(0.7, 1.5)
    for vt in bm.verts:
      x, y, z = vt.co
      n = 1 + 0.25 * math.sin(7 * x + 3 * y) * math.cos(5 * z)
      vt.co = Vector((p[0] + x * sc * n, p[1] + y * sc * n, p[2] + (z + 0.6) * sc * 0.8 * n))
    me = bpy.data.meshes.new(f"bush_{k}")
    bm.to_mesh(me)
    bm.free()
    ob = new_obj(f"bush_{k}", me, MAT_BUSH)
    for pl in me.polygons:
      pl.use_smooth = True


if PIT.get("fort_style", "blocks") == "palace":
  build_palace_fort()
elif PIT.get("fort_style", "blocks") == "blocks":
  build_blocks_fort()  # "none": a realism module builds the background instead

# ------------------------------------------------------------------ sky, sun, volume
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
WN, WL = world.node_tree.nodes, world.node_tree.links
bg = WN["Background"]
sky = WN.new("ShaderNodeTexSky")
sky.sky_type = "NISHITA"
sun_el = math.radians(PIT.get("sun_elevation", 62))
sun_rot = math.radians(PIT.get("sun_azimuth", 200))
sky.sun_elevation = sun_el
sky.sun_rotation = sun_rot
sky.altitude = 400
sky.air_density = 1.0
sky.dust_density = PIT.get("dust", 2.5)
WL.new(sky.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = PIT.get("sky_strength", 0.22)

sun_data = bpy.data.lights.new("sun", "SUN")
sun_data.energy = PIT.get("sun_energy", 5.0)
sun_data.angle = math.radians(0.6)
sun_data.color = (1.0, 0.93, 0.82)
sun = new_obj("sun", sun_data)
# Blender sky: sun_rotation is measured from +Y? Align the lamp with the sky's sun direction.
d = Vector((math.sin(sun_rot) * math.cos(sun_el), math.cos(sun_rot) * math.cos(sun_el), math.sin(sun_el)))
sun.rotation_euler = d.to_track_quat("Z", "Y").to_euler()

if PIT.get("volume", True):
  bm = bmesh.new()
  bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=R * 0.98, radius2=R * 0.98, depth=RIM - BOT - 0.05)
  me = bpy.data.meshes.new("shaft_volume")
  bm.to_mesh(me)
  bm.free()
  vol = new_obj("shaft_volume", me)
  vol.location = (CX, CY, (RIM + BOT) / 2 - 0.025)
  vm = bpy.data.materials.new("haze")
  vm.use_nodes = True
  vm.node_tree.nodes.remove(vm.node_tree.nodes["Principled BSDF"])
  pv = vm.node_tree.nodes.new("ShaderNodeVolumePrincipled")
  pv.inputs["Density"].default_value = PIT.get("haze", 0.035) * (0.3 if A["engine"] == "cycles" else 1.0)
  pv.inputs["Anisotropy"].default_value = 0.55
  pv.inputs["Color"].default_value = (0.95, 0.88, 0.76, 1)
  vm.node_tree.links.new(pv.outputs["Volume"], vm.node_tree.nodes["Material Output"].inputs["Volume"])
  vol.data.materials.append(vm)

# ------------------------------------------------------------------ robot
geoms = META["geoms"]
POS, QUAT = ANIM["pos"], ANIM["quat"]
nT = POS.shape[0]
robot_objs = []
mesh_cache = {}
for k, g in enumerate(geoms):
  mname = g["mesh"]
  if mname not in mesh_cache:
    vs, fs = [], []
    for line in open(EXP / "meshes" / f"{mname}.obj"):
      if line.startswith("v "):
        vs.append([float(x) for x in line.split()[1:4]])
      elif line.startswith("f "):
        fs.append([int(x) - 1 for x in line.split()[1:4]])
    me = bpy.data.meshes.new(mname)
    me.from_pydata(vs, [], fs)
    me.validate()
    for p in me.polygons:
      p.use_smooth = True
    mesh_cache[mname] = me
  ob = new_obj(f"g1_{k}_{mname}", mesh_cache[mname], MAT_DARK if g["material"] == "dark" else MAT_SHELL)
  ob.rotation_mode = "QUATERNION"
  robot_objs.append(ob)
# smooth by angle (keeps hard panel edges)
for me in mesh_cache.values():
  me.set_sharp_from_angle(angle=math.radians(40)) if hasattr(me, "set_sharp_from_angle") else None

frames_sim = T2F(np.arange(nT) / SIM_FPS)


def fcurves_of(ob):
  ad = ob.animation_data
  act = ad.action
  try:
    cb = act.layers[0].strips[0].channelbag(ad.action_slot)
    if cb is not None:
      return cb.fcurves
  except (AttributeError, IndexError):
    pass
  return act.fcurves


def key_channels(ob, fr, chans, interp="LINEAR"):
  """chans: list of (data_path, index, values). Creates action+slot via keyframe_insert, then bulk-fills."""
  paths = sorted({c[0] for c in chans})
  for pth in paths:
    ob.keyframe_insert(pth, frame=float(fr[0]))
  fcs = {(fc.data_path, fc.array_index): fc for fc in fcurves_of(ob)}
  code = {"LINEAR": 1, "CONSTANT": 0, "BEZIER": 2}[interp]
  for path, idx, vals in chans:
    fc = fcs[(path, idx)]
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(fr))
    co = np.empty(2 * len(fr), np.float32)
    co[0::2] = fr
    co[1::2] = vals
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.full(len(fr), code, np.int32))
    fc.update()


def key_object(ob, fr, loc=None, quat=None):
  chans = []
  if loc is not None:
    chans += [("location", i, loc[:, i]) for i in range(3)]
  if quat is not None:
    chans += [("rotation_quaternion", i, quat[:, i]) for i in range(4)]
  key_channels(ob, fr, chans)


for k, ob in enumerate(robot_objs):
  q = QUAT[:, k].copy()
  # keep quaternion signs continuous for clean interpolation
  for i in range(1, nT):
    if np.dot(q[i], q[i - 1]) < 0:
      q[i] = -q[i]
  key_object(ob, frames_sim, loc=POS[:, k], quat=q)

# torso tracker (for camera aim / focus)
torso_k = next(k for k, g in enumerate(geoms) if g["mesh"] == "torso_link")
torso_track = bpy.data.objects.new("torso_track", None)
scene.collection.objects.link(torso_track)
key_object(torso_track, frames_sim, loc=POS[:, torso_k])

# ------------------------------------------------------------------ bats (render-only swarm)
BATS = SH.get("bats")
if BATS:
  rng = np.random.default_rng(7)
  nb = BATS.get("n", 60)
  cracks = [np.array(c, float) for c in (BATS["cracks"] if "cracks" in BATS else [BATS["crack"]])]
  t_start = BATS["t0"]
  body_me = bpy.data.meshes.new("bat_body")
  bm = bmesh.new()
  bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=0.03)
  for v in bm.verts:
    v.co.x *= 1.8
  bm.to_mesh(body_me)
  bm.free()
  wing_me = bpy.data.meshes.new("bat_wing")
  wv = [(0, 0, 0), (0.04, 0.06, 0), (0.0, 0.15, 0.0), (-0.05, 0.20, 0), (-0.04, 0.13, 0), (-0.06, 0.08, 0), (-0.04, 0.03, 0)]
  wing_me.from_pydata(wv, [], [(0, 1, 2), (0, 2, 4), (2, 3, 4), (0, 4, 5), (0, 5, 6)])
  dt = 1.0 / 60.0
  for b in range(nb):
    t0 = t_start + rng.uniform(0, BATS.get("spread", 0.7))
    dur = rng.uniform(2.0, 3.2)
    ts = np.arange(t0, t0 + dur, dt)
    # burst outward from a crack, then spiral up the shaft toward the opening
    crack = cracks[b % len(cracks)]
    p = crack + rng.normal(0, 0.06, 3)
    out = np.array([CX, CY, crack[2]]) - crack
    out[2] = 0
    out /= np.linalg.norm(out) + 1e-9
    v = out * rng.uniform(2.0, 3.5) + np.array([rng.normal(0, 1.2), rng.normal(0, 1.2), rng.uniform(1.0, 2.5)])
    omega = rng.choice([-1, 1]) * rng.uniform(1.2, 2.2)
    path = []
    for t in ts:
      rel = p - np.array([CX, CY, p[2]])
      tang = np.array([-rel[1], rel[0], 0.0])
      tang /= np.linalg.norm(tang) + 1e-9
      r_now = np.linalg.norm(rel[:2])
      inward = -rel / (r_now + 1e-9) * max(0.0, r_now - (R - 0.9)) * 3.0
      acc = (tang * omega * 2.0 + inward + np.array([0, 0, 3.2]) + rng.normal(0, 3.0, 3) - 0.6 * v)
      v = v + acc * dt
      p = p + v * dt
      path.append(p.copy())
    path = np.array(path)
    vel = np.gradient(path, dt, axis=0)
    fr = T2F(ts)
    body = new_obj(f"bat_{b}", body_me, MAT_BAT)
    body.rotation_mode = "QUATERNION"
    quats = []
    for vv in vel:
      fwd = Vector(vv).normalized() if np.linalg.norm(vv) > 1e-6 else Vector((1, 0, 0))
      quats.append(np.array(fwd.to_track_quat("X", "Z")))
    quats = np.array(quats)
    key_object(body, fr, loc=path, quat=quats)
    # hidden before take-off / after it leaves the shaft
    body.hide_render = True
    body.keyframe_insert("hide_render", frame=0)
    body.hide_render = False
    body.keyframe_insert("hide_render", frame=float(fr[0]))
    body.hide_render = True
    body.keyframe_insert("hide_render", frame=float(fr[-1]) + 1)
    flap_hz = rng.uniform(9, 13)
    for side in (1, -1):
      w = new_obj(f"bat_{b}_w{side}", wing_me, MAT_BAT)
      w.parent = body
      w.scale = (1, side, 1)
      w.rotation_mode = "XYZ"
      key_channels(w, fr, [("rotation_euler", 0, side * 0.9 * np.sin(2 * np.pi * flap_hz * (ts - t0)))])
      w.hide_render = True
      w.keyframe_insert("hide_render", frame=0)
      w.hide_render = False
      w.keyframe_insert("hide_render", frame=float(fr[0]))
      w.hide_render = True
      w.keyframe_insert("hide_render", frame=float(fr[-1]) + 1)

# ------------------------------------------------------------------ cameras and shots
shots = SH["shots"]
f_end = float(T2F(T_SIM_END))
cam = None
for si, s_ in enumerate(shots):
  f0 = int(math.ceil(float(T2F(s_["t0"]))))
  f1 = int(math.floor(float(T2F(min(s_["t1"], T_SIM_END)))))
  if f1 < f0:
    continue
  cd = bpy.data.cameras.new(f"cam_{si}")
  cd.lens = s_.get("lens", 32)
  cd.sensor_width = 36
  cd.dof.use_dof = True
  cd.dof.focus_object = torso_track
  cd.dof.aperture_fstop = s_.get("fstop", 2.8)
  cam = new_obj(f"cam_{si}", cd)
  aim = bpy.data.objects.new(f"aim_{si}", None)
  scene.collection.objects.link(aim)
  con = cam.constraints.new("TRACK_TO")
  con.target = aim
  con.track_axis = "TRACK_NEGATIVE_Z"
  con.up_axis = "UP_Y"
  cf = np.arange(f0 - 2, f1 + 3, dtype=np.float64)
  cpos, apos = [], []
  t_lo, t_hi = s_["t0"], min(s_["t1"], T_SIM_END)
  for fr in cf:
    t = float(np.clip(F2T(fr), t_lo, t_hi))
    u = float(np.clip((t - t_lo) / max(t_hi - t_lo, 1e-6), 0, 1))
    u = u * u * (3 - 2 * u)
    p0, p1 = np.array(s_["pos"], float), np.array(s_.get("pos_end", s_["pos"]), float)
    cpos.append((1 - u) * p0 + u * p1)
    i = min(int(round(min(t, T_ANIM_END) * SIM_FPS)), nT - 1)
    wgt = s_.get("follow", 0.5)
    apos.append((1 - wgt) * np.array(s_["at"], float) + wgt * POS[i, torso_k])
  cpos, apos = np.array(cpos), np.array(apos)
  key_channels(cam, cf, [("location", i, cpos[:, i]) for i in range(3)])
  key_channels(aim, cf, [("location", i, apos[:, i]) for i in range(3)])
  mk = scene.timeline_markers.new(f"shot_{si}", frame=f0 if si > 0 else 0)
  mk.camera = cam
  if scene.camera is None:
    scene.camera = cam

# ------------------------------------------------------------------ per-shot sun (films relight each setup)
def sun_state(over):
  el = math.radians(over.get("elevation", PIT.get("sun_elevation", 62)))
  az = math.radians(over.get("azimuth", PIT.get("sun_azimuth", 200)))
  return el, az, over.get("energy", PIT.get("sun_energy", 5.0)), over.get("sky_strength", PIT.get("sky_strength", 0.22))


if any("sun" in s_ for s_ in shots):
  for si, s_ in enumerate(shots):
    f0 = 0 if si == 0 else int(math.ceil(float(T2F(s_["t0"]))))
    el, az, en, ss = sun_state(s_.get("sun", {}))
    dvec = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = dvec.to_track_quat("Z", "Y").to_euler()
    sun.keyframe_insert("rotation_euler", frame=f0)
    sun_data.energy = en
    sun_data.keyframe_insert("energy", frame=f0)
    sky.sun_elevation, sky.sun_rotation = el, az
    sky.keyframe_insert("sun_elevation", frame=f0)
    sky.keyframe_insert("sun_rotation", frame=f0)
    bg.inputs["Strength"].default_value = ss
    bg.inputs["Strength"].keyframe_insert("default_value", frame=f0)
  for idb in (sun, sun_data, world):
    ad = getattr(idb, "animation_data", None)
    if ad and ad.action:
      for fc in fcurves_of(idb):
        for kp in fc.keyframe_points:
          kp.interpolation = "CONSTANT"

# ------------------------------------------------------------------ realism modules (blender/realism/<name>.py)
_hi = POS[:, :, 2] > RIM - 0.25
ROBOT_TOP_XY = POS[:, :, :2][_hi] if _hi.any() else np.zeros((0, 2))


def near_robot(x, y, margin=0.35):
  """True if (x, y) is within `margin` m of any robot part that is ever at or above the rim."""
  if len(ROBOT_TOP_XY) == 0:
    return False
  d2 = (ROBOT_TOP_XY[:, 0] - x) ** 2 + (ROBOT_TOP_XY[:, 1] - y) ** 2
  return bool(d2.min() < margin * margin)


_end = POS[-1, torso_k]
EXIT_AZ = PIT.get("exit_azimuth_deg", math.degrees(math.atan2(_end[1] - CY, _end[0] - CX)))  # override for fall shots
CTX = dict(bpy=bpy, bmesh=bmesh, np=np, math=math, Vector=Vector, Euler=Euler, Matrix=Matrix, scene=scene,
           ROOT=ROOT, A=A, SH=SH, PIT=PIT, CX=CX, CY=CY, R=R, RIM=RIM, BOT=BOT, SET=SET, task=META.get("task", "hero"),
           POS=POS, QUAT=QUAT, geoms=geoms, nT=nT, torso_k=torso_k, T2F=T2F, F2T=F2T, SIM_FPS=SIM_FPS, FPS=FPS,
           T_ANIM_END=T_ANIM_END, T_SIM_END=T_SIM_END, f_end=f_end, shots=shots, new_obj=new_obj, box=box,
           mesh_obj=mesh_obj, principled=principled, stone_material=stone_material,
           stone_box_material=stone_box_material, key_channels=key_channels, fcurves_of=fcurves_of,
           MAT_STONE=MAT_STONE, MAT_BLOCK=MAT_BLOCK, MAT_SAND=MAT_SAND, MAT_FLOOR=MAT_FLOOR, MAT_SHELL=MAT_SHELL,
           MAT_DARK=MAT_DARK, MAT_BAT=MAT_BAT, sun=sun, sun_data=sun_data, sky=sky, bg=bg, world=world,
           robot_objs=robot_objs, torso_track=torso_track, near_robot=near_robot, robot_top_xy=ROBOT_TOP_XY,
           exit_azimuth_deg=EXIT_AZ)
MODULES = []
for _name in PIT.get("modules", []):
  import importlib.util as _ilu
  _spec = _ilu.spec_from_file_location(f"realism_{_name}", str(ROOT / "blender" / "realism" / f"{_name}.py"))
  _mod = _ilu.module_from_spec(_spec)
  _spec.loader.exec_module(_mod)
  print(f"[scene] module {_name}: build")
  _mod.build(CTX)
  MODULES.append(_mod)

# ------------------------------------------------------------------ render settings
w, h = (int(x) for x in A["res"].split("x"))
scene.render.resolution_x, scene.render.resolution_y = w, h
scene.render.resolution_percentage = 100
scene.frame_start = 0
scene.frame_end = int(f_end)
if A["frames"]:
  a0, a1 = (int(x) for x in A["frames"].split(":"))
  scene.frame_start, scene.frame_end = a0, a1
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.45
scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = PIT.get("exposure", 0.0)
try:
  scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
  pass
if A["engine"] == "cycles":
  scene.render.engine = "CYCLES"
  prefs = bpy.context.preferences.addons["cycles"].preferences
  for dev_type in ("OPTIX", "CUDA"):
    try:
      prefs.compute_device_type = dev_type
      prefs.get_devices()
      if any(d.type == dev_type for d in prefs.devices):
        break
    except TypeError:
      continue
  for d in prefs.devices:
    d.use = d.type in ("OPTIX", "CUDA")
  scene.cycles.device = "GPU"
  scene.cycles.samples = int(A["samples"])
  scene.cycles.use_denoising = True
  scene.cycles.volume_step_rate = 4.0
  scene.cycles.max_bounces = 6
else:
  eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
  scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in eng else "BLENDER_EEVEE"
  ee = scene.eevee
  for attr, val in (("taa_render_samples", int(A["samples"])), ("use_shadows", True),
                    ("use_volumetric_shadows", True), ("volumetric_tile_size", "4"),
                    ("volumetric_samples", 64), ("use_raytracing", True), ("use_gtao", True)):
    try:
      setattr(ee, attr, val)
    except (AttributeError, TypeError):
      pass
out_dir = ROOT / A["out"]
out_dir.mkdir(parents=True, exist_ok=True)
scene.render.filepath = str(out_dir / "f_")
scene.render.image_settings.file_format = "PNG"
for _mod in MODULES:
  if hasattr(_mod, "post"):
    _mod.post(CTX)
if A["save"]:
  bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / A["save"]))
print(f"[scene] frames {scene.frame_start}-{scene.frame_end} at {FPS} fps, engine {scene.render.engine}")
if A["debug_frame"]:
  scene.frame_set(int(A["debug_frame"]))
  dg = bpy.context.evaluated_depsgraph_get()
  cm = scene.camera.evaluated_get(dg).matrix_world
  print("[debug] t_sim", float(F2T(int(A["debug_frame"]))), "cam", scene.camera.name,
        tuple(round(x, 3) for x in cm.translation),
        "torso", tuple(round(x, 3) for x in torso_track.matrix_world.translation))
if A["frame_list"]:
  for _f in [int(x) for x in A["frame_list"].split(",") if x.strip()]:
    scene.frame_set(_f)
    scene.render.filepath = str(out_dir / f"f_{_f:04d}.png")
    bpy.ops.render.render(write_still=True)
    print(f"[scene] wrote frame {_f}")
elif A["render"] == "1":
  bpy.ops.render.render(animation=True)
print("[scene] done")
