"""ground: dry desert terrain around the pit (replaces build_scene's flat sand ring; set pit.ground_style='none').

What it builds (every datablock name starts with 'ground_'):
  ground_terrain   one radial mesh (768 segments x 289 rings) from just inside the pit wall out to r_out (8 km, so no
                   edge is ever seen). Exactly flat at RIM within `flat_ring` of the pit edge, within `robot_margin` of
                   any robot part that is ever above the rim and inside the keep-clear boxes (hero: the walk-out area);
                   gentle undulation beyond, a broad rise toward the fort (fort_azimuth), low hazy hills far away.
                   Per-vertex masks (tone / grass / meadow / gravel / cracks / dust) drive both the soil shader and the
                   scatter, so the patches agree.
  ground_soil      procedural soil: compacted ochre earth with colour variation from 30 m down to cm crumbs, three
                   gravel layers, sand grain and crust relief, hairline dried-mud cracks in a few patches, golden straw
                   litter under the grass, pale wind-blown dust; aerial perspective blends far land into the world's
                   horizon sky (camera and glossy rays only), so the horizon has no edge.
  ground_scatter_* geometry-node instancing of point clouds (sources live in unlinked collections ground_var_*):
                   pebbles, soil clods, flat-lying dead grass, stones, flat sandstone slabs, rocks, boulders (fractured
                   sandstone shapes), dry bunch-grass tufts, short dry-meadow turf, stubble. Every instance sits on the
                   terrain (ray-cast), partly buried; none near the robot, in the keep-clear boxes, on the flat ring
                   (small flat items may come to `small_ring`), in the fort footprint, or (if tall) near a low camera
                   or across its line of sight to the robot; grass never grows through a stone.

post() (runs after every module's build):
  * fits the terrain's inner edge `lip` (3 mm) inside the actual wall top at every angle, whatever built the shaft
    or parapet: no gap at the rim and no visible overhang from below;
  * declutters: drops scatter points under or inside other modules' meshes (parapet, berm, rope, bucket, fort hill);
  * prints a self-check (flatness of the flat zone, robot clearance, keep-clear box, flat ring);
  * makes the haze colour follow the world sky (drivers, so per-shot suns work).

Integration:
  * ctx['ground_z'](x, y) -> terrain z (numpy-vectorised) for modules that run after this one.
  * With the 'fort' module enabled the defaults adapt: rise 1.2 m (its hill makes the slope), fog_dist = its haze_dist.
  * Stones and slabs are tagged soft ('ground_var_stone_pebble_*') so the vegetation module may cover them with
    plants; rocks and boulders stay solid obstacles for it.
  * Hides build_scene's flat 'ground' ring and the palace fort's placeholder 'rock_<k>' if they were built.

Colour calibration: the set is lit very brightly (sun lamp 4.5 plus the Nishita sky's own sun disc, exposure -0.7,
AgX): an 18% grey renders at sRGB ~234 and a 5% albedo at ~205. The palettes below are scene albedos for that
lighting in Cycles (sunlit soil renders near the movie's sRGB ~(210,186,155)). If the lighting changes (or in EEVEE,
which renders this set much darker), scale them all with ground.value.

Settings: SH['pit']['ground'] = {...}; see DEF.
"""

import math
import re
import time

import numpy as np

DEF = dict(
  seed=5,
  r_out=8000.0,          # terrain radius (m)
  n_seg=768,             # angular segments (a multiple of the shaft's 256)
  overlap=0.035,         # how far the terrain reaches inside the pit wall before post() fits the rim
  lip=0.003,             # post(): the terrain's inner edge ends this far inside the actual wall top (covers the seam;
                         # its shaded underside shows from below as a dark line if made much larger)
  flat_ring=1.2,         # exactly flat at RIM within this distance of the pit edge
  robot_margin=0.6,      # ... and within this distance of any robot part above the rim
  blend=2.5,             # width of the flat -> undulating transition (m)
  und_amp=0.22, und_len=9.0,        # undulation (m)
  dip_floor=-0.55,                  # undulation never goes below this (soft floor, m relative to RIM)
  roll_amp=0.5, roll_len=34.0,      # long rolls
  micro_amp=0.035, micro_len=1.4,   # small bumps
  rise=None,             # rise toward the fort (m); None: 3.0, or 1.2 when the 'fort' module builds its own hill
  rise_start=9.0, rise_end=None, rise_width=60.0,  # rise_end None: fort distance - 12
  hills=55.0, hills_start=260.0,    # far hazy hills
  value=1.0,                        # multiplies every albedo of this module (see the calibration note above)
  sat=1.0,                          # soil saturation
  fog_dist=None,                    # aerial perspective e-folding distance (m); None: 2600, or the fort module's
                                    # haze_dist (650) when it is enabled, so both grounds haze alike
  fog_horizon_z=0.035,              # sky direction used for the haze colour (z of the unit vector)
  scatter=1.0,                      # multiplies every scatter count
  n_pebbles=30000, n_clods=16000, n_litter=9000, n_stones=2600, n_slabs=280, n_rocks=46, n_boulders=9,
  n_tufts=22000, n_turf=26000, n_stubble=12000,
  grass=1.0,                        # grass coverage multiplier (lower it if the vegetation module adds grass)
  grass_height=1.0,                 # grass height multiplier
  small_ring=0.62,                  # small flat items (pebbles, clods, litter) may come this close to the pit edge
  keep_clear=None,                  # [[x0, y0, x1, y1], ...] no objects at all; None: hero walk-out area
  cam_clear=1.4,                    # no tall objects within this radius of a low camera
  cam_corridor=0.55,                # ... nor within this half-width of its line of sight to the robot
  fort_clear=22.0,                  # keep scatter this far in front of the fort front line (fort module's ground)
  hide_old_ring=True,               # hide build_scene's flat 'ground' ring if it was built anyway
  hide_old_rocks=True,              # hide build_scene's placeholder 'rock_<k>' (they sit at RIM, would float/sink)
)

S = {}  # state shared by build() and post()


# ------------------------------------------------------------------ numeric helpers
def _smooth(t):
  t = np.clip(t, 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


class _Perlin:
  """Seeded 2D gradient noise (numpy, vectorised) with rotated-octave fBm, roughly in [-1, 1]."""

  def __init__(self, seed):
    rng = np.random.default_rng(seed)
    p = rng.permutation(256).astype(np.int64)
    self.p = np.concatenate([p, p])
    a = rng.uniform(0, 2 * np.pi, 256)
    self.gx, self.gy = np.cos(a), np.sin(a)
    self.off = rng.uniform(-500, 500, (16, 2))
    self.rot = rng.uniform(0, 2 * np.pi, 16)

  def noise(self, x, y):
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    ix, iy = x0.astype(np.int64) & 255, y0.astype(np.int64) & 255
    p, gx, gy = self.p, self.gx, self.gy

    def g(i, j, dx, dy):
      h = p[p[i] + j]
      return gx[h] * dx + gy[h] * dy

    n00 = g(ix, iy, fx, fy)
    n10 = g(ix + 1, iy, fx - 1, fy)
    n01 = g(ix, iy + 1, fx, fy - 1)
    n11 = g(ix + 1, iy + 1, fx - 1, fy - 1)
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = n00 + u * (n10 - n00)
    b = n01 + u * (n11 - n01)
    return a + v * (b - a)

  def fbm(self, x, y, octaves=4, lac=2.03, gain=0.5):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    tot, amp, norm, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
      c, s = math.cos(self.rot[o]), math.sin(self.rot[o])
      xx = (x * c - y * s) * f + self.off[o, 0]
      yy = (x * s + y * c) * f + self.off[o, 1]
      tot = tot + amp * self.noise(xx, yy)
      norm += amp
      amp *= gain
      f *= lac
    return tot / norm * 2.0


# ------------------------------------------------------------------ node helpers
def _sock(coll, name):
  for s in coll:
    if s.name == name and s.enabled:
      return s
  return coll[name]


class _NB:
  """Tiny node-tree builder; values may be numbers/tuples or sockets."""

  def __init__(self, tree, value=1.0):
    self.N, self.L = tree.nodes, tree.links
    self.v = value

  def node(self, typ, **props):
    n = self.N.new(typ)
    for k, v in props.items():
      setattr(n, k, v)
    return n

  def put(self, sock, val):
    if hasattr(val, "links") and hasattr(val, "node"):
      self.L.new(val, sock)
    elif val is not None:
      try:
        sock.default_value = val
      except (TypeError, ValueError):
        sock.default_value = tuple(val) + (1.0,)

  def set(self, node, **inputs):
    for k, v in inputs.items():
      self.put(_sock(node.inputs, k.replace("_", " ")), v)
    return node

  def col(self, c):
    """Albedo scaled by the module's value."""
    return tuple(min(1.0, x * self.v) for x in c)

  def math(self, op, a, b=None, c=None, clamp=False):
    n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
    self.put(n.inputs[0], a)
    if b is not None:
      self.put(n.inputs[1], b)
    if c is not None:
      self.put(n.inputs[2], c)
    return n.outputs[0]

  def vmath(self, op, a, b=None, scale=None):
    n = self.node("ShaderNodeVectorMath", operation=op)
    self.put(n.inputs[0], a)
    if b is not None:
      self.put(n.inputs[1], b)
    if scale is not None:
      self.put(_sock(n.inputs, "Scale"), scale)
    return _sock(n.outputs, "Vector")

  def maprange(self, v, a0, a1, b0=0.0, b1=1.0, interp="LINEAR", clamp=True):
    n = self.node("ShaderNodeMapRange", interpolation_type=interp, clamp=clamp)
    self.set(n, Value=v)
    self.put(_sock(n.inputs, "From Min"), a0)
    self.put(_sock(n.inputs, "From Max"), a1)
    self.put(_sock(n.inputs, "To Min"), b0)
    self.put(_sock(n.inputs, "To Max"), b1)
    return _sock(n.outputs, "Result")

  def mix(self, fac, a, b, blend="MIX"):
    n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_factor=True)
    self.put(_sock(n.inputs, "Factor"), fac)
    self.put(_sock(n.inputs, "A"), a)
    self.put(_sock(n.inputs, "B"), b)
    return _sock(n.outputs, "Result")

  def ramp(self, fac, stops, scaled=True):
    n = self.node("ShaderNodeValToRGB")
    els = n.color_ramp.elements
    while len(els) < len(stops):
      els.new(0.5)
    for e, (pos, c) in zip(els, stops):
      e.position = pos
      e.color = (self.col(c) if scaled else tuple(c)) + (1.0,)
    self.put(n.inputs["Fac"], fac)
    return n.outputs["Color"]

  def noise(self, vec, scale, detail=4.0, rough=0.5, dist=0.0, lac=2.0):
    n = self.node("ShaderNodeTexNoise", noise_type="FBM")
    self.set(n, Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist, Lacunarity=lac)
    return n

  def voronoi(self, vec, scale, feature="F1", rand=1.0):
    n = self.node("ShaderNodeTexVoronoi", feature=feature)
    self.set(n, Vector=vec, Scale=scale, Randomness=rand)
    return n

  def attr(self, name):
    return self.node("ShaderNodeAttribute", attribute_name=name, attribute_type="GEOMETRY").outputs["Fac"]

  def bump(self, height, strength, distance, normal=None):
    n = self.node("ShaderNodeBump")
    self.set(n, Strength=strength, Distance=distance, Height=height)
    if normal is not None:
      self.put(n.inputs["Normal"], normal)
    return n.outputs["Normal"]


# ------------------------------------------------------------------ palettes (scene albedo for the current lighting)
SOIL = [(0.0, (0.030, 0.017, 0.0072)), (0.38, (0.053, 0.034, 0.0140)),
        (0.72, (0.068, 0.047, 0.0195)), (1.0, (0.084, 0.062, 0.028))]
SOIL_LITTER = (0.060, 0.042, 0.0135)   # straw litter under grass
SOIL_DUST = (0.078, 0.060, 0.031)
CRACK = (0.010, 0.0075, 0.005)
GRAVEL = [(0.0, (0.014, 0.012, 0.010)), (0.3, (0.040, 0.019, 0.010)), (0.62, (0.055, 0.037, 0.019)),
          (0.9, (0.068, 0.054, 0.034)), (1.0, (0.076, 0.067, 0.052))]
ROCK = [(0.0, (0.016, 0.012, 0.009)), (0.3, (0.040, 0.019, 0.009)), (0.55, (0.052, 0.030, 0.014)),
        (0.8, (0.062, 0.043, 0.023)), (1.0, (0.072, 0.056, 0.035))]
PEBBLE = [(0.0, (0.014, 0.012, 0.010)), (0.25, (0.040, 0.020, 0.011)), (0.5, (0.056, 0.038, 0.020)),
          (0.78, (0.066, 0.052, 0.033)), (1.0, (0.076, 0.067, 0.053))]
CLOD = [(0.0, (0.030, 0.019, 0.010)), (0.5, (0.046, 0.031, 0.016)), (1.0, (0.062, 0.046, 0.027))]
ROCK_DUST = (0.056, 0.041, 0.022)
GRASS = [(0.0, (0.030, 0.020, 0.008)), (0.2, (0.056, 0.036, 0.0105)), (0.5, (0.072, 0.051, 0.0165)),
         (0.75, (0.084, 0.065, 0.029)), (0.9, (0.072, 0.061, 0.034)), (1.0, (0.040, 0.040, 0.017))]
GRASS_BASE = (0.016, 0.012, 0.007)
GRASS_TIP = (0.096, 0.080, 0.050)


# ------------------------------------------------------------------ build
def build(ctx):
  t_start = time.time()
  bpy = ctx["bpy"]
  PIT = ctx["PIT"]
  cfg = dict(DEF)
  cfg.update(PIT.get("ground", {}))
  S["cfg"] = cfg
  CX, CY, R, RIM = ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
  scene = ctx["scene"]
  seed = int(cfg["seed"])

  if cfg["hide_old_ring"]:
    old = bpy.data.objects.get("ground")
    if old is not None and old.type == "MESH":
      old.hide_render = old.hide_viewport = True
      print("[ground] hid build_scene's flat 'ground' ring (set pit.ground_style='none' to skip building it)")
  if cfg["hide_old_rocks"]:
    k = 0
    for ob in bpy.data.objects:
      if re.fullmatch(r"rock_\d+", ob.name) and ob.type == "MESH" and ob.data.materials and \
          ob.data.materials[0] is not None and ob.data.materials[0].name.startswith("fort_rock"):
        ob.hide_render = ob.hide_viewport = True
        k += 1
    if k:
      print("[ground] hid %d placeholder rocks of the palace fort (they sit at RIM)" % k)

  keep_clear = cfg["keep_clear"]
  if keep_clear is None:   # the hero's walk-out area (x 0.5..1.6, y -0.8..0.8) plus a margin
    keep_clear = [[0.3, -1.0, 1.9, 1.0]] if ctx["task"] == "hero" else []
  S["keep_clear"] = keep_clear

  # ---------------------------------------------------------------- fields
  nz = [_Perlin(seed * 101 + k) for k in range(14)]
  fort_az = math.radians(PIT.get("fort_azimuth", 150.0))
  fort_mod = "fort" in PIT.get("modules", [])
  # the fort module has its own distance (default 78 m) and ignores pit.fort_distance
  fort_D = float((PIT.get("fort", {}) or {}).get("distance", 78.0) if fort_mod else PIT.get("fort_distance", 75.0))
  if cfg["rise"] is None:
    cfg["rise"] = 1.2 if fort_mod else 3.0
  if cfg["fog_dist"] is None:
    cfg["fog_dist"] = float((PIT.get("fort", {}) or {}).get("haze_dist", 650.0)) if fort_mod else 2600.0
    if cfg["fog_dist"] <= 0:
      cfg["fog_dist"] = 2600.0
  fv = np.array([math.cos(fort_az), math.sin(fort_az)])
  fu = np.array([-math.sin(fort_az), math.cos(fort_az)])
  rise_end = cfg["rise_end"] if cfg["rise_end"] else max(cfg["rise_start"] + 10.0, fort_D - 12.0)
  S.update(fv=fv, fu=fu, fort_D=fort_D)

  # distance to the robot (every part that is ever at or above the rim)
  rxy = np.asarray(ctx["robot_top_xy"], float).reshape(-1, 2)
  kd = None
  if len(rxy):
    from mathutils.kdtree import KDTree
    q = np.unique(np.round(rxy / 0.02).astype(np.int64), axis=0) * 0.02
    kd = KDTree(len(q))
    for i, (a, b) in enumerate(q):
      kd.insert((float(a), float(b), 0.0), i)
    kd.balance()
    r_lo, r_hi = q.min(0), q.max(0)

  def robot_dist(x, y, reach=6.0):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = np.full(x.size, 1e9)
    if kd is None:
      return out.reshape(x.shape)
    xr, yr = x.ravel(), y.ravel()
    sel = np.nonzero((xr > r_lo[0] - reach) & (xr < r_hi[0] + reach) & (yr > r_lo[1] - reach) & (yr < r_hi[1] + reach))[0]
    for i in sel:
      out[i] = kd.find((float(xr[i]), float(yr[i]), 0.0))[2]
    return out.reshape(x.shape)

  def flat_weight(x, y, d_edge):
    b = _smooth((d_edge - cfg["flat_ring"]) / cfg["blend"])
    for x0, y0, x1, y1 in keep_clear:   # exactly flat inside the keep-clear boxes too
      dbx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
      dby = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
      b = b * _smooth(np.hypot(dbx, dby) / cfg["blend"])
    need = b > 0
    if kd is not None and need.any():
      rd = np.full(np.shape(x), 1e9)
      rd[need] = robot_dist(np.asarray(x)[need], np.asarray(y)[need])
      b = b * _smooth((rd - cfg["robot_margin"]) / cfg["blend"])
    return b

  def height(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx, dy = x - CX, y - CY
    r = np.hypot(dx, dy)
    d_edge = r - R
    b = flat_weight(x, y, d_edge)
    grow = 0.45 + 0.55 * _smooth((d_edge - 3.0) / 25.0)
    und = (cfg["und_amp"] * nz[0].fbm(x / cfg["und_len"], y / cfg["und_len"], 4)
           + cfg["roll_amp"] * nz[1].fbm(x / cfg["roll_len"], y / cfg["roll_len"], 3)
           + cfg["micro_amp"] * nz[2].fbm(x / cfg["micro_len"], y / cfg["micro_len"], 3))
    # soft floor for dips (other modules bury aprons a little below RIM, e.g. the fort hill at -0.8 m)
    lo, k_ = cfg["dip_floor"], 0.15
    und = np.where(und < lo + k_, lo + k_ - k_ * np.tanh((lo + k_ - und) / k_), und)
    s = dx * fv[0] + dy * fv[1]
    t = dx * fu[0] + dy * fu[1]
    rise = (cfg["rise"] * _smooth((s - cfg["rise_start"]) / (rise_end - cfg["rise_start"]))
            * np.exp(-(t / cfg["rise_width"]) ** 2) * (1.0 + 0.25 * nz[3].fbm(x / 22.0, y / 22.0, 2)))
    far = cfg["hills"] * _smooth((r - cfg["hills_start"]) / 2600.0) * np.clip(
      0.55 + 0.6 * nz[4].fbm(x / 900.0, y / 900.0, 4), 0.0, 1.3)
    return RIM + b * (grow * und + rise + far)

  def masks(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx, dy = x - CX, y - CY
    d_edge = np.hypot(dx, dy) - R
    s = dx * fv[0] + dy * fv[1]
    tone = np.clip(0.5 + 0.6 * nz[5].fbm(x / 30.0, y / 30.0, 4), 0, 1)
    gp = nz[6].fbm(x / 8.0, y / 8.0, 4) + 0.5 * nz[7].fbm(x / 2.4, y / 2.4, 3)
    toward_fort = _smooth((s + 5.0) / 40.0)
    grass = _smooth((gp + 0.32 + 0.3 * toward_fort) / 0.6)
    grass *= (0.35 + 0.65 * _smooth((d_edge - 1.5) / 6.0)) * cfg["grass"]
    grass = np.clip(grass, 0, 1)
    gravel = _smooth((nz[8].fbm(x / 5.0, y / 5.0, 3) + 0.1) / 0.55)
    gravel = np.maximum(gravel, 0.8 * np.exp(-np.maximum(d_edge, 0) / 3.0))  # debris near the well
    crack = _smooth((nz[9].fbm(x / 11.0, y / 11.0, 3) - 0.42) / 0.25) * (1.0 - grass) * _smooth((d_edge - 3.0) / 4.0)
    meadow = _smooth((nz[11].fbm(x / 4.5, y / 4.5, 4) + 0.38 + 0.25 * toward_fort) / 0.5)
    meadow *= (0.25 + 0.75 * _smooth((d_edge - 0.9) / 4.0)) * cfg["grass"]
    meadow = np.clip(np.maximum(meadow, grass), 0, 1)
    dust = _smooth((nz[10].fbm(x / 6.0, y / 6.0, 3) - 0.2) / 0.5) * (1.0 - 0.7 * meadow)
    return tone, grass, gravel, crack, dust, meadow

  S.update(height=height, masks=masks, robot_dist=robot_dist)
  ctx["ground_z"] = height
  ctx["ground_height"] = height

  # ---------------------------------------------------------------- terrain mesh
  n = int(cfg["n_seg"])
  rings = [R - cfg["overlap"]]
  r = R + 0.02
  while r < cfg["r_out"]:
    rings.append(r)
    r += max(0.05, 0.034 * (r - R))
  rings.append(cfg["r_out"])
  rings = np.array(rings)
  K = len(rings)
  th = 2 * np.pi * np.arange(n) / n
  X = CX + rings[:, None] * np.cos(th)[None, :]
  Y = CY + rings[:, None] * np.sin(th)[None, :]
  Z = height(X, Y)
  Z[0, :] = RIM
  fields = masks(X, Y)

  V = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
  k = np.arange(K - 1)[:, None]
  j = np.arange(n)[None, :]
  j2 = (j + 1) % n
  F = np.stack([k * n + j, (k + 1) * n + j, (k + 1) * n + j2, k * n + j2], -1).reshape(-1, 4).astype(np.int32)
  me = bpy.data.meshes.new("ground_terrain")
  me.vertices.add(len(V))
  me.vertices.foreach_set("co", V.ravel())
  me.loops.add(F.size)
  me.loops.foreach_set("vertex_index", F.ravel())
  me.polygons.add(len(F))
  me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
  me.update(calc_edges=True)
  me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
  for name, arr in zip(("ground_tone", "ground_grass", "ground_gravel", "ground_crack", "ground_dust",
                        "ground_meadow"), fields):
    a = me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", arr.astype(np.float32).ravel())
  me.update()
  me.materials.append(_soil_material(ctx, cfg))
  terr = bpy.data.objects.new("ground_terrain", me)
  scene.collection.objects.link(terr)
  S.update(terrain=terr, rings=rings, n_seg=n, theta=th)
  print("[ground] terrain %d rings x %d seg = %d verts, %d faces (r %.3f..%.0f m)  %.1fs" % (
    K, n, len(V), len(F), rings[0], rings[-1], time.time() - t_start))

  _scatter_all(ctx, cfg, terr)
  print("[ground] build done in %.1fs" % (time.time() - t_start))


# ------------------------------------------------------------------ soil shader
def _soil_material(ctx, cfg):
  bpy = ctx["bpy"]
  m = bpy.data.materials.new("ground_soil")
  m.use_nodes = True
  nb = _NB(m.node_tree, float(cfg["value"]))
  bsdf = nb.N["Principled BSDF"]
  out = nb.N["Material Output"]
  P = nb.node("ShaderNodeTexCoord").outputs["Object"]

  tone = nb.attr("ground_tone")
  a_grass = nb.attr("ground_grass")
  a_grav = nb.attr("ground_gravel")
  a_crack = nb.attr("ground_crack")
  a_dust = nb.attr("ground_dust")
  a_mead = nb.attr("ground_meadow")

  nL = nb.noise(P, 0.13, 5, 0.55).outputs["Fac"]
  nM = nb.noise(P, 0.9, 6, 0.6).outputs["Fac"]
  nF = nb.noise(P, 6.5, 8, 0.65).outputs["Fac"]

  # base soil: dark compacted reddish-brown -> ochre -> pale dust
  f_base = nb.math("MULTIPLY_ADD", tone, 0.6, nb.math("MULTIPLY", nL, 0.4))
  f_base = nb.maprange(f_base, 0.18, 0.82, 0.0, 1.0)
  c = nb.ramp(f_base, SOIL)
  nP = nb.noise(P, 0.33, 4, 0.55).outputs["Fac"]
  c = nb.mix(1.0, c, nb.maprange(nP, 0.3, 0.7, 0.78, 1.18), "MULTIPLY")
  c = nb.mix(1.0, c, nb.maprange(nM, 0.28, 0.72, 0.74, 1.2), "MULTIPLY")
  c = nb.mix(1.0, c, nb.maprange(nF, 0.3, 0.7, 0.84, 1.15), "MULTIPLY")
  crumb = nb.voronoi(P, 42.0, "F1", 1.0)
  csep = nb.node("ShaderNodeSeparateColor")
  nb.put(csep.inputs[0], crumb.outputs["Color"])
  c = nb.mix(1.0, c, nb.maprange(csep.outputs[0], 0.0, 1.0, 0.88, 1.1), "MULTIPLY")
  # darker soil under grass, pale wind-blown dust in drifts
  lit = nb.maprange(nb.noise(P, 14.0, 6, 0.7, dist=0.6).outputs["Fac"], 0.32, 0.62, 0.15, 1.0)
  cover = nb.math("MAXIMUM", a_grass, nb.math("MULTIPLY", a_mead, 0.7))
  c = nb.mix(nb.math("MULTIPLY", nb.math("MULTIPLY", cover, lit), 0.85), c, nb.col(SOIL_LITTER))
  dn = nb.maprange(nb.noise(P, 2.2, 4, 0.5).outputs["Fac"], 0.35, 0.65, 0.0, 1.0)
  c = nb.mix(nb.math("MULTIPLY", nb.math("MULTIPLY", a_dust, dn), 0.55), c, nb.col(SOIL_DUST))

  # gravel: Voronoi layers of small stones, density from the gravel mask
  def gravel_layer(col, scale, dens_lo, dens_hi, rmax):
    vor = nb.voronoi(P, scale, "F1", 1.0)
    sep = nb.node("ShaderNodeSeparateColor")
    nb.put(sep.inputs[0], vor.outputs["Color"])
    dens = nb.maprange(a_grav, 0.0, 1.0, dens_lo, dens_hi)
    present = nb.math("LESS_THAN", sep.outputs[0], dens)
    rad = nb.math("MULTIPLY_ADD", sep.outputs[2], rmax * 0.5, rmax * 0.5)
    inside = nb.math("SUBTRACT", 1.0, nb.math("DIVIDE", vor.outputs["Distance"], rad), clamp=True)
    mask = nb.math("MULTIPLY", present, nb.math("GREATER_THAN", inside, 0.0))
    col = nb.mix(mask, col, nb.ramp(sep.outputs[1], GRAVEL))
    return col, nb.math("MULTIPLY", present, nb.math("POWER", inside, 0.5))

  c, h1 = gravel_layer(c, 24.0, 0.03, 0.40, 0.34)
  c, h2 = gravel_layer(c, 70.0, 0.08, 0.50, 0.38)
  c, h3 = gravel_layer(c, 190.0, 0.22, 0.55, 0.42)

  # hairline dried-mud cracks in a few patches (distorted Voronoi edges, two scales)
  dist = nb.noise(P, 2.4, 3, 0.55).outputs["Color"]
  Pd = nb.vmath("ADD", P, nb.vmath("SCALE", nb.vmath("SUBTRACT", dist, (0.5, 0.5, 0.5)), scale=0.12))
  v1 = nb.voronoi(Pd, 4.3, "DISTANCE_TO_EDGE", 1.0).outputs["Distance"]
  v2 = nb.voronoi(Pd, 11.0, "DISTANCE_TO_EDGE", 1.0).outputs["Distance"]
  cr = nb.math("MAXIMUM", nb.maprange(v1, 0.0, 0.022, 1.0, 0.0, "SMOOTHSTEP"),
               nb.math("MULTIPLY", nb.maprange(v2, 0.0, 0.03, 1.0, 0.0, "SMOOTHSTEP"), 0.45))
  crack = nb.math("MULTIPLY", cr, a_crack)
  c = nb.mix(nb.math("MULTIPLY", crack, 0.5), c, nb.col(CRACK))

  if abs(cfg["sat"] - 1.0) > 1e-3:
    hs = nb.node("ShaderNodeHueSaturation")
    nb.set(hs, Saturation=float(cfg["sat"]), Color=c)
    c = hs.outputs["Color"]
  nb.put(bsdf.inputs["Base Color"], c)
  nb.put(bsdf.inputs["Roughness"], nb.maprange(nF, 0.3, 0.7, 0.86, 0.98))
  nb.put(_sock(bsdf.inputs, "Specular IOR Level"), 0.3)

  nrm = nb.bump(nM, 0.12, 0.08)
  nrm = nb.bump(nF, 0.25, 0.02, nrm)
  nrm = nb.bump(nb.noise(P, 28.0, 4, 0.6).outputs["Fac"], 0.3, 0.008, nrm)
  nrm = nb.bump(nb.math("POWER", nb.math("SUBTRACT", 1.0, crumb.outputs["Distance"], clamp=True), 1.5), 0.5, 0.005,
                nrm)
  crust = nb.voronoi(P, 9.0, "F1", 0.9).outputs["Distance"]
  nrm = nb.bump(nb.maprange(crust, 0.0, 0.6, 1.0, 0.0, "SMOOTHSTEP"), 0.15, 0.01, nrm)
  nrm = nb.bump(nb.math("ADD", nb.math("ADD", h1, nb.math("MULTIPLY", h2, 0.6)), nb.math("MULTIPLY", h3, 0.3)),
                0.45, 0.012, nrm)
  nrm = nb.bump(nb.noise(P, 240.0, 2, 0.5).outputs["Fac"], 0.3, 0.0015, nrm)
  nrm = nb.bump(nb.math("MULTIPLY", crack, -1.0), 0.5, 0.006, nrm)
  nb.put(bsdf.inputs["Normal"], nrm)

  # aerial perspective: blend toward the horizon sky colour with camera distance (camera + glossy rays)
  geo = nb.node("ShaderNodeNewGeometry")
  sep = nb.node("ShaderNodeSeparateXYZ")
  nb.put(sep.inputs[0], nb.vmath("SCALE", geo.outputs["Incoming"], scale=-1.0))
  cmb = nb.node("ShaderNodeCombineXYZ")
  nb.put(cmb.inputs[0], sep.outputs[0])
  nb.put(cmb.inputs[1], sep.outputs[1])
  cmb.inputs[2].default_value = cfg["fog_horizon_z"]
  sky = nb.node("ShaderNodeTexSky", sky_type="NISHITA", sun_disc=False)
  nb.put(sky.inputs["Vector"], nb.vmath("NORMALIZE", cmb.outputs[0]))
  em = nb.node("ShaderNodeEmission")
  nb.put(em.inputs["Color"], sky.outputs["Color"])
  em.inputs["Strength"].default_value = float(ctx["PIT"].get("sky_strength", 0.22))
  d = nb.node("ShaderNodeCameraData").outputs["View Distance"]
  fog = nb.math("SUBTRACT", 1.0, nb.math("EXPONENT", nb.math("DIVIDE", d, -float(cfg["fog_dist"]))))
  fog = nb.math("MAXIMUM", fog, nb.maprange(d, 0.45 * cfg["r_out"], 0.92 * cfg["r_out"], 0.0, 1.0, "SMOOTHSTEP"))
  lp = nb.node("ShaderNodeLightPath")
  fog = nb.math("MULTIPLY", fog, nb.math("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"]))
  ms = nb.node("ShaderNodeMixShader")
  nb.put(ms.inputs[0], fog)
  nb.put(ms.inputs[1], bsdf.outputs[0])
  nb.put(ms.inputs[2], em.outputs[0])
  nb.put(out.inputs["Surface"], ms.outputs[0])
  S.update(fog_sky=sky, fog_em=em)
  return m


# ------------------------------------------------------------------ scatter materials
def _rock_material(ctx, cfg, name, palette, dust=0.55, bump=0.5, scale=1.0):
  bpy = ctx["bpy"]
  m = bpy.data.materials.new(name)
  m.use_nodes = True
  nb = _NB(m.node_tree, float(cfg["value"]))
  bsdf = nb.N["Principled BSDF"]
  P = nb.node("ShaderNodeTexCoord").outputs["Object"]
  oi = nb.node("ShaderNodeObjectInfo")
  n1 = nb.noise(P, 2.2 * scale, 6, 0.6).outputs["Fac"]
  n2 = nb.noise(P, 8.0 * scale, 5, 0.6).outputs["Fac"]
  n3 = nb.noise(P, 30.0 * scale, 4, 0.6).outputs["Fac"]
  f = nb.math("MULTIPLY_ADD", oi.outputs["Random"], 0.65, nb.math("MULTIPLY", n1, 0.35))
  c = nb.ramp(nb.maprange(f, 0.15, 0.85, 0.0, 1.0), palette)
  c = nb.mix(1.0, c, nb.maprange(n2, 0.5, 0.75, 1.0, 0.6), "MULTIPLY")   # weathering stains
  c = nb.mix(1.0, c, nb.maprange(n3, 0.3, 0.7, 0.85, 1.12), "MULTIPLY")
  geo = nb.node("ShaderNodeNewGeometry")                                  # dust settled on upward faces
  sz = nb.node("ShaderNodeSeparateXYZ")
  nb.put(sz.inputs[0], geo.outputs["Normal"])
  up = nb.maprange(sz.outputs[2], 0.35, 0.9, 0.0, 1.0, "SMOOTHSTEP")
  dn = nb.maprange(nb.noise(P, 4.0 * scale, 4, 0.5).outputs["Fac"], 0.38, 0.62, 0.0, 1.0)
  c = nb.mix(nb.math("MULTIPLY", nb.math("MULTIPLY", up, dn), dust), c, nb.col(ROCK_DUST))
  nb.put(bsdf.inputs["Base Color"], c)
  nb.put(bsdf.inputs["Roughness"], nb.maprange(n3, 0.3, 0.7, 0.74, 0.92))
  nb.put(_sock(bsdf.inputs, "Specular IOR Level"), 0.35)
  nrm = nb.bump(n2, bump, 0.03)
  nrm = nb.bump(n3, bump * 0.6, 0.006, nrm)
  nb.put(bsdf.inputs["Normal"], nrm)
  return m


def _grass_material(ctx, cfg):
  bpy = ctx["bpy"]
  m = bpy.data.materials.new("ground_grass")
  m.use_nodes = True
  nb = _NB(m.node_tree, float(cfg["value"]))
  bsdf = nb.N["Principled BSDF"]
  out = nb.N["Material Output"]
  gt = nb.attr("ground_gt")   # 0 base -> 1 tip
  gb = nb.attr("ground_gb")   # random per blade
  oi = nb.node("ShaderNodeObjectInfo")
  f = nb.math("MULTIPLY_ADD", gb, 0.6, nb.math("MULTIPLY", oi.outputs["Random"], 0.4))
  c = nb.ramp(f, GRASS)
  c = nb.mix(nb.math("MULTIPLY", nb.maprange(gt, 0.0, 0.25, 1.0, 0.0, "SMOOTHSTEP"), 0.4), c, nb.col(GRASS_BASE))
  c = nb.mix(nb.math("MULTIPLY", nb.maprange(gt, 0.7, 1.0, 0.0, 1.0), 0.35), c, nb.col(GRASS_TIP))
  nb.put(bsdf.inputs["Base Color"], c)
  nb.put(bsdf.inputs["Roughness"], 0.7)
  nb.put(_sock(bsdf.inputs, "Specular IOR Level"), 0.2)
  tr = nb.node("ShaderNodeBsdfTranslucent")
  nb.put(tr.inputs["Color"], nb.mix(1.0, c, (1.0, 0.85, 0.5), "MULTIPLY"))
  ms = nb.node("ShaderNodeMixShader")
  ms.inputs[0].default_value = 0.3
  nb.put(ms.inputs[1], bsdf.outputs[0])
  nb.put(ms.inputs[2], tr.outputs[0])
  nb.put(out.inputs["Surface"], ms.outputs[0])
  return m


# ------------------------------------------------------------------ variant meshes
def _rock_mesh(ctx, rng, name, kind, mat):
  """Fractured, weathered rock: an ellipsoid warped by low-frequency noise, cut by planar fractures (crisp facets,
  bedded sandstone often gets a flat top), then fine weathering noise. Unit horizontal diameter, centred on its
  bbox. Returns (mesh, height / diameter)."""
  bpy, bmesh, Vector = ctx["bpy"], ctx["bmesh"], ctx["Vector"]
  from mathutils import noise as mnoise
  sub = {"pebble": 2, "clod": 2, "stone": 3, "slab": 3, "rock": 4, "boulder": 4}[kind]
  bm = bmesh.new()
  bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
  ax = rng.uniform(0.68, 1.0, 3)
  ax[2] = {"slab": rng.uniform(0.15, 0.3), "pebble": rng.uniform(0.3, 0.6), "clod": rng.uniform(0.35, 0.6)}.get(
    kind, rng.uniform(0.42, 0.8))
  off1 = Vector(rng.uniform(-50, 50, 3).tolist())
  warp = {"pebble": 0.12, "clod": 0.1, "stone": 0.18, "slab": 0.12, "rock": 0.2, "boulder": 0.22}[kind]
  for v in bm.verts:
    d = v.co.normalized()
    w = mnoise.fractal(v.co * 1.3 + off1, 0.9, 2.0, 2, noise_basis="PERLIN_ORIGINAL")
    v.co = Vector((d.x * ax[0], d.y * ax[1], d.z * ax[2])) * (1.0 + warp * w)
  n_chip = {"pebble": 6, "clod": 2, "stone": 9, "slab": 8, "rock": 12, "boulder": 14}[kind]
  flat_top = kind in ("stone", "rock", "boulder") and rng.random() < 0.55   # bedded sandstone: a flat top
  for ci in range(n_chip):
    dvec = rng.normal(size=3)
    if kind == "slab":
      dvec[2] *= 0.35
    if flat_top and ci == 0:
      dvec = np.array([rng.normal(0, 0.12), rng.normal(0, 0.12), 1.0])
    dvec /= np.linalg.norm(dvec)
    nvec = Vector(dvec.tolist())
    sup = max(v.co.dot(nvec) for v in bm.verts)
    dd = sup * rng.uniform(0.55, 0.88)
    for v in bm.verts:
      s_ = v.co.dot(nvec) - dd
      if s_ > 0:
        v.co -= nvec * s_
  off = Vector(rng.uniform(-50, 50, 3).tolist())
  amp = {"pebble": 0.02, "clod": 0.08, "stone": 0.014, "slab": 0.01, "rock": 0.012, "boulder": 0.012}[kind]
  bm.normal_update()
  for v in bm.verts:
    w = mnoise.fractal(v.co * (3.5 if kind == "clod" else 7.0) + off, 0.5, 2.0, 3, noise_basis="PERLIN_ORIGINAL")
    v.co += v.normal * (amp * w)
  bm.normal_update()
  me = bpy.data.meshes.new(name)
  bm.to_mesh(me)
  bm.free()
  co = np.empty(len(me.vertices) * 3, np.float32)
  me.vertices.foreach_get("co", co)
  co = co.reshape(-1, 3)
  lo, hi = co.min(0), co.max(0)
  diam = max(hi[0] - lo[0], hi[1] - lo[1])
  me.vertices.foreach_set("co", ((co - (lo + hi) / 2) / diam).ravel())
  me.update()
  me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
  if kind != "clod":
    try:
      me.set_sharp_from_angle(angle=math.radians(30))
    except Exception:
      pass
  me.materials.append(mat)
  return me, float((hi[2] - lo[2]) / diam)


def _tuft_mesh(ctx, rng, name, n_blades, height, spread, mat, seed_frac=0.2, lean=(0.02, 0.55), droop=0.7,
               width=(0.0018, 0.0042), nseg=4, flat=False):
  """Tuft of tapered, curved ribbon blades (some with seed heads); per-vertex ground_gt (0 base..1 tip) and
  ground_gb (random per blade). flat=True gives loose dead blades lying on the ground."""
  bpy = ctx["bpy"]
  Vt, Fc, GT, GB = [], [], [], []
  for _ in range(n_blades):
    rb = spread * math.sqrt(rng.random())
    ab = rng.uniform(0, 2 * math.pi)
    az = ab + rng.normal(0, 0.5) if (rb > 0.25 * spread and not flat) else rng.uniform(0, 2 * math.pi)
    if flat:
      base = np.array([rb * math.cos(ab), rb * math.sin(ab), 0.004])
      ang0 = rng.uniform(1.45, 1.56)
    else:
      base = np.array([rb * math.cos(ab), rb * math.sin(ab), -0.015])
      ang0 = rng.uniform(*lean) * (0.45 + rb / max(spread, 1e-6))
    L = height * rng.uniform(0.45, 1.0)
    w0 = rng.uniform(*width)
    dro = 0.0 if flat else rng.uniform(0.05, droop)
    bend = rng.normal(0, 0.35) if flat else 0.0
    rnd = rng.random()
    side = np.array([-math.sin(az), math.cos(az), 0.0])
    pts = [base]
    a_xy = az
    for i in range(nseg):
      t = (i + 0.5) / nseg
      ang = min(ang0 + dro * t * t, 1.57)
      a_xy += bend / nseg
      pts.append(pts[-1] + (L / nseg) * np.array([math.sin(ang) * math.cos(a_xy), math.sin(ang) * math.sin(a_xy),
                                                 math.cos(ang)]))
    k0 = len(Vt)
    for i in range(nseg):
      t = i / nseg
      w = w0 * (1.0 - t) ** 0.6
      Vt += [pts[i] - side * w, pts[i] + side * w]
      GT += [t, t]
      GB += [rnd, rnd]
    Vt.append(pts[nseg])
    GT.append(1.0)
    GB.append(rnd)
    for i in range(nseg - 1):
      a = k0 + 2 * i
      Fc.append((a, a + 1, a + 3, a + 2))
    a = k0 + 2 * (nseg - 1)
    Fc.append((a, a + 1, k0 + 2 * nseg))
    if rng.random() < seed_frac:  # seed head
      tipv = pts[nseg]
      dv = pts[nseg] - pts[nseg - 1]
      dv /= np.linalg.norm(dv) + 1e-9
      hl, hw = rng.uniform(0.02, 0.05), rng.uniform(0.0022, 0.0038)
      c0 = tipv - dv * hl * 0.25
      c1 = c0 + dv * hl
      mid = (c0 + c1) / 2
      s2 = np.cross(dv, side)
      for sv in (side, s2 / (np.linalg.norm(s2) + 1e-9)):
        kk = len(Vt)
        Vt += [c0, mid + sv * hw, c1, mid - sv * hw]
        GT += [1.0] * 4
        GB += [rnd] * 4
        Fc.append((kk, kk + 1, kk + 2, kk + 3))
  me = bpy.data.meshes.new(name)
  me.from_pydata([tuple(map(float, v)) for v in Vt], [], Fc)
  me.update()
  for an, arr in (("ground_gt", GT), ("ground_gb", GB)):
    a = me.attributes.new(an, "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(arr, np.float32))
  me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
  me.materials.append(mat)
  return me


def _turf_mesh(ctx, rng, name, n_blades, radius, height, mat):
  """Patch of short, dense, chaotic dry grass (a dry-meadow sod): blades from an irregular disc leaning every
  way, many bent over. 3 segments per blade."""
  bpy = ctx["bpy"]
  Vt, Fc, GT, GB = [], [], [], []
  ph = rng.uniform(0, 2 * math.pi, 3)
  for _ in range(n_blades):
    ab = rng.uniform(0, 2 * math.pi)
    edge = radius * (1.0 + 0.25 * math.sin(2 * ab + ph[0]) + 0.15 * math.sin(3 * ab + ph[1]))
    rb = edge * math.sqrt(rng.random())
    base = np.array([rb * math.cos(ab), rb * math.sin(ab), -0.012])
    az = rng.uniform(0, 2 * math.pi)
    ang0 = rng.uniform(0.1, 0.75) if rng.random() < 0.7 else rng.uniform(0.75, 1.3)
    L = height * rng.uniform(0.35, 1.0) * (1.0 - 0.35 * rb / max(edge, 1e-6))
    w0 = rng.uniform(0.002, 0.0045)
    dro = rng.uniform(0.1, 0.9)
    rnd = rng.random()
    side = np.array([-math.sin(az), math.cos(az), 0.0])
    pts = [base]
    nseg = 3
    for i in range(nseg):
      t = (i + 0.5) / nseg
      ang = min(ang0 + dro * t * t, 1.5)
      pts.append(pts[-1] + (L / nseg) * np.array([math.sin(ang) * math.cos(az), math.sin(ang) * math.sin(az),
                                                 math.cos(ang)]))
    k0 = len(Vt)
    for i in range(nseg):
      t = i / nseg
      w = w0 * (1.0 - t) ** 0.6
      Vt += [pts[i] - side * w, pts[i] + side * w]
      GT += [t, t]
      GB += [rnd, rnd]
    Vt.append(pts[nseg])
    GT.append(1.0)
    GB.append(rnd)
    for i in range(nseg - 1):
      a = k0 + 2 * i
      Fc.append((a, a + 1, a + 3, a + 2))
    a = k0 + 2 * (nseg - 1)
    Fc.append((a, a + 1, k0 + 2 * nseg))
  me = bpy.data.meshes.new(name)
  me.from_pydata([tuple(map(float, v)) for v in Vt], [], Fc)
  me.update()
  for an, arr in (("ground_gt", GT), ("ground_gb", GB)):
    a = me.attributes.new(an, "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(arr, np.float32))
  me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
  me.materials.append(mat)
  return me


# ------------------------------------------------------------------ scatter
def _gn_tree(bpy, name, coll):
  ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
  ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
  ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
  N, L = ng.nodes, ng.links
  gi = N.new("NodeGroupInput")
  go = N.new("NodeGroupOutput")
  ci = N.new("GeometryNodeCollectionInfo")
  ci.transform_space = "ORIGINAL"
  ci.inputs["Collection"].default_value = coll
  ci.inputs["Separate Children"].default_value = True
  ci.inputs["Reset Children"].default_value = True
  iop = N.new("GeometryNodeInstanceOnPoints")
  iop.inputs["Pick Instance"].default_value = True
  attrs = {}
  for an, dt in (("ground_rot", "FLOAT_VECTOR"), ("ground_scl", "FLOAT_VECTOR"), ("ground_idx", "INT")):
    a = N.new("GeometryNodeInputNamedAttribute")
    a.data_type = dt
    a.inputs["Name"].default_value = an
    attrs[an] = a.outputs["Attribute"]
  e2r = N.new("FunctionNodeEulerToRotation")
  L.new(gi.outputs[0], iop.inputs["Points"])
  L.new(ci.outputs["Instances"], iop.inputs["Instance"])
  L.new(attrs["ground_idx"], iop.inputs["Instance Index"])
  L.new(attrs["ground_rot"], e2r.inputs["Euler"])
  L.new(e2r.outputs["Rotation"], iop.inputs["Rotation"])
  L.new(attrs["ground_scl"], iop.inputs["Scale"])
  L.new(iop.outputs["Instances"], go.inputs[0])
  return ng


SOFT_TAG = {"stone": "_pebble", "slab": "_pebble"}  # small loose stones: plants may cover them (vegetation module)


def _scatter_obj(ctx, name, meshes, P, rot, scl, idx, rad):
  bpy = ctx["bpy"]
  coll = bpy.data.collections.new(f"ground_var_{name}")   # not linked to the scene: sources never render
  for i, me_ in enumerate(meshes):
    coll.objects.link(bpy.data.objects.new(f"ground_var_{name}{SOFT_TAG.get(name, '')}_{i:02d}", me_))
  me = bpy.data.meshes.new(f"ground_pts_{name}")
  me.vertices.add(len(P))
  me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
  for an, arr, typ, key, dt in (("ground_rot", rot, "FLOAT_VECTOR", "vector", np.float32),
                                ("ground_scl", scl, "FLOAT_VECTOR", "vector", np.float32),
                                ("ground_idx", idx, "INT", "value", np.int32),
                                ("ground_rad", rad, "FLOAT", "value", np.float32)):
    a = me.attributes.new(an, typ, "POINT")
    a.data.foreach_set(key, np.asarray(arr, dt).ravel())
  me.update()
  ob = bpy.data.objects.new(f"ground_scatter_{name}", me)
  ctx["scene"].collection.objects.link(ob)
  ob.modifiers.new("ground_gn", "NODES").node_group = _gn_tree(bpy, f"ground_gn_{name}", coll)
  return ob


def _scatter_all(ctx, cfg, terr):
  bpy, Vector = ctx["bpy"], ctx["Vector"]
  from mathutils import Quaternion
  from mathutils.bvhtree import BVHTree
  CX, CY, R, RIM = ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
  seed = int(cfg["seed"])
  masks, robot_dist = S["masks"], S["robot_dist"]
  fv, fu, fort_D = S["fv"], S["fu"], S["fort_D"]
  t0 = time.time()
  bvh = BVHTree.FromObject(terr, bpy.context.evaluated_depsgraph_get())

  # low cameras: no tall props near them or across their line of sight to the robot
  POS, tk = ctx["POS"], ctx["torso_k"]
  low = []
  for s_ in ctx["shots"]:
    p0 = np.array(s_["pos"], float)
    p1 = np.array(s_.get("pos_end", s_["pos"]), float)
    t_lo, t_hi = s_["t0"], min(s_["t1"], ctx["T_SIM_END"])
    for u in np.linspace(0, 1, 7):
      p = (1 - u) * p0 + u * p1
      if not (RIM - 0.3 < p[2] < RIM + 1.2):
        continue
      tt = t_lo + u * (t_hi - t_lo)
      i = min(int(round(min(tt, ctx["T_ANIM_END"]) * ctx["SIM_FPS"])), POS.shape[0] - 1)
      low.append((p[:2].copy(), POS[i, tk, :2].copy()))
  S["low_cams"] = low

  keep_clear = S["keep_clear"]

  def excluded(x, y, rad, tall):
    dx, dy = x - CX, y - CY
    ring = cfg["flat_ring"] + 0.15 if tall else cfg["small_ring"]
    bad = np.hypot(dx, dy) - R < ring + rad
    bad |= robot_dist(x, y) < cfg["robot_margin"] + rad
    for x0, y0, x1, y1 in keep_clear:
      bad |= (x > x0 - rad) & (x < x1 + rad) & (y > y0 - rad) & (y < y1 + rad)
    s = dx * fv[0] + dy * fv[1]
    t = dx * fu[0] + dy * fu[1]
    bad |= (s > fort_D - cfg["fort_clear"]) & (np.abs(t) < 90.0)
    if tall:
      for c, tg in low:
        dcx, dcy = x - c[0], y - c[1]
        bad |= np.hypot(dcx, dcy) < cfg["cam_clear"] + rad
        seg = tg - c
        tpar = np.clip((dcx * seg[0] + dcy * seg[1]) / (float(seg @ seg) + 1e-9), 0.0, 1.15)
        bad |= np.hypot(c[0] + tpar * seg[0] - x, c[1] + tpar * seg[1] - y) < cfg["cam_corridor"] + rad
    return bad

  # footprints of the stones/slabs/rocks/boulders already placed (5 cm grid): grass never grows through them
  occ_res, occ_half = 0.05, 90.0
  occ_n = int(2 * occ_half / occ_res)
  occ = np.zeros((occ_n, occ_n), bool)

  def occ_mark(x, y, rad):
    for xi, yi, ri in zip(x, y, rad):
      i0, i1 = int((xi - ri - CX + occ_half) / occ_res), int((xi + ri - CX + occ_half) / occ_res) + 1
      j0, j1 = int((yi - ri - CY + occ_half) / occ_res), int((yi + ri - CY + occ_half) / occ_res) + 1
      if i1 <= 0 or j1 <= 0 or i0 >= occ_n or j0 >= occ_n:
        continue
      i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, occ_n), min(j1, occ_n)
      gx = CX - occ_half + (np.arange(i0, i1) + 0.5) * occ_res
      gy = CY - occ_half + (np.arange(j0, j1) + 0.5) * occ_res
      occ[j0:j1, i0:i1] |= (gx[None, :] - xi) ** 2 + (gy[:, None] - yi) ** 2 < ri * ri

  def occupied(x, y):
    i = ((x - CX + occ_half) / occ_res).astype(np.int64)
    j = ((y - CY + occ_half) / occ_res).astype(np.int64)
    ok = (i >= 0) & (j >= 0) & (i < occ_n) & (j < occ_n)
    out = np.zeros(len(x), bool)
    out[ok] = occ[j[ok], i[ok]]
    return out

  def sample(rng, n, dmin, dmax, dens, rad_fn, tall, max_rounds=60, avoid_solid=False):
    """Area-uniform candidates in the annulus d_edge in [dmin, dmax], kept with probability dens(x, y, d)."""
    xs, ys, rs = [], [], []
    got = 0
    for _ in range(max_rounds):
      m = int(min(max(4 * (n - got), 4000), 400000))
      rr = np.sqrt(rng.uniform((R + dmin) ** 2, (R + dmax) ** 2, m))
      aa = rng.uniform(0, 2 * np.pi, m)
      x, y = CX + rr * np.cos(aa), CY + rr * np.sin(aa)
      rad = rad_fn(m)
      keep = rng.random(m) < dens(x, y, rr - R)
      keep[keep] &= ~excluded(x[keep], y[keep], rad[keep], tall)
      if avoid_solid:
        keep[keep] &= ~occupied(x[keep], y[keep])
      xs.append(x[keep])
      ys.append(y[keep])
      rs.append(rad[keep])
      got += int(keep.sum())
      if got >= n:
        break
    return np.concatenate(xs)[:n], np.concatenate(ys)[:n], np.concatenate(rs)[:n]

  def ground_hits(x, y):
    zs, ns = np.empty(len(x)), np.empty((len(x), 3))
    down = Vector((0, 0, -1))
    for i in range(len(x)):
      loc, nrm, _, _ = bvh.ray_cast(Vector((float(x[i]), float(y[i]), RIM + 600.0)), down)
      if loc is None:
        zs[i], ns[i] = S["height"](np.array([x[i]]), np.array([y[i]]))[0], (0, 0, 1)
      else:
        zs[i], ns[i] = loc.z, (nrm.x, nrm.y, nrm.z)
    return zs, ns

  def orient(rng, nrm, follow, tilt_sd):
    eul = np.empty((len(nrm), 3))
    up = Vector((0, 0, 1))
    for i in range(len(nrm)):
      nv = up.lerp(Vector(nrm[i].tolist()), follow).normalized()
      ax = Vector((float(rng.normal()), float(rng.normal()), 0.0))
      ax = ax.normalized() if ax.length > 1e-6 else Vector((1, 0, 0))
      q = up.rotation_difference(nv) @ Quaternion(ax, float(rng.normal(0, tilt_sd))) @ \
          Quaternion((0, 0, 1), float(rng.uniform(0, 2 * math.pi)))
      e = q.to_euler("XYZ")
      eul[i] = (e.x, e.y, e.z)
    return eul

  def falloff(L):
    return lambda d: np.exp(-np.maximum(d, 0) / L)

  sc = float(cfg["scatter"])
  M_ROCK = _rock_material(ctx, cfg, "ground_rock", ROCK, dust=0.45, bump=0.55)
  M_PEB = _rock_material(ctx, cfg, "ground_pebble", PEBBLE, dust=0.45, bump=0.4, scale=3.0)
  M_CLOD = _rock_material(ctx, cfg, "ground_clod", CLOD, dust=0.8, bump=0.6, scale=4.0)
  M_GRASS = _grass_material(ctx, cfg)
  made = {}

  def rock_class(name, kind, nvar, count, dmin, dmax, size_med, size_sd, size_lo, size_hi, bury, dens, mat, tall,
                 follow=0.7, tilt=0.12, k_seed=0):
    rng = np.random.default_rng(seed * 1000 + k_seed)
    meshes, hz = [], []
    for v in range(nvar):
      me, h = _rock_mesh(ctx, rng, f"ground_{name}_{v:02d}", kind, mat)
      meshes.append(me)
      hz.append(h)
    hz = np.array(hz)
    count = int(round(count * sc))
    if count <= 0:
      return
    x, y, rad = sample(rng, count, dmin, dmax, dens,
                       lambda m: 0.5 * np.clip(np.exp(rng.normal(math.log(size_med), size_sd, m)), size_lo, size_hi),
                       tall)
    k = len(x)
    idx = rng.integers(0, nvar, k)
    z, nrm = ground_hits(x, y)
    scl = (2.0 * rad)[:, None] * rng.uniform(0.8, 1.2, (k, 3))
    h = hz[idx] * scl[:, 2]
    zc = z + h * (0.5 - bury * rng.uniform(0.75, 1.25, k))
    _scatter_obj(ctx, name, meshes, np.stack([x, y, zc], -1), orient(rng, nrm, follow, tilt), scl, idx, rad)
    if kind in ("stone", "slab", "rock", "boulder"):
      occ_mark(x, y, rad * 0.9 + 0.02)
    made[name] = k

  def dens_peb(x, y, d):
    grav = masks(x, y)[2]
    return np.clip((0.08 + 0.92 * grav ** 1.5) * (0.3 + 0.7 * falloff(7.0)(d)), 0, 1)

  rock_class("pebble", "pebble", 12, cfg["n_pebbles"], cfg["small_ring"], 26.0, 0.02, 0.55, 0.007, 0.07, 0.5, dens_peb,
             M_PEB, False, follow=0.85, tilt=0.3, k_seed=1)

  def dens_clod(x, y, d):
    grav = masks(x, y)[2]
    return np.clip((0.4 + 0.6 * (1 - grav)) * (0.25 + 0.75 * falloff(6.0)(d)), 0, 1)

  rock_class("clod", "clod", 8, cfg["n_clods"], cfg["small_ring"], 20.0, 0.03, 0.5, 0.01, 0.09, 0.55, dens_clod,
             M_CLOD, False, follow=0.9, tilt=0.25, k_seed=6)

  def dens_stone(x, y, d):
    grav = masks(x, y)[2]
    return np.clip((0.3 + 0.7 * grav) * (0.25 + 0.75 * falloff(12.0)(d)), 0, 1)

  rock_class("stone", "stone", 10, cfg["n_stones"], 1.4, 42.0, 0.1, 0.5, 0.05, 0.3, 0.42, dens_stone,
             M_ROCK, True, follow=0.8, tilt=0.25, k_seed=2)

  def dens_slab(x, y, d):
    grav = masks(x, y)[2]
    return np.clip((0.3 + 0.7 * grav) * (0.3 + 0.7 * falloff(15.0)(d)), 0, 1)

  rock_class("slab", "slab", 8, cfg["n_slabs"], 1.6, 36.0, 0.3, 0.45, 0.12, 0.75, 0.4, dens_slab,
             M_ROCK, True, follow=0.9, tilt=0.12, k_seed=3)

  rock_class("rock", "rock", 8, cfg["n_rocks"], 4.0, 70.0, 0.6, 0.45, 0.3, 1.5, 0.38,
             lambda x, y, d: np.clip(0.25 + 0.75 * falloff(30.0)(d), 0, 1), M_ROCK, True, follow=0.6, tilt=0.15,
             k_seed=4)

  def dens_boulder(x, y, d):
    dx, dy = x - CX, y - CY
    t = dx * fu[0] + dy * fu[1]
    s = dx * fv[0] + dy * fv[1]
    clear = 1.0 - (np.abs(t) < 0.45 * np.maximum(s, 0) + 6.0) * (s > 0)   # keep the view of the fort clear
    return np.clip(clear * 0.8, 0, 1)

  rock_class("boulder", "boulder", 5, cfg["n_boulders"], 16.0, 75.0, 2.2, 0.3, 1.4, 3.6, 0.35, dens_boulder,
             M_ROCK, True, follow=0.5, tilt=0.1, k_seed=5)

  # grass: tufts, stubble, and loose dead blades lying flat
  rng = np.random.default_rng(seed * 1000 + 7)
  gh = float(cfg["grass_height"])
  tufts = [_tuft_mesh(ctx, rng, f"ground_tuft_{v:02d}", int(rng.integers(28, 70)), rng.uniform(0.12, 0.42) * gh,
                      rng.uniform(0.03, 0.11), M_GRASS, seed_frac=0.25, lean=(0.02, 0.65), droop=0.9)
           for v in range(16)]
  stub = [_tuft_mesh(ctx, rng, f"ground_stub_{v:02d}", int(rng.integers(5, 12)), rng.uniform(0.05, 0.13) * gh,
                     rng.uniform(0.01, 0.03), M_GRASS, seed_frac=0.1, lean=(0.1, 0.9), droop=1.0)
          for v in range(6)]
  litter = [_tuft_mesh(ctx, rng, f"ground_litter_{v:02d}", int(rng.integers(3, 8)), rng.uniform(0.06, 0.16),
                       rng.uniform(0.03, 0.08), M_GRASS, seed_frac=0.0, width=(0.0015, 0.003), nseg=3, flat=True)
            for v in range(6)]

  def grass_class(name, meshes, count, dmin, dmax, dens, size_lo, size_hi, rad, tall=True, follow=0.5, tilt=0.08):
    count = int(round(count * sc))
    if count <= 0:
      return
    x, y, _ = sample(rng, count, dmin, dmax, dens, lambda m: np.full(m, rad), tall, avoid_solid=True)
    k = len(x)
    z, nrm = ground_hits(x, y)
    idx = rng.integers(0, len(meshes), k)
    s_ = rng.uniform(size_lo, size_hi, k)
    scl = np.stack([s_ * rng.uniform(0.85, 1.15, k), s_ * rng.uniform(0.85, 1.15, k), s_], -1)
    _scatter_obj(ctx, name, meshes, np.stack([x, y, z], -1), orient(rng, nrm, follow, tilt), scl, idx,
                 np.full(k, rad))
    made[name] = k

  grass_class("tuft", tufts, cfg["n_tufts"], 1.6, 62.0,
              lambda x, y, d: np.clip(masks(x, y)[1] ** 1.2 * (0.3 + 0.7 * falloff(40.0)(d)), 0, 1), 0.7, 1.35, 0.12)
  turfs = [_turf_mesh(ctx, rng, f"ground_turf_{v:02d}", int(rng.integers(200, 320)), rng.uniform(0.16, 0.3),
                      rng.uniform(0.06, 0.14) * gh, M_GRASS) for v in range(10)]
  grass_class("turf", turfs, cfg["n_turf"], 0.9, 45.0,
              lambda x, y, d: np.clip(masks(x, y)[5] ** 1.3 * (0.12 + 0.88 * falloff(11.0)(d)), 0, 1), 0.6, 1.3, 0.2,
              tall=False, follow=0.9, tilt=0.05)
  grass_class("stubble", stub, cfg["n_stubble"], 1.4, 30.0,
              lambda x, y, d: np.clip((0.2 + 0.6 * masks(x, y)[1]) * falloff(14.0)(d), 0, 1), 0.7, 1.3, 0.05)
  grass_class("litter", litter, cfg["n_litter"], cfg["small_ring"], 18.0,
              lambda x, y, d: np.clip((0.3 + 0.7 * masks(x, y)[1]) * falloff(8.0)(d), 0, 1), 0.8, 1.25, 0.06,
              tall=False, follow=0.95, tilt=0.03)
  uniq = inst = 0
  for ob in bpy.data.objects:
    if ob.name.startswith("ground_scatter_") and ob.modifiers:
      coll = ob.modifiers[0].node_group.nodes["Collection Info"].inputs["Collection"].default_value
      tris = [sum(len(p.vertices) - 2 for p in o.data.polygons) for o in coll.objects]
      uniq += sum(tris)
      inst += len(ob.data.vertices) * (sum(tris) / max(len(tris), 1))
  print("[ground] scatter", made, "low cams", len(low), "%.1fs; variant triangles %d, instanced ~%.1fM" % (
    time.time() - t0, uniq, inst / 1e6))


# ------------------------------------------------------------------ post: rim fit, declutter, haze sync
def _foreign(ctx, dg):
  """Visible surface meshes built by build_scene or other modules: [(object, world bbox min, max)]."""
  robot = set(o.name for o in ctx["robot_objs"])
  out = []
  for ob in ctx["scene"].objects:
    if ob.type != "MESH" or ob.hide_render or not ob.visible_camera:
      continue
    nm = ob.name
    if nm.startswith("ground_") or nm in robot or nm.startswith("bat_"):
      continue
    mats = [s.material for s in ob.material_slots if s.material is not None]
    vol_only = bool(mats)
    for m in mats:
      o = next((nd for nd in m.node_tree.nodes if nd.bl_idname == "ShaderNodeOutputMaterial"), None) \
        if m.use_nodes else None
      if not m.use_nodes or o is None or o.inputs["Surface"].is_linked:
        vol_only = False
        break
    if vol_only:
      continue  # haze volumes
    ev = ob.evaluated_get(dg)
    bb = np.array([tuple(ev.matrix_world @ ctx["Vector"](c)) for c in ev.bound_box])
    out.append((ob, bb.min(0), bb.max(0)))
  return out


class _LocalBVH:
  """BVH of one evaluated object in its local space, with world-space ray casts."""

  def __init__(self, ctx, ob, dg):
    from mathutils.bvhtree import BVHTree
    self.mw = ob.evaluated_get(dg).matrix_world.copy()
    self.mi = self.mw.inverted()
    self.bvh = BVHTree.FromObject(ob, dg)

  def cast(self, o, d, dist):
    lo = self.mi @ o
    ld = (self.mi.to_3x3() @ d)
    scale = ld.length
    hit, _, _, ldist = self.bvh.ray_cast(lo, ld.normalized(), dist * scale)
    if hit is None:
      return None
    return self.mw @ hit


def post(ctx):
  bpy, Vector = ctx["bpy"], ctx["Vector"]
  if "terrain" not in S:
    return
  t0 = time.time()
  scene = ctx["scene"]
  CX, CY, R, RIM = ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
  cfg = S["cfg"]
  terr = S["terrain"]
  dg = bpy.context.evaluated_depsgraph_get()
  foreign = _foreign(ctx, dg)
  bvhs = {}

  def bvh_of(ob):
    if ob.name not in bvhs:
      bvhs[ob.name] = _LocalBVH(ctx, ob, dg)
    return bvhs[ob.name]

  # 1) inner edge `lip` inside the actual wall top at every angle (no gap, tiny overhang), whatever built the shaft
  zr = RIM - 0.004
  ring_objs = [ob for ob, lo, hi in foreign if lo[2] <= zr <= hi[2] and
               max(abs(lo[0] - CX), abs(hi[0] - CX), abs(lo[1] - CY), abs(hi[1] - CY)) > R - 0.4 and
               lo[0] < CX + R + 0.6 and hi[0] > CX - R - 0.6 and lo[1] < CY + R + 0.6 and hi[1] > CY - R - 0.6]
  th, n, rings = S["theta"], S["n_seg"], S["rings"]
  wall = np.full(n, np.nan)
  org = Vector((CX, CY, zr))
  for j in range(n):
    d = Vector((math.cos(th[j]), math.sin(th[j]), 0.0))
    best = None
    for ob in ring_objs:
      hp = bvh_of(ob).cast(org, d, R + 0.6)
      if hp is not None:
        dd = (hp - org).length
        if dd > 0.5 * R and (best is None or dd < best):
          best = dd
    if best is not None:
      wall[j] = best
  ok = np.isfinite(wall)
  me = terr.data
  co = np.empty(len(me.vertices) * 3, np.float32)
  me.vertices.foreach_get("co", co)
  co = co.reshape(-1, 3)
  if ok.sum() > n // 2:
    w = np.where(ok, wall, np.interp(np.arange(n), np.nonzero(ok)[0], wall[ok], period=n))
    r0 = np.clip(w - float(cfg["lip"]), R - 0.3, R + 0.3)
    for kk in range(0, 12):
      want = np.maximum(rings[kk], r0 + 0.012 * kk) if kk > 0 else r0
      if kk > 0 and np.all(want <= rings[kk] + 1e-6):
        break
      sl = slice(kk * n, (kk + 1) * n)
      co[sl, 0] = CX + want * np.cos(th)
      co[sl, 1] = CY + want * np.sin(th)
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    print("[ground] rim fit (%s): wall top r %.3f..%.3f (mean %.3f), %d/%d rays hit; inner edge %.3f..%.3f" % (
      ",".join(o.name for o in ring_objs)[:80], np.nanmin(wall), np.nanmax(wall), np.nanmean(wall), ok.sum(), n,
      r0.min(), r0.max()))
  else:
    print("[ground] rim fit: wall not found (%d hits); inner edge stays at R-%.3f" % (ok.sum(), cfg["overlap"]))

  # 2) declutter: drop scatter points that sit under or inside another module's objects (parapet, berm, ropes,
  #    bucket, fort hill, bushes...): a downward ray from the object's top hits it above the local ground.
  removed = {}
  pts_objs = [o for o in scene.objects if o.name.startswith("ground_scatter_")]
  big = [(ob, lo, hi) for ob, lo, hi in foreign
         if hi[2] > RIM - 0.6 and not (max(abs(lo[0] - CX), abs(hi[0] - CX), abs(lo[1] - CY), abs(hi[1] - CY)) < R + 0.1)]
  for po in pts_objs:
    pm = po.data
    P = np.empty(len(pm.vertices) * 3, np.float32)
    pm.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    rad = np.empty(len(pm.vertices), np.float32)
    pm.attributes["ground_rad"].data.foreach_get("value", rad)
    zg = S["height"](P[:, 0], P[:, 1])
    bad = np.zeros(len(P), bool)
    for ob, lo, hi in big:
      cand = np.nonzero((P[:, 0] > lo[0] - rad) & (P[:, 0] < hi[0] + rad) & (P[:, 1] > lo[1] - rad) &
                        (P[:, 1] < hi[1] + rad) & ~bad)[0]
      if len(cand) == 0:
        continue
      bv = bvh_of(ob)
      top = float(hi[2]) + 0.05
      down = Vector((0, 0, -1))
      for i in cand:
        for ox, oy in ((0, 0), (rad[i], 0), (-rad[i], 0), (0, rad[i]), (0, -rad[i])):
          hp = bv.cast(Vector((float(P[i, 0] + ox), float(P[i, 1] + oy), top)), down, top - float(zg[i]) + 0.03)
          if hp is not None and hp.z > zg[i] - 0.02:
            bad[i] = True
            break
    if bad.any():
      keep = ~bad
      attrs = {}
      for an, key, dt, w_, typ in (("ground_rot", "vector", np.float32, 3, "FLOAT_VECTOR"),
                                   ("ground_scl", "vector", np.float32, 3, "FLOAT_VECTOR"),
                                   ("ground_idx", "value", np.int32, 1, "INT"),
                                   ("ground_rad", "value", np.float32, 1, "FLOAT")):
        a = np.empty(len(pm.vertices) * w_, dt)
        pm.attributes[an].data.foreach_get(key, a)
        attrs[an] = (a.reshape(-1, w_)[keep], key, typ)
      nm = pm.name
      pm2 = bpy.data.meshes.new(nm)
      pm2.vertices.add(int(keep.sum()))
      pm2.vertices.foreach_set("co", P[keep].ravel())
      for an, (arr, key, typ) in attrs.items():
        a = pm2.attributes.new(an, typ, "POINT")
        a.data.foreach_set(key, arr.ravel())
      pm2.update()
      po.data = pm2
      bpy.data.meshes.remove(pm)
      pm2.name = nm
      removed[po.name[len("ground_scatter_"):]] = int(bad.sum())
  print("[ground] declutter: removed %s (checked against %d objects)" % (removed or "nothing", len(big)))

  # self-check of the hard constraints (printed once per build)
  co = np.empty(len(me.vertices) * 3, np.float32)
  me.vertices.foreach_get("co", co)
  co = co.reshape(-1, 3)
  d_edge = np.hypot(co[:, 0] - CX, co[:, 1] - CY) - R
  near_r = S["robot_dist"](co[:, 0], co[:, 1]) < max(cfg["robot_margin"], 0.5)
  inbox = np.zeros(len(co), bool)
  for x0, y0, x1, y1 in S["keep_clear"]:
    inbox |= (co[:, 0] >= x0) & (co[:, 0] <= x1) & (co[:, 1] >= y0) & (co[:, 1] <= y1)
  flat = (d_edge <= cfg["flat_ring"]) | near_r | inbox
  dz = float(np.abs(co[flat, 2] - RIM).max()) if flat.any() else 0.0
  worst_r, n_box, n_ring = 1e9, 0, 0
  for po in [o for o in scene.objects if o.name.startswith("ground_scatter_")]:
    pm = po.data
    if len(pm.vertices) == 0:
      continue
    P = np.empty(len(pm.vertices) * 3, np.float32)
    pm.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    rad = np.empty(len(pm.vertices), np.float32)
    pm.attributes["ground_rad"].data.foreach_get("value", rad)
    worst_r = min(worst_r, float((S["robot_dist"](P[:, 0], P[:, 1]) - rad).min()))
    for x0, y0, x1, y1 in S["keep_clear"]:
      n_box += int(((P[:, 0] > x0 - rad) & (P[:, 0] < x1 + rad) & (P[:, 1] > y0 - rad) & (P[:, 1] < y1 + rad)).sum())
    n_ring += int((np.hypot(P[:, 0] - CX, P[:, 1] - CY) - R - rad < cfg["small_ring"] - 1e-6).sum())
  rtxt = "%.3f m" % worst_r if worst_r < 1e6 else "n/a (no robot part above the rim)"
  print("[ground] check: flat zone %d verts max|z-RIM| %.2e m; closest instance to robot %s (>= %.2f wanted); "
        "in keep-clear box %d; inside small_ring %d" % (int(flat.sum()), dz, rtxt, cfg["robot_margin"], n_box, n_ring))

  # 3) haze colour follows the world sky (static copy + drivers so per-shot suns keep working)
  world = scene.world
  sky, em = S["fog_sky"], S["fog_em"]
  wsky = wbg = None
  if world is not None and world.use_nodes:
    for nd in world.node_tree.nodes:
      if nd.bl_idname == "ShaderNodeTexSky" and wsky is None:
        wsky = nd
      if nd.bl_idname == "ShaderNodeBackground" and wbg is None:
        wbg = nd

  def drive(owner, prop, src_path):
    drv = owner.driver_add(prop).driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "WORLD"
    var.targets[0].id = world
    var.targets[0].data_path = src_path

  if wsky is not None:
    for p in ("sky_type", "sun_elevation", "sun_rotation", "altitude", "air_density", "dust_density", "ozone_density",
              "turbidity", "ground_albedo"):
      try:
        setattr(sky, p, getattr(wsky, p))
      except (AttributeError, TypeError):
        pass
    sky.sun_disc = False
    for p in ("sun_elevation", "sun_rotation"):
      drive(sky, p, f'node_tree.nodes["{wsky.name}"].{p}')
    if wbg is not None:
      em.inputs["Strength"].default_value = wbg.inputs["Strength"].default_value
      drive(em.inputs["Strength"], "default_value", f'node_tree.nodes["{wbg.name}"].inputs[1].default_value')
    print("[ground] haze follows world sky '%s' (dust %.2f); post %.1fs" % (wsky.name, wsky.dust_density,
                                                                           time.time() - t0))
  else:
    for l_ in list(em.inputs["Color"].links):
      em.id_data.links.remove(l_)
    em.inputs["Color"].default_value = (0.62, 0.6, 0.55, 1.0)
    em.inputs["Strength"].default_value = 1.0
    print("[ground] no world sky node: constant haze colour")
