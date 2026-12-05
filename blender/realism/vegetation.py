"""vegetation: dry-country plants for the G1 pit-escape set (realism module for blender/build_scene.py).

Matches the movie's ending: a dense olive-green
bush behind and to the left of the hero, small dark bushes at the foot of the fort, a dry golden meadow with bunch
grass, thorny scrub and a few green weeds between the well and the fort.

Builds (every datablock is named 'vegetation_*'; Blender built-ins only; every random generator is seeded):
  bushes  dense olive-green shrubs and one small umbrella-crowned tree (DEFAULT_BUSHES) plus one bush at the foot of
          the fort. A branch skeleton of tapered tubes carries ~50-110k small folded leaves per plant on sprigs over a
          lumpy canopy shell (a union of clumps plus noise, with a skirt of low clumps so foliage reaches the ground),
          per-sprig and per-leaf colour variation, waxy translucent leaves with paler undersides, a few dead twigs
          poking out of the silhouette, and leaf litter on the ground under each canopy.
  shrubs  small thorny scrub: zig-zag twig tangles with sparse tiny grey-green leaves (6 instanced variants).
  clumps  low spreading green weeds dotted through the grass (5 instanced variants).
  grass   dry bunch-grass tufts: curved, tapered, twisted ribbon blades (straw, pale, grey, brown, a little green;
          some lying flat, some broken, some with seed-head stalks), 12 instanced variants; variant mix varies in
          large patches (greyer / greener areas).
  meadow  mats of short dry grass that join into a continuous golden cover in the grassy patches, thinned near the well.
  thatch  fallen straw lying between the tufts.
Placement (settings in PIT['vegetation'], see DEFAULTS):
  * the band az_min..az_max deg from the pit centre (counter-clockwise from +x), r_min..r_max m out, fading
    softly outside it; a belt at the foot of the fort hill (fort_azimuth, fort_distance); bushes from 'bushes'.
    The first bush is re-aimed by 'anchor' so it stands left of the robot in the end shot like the movie bush.
  * never within R + pit_clear of the pit centre, never within robot_margin of the robot (ctx near_robot),
    never within camera_clear of a camera path; a check line in the log reports the closest approaches.
  * plants are dropped onto whatever large ground mesh exists when they are placed (ray cast, slope and height
    checks) and skip spots taken by rocks, parapets and props (volume-only objects such as haze boxes are ignored).
    Placement runs in post() by default, after every module's build(), so it sees the final terrain whatever the
    module order ("stage": "build" places in build()).
"""

import math
import time

import numpy as np

NAME = "vegetation"
PFX = NAME + "_"
UP = np.array([0.0, 0.0, 1.0])

DEFAULTS = dict(
  seed=7,
  stage="post",              # "post": place after every module's build(); "build": place during build()
  az_min=90.0, az_max=220.0, az_soft=22.0,
  r_min=5.0, r_max=45.0,
  pit_clear=0.8, robot_margin=1.0, camera_clear=2.5,
  density=1.0,               # multiplies the scatter counts below
  n_grass=9000, n_meadow=4500, n_thatch=7000, n_clumps=30, n_shrubs=40,
  bushes=None,               # [{"az", "r", "h", "w", "kind": "bush"|"tree", "seed"}]; None -> DEFAULT_BUSHES
  # bushes[0] is re-aimed so it stands left of the robot as seen by the camera at `frame` (screen x of the robot's
  # torso + dx, `dist` m from the camera), so it stays framed like the movie bush if the end shot changes.
  # None: use bushes[0] as given. Only for the task named in "task".
  anchor=dict(task="hero", frame=300, dx=-0.15, dist=17.0),
  leaf_density=1.0,
  value=1.0, leaf_value=1.0, grass_value=1.0,   # albedo multipliers (all plants / leaves / grass) if lighting changes
  litter=True,
  fort_foot=True, fort_foot_spread=26.0,   # a belt of plants at the foot of the fort hill (+- spread deg)
  fort_foot_r=None,          # None: march out along fort_azimuth to where the ground first gets steeper than
  foot_slope=0.12,           # foot_slope (rise per run); if it never does, fort_distance - 10
  # other modules' scatter whose names contain these is soft (grass may overlap it); everything else is solid
  soft_names=("grass", "tuft", "turf", "stub", "litter", "straw", "thatch", "pebble", "clod", "weed", "dust"),
  fort_foot_n_grass=1200, fort_foot_n_shrubs=8, fort_foot_bushes=1,
  hide_old_bushes=True,      # hide build_scene's placeholder 'bush_<k>' blobs
  max_slope_deg=32.0, max_rise=6.0,
  ground_min_extent=25.0,    # ground = mesh this wide (m) that rays dropped inside its footprint hit at least
  ground_min_cover=0.12,     # this often (terrains 25-100 %; tree crowns, boulder fields 0-5 %)
  debug_terrain=False,       # dev check only: hides 'ground', adds a bumpy terrain, boulders, a parapet ring, a haze box
)

# az (deg from the pit centre) and r (m) are relative to the pit centre, so they work for hero and climb.
DEFAULT_BUSHES = [
  dict(az=143.0, r=11.0, h=3.6, w=3.5, kind="bush", seed=1),   # the movie bush: behind-left of the robot (f300)
  dict(az=176.0, r=21.0, h=2.7, w=3.1, kind="bush", seed=2),
  dict(az=114.0, r=31.0, h=2.3, w=2.6, kind="bush", seed=3),
  dict(az=100.0, r=30.0, h=4.6, w=5.0, kind="tree", seed=4),    # frames the right edge of the end shots
]


def _log(*a):
  print("[vegetation]", *a)


def _cfg(ctx):
  c = dict(DEFAULTS)
  c.update(ctx["PIT"].get(NAME, {}) or {})
  return c


# ------------------------------------------------------------------ small math helpers
def _unit(v):
  return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _frame(t):
  """Two unit vectors perpendicular to the unit vectors t (..., 3)."""
  ref = np.where(np.abs(t[..., 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
  e1 = _unit(np.cross(t, ref))
  return e1, np.cross(t, e1)


def _rotate(v, axis, ang):
  """Rodrigues rotation of vectors v about unit axes by angles (broadcasting)."""
  ang = np.asarray(ang, float)
  c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
  return v * c + np.cross(axis, v) * s + axis * (axis * v).sum(-1, keepdims=True) * (1 - c)


def _bez(p0, p1, p2, p3, m):
  t = np.linspace(0.0, 1.0, m)[:, None]
  return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _smooth(e0, e1, x):
  t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
  return t * t * (3 - 2 * t)


class _Waves:
  """Smooth deterministic noise: a sum of random plane waves, values roughly in [-1, 1]."""

  def __init__(self, rng, n, wl_min, wl_max, dim=3):
    d = _unit(rng.normal(size=(n, dim)))
    wl = np.exp(rng.uniform(math.log(wl_min), math.log(wl_max), n))
    self.k = d * (2 * np.pi / wl)[:, None]
    self.ph = rng.uniform(0, 2 * np.pi, n)
    a = np.sqrt(wl / wl.max())
    self.a = a / np.sqrt((a ** 2).sum() / 2.0)

  def __call__(self, p):
    return (np.sin(p @ self.k.T + self.ph) * self.a).sum(-1)


# ------------------------------------------------------------------ geometry container -> Blender mesh
class _Geo:
  """Accumulates parts: vertices, faces (any polygon size per part), per-vertex colour 'veg_col' and float 'veg_t',
  and a material index per face."""

  def __init__(self):
    self.V, self.F, self.col, self.t, self.mat, self.smooth = [], [], [], [], [], []
    self.nv = 0

  def add(self, V, F, col, t=None, mat=0, smooth=False):
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64)
    n = len(V)
    col = np.asarray(col, np.float64)
    col = np.broadcast_to(col, (n, 3)) if col.ndim == 1 else col.reshape(n, 3)
    t = np.zeros(n) if t is None else np.broadcast_to(np.asarray(t, np.float64), (n,))
    self.V.append(V)
    self.F.append(F + self.nv)
    self.col.append(col)
    self.t.append(t)
    self.mat.append(np.full(len(F), mat, np.int32))
    self.smooth.append(np.full(len(F), smooth, bool))
    self.nv += n

  def empty(self):
    return self.nv == 0

  def transform(self, yaw, off):
    c, s_ = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    self.V = [v @ Rz.T + off for v in self.V]

  def ntris(self):
    return int(sum(len(f) * (f.shape[1] - 2) for f in self.F))


def _mesh(ctx, name, geo, mats, smooth=None):
  bpy = ctx["bpy"]
  V = np.concatenate(geo.V).astype(np.float32)
  sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in geo.F])
  loops = np.concatenate([f.ravel() for f in geo.F]).astype(np.int32)
  me = bpy.data.meshes.new(name)
  me.vertices.add(len(V))
  me.vertices.foreach_set("co", V.ravel())
  me.loops.add(len(loops))
  me.loops.foreach_set("vertex_index", loops)
  me.polygons.add(len(sizes))
  me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
  me.update(calc_edges=True)
  for m in mats:
    me.materials.append(m)
  me.polygons.foreach_set("material_index", np.concatenate(geo.mat).astype(np.int32))
  sm = np.concatenate(geo.smooth) if smooth is None else np.full(len(sizes), bool(smooth))
  me.polygons.foreach_set("use_smooth", sm)
  col = np.concatenate(geo.col).astype(np.float32)
  ca = me.attributes.new("veg_col", "FLOAT_COLOR", "POINT")
  ca.data.foreach_set("color", np.concatenate([col, np.ones((len(col), 1), np.float32)], 1).ravel())
  ta = me.attributes.new("veg_t", "FLOAT", "POINT")
  ta.data.foreach_set("value", np.concatenate(geo.t).astype(np.float32))
  me.validate(verbose=False)
  me.update()
  return me


# ------------------------------------------------------------------ primitive builders (numpy)
def _tubes(geo, paths, radii, cols, sides=6, mat=0, t_along=False):
  """Tapered tubes along polylines (parallel-transport frames). paths: list of (M,3); radii: list of (M,)."""
  ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
  ca, sa = np.cos(ang), np.sin(ang)
  for P, r, c in zip(paths, radii, cols):
    P = np.asarray(P, float)
    M = len(P)
    if M < 2:
      continue
    T = _unit(np.gradient(P, axis=0))
    N = np.empty_like(P)
    N[0] = _frame(T[0:1])[0][0]
    for i in range(1, M):
      n = N[i - 1] - (N[i - 1] @ T[i]) * T[i]
      ln = np.linalg.norm(n)
      N[i] = n / ln if ln > 1e-9 else _frame(T[i:i + 1])[0][0]
    B = np.cross(T, N)
    ring = P[:, None, :] + np.asarray(r)[:, None, None] * (ca[None, :, None] * N[:, None, :] + sa[None, :, None] * B[:, None, :])
    i = np.arange(M - 1)[:, None]
    s = np.arange(sides)[None, :]
    s2 = (s + 1) % sides
    F = np.stack([i * sides + s, i * sides + s2, (i + 1) * sides + s2, (i + 1) * sides + s], -1).reshape(-1, 4)
    t = np.repeat(np.linspace(0, 1, M), sides) if t_along else None
    geo.add(ring.reshape(-1, 3), F, c, t, mat, smooth=True)


def _leaves(geo, Pb, D, Nl, L, W, col, rng, fold=0.22, curl=0.10, mat=1):
  """Small folded diamond leaves (2 triangles each). Pb base points, D tip directions, Nl blade normals (unit)."""
  n = len(L)
  if n == 0:
    return
  S = np.cross(Nl, D)
  f = fold * rng.uniform(0.4, 1.6, n)
  mid = Pb + D * (0.45 * L)[:, None]
  lift = Nl * (f * 0.5 * W)[:, None]
  left = mid + S * (0.5 * W)[:, None] + lift
  right = mid - S * (0.5 * W)[:, None] + lift
  tip = Pb + D * L[:, None] - Nl * (curl * rng.uniform(0.3, 1.7, n) * L)[:, None]
  V = np.stack([Pb, right, tip, left], 1).reshape(-1, 3)
  o = (np.arange(n) * 4)[:, None]
  F = np.concatenate([o + np.array([0, 1, 2]), o + np.array([0, 2, 3])], 0)
  geo.add(V, F, np.repeat(np.asarray(col).reshape(n, 3), 4, 0), None, mat)


# ------------------------------------------------------------------ bushes and small trees
LEAF_BASE = {"bush": (0.022, 0.043, 0.009), "tree": (0.034, 0.048, 0.018), "clump": (0.045, 0.072, 0.024)}
C_YEL = np.array([0.072, 0.086, 0.014])      # young, sunlit yellow-green
C_GRY = np.array([0.050, 0.060, 0.042])      # dusty grey-green
C_DEAD = np.array([0.20, 0.12, 0.045])       # dead leaves
C_BARK = np.array([0.070, 0.058, 0.046])
C_DEADWOOD = np.array([0.17, 0.155, 0.135])


def _bush_geo(rng, h, w, kind="bush", leaf_density=1.0, leaf_len=None):
  """Dense shrub / small tree / low clump in local coordinates (base at the origin, z up).
  Returns (geo with material 0 = wood, 1 = leaves), canopy radius."""
  geo = _Geo()
  w2 = 0.5 * w
  if kind == "tree":
    th = h * rng.uniform(0.34, 0.42)
    cc = np.array([rng.normal(0, 0.04 * w), rng.normal(0, 0.04 * w), th + (h - th) * 0.5])
    rad = np.array([w2, w2 * rng.uniform(0.82, 0.95), (h - th) * 0.5])
    K, dz_min, cl_rng, shell, under, n_stems = int(rng.integers(13, 19)), -0.3, (0.30, 0.46), 0.11 * w, 0.30, 1
    leaf_len = leaf_len or 0.05
    spm2, z_floor, sprig_len, m = 300.0, th + 0.25, 0.22, 8
  elif kind == "clump":   # low spreading leafy herb
    cc = np.array([0.0, 0.0, h * 0.42])
    rad = np.array([w2, w2 * rng.uniform(0.65, 0.95), h * 0.5])
    K, dz_min, cl_rng, shell, under, n_stems = int(rng.integers(3, 7)), -0.15, (0.35, 0.6), 0.3 * w, 0.8, int(rng.integers(3, 6))
    leaf_len = leaf_len or 0.045
    spm2, z_floor, sprig_len, m = 170.0, 0.015, 0.11, 6
  else:
    cc = np.array([0.0, 0.0, h * 0.48])
    rad = np.array([w2, w2 * rng.uniform(0.82, 0.97), h * 0.5])
    K, dz_min, cl_rng, shell, under, n_stems = int(rng.integers(14, 20)), -0.3, (0.28, 0.44), 0.09 * w, 0.8, int(rng.integers(5, 9))
    leaf_len = leaf_len or 0.065
    spm2, z_floor, sprig_len, m = 380.0, 0.06, 0.2, 8
  # canopy clumps: a lumpy union of spheres on an ellipsoid, plus a core
  dirs = _unit(rng.normal(size=(K * 6, 3)))
  dirs = dirs[dirs[:, 2] >= dz_min][:K]
  C = cc + dirs * rad * rng.uniform(0.5, 0.78, (len(dirs), 1))
  Rk = rng.uniform(cl_rng[0], cl_rng[1], len(dirs)) * min(rad[0], rad[1], rad[2] * 1.3)
  Rk *= 1 + 0.25 * np.clip(dirs[:, 2], 0, 1)
  if kind == "bush":   # a skirt of low clumps so the foliage reaches the ground (no bare lollipop trunk)
    ks = int(rng.integers(7, 11))
    a = rng.uniform(0, 2 * np.pi) + np.arange(ks) * 2 * np.pi / ks + rng.normal(0, 0.15, ks)
    rr = rng.uniform(0.5, 0.72, ks) * w2
    sk = np.stack([rr * np.cos(a), rr * np.sin(a), rng.uniform(0.15, 0.3, ks) * h], 1)
    C = np.vstack([C, sk])
    Rk = np.append(Rk, rng.uniform(0.26, 0.36, ks) * w2)
    ki = int(rng.integers(3, 5))   # inner low clumps around the stems
    a = rng.uniform(0, 2 * np.pi, ki)
    rr = rng.uniform(0.15, 0.4, ki) * w2
    C = np.vstack([C, np.stack([rr * np.cos(a), rr * np.sin(a), rng.uniform(0.08, 0.16, ki) * h + 0.2], 1)])
    Rk = np.append(Rk, rng.uniform(0.2, 0.28, ki) * w2)
  C = np.vstack([C, cc])
  Rk = np.append(Rk, 0.6 * rad.min())
  C[:, 2] = np.maximum(C[:, 2], z_floor + Rk * 0.45)
  noise = _Waves(rng, 9, 0.25 * w, 1.0 * w)
  amp = (0.075 if kind == "clump" else 0.06) * w

  def sdf(p):
    ss, nn, ii = [], [], []
    for c0 in range(0, len(p), 40000):
      q = p[c0:c0 + 40000]
      d = np.linalg.norm(q[:, None, :] - C[None], axis=2) - Rk[None]
      i = d.argmin(1)
      ss.append(d[np.arange(len(q)), i] + amp * noise(q))
      nn.append(_unit(q - C[i]))
      ii.append(i)
    return np.concatenate(ss), np.concatenate(nn), np.concatenate(ii)

  lo = (C - Rk[:, None]).min(0) - amp
  hi = (C + Rk[:, None]).max(0) + amp
  lo[2] = max(lo[2], z_floor)
  cand = rng.uniform(lo, hi, size=(300000 if kind != "clump" else 60000, 3))
  s, nrm, idx = sdf(cand)
  shell_m = (s > -shell) & (s < 0.0)
  area = shell_m.mean() * np.prod(hi - lo) / shell
  n_sprigs = int(leaf_density * spm2 * area * (0.065 / leaf_len) ** 2 * (0.2 / sprig_len))
  wgt = np.where(shell_m, np.exp(s / (0.45 * shell)), 0.0)
  wgt *= np.where(nrm[:, 2] < -0.25, under, 1.0)
  n_sprigs = int(min(n_sprigs, (wgt > 0).sum() * 0.8))
  pick = rng.choice(len(cand), n_sprigs, replace=False, p=wgt / wgt.sum())
  A, An, As, Ai = cand[pick], nrm[pick], s[pick], idx[pick]

  # sprigs of leaves
  ns = len(A)
  Ls = sprig_len * rng.uniform(0.7, 1.3, ns)
  axis = _unit(An * 0.85 + rng.normal(0, 0.45, (ns, 3)) + UP * 0.15)
  base = A - axis * (Ls * rng.uniform(0.35, 0.65, ns))[:, None]
  e1, e2 = _frame(axis)
  j = np.arange(m)
  sj = (0.18 + 0.82 * j / (m - 1))[None, :] * Ls[:, None]
  phi = rng.uniform(0, 2 * np.pi, (ns, 1)) + j[None, :] * 2.4
  radial = np.cos(phi)[..., None] * e1[:, None, :] + np.sin(phi)[..., None] * e2[:, None, :]
  beta = rng.uniform(0.55, 1.05, (ns, m))
  beta[:, -1] = rng.uniform(0.05, 0.25, ns)
  D = _unit(axis[:, None, :] * np.cos(beta)[..., None] + radial * np.sin(beta)[..., None] + np.array([0, 0, -0.22]))
  Pb = base[:, None, :] + axis[:, None, :] * sj[..., None] + radial * 0.004
  Nl = UP * 0.7 + An[:, None, :] * 0.5 + rng.normal(0, 0.45, (ns, m, 3))
  Nl = _unit(Nl - (Nl * D).sum(-1, keepdims=True) * D)
  L = leaf_len * rng.uniform(0.7, 1.25, (ns, m)) * (1.0 - 0.3 * j / (m - 1))[None, :]
  W = L * rng.uniform(0.34, 0.5, (ns, m))
  # colours: per sprig (clustered variation) then per leaf
  c0 = np.array(LEAF_BASE[kind])
  yel = rng.beta(1.2, 4.0, ns) * 0.6 + 0.25 * np.clip(An[:, 2], 0, 1)
  gry = rng.beta(1.0, 5.0, ns) * 0.5
  depth = np.clip(-As / shell, 0, 1)
  cs = c0 * (1 - yel[:, None]) + C_YEL * yel[:, None]
  cs = cs * (1 - gry[:, None]) + C_GRY * gry[:, None]
  cs *= (np.exp(rng.normal(0, 0.2, ns)) * (1 - 0.35 * depth))[:, None]
  cl = np.repeat(cs[:, None, :], m, 1) * np.exp(rng.normal(0, 0.1, (ns, m, 1)))
  dead = rng.random((ns, m)) < 0.025
  cl[dead] = C_DEAD * np.exp(rng.normal(0, 0.25, (dead.sum(), 1)))
  _leaves(geo, Pb.reshape(-1, 3), D.reshape(-1, 3), Nl.reshape(-1, 3), L.ravel(), W.ravel(), cl.reshape(-1, 3), rng,
          mat=1)

  # wood: stems / trunk + limbs to every clump, secondary branches inside clumps, dead twigs poking out
  paths, radii, cols = [], [], []

  def wig(P, amp_):
    t = np.linspace(0, 1, len(P))[:, None]
    return P + rng.normal(0, amp_, P.shape) * np.sin(np.pi * t)

  stem_pts = []
  r_main = (0.022 if kind != "clump" else 0.006) * max(w, 0.5) ** 0.9
  if kind == "tree":
    lean = rng.normal(0, 0.06 * w, 2)
    top = np.array([lean[0], lean[1], th])
    P = wig(_bez(np.array([0, 0, -0.3]), np.array([0.3 * lean[0], 0.3 * lean[1], th * 0.45]),
                 top - np.array([0, 0, th * 0.3]), top, 12), 0.008 * w)
    r0 = 0.028 * w
    paths.append(P)
    radii.append(np.linspace(r0 * 1.3, r0 * 0.75, len(P)))
    cols.append(C_BARK * 0.8)
    order = np.argsort(-Rk)
    n_limbs = int(rng.integers(3, 6))
    limbs = []
    for k in order[:n_limbs]:
      st = P[-int(rng.integers(1, 3))]
      tgt = C[k] * np.array([0.9, 0.9, 1.0])
      Q = wig(_bez(st, st + np.array([0, 0, 0.4 * (tgt[2] - st[2])]), tgt - np.array([0, 0, 0.25]), tgt, 9), 0.015 * w)
      paths.append(Q)
      radii.append(np.linspace(r0 * 0.6, r0 * 0.22, len(Q)))
      cols.append(C_BARK)
      limbs.append(Q)
    allp = np.concatenate(limbs)
    for k in order[n_limbs:]:
      st = allp[np.linalg.norm(allp - C[k], axis=1).argmin()]
      Q = wig(_bez(st, st + 0.35 * (C[k] - st) + np.array([0, 0, 0.1]), C[k] - 0.2 * (C[k] - st), C[k], 6), 0.012 * w)
      paths.append(Q)
      radii.append(np.linspace(r0 * 0.3, r0 * 0.12, len(Q)))
      cols.append(C_BARK)
  else:
    order = np.argsort(-Rk)
    tg = [C[k] for k in order[:n_stems]]
    for k, tgt in enumerate(tg):
      b = np.array([rng.normal(0, 0.12 * w2), rng.normal(0, 0.12 * w2), -0.15 if kind != "clump" else -0.02])
      Q = wig(_bez(b, b + np.array([0, 0, 0.3 * tgt[2]]), tgt * np.array([0.55, 0.55, 0.75]), tgt, 9), 0.025 * w)
      paths.append(Q)
      radii.append(np.linspace(r_main * rng.uniform(0.6, 1.0), r_main * 0.3, len(Q)))
      cols.append(C_BARK * rng.uniform(0.8, 1.2))
      stem_pts.append(Q)
    allp = np.concatenate(stem_pts)
    for k in order[n_stems:]:
      st = allp[np.linalg.norm(allp - C[k], axis=1).argmin()]
      Q = wig(_bez(st, st + 0.3 * (C[k] - st) + np.array([0, 0, 0.1]), C[k] - 0.2 * (C[k] - st), C[k], 6), 0.02 * w)
      paths.append(Q)
      radii.append(np.linspace(r_main * 0.5, r_main * 0.2, len(Q)))
      cols.append(C_BARK)
  # secondary branches from each clump centre toward its own sprigs
  for k in range(len(C)):
    mine = np.where(Ai == k)[0]
    if len(mine) == 0:
      continue
    for q in rng.choice(mine, min(len(mine), int(rng.integers(3, 7))), replace=False):
      tgt = C[k] + 0.6 * (base[q] - C[k])
      Q = wig(np.linspace(C[k], tgt, 5), 0.03 * Rk[k])
      paths.append(Q)
      radii.append(np.linspace(r_main * 0.28, 0.0025, len(Q)))
      cols.append(C_BARK * 1.1)
  # dead bare twigs sticking out of the upper canopy
  if kind != "clump":
    up_ids = np.where(An[:, 2] > 0.1)[0]
    for q in rng.choice(up_ids, min(len(up_ids), int(rng.integers(3, 7))), replace=False):
      d = _unit(An[q] + rng.normal(0, 0.3, 3))
      st = A[q] - d * 0.35
      pts = [st]
      for _ in range(4):
        d = _unit(d + rng.normal(0, 0.35, 3))
        pts.append(pts[-1] + d * rng.uniform(0.1, 0.2))
      paths.append(np.array(pts))
      radii.append(np.linspace(0.008, 0.0015, len(pts)))
      cols.append(C_DEADWOOD * rng.uniform(0.8, 1.15))
  _tubes(geo, paths, radii, cols, sides=6 if kind != "clump" else 4, mat=0)
  return geo, float(np.linalg.norm((C - cc)[:, :2], axis=1).max() + Rk.max() * 0.6)


# ------------------------------------------------------------------ thorny shrubs
def _shrub_geo(rng, H, W, leafy=0.55):
  """Zig-zag twig tangle (Ziziphus-like scrub) with sparse tiny leaves. Material 0 twigs, 1 leaves."""
  geo = _Geo()
  paths, radii, cols = [], [], []
  LP, LD, LN = [], [], []
  stack = []
  for _ in range(int(rng.integers(10, 17))):
    th, el = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 1.35)
    d = np.array([math.cos(el) * math.cos(th), math.cos(el) * math.sin(th), math.sin(el)])
    a = 0.5 * W
    dist = 1.0 / math.sqrt((d[0] / a) ** 2 + (d[1] / a) ** 2 + (d[2] / H) ** 2)
    stack.append((np.array([rng.normal(0, 0.02), rng.normal(0, 0.02), -0.03]), d, dist * rng.uniform(0.7, 1.0),
                  rng.uniform(0.005, 0.008) * math.sqrt(max(W, 0.3)), 0))
  while stack:
    p0, d, L, r0, lev = stack.pop()
    seg = rng.uniform(0.045, 0.07) * (0.85 ** lev)
    n = max(2, int(L / seg))
    pts = [p0]
    side = 1.0 if rng.random() < 0.5 else -1.0
    for i in range(n):
      perp = _unit(np.cross(d, UP) + rng.normal(0, 0.35, 3))
      d = _unit(_rotate(d, perp, side * rng.uniform(0.18, 0.42)) + rng.normal(0, 0.06, 3) + np.array([0, 0, -0.04 * lev]))
      side = -side
      p = pts[-1] + d * seg * rng.uniform(0.75, 1.2)
      if p[2] < 0.015:
        p[2] = 0.015
        d[2] = abs(d[2])
      pts.append(p)
      frac = (i + 1) / n
      if lev < 2 and i < n - 2 and rng.random() < (0.30 if lev == 0 else 0.22):
        bd = _unit(_rotate(d, _unit(np.cross(d, rng.normal(size=3))), rng.uniform(0.5, 1.0)))
        stack.append((p.copy(), bd, L * (1 - frac) * rng.uniform(0.45, 0.85), r0 * (1 - 0.6 * frac) * 0.6, lev + 1))
      if frac > 0.3 and rng.random() < leafy:
        for _ in range(int(rng.integers(1, 4))):
          ld = _unit(_rotate(d, _unit(np.cross(d, rng.normal(size=3))), rng.uniform(0.6, 1.3)))
          LP.append(p)
          LD.append(ld)
          LN.append(_unit(UP + rng.normal(0, 0.6, 3)))
    pts = np.array(pts)
    paths.append(pts)
    radii.append(np.linspace(r0, max(r0 * 0.25, 0.0012), len(pts)))
    cols.append((np.array([0.075, 0.064, 0.054]) if lev == 0 else
                 np.array([0.15, 0.135, 0.115]) if rng.random() < 0.6 else np.array([0.13, 0.075, 0.05]))
                * rng.uniform(0.8, 1.2))
  _tubes(geo, paths, radii, cols, sides=4, mat=0)
  if LP:
    LP, LD, LN = np.array(LP), np.array(LD), np.array(LN)
    LN = _unit(LN - (LN * LD).sum(-1, keepdims=True) * LD)
    n = len(LP)
    L = rng.uniform(0.012, 0.022, n)
    col = np.array([0.068, 0.082, 0.045]) * np.exp(rng.normal(0, 0.18, (n, 1)))
    yel = rng.random(n) < 0.08
    col[yel] = np.array([0.17, 0.14, 0.05])
    _leaves(geo, LP, LD, LN, L, L * rng.uniform(0.55, 0.75, n), col, rng, fold=0.1, curl=0.05, mat=1)
  return geo


# ------------------------------------------------------------------ dry grass tufts
GRASS_PAL = {
  "straw": [(0.36, 0.25, 0.10), (0.43, 0.32, 0.16), (0.28, 0.19, 0.08)],
  "pale": [(0.47, 0.37, 0.21), (0.41, 0.31, 0.17), (0.37, 0.29, 0.18)],
  "grey": [(0.25, 0.22, 0.17), (0.30, 0.27, 0.21), (0.20, 0.17, 0.13)],
  "brown": [(0.20, 0.13, 0.06), (0.26, 0.17, 0.08), (0.30, 0.22, 0.11)],
  "greenbase": [(0.34, 0.25, 0.12), (0.40, 0.31, 0.17), (0.06, 0.09, 0.03), (0.10, 0.11, 0.04)],
}
# (height m, blades, base spread m, palette, seed-head stalks, fraction lying flat)
GRASS_VARIANTS = [
  (0.28, 110, 0.06, "straw", 0, 0.15), (0.38, 140, 0.07, "straw", 4, 0.12), (0.20, 90, 0.05, "straw", 0, 0.20),
  (0.32, 120, 0.06, "pale", 5, 0.12), (0.26, 100, 0.06, "grey", 0, 0.22), (0.45, 160, 0.09, "straw", 7, 0.10),
  (0.16, 80, 0.05, "grey", 0, 0.25), (0.30, 110, 0.06, "greenbase", 0, 0.12), (0.24, 100, 0.06, "brown", 0, 0.18),
  (0.36, 130, 0.07, "pale", 0, 0.12), (0.22, 100, 0.07, "greenbase", 0, 0.15), (0.50, 60, 0.04, "pale", 9, 0.06),
]
GRASS_P = np.array([10, 8, 10, 7, 8, 5, 7, 6, 6, 7, 5, 3], float)


def _ribbons(geo, P, w, twist, col, t, rng, mat=0):
  """Flat twisted ribbons along centrelines P (nb, M, 3) with widths w (nb, M)."""
  nb, M, _ = P.shape
  T = _unit(np.gradient(P, axis=1))
  side = np.cross(T, UP)
  bad = np.linalg.norm(side, axis=-1) < 1e-4
  side[bad] = np.array([1.0, 0.0, 0.0])
  side = _unit(side)
  side = _rotate(side, T, twist)
  V = np.stack([P - side * (0.5 * w)[..., None], P + side * (0.5 * w)[..., None]], 2)   # (nb, M, 2, 3)
  i = np.arange(M - 1)[None, :, None]
  b = (np.arange(nb) * M * 2)[:, None, None]
  F = np.concatenate([b + i * 2, b + i * 2 + 1, b + i * 2 + 3, b + i * 2 + 2], -1).reshape(-1, 4)
  geo.add(V.reshape(-1, 3), F, np.repeat(np.repeat(col[:, None, :], M, 1)[:, :, None, :], 2, 2).reshape(-1, 3),
          np.repeat(np.broadcast_to(t, (nb, M))[:, :, None], 2, 2).ravel(), mat, smooth=True)


def _grass_geo(rng, H, nb, spread, pal, n_heads, flat_frac):
  geo = _Geo()
  M = 6
  s = np.linspace(0.0, 1.0, M)
  th = rng.uniform(0, 2 * np.pi, nb)
  rb = spread * np.sqrt(rng.uniform(0, 1, nb))
  base = np.stack([rb * np.cos(th), rb * np.sin(th), np.zeros(nb)], 1)
  lean = np.clip(rng.uniform(0.0, 0.5, nb) + 0.55 * rb / spread, 0, 1)
  elev = np.radians(np.clip(88 - 55 * lean ** 1.2 + rng.normal(0, 6, nb), 25, 89))
  flat = rng.random(nb) < flat_frac
  elev[flat] = np.radians(rng.uniform(4, 20, flat.sum()))
  L = H * rng.uniform(0.45, 1.12, nb)
  L[flat] *= 0.8
  droop = rng.uniform(0.1, 0.6, nb) * (1.3 - np.sin(elev))
  hor = np.stack([np.cos(th), np.sin(th), np.zeros(nb)], 1)
  ce, se = np.cos(elev)[:, None, None], np.sin(elev)[:, None, None]
  S = s[None, :, None]
  P = base[:, None, :] + L[:, None, None] * (hor[:, None, :] * (ce * S + 0.2 * droop[:, None, None] * S ** 2)
                                              + UP * (se * S - droop[:, None, None] * S ** 2))
  # some blades broken: they fold down past a kink
  kink = rng.random(nb) < 0.14
  for b in np.where(kink)[0]:
    k = int(rng.integers(2, 4))
    dirk = _unit(hor[b] * rng.uniform(0.4, 1.0) + np.array([0, 0, -rng.uniform(0.5, 1.2)]))
    seg = L[b] / (M - 1)
    for q in range(k + 1, M):
      P[b, q] = P[b, q - 1] + dirk * seg
  P[..., 2] = np.maximum(P[..., 2], 0.004 + 0.002 * S[..., 0])
  wb = rng.uniform(0.0018, 0.0042, nb)
  w = wb[:, None] * (1 - 0.88 * s[None, :] ** 1.3)
  twist = rng.uniform(0, np.pi, nb)[:, None] + rng.uniform(-1.5, 1.5, nb)[:, None] * s[None, :]
  palc = np.array(GRASS_PAL[pal])
  col = palc[rng.integers(0, len(palc), nb)] * np.exp(rng.normal(0, 0.14, (nb, 1)))
  if pal == "greenbase":   # green blades are the short young ones in the middle
    young = rb < spread * 0.6
    col[young & (rng.random(nb) < 0.6)] = np.array([0.07, 0.10, 0.032]) * np.exp(rng.normal(0, 0.15, 1))
  _ribbons(geo, P, w, twist, col, s[None, :], rng, mat=0)
  if n_heads:   # seed-head stalks above the tuft (Cenchrus-like fuzzy spikes)
    nh = n_heads
    th2 = rng.uniform(0, 2 * np.pi, nh)
    lean2 = rng.uniform(0.0, 0.35, nh)
    Lh = H * rng.uniform(1.05, 1.5, nh)
    d = _unit(np.stack([np.cos(th2) * lean2, np.sin(th2) * lean2, np.ones(nh)], 1))
    b2 = np.stack([rng.normal(0, spread * 0.4, nh), rng.normal(0, spread * 0.4, nh), np.zeros(nh)], 1)
    Mh = 8
    sh = np.linspace(0, 1, Mh)
    Ph = b2[:, None, :] + d[:, None, :] * (Lh[:, None] * sh[None, :])[..., None]
    Ph += np.array([0, 0, -1.0])[None, None, :] * (0.08 * Lh[:, None] * lean2[:, None] * sh[None, :] ** 2)[..., None]
    head = sh >= 0.8
    wh = np.where(head[None, :], rng.uniform(0.006, 0.009, (nh, 1)) * np.sin(np.pi * np.clip((sh[None, :] - 0.74) / 0.27, 0, 1)) + 0.0012, 0.0013)
    hc = np.array([[0.40, 0.31, 0.22], [0.33, 0.26, 0.24], [0.45, 0.38, 0.27]])[rng.integers(0, 3, nh)]
    tw = rng.uniform(0, np.pi, nh)[:, None] + 0 * sh[None, :]
    _ribbons(geo, Ph, wh, tw, hc, sh[None, :], rng, mat=0)
    _ribbons(geo, Ph, np.where(head[None, :], wh, 0.0006), tw + np.pi / 2, hc, sh[None, :], rng, mat=0)
  return geo


def _meadow_geo(rng, R, nb, H):
  """A mat of short dry meadow grass (no single centre): blades spread over a disc, shorter and sparser toward
  the rim so neighbouring mats blend into a continuous cover."""
  geo = _Geo()
  M = 4
  s = np.linspace(0.0, 1.0, M)
  u = rng.uniform(0, 1, nb)
  r = R * np.sqrt(u)
  th = rng.uniform(0, 2 * np.pi, nb)
  keep = rng.random(nb) > 0.55 * u   # feathered edge
  r, th = r[keep], th[keep]
  nb = len(r)
  base = np.stack([r * np.cos(th), r * np.sin(th), np.zeros(nb)], 1)
  az = rng.uniform(0, 2 * np.pi, nb)
  elev = np.radians(rng.uniform(30, 86, nb))
  L = H * rng.uniform(0.45, 1.35, nb) * (1 - 0.4 * (r / R) ** 2)
  droop = rng.uniform(0.05, 0.45, nb) * (1.3 - np.sin(elev))
  hor = np.stack([np.cos(az), np.sin(az), np.zeros(nb)], 1)
  ce, se = np.cos(elev)[:, None, None], np.sin(elev)[:, None, None]
  S = s[None, :, None]
  P = base[:, None, :] + L[:, None, None] * (hor[:, None, :] * (ce * S + 0.2 * droop[:, None, None] * S ** 2)
                                              + UP * (se * S - droop[:, None, None] * S ** 2))
  P[..., 2] = np.maximum(P[..., 2], 0.003 + 0.002 * S[..., 0])
  w = rng.uniform(0.0012, 0.0028, nb)[:, None] * (1 - 0.85 * s[None, :] ** 1.3)
  twist = rng.uniform(0, np.pi, nb)[:, None] + rng.uniform(-1.2, 1.2, nb)[:, None] * s[None, :]
  pal = np.array(GRASS_PAL["straw"] * 3 + GRASS_PAL["pale"] + GRASS_PAL["grey"] + [(0.07, 0.095, 0.03)])
  col = pal[rng.integers(0, len(pal), nb)] * np.exp(rng.normal(0, 0.14, (nb, 1)))
  _ribbons(geo, P, w, twist, col, s[None, :], rng)
  return geo


def _thatch_geo(rng, n, R):
  """Fallen dry straw lying on the ground around a point: short, nearly flat, crossing blades."""
  geo = _Geo()
  M = 4
  s = np.linspace(0.0, 1.0, M)
  r = R * np.sqrt(rng.uniform(0, 1, n))
  th = rng.uniform(0, 2 * np.pi, n)
  base = np.stack([r * np.cos(th), r * np.sin(th), np.full(n, 0.003)], 1)
  az = rng.uniform(0, 2 * np.pi, n)
  el = np.radians(rng.uniform(1, 14, n))
  d = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], 1)
  L = rng.uniform(0.05, 0.17, n)
  bend = rng.normal(0, 0.25, n)
  side = np.stack([-np.sin(az), np.cos(az), np.zeros(n)], 1)
  P = base[:, None, :] + d[:, None, :] * (L[:, None] * s[None, :])[..., None] + side[:, None, :] * (
    bend[:, None] * L[:, None] * s[None, :] ** 2)[..., None]
  P[..., 2] = np.maximum(P[..., 2] - 0.02 * s[None, :] ** 2 * (L[:, None] / 0.17), 0.003)
  w = rng.uniform(0.0018, 0.0035, n)[:, None] * (1 - 0.6 * s[None, :])
  pal = np.array(GRASS_PAL["straw"] + GRASS_PAL["pale"] + GRASS_PAL["grey"])
  col = pal[rng.integers(0, len(pal), n)] * np.exp(rng.normal(0, 0.15, (n, 1)))
  _ribbons(geo, P, w, np.full((n, 1), np.pi / 2) + rng.normal(0, 0.3, (n, 1)), col, 0.55 + 0.45 * s[None, :], rng)
  return geo


# ------------------------------------------------------------------ materials
def _sock(node, ident, out=False):
  for s in (node.outputs if out else node.inputs):
    if s.identifier == ident:
      return s
  return (node.outputs if out else node.inputs)[ident]


def _math(N, L, op, a, b=None, c=None):
  n = N.new("ShaderNodeMath")
  n.operation = op
  for k, v in enumerate((a, b, c)):
    if v is None:
      continue
    if isinstance(v, (int, float)):
      n.inputs[k].default_value = v
    else:
      L.new(v, n.inputs[k])
  return n.outputs[0]


def _mix_rgb(N, L, fac, a, b, blend="MIX"):
  n = N.new("ShaderNodeMix")
  n.data_type = "RGBA"
  n.blend_type = blend
  for sock, v in ((_sock(n, "Factor_Float"), fac), (_sock(n, "A_Color"), a), (_sock(n, "B_Color"), b)):
    if isinstance(v, (int, float)):
      sock.default_value = v
    elif isinstance(v, tuple):
      sock.default_value = v
    else:
      L.new(v, sock)
  return _sock(n, "Result_Color", out=True)


def _material(ctx, name, transl=0.0, rough=0.5, spec=0.5, under=0.0, jitter=(0.03, 0.25), t_grad=None, bump=0.0,
              sheen=0.0, value=1.0):
  """Principled + (optional) Translucent, base colour from the 'veg_col' attribute with per-instance jitter.
  under: paler undersides (backfacing). t_grad: (base, tip) value multipliers along 'veg_t' (grass blades)."""
  bpy = ctx["bpy"]
  m = bpy.data.materials.new(PFX + name)
  m.use_nodes = True
  N, L = m.node_tree.nodes, m.node_tree.links
  out = N["Material Output"]
  bsdf = N["Principled BSDF"]
  at = N.new("ShaderNodeAttribute")
  at.attribute_type = "GEOMETRY"
  at.attribute_name = "veg_col"
  col = at.outputs["Color"]
  oi = N.new("ShaderNodeObjectInfo")
  hsv = N.new("ShaderNodeHueSaturation")
  L.new(_math(N, L, "MULTIPLY_ADD", oi.outputs["Random"], jitter[0], 0.5 - jitter[0] / 2), hsv.inputs["Hue"])
  L.new(_math(N, L, "MULTIPLY_ADD", oi.outputs["Random"], jitter[1] * value, (1.0 - jitter[1] / 2) * value),
        hsv.inputs["Value"])
  L.new(_math(N, L, "MULTIPLY_ADD", oi.outputs["Random"], 0.2, 0.9), hsv.inputs["Saturation"])
  L.new(col, hsv.inputs["Color"])
  col = hsv.outputs["Color"]
  if t_grad is not None:
    ta = N.new("ShaderNodeAttribute")
    ta.attribute_type = "GEOMETRY"
    ta.attribute_name = "veg_t"
    g = _math(N, L, "POWER", ta.outputs["Fac"], 0.7)
    g = _math(N, L, "MULTIPLY_ADD", g, t_grad[1] - t_grad[0], t_grad[0])
    cg = N.new("ShaderNodeCombineColor")
    for k in range(3):
      L.new(g, cg.inputs[k])
    col = _mix_rgb(N, L, 1.0, col, cg.outputs["Color"], "MULTIPLY")
  if under > 0:
    geo = N.new("ShaderNodeNewGeometry")
    paler = _mix_rgb(N, L, 1.0, col, (1.35, 1.38, 1.25, 1.0), "MULTIPLY")
    col = _mix_rgb(N, L, 0.0, col, paler)
    L.new(_math(N, L, "MULTIPLY", geo.outputs["Backfacing"], under), col.node.inputs[0])
  L.new(col, bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = rough
  bsdf.inputs["Specular IOR Level"].default_value = spec
  if sheen > 0:
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.6
  if bump > 0:
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 30.0
    nz.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = 0.01
    L.new(nz.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
  surf = bsdf.outputs["BSDF"]
  if transl > 0:
    tr = N.new("ShaderNodeBsdfTranslucent")
    L.new(_mix_rgb(N, L, 1.0, col, (1.7, 1.9, 0.9, 1.0), "MULTIPLY"), tr.inputs["Color"])
    ms = N.new("ShaderNodeMixShader")
    ms.inputs["Fac"].default_value = transl
    L.new(surf, ms.inputs[1])
    L.new(tr.outputs["BSDF"], ms.inputs[2])
    surf = ms.outputs["Shader"]
  L.new(surf, out.inputs["Surface"])
  return m


def _materials(ctx, cfg):
  v, lv, gv = float(cfg["value"]), float(cfg["value"]) * float(cfg["leaf_value"]), float(cfg["value"]) * float(cfg["grass_value"])
  return dict(
    leaf=_material(ctx, "leaf", transl=0.25, rough=0.62, spec=0.25, under=0.55, jitter=(0.025, 0.25), value=lv),
    leaf_shrub=_material(ctx, "leaf_shrub", transl=0.2, rough=0.55, spec=0.4, under=0.5, jitter=(0.03, 0.3), sheen=0.3,
                         value=lv),
    wood=_material(ctx, "wood", rough=0.85, spec=0.3, jitter=(0.02, 0.3), bump=0.4, value=v),
    grass=_material(ctx, "grass", transl=0.22, rough=0.6, spec=0.35, jitter=(0.035, 0.3), t_grad=(0.5, 1.15), sheen=0.15,
                    value=gv),
    litter=_material(ctx, "litter", transl=0.05, rough=0.8, spec=0.3, under=0.3, jitter=(0.03, 0.3), value=v),
  )


# ------------------------------------------------------------------ scene probes (ground, obstacles, cameras)
def _volume_only(ob):
  mats = [s.material for s in getattr(ob, "material_slots", []) if s.material]
  if not mats:
    return False
  for m in mats:
    if not m.use_nodes or m.node_tree is None:
      return False
    outs = [n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL"]
    if not outs or any(o.inputs["Surface"].is_linked for o in outs):
      return False
  return True


def _skip_name(nm):
  if nm.startswith(PFX + "debug_"):
    return False
  return nm.startswith(PFX) or nm.startswith(("g1_", "bat_", "torso_track", "aim_", "cam_", "shaft_volume"))


class _Ground:
  """Ray casts straight down onto the large mesh objects of the scene (the ground ring or a terrain module's mesh,
  the fort hill). Returns the highest hit."""

  def __init__(self, ctx, cfg):
    from mathutils.bvhtree import BVHTree
    bpy, RIM = ctx["bpy"], ctx["RIM"]
    self.V = ctx["Vector"]
    dg = bpy.context.evaluated_depsgraph_get()
    self.items, self.names = [], set()
    rng = np.random.default_rng(12345)
    skipped = []
    for ob in ctx["scene"].objects:
      if ob.type != "MESH" or ob.hide_render or _skip_name(ob.name) or _volume_only(ob):
        continue
      ev = ob.evaluated_get(dg)
      M = ev.matrix_world
      bb = np.array([list(M @ self.V(c)) for c in ev.bound_box])
      ext = bb.max(0) - bb.min(0)
      if (max(ext[0], ext[1]) < cfg["ground_min_extent"] or ext[2] > 0.5 * max(ext[0], ext[1])
          or bb[:, 2].min() > RIM + 3.0 or bb[:, 2].max() < RIM - 3.0):
        continue   # small props, tall walls, things far above or below the rim
      bvh = BVHTree.FromObject(ev, dg)
      Mi = M.inverted()
      d = (Mi.to_3x3() @ self.V((0.0, 0.0, -1.0))).normalized()
      xy = rng.uniform(bb.min(0)[:2], bb.max(0)[:2], (48, 2))
      cover = np.mean([bvh.ray_cast(Mi @ self.V((px, py, bb[:, 2].max() + 1.0)), d)[0] is not None for px, py in xy])
      if cover < cfg["ground_min_cover"]:   # sparse things over a large area (tree crowns, boulder fields)
        skipped.append("%s (%.0f%%)" % (ob.name, 100 * cover))
        continue
      self.items.append((ob.name, bvh, M.copy(), Mi, M.to_3x3().inverted().transposed()))
      self.names.add(ob.name)
    self.z_top = RIM + 60.0
    self.RIM = RIM
    _log("ground meshes:", sorted(self.names) or "none found, assuming flat ground at the rim",
         "| large but sparse, not ground:", skipped)

  def hit(self, x, y):
    if not self.items:
      return (self.RIM, 0.0, 0.0, 1.0, "")
    best = None
    for name, bvh, M, Mi, Mn in self.items:
      o = Mi @ self.V((x, y, self.z_top))
      d = (Mi.to_3x3() @ self.V((0.0, 0.0, -1.0))).normalized()
      loc, nrm, _, _ = bvh.ray_cast(o, d)
      if loc is None:
        continue
      w = M @ loc
      if best is None or w.z > best[0]:
        n = (Mn @ nrm).normalized()
        if n.z < 0:
          n = -n
        best = (w.z, n.x, n.y, n.z, name)
    return best


class _Obstacles:
  """Everything near ground level that plants must not intersect: small props as boxes, large ones (parapet ring,
  walls) as BVH trees in world space."""

  def __init__(self, ctx, cfg, ground_names, region_c, region_r):
    from mathutils.bvhtree import BVHTree
    bpy, RIM = ctx["bpy"], ctx["RIM"]
    V = ctx["Vector"]
    self.V = V
    dg = bpy.context.evaluated_depsgraph_get()
    boxes, self.big = [], []
    soft = tuple(t.lower() for t in cfg["soft_names"])
    n_soft = 0
    for inst in dg.object_instances:
      ob = inst.object
      if ob.type not in ("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"):
        continue
      orig = ob.original
      nm = orig.name
      low = nm.lower()
      if any(t in low for t in soft):
        n_soft += 1
        continue
      if _skip_name(nm) or orig.hide_render or _volume_only(orig):
        continue
      if nm in ground_names and not inst.is_instance:
        continue
      Mw = inst.matrix_world
      Ma = np.array(Mw)
      bb = np.array([list(c) for c in ob.bound_box]) @ Ma[:3, :3].T + Ma[:3, 3]
      lo, hi = bb.min(0), bb.max(0)
      if lo[2] > RIM + 4.0 or hi[2] < RIM - 0.4:
        continue
      if np.hypot(*(np.clip(region_c, lo[:2], hi[:2]) - region_c)) > region_r:
        continue
      diag = float(np.hypot(*(hi - lo)[:2]))
      if diag <= 6.0 or inst.is_instance or ob.type != "MESH":
        if diag < 0.08 or diag > 60.0:
          continue
        sh = 0.12 * (hi - lo)   # rocks are round: shrink the box a little
        boxes.append(np.r_[lo[:2] + sh[:2], lo[2], hi[:2] - sh[:2], hi[2]])
      else:
        try:
          bvh = BVHTree.FromObject(orig, dg)
        except Exception as e:
          _log("obstacle %s: no BVH (%s), using its box" % (nm, e))
          boxes.append(np.r_[lo, hi])
          continue
        sc = min(abs(x) for x in Mw.to_scale()) or 1.0
        self.big.append((nm, bvh, Mw.inverted(), sc))
    self.boxes = np.array(boxes).reshape(-1, 6)
    _log("obstacles: %d boxes, %d large, %d soft instances ignored; large:" % (len(self.boxes), len(self.big), n_soft),
         [b[0] for b in self.big][:12])

  def box_hit(self, x, y, z0, h, r_core, r_full, h_low):
    """True if a small obstacle sits in the plant's stem core (r_core, anything above the ground) or, within its
    canopy radius r_full, rises above the plant's lowest foliage (z0 + h_low). Plants grow over low stones."""
    if len(self.boxes) == 0:
      return False
    B = self.boxes

    def ov(r):
      return (x + r > B[:, 0]) & (x - r < B[:, 3]) & (y + r > B[:, 1]) & (y - r < B[:, 4]) & (B[:, 2] < z0 + h)
    core = ov(r_core) & (B[:, 5] > z0 + 0.02)
    full = ov(r_full) & (B[:, 5] > z0 + h_low)
    return bool(core.any() or full.any())

  def big_hit(self, x, y, z0, h, r_core, r_full, h_low):
    for nm, bvh, Mi, sc in self.big:
      for z, r in ((z0 + 0.05, r_core), (z0 + max(h_low, 0.05), r_full), (z0 + 0.5 * h, r_full), (z0 + h, r_full)):
        loc, _, _, _ = bvh.find_nearest(Mi @ self.V((x, y, z)), r / sc)
        if loc is not None:
          return True
    return False


def _camera_points(ctx):
  pts = []
  for s_ in ctx["shots"]:
    p0 = np.array(s_["pos"], float)
    p1 = np.array(s_.get("pos_end", s_["pos"]), float)
    for u in np.linspace(0, 1, 16):
      pts.append((1 - u) * p0 + u * p1)
  return np.array(pts).reshape(-1, 3)


# ------------------------------------------------------------------ placement
class _Placer:
  def __init__(self, ctx, cfg):
    self.ctx, self.cfg = ctx, cfg
    self.CX, self.CY, self.R, self.RIM = ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
    self.ground = _Ground(ctx, cfg)
    fa = math.radians(ctx["PIT"].get("fort_azimuth", 150.0))
    self.fort_az = fa
    self.foot_r = cfg["fort_foot_r"] or self._find_foot(ctx, cfg)
    region_r = max(cfg["r_max"] + 15.0, self.foot_r + 15.0)
    self.obst = _Obstacles(ctx, cfg, self.ground.names, np.array([self.CX, self.CY]), region_r)
    self.cams = _camera_points(ctx)
    self.taken = []          # (x, y, radius) of placed bushes/shrubs, avoided by later plants
    self.scattered = []      # (name, xyz, radius) per instanced category, for the final check
    rt = ctx["robot_top_xy"]
    self.rbox = (rt.min(0), rt.max(0)) if len(rt) else None
    self.max_tan = math.tan(math.radians(cfg["max_slope_deg"]))

  def _find_foot(self, ctx, cfg):
    """Distance from the pit centre to the foot of the fort hill: where the ground first gets steeper than
    foot_slope, marching out along the fort azimuth (median of five bearings)."""
    D = float(ctx["PIT"].get("fort_distance", 75.0))
    found = []
    for da in (-12.0, -6.0, 0.0, 6.0, 12.0):
      a = self.fort_az + math.radians(da)
      rs = np.arange(cfg["r_min"], D + 10.0, 1.0)
      z = np.array([(self.ground.hit(self.CX + r * math.cos(a), self.CY + r * math.sin(a)) or (np.nan,))[0] for r in rs])
      slope = (z[3:] - z[:-3]) / 3.0
      k = np.where(slope > cfg["foot_slope"])[0]
      if len(k):
        found.append(rs[k[0]] - 1.0)
    r = float(np.median(found)) if found else D - 10.0
    _log("fort hill foot at %.1f m from the pit centre (%s)" % (r, "found on %d of 5 bearings" % len(found)
                                                                 if found else "not found, fort_distance - 10"))
    return r

  def ok_cheap(self, x, y, rad, h):
    cfg = self.cfg
    if math.hypot(x - self.CX, y - self.CY) - rad < self.R + cfg["pit_clear"]:
      return False
    m = cfg["robot_margin"] + rad
    if self.rbox is not None:
      lo, hi = self.rbox
      if lo[0] - m <= x <= hi[0] + m and lo[1] - m <= y <= hi[1] + m and self.ctx["near_robot"](x, y, m):
        return False
    c = self.cams
    dh = np.hypot(c[:, 0] - x, c[:, 1] - y)
    if np.any((dh < cfg["camera_clear"] + rad) & (c[:, 2] < self.RIM + h + 1.5)):
      return False
    return True

  def drop(self, x, y, rad, h, n_probe=0):
    """Ground height and normal at (x, y); with n_probe > 0 also checks a ring of radius rad*0.6 and returns the
    lowest height (so a wide plant never floats). None if no ground, too steep or too high."""
    g = self.ground.hit(x, y)
    if g is None:
      return None
    z, nx, ny, nz, _ = g
    if nz < 1.0 / math.sqrt(1.0 + self.max_tan ** 2) or z > self.RIM + self.cfg["max_rise"] or z < self.RIM - 3.0:
      return None
    zmin, zmax = z, z
    for k in range(n_probe):
      a = 2 * math.pi * k / n_probe
      gg = self.ground.hit(x + 0.6 * rad * math.cos(a), y + 0.6 * rad * math.sin(a))
      if gg is None:
        return None
      zmin, zmax = min(zmin, gg[0]), max(zmax, gg[0])
    if n_probe and (zmax - zmin) > max(0.35, 0.5 * rad * self.max_tan):
      return None
    return zmin, np.array([nx, ny, nz])

  def clear_of_props(self, x, y, z, h, clear):
    """clear = (r_core, r_full, h_low): stem core radius, canopy radius, height of the lowest foliage."""
    r_core, r_full, h_low = clear
    if self.obst.box_hit(x, y, z, h, r_core, r_full, h_low):
      return False
    if self.obst.big_hit(x, y, z, h, r_core, r_full, h_low):
      return False
    for (tx, ty, tr) in self.taken:
      if math.hypot(x - tx, y - ty) < tr + r_full:
        return False
    return True


def _band_weight(cfg, az_deg, r):
  a0, a1, soft = cfg["az_min"], cfg["az_max"], max(cfg["az_soft"], 1e-3)
  az = np.mod(az_deg - a0, 360.0)
  span = np.mod(a1 - a0, 360.0)
  outside = np.where(az <= span, 0.0, np.minimum(az - span, 360.0 - az))
  wa = np.exp(-(outside / soft) ** 2)
  wr = np.where(r < cfg["r_min"], 0.0, np.where(r > cfg["r_max"], np.exp(-((r - cfg["r_max"]) / 6.0) ** 2), 1.0))
  return wa * wr


def _sample_band(rng, cfg, ctx, n, patch):
  """Candidates (x, y) over the band (area-uniform), thinned by the band weight and a patchy density."""
  a0 = cfg["az_min"] - 2.2 * cfg["az_soft"]
  span = np.mod(cfg["az_max"] - cfg["az_min"], 360.0) + 4.4 * cfg["az_soft"]
  r0, r1 = cfg["r_min"], cfg["r_max"] + 12.0
  out = []
  have = 0
  for _ in range(60):
    m = max(4 * (n - have), 2000)
    r = np.sqrt(rng.uniform(r0 * r0, r1 * r1, m))
    az = a0 + rng.uniform(0, span, m)
    x = ctx["CX"] + r * np.cos(np.radians(az))
    y = ctx["CY"] + r * np.sin(np.radians(az))
    w = _band_weight(cfg, az, r) * patch(x, y)
    keep = rng.random(m) < w
    out.append(np.stack([x[keep], y[keep]], 1))
    have += keep.sum()
    if have >= 3 * n:
      break
  return np.concatenate(out)


def _sample_foot(rng, cfg, ctx, P, n, patch):
  out = []
  for _ in range(40):
    m = max(6 * n, 500)
    r = P.foot_r + rng.normal(0, 3.5, m)
    az = P.fort_az + np.radians(rng.uniform(-cfg["fort_foot_spread"], cfg["fort_foot_spread"], m))
    x = ctx["CX"] + r * np.cos(az)
    y = ctx["CY"] + r * np.sin(az)
    keep = rng.random(m) < patch(x, y)
    out.append(np.stack([x[keep], y[keep]], 1))
    if sum(len(o) for o in out) >= 3 * n:
      break
  return np.concatenate(out)


def _patch_fn(rng, lo, hi, floor):
  wv = _Waves(rng, 10, 4.0, 22.0, dim=2)

  def f(x, y):
    return floor + (1 - floor) * _smooth(lo, hi, wv(np.stack([x, y], -1)))
  return f


def _euler_on_normal(nrm, yaw, k):
  """Euler XYZ that yaws by `yaw` and tilts +Z a fraction k of the way to the ground normal."""
  n = _unit(UP + k * (nrm - UP))
  c, s = np.cos(-yaw), np.sin(-yaw)
  nx, ny, nz = c * n[..., 0] - s * n[..., 1], s * n[..., 0] + c * n[..., 1], n[..., 2]
  a = -np.arcsin(np.clip(ny, -1, 1))
  b = np.arcsin(np.clip(nx / np.maximum(np.cos(a), 1e-6), -1, 1))
  return np.stack([a, b, yaw], -1)


def _scatter_points(P, cand, n, rad, h, spacing, clear):
  """Filters candidates in order; returns (xyz (k,3), normals (k,3))."""
  ctx = P.ctx
  out, nrms = [], []
  grid = {}
  cs = max(spacing, 1e-3)
  for x, y in cand:
    if len(out) >= n:
      break
    if not P.ok_cheap(x, y, rad, h):
      continue
    key = (int(math.floor(x / cs)), int(math.floor(y / cs)))
    near = False
    for dx in (-1, 0, 1):
      for dy in (-1, 0, 1):
        for (qx, qy) in grid.get((key[0] + dx, key[1] + dy), ()):
          if (qx - x) ** 2 + (qy - y) ** 2 < spacing * spacing:
            near = True
    if near:
      continue
    d = P.drop(x, y, rad, h)
    if d is None:
      continue
    z, nrm = d
    if not P.clear_of_props(x, y, z, h, clear):
      continue
    grid.setdefault(key, []).append((x, y))
    out.append((x, y, z))
    nrms.append(nrm)
  return np.array(out).reshape(-1, 3), np.array(nrms).reshape(-1, 3)


# ------------------------------------------------------------------ Blender objects
def _proto_collection(ctx, name, geos, mats, smooth=None):
  bpy = ctx["bpy"]
  coll = bpy.data.collections.new(PFX + name + "_protos")   # not linked to the scene: only instanced
  for k, g in enumerate(geos):
    me = _mesh(ctx, "%s%s_proto_%02d" % (PFX, name, k), g, mats, smooth)
    ob = bpy.data.objects.new("%s%s_proto_%02d" % (PFX, name, k), me)
    coll.objects.link(ob)
  return coll


def _instancer(ctx, name, coll, xyz, variant, rot, scl):
  bpy = ctx["bpy"]
  me = bpy.data.meshes.new(PFX + name + "_points")
  me.vertices.add(len(xyz))
  me.vertices.foreach_set("co", xyz.astype(np.float32).ravel())
  a = me.attributes.new("veg_variant", "INT", "POINT")
  a.data.foreach_set("value", variant.astype(np.int32))
  a = me.attributes.new("veg_rot", "FLOAT_VECTOR", "POINT")
  a.data.foreach_set("vector", rot.astype(np.float32).ravel())
  a = me.attributes.new("veg_scale", "FLOAT_VECTOR", "POINT")
  a.data.foreach_set("vector", scl.astype(np.float32).ravel())
  ob = ctx["new_obj"](PFX + name, me)
  ng = bpy.data.node_groups.new(PFX + name + "_scatter", "GeometryNodeTree")
  ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
  ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
  N, L = ng.nodes, ng.links
  gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
  iop = N.new("GeometryNodeInstanceOnPoints")
  ci = N.new("GeometryNodeCollectionInfo")
  ci.inputs["Collection"].default_value = coll
  ci.inputs["Separate Children"].default_value = True
  ci.inputs["Reset Children"].default_value = True
  iop.inputs["Pick Instance"].default_value = True

  def named(nm, dt):
    n_ = N.new("GeometryNodeInputNamedAttribute")
    n_.data_type = dt
    n_.inputs["Name"].default_value = nm
    return n_.outputs["Attribute"]

  L.new(gi.outputs[0], iop.inputs["Points"])
  L.new(ci.outputs["Instances"], iop.inputs["Instance"])
  L.new(named("veg_variant", "INT"), iop.inputs["Instance Index"])
  rot_src = named("veg_rot", "FLOAT_VECTOR")
  try:
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(rot_src, e2r.inputs[0])
    L.new(e2r.outputs[0], iop.inputs["Rotation"])
  except RuntimeError:
    L.new(rot_src, iop.inputs["Rotation"])
  L.new(named("veg_scale", "FLOAT_VECTOR"), iop.inputs["Scale"])
  L.new(iop.outputs["Instances"], go.inputs[0])
  mod = ob.modifiers.new("scatter", "NODES")
  mod.node_group = ng
  return ob


# ------------------------------------------------------------------ main
def _anchor_xy(ctx, cfg):
  """World xy for the main bush: `dist` m from the camera, on the screen column of the robot's torso + dx."""
  an = cfg.get("anchor")
  if not an or ctx["task"] != an.get("task", "hero"):
    return None
  from bpy_extras.object_utils import world_to_camera_view
  bpy, scene, V = ctx["bpy"], ctx["scene"], ctx["Vector"]
  f = int(an.get("frame", 300))
  cam, best = None, -1
  for mk in scene.timeline_markers:
    if mk.camera is not None and best < mk.frame <= f:
      cam, best = mk.camera, mk.frame
  cam = cam or scene.camera
  if cam is None:
    return None
  old = scene.frame_current
  scene.frame_set(f)
  try:
    dg = bpy.context.evaluated_depsgraph_get()
    ce = cam.evaluated_get(dg)
    M = ce.matrix_world.copy()
    tor = ctx["torso_track"].evaluated_get(dg).matrix_world.translation.copy()
    sx = world_to_camera_view(scene, ce, tor).x
  finally:
    scene.frame_set(old)
  sx = min(max(sx + an.get("dx", -0.15), 0.08), 0.92)
  d = M.to_3x3() @ V(((sx - 0.5) * cam.data.sensor_width / cam.data.lens, 0.0, -1.0))
  dxy = np.array([d.x, d.y]) / max(math.hypot(d.x, d.y), 1e-9)
  p = np.array([M.translation.x, M.translation.y]) + float(an.get("dist", 17.0)) * dxy
  _log("anchor: camera %s at frame %d, robot screen x %.2f -> bush at screen x %.2f, world (%.2f, %.2f)" % (
    cam.name, f, sx - an.get("dx", -0.15), sx, p[0], p[1]))
  return p


def _bush_specs(cfg, ctx, P):
  specs = [dict(b) for b in (cfg["bushes"] if cfg["bushes"] is not None else DEFAULT_BUSHES)]
  a = _anchor_xy(ctx, cfg) if specs else None
  if a is not None:
    specs[0]["az"] = math.degrees(math.atan2(a[1] - ctx["CY"], a[0] - ctx["CX"]))
    specs[0]["r"] = math.hypot(a[0] - ctx["CX"], a[1] - ctx["CY"])
  if cfg["fort_foot"]:
    rng = np.random.default_rng(cfg["seed"] + 91)
    for k in range(int(cfg["fort_foot_bushes"])):
      specs.append(dict(az=math.degrees(P.fort_az) + rng.uniform(-14, 14), r=P.foot_r + rng.uniform(-2, 2),
                        h=rng.uniform(2.2, 2.9), w=rng.uniform(2.6, 3.4), kind="bush", seed=50 + k))
  return specs


def _place_bushes(ctx, cfg, P, mats):
  out = []
  for k, b in enumerate(_bush_specs(cfg, ctx, P)):
    rng = np.random.default_rng(cfg["seed"] * 1000 + int(b.get("seed", k)))
    h, w = float(b["h"]), float(b["w"])
    t0 = time.time()
    geo, crad = _bush_geo(rng, h, w, b.get("kind", "bush"), cfg["leaf_density"])
    rad = max(0.5 * w, crad)
    spot = None
    why = {"pit/robot/camera": 0, "ground missing/steep/uneven": 0, "props": 0}
    for ring in range(0, 7):   # search outward for a free, flat spot near the requested one
      for j in range(max(1, ring * 6)):
        a = math.radians(b["az"])
        dx, dy = 0.0, 0.0
        if ring:
          t = 2 * math.pi * j / (ring * 6)
          dx, dy = 0.8 * ring * math.cos(t), 0.8 * ring * math.sin(t)
        x = ctx["CX"] + b["r"] * math.cos(a) + dx
        y = ctx["CY"] + b["r"] * math.sin(a) + dy
        if not P.ok_cheap(x, y, rad, h):
          why["pit/robot/camera"] += 1
          continue
        d = P.drop(x, y, rad, h, n_probe=8)
        if d is None:
          why["ground missing/steep/uneven"] += 1
          continue
        if not P.clear_of_props(x, y, d[0], h, (0.25 + 0.08 * w, 0.9 * rad, 0.25)):
          why["props"] += 1
          continue
        spot = (x, y, d[0])
        break
      if spot:
        break
    if spot is None:
      _log("bush %d (az %.0f r %.1f): no free spot within 5 m, skipped; rejected spots: %s" % (k, b["az"], b["r"], why))
      continue
    x, y, z = spot
    geo.transform(rng.uniform(0, 2 * np.pi), np.array([x, y, z - 0.03]))
    me = _mesh(ctx, "%sbush_%d" % (PFX, k), geo, [mats["wood"], mats["leaf"]])
    ctx["new_obj"]("%sbush_%d" % (PFX, k), me)
    P.taken.append((x, y, rad * 0.75))
    ntri = geo.ntris()
    _log("bush %d %s at (%.2f, %.2f, %.2f) az %.1f r %.1f h %.1f w %.1f: %d tris, %.1fs" % (
      k, b.get("kind", "bush"), x, y, z, math.degrees(math.atan2(y - ctx["CY"], x - ctx["CX"])),
      math.hypot(x - ctx["CX"], y - ctx["CY"]), h, w, ntri, time.time() - t0))
    out.append((x, y, z, h, w, rad))
  return out


def _verify(ctx, cfg, bushes, scattered):
  """Logs the closest approach of every plant to the pit and the robot (the hard placement rules)."""
  CX, CY, R = ctx["CX"], ctx["CY"], ctx["R"]
  worst_pit, robot_bad = 1e9, 0
  for (x, y, z, h, w, rad) in bushes:
    worst_pit = min(worst_pit, math.hypot(x - CX, y - CY) - rad - R)
    robot_bad += ctx["near_robot"](x, y, cfg["robot_margin"] + rad)
  for name, xyz, rad in scattered:
    d = np.hypot(xyz[:, 0] - CX, xyz[:, 1] - CY) - rad - R
    worst_pit = min(worst_pit, float(d.min()))
    robot_bad += sum(ctx["near_robot"](x, y, cfg["robot_margin"] + rad) for x, y in xyz[:, :2])
  import hashlib
  hsh = hashlib.md5()
  for (x, y, z, h, w, rad) in bushes:
    hsh.update(np.round([x, y, z], 4).tobytes())
  for name, xyz, rad in scattered:
    hsh.update(np.round(xyz, 4).tobytes())
  _log("check: closest plant edge to the pit wall %.2f m (rule >= %.2f), plants within robot margin: %d, "
       "placement checksum %s" % (worst_pit, cfg["pit_clear"], robot_bad, hsh.hexdigest()[:12]))


def _litter(ctx, cfg, P, bushes, mats):
  if not cfg["litter"] or not bushes:
    return
  geo = _Geo()
  rng = np.random.default_rng(cfg["seed"] + 17)
  for (x, y, z, h, w, rad) in bushes:
    n = int(900 * w)
    r = rad * 1.05 * rng.uniform(0, 1, n) ** 0.7
    th = rng.uniform(0, 2 * np.pi, n)
    px, py = x + r * np.cos(th), y + r * np.sin(th)
    pz = np.empty(n)
    ok = np.ones(n, bool)
    for i in range(n):
      g = P.ground.hit(px[i], py[i])
      if g is None or abs(g[0] - z) > 0.6:
        ok[i] = False
      else:
        pz[i] = g[0] + 0.004 + 0.01 * rng.random()
    m = ok.sum()
    Pb = np.stack([px[ok], py[ok], pz[ok]], 1)
    D = _unit(np.concatenate([rng.normal(0, 1, (m, 2)), rng.normal(0, 0.15, (m, 1))], 1))
    Nl = _unit(UP + rng.normal(0, 0.35, (m, 3)))
    Nl = _unit(Nl - (Nl * D).sum(-1, keepdims=True) * D)
    L = rng.uniform(0.03, 0.075, m)
    pal = np.array([[0.16, 0.10, 0.05], [0.22, 0.18, 0.12], [0.07, 0.05, 0.035], [0.12, 0.10, 0.06]])
    col = pal[rng.integers(0, 4, m)] * np.exp(rng.normal(0, 0.2, (m, 1)))
    _leaves(geo, Pb, D, Nl, L, L * rng.uniform(0.35, 0.5, m), col, rng, fold=0.3, curl=0.15, mat=0)
  if not geo.empty():
    me = _mesh(ctx, PFX + "litter", geo, [mats["litter"]])
    ctx["new_obj"](PFX + "litter", me)


def _scatter_category(ctx, cfg, P, name, coll, n_band, n_foot, rad, h, spacing, seed, patch, variant_p, size_sigma,
                      tilt, clear, zsc=(0.85, 1.2), variant_bias=None):
  rng = np.random.default_rng(seed)
  n_band = int(round(n_band * cfg["density"]))
  n_foot = int(round(n_foot * cfg["density"])) if cfg["fort_foot"] else 0
  xyz, nrm = [], []
  if n_band:
    cand = _sample_band(rng, cfg, ctx, n_band, patch)
    a, b = _scatter_points(P, cand, n_band, rad, h, spacing, clear)
    xyz.append(a)
    nrm.append(b)
  if n_foot:
    cand = _sample_foot(rng, cfg, ctx, P, n_foot, patch)
    a, b = _scatter_points(P, cand, n_foot, rad, h, spacing, clear)
    xyz.append(a)
    nrm.append(b)
  if not xyz or sum(len(a) for a in xyz) == 0:
    _log(name, ": nothing placed")
    return None
  xyz, nrm = np.concatenate(xyz), np.concatenate(nrm)
  n = len(xyz)
  pv = np.asarray(variant_p, float)
  if variant_bias is not None:   # large patches favour some variants (greyer / greener / taller areas)
    wv = _Waves(np.random.default_rng(seed + 1), 8, 6.0, 30.0, dim=2)(xyz[:, :2])
    pr = pv[None, :] * np.exp(np.asarray(variant_bias, float)[None, :] * wv[:, None])
    cum = np.cumsum(pr / pr.sum(1, keepdims=True), 1)
    variant = np.minimum((rng.random(n)[:, None] > cum).sum(1), len(pv) - 1)
  else:
    variant = rng.choice(len(pv), n, p=pv / pv.sum())
  yaw = rng.uniform(0, 2 * np.pi, n)
  rot = _euler_on_normal(nrm, yaw, tilt)
  s = np.exp(rng.normal(0, size_sigma, n)) * (0.8 + 0.4 * patch(xyz[:, 0], xyz[:, 1]))
  scl = np.stack([s, s, s * rng.uniform(zsc[0], zsc[1], n)], 1)
  xyz = xyz.copy()
  xyz[:, 2] -= 0.01
  ob = _instancer(ctx, name, coll, xyz, variant, rot, scl)
  _log("%s: %d instances (band %d, fort foot %d)" % (name, n, n_band, n_foot))
  P.scattered.append((name, xyz, rad))
  return ob, xyz, s


def _run(ctx):
  cfg = _cfg(ctx)
  t0 = time.time()
  mats = _materials(ctx, cfg)
  P = _Placer(ctx, cfg)
  bushes = _place_bushes(ctx, cfg, P, mats)
  _litter(ctx, cfg, P, bushes, mats)
  base_seed = cfg["seed"] * 7919
  # thorny shrubs (placed before grass so grass keeps off them)
  rng = np.random.default_rng(base_seed + 1)
  shrub_dims = [(0.6, 1.0), (0.9, 1.4), (0.45, 0.8), (1.2, 1.7), (0.7, 1.2), (1.0, 1.1)]
  geos = [_shrub_geo(rng, h_, w_, leafy=rng.uniform(0.35, 0.7)) for h_, w_ in shrub_dims]
  coll = _proto_collection(ctx, "shrubs", geos, [mats["wood"], mats["leaf_shrub"]])
  res = _scatter_category(ctx, cfg, P, "shrubs", coll, cfg["n_shrubs"], cfg["fort_foot_n_shrubs"], 0.6, 1.2, 2.5,
                          base_seed + 2, _patch_fn(np.random.default_rng(base_seed + 3), -0.6, 0.6, 0.35),
                          [1] * len(geos), 0.2, 0.4, (0.12, 0.45, 0.15))
  if res:
    for (x, y, z), s in zip(res[1], res[2]):
      P.taken.append((x, y, 0.45 * s))
  # low green leafy clumps
  rng = np.random.default_rng(base_seed + 4)
  geos = [_bush_geo(rng, h_, w_, "clump", 1.0)[0] for h_, w_ in [(0.25, 0.7), (0.35, 0.9), (0.2, 0.6), (0.4, 1.1),
                                                                  (0.3, 0.8)]]
  coll = _proto_collection(ctx, "clumps", geos, [mats["wood"], mats["leaf"]])
  res = _scatter_category(ctx, cfg, P, "clumps", coll, cfg["n_clumps"], 6, 0.35, 0.5, 1.5, base_seed + 5,
                          _patch_fn(np.random.default_rng(base_seed + 6), -0.4, 0.5, 0.2), [1] * len(geos), 0.25, 0.5,
                          (0.08, 0.3, 0.08))
  if res:
    for (x, y, z), s in zip(res[1], res[2]):
      P.taken.append((x, y, 0.25 * s))
  # dry grass tufts
  rng = np.random.default_rng(base_seed + 7)
  geos = [_grass_geo(rng, *v) for v in GRASS_VARIANTS]
  coll = _proto_collection(ctx, "grass", geos, [mats["grass"]])
  grass_patch = _patch_fn(np.random.default_rng(base_seed + 9), -0.4, 0.4, 0.15)
  #               straw pale grey  green brown
  bias = np.array([0.0, 0.0, 0.0, -0.6, 1.2, 0.3, 1.2, -1.4, 0.6, -0.6, -1.4, -0.3])
  _scatter_category(ctx, cfg, P, "grass", coll, cfg["n_grass"], cfg["fort_foot_n_grass"], 0.15, 0.4, 0.22,
                    base_seed + 8, grass_patch, GRASS_P, 0.22, 0.6, (0.04, 0.1, 0.12), variant_bias=bias)
  # short dry meadow in the grassy patches (the movie's mid-field), thinned out near the well
  if cfg["n_meadow"]:
    rng = np.random.default_rng(base_seed + 12)
    geos = [_meadow_geo(rng, rng.uniform(0.32, 0.48), int(rng.integers(320, 480)), rng.uniform(0.08, 0.16))
            for _ in range(6)]
    coll = _proto_collection(ctx, "meadow", geos, [mats["grass"]])
    mw = _Waves(np.random.default_rng(base_seed + 9), 10, 4.0, 22.0, dim=2)
    CX, CY, R = ctx["CX"], ctx["CY"], ctx["R"]

    def meadow_patch(x, y):
      near = _smooth(R + 3.0, R + 6.5, np.hypot(x - CX, y - CY))
      return near * _smooth(-0.15, 0.45, mw(np.stack([x, y], -1)))
    _scatter_category(ctx, cfg, P, "meadow", coll, cfg["n_meadow"], cfg["fort_foot_n_grass"], 0.3, 0.15, 0.42,
                      base_seed + 13, meadow_patch, [1] * len(geos), 0.15, 0.8, (0.06, 0.2, 0.06), zsc=(0.8, 1.25))
  # fallen straw between the tufts, densest where the grass is
  if cfg["n_thatch"]:
    rng = np.random.default_rng(base_seed + 10)
    geos = [_thatch_geo(rng, int(rng.integers(70, 130)), rng.uniform(0.18, 0.32)) for _ in range(6)]
    coll = _proto_collection(ctx, "thatch", geos, [mats["grass"]])
    _scatter_category(ctx, cfg, P, "thatch", coll, cfg["n_thatch"], cfg["fort_foot_n_grass"] // 2, 0.2, 0.05, 0.3,
                      base_seed + 11, lambda x, y: 0.1 + 0.9 * grass_patch(x, y), [1] * len(geos), 0.25, 1.0,
                      (0.06, 0.15, 0.04), zsc=(1.0, 1.0))
  _verify(ctx, cfg, bushes, P.scattered)
  _budget(ctx)
  _log("done in %.1fs" % (time.time() - t0))


def _budget(ctx):
  """Logs unique triangles (memory) and instanced triangles (what the renderer traces)."""
  bpy = ctx["bpy"]
  tri = {}
  for me in bpy.data.meshes:
    if me.name.startswith(PFX) and len(me.polygons):
      lt = np.empty(len(me.polygons), np.int32)
      me.polygons.foreach_get("loop_total", lt)
      tri[me.name] = int((lt - 2).sum())
  unique = sum(tri.values())
  inst = 0
  for ob in bpy.data.objects:
    if ob.name.startswith(PFX) and any(m.type == "NODES" for m in ob.modifiers):
      ng = next(m.node_group for m in ob.modifiers if m.type == "NODES")
      coll = next(n.inputs["Collection"].default_value for n in ng.nodes if n.bl_idname == "GeometryNodeCollectionInfo")
      protos = [tri.get(o.data.name, 0) for o in coll.objects]
      a = ob.data.attributes["veg_variant"]
      v = np.empty(len(a.data), np.int32)
      a.data.foreach_get("value", v)
      inst += int(np.take(protos, np.clip(v, 0, len(protos) - 1)).sum())
  _log("budget: %.2fM unique triangles, %.1fM instanced triangles" % (unique / 1e6, inst / 1e6))


def _debug_terrain(ctx):
  """Dev check only: a bumpy terrain (flat near the pit and the robot) and a few boulders, to test placement."""
  bpy, CX, CY, R, RIM = ctx["bpy"], ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
  rng = np.random.default_rng(5)
  n = 260
  xs = np.linspace(CX - 80, CX + 80, n)
  X, Y = np.meshgrid(xs, xs, indexing="ij")
  wv = _Waves(rng, 12, 6.0, 40.0, dim=2)
  Z = 0.9 * wv(np.stack([X, Y], -1))
  r = np.hypot(X - CX, Y - CY)
  flat = np.ones_like(Z)
  flat *= _smooth(R + 1.0, R + 6.0, r)
  for p in ctx["robot_top_xy"][::25]:
    flat *= _smooth(1.5, 5.0, np.hypot(X - p[0], Y - p[1]))
  Z = RIM + Z * flat
  V = np.stack([X, Y, Z], -1).reshape(-1, 3)
  i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
  F = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4)
  cen = V[F].mean(1)
  F = F[np.hypot(cen[:, 0] - CX, cen[:, 1] - CY) > R]
  g = _Geo()
  g.add(V, F, (0.2, 0.15, 0.1))
  me = _mesh(ctx, PFX + "debug_terrain", g, [ctx["MAT_SAND"]], smooth=True)
  ctx["new_obj"](PFX + "debug_terrain", me)
  gr = bpy.data.objects.get("ground")
  if gr:
    gr.hide_render = gr.hide_viewport = True
  for k in range(14):
    a = math.radians(rng.uniform(100, 210))
    rr = rng.uniform(6, 30)
    x, y = CX + rr * math.cos(a), CY + rr * math.sin(a)
    sc = rng.uniform(0.4, 1.3)
    me = bpy.data.meshes.new(PFX + "debug_rock_%d" % k)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=sc)
    bm.to_mesh(me)
    bm.free()
    ob = ctx["new_obj"](PFX + "debug_rock_%d" % k, me, ctx["MAT_BLOCK"])
    ob.location = (x, y, RIM + 0.9 * float(wv(np.array([[x, y]]))[0]) * float(_smooth(R + 1.0, R + 6.0, rr)))
  # a parapet ring around the well mouth (large obstacle) and a scene-wide haze box (volume only, must be ignored)
  import bmesh
  bm = bmesh.new()
  bmesh.ops.create_cone(bm, cap_ends=False, segments=64, radius1=R + 0.5, radius2=R + 0.5, depth=0.7)
  bm.to_mesh(me := bpy.data.meshes.new(PFX + "debug_parapet"))
  bm.free()
  ob = ctx["new_obj"](PFX + "debug_parapet", me, ctx["MAT_BLOCK"])
  ob.location = (CX, CY, RIM + 0.35)
  sol = ob.modifiers.new("thick", "SOLIDIFY")
  sol.thickness = 0.6
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  bm.to_mesh(me := bpy.data.meshes.new(PFX + "debug_haze"))
  bm.free()
  ob = ctx["new_obj"](PFX + "debug_haze", me)
  ob.location, ob.scale = (CX, CY, RIM + 10.0), (300.0, 300.0, 40.0)
  vm = bpy.data.materials.new(PFX + "debug_haze")
  vm.use_nodes = True
  vm.node_tree.nodes.remove(vm.node_tree.nodes["Principled BSDF"])
  pv = vm.node_tree.nodes.new("ShaderNodeVolumePrincipled")
  pv.inputs["Density"].default_value = 0.0005
  vm.node_tree.links.new(pv.outputs["Volume"], vm.node_tree.nodes["Material Output"].inputs["Volume"])
  ob.data.materials.append(vm)


def build(ctx):
  cfg = _cfg(ctx)
  if cfg["hide_old_bushes"]:
    import re
    for ob in ctx["scene"].objects:
      if re.fullmatch(r"bush_\d+", ob.name):
        ob.hide_render = ob.hide_viewport = True
  if cfg["debug_terrain"]:
    _debug_terrain(ctx)
  if cfg["stage"] == "build":
    _run(ctx)


def post(ctx):
  if _cfg(ctx)["stage"] != "build":
    _run(ctx)
