"""Pit interior realism: a layered slate/shale shaft with real relief, rows of dark putlog holes, grime and
water streaks, a wet and very dark lower shaft; rough grey stone holds and a pale slab; dust on the robot.

build(ctx) replaces the shaft mesh data (object 'shaft' keeps its name) with a finer mesh carrying real relief,
rebuilds the MAT_STONE and MAT_BLOCK node trees, gives every robot part its own dusty material copy, and drops
some rubble on the slab away from the robot. All randomness is seeded.

Tunables live in SH['pit']['pit'] (see DEFAULTS). Geometry guarantees:
  * where the robot touches the wall (task zones plus every robot part that comes within 0.3 m of the wall)
    the wall stays within ~1 cm of radius R and has no holes;
  * near every camera path that passes close to the wall the stones never protrude toward the lens;
  * the top edge of the shaft is exactly at radius R (meets the ground ring with no gap).
"""

import math
import time

DEFAULTS = dict(
  seed=5,
  mesh_ds=0.025,         # mesh spacing around the shaft (m)
  mesh_dz=0.02,          # mesh row spacing in the detail band (m)
  mesh_dz_deep=0.08,     # row spacing at the very bottom (m)
  detail_depth=7.0,      # full-detail band below the rim (extended to cover robot and cameras)
  img_px=0.005,          # texel of the detail image (m)
  relief=1.0,            # global relief multiplier
  hole_rows=0.55,        # mean vertical spacing of rows of holes (m)
  hole_prob=0.8,         # share of stones in a hole row that are holes
  proud_prob=0.08,       # share of proud (protruding) stones
  wall_value=1.0,        # albedo multiplier for the shaft
  deep_value=0.3,        # albedo factor for the deep shaft (6.5 m and more below the rim)
  wet=1.0,               # wetness multiplier
  block_value=1.0,       # albedo multiplier for the holds
  slab_value=1.0,        # albedo multiplier for the slab
  dust_robot=1.0,        # robot dust strength (0 = off)
  rubble=60,             # rubble pieces on the slab (0 = off)
  zones=None,            # touch zones [[azimuth_deg, half_width_m, z0, z1], ...]; None = task default
  touch_margin=0.3,      # robot parts closer than this to the wall mark touch zones (m)
  # protruding stones and ledges all over the wall (same rock family and material as the climbing holds)
  ledges=1.0,            # density multiplier (0 = off)
  ledge_rate=2.4,        # target stones per m2 of wall (before rejections)
  ledge_protos=21,       # distinct stone meshes; every stone is an instance of one of them
  ledge_robot_clear=0.38,  # min distance from any robot surface point (all frames) to a stone (m)
  ledge_cam_clear=0.45,  # min distance from any camera path to a stone (m)
  ledge_top=0.16,        # no stone top within this of the rim (the parapet / ground lip sit there)
  ledge_bottom=0.6,      # no stones this close to the shaft bottom
  ledge_deep=0.6,        # density factor in the dark lower shaft (below the detail band)
  hold_amp=0.009,        # rough-rock noise amplitude on the climbing holds (m)
  hold_chip=0.0,         # chipped top edges on the holds (m; keep <= 0.01 so the contact faces stay within 1 cm)
  dust_value=1.0,        # albedo multiplier of the pale dust on the tops of the holds, ledges and slab
)

BIG = 1000.0


# ---------------------------------------------------------------------------------------------- small math
def _ss(e0, e1, x, np):
  t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


def _hash(a, b, seed, np):
  """Deterministic hash of two integer arrays -> float32 in [0, 1)."""
  h = (a.astype(np.int64) * 374761393 + b.astype(np.int64) * 668265263 + int(seed) * 2246822519) & 0xFFFFFFFF
  h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
  h = (h ^ (h >> 16)) & 0xFFFFFF
  return h.astype(np.float32) / np.float32(16777216.0)


def _vnoise(s1, z1, cs, cz, C, seed, np):
  """Value noise on the grid (z1 rows x s1 cols); cell cs around (periodic over C), cz vertical. [0,1]."""
  ns = max(1, int(round(C / cs)))
  cs = C / ns
  fs = s1 / cs
  is0 = np.floor(fs).astype(np.int64)
  ts = (fs - is0).astype(np.float32)
  fz = z1 / cz
  iz0 = np.floor(fz).astype(np.int64)
  tz = (fz - iz0).astype(np.float32)
  ws = ts * ts * (3 - 2 * ts)
  wz = tz * tz * (3 - 2 * tz)
  izmin = int(iz0.min())
  nzl = int(iz0.max()) + 2 - izmin
  LZ, LS = np.meshgrid(np.arange(izmin, izmin + nzl), np.arange(ns), indexing="ij")
  T = _hash(LS, LZ, seed, np)
  a0 = (iz0 - izmin)[:, None]
  b0 = np.mod(is0, ns)[None, :]
  b1 = np.mod(is0 + 1, ns)[None, :]
  w_s = ws[None, :]
  w_z = wz[:, None]
  top = T[a0, b0] * (1 - w_s) + T[a0, b1] * w_s
  bot = T[a0 + 1, b0] * (1 - w_s) + T[a0 + 1, b1] * w_s
  return top * (1 - w_z) + bot * w_z


def _fbm(s1, z1, cs, cz, C, seed, np, octaves=3, gain=0.5):
  v, a, tot = 0.0, 1.0, 0.0
  for o in range(octaves):
    v = v + a * _vnoise(s1, z1, cs / 2 ** o, cz / 2 ** o, C, seed + 101 * o, np)
    tot += a
    a *= gain
  return v / tot


def _facets(s1, z1, cs, cz, C, seed, np, slope=0.18, step=0.3):
  """Angular split-stone surface on the grid (z1 rows x s1 cols): every jittered cell is a tilted plane;
  creases (and small steps) where planes meet. Periodic around. Returns height / cell size (dimensionless)."""
  ns = max(1, int(round(C / cs)))
  cs = C / ns
  is0 = np.floor(s1 / cs).astype(np.int64)
  iz0 = np.floor(z1 / cz).astype(np.int64)
  zmin = int(iz0.min()) - 1
  nzl = int(iz0.max()) + 2 - zmin
  LZ, LS = np.meshgrid(np.arange(zmin, zmin + nzl), np.arange(ns), indexing="ij")
  tab = [_hash(LS, LZ, seed + 101 * i, np) for i in range(5)]
  best = np.full((len(z1), len(s1)), np.inf, np.float32)
  hval = np.zeros((len(z1), len(s1)), np.float32)
  S = (s1 / cs)[None, :]
  Z = (z1 / cz)[:, None]
  for di in (-1, 0, 1):
    ci = is0 + di
    ciw = np.mod(ci, ns)[None, :]
    for dj in (-1, 0, 1):
      cj = (iz0 + dj - zmin)[:, None]
      fx = ci[None, :] + 0.1 + 0.8 * tab[0][cj, ciw]
      fz = (iz0 + dj)[:, None] + 0.1 + 0.8 * tab[1][cj, ciw]
      dx = S - fx
      dz = Z - fz
      d2 = dx * dx + dz * dz
      hv = (tab[2][cj, ciw] - 0.5) * 2 * slope * dx + (tab[3][cj, ciw] - 0.5) * 2 * slope * dz + \
           (tab[4][cj, ciw] - 0.5) * step
      m = d2 < best
      best = np.where(m, d2, best)
      hval = np.where(m, hv, hval)
  return hval


# ---------------------------------------------------------------------------------------------- stone layout
class _Layout:
  pass


def _layout(ctx, P, C, rng):
  np = ctx["np"]
  RIM, BOT = ctx["RIM"], ctx["BOT"]
  L = _Layout()
  L.C = C
  # courses, from the rim down: mostly medium courses, some thin layered ones and some thick blocks
  zb = [RIM]
  first = True
  while zb[-1] > BOT - 0.05:
    u = rng.random()
    if first:
      h = rng.uniform(0.18, 0.24)
      first = False
    elif u < 0.15:
      h = rng.uniform(0.07, 0.11)
    elif u < 0.72:
      h = rng.uniform(0.12, 0.22)
    else:
      h = rng.uniform(0.23, 0.38)
    zb.append(zb[-1] - h)
  zb = np.array(zb[::-1])
  nc = len(zb) - 1
  hc = np.diff(zb)
  # rows of holes (putlog holes), none within 0.25 m of the rim
  hole_course = np.zeros(nc, bool)
  last = RIM - 0.25
  gap = rng.uniform(0.3, 1.0) * P["hole_rows"]
  for c in range(nc - 1, -1, -1):
    if zb[c + 1] < last - gap and 0.12 <= hc[c] <= 0.26:
      hole_course[c] = True
      last = zb[c]
      gap = rng.uniform(0.75, 1.3) * P["hole_rows"]
  starts, ends, course_of = [], [], []
  for c in range(nc):
    Ls, tot = [], 0.0
    while tot < C:
      if hole_course[c]:
        Lk = rng.uniform(0.32, 0.58)
      else:
        Lk = float(np.clip(hc[c] * rng.uniform(1.3, 3.8), 0.18, 0.95))
      Ls.append(Lk)
      tot += Lk
    Ls = np.array(Ls) * (C / tot)
    e = np.cumsum(Ls)
    e[-1] = C
    s0 = np.concatenate([[0.0], e[:-1]])
    starts.append(s0)
    ends.append(e)
    course_of.append(np.full(len(Ls), c))
  L.zb, L.nc, L.hc = zb, nc, hc
  L.hole_course = hole_course
  L.starts = np.concatenate(starts)
  L.ends = np.concatenate(ends)
  L.course = np.concatenate(course_of)
  L.G = L.course * BIG + L.starts
  L.phi = rng.uniform(0, C, nc)
  L.co = rng.normal(0, 0.01, nc)               # course offsets (strata)
  n = len(L.starts)
  L.n = n
  kind = rng.random(n)
  p = rng.normal(0, 0.014, n)
  proud = kind < P["proud_prob"]
  p[proud] += rng.uniform(0.03, 0.07, proud.sum())
  sunk = (kind > 1 - 0.08)
  p[sunk] -= rng.uniform(0.015, 0.03, sunk.sum())
  L.p = p
  L.tz = rng.normal(0, 0.10, n)
  L.ts = rng.normal(0, 0.02, n)
  L.jd = rng.uniform(0.03, 0.06, n)           # joint depth
  L.gap = rng.uniform(0.002, 0.007, n)        # half joint width
  L.ins_t = rng.uniform(0.0, 0.025, n) * (rng.random(n) < 0.5)   # extra inset of top / bottom edge
  L.ins_b = rng.uniform(0.0, 0.02, n) * (rng.random(n) < 0.4)
  L.rc = rng.uniform(0.008, 0.045, n)         # corner radius
  sharp = rng.random(n) < 0.45
  L.wr = np.where(sharp, rng.uniform(0.004, 0.009, n), rng.uniform(0.012, 0.026, n))  # edge rounding width
  L.chip = np.where(sharp, rng.uniform(0.012, 0.024, n), rng.uniform(0.006, 0.015, n))  # ragged outline
  L.fa = rng.uniform(0.004, 0.012, n)         # face roughness amplitude
  L.ca = rng.uniform(0.002, 0.0055, n)        # angular facet amplitude
  L.tone = rng.random(n).astype(np.float32)
  L.tl = rng.uniform(0.012, 0.04, n)          # lamina thickness
  L.la = rng.uniform(0.0, 0.0045, n) * (rng.random(n) < 0.65)  # lamina step amplitude (some stones none)
  # thick courses: some stones are two stacked stones
  hcs = L.hc[L.course]
  L.split = np.where((hcs > 0.2) & (rng.random(n) < 0.55) & ~hole_course[L.course], rng.uniform(0.32, 0.68, n), 0.0)
  # holes
  ishole = hole_course[L.course] & (rng.random(n) < P["hole_prob"])
  L.hole = ishole
  hx = (L.ends - L.starts) * 0.5
  L.ha = np.minimum(rng.uniform(0.09, 0.15, n), hx * 0.8)
  L.hb = L.hc[L.course] * 0.5 * rng.uniform(0.7, 0.95, n)
  L.hdx = rng.uniform(-0.15, 0.15, n) * hx
  L.hdz = rng.uniform(-0.1, 0.1, n) * L.hc[L.course] * 0.5
  L.hd = rng.uniform(0.12, 0.22, n)
  big = rng.random(n) < 0.06
  L.ha[big & ishole] *= 1.35
  L.hd[big & ishole] = 0.3
  # extra cavities (bat cracks): (s, z, a, b, depth)
  L.extra = []
  return L


# ---------------------------------------------------------------------------------------------- field
def _field(ctx, L, s1, z1, full, T=None, HMAX=None):
  """Relief field on the grid (z1 rows x s1 cols). Returns h (m, + = toward the pit centre), h before the zone
  limits, cavity, tone and hole mask."""
  np = ctx["np"]
  C = L.C
  seed = L.seed
  S = s1[None, :].astype(np.float64)
  Z = z1[:, None].astype(np.float64)
  wv = (_fbm(s1, z1, 1.9, 2.7, C, seed + 1, np, 2) - 0.5) * 2 * 0.03
  wv = wv + (_vnoise(s1, z1, 0.45, 0.9, C, seed + 2, np) - 0.5) * 2 * 0.01
  zw = Z + wv
  c = np.clip(np.searchsorted(L.zb, zw, "right") - 1, 0, L.nc - 1)
  sw = (_fbm(s1, z1, 0.3, 0.1, C, seed + 8, np, 2) - 0.5) * 2 * 0.04   # wiggly vertical joints
  srel = np.mod(S + sw - L.phi[c], C)
  k = np.clip(np.searchsorted(L.G, c * BIG + srel, "right") - 1, 0, L.n - 1)
  s0 = L.starts[k]
  hx = (L.ends[k] - s0) * 0.5
  zlo = L.zb[c]
  hc2 = L.hc[c]
  px = srel - (s0 + hx)
  zl_ = zw - zlo
  # stacked sub-stones in thick courses
  fs_ = L.split[k]
  zs = fs_ * hc2
  isup = (fs_ > 0) & (zl_ > zs)
  islo = (fs_ > 0) & ~isup
  bb = np.where(isup, zs, 0.0)
  tt = np.where(islo, zs, hc2)
  sub = k.astype(np.int64) * 2 + isup
  hsub = _hash(sub, np.zeros_like(sub), seed + 41, np) - 0.5
  splitk = fs_ > 0
  g = L.gap[k]
  z0r = bb + g + L.ins_b[k] * (1 - isup)
  z1r = tt - g - L.ins_t[k] * (1 - islo)
  hz = np.maximum((z1r - z0r) * 0.5, 0.01)
  pz = zl_ - (z0r + hz)
  hxr = hx - g
  rc = np.minimum(L.rc[k], np.minimum(hxr, hz) * 0.8)
  qx = np.abs(px) - (hxr - rc)
  qz = np.abs(pz) - (hz - rc)
  sdf = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - rc
  e = -sdf
  chip = (_fbm(s1, z1, 0.05, 0.04, C, seed + 3, np, 3) - 0.5) * 2.0
  e = e + chip * L.chip[k]
  prof = _ss(-0.003, L.wr[k], e, np)
  face_n = _fbm(s1, z1, 0.08, 0.06, C, seed + 4, np, 3) - 0.5
  fac = _facets(s1, z1, 0.09, 0.07, C, seed + 9, np)
  pk = L.p[k] + splitk * hsub * 0.035
  face = pk + L.co[c] + L.tz[k] * pz + L.ts[k] * px + face_n * 2 * L.fa[k] * 0.6 + fac * L.ca[k] * 4.0
  und = (_fbm(s1, z1, 1.6, 1.3, C, seed + 5, np, 3) - 0.5) * 2 * 0.03
  face = face + und
  if full:
    # thin laminae: slate plates stacked inside each stone, uneven along the stone
    lw = (_vnoise(s1, z1, 0.35, 0.5, C, seed + 6, np) - 0.5) * 1.2
    lz = (zw - zlo) / L.tl[k] + lw
    li = np.floor(lz)
    lf = lz - li
    li = li.astype(np.int64)
    o0 = _hash(sub, li, seed + 7, np) - 0.5
    o1 = _hash(sub, li + 1, seed + 7, np) - 0.5
    lamp = L.la[k] * (0.3 + 1.4 * _vnoise(s1, z1, 0.18, 0.3, C, seed + 10, np))
    lam = (o0 + (o1 - o0) * _ss(0.8, 1.0, lf, np)) * 2 * lamp
    face = face + lam
    # fine angular grain (small flakes)
    face = face + _facets(s1, z1, 0.028, 0.022, C, seed + 11, np, 0.25, 0.25) * 0.006
    # pitting: small weathering pits, one chance per cell
    for cp, q, dmax, sd in ((0.025, 0.35, 0.005, 31), (0.011, 0.3, 0.0025, 37)):
      ci = np.floor(S / cp).astype(np.int64)
      cj = np.floor(Z / cp).astype(np.int64)
      hr = _hash(ci, cj, seed + sd, np)
      rr = (0.25 + 0.2 * _hash(ci, cj, seed + sd + 1, np)) * cp
      ox = (ci + 0.5 + (_hash(ci, cj, seed + sd + 2, np) - 0.5) * 0.3) * cp
      oz = (cj + 0.5 + (_hash(ci, cj, seed + sd + 3, np) - 0.5) * 0.3) * cp
      dd_ = np.hypot(S - ox, Z - oz) / rr
      face = face - (hr < q) * dmax * hr / q * np.clip(1 - dd_ * dd_, 0, 1)
  h = -L.jd[k] + (face + L.jd[k]) * prof
  cav = 0.75 * (1.0 - prof) ** 0.8
  # holes (putlog holes in rows) and extra cavities (bat cracks)
  hm_s = np.zeros_like(h)
  if L.hole.any():
    hk = L.hole[k]
    dx = (px - L.hdx[k]) / L.ha[k]
    dz = (pz - L.hdz[k]) / L.hb[k]
    rho = (np.abs(dx) ** 2.4 + np.abs(dz) ** 2.4) ** (1 / 2.4) + chip * 0.12
    hm_s = (1.0 - _ss(0.78, 1.0, rho, np)) * hk
    if T is not None:
      hm_s = hm_s * (1.0 - _ss(0.0, 0.05, T, np))
  hm_e = np.zeros_like(h)
  for (es, ez, ea, eb, ed) in L.extra:
    dsx = np.mod(S - es + C / 2, C) - C / 2
    rho = np.sqrt((dsx / ea) ** 2 + ((Z - ez) / eb) ** 2) + chip * 0.15
    hm_e = np.maximum(hm_e, 1.0 - _ss(0.7, 1.0, rho, np))
  if T is not None:
    hm_e = hm_e * (1.0 - _ss(0.4, 0.6, T, np))
  hm = np.maximum(hm_s, hm_e)
  dd = np.where(hm_e >= hm_s, 0.4, L.hd[k])
  h = h * (1.0 - hm) - dd * hm
  cav = np.maximum(cav, hm)
  h_raw = h * L.relief
  # zones: flatten where the robot touches, keep lens clearance, meet the rim exactly
  h = h_raw
  if T is not None:
    h = h * (1.0 - 0.93 * T)
  if HMAX is not None:
    h = np.minimum(h, HMAX)
  topfade = _ss(L.RIM, L.RIM - 0.05, Z, np)
  h = h * topfade
  tone = np.where(splitk, np.mod(L.tone[k] + 0.35 + hsub * 0.5, 1.0), L.tone[k]) + face_n * 0.6
  return h.astype(np.float32), h_raw.astype(np.float32), cav.astype(np.float32), tone.astype(np.float32), hm.astype(np.float32)


# ---------------------------------------------------------------------------------------------- zones
def _zone_grids(ctx, P, C):
  """Coarse (5 cm) grids over the whole shaft: touch weight T in [0,1] and max protrusion HMAX (m)."""
  np = ctx["np"]
  R, CX, CY, RIM, BOT = ctx["R"], ctx["CX"], ctx["CY"], ctx["RIM"], ctx["BOT"]
  dc = 0.05
  ns = int(round(C / dc))
  sg = np.arange(ns) * (C / ns)
  zg = np.arange(BOT, RIM + dc, dc)
  S, Z = np.meshgrid(sg, zg)
  D = np.full(S.shape, 9.0)
  zones = P.get("zones")
  if zones is None:
    zones = [[0.0, 0.6, -0.5, RIM]] if ctx["task"] == "hero" else [[0.0, 0.6, -0.5, 3.5]]
  for az, hw, z0, z1 in zones:
    sc = (np.radians(az) * R) % C
    dsx = np.abs(np.mod(S - sc + C / 2, C) - C / 2)
    ox = np.maximum(dsx - hw, 0)
    oz = np.maximum(np.maximum(z0 - Z, Z - z1), 0)
    D = np.minimum(D, np.hypot(ox, oz))
  # every robot part that ever comes close to the wall (below the rim)
  POS = ctx["POS"].reshape(-1, 3)
  rr = np.hypot(POS[:, 0] - CX, POS[:, 1] - CY)
  w = R - rr
  sel = (w < P["touch_margin"]) & (w > -0.5) & (POS[:, 2] < RIM + 0.15)
  pts = POS[sel]
  if len(pts):
    ps = np.mod(np.arctan2(pts[:, 1] - CY, pts[:, 0] - CX) * R, C)
    pz = pts[:, 2]
    key = np.unique(np.stack([np.round(ps / dc), np.round(pz / dc)], 1), axis=0)
    for ks, kz in key:
      s_, z_ = ks * dc, kz * dc
      rows = slice(max(0, int((z_ - 0.8 - zg[0]) / dc)), min(len(zg), int((z_ + 0.8 - zg[0]) / dc) + 2))
      dsx = np.abs(np.mod(S[rows] - s_ + C / 2, C) - C / 2)
      d = np.hypot(dsx, Z[rows] - z_) - 0.15
      D[rows] = np.minimum(D[rows], np.maximum(d, 0))
  T = 1.0 - _ss(0.0, 0.45, D, np)
  # camera clearance: never let stones grow toward a lens that passes close to the wall
  HM = np.full(S.shape, 9.0)
  for s_ in ctx["shots"]:
    p0 = np.array(s_["pos"], float)
    p1 = np.array(s_.get("pos_end", s_["pos"]), float)
    for u in np.linspace(0, 1, 25):
      cp = p0 + (p1 - p0) * u
      rc_ = np.hypot(cp[0] - CX, cp[1] - CY)
      wc = R - rc_
      if wc > 1.2 or wc < 0.02 or cp[2] > RIM + 0.3 or cp[2] < BOT:
        continue  # far from the wall, or outside the shaft
      sc_ = np.mod(np.arctan2(cp[1] - CY, cp[0] - CX) * R, C)
      rows = slice(max(0, int((cp[2] - 1.2 - zg[0]) / dc)), min(len(zg), int((cp[2] + 1.2 - zg[0]) / dc) + 2))
      dsx = np.abs(np.mod(S[rows] - sc_ + C / 2, C) - C / 2)
      d = np.hypot(dsx, Z[rows] - cp[2])
      HM[rows] = np.minimum(HM[rows], (wc - 0.16) + 0.6 * np.maximum(d - 0.25, 0))
  return sg, zg, T.astype(np.float32), HM.astype(np.float32)


def _sample_grid(np, sg, zg, G, s1, z1, C):
  """Bilinear sample of a coarse periodic-in-s grid at (z1 x s1)."""
  ns = len(sg)
  ds = C / ns
  fs = s1 / ds
  j0 = np.floor(fs).astype(np.int64)
  ws = (fs - j0)[None, :]
  j0m = np.mod(j0, ns)
  j1m = np.mod(j0 + 1, ns)
  dz = zg[1] - zg[0]
  fz = np.clip((z1 - zg[0]) / dz, 0, len(zg) - 1.000001)
  i0 = np.floor(fz).astype(np.int64)
  wz = (fz - i0)[:, None]
  a = G[i0][:, j0m] * (1 - ws) + G[i0][:, j1m] * ws
  b = G[i0 + 1][:, j0m] * (1 - ws) + G[i0 + 1][:, j1m] * ws
  return a * (1 - wz) + b * wz


# ---------------------------------------------------------------------------------------------- shaft
def _build_shaft(ctx, P):
  np, bpy = ctx["np"], ctx["bpy"]
  R, CX, CY, RIM, BOT = ctx["R"], ctx["CX"], ctx["CY"], ctx["RIM"], ctx["BOT"]
  t0 = time.time()
  C = 2 * np.pi * R
  rng = np.random.default_rng(P["seed"])
  L = _layout(ctx, P, C, rng)
  L.seed = int(P["seed"]) * 7919 + 13
  L.relief = float(P["relief"])
  L.RIM = RIM
  # bat cracks: bigger, deeper cavities where the bats burst out
  bats = ctx["SH"].get("bats") or {}
  cracks = bats.get("cracks", [bats["crack"]] if "crack" in bats else [])
  for cr in cracks:
    es = (np.arctan2(cr[1] - CY, cr[0] - CX) * R) % C
    L.extra.append((es, float(cr[2]), 0.2, 0.12, 0.4))
  sg, zg, TG, HG = _zone_grids(ctx, P, C)

  # mesh rows: fine in the band that robot and cameras see, coarser toward the dark bottom
  zmin_act = min([float(ctx["POS"][:, :, 2].min())] + [min(s_["pos"][2], s_.get("pos_end", s_["pos"])[2])
                                                         for s_ in ctx["shots"]])
  z_det = max(BOT, min(RIM - P["detail_depth"], zmin_act - 2.5))
  zl = [RIM]
  dz = P["mesh_dz"]
  while zl[-1] - dz > z_det:
    zl.append(zl[-1] - dz)
  while zl[-1] > BOT + 1e-6:
    dz = min(P["mesh_dz_deep"], dz * 1.04)
    zl.append(max(BOT, zl[-1] - dz))
  zl = np.array(zl[::-1])
  nm = int(round(C / P["mesh_ds"]))
  sm = np.arange(nm) * (C / nm)
  Tm = _sample_grid(np, sg, zg, TG, sm, zl, C)
  Hm = _sample_grid(np, sg, zg, HG, sm, zl, C)
  hmesh, hraw_m, cav_m, tone_m, hole_m = _field(ctx, L, sm, zl, False, Tm, Hm)
  # top row exactly at R
  hmesh[-1, :] = 0.0
  t1 = time.time()

  # ---- mesh
  nz = len(zl)
  th = sm / R
  r = R - hmesh.astype(np.float64)
  X = CX + r * np.cos(th)[None, :]
  Y = CY + r * np.sin(th)[None, :]
  Zv = np.repeat(zl[:, None], nm, 1)
  co = np.stack([X, Y, Zv], -1).reshape(-1, 3).astype(np.float32)
  ii, jj = np.meshgrid(np.arange(nz - 1), np.arange(nm), indexing="ij")
  jj2 = np.mod(jj + 1, nm)
  v00 = ii * nm + jj
  v10 = (ii + 1) * nm + jj
  v11 = (ii + 1) * nm + jj2
  v01 = ii * nm + jj2
  quads = np.stack([v00, v10, v11, v01], -1).reshape(-1, 4)
  nf = len(quads)
  me = bpy.data.meshes.new("pit_shaft_mesh")
  me.vertices.add(len(co))
  me.vertices.foreach_set("co", co.ravel())
  me.loops.add(nf * 4)
  me.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
  me.polygons.add(nf)
  me.polygons.foreach_set("loop_start", np.arange(0, nf * 4, 4, dtype=np.int32))
  me.polygons.foreach_set("loop_total", np.full(nf, 4, np.int32))
  me.update(calc_edges=True)
  # UVs: u = s / C (+ half texel), v on image rows (row centres at BOT .. RIM)
  W = int(round(C / P["img_px"]))
  H = int(round((RIM - BOT) / P["img_px"])) + 1
  dzi = (RIM - BOT) / (H - 1)
  uu = np.stack([jj, jj, jj + 1, jj + 1], -1).reshape(-1) * (C / nm)  # s of each loop (seam uses s = C)
  zz = np.stack([ii, ii + 1, ii + 1, ii], -1).reshape(-1)
  vv = zl[zz]
  U = uu / C + 0.5 / W
  V = (0.5 + (vv - BOT) / dzi) / H
  uv = me.uv_layers.new(name="UVMap")
  uv.data.foreach_set("uv", np.stack([U, V], -1).astype(np.float32).ravel())
  me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
  me.validate()
  ob = bpy.data.objects.get("shaft")
  if ob is None:
    ob = ctx["new_obj"]("shaft", me, None)
  old = ob.data
  ob.data = me
  for mdf in list(ob.modifiers):
    ob.modifiers.remove(mdf)
  if old is not None and old.users == 0:
    bpy.data.meshes.remove(old)
  me.materials.clear()
  me.materials.append(ctx["MAT_STONE"])
  t2 = time.time()

  # ---- detail image: residual relief (bump), stone tone, cavity, water streaks
  img_name = "pit_wall_detail"
  if img_name in bpy.data.images:
    bpy.data.images.remove(bpy.data.images[img_name])
  si = np.arange(W) * (C / W)
  zi_all = BOT + np.arange(H) * dzi
  out = np.zeros((H, W, 4), np.float32)
  # mesh surface interpolated onto image texels (along s first, then z)
  fs = si / (C / nm)
  j0 = np.floor(fs).astype(np.int64)
  wsi = (fs - j0)[None, :]
  j0m, j1m = np.mod(j0, nm), np.mod(j0 + 1, nm)
  rng_d = np.random.default_rng(P["seed"] + 99)
  chunk = 256
  for a in range(0, H, chunk):
    zi = zi_all[a:a + chunk]
    Ti = _sample_grid(np, sg, zg, TG, si, zi, C)
    Hi = _sample_grid(np, sg, zg, HG, si, zi, C)
    hf, hf_raw, cav, tone, hole = _field(ctx, L, si, zi, True, Ti, Hi)
    iz = np.clip(np.searchsorted(zl, zi, "right") - 1, 0, nz - 2)
    wz = ((zi - zl[iz]) / (zl[iz + 1] - zl[iz]))[:, None]
    hz = hraw_m[iz] * (1 - wz) + hraw_m[iz + 1] * wz
    hmi = hz[:, j0m] * (1 - wsi) + hz[:, j1m] * wsi
    # bump keeps the full stone detail even where the geometry is flattened (touch zones)
    resid = (hf_raw - hmi) * _ss(RIM, RIM - 0.03, zi, np)[:, None]
    res = np.clip(resid, -0.012, 0.012) / 0.024 + 0.5
    res = res + rng_d.uniform(-0.5, 0.5, res.shape).astype(np.float32) / 255.0  # dither 8-bit steps
    out[a:a + chunk, :, 0] = res
    out[a:a + chunk, :, 1] = np.clip(tone, 0, 1)
    out[a:a + chunk, :, 2] = np.clip(cav, 0, 1)
    out[a:a + chunk, :, 3] = hole
  # water / grime streaks running down from holes and a few seeping joints; length varies per column
  z0 = np.array([0.0])
  colL = 0.08 + 1.1 * _fbm(si, z0, 0.07, 1.0, C, L.seed + 21, np, 3)[0] ** 2.2
  thin = _ss(0.5, 0.62, _fbm(si, z0, 0.02, 1.0, C, L.seed + 22, np, 2)[0], np)
  broad = _ss(0.45, 0.6, _fbm(si, z0, 0.1, 1.0, C, L.seed + 24, np, 2)[0], np) * 0.45
  seep = _ss(0.68, 0.8, _fbm(si, z0, 0.35, 1.0, C, L.seed + 23, np, 2)[0], np)
  decay = np.exp(-dzi / colL).astype(np.float32)
  wmask = np.maximum(thin, broad).astype(np.float32)
  holes = out[:, :, 3]
  # seeping bed joints: seed where a joint sits on top of a stone face, the streak runs down that stone
  jb = (out[:, :, 2] > 0.4) & (np.roll(out[:, :, 2], 1, 0) < 0.2)
  seedm = np.maximum(holes * wmask[None, :], jb * (seep * thin * 0.5)[None, :]).astype(np.float32)
  S_ = np.zeros(W, np.float32)
  for i in range(H - 1, -1, -1):
    S_ = np.maximum(seedm[i], S_ * decay)
    out[i, :, 3] = S_
  out[:, :, 3] = np.clip(out[:, :, 3], 0, 1)
  img = bpy.data.images.new(img_name, W, H, alpha=True, float_buffer=False)
  img.colorspace_settings.name = "Non-Color"
  img.alpha_mode = "CHANNEL_PACKED"
  img.pixels.foreach_set(out.ravel())
  img.update()
  img.pack()
  t3 = time.time()
  print("[pit] shaft: %d courses, %d stones (%d holes), mesh %d x %d = %d quads, image %d x %d; "
        "field %.1fs mesh %.1fs image %.1fs" % (L.nc, L.n, int(L.hole.sum()), nz, nm, nf, W, H, t1 - t0, t2 - t1, t3 - t2))
  core = Tm > 0.99
  if core.any():
    print("[pit] touch core: |h| max %.4f m over %d vertices" % (float(np.abs(hmesh[core]).max()), int(core.sum())))
  ctx["_pit_layout"] = dict(L=L, sg=sg, zg=zg, TG=TG, HG=HG, C=C, z_det=z_det)
  return ob, img


# ---------------------------------------------------------------------------------------------- node helpers
class _NB:
  def __init__(self, bpy, mat):
    self.bpy = bpy
    self.nt = mat.node_tree
    self.N = self.nt.nodes
    self.L = self.nt.links
    self.x = 0

  def new(self, t, **props):
    n = self.N.new(t)
    for k, v in props.items():
      setattr(n, k, v)
    self.x += 1
    n.location = ((self.x % 12) * 220 - 2400, -(self.x // 12) * 260)
    return n

  def put(self, sock, v):
    if v is None:
      return
    if isinstance(v, self.bpy.types.NodeSocket):
      self.L.new(v, sock)
    else:
      if isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
        v = (*v, 1.0)
      sock.default_value = v

  @staticmethod
  def sock(socks, ident):
    for s in socks:
      if s.identifier == ident:
        return s
    return socks[ident]

  def math(self, op, a, b=None, c=None, clamp=False):
    n = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
    self.put(n.inputs[0], a)
    if b is not None:
      self.put(n.inputs[1], b)
    if c is not None:
      self.put(n.inputs[2], c)
    return n.outputs[0]

  def mix(self, fac, a, b, blend="MIX", clamp=False):
    n = self.new("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_result=clamp)
    self.put(self.sock(n.inputs, "Factor_Float"), fac)
    self.put(self.sock(n.inputs, "A_Color"), a)
    self.put(self.sock(n.inputs, "B_Color"), b)
    return self.sock(n.outputs, "Result_Color")

  def mixf(self, fac, a, b):
    n = self.new("ShaderNodeMix", data_type="FLOAT")
    self.put(self.sock(n.inputs, "Factor_Float"), fac)
    self.put(self.sock(n.inputs, "A_Float"), a)
    self.put(self.sock(n.inputs, "B_Float"), b)
    return self.sock(n.outputs, "Result_Float")

  def maprange(self, v, a0, a1, b0=0.0, b1=1.0, interp="LINEAR", clamp=True):
    n = self.new("ShaderNodeMapRange", interpolation_type=interp, clamp=clamp)
    self.put(n.inputs["Value"], v)
    self.put(n.inputs["From Min"], a0)
    self.put(n.inputs["From Max"], a1)
    self.put(n.inputs["To Min"], b0)
    self.put(n.inputs["To Max"], b1)
    return n.outputs["Result"]

  def noise(self, vec, scale, detail=4.0, rough=0.5, dist=0.0, mapscale=None, ntype="FBM"):
    if mapscale is not None:
      mp = self.new("ShaderNodeMapping")
      self.put(mp.inputs["Vector"], vec)
      mp.inputs["Scale"].default_value = mapscale
      vec = mp.outputs["Vector"]
    n = self.new("ShaderNodeTexNoise")
    try:
      n.noise_type = ntype
    except (AttributeError, TypeError):
      pass
    self.put(n.inputs["Vector"], vec)
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    n.inputs["Distortion"].default_value = dist
    return n.outputs["Fac"]

  def ramp(self, v, stops):
    n = self.new("ShaderNodeValToRGB")
    self.put(n.inputs["Fac"], v)
    els = n.color_ramp.elements
    while len(els) < len(stops):
      els.new(0.5)
    for el, (pos, col) in zip(els, stops):
      el.position = pos
      el.color = (*col, 1.0)
    return n.outputs["Color"]

  def sep(self, vec):
    n = self.new("ShaderNodeSeparateXYZ")
    self.put(n.inputs[0], vec)
    return n.outputs

  def rgb(self, col):
    n = self.new("ShaderNodeRGB")
    n.outputs[0].default_value = (*col, 1.0)
    return n.outputs[0]


def _reset(mat):
  mat.use_nodes = True
  nt = mat.node_tree
  for n in list(nt.nodes):
    nt.nodes.remove(n)
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  out.location = (600, 0)
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.location = (300, 0)
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
  return bsdf


# ---------------------------------------------------------------------------------------------- wall shader
def _wall_material(ctx, P, img):
  bpy = ctx["bpy"]
  RIM = ctx["RIM"]
  mat = ctx["MAT_STONE"]
  bsdf = _reset(mat)
  g = _NB(bpy, mat)
  tc = g.new("ShaderNodeTexCoord")
  it = g.new("ShaderNodeTexImage", interpolation="Cubic", extension="REPEAT")
  it.image = img
  g.put(it.inputs["Vector"], tc.outputs["UV"])
  sc = g.new("ShaderNodeSeparateColor")
  g.put(sc.inputs["Color"], it.outputs["Color"])
  res, tone, cav = sc.outputs[0], sc.outputs[1], sc.outputs[2]
  streak = it.outputs["Alpha"]
  geo = g.new("ShaderNodeNewGeometry")
  pos = tc.outputs["Object"]
  zc = g.sep(geo.outputs["Position"])[2]

  # fine grain, slate foliation (horizontal), mottling, vertical seep streaks
  n_fine = g.noise(pos, 140.0, 5.0, 0.6)
  n_grit = g.noise(pos, 38.0, 4.0, 0.55)
  n_fol = g.noise(pos, 1.0, 5.0, 0.6, dist=0.6, mapscale=(14.0, 14.0, 55.0))
  n_mot = g.noise(pos, 1.6, 6.0, 0.6)
  n_vs = g.noise(pos, 1.0, 5.0, 0.6, mapscale=(9.0, 9.0, 0.45))

  # height for bump (residual relief from the image + fine grain + foliation)
  h1 = g.math("MULTIPLY_ADD", res, 0.024, -0.012)
  h2 = g.math("MULTIPLY_ADD", n_fine, 0.0016, h1)
  h3 = g.math("MULTIPLY_ADD", n_grit, 0.0025, h2)
  h4 = g.math("MULTIPLY_ADD", n_fol, 0.0012, h3)
  bump = g.new("ShaderNodeBump")
  bump.inputs["Strength"].default_value = 1.0
  bump.inputs["Distance"].default_value = 1.0
  g.put(bump.inputs["Height"], h4)
  nrm = bump.outputs["Normal"]
  nz = g.sep(nrm)[2]

  # depth below the rim: lower shaft darker and wetter
  deep = g.maprange(zc, RIM - 0.8, RIM - 6.5, 0.0, 1.0, "SMOOTHSTEP")
  stain = g.math("MINIMUM", g.math("MULTIPLY", streak, 1.2), 1.0)
  wet_streak = g.math("MULTIPLY", stain, g.math("MULTIPLY_ADD", deep, 0.7 * P["wet"], 0.3 * P["wet"]))
  vs = g.maprange(n_vs, 0.48, 0.62, 0.0, 1.0, "SMOOTHSTEP")
  wet_deep = g.math("MULTIPLY", g.math("MULTIPLY_ADD", vs, 0.55, 0.25), deep)
  wet = g.math("MINIMUM", g.math("MAXIMUM", wet_streak, g.math("MULTIPLY", wet_deep, P["wet"])), 1.0)

  # albedo: per-stone tone (charcoal / blue-grey slate / brownish shale), mottled, foliated
  v = P["wall_value"]
  base = g.ramp(tone, [(0.0, (0.016 * v, 0.016 * v, 0.017 * v)), (0.3, (0.025 * v, 0.026 * v, 0.028 * v)),
                       (0.62, (0.034 * v, 0.033 * v, 0.032 * v)), (0.85, (0.044 * v, 0.040 * v, 0.035 * v)),
                       (1.0, (0.056 * v, 0.053 * v, 0.048 * v))])
  n_blot = g.noise(pos, 7.0, 4.0, 0.55, dist=0.5)
  blot = g.maprange(n_blot, 0.3, 0.7, 0.7, 1.3)
  mot = g.maprange(n_mot, 0.3, 0.7, 0.6, 1.35)
  mot = g.math("MULTIPLY", mot, blot)
  fol = g.maprange(n_fol, 0.35, 0.65, 0.92, 1.08)
  grit = g.maprange(n_grit, 0.35, 0.65, 0.8, 1.2)
  k1 = g.math("MULTIPLY", g.math("MULTIPLY", mot, fol), grit)
  col = g.mix(1.0, base, g.math("MULTIPLY", k1, 1.0), "MULTIPLY")
  # cavities: joints dark, holes near black
  cavk = g.maprange(cav, 0.0, 1.0, 1.0, 0.06, "SMOOTHSTEP")
  col = g.mix(1.0, col, cavk, "MULTIPLY")
  # wet stone is darker; deep shaft darker still (soot, damp)
  wk = g.maprange(wet, 0.0, 1.0, 1.0, 0.45)
  col = g.mix(1.0, col, wk, "MULTIPLY")
  sk = g.maprange(stain, 0.0, 1.0, 1.0, 0.42)
  col = g.mix(1.0, col, g.mix(0.25, sk, (0.9, 0.95, 0.8), "MULTIPLY"), "MULTIPLY")
  dk = g.maprange(deep, 0.0, 1.0, 1.0, P["deep_value"])
  col = g.mix(1.0, col, dk, "MULTIPLY")
  col = g.mix(deep, col, g.mix(1.0, col, (0.88, 0.96, 1.07), "MULTIPLY"))  # damp stone is cooler, less brown
  # pale dust on upward-facing ledges in the dry upper shaft
  up = g.maprange(nz, 0.7, 0.95, 0.0, 1.0, "SMOOTHSTEP")
  dry = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, deep, clamp=True), g.math("SUBTRACT", 1.0, wet, clamp=True))
  dn = g.maprange(n_grit, 0.4, 0.65, 0.0, 1.0)
  dmask = g.math("MULTIPLY", g.math("MULTIPLY", up, dry), g.math("MULTIPLY", dn, 0.4))
  col = g.mix(dmask, col, (0.075, 0.069, 0.06))
  g.put(bsdf.inputs["Base Color"], col)

  rough = g.maprange(n_grit, 0.3, 0.7, 0.8, 0.95)
  rough = g.mixf(wet, rough, 0.36)
  rough = g.mixf(dmask, rough, 0.97)
  g.put(bsdf.inputs["Roughness"], rough)
  bsdf.inputs["Specular IOR Level"].default_value = 0.45
  g.put(bsdf.inputs["Coat Weight"], g.math("MULTIPLY", wet, 0.55))
  bsdf.inputs["Coat Roughness"].default_value = 0.12
  g.put(bsdf.inputs["Normal"], nrm)
  g.put(bsdf.inputs["Coat Normal"], nrm)
  return mat


# ---------------------------------------------------------------------------------------------- holds + slab
def _block_material(ctx, P):
  bpy = ctx["bpy"]
  mat = ctx["MAT_BLOCK"]
  bsdf = _reset(mat)
  g = _NB(bpy, mat)
  geo = g.new("ShaderNodeNewGeometry")
  # world position: the holds, slab and rubble are built at the origin (same as object space); the wall ledges are
  # instances of a few meshes, so world space keeps their grain and blotches unique per stone
  pos = geo.outputs["Position"]
  kind = g.new("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="pit_kind").outputs["Fac"]
  orand = g.new("ShaderNodeObjectInfo").outputs["Random"]

  n_fine = g.noise(pos, 120.0, 5.0, 0.6)
  n_grit = g.noise(pos, 30.0, 5.0, 0.6)
  n_mot = g.noise(pos, 3.0, 6.0, 0.6)
  n_blot = g.noise(pos, 1.3, 5.0, 0.65, dist=0.4)
  vor = g.new("ShaderNodeTexVoronoi")
  g.put(vor.inputs["Vector"], pos)
  vor.inputs["Scale"].default_value = 70.0
  pits = g.maprange(vor.outputs["Distance"], 0.0, 0.22, 1.0, 0.0, "SMOOTHSTEP")
  n_fol = g.noise(pos, 1.0, 4.0, 0.55, dist=0.3, mapscale=(6.0, 6.0, 70.0))

  hgt = g.math("MULTIPLY_ADD", n_fine, 0.0015, g.math("MULTIPLY", n_grit, 0.004))
  hgt = g.math("MULTIPLY_ADD", pits, -0.0018, hgt)
  hgt = g.math("MULTIPLY_ADD", n_fol, g.math("MULTIPLY_ADD", kind, -0.0025, 0.003), hgt)
  n_chunk = g.noise(pos, 9.0, 4.0, 0.6, dist=0.4)
  hgt = g.math("MULTIPLY_ADD", n_chunk, 0.006, hgt)
  hgt_final = hgt
  bump = g.new("ShaderNodeBump")
  bump.inputs["Strength"].default_value = 1.0
  bump.inputs["Distance"].default_value = 1.0
  g.put(bump.inputs["Height"], hgt)
  nrm = bump.outputs["Normal"]
  nz = g.sep(nrm)[2]

  bv, sv = P["block_value"], P["slab_value"]
  # holds: grey stone a little lighter than the wall so the climbing route reads
  tone = g.math("MULTIPLY_ADD", orand, 0.5, g.math("MULTIPLY", n_mot, 0.5))
  hold = g.ramp(tone, [(0.2, (0.03 * bv, 0.03 * bv, 0.032 * bv)), (0.55, (0.045 * bv, 0.044 * bv, 0.043 * bv)),
                       (0.9, (0.065 * bv, 0.061 * bv, 0.056 * bv))])
  # slab: pale weathered stone with dark blotches and pits (slab_topdown)
  slab = g.ramp(n_mot, [(0.25, (0.25 * sv, 0.245 * sv, 0.235 * sv)), (0.75, (0.42 * sv, 0.41 * sv, 0.385 * sv))])
  blot = g.maprange(n_blot, 0.48, 0.66, 1.0, 0.4, "SMOOTHSTEP")
  slab = g.mix(1.0, slab, blot, "MULTIPLY")
  n_spot = g.noise(pos, 6.0, 6.0, 0.7, dist=0.8)
  spot = g.maprange(n_spot, 0.55, 0.7, 1.0, 0.55, "SMOOTHSTEP")
  slab = g.mix(1.0, slab, spot, "MULTIPLY")
  n_speck = g.noise(pos, 70.0, 2.0, 0.5)
  speck = g.maprange(n_speck, 0.62, 0.72, 1.0, 0.5, "SMOOTHSTEP")
  slab = g.mix(1.0, slab, speck, "MULTIPLY")
  # hairline cracks
  wmp = g.new("ShaderNodeMapping")
  g.put(wmp.inputs["Vector"], pos)
  wn = g.new("ShaderNodeTexNoise")
  g.put(wn.inputs["Vector"], pos)
  wn.inputs["Scale"].default_value = 3.0
  wn.inputs["Detail"].default_value = 4.0
  vadd = g.new("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
  g.put(vadd.inputs[0], wn.outputs["Color"])
  vadd.inputs[1].default_value = (0.12, 0.12, 0.12)
  g.put(vadd.inputs[2], pos)
  vcr = g.new("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
  g.put(vcr.inputs["Vector"], vadd.outputs["Vector"])
  vcr.inputs["Scale"].default_value = 1.6
  crk = g.maprange(vcr.outputs["Distance"], 0.0, 0.012, 1.0, 0.0, "SMOOTHSTEP")
  crk_m = g.maprange(g.noise(pos, 2.0, 2.0, 0.5), 0.45, 0.6, 0.0, 1.0)
  crk = g.math("MULTIPLY", crk, g.math("MULTIPLY", crk_m, kind))
  crk = g.math("MULTIPLY", crk, g.maprange(g.sep(geo.outputs["Normal"])[2], 0.4, 0.8, 0.0, 1.0))
  slab = g.mix(g.math("MULTIPLY", crk, 0.7), slab, (0.03, 0.03, 0.03))
  # underside and lower sides of the slab: darker, damp rock (seen from below in the bat shot)
  under = g.maprange(nz, -0.2, -0.8, 0.0, 1.0, "SMOOTHSTEP")
  zs_ = g.sep(geo.outputs["Position"])[2]
  low = g.maprange(zs_, -0.05, -0.42, 0.0, 0.6, "SMOOTHSTEP")
  slab = g.mix(g.math("MAXIMUM", under, low), slab, g.mix(1.0, slab, (0.3, 0.3, 0.3), "MULTIPLY"))
  n_blot2 = g.noise(pos, 8.0, 4.0, 0.55, dist=0.5)
  hold = g.mix(1.0, hold, g.maprange(n_blot2, 0.3, 0.7, 0.65, 1.3), "MULTIPLY")
  ao = g.new("ShaderNodeAmbientOcclusion", samples=8)
  ao.inputs["Distance"].default_value = 0.06
  aok = g.maprange(ao.outputs["AO"], 0.3, 1.0, 0.35, 1.0)
  hold = g.mix(1.0, hold, aok, "MULTIPLY")
  col = g.mix(kind, hold, slab)
  grit = g.maprange(n_grit, 0.3, 0.7, 0.8, 1.15)
  col = g.mix(1.0, col, grit, "MULTIPLY")
  pk = g.maprange(pits, 0.0, 1.0, 1.0, 0.55)
  col = g.mix(1.0, col, pk, "MULTIPLY")
  # dust on the tops of the holds (climbed on), lighter on the slab
  up = g.maprange(nz, 0.55, 0.9, 0.0, 1.0, "SMOOTHSTEP")
  dn = g.maprange(n_grit, 0.3, 0.6, 0.2, 1.0)
  dmask = g.math("MULTIPLY", g.math("MULTIPLY", up, dn), g.math("MULTIPLY_ADD", kind, -0.2, 0.4))
  dv_ = float(P["dust_value"])
  col = g.mix(dmask, col, (0.1 * dv_, 0.093 * dv_, 0.082 * dv_))
  g.put(bsdf.inputs["Base Color"], col)
  rough = g.maprange(n_grit, 0.3, 0.7, 0.82, 0.96)
  g.put(bsdf.inputs["Roughness"], rough)
  bsdf.inputs["Specular IOR Level"].default_value = 0.4
  g.put(bsdf.inputs["Normal"], nrm)

  for ob in ctx["bpy"].data.objects:
    if ob.type == "MESH" and ob.data.materials and ob.data.materials[0] == mat:
      ob["pit_kind"] = 1.0 if ("slab" in ob.name) else 0.0
  return mat


# ---------------------------------------------------------------------------------------------- robot dust
def _part_strength(name):
  table = [("ankle_roll", 0.9), ("ankle_pitch", 0.85), ("knee", 0.62), ("rubber_hand", 0.75),
           ("wrist_yaw", 0.55), ("wrist_pitch", 0.5), ("wrist_roll", 0.45), ("elbow", 0.3), ("hip_yaw", 0.28),
           ("hip_roll", 0.16), ("hip_pitch", 0.16), ("shoulder_yaw", 0.18), ("shoulder", 0.1), ("pelvis", 0.14),
           ("waist", 0.12), ("torso", 0.1), ("logo", 0.03), ("head", 0.04)]
  for key, v in table:
    if key in name:
      return v
  return 0.1


def _robot_dust(ctx, P):
  bpy, np = ctx["bpy"], ctx["np"]
  amt = float(P["dust_robot"])
  if amt <= 0:
    return 0
  QUAT = ctx["QUAT"]
  geoms = ctx["geoms"]
  made = 0
  for k, ob in enumerate(ctx["robot_objs"]):
    if not ob.material_slots:
      continue
    base = ob.material_slots[0].material
    if base is None or not base.use_nodes:
      continue
    mname = geoms[k]["mesh"] if k < len(geoms) else ob.name
    s = min(1.0, _part_strength(mname) * amt)
    # anatomical 'down' in the part's local frame, from the first (standing) frame
    w, x, y, z = (float(q) for q in QUAT[0, k])
    Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    down = Rm.T @ np.array([0.0, 0.0, -1.0])
    vs = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", vs)
    proj = vs.reshape(-1, 3) @ down
    lo, hi = float(proj.min()), float(proj.max())
    m = base.copy()
    m.name = "pit_dust_%s" % mname
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
      continue
    g = _NB(bpy, m)
    tc = g.new("ShaderNodeTexCoord")
    pos = tc.outputs["Object"]
    vm = g.new("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    g.put(vm.inputs[0], pos)
    vm.inputs[1].default_value = tuple(down)
    grad = g.maprange(vm.outputs["Value"], lo + 0.2 * (hi - lo), hi, 0.0, 1.0, "SMOOTHSTEP")
    is_low = any(t in mname for t in ("knee", "hip_yaw", "ankle"))
    amount = g.math("MULTIPLY", g.math("MULTIPLY_ADD", grad, 0.55 if is_low else 0.2, 0.45 if is_low else 0.8), s)
    n1 = g.noise(pos, 16.0, 6.0, 0.6, dist=0.3)
    n2 = g.noise(pos, 120.0, 3.0, 0.5)
    # Blender noise sits in a narrow band around 0.5: expand it, then add the per-part amount
    v = g.math("MULTIPLY_ADD", g.math("SUBTRACT", n1, 0.5), 2.2, g.math("MULTIPLY", g.math("SUBTRACT", n2, 0.5), 1.2))
    v = g.math("MULTIPLY_ADD", amount, 1.25, g.math("SUBTRACT", v, 0.05))
    dust = g.math("MULTIPLY", g.math("MINIMUM", g.math("MAXIMUM", v, 0.0), 1.0), 0.82)
    # darker dirt smears on hands, feet and knees
    n3 = g.noise(pos, 9.0, 5.0, 0.6, dist=0.6)
    dirt_amt = 0.5 * s if any(t in mname for t in ("hand", "ankle", "knee", "wrist")) else 0.12 * s
    dv = g.math("MULTIPLY_ADD", g.math("SUBTRACT", n3, 0.5), 3.0, dirt_amt - 0.12)
    dirt = g.math("MULTIPLY", g.math("MINIMUM", g.math("MAXIMUM", dv, 0.0), 1.0), 0.7)

    def src(name):
      sk = bsdf.inputs[name]
      if sk.is_linked:
        return sk.links[0].from_socket
      dv = sk.default_value
      return tuple(dv) if hasattr(dv, "__len__") else float(dv)

    bc, rgh, met = src("Base Color"), src("Roughness"), src("Metallic")
    coat = src("Coat Weight")
    for name in ("Base Color", "Roughness", "Metallic", "Coat Weight"):
      for lk in list(bsdf.inputs[name].links):
        nt.links.remove(lk)
    dark_part = isinstance(bc, tuple) and sum(bc[:3]) < 0.5
    dcol = (0.25, 0.222, 0.183) if not dark_part else (0.15, 0.138, 0.12)
    col = g.mix(dirt, bc, (0.055, 0.05, 0.043))
    col = g.mix(dust, col, dcol)
    g.put(bsdf.inputs["Base Color"], col)
    dd = g.math("MAXIMUM", dust, dirt)
    g.put(bsdf.inputs["Roughness"], g.mixf(dd, rgh, 0.93))
    g.put(bsdf.inputs["Metallic"], g.mixf(dd, met, 0.0))
    g.put(bsdf.inputs["Coat Weight"], g.mixf(dd, coat, 0.0))
    ob.material_slots[0].link = "OBJECT"
    ob.material_slots[0].material = m
    made += 1
  return made


# ---------------------------------------------------------------------------------------------- rock boxes
def _vnoise3(np, P, cell, seed):
  """Trilinear value noise at points P (N,3), lattice cell size `cell`. [0,1]."""
  f = P / cell
  i0 = np.floor(f).astype(np.int64)
  t = f - i0
  w = t * t * (3 - 2 * t)
  out = np.zeros(len(P))
  for dx in (0, 1):
    for dy in (0, 1):
      for dz in (0, 1):
        wx = w[:, 0] if dx else 1 - w[:, 0]
        wy = w[:, 1] if dy else 1 - w[:, 1]
        wz = w[:, 2] if dz else 1 - w[:, 2]
        h = _hash(i0[:, 0] + dx + 7919 * (i0[:, 2] + dz), i0[:, 1] + dy, seed, np)
        out += wx * wy * wz * h
  return out


def _facets3(np, P, cell, seed, slope=0.25, step=0.3):
  """Angular facets at points P (N,3): nearest jittered cell centre's tilted plane (dimensionless)."""
  f = P / cell
  i0 = np.floor(f).astype(np.int64)
  best = np.full(len(P), np.inf)
  hv = np.zeros(len(P))
  for dx in (-1, 0, 1):
    for dy in (-1, 0, 1):
      for dz in (-1, 0, 1):
        c = i0 + np.array([dx, dy, dz])
        a = c[:, 0] + 7919 * c[:, 2]
        b = c[:, 1]
        fp = c + 0.1 + 0.8 * np.stack([_hash(a, b, seed + j, np) for j in range(3)], 1)
        d = f - fp
        d2 = (d * d).sum(1)
        g = np.stack([_hash(a, b, seed + 10 + j, np) for j in range(3)], 1) - 0.5
        h = (g * d).sum(1) * 2 * slope + (_hash(a, b, seed + 20, np) - 0.5) * step
        m = d2 < best
        best = np.where(m, d2, best)
        hv = np.where(m, h, hv)
  return hv


def _fbm3(np, P, cell, seed, octaves=3):
  v, a, tot = 0.0, 1.0, 0.0
  for o in range(octaves):
    v = v + a * _vnoise3(np, P, cell / 2 ** o, seed + 31 * o)
    tot += a
    a *= 0.5
  return v / tot


def _rock_box_mesh(ctx, name, lo, hi, d, seed, amp=0.007, r=0.012, chip=0.0, keep=None, under=0.0,
                   under_drop=None, wedge=None):
  """Rough-rock mesh for the axis-aligned box [lo, hi]. The top face stays flat (z = hi[2]) inside `keep`
  [(x0, x1, y0, y1)] and everywhere away from its edges; sides and bottom are rounded and noisy; top edges
  outside `keep` are chipped by up to `chip` m; the bottom gets an extra `under` m of noise."""
  np, bpy, bmesh, Vector = ctx["np"], ctx["bpy"], ctx["bmesh"], ctx["Vector"]
  lo = np.array(lo, float)
  hi = np.array(hi, float)
  n = np.maximum(2, np.round((hi - lo) / d).astype(int))
  ax = [np.linspace(lo[i], hi[i], n[i] + 1) for i in range(3)]
  bm = bmesh.new()

  def grid(fn, A, B):
    vs = [[bm.verts.new(fn(a, b)) for b in B] for a in A]
    for i in range(len(A) - 1):
      for j in range(len(B) - 1):
        bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))

  X, Y, Z = ax
  grid(lambda a, b: (a, b, hi[2]), X, Y)
  grid(lambda a, b: (a, b, lo[2]), X, Y)
  grid(lambda a, b: (a, lo[1], b), X, Z)
  grid(lambda a, b: (a, hi[1], b), X, Z)
  grid(lambda a, b: (lo[0], a, b), Y, Z)
  grid(lambda a, b: (hi[0], a, b), Y, Z)
  bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
  me = bpy.data.meshes.new(name)
  bm.to_mesh(me)
  bm.free()
  co = np.empty(len(me.vertices) * 3)
  me.vertices.foreach_get("co", co)
  V = co.reshape(-1, 3)
  q = np.clip(V, lo + r, hi - r)
  dv = V - q
  ln = np.linalg.norm(dv, axis=1, keepdims=True)
  nrm = dv / np.maximum(ln, 1e-9)
  V = q + nrm * r
  top = nrm[:, 2] > 0.92
  bottom = nrm[:, 2] < -0.7
  nz_ = _fbm3(np, V, 0.06, seed, 3) - 0.5
  big = _fbm3(np, V, 0.25, seed + 5, 2) - 0.5
  fac = _facets3(np, V, 0.045, seed + 3) + 0.5 * _facets3(np, V, 0.018, seed + 4)
  disp = (nz_ * 2 * amp * 0.6 + big * 2 * amp * 0.8 + fac * amp * 2.2)
  disp = np.where(top, disp * 0.12, disp)
  if under > 0:
    ub = _fbm3(np, V, 0.18, seed + 9, 3) - 0.5
    disp = np.where(bottom, disp + ub * 2 * under, disp)
  # chipped top edges (outside the keep zones)
  if chip > 0:
    dx_edge = np.minimum(V[:, 0] - lo[0], hi[0] - V[:, 0])
    dy_edge = np.minimum(V[:, 1] - lo[1], hi[1] - V[:, 1])
    de = np.minimum(dx_edge, dy_edge)
    dzt = hi[2] - V[:, 2]
    near = np.clip(1 - np.hypot(np.maximum(de, 0), np.maximum(dzt, 0)) / 0.07, 0, 1)
    cn = _fbm3(np, V * np.array([1, 1, 0.2]), 0.1, seed + 13, 2)
    cm = _ss(0.45, 0.7, cn, np) * near
    if keep:
      for (x0, x1, y0, y1) in keep:
        inside = (V[:, 0] > x0) & (V[:, 0] < x1) & (V[:, 1] > y0) & (V[:, 1] < y1)
        cm = np.where(inside, 0.0, cm)
    disp = disp - cm * chip
  if under_drop is not None:
    disp = np.where(bottom, disp + under_drop(V), disp)
  V = V + nrm * disp[:, None]
  V[:, 2] = np.minimum(V[:, 2], hi[2])
  if wedge is not None:
    # a stone growing out of the wall: the underside rises and the sides narrow toward the free end
    cx_, cy_, rw, taper_z, taper_y = wedge
    rr = np.hypot(V[:, 0] - cx_, V[:, 1] - cy_)
    t = np.clip((rw - rr) / max(float((rw - rr).max()), 1e-3), 0, 1)
    zc = hi[2]
    V[:, 2] = zc - (zc - V[:, 2]) * (1 - taper_z * t ** 1.3)
    ux, uy = (V[:, 0] - cx_) / np.maximum(rr, 1e-6), (V[:, 1] - cy_) / np.maximum(rr, 1e-6)
    cmid = (lo + hi) * 0.5
    lat = -(V[:, 0] - cmid[0]) * uy + (V[:, 1] - cmid[1]) * ux
    shrink = lat * taper_y * t
    V[:, 0] += shrink * uy
    V[:, 1] -= shrink * ux
  # the top stays exactly flat away from chips and rounding
  flat = top & (V[:, 2] > hi[2] - 0.003)
  V[flat, 2] = np.minimum(V[flat, 2], hi[2])
  me.vertices.foreach_set("co", V.astype(np.float32).ravel())
  me.update()
  me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
  if hasattr(me, "set_sharp_from_angle"):
    me.set_sharp_from_angle(angle=1.0)
  return me


def _rebuild_holds_and_slab(ctx, P):
  """Replace the box meshes of the holds and the slab with rough rock meshes of the same footprint."""
  bpy, np = ctx["bpy"], ctx["np"]
  boxes = [b for b in ctx["SET"]["boxes"] if b["name"] not in ("set_wall", "set_floor")]
  boxes += list(ctx["PIT"].get("extra_boxes", []))
  slab = [b for b in boxes if "slab" in b["name"]]
  holds = [b for b in boxes if "slab" not in b["name"]]
  made = 0
  for i, b in enumerate(holds):
    ob = bpy.data.objects.get(b["name"])
    if ob is None:
      continue
    pos, sz = np.array(b["pos"]), np.array(b["size"])
    lo_, hi_ = pos - sz, pos + sz
    # sink the back of the stone 4 cm into the wall so relief never opens a gap behind it
    rad = np.array([pos[0] - ctx["CX"], pos[1] - ctx["CY"]])
    ax = int(np.argmax(np.abs(rad)))
    if rad[ax] > 0:
      hi_[ax] += 0.04
    else:
      lo_[ax] -= 0.04
    me = _rock_box_mesh(ctx, "pit_hold_%s" % b["name"], lo_, hi_, 0.01, P["seed"] * 31 + i,
                        amp=float(P["hold_amp"]), r=min(0.02, float(sz.min()) * 0.45), chip=float(P["hold_chip"]),
                        wedge=(ctx["CX"], ctx["CY"], ctx["R"] + 0.01, 0.4, 0.18))
    old = ob.data
    ob.data = me
    me.materials.append(ctx["MAT_BLOCK"])
    for mdf in list(ob.modifiers):
      ob.modifiers.remove(mdf)
    if old.users == 0:
      bpy.data.meshes.remove(old)
    made += 1
  if slab:
    lo = np.min([np.array(b["pos"]) - np.array(b["size"]) for b in slab], 0)
    hi = np.max([np.array(b["pos"]) + np.array(b["size"]) for b in slab], 0)
    CX, CY, R = ctx["CX"], ctx["CY"], ctx["R"]

    def drop(V):
      # the ledge thickens toward the wall it grows out of
      rr = np.hypot(V[:, 0] - CX, V[:, 1] - CY)
      return 0.16 * _ss(R - 1.6, R - 0.2, rr, np)

    keep = [(-0.55, 0.06, -0.42, 0.42)]
    me = _rock_box_mesh(ctx, "pit_slab_mesh", lo, hi, 0.03, P["seed"] * 17 + 3, amp=0.016, r=0.01,
                        chip=0.04, keep=keep, under=0.07, under_drop=drop)
    first = bpy.data.objects.get(slab[0]["name"])
    for j, b in enumerate(slab):
      ob = bpy.data.objects.get(b["name"])
      if ob is None:
        continue
      if ob == first:
        old = ob.data
        ob.data = me
        me.materials.append(ctx["MAT_BLOCK"])
        for mdf in list(ob.modifiers):
          ob.modifiers.remove(mdf)
        if old.users == 0:
          bpy.data.meshes.remove(old)
      else:
        ob.hide_render = True
        ob.hide_viewport = True
    made += 1
  return made


# ---------------------------------------------------------------------------------------------- rubble
def _rubble(ctx, P):
  bpy, np, bmesh = ctx["bpy"], ctx["np"], ctx["bmesh"]
  Vector = ctx["Vector"]
  n_want = int(P["rubble"])
  slabs = [b for b in ctx["SET"]["boxes"] if b["name"] == "set_slab"] + \
          [b for b in ctx["PIT"].get("extra_boxes", []) if "slab" in b["name"]]
  if n_want <= 0 or not slabs:
    return 0
  rng = np.random.default_rng(P["seed"] + 5)
  R, CX, CY = ctx["R"], ctx["CX"], ctx["CY"]
  POS = ctx["POS"]
  low = POS[:, :, :][POS[:, :, 2] < 0.7]  # robot parts near slab level, all frames
  cand = []
  lo = np.min([np.array(b["pos"]) - np.array(b["size"]) for b in slabs], 0)
  hi = np.max([np.array(b["pos"]) + np.array(b["size"]) for b in slabs], 0)
  top = float(hi[2])
  for _ in range(n_want * 40):
    px = rng.uniform(lo[0] + 0.09, hi[0] - 0.09)
    py = rng.uniform(lo[1] + 0.09, hi[1] - 0.09)
    rr = np.hypot(px - CX, py - CY)
    if rr > R - 0.06:
      continue
    # mostly along the outer edges and against the wall, a few scattered
    edge = min(px - lo[0], hi[0] - px, py - lo[1], hi[1] - py) - 0.09
    wall = R - rr
    if rng.random() > max(0.08, np.exp(-edge / 0.1), np.exp(-wall / 0.3)):
      continue
    if len(low) and np.min(np.hypot(low[:, 0] - px, low[:, 1] - py)) < 0.4:
      continue
    cand.append((px, py, top))
    if len(cand) >= n_want:
      break
  mat = ctx["MAT_BLOCK"]
  made = 0
  for i, (px, py, top) in enumerate(cand[:n_want]):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    sc = rng.uniform(0.012, 0.05) * (1.0 if rng.random() > 0.12 else 2.0)
    ax = np.array([rng.uniform(0.8, 1.4), rng.uniform(0.6, 1.1), rng.uniform(0.25, 0.55)]) * sc
    ph = rng.uniform(0, 6.28, 3)
    yaw = rng.uniform(0, 6.28)
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    for v in bm.verts:
      x, y, z = v.co
      n = 1 + 0.22 * np.sin(5.1 * x + ph[0]) * np.sin(4.3 * y + ph[1]) + 0.12 * np.sin(7.7 * z + ph[2])
      x, y, z = x * ax[0] * n, y * ax[1] * n, max(z, -0.4) * ax[2] * n
      v.co = Vector((px + cy_ * x - sy_ * y, py + sy_ * x + cy_ * y, z))
    zmin = min(v.co.z for v in bm.verts)
    for v in bm.verts:
      v.co.z += top - zmin - 0.25 * ax[2]
    me = bpy.data.meshes.new("pit_rubble_%d" % i)
    bm.to_mesh(me)
    bm.free()
    ob = ctx["new_obj"]("pit_rubble_%d" % i, me, mat)
    ob["pit_kind"] = 0.0
    made += 1
  return made


# ---------------------------------------------------------------------------------------------- wall ledges
def _robot_points(ctx, cell=0.02, per_part=96):
  """Points on the robot's surface over the whole motion: decimated vertices of every part, posed at every sim
  frame, merged on a `cell` grid. Used for clearance tests (link origins alone miss feet, hands and shins)."""
  np = ctx["np"]
  POS, QUAT = ctx["POS"], ctx["QUAT"]
  rng = np.random.default_rng(12345)
  keys = []
  for k, ob in enumerate(ctx["robot_objs"]):
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    if n > per_part:
      co = co[rng.choice(n, per_part, replace=False)]
    q = QUAT[:, k].astype(np.float64)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Rm = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                   np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                   np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    Pw = (POS[:, k][:, None, :].astype(np.float64) + np.einsum("tij,nj->tni", Rm, co)).reshape(-1, 3)
    keys.append(np.unique(np.round(Pw / cell).astype(np.int64), axis=0))
  return np.unique(np.vstack(keys), axis=0).astype(np.float64) * cell


def _box_dist(np, Q, c, hx):
  """Distance from local points Q (N,3) to the axis-aligned box centre c, half extents hx."""
  d = np.maximum(np.abs(Q - c) - hx, 0.0)
  return np.sqrt((d * d).sum(1))


def _wall_ledges(ctx, P):
  """Protruding stones and ledges scattered over the whole shaft wall, the same rough-rock family (shape generator,
  sizes, material) as the climbing holds: long thin ledges, blocks and short stubs, some broken off or tilted,
  each sitting in a course of the wall's masonry and running 16 cm back into it. Density = horizontal bands x
  patches (dense clusters, bare stretches), thinner in the dark lower shaft. Every stone is an instance of one of
  `ledge_protos` meshes. Kept clear of every robot surface point at every frame, every camera path, the physics
  set (slab, beam, holds), the gap between the slab and the wall, the touch zones, holes and bat cracks."""
  np, bpy = ctx["np"], ctx["bpy"]
  from mathutils import Matrix
  from mathutils.kdtree import KDTree
  amt = float(P["ledges"])
  lay = ctx.get("_pit_layout")
  if amt <= 0 or lay is None:
    return 0
  t0 = time.time()
  R, CX, CY, RIM, BOT = ctx["R"], ctx["CX"], ctx["CY"], ctx["RIM"], ctx["BOT"]
  L, sg, zg, TG, HG, C, z_det = (lay[k] for k in ("L", "sg", "zg", "TG", "HG", "C", "z_det"))
  rng = np.random.default_rng(int(P["seed"]) * 101 + 7)
  EMB, H0 = 0.16, 0.12
  # ---- prototypes: long ledges, blocks, short stubs (like the hero's F1 / F2-F3 and the climb holds)
  protos = []
  for i in range(int(P["ledge_protos"])):
    cls = i % 3
    if cls == 0:
      dep, wid = rng.uniform(0.14, 0.24), rng.uniform(0.5, 1.0)
    elif cls == 1:
      dep, wid = rng.uniform(0.10, 0.18), rng.uniform(0.24, 0.48)
    else:
      dep, wid = rng.uniform(0.06, 0.11), rng.uniform(0.15, 0.32)
    me = _rock_box_mesh(ctx, "pit_ledge_proto_%d" % i, (-dep, -wid / 2, -H0 / 2), (EMB, wid / 2, H0 / 2), 0.012,
                        int(P["seed"]) * 53 + i, amp=rng.uniform(0.009, 0.016), r=rng.uniform(0.016, 0.032),
                        chip=rng.uniform(0.03, 0.06), under=0.015,
                        wedge=(-R, 0.0, R + 0.01, rng.uniform(0.2, 0.55), rng.uniform(0.05, 0.25)))
    if rng.random() < 0.35:
      # broken off: a rough fracture plane across the free end
      co = np.empty(len(me.vertices) * 3)
      me.vertices.foreach_get("co", co)
      V = co.reshape(-1, 3)
      xcut = -dep * rng.uniform(0.5, 0.8) + rng.uniform(-0.35, 0.35) * V[:, 1] + rng.uniform(-0.6, 0.6) * V[:, 2]
      cut = V[:, 0] < xcut
      if cut.any():
        V[cut, 0] = xcut[cut] + (_fbm3(np, V[cut], 0.03, i + 77, 2) - 0.5) * 0.01
        dep = float(-V[:, 0].min())
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.update()
        if hasattr(me, "set_sharp_from_angle"):
          me.set_sharp_from_angle(angle=1.0)
    me.materials.append(ctx["MAT_BLOCK"])
    protos.append(dict(me=me, cls=cls, dep=dep, wid=wid))
  by_cls = [[k for k, p in enumerate(protos) if p["cls"] == c] for c in range(3)]

  # ---- density: bands x patches, thinner in the dark depths
  ns_ = int(round(C / 0.1))
  z_lo = BOT + float(P["ledge_bottom"])
  z_hi = RIM - float(P["ledge_top"])
  s_g = np.arange(ns_) * (C / ns_)
  z_g = np.arange(z_lo, z_hi + 1e-6, 0.1)
  pat = _fbm(s_g, z_g, 2.4, 1.8, C, L.seed + 301, np, 3)
  patch = 0.18 + 1.3 * _ss(0.36, 0.62, pat, np)
  nb = max(3, int((z_hi - z_lo) / 2.0))
  # random bands, plus two just under the rim (the part of the shaft the cameras see most)
  bz = np.concatenate([rng.uniform(z_lo, z_hi, nb), [z_hi - rng.uniform(0.2, 0.45), z_hi - rng.uniform(1.0, 1.5)]])
  bw = np.concatenate([rng.uniform(0.2, 0.55, nb), [0.3, 0.45]])
  ba = np.concatenate([rng.uniform(1.0, 2.6, nb), [1.8, 1.4]])
  band = 0.8 + (ba[None, :] * np.exp(-((z_g[:, None] - bz[None, :]) / bw[None, :]) ** 2)).sum(1)
  deep = np.where(z_g > z_det, 1.0, float(P["ledge_deep"]))
  D = patch * (band * deep)[:, None]
  Dmax = float(D.max())

  # ---- clearance data
  RP = _robot_points(ctx)
  kd = KDTree(len(RP))
  for i, p in enumerate(RP):
    kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
  kd.balance()
  cams = []
  for s_ in ctx["shots"]:
    p0 = np.array(s_["pos"], float)
    p1 = np.array(s_.get("pos_end", s_["pos"]), float)
    cams += [p0 + (p1 - p0) * u for u in np.linspace(0, 1, 61)]
  cams = np.array(cams)
  boxes = [b for b in ctx["SET"]["boxes"] if b["name"] not in ("set_wall", "set_floor") and
           not b["name"].startswith("set_ring_")]
  boxes += list(ctx["PIT"].get("extra_boxes", []))
  excl = [(np.array(b["pos"], float) - np.array(b["size"], float) - 0.12,
           np.array(b["pos"], float) + np.array(b["size"], float) + 0.12) for b in boxes]
  for b in boxes:
    if b["name"] == "set_slab":
      # the gap the robot leaps: between the slab's wall-side end and the wall, from well below to above the slab
      lo_, hi_ = np.array(b["pos"], float) - np.array(b["size"], float), np.array(b["pos"], float) + np.array(b["size"], float)
      ex_ = math.radians(ctx["exit_azimuth_deg"])
      wx, wy = CX + R * math.cos(ex_), CY + R * math.sin(ex_)
      gx0, gx1 = min(hi_[0], wx) - 0.3, max(hi_[0], wx) + 0.3
      excl.append((np.array([gx0, lo_[1] - 0.25, lo_[2] - 2.5]), np.array([gx1, hi_[1] + 0.25, hi_[2] + 1.0])))
  rcl, ccl = float(P["ledge_robot_clear"]), float(P["ledge_cam_clear"])

  col = bpy.data.collections.new("pit_ledges")
  ctx["scene"].collection.children.link(col)
  area = C * (z_hi - z_lo)
  target = int(round(float(P["ledge_rate"]) * amt * area))
  PS, PZ, PW, PH = [], [], [], []
  rej = dict(course=0, spacing=0, zone=0, hole=0, robot=0, camera=0, set=0)
  min_r, min_c = 9.0, 9.0
  made = 0
  for att in range(target * 80):
    if made >= target:
      break
    s = rng.uniform(0, C)
    z = rng.uniform(z_lo, z_hi)
    if rng.random() * Dmax > D[min(int((z - z_lo) / 0.1), len(z_g) - 1), int(s / (C / ns_)) % ns_]:
      continue
    # sit in a course of the masonry
    c = int(np.clip(np.searchsorted(L.zb, z, "right") - 1, 0, L.nc - 1))
    zb0, zb1 = float(L.zb[c]), float(L.zb[c + 1])
    hc = zb1 - zb0
    if hc < 0.075 or bool(L.hole_course[c]):
      rej["course"] += 1
      continue
    hgt = float(np.clip(hc * rng.uniform(0.72, 0.92), 0.065, 0.2))
    zc = 0.5 * (zb0 + zb1) if hc < hgt + 0.06 else (zb0 + 0.5 * hgt + 0.02 if rng.random() < 0.5 else zb1 - 0.5 * hgt - 0.02)
    zc += rng.normal(0, 0.006)
    if zc + 0.5 * hgt > z_hi or zc - 0.5 * hgt < z_lo:
      rej["course"] += 1
      continue
    u = rng.random()
    cls = 0 if u < 0.28 else (1 if u < 0.8 else 2)
    k = by_cls[cls][int(rng.integers(len(by_cls[cls])))]
    pr = protos[k]
    sx, sy, sz = rng.uniform(0.75, 1.15), rng.uniform(0.8, 1.25), hgt / H0
    dep, wid = pr["dep"] * sx, pr["wid"] * sy
    hw = 0.5 * wid
    if PS:
      dsx = np.abs(np.mod(np.array(PS) - s + C / 2, C) - C / 2)
      if ((dsx < np.array(PW) + hw + 0.12) & (np.abs(np.array(PZ) - zc) < np.array(PH) + 0.5 * hgt + 0.1)).any():
        rej["spacing"] += 1
        continue
    # wall under the footprint: no touch zone, no lens clamp, no hole; the stone stands out from its proudest point
    s1 = np.mod(s + np.linspace(-hw, hw, 9), C)
    z1 = np.linspace(zc - 0.5 * hgt, zc + 0.5 * hgt, 5)
    Ti = _sample_grid(np, sg, zg, TG, s1, z1, C)
    Hi = _sample_grid(np, sg, zg, HG, s1, z1, C)
    if Ti.max() > 0.2 or Hi.min() < 0.3:
      rej["zone"] += 1
      continue
    h, _, _, _, hm = _field(ctx, L, s1, z1, False, Ti, Hi)
    near_crack = any(np.hypot((np.mod(s - es + C / 2, C) - C / 2) / (ea + 0.35), (zc - ez) / (eb + 0.35)) < 1.0
                     for (es, ez, ea, eb, ed) in L.extra)
    if hm.max() > 0.12 or near_crack:
      rej["hole"] += 1
      continue
    r0 = R - float(h.max())
    th = s / R
    pitch, roll, yawj = rng.normal(0, 3.0), rng.normal(0, 2.5), rng.normal(0, 3.5)
    if rng.random() < 0.16:
      pitch += rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 11.0)
      roll += rng.uniform(-5.0, 5.0)
    a, b, g_ = (math.radians(v) for v in (roll, pitch, yawj))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(g_), -math.sin(g_), 0], [math.sin(g_), math.cos(g_), 0], [0, 0, 1]])
    M0 = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    M = M0 @ Ry @ Rx @ Rz
    o = np.array([CX + r0 * math.cos(th), CY + r0 * math.sin(th), zc])
    # clearance of the protruding part (local box x in [-dep, 0.02])
    cl_ = np.array([-0.5 * dep + 0.01, 0.0, 0.0])
    hx_ = np.array([0.5 * dep + 0.01, hw, 0.5 * hgt])
    cw = o + M @ cl_
    rad = float(np.linalg.norm(hx_))
    hits = kd.find_range((float(cw[0]), float(cw[1]), float(cw[2])), rad + rcl)
    if hits:
      Q = (np.array([hh[0][:] for hh in hits]) - o) @ M
      dr = float(_box_dist(np, Q, cl_, hx_).min())
      if dr < rcl:
        rej["robot"] += 1
        continue
      min_r = min(min_r, dr)
    dcam = float(_box_dist(np, (cams - o) @ M, cl_, hx_).min())
    if dcam < ccl:
      rej["camera"] += 1
      continue
    min_c = min(min_c, dcam)
    full_c = np.array([0.5 * (EMB * sx - dep), 0.0, 0.0])
    full_h = np.array([0.5 * (EMB * sx + dep), hw, 0.5 * hgt])
    corners = np.array([[sx_, sy_, sz_] for sx_ in (-1, 1) for sy_ in (-1, 1) for sz_ in (-1, 1)]) * full_h + full_c
    cw8 = o + corners @ M.T
    blo, bhi = cw8.min(0), cw8.max(0)
    if any((blo < e1).all() and (bhi > e0).all() for e0, e1 in excl):
      rej["set"] += 1
      continue
    ob = bpy.data.objects.new("pit_ledge_%d" % made, pr["me"])
    col.objects.link(ob)
    ob.matrix_world = Matrix.Translation(o.tolist()) @ Matrix(M.tolist()).to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ob["pit_kind"] = 0.0
    PS.append(s)
    PZ.append(zc)
    PW.append(hw)
    PH.append(0.5 * hgt)
    made += 1
  # independent check: true nearest robot surface point to every placed stone (any frame)
  chk = 9.0
  for ob in col.objects:
    Mw = np.array(ob.matrix_world)
    o = Mw[:3, 3]
    S_ = np.linalg.norm(Mw[:3, :3], axis=0)
    M = Mw[:3, :3] / S_
    co = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    Vw = co.reshape(-1, 3) * S_ @ M.T + o
    cw = Vw.mean(0)
    rad = float(np.linalg.norm(Vw - cw, axis=1).max())
    hits = kd.find_range((float(cw[0]), float(cw[1]), float(cw[2])), rad + 1.0)
    if hits:
      Q = np.array([hh[0][:] for hh in hits])
      sub = Vw[:: max(1, len(Vw) // 400)]
      chk = min(chk, float(np.sqrt(((Q[:, None, :] - sub[None, :, :]) ** 2).sum(-1)).min()))
  print("[pit] ledges: %d stones (target %d, %d protos) over %.0f m2 in %.1fs; rejected %s; min robot dist %.2f m "
        "(check on mesh vertices: %.2f m), min camera dist %.2f m" % (made, target, len(protos), area, time.time() - t0,
                                                                      rej, min_r, chk, min_c))
  return made


# ---------------------------------------------------------------------------------------------- entry points
def build(ctx):
  t0 = time.time()
  P = dict(DEFAULTS)
  P.update(ctx["PIT"].get("pit", {}) or {})
  ob, img = _build_shaft(ctx, P)
  _wall_material(ctx, P, img)
  nb = _rebuild_holds_and_slab(ctx, P)
  _block_material(ctx, P)
  nr = _rubble(ctx, P)
  nl = _wall_ledges(ctx, P)
  nd = _robot_dust(ctx, P)
  print("[pit] built in %.1fs: rock holds/slab %d, rubble %d, wall ledges %d, dusty robot parts %d" % (
    time.time() - t0, nb, nr, nl, nd))


def post(ctx):
  pass
