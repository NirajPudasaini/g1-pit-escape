"""wellhead: the well-head around the pit mouth, after the movie's escape ending.

A low rubble-stone parapet sits on the ground at the rim. Its inner face is flush with the shaft wall (radius R) so
from inside the pit it reads as the top courses of the shaft continuing upward; outside it is irregular, weathered
rubble with recessed mortar and a rough capping. In the hero scene a collapsed gap, centred on the exit azimuth and
sized from the recorded robot motion (nothing within `clearance` of any robot part that is ever above the rim), lets
the robot step out: the wall steps down to a broken stub on each side and fallen stones lie beside the gap, away from
the robot's path and from the low cameras' sight lines. Props: big coils of three-strand hemp rope (one with its end
draped down the outer face), a second loose coil on the ground, a dented dark-iron bucket lying on its side with a
chain, a dirt fillet and gravel along the outer foot of the wall. The climb scene gets the same parapet, no gap.

Stones are convex hulls of jittered boxes, bevelled, then rounded by a creased subdivision and a small lumpy
displacement; per-stone tone/brightness come from a face attribute (wh_rand), the weathering crust from wh_part.
With inner_style="shaft" the inner face is a band using the shaft's own material, UVs and displacement; post()
re-syncs it with whatever the 'shaft' object carries after all modules have built. build() leaves
ctx['wellhead'] = {r_in, r_out, top, gap} so later modules can keep their scatter off the ring.

All tunables: SH['pit']['wellhead'] = {...}; see DEFAULTS. Every object/material/texture name starts with
'wellhead_' (the band deliberately shares the shaft's material).
"""

import math

DEFAULTS = dict(
  seed=11,
  height=0.64,            # mean parapet height above the rim (m)
  height_var=0.035,       # slow undulation of the top along the ring (m)
  thickness=0.52,         # wall thickness at the base (m)
  batter=0.05,            # the outer face leans in by this much at the top (m)
  inner_offset=0.0,       # inner face radius = R + inner_offset (flush with the shaft)
  inner_style="shaft",    # "shaft": the inner face continues the shaft surface (its material, UVs, displacement);
                          # "stones": dressed stones in tight courses; "rubble": the same rubble as the outer face
                          # (weathered crust, recessed mortar), for a shaft whose relief is geometry (pit module)
  band_segments=256,      # angular resolution of the shaft mesh (to match its displacement at the rim)
  subdiv=1,               # subdivision level that rounds the stones (0 = faceted)
  crease=0.55,            # edge crease on the stones under that subdivision (0 = soft pebbles, 1 = sharp)
  clearance=0.45,         # min horizontal distance from any robot part above the rim to wall, rubble, props (m)
  gap="auto",             # "auto": gap at the exit in the hero scene, none in the climb scene; False: never
  gap_margin=0.05,        # extra arc beyond the clearance limit on each side of the gap (m)
  ramp=(0.95, 0.42),      # length of the collapsed, stepped-down wall on the CCW (+y for the hero) and CW side (m)
  ramp_low=0.13,          # wall height left at the gap edges (m)
  rubble=30,              # fallen stones beside the gap
  gravel=260,             # small stones and grit along the outer foot of the wall
  albedo=0.30,            # scene albedo scale for all well-head materials (the set is lit for dark albedos)
  stone_contrast=1.0,     # spread of the per-stone tones
  inner_slate=0.55,       # inner_style "rubble": how far the inner-face stones are toned toward the shaft's grey slate
  grime=1.0,              # dark weathering crust on the outer face
  berm=True,              # dirt fillet along the outer foot
  ropes=True,
  bucket=True,
  coil_az=None,           # azimuth (deg) of the big coil on the wall; None: just past the collapsed part (+side)
  bucket_az=None,         # azimuth (deg) of the bucket on the wall; None: just past the collapsed part (-side)
  bucket_yaw=35.0,        # bucket axis, degrees from radial (0: mouth faces straight out from the pit)
  far_coil_az=None,       # azimuth (deg) of the second coil on the wall; None: exit + 165
  ground_coil=True,       # loose coil on the ground outside the wall
  debug=False,            # print where the props land in the key-frame cameras
  rope_sheen=0.6,         # rope fibre sheen weight (a strong pale sheen reads cream-white at glancing angles)
  rope_sheen_tint=(0.9, 0.8, 0.6),
  rope_tone=(1.0, 1.0, 1.0),   # multiplies the rope's base colour (r, g, b)
  iron_value=1.6,         # bucket / chain albedo scale (x albedo)
  rust=(0.47, 0.6),       # noise range of the rust mask on the iron (lower values: more rust)
  coil_style="stack",     # "stack": turns stacked at one radius; "mound": layers spiralling in and out (no hollow core)
  inner_crust=0.0,        # dark weathering crust on the inner face too (0 = outer faces only), x grime
  mortar_value=1.0,       # mortar albedo multiplier
  dust_tone=(0.33, 0.27, 0.20),   # dust on the upward faces of the stones (x albedo)
  cap_desat=0.0,          # inner face and capping stones: this share of their colour goes to a neutral grey-brown
)


# ----------------------------------------------------------------------------------------------- small utilities
def _sock(sockets, name):
  """Socket by name among the enabled ones (ShaderNodeMix has hidden duplicates)."""
  for s in sockets:
    if s.name == name and getattr(s, "enabled", True):
      return s
  return sockets[name]


def _ring_noise(np, rng, terms):
  """Smooth periodic noise in theta, roughly in [-1, 1]."""
  ph = rng.uniform(0, 2 * math.pi, len(terms))
  amp = sum(a for _, a in terms)

  def f(th):
    th = np.asarray(th, float)
    return sum(a * np.sin(k * th + p) for (k, a), p in zip(terms, ph)) / amp
  return f


def _smooth(f):
  return f * f * (3 - 2 * f)


class _Acc:
  """Accumulates polygon soup (+ per-face attributes) for one merged mesh."""

  def __init__(self):
    self.V, self.F, self.n, self.mat, self.fa = [], [], 0, [], {}

  def add(self, V, F, mat=0, **attrs):
    self.V.append(V)
    self.F.extend([[i + self.n for i in f] for f in F])
    self.n += len(V)
    self.mat.extend([mat] * len(F))
    for k in set(self.fa) | set(attrs):
      self.fa.setdefault(k, [0.0] * (len(self.mat) - len(F)))
      self.fa[k].extend([attrs.get(k, 0.0)] * len(F))


# ----------------------------------------------------------------------------------------------- the builder
class _WellHead:
  def __init__(self, ctx, P):
    import numpy as np
    from mathutils.kdtree import KDTree
    self.ctx, self.P, self.np = ctx, P, np
    self.bpy, self.bmesh = ctx["bpy"], ctx["bmesh"]
    self.CX, self.CY, self.R, self.RIM = ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
    self.rng = np.random.default_rng(P["seed"])
    self.ri = self.R + P["inner_offset"]
    self.T0, self.bat, self.h0 = P["thickness"], P["batter"], P["height"]
    self.rmid = self.ri + 0.5 * self.T0
    self.cap_t = 0.10
    rp = P["ramp"]
    self.ramps = (float(rp[0]), float(rp[1])) if isinstance(rp, (list, tuple)) else (float(rp), float(rp))
    xy = ctx["robot_top_xy"]
    self.kd = None
    if len(xy):
      self.kd = KDTree(len(xy))
      for i, (x, y) in enumerate(xy):
        self.kd.insert((float(x), float(y), 0.0), i)
      self.kd.balance()
    self.hn = _ring_noise(np, self.rng, ((2, 1.0), (3, 0.8), (5, 0.6), (7, 0.4), (11, 0.3), (17, 0.2)))
    self.jn = _ring_noise(np, self.rng, ((23, 1.0), (37, 0.8), (53, 0.6), (71, 0.5)))
    self.cams = self._camera_samples()
    self.targets = self._sight_targets()
    self.log = []

  # ------------------------------------------------------------------ geometry helpers
  def T(self, z):
    """Outer-face offset from the inner face at height z above the rim (battered)."""
    return self.T0 - self.bat * min(max(z, 0.0), self.h0) / self.h0

  def xy(self, th, rho):
    r = self.ri + rho
    return self.CX + r * math.cos(th), self.CY + r * math.sin(th)

  def rdist(self, x, y):
    if self.kd is None:
      return 1e9
    return self.kd.find((x, y, 0.0))[2]

  def frame(self, th, face):
    """Local stone axes (x along the wall, y out of the face, z up) as world vectors; right-handed."""
    np = self.np
    et = np.array([-math.sin(th), math.cos(th), 0.0])
    er = np.array([math.cos(th), math.sin(th), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    if face == "in":
      return np.stack([et, -er, ez], 1)
    return np.stack([-et, er, ez], 1)

  def rot_jitter(self, deg):
    np = self.np
    a, b, c = np.radians(self.rng.uniform(-deg, deg, 3))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

  # ------------------------------------------------------------------ cameras / robot sight lines
  def _camera_samples(self):
    np = self.np
    out = []
    for s in self.ctx["shots"]:
      p0 = np.array(s["pos"], float)
      p1 = np.array(s.get("pos_end", s["pos"]), float)
      for u in np.linspace(0, 1, 7):
        out.append((1 - u) * p0 + u * p1)
    return out

  def _sight_targets(self):
    """Robot points that the low outside cameras look at (ground-level stand-in for feet and body)."""
    np = self.np
    POS, RIM = self.ctx["POS"], self.RIM
    hi = POS[:, :, 2] > RIM + 0.05
    if not hi.any():
      return []
    pts = POS[:, :, :2][hi]
    sel = pts[:: max(1, len(pts) // 60)]
    return [p for p in sel]

  def blocks_view(self, x, y, rad):
    """True if a ground object at (x, y) of radius rad would sit in a low outside camera's view of the robot."""
    np = self.np
    p = np.array([x, y])
    for c in self.cams:
      if c[2] < self.RIM - 0.3 or c[2] > self.RIM + 1.4:
        continue
      cxy = c[:2]
      if np.hypot(*(p - cxy)) < 0.7 + rad:
        return True
      for t in self.targets:
        d = t - cxy
        L2 = float(d @ d)
        if L2 < 1e-6:
          continue
        u = float(np.clip((p - cxy) @ d / L2, 0, 1))
        if np.hypot(*(cxy + u * d - p)) < 0.28 + rad:
          return True
    return False

  # ------------------------------------------------------------------ the gap
  def find_gap(self):
    P, ctx = self.P, self.ctx
    if P["gap"] in (False, "none", None) or ctx["task"] == "climb" or self.kd is None:
      return None
    np = self.np
    the = math.radians(ctx["exit_azimuth_deg"])
    cl = P["clearance"]
    radii = np.linspace(self.ri - 0.08, self.ri + self.T0 + 0.12, 9)
    blocked = []
    for k in range(-480, 481):          # +-120 deg in 0.25 deg steps
      th = the + math.radians(0.25 * k)
      if any(self.rdist(*self.xy(th, r - self.ri)) < cl for r in radii):
        blocked.append(th)
    if not blocked:
      return None
    m = P["gap_margin"] / self.rmid
    return min(blocked) - m, max(blocked) + m

  def dgap(self, th):
    """Arc distance (m, at mid-wall) from the nearest gap edge; th in the wall range [th0, th1]."""
    np = self.np
    th = np.asarray(th, float)
    if self.gap is None:
      return np.full(th.shape, 99.0)
    return np.minimum(th - self.th0, self.th1 - th) * self.rmid

  def ramp_f(self, th):
    """0 at a gap edge, 1 where the wall stands at full height (jagged, separate length per side)."""
    np = self.np
    th = np.asarray(th, float)
    if self.gap is None:
      return np.ones(th.shape)
    r0, r1 = self.ramps
    j = 0.10 * self.jn(th)
    f0 = _smooth(np.clip(((th - self.th0) * self.rmid + j) / r0, 0, 1))
    f1 = _smooth(np.clip(((self.th1 - th) * self.rmid + j) / r1, 0, 1))
    return np.minimum(f0, f1)

  def h_at(self, th):
    np = self.np
    th = np.asarray(th, float)
    h = self.h0 + self.P["height_var"] * self.hn(th)
    if self.gap is not None:
      lo = self.P["ramp_low"]
      h = lo + (h - lo) * self.ramp_f(th)
    return h

  def broken(self, th):
    if self.gap is None:
      return False
    r0, r1 = self.ramps
    return (th - self.th0) * self.rmid < 0.92 * r0 or (self.th1 - th) * self.rmid < 0.92 * r1

  # ------------------------------------------------------------------ one rubble stone
  def stone(self, L, D, H, chip=0.24, bev=0.11, wedge=0.0):
    """Irregular block: convex hull of jittered box points (chipped corners, faceted faces) with bevelled
    edges; the wall's subdivision modifier then rounds it like a weathered rubble stone."""
    np, bmesh, rng = self.np, self.bmesh, self.rng
    half = np.array([L, D, H]) * 0.5
    pts = []
    for sx in (-1.0, 1.0):
      for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
          sg = np.array([sx, sy, sz])
          for _ in range(int(rng.integers(1, 4))):
            pull = rng.uniform(0.0, chip, 3) * (rng.random(3) < 0.6)
            pts.append(sg * half * (1.0 - pull))
    for ax in range(3):
      for sg in (-1.0, 1.0):
        for _ in range(3):
          p = rng.uniform(-0.8, 0.8, 3) * half
          p[ax] = sg * half[ax] * (1.0 + rng.uniform(-0.12, 0.035))
          pts.append(p)
    if wedge > 0.0:                                         # taper one end / one side (wedge-shaped rubble)
      wx, wz = rng.uniform(-wedge, wedge, 2)
      pts = [p * np.array([1.0, 1.0, 1.0 + wz * p[0] / half[0]]) * np.array([1.0 + wx * p[2] / half[2], 1.0, 1.0])
             for p in pts]
    bm = bmesh.new()
    vs = [bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in pts]
    res = bmesh.ops.convex_hull(bm, input=vs)
    dead = list({g for g in res["geom_interior"] + res["geom_unused"] if isinstance(g, bmesh.types.BMVert)})
    if dead:
      bmesh.ops.delete(bm, geom=dead, context="VERTS")
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(7.0), verts=bm.verts[:], edges=bm.edges[:])
    if self.P["subdiv"] > 0:
      bmesh.ops.bevel(bm, geom=bm.verts[:] + bm.edges[:], offset=float(min(L, D, H) * bev), offset_type="OFFSET",
                      segments=1, profile=0.5, affect="EDGES", clamp_overlap=True)
    else:
      bmesh.ops.bevel(bm, geom=bm.verts[:] + bm.edges[:], offset=float(min(L, D, H) * bev * 0.5),
                      offset_type="OFFSET", segments=2, profile=0.55, affect="EDGES", clamp_overlap=True)
    bm.verts.index_update()
    V = np.array([v.co[:] for v in bm.verts], float)
    F = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return V, F

  def safe(self, Vw, extra=0.0):
    """True if no vertex comes within clearance(+extra) of the robot."""
    if self.kd is None:
      return True
    cl = self.P["clearance"] + extra
    sub = Vw[:: max(1, len(Vw) // 24)]
    for x, y in sub[:, :2]:
      if self.rdist(float(x), float(y)) < cl:
        return False
    xs, ys = Vw[:, 0], Vw[:, 1]
    for x, y in ((xs.min(), ys[xs.argmin()]), (xs.max(), ys[xs.argmax()]), (xs[ys.argmin()], ys.min()),
                 (xs[ys.argmax()], ys.max())):
      if self.rdist(float(x), float(y)) < cl:
        return False
    return True

  # ------------------------------------------------------------------ wall: face courses, capping, hearting
  def face_courses(self, acc, face, rubble=False):
    """Stones of one face laid in rough courses: varied heights and lengths, offsets inside the course,
    spalls packed into the slack, broken and loose near the collapse. rubble=True lays the inner face like the
    outer one (starting at the rim, no batter)."""
    np, rng = self.np, self.rng
    rough = face == "out" or rubble
    if face == "in" and rubble:
      z, ch_r, jt_r, pr_r, D_r, fill = 0.004, (0.12, 0.26), (0.024, 0.052), (-0.006, 0.022), (0.15, 0.26), (0.6, 1.0)
    elif face == "in":
      z, ch_r, jt_r, pr_r, D_r, fill = 0.004, (0.14, 0.24), (0.01, 0.022), (-0.004, 0.012), (0.16, 0.25), (0.8, 1.0)
    else:
      z, ch_r, jt_r, pr_r, D_r, fill = -0.10, (0.12, 0.26), (0.024, 0.052), (-0.006, 0.022), (0.15, 0.26), (0.6, 1.0)
    hmax = self.h0 + self.P["height_var"] + 0.04
    nst = 0
    while z < hmax - 0.05:
      ch = rng.uniform(*ch_r)
      zm = z + 0.5 * ch
      rf = self.ri + (0.0 if face == "in" else self.T(zm))
      S = rf * (self.th1 - self.th0)
      ss = rng.uniform(0.0, 0.2) if self.gap is not None else 0.0
      while ss < S - 0.07:
        jt = rng.uniform(*jt_r)
        Hc = (ch - jt) * rng.uniform(*fill)
        L = float(np.clip(Hc * math.exp(rng.normal(0.45, 0.35)), 0.10, 0.5 if rough else 0.6))
        if self.gap is None and S - (ss + L + jt) < 0.12:     # close the ring
          L = S - ss - jt
        if ss + L > S:
          L = S - ss
        if L < 0.07:
          break
        thc = self.th0 + (ss + 0.5 * L) / rf
        h = float(self.h_at(thc))
        brk = self.broken(thc)
        top = h + rng.uniform(-0.02, 0.035) if brk else h - self.cap_t
        slack = ch - jt - Hc
        zb = z + rng.uniform(0.0, slack)
        Hs = min(Hc, top - zb - (0.0 if brk else jt))
        if Hs < 0.05:
          ss += L + jt
          continue
        pieces = [(ss, L, zb, Hs)]
        if slack > 0.055 and rough:                          # spall wedged into the slack
          zsp = z if zb - z > 0.5 * slack else zb + Hs + 0.008
          hsp = slack - 0.012
          if zsp + hsp < top:
            ls = min(L * 0.8, rng.uniform(0.06, 0.13))
            pieces.append((ss + rng.uniform(0, L - ls), ls, zsp, hsp))
        elif rng.random() < 0.12 and Hs > 0.13:              # two thin stones in one course
          h1 = Hs * rng.uniform(0.42, 0.58)
          pieces = [(ss, L * rng.uniform(0.75, 1.0), zb, h1 - 0.006),
                    (ss + L * rng.uniform(0.0, 0.2), L * rng.uniform(0.55, 0.8), zb + h1 + 0.006, Hs - h1 - 0.006)]
        for (s0, l, zb2, hh) in pieces:
          thp = self.th0 + (s0 + 0.5 * l) / rf
          zc = zb2 + 0.5 * hh
          D = rng.uniform(*D_r)
          prot = rng.uniform(*pr_r) * (1.7 if brk else 1.0)
          if face == "in":
            rho_c = -prot + 0.5 * D
          else:
            rho_c = self.T(zc) + prot - 0.5 * D
          V, F = self.stone(l, D, hh, chip=0.36 if rough else 0.18, bev=0.075,
                            wedge=0.22 if rough else 0.0)
          M = self.frame(thp, face)
          if face == "out":                                   # follow the batter
            a = math.atan2(self.bat, self.h0)
            M = M @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
          M = M @ self.rot_jitter(7.0 if brk else 3.5)
          if rough:                                           # roll in the face plane: joints not ruler-straight
            rl = math.radians(rng.normal(0.0, 3.0))
            M = M @ np.array([[math.cos(rl), 0, math.sin(rl)], [0, 1, 0], [-math.sin(rl), 0, math.cos(rl)]])
          x, y = self.xy(thp, rho_c)
          Vw = V @ M.T + np.array([x, y, self.RIM + zc])
          if face == "in":                                    # never poke below the rim into the shaft
            Vw[:, 2] = np.maximum(Vw[:, 2], self.RIM + 0.002)
          if not self.safe(Vw):
            continue
          acc.add(Vw, F, 0, wh_rand=float(rng.random()), wh_part=1.0 if rough else 0.0,
                  wh_in=1.0 if (face == "in" and rubble) else 0.0)
          nst += 1
        ss += L + jt
      z += ch
    return nst

  def shaft_band(self):
    """Inner face as the shaft continuing upward: same radius, angular grid, UVs, material and displacement,
    so the seam at the rim disappears; it ends under the capping (or at the broken top)."""
    np, bpy = self.np, self.bpy
    n = int(self.P["band_segments"])
    R, circ = self.ri, 2 * math.pi * self.R
    d = 2 * math.pi / n
    j0, j1 = math.ceil(self.th0 / d - 1e-6), math.floor(self.th1 / d + 1e-6)
    cols = [self.th0] if self.gap is not None else []
    cols += [j * d for j in range(j0, j1 + 1)]
    if self.gap is not None:
      cols.append(self.th1)
    cols = sorted(set(round(c, 9) for c in cols))
    if self.gap is None:
      cols = cols[:-1] if abs(cols[-1] - cols[0] - 2 * math.pi) < 1e-6 else cols
    nr = 3
    V, top = [], []
    for th in cols:
      h = float(self.h_at(th))
      ht = h - (0.03 if self.broken(th) else 0.075)
      top.append(ht)
      for k in range(nr + 1):
        V.append((self.CX + R * math.cos(th), self.CY + R * math.sin(th), self.RIM + ht * k / nr))
    nc = len(cols)
    F, UV = [], []
    for i in range(nc - (0 if self.gap is None else 1)):
      i2 = (i + 1) % nc
      ta, tb = cols[i], cols[i2] if i2 > i else cols[i2] + 2 * math.pi
      ja = ta / d
      ua = circ * ((ja % n) / n)
      ub = ua + circ * (tb - ta) / (2 * math.pi)
      for k in range(nr):
        F.append([i * (nr + 1) + k, i * (nr + 1) + k + 1, i2 * (nr + 1) + k + 1, i2 * (nr + 1) + k])
        za, zb = V[i * (nr + 1) + k][2], V[i * (nr + 1) + k + 1][2]
        zc, zd = V[i2 * (nr + 1) + k + 1][2], V[i2 * (nr + 1) + k][2]
        UV += [(ua, za), (ua, zb), (ub, zc), (ub, zd)]
    me = bpy.data.meshes.new("wellhead_band")
    me.from_pydata(V, [], F)
    uvl = me.uv_layers.new(name="Float2")
    uvl.data.foreach_set("uv", np.array(UV, np.float32).ravel())
    me.shade_smooth()
    shaft = bpy.data.objects.get("shaft")
    mat = shaft.data.materials[0] if shaft is not None and len(shaft.data.materials) else self.ctx["MAT_STONE"]
    ob = self.ctx["new_obj"]("wellhead_band", me, mat)
    self.sync_band(ob)
    return ob

  def sync_band(self, ob):
    """Copy the shaft's current materials and displacement onto the band."""
    shaft = self.bpy.data.objects.get("shaft")
    if shaft is None:
      return
    mats = list(shaft.data.materials)
    if mats:
      ob.data.materials.clear()
      for m in mats:
        ob.data.materials.append(m)
    for m in list(ob.modifiers):
      ob.modifiers.remove(m)
    for m in shaft.modifiers:
      if m.type != "DISPLACE":
        continue
      d = ob.modifiers.new(m.name, "DISPLACE")
      for attr in ("texture", "strength", "direction", "mid_level", "texture_coords", "texture_coords_object",
                   "texture_coords_bone", "space", "vertex_group", "uv_layer"):
        try:
          setattr(d, attr, getattr(m, attr))
        except (AttributeError, TypeError):
          pass

  def capping(self, acc):
    """Rough rubble capping: edge stones along both faces (slightly overhanging, so the skyline seen from the
    pit is one continuous ragged line), then the middle packed with random stones in mortar."""
    np, rng = self.np, self.rng
    n = 0
    placed = []                                            # (s, rho, radius) footprints on the top
    S = self.rmid * (self.th1 - self.th0)

    def put(s_c, rho_c, l, d, H, yaw_deg, lift, tilt=4.0):
      thc = self.th0 + s_c / self.rmid
      if self.broken(thc):
        return False
      h = float(self.h_at(thc))
      V, F = self.stone(l, d, H, chip=0.3, bev=0.085)
      yaw = math.radians(yaw_deg)
      M = self.frame(thc, "out") @ np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0],
                                             [0, 0, 1]]) @ self.rot_jitter(tilt)
      x, y = self.xy(thc, rho_c)
      Vw = V @ M.T + np.array([x, y, self.RIM + h + lift - 0.5 * H])
      Vw[:, 2] = np.maximum(Vw[:, 2], self.RIM + 0.002)
      if not self.safe(Vw):
        return False
      acc.add(Vw, F, 0, wh_rand=float(rng.random()), wh_part=2.0)
      return True

    for edge in ("in", "out"):                              # coping-like rows along both edges
      ss = rng.uniform(0.0, 0.15)
      while ss < S - 0.06:
        L = rng.uniform(0.14, 0.36)
        jt = rng.uniform(0.015, 0.035)
        if ss + L > S:
          L = S - ss
        s_c = ss + 0.5 * L
        thc = self.th0 + s_c / self.rmid
        Tt = self.T(float(self.h_at(thc)))
        d = rng.uniform(0.12, 0.2)
        rho_c = 0.5 * d - 0.012 if edge == "in" else Tt - 0.5 * d + 0.012
        if rng.random() > 0.05 and put(s_c, rho_c, L, d, rng.uniform(0.08, 0.15), rng.uniform(-4, 4),
                                       rng.uniform(-0.02, 0.022) + (0.035 if rng.random() < 0.08 else 0.0)):
          placed.append((s_c, rho_c, 0.5 * min(L, d) + 0.01))
          n += 1
        ss += L + jt
    tries = 0
    target = int(S * 9)
    filled = 0
    while filled < target and tries < target * 30:          # random packing of the middle
      tries += 1
      s_c = rng.uniform(0.0, S)
      thc = self.th0 + s_c / self.rmid
      Tt = self.T(float(self.h_at(thc)))
      r = rng.uniform(0.05, 0.13)
      rho_c = rng.uniform(0.1 + 0.6 * r, Tt - 0.1 - 0.6 * r)
      if rho_c <= 0.1 or rho_c >= Tt - 0.1:
        continue
      if any(abs(s_c - ps) < r + pr + 0.012 and abs(rho_c - pq) < r + pr + 0.012 for ps, pq, pr in placed
             if abs(s_c - ps) < 0.5):
        continue
      asp = rng.uniform(1.0, 1.7)
      if put(s_c, rho_c, 2 * r * asp, 2 * r, rng.uniform(0.06, 0.12), rng.uniform(0, 180), rng.uniform(-0.025, 0.015),
             tilt=6.0):
        placed.append((s_c, rho_c, r))
        filled += 1
        n += 1
    return n

  def hearting(self, acc):
    """The exposed rubble core of the collapsed parts: stones of all sizes set in the broken mortar top,
    some standing proud, a few loose."""
    np, rng = self.np, self.rng
    if self.gap is None:
      return 0
    n = 0
    for side in (0, 1):
      rs = self.ramps[side]
      placed = []
      tries = 0
      want = int(rs * 60)
      got = 0
      while got < want and tries < want * 25:
        tries += 1
        d = rng.uniform(0.0, rs * 0.97)
        th = self.th0 + d / self.rmid if side == 0 else self.th1 - d / self.rmid
        h = float(self.h_at(th))
        Tt = self.T(h)
        l = float(np.clip(rng.lognormal(math.log(0.1), 0.45), 0.04, 0.26))
        rho = rng.uniform(0.02 + 0.3 * l, Tt - 0.02 - 0.3 * l)
        if any(abs(d - pd) < 0.45 * (l + pl) and abs(rho - pr) < 0.45 * (l + pl) for pd, pr, pl in placed):
          continue
        V, F = self.stone(l, l * rng.uniform(0.6, 1.0), l * rng.uniform(0.4, 0.85), chip=0.42, bev=0.09, wedge=0.35)
        M = self.frame(th, "out") @ self.rot_jitter(30.0)
        x, y = self.xy(th, rho)
        loose = rng.random() < 0.12
        zc = h - 0.03 + (0.25 * l if loose else rng.uniform(-0.25, 0.2) * l)
        Vw = V @ M.T + np.array([x, y, self.RIM + zc])
        if not self.safe(Vw):
          continue
        acc.add(Vw, F, 0, wh_rand=float(rng.random()), wh_part=3.0)
        placed.append((d, rho, l))
        got += 1
        n += 1
    return n

  def core(self, acc):
    """Mortar body of the wall: a swept profile recessed behind the stone faces, closed at the gap ends."""
    np = self.np
    from mathutils import noise as mn, Vector
    m = 0.022
    mi = 0.012 if self.P["inner_style"] == "shaft" else m
    nt = max(int((self.th1 - self.th0) * (self.ri + self.T0) / 0.03), 16)
    closed = self.gap is None
    ths = np.linspace(self.th0, self.th1, nt, endpoint=not closed)
    H = self.h_at(ths)
    rows = []
    for th, h in zip(ths, H):
      h = max(float(h), 0.10)
      ht = h - (0.03 if self.broken(th) else 0.022)
      Tt = self.T(ht)
      prof = [(mi, 0.0)]
      prof += [(mi, ht * k / 6.0) for k in range(1, 6)]
      prof += [(mi + 0.03, ht - 0.012), (0.3 * Tt, ht + 0.002), (0.5 * Tt, ht + 0.005), (0.7 * Tt, ht + 0.002),
               (Tt - m - 0.03, ht - 0.016)]
      prof += [(self.T(ht * k / 6.0) - m, ht * k / 6.0) for k in range(5, -1, -1)]
      prof += [(self.T0 - m, -0.13), (0.09, -0.13), (0.09, 0.0)]
      rows.append(prof)
    npf = len(rows[0])
    V = np.empty((nt, npf, 3))
    for i, (th, prof) in enumerate(zip(ths, rows)):
      c, s = math.cos(th), math.sin(th)
      brk = self.broken(th)
      ht = max(float(self.h_at(th)), 0.10) - (0.03 if brk else 0.022)
      for j, (rho, z) in enumerate(prof):
        r = self.ri + rho
        x, y, zz = self.CX + r * c, self.CY + r * s, self.RIM + z
        if z > 0.005:
          q = Vector((x, y, zz))
          dr = 0.006 * mn.noise(q * 9.0) + 0.0025 * mn.noise(q * 31.0)
          if brk and z > ht - 0.08:                       # broken top: lumpy, crumbled mortar
            zz += 0.022 * mn.noise(q * 7.0 + Vector((2.0, 7.0, 1.0))) + 0.01 * mn.noise(q * 23.0)
          if rho <= mi + 1e-6:
            dr = max(dr, 0.0)
          x += dr * c
          y += dr * s
          zz += 0.004 * mn.noise(q * 13.0 + Vector((5.0, 1.0, 2.0)))
        V[i, j] = (x, y, zz)
    F = []
    for i in range(nt - (0 if closed else 1)):
      i2 = (i + 1) % nt
      for j in range(npf):
        j2 = (j + 1) % npf
        F.append([i * npf + j, i2 * npf + j, i2 * npf + j2, i * npf + j2])
    if not closed:
      F.append([j for j in range(npf)][::-1])
      F.append([(nt - 1) * npf + j for j in range(npf)])
    acc.add(V.reshape(-1, 3), F, 1, wh_rand=0.5, wh_part=4.0)

  # ------------------------------------------------------------------ support surface queries
  def build_bvh(self, obs):
    """Support surface for the props: the evaluated (subdivided) wall, so props rest on what is rendered."""
    from mathutils.bvhtree import BVHTree
    np = self.np
    dg = self.bpy.context.evaluated_depsgraph_get()
    dg.update()
    V, F = [], []
    for ob in obs:
      ev = ob.evaluated_get(dg)
      me = ev.to_mesh()
      n0 = len(V)
      co = np.zeros(len(me.vertices) * 3)
      me.vertices.foreach_get("co", co)
      V += [tuple(v) for v in co.reshape(-1, 3)]
      F += [[n0 + i for i in p.vertices] for p in me.polygons]
      ev.to_mesh_clear()
    self.bvh = BVHTree.FromPolygons(V, F, all_triangles=False)

  def top_z(self, x, y, zmin=None):
    """Height of the wall/top surface under (x, y), or None if the ray falls past it."""
    from mathutils import Vector
    hit = self.bvh.ray_cast(Vector((x, y, self.RIM + 3.0)), Vector((0, 0, -1)), 4.0)
    if hit[0] is None:
      return None
    z = hit[0].z
    if zmin is not None and z < zmin:
      return None
    return z

  # ------------------------------------------------------------------ dirt fillet along the outer foot
  def berm(self):
    np = self.np
    from mathutils import noise as mn, Vector
    nt = max(int((self.th1 - self.th0) * (self.ri + self.T0) / 0.04), 16)
    closed = self.gap is None
    ths = np.linspace(self.th0, self.th1, nt, endpoint=not closed)
    us = np.array([0.0, 0.12, 0.27, 0.45, 0.65, 0.85, 1.0])
    V, U = [], []
    for th in ths:
      d = float(self.dgap(th))
      taper = 1.0 if closed else _smooth(min(max((d - 0.05) / 0.45, 0.0), 1.0))
      q0 = Vector((math.cos(th) * 3.0, math.sin(th) * 3.0, 0.0))
      w = 0.26 + 0.08 * mn.noise(q0 * 0.9)
      hb = (0.07 + 0.02 * mn.noise(q0 * 1.7 + Vector((3, 1, 0)))) * taper
      if not closed and self.broken(th):
        hb *= 1.25
      for u in us:
        rho = self.T0 - 0.05 + (w + 0.05) * u
        x, y = self.xy(th, rho)
        z = self.RIM + hb * (1 - u) ** 1.7 * (1 + 0.25 * mn.noise(Vector((x, y, 0)) * 6.0)) - 0.002 * u
        if u == 1.0:
          z = self.RIM - 0.004
        V.append((x, y, z))
        U.append(u)
    nu = len(us)
    F = []
    for i in range(nt - (0 if closed else 1)):
      i2 = (i + 1) % nt
      for j in range(nu - 1):
        F.append([i * nu + j, i * nu + j + 1, i2 * nu + j + 1, i2 * nu + j])
    me = self.bpy.data.meshes.new("wellhead_berm")
    me.from_pydata(V, [], F)
    me.validate()
    a = me.attributes.new("wh_u", "FLOAT", "POINT")
    a.data.foreach_set("value", U)
    uv = me.uv_layers.new(name="UVMap")
    lv = np.zeros(len(me.loops), int)
    me.loops.foreach_get("vertex_index", lv)
    Va = np.array(V)
    uv.data.foreach_set("uv", (Va[lv][:, :2] * 0.25).ravel())
    me.shade_smooth()
    return self.ctx["new_obj"]("wellhead_berm", me, self.mat_soil)

  # ------------------------------------------------------------------ fallen rubble
  def rubble(self, acc):
    np, rng = self.np, self.rng
    if self.gap is None or self.P["rubble"] <= 0:
      return 0
    placed, n, tries = [], 0, 0
    while n < self.P["rubble"] and tries < 4000:
      tries += 1
      side = 0 if rng.random() < self.ramps[0] / (self.ramps[0] + self.ramps[1]) else 1
      d = rng.uniform(-0.15, self.ramps[side] + 0.9)           # arc distance from the gap edge (m)
      th = self.th0 + d / self.rmid if side == 0 else self.th1 - d / self.rmid
      rho = self.T0 + abs(rng.normal(0.0, 0.42)) + 0.02
      if d < 0.0:
        rho = self.T0 + rng.uniform(0.15, 0.9)
      big = rng.random() < 0.25
      L = rng.uniform(0.17, 0.3) if big else rng.uniform(0.06, 0.17)
      D, H = L * rng.uniform(0.5, 0.9), L * (rng.uniform(0.22, 0.38) if rng.random() < 0.4 else rng.uniform(0.38, 0.6))
      rad = 0.5 * math.hypot(L, D)
      x, y = self.xy(th, rho)
      if rho < self.T0 + 0.4 * rad:
        continue
      if self.rdist(x, y) < self.P["clearance"] + rad + 0.05:
        continue
      if 0.4 - rad < x < 1.7 + rad and abs(y) < 0.85 + rad:     # the robot's walking ground stays clear
        continue
      if self.blocks_view(x, y, rad):
        continue
      if any(math.hypot(x - px, y - py) < 0.8 * (rad + pr) for px, py, pr in placed):
        continue
      V, F = self.stone(L, D, H, chip=0.44, bev=0.08, wedge=0.35)
      M = self.frame(th, "out") @ self.rot_jitter(14.0)
      yaw = rng.uniform(0, 2 * math.pi)
      Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
      M = Rz @ M
      Vl = V @ M.T
      sink = rng.uniform(0.08, 0.3) * H
      Vw = Vl + np.array([x, y, self.RIM - Vl[:, 2].min() - sink])
      if not self.safe(Vw, 0.05):
        continue
      acc.add(Vw, F, 0, wh_rand=float(rng.random()), wh_part=5.0)
      placed.append((x, y, rad))
      n += 1
    return n

  def gravel(self, acc):
    """Small stones and grit along the outer foot of the wall (thicker near the collapse)."""
    np, rng = self.np, self.rng
    n, tries = 0, 0
    want = int(self.P["gravel"])
    while n < want and tries < want * 20:
      tries += 1
      th = rng.uniform(self.th0, self.th1)
      near_gap = self.gap is not None and float(self.dgap(th)) < max(self.ramps) + 0.6
      if not near_gap and rng.random() < 0.55:
        continue
      rho = self.T0 + abs(rng.normal(0.0, 0.35 if near_gap else 0.18)) - 0.02
      l = float(np.clip(rng.lognormal(math.log(0.035), 0.45), 0.012, 0.09))
      x, y = self.xy(th, rho)
      if self.rdist(x, y) < self.P["clearance"] + l:
        continue
      if 0.4 - l < x < 1.7 + l and abs(y) < 0.85 + l:
        continue
      if self.blocks_view(x, y, l):
        continue
      V, F = self.stone(l, l * rng.uniform(0.55, 1.0), l * rng.uniform(0.3, 0.7), chip=0.45, bev=0.1, wedge=0.3)
      M = self.frame(th, "out") @ self.rot_jitter(25.0)
      Vl = V @ M.T
      Vw = Vl + np.array([x, y, self.RIM - Vl[:, 2].min() - rng.uniform(0.2, 0.5) * l * 0.6])
      if not self.safe(Vw, 0.02):
        continue
      acc.add(Vw, F, 0, wh_rand=float(rng.random()), wh_part=5.0)
      n += 1
    return n

  # ------------------------------------------------------------------ rope
  def rope_geom(self, C, rr, pitch=None, sides=7, step=0.0065, taper0=True, taper1=True):
    """Three twisted strands swept along the centreline C (N x 3). Returns verts, quads, fibre coords."""
    np = self.np
    pitch = pitch or 7.0 * rr
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    n = max(int(s[-1] / step), 3)
    S = np.linspace(0, s[-1], n)
    Cs = np.stack([np.interp(S, s, C[:, k]) for k in range(3)], 1)
    Tg = np.gradient(Cs, axis=0)
    Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-12
    N = np.empty_like(Tg)
    a = np.cross(Tg[0], [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-3:
      a = np.cross(Tg[0], [1.0, 0.0, 0.0])
    N[0] = a / np.linalg.norm(a)
    for i in range(1, n):
      v = N[i - 1] - np.dot(N[i - 1], Tg[i]) * Tg[i]
      N[i] = v / (np.linalg.norm(v) + 1e-12)
    B = np.cross(Tg, N)
    sr, off = 0.53 * rr, 0.50 * rr
    psi = 2 * np.pi * np.arange(sides) / sides
    Vs, Fs, Ws = [], [], []
    base = 0
    ph = self.rng.uniform(0, 6.28)
    for j in range(3):
      phi = 2 * np.pi * j / 3 + 2 * np.pi * S / pitch
      cen = Cs + off * (np.cos(phi)[:, None] * N + np.sin(phi)[:, None] * B)
      rad = sr * (1 + 0.05 * np.sin(S * 41.0 + 2.1 * j + ph) + 0.03 * np.sin(S * 13.0 + j))
      if taper1:
        rad = rad * np.clip((S[-1] - S) / 0.05, 0.45, 1.0)
      if taper0:
        rad = rad * np.clip(S / 0.05, 0.45, 1.0)
      ring = cen[:, None, :] + rad[:, None, None] * (np.cos(psi)[None, :, None] * N[:, None, :] +
                                                   np.sin(psi)[None, :, None] * B[:, None, :])
      Vs.append(ring.reshape(-1, 3))
      idx = base + np.arange(n)[:, None] * sides + np.arange(sides)[None, :]
      i0, i1 = idx[:-1], idx[1:]
      Fs.append(np.stack([i0, np.roll(i0, -1, axis=1), np.roll(i1, -1, axis=1), i1], -1).reshape(-1, 4))
      Ws.append(np.stack([np.repeat(S + 3.7 * j, sides), np.tile(np.cos(psi), n), np.tile(np.sin(psi), n)], 1))
      base += n * sides
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ws)

  def coil_line(self, cxy, rc, nturns, rr, support, lean=(0.0, 0.0), a0=0.0, npt=110):
    """Stacked coil centreline: each turn level, stepping up one rope over the previous at a fixed azimuth."""
    np, rng = self.np, self.rng
    dz = 1.86 * rr
    a = np.linspace(0, 2 * np.pi * nturns, nturns * npt, endpoint=False)
    ph = rng.uniform(0, 2 * np.pi, 4)
    r = (rc + 0.55 * rr * np.sin(a / (2 * np.pi) * 1.7 + ph[0]) + 0.035 * rc * np.sin(2 * a + ph[1])
         + 0.2 * rr * np.sin(3 * a + ph[2]))
    t = a / (2 * np.pi)
    lev = np.floor(t) + _smooth(np.clip((t - np.floor(t) - 0.86) / 0.14, 0, 1))
    x = cxy[0] + r * np.cos(a + a0) + lean[0] * lev * dz
    y = cxy[1] + r * np.sin(a + a0) + lean[1] * lev * dz
    zb = support(x[:npt], y[:npt])
    zb = np.tile(zb, nturns)
    z = zb + rr + lev * dz + 0.08 * rr * np.sin(5 * a + ph[3])
    return np.stack([x, y, z], 1), a + a0, r

  def coil_line_mound(self, cxy, rc, nturns, rr, zs, layers=4, a0=0.0, npt=110):
    """Coil laid in layers that spiral alternately inward and outward, each layer a little narrower (a solid mound
    with no hollow core, like a real coil of heavy rope). zs: support height under one turn (npt samples)."""
    np, rng = self.np, self.rng
    dz = 1.76 * rr
    tpl = max(2, int(round(nturns / float(layers))))
    a = np.linspace(0, 2 * np.pi * tpl * layers, tpl * layers * npt, endpoint=False)
    t = a / (2 * np.pi)
    Lr = np.floor(t / tpl)
    tl = (t - Lr * tpl) / tpl
    r_out = rc - Lr * 0.8 * rr
    r_in = np.maximum(r_out - 2.1 * rr * (tpl - 1), 2.4 * rr)
    frac = np.where(Lr % 2 == 0, tl, 1.0 - tl)
    ph = rng.uniform(0, 2 * np.pi, 5)
    r = r_out - frac * (r_out - r_in) + 0.3 * rr * np.sin(3 * a + ph[0]) + 0.025 * rc * np.sin(2 * a + ph[1])
    lev = Lr + _smooth(np.clip((tl * tpl - (tpl - 0.18)) / 0.18, 0, 1))
    x = cxy[0] + r * np.cos(a + a0)
    y = cxy[1] + r * np.sin(a + a0)
    zb = np.tile(np.asarray(zs, float), tpl * layers)
    z = zb + rr + lev * dz + 0.12 * rr * np.sin(5 * a + ph[2]) + 0.1 * rr * np.sin(2 * a + ph[3])
    return np.stack([x, y, z], 1), a + a0, r

  def support_turn(self, x, y, rr, fallback):
    """Height of the surface under a closed ring of points, bridged over gaps and stiffened like a rope."""
    np = self.np
    zz = np.full(len(x), -1e9)
    for i, (a, b) in enumerate(zip(x, y)):
      z = self.top_z(float(a), float(b), fallback - 0.12)
      if z is not None:
        zz[i] = z
    if (zz < -1e8).all():
      return np.full(len(x), fallback)
    n = len(zz)
    for _ in range(n):                                  # fill misses from neighbours (the rope bridges them)
      if (zz > -1e8).all():
        break
      zn = np.maximum(np.roll(zz, 1), np.roll(zz, -1))
      zz = np.where(zz > -1e8, zz, np.where(zn > -1e8, zn - 0.006, -1e9))
    w = 4
    zmax = np.max(np.stack([np.roll(zz, k) for k in range(-w, w + 1)]), 0)
    zs = np.zeros(n)
    for k in range(-w, w + 1):
      zs += np.roll(zmax, k) / (2 * w + 1)
    return np.maximum(zs, zz)

  def catmull(self, P, n_per=24):
    np = self.np
    P = np.asarray(P, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
      p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
      for t in np.linspace(0, 1, n_per, endpoint=False):
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t +
                          (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)

  def coil_on_wall(self, racc, th, rc, nturns, rr, tail=True, tone=0.5):
    """Stacked coil on the wall top; its end leaves on the outer side and hangs down the outer face."""
    np = self.np
    h = float(self.h_at(th))
    rho_c = 0.5 * self.T(h)
    cxy = self.xy(th, rho_c)
    npt = 110
    a = np.linspace(0, 2 * np.pi, npt, endpoint=False)
    a0 = th                                              # the rope ends on the outer side, heading along the wall
    xs, ys = cxy[0] + rc * np.cos(a + a0), cxy[1] + rc * np.sin(a + a0)
    zs = self.support_turn(xs, ys, rr, self.RIM + h)
    if self.P["coil_style"] == "mound":
      C, _, _ = self.coil_line_mound(cxy, rc, nturns, rr, zs, layers=4, a0=a0, npt=npt)
    else:
      C, _, _ = self.coil_line(cxy, rc, nturns, rr, lambda X, Y: zs, a0=a0, npt=npt)
    pieces = [C]
    if tail:
      o = np.array([self.CX, self.CY, 0.0])
      er = np.array([math.cos(th), math.sin(th), 0.0])
      et = np.array([-math.sin(th), math.cos(th), 0.0])
      end = C[-1]
      tg = C[-1] - C[-6]
      tg[2] = 0.0
      tg /= np.linalg.norm(tg)
      s1 = float((end - o) @ et)
      rho_e = float((end - o) @ er) - self.ri

      def at(rho, s, z):
        return o + (self.ri + rho) * er + s * et + np.array([0.0, 0.0, z])
      p1 = end + 0.05 * tg + 0.035 * er + np.array([0, 0, -0.006])
      p2 = end + 0.09 * tg + 0.065 * er + np.array([0, 0, -0.05])
      rho_d = max(rho_e + 0.07, self.T(h) + rr + 0.035)
      pts = [end, p1, p2,
             at(rho_d, s1 + 0.10, self.RIM + h - 0.03),
             at(max(rho_d - 0.02, self.T(0.5 * h) + rr + 0.035), s1 + 0.11, self.RIM + 0.5 * h),
             at(self.T0 + rr + 0.05, s1 + 0.13, self.RIM + 0.08 + rr),
             at(self.T0 + 0.27, s1 + 0.22, self.RIM + 0.95 * rr),
             at(self.T0 + 0.42, s1 + 0.45, self.RIM + 0.95 * rr),
             at(self.T0 + 0.47, s1 + 0.72, self.RIM + 0.95 * rr)]
      tail_c = self.catmull(pts, 26)
      pieces.append(tail_c[1:])
    line = np.vstack(pieces)
    V, F, W = self.rope_geom(line, rr)
    racc.add(V, F.tolist(), 0, wh_rand=tone)
    racc.W.append(W)
    return cxy, h

  def coil_on_ground(self, racc, cxy, rr, tone=0.5):
    """A loose, flattish pile: a spiral laid on the ground with a partial stack on top."""
    np, rng = self.np, self.rng
    a = np.linspace(0, 2 * np.pi * 3.2, 380)
    r = 0.16 + (0.40 - 0.16) * a / a[-1] + 0.02 * np.sin(3 * a + 1.0)
    ph = rng.uniform(0, 6.28)
    x, y = cxy[0] + r * np.cos(a + ph), cxy[1] + r * np.sin(a + ph)
    z = self.RIM + rr * 0.92 + 0.0 * a
    C1 = np.stack([x, y, z], 1)
    # a second layer lying on the outer spiral turns
    b = np.linspace(0, 2 * np.pi * 2.3, 280)
    r2 = 0.36 - 0.05 * b / b[-1] + 0.025 * np.sin(2 * b + 2.0)
    x2, y2 = cxy[0] + r2 * np.cos(-b + ph + 1.3), cxy[1] + r2 * np.sin(-b + ph + 1.3)
    z2 = self.RIM + rr * 0.92 + 1.75 * rr + 0.006 * np.sin(4 * b)
    join = self.catmull([C1[-1], C1[-1] + np.array([0.0, 0.0, 0.03]),
                         np.array([x2[0], y2[0], z2[0]])], 12)
    C = np.vstack([C1, join[1:-1], np.stack([x2, y2, z2], 1)])
    V, F, W = self.rope_geom(C, rr)
    racc.add(V, F.tolist(), 0, wh_rand=tone)
    racc.W.append(W)

  # ------------------------------------------------------------------ bucket + chain
  def bucket(self, th, yaw_deg, roll_deg=0.0):
    np, bmesh, rng = self.np, self.bmesh, self.rng
    from mathutils import Vector
    rb, rt, Hb, wall = 0.125, 0.168, 0.35, 0.0028
    # lathe profile (r, z), closed from axis to axis: underside, foot, outer wall with two beads, lip, inner wall
    def bead(z):
      return 0.0035 * (math.exp(-((z - 0.12) / 0.008) ** 2) + math.exp(-((z - 0.25) / 0.008) ** 2))
    prof = [(0.0, 0.006), (rb - 0.012, 0.006), (rb - 0.009, -0.008), (rb - 0.004, -0.012), (rb + 0.0005, -0.006)]
    for k in range(1, 40):
      z = Hb * k / 40.0
      prof.append((rb + (rt - rb) * z / Hb + bead(z), z))
    prof += [(rt + 0.0015, Hb + 0.002), (rt - wall, Hb + 0.002)]
    for k in range(39, 0, -1):
      z = Hb * k / 40.0
      prof.append((rb + (rt - rb) * z / Hb - wall + bead(z), z))
    prof += [(rb - wall - 0.002, 0.012), (0.0, 0.012)]
    nseg = 64
    V, F = [], []
    npf = len(prof)
    for i in range(nseg):
      a = 2 * math.pi * i / nseg
      for r, z in prof:
        V.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(nseg):
      i2 = (i + 1) % nseg
      for j in range(npf - 1):
        F.append([i * npf + j, i * npf + j + 1, i2 * npf + j + 1, i2 * npf + j])
    V = np.array(V)
    # rolled rim (torus)
    tor, nt, nm = [], 64, 10
    base = len(V)
    for i in range(nt):
      a = 2 * math.pi * i / nt
      for j in range(nm):
        b = 2 * math.pi * j / nm
        r = rt + 0.0015 + 0.0058 * math.cos(b)
        tor.append((r * math.cos(a), r * math.sin(a), Hb + 0.002 + 0.0058 * math.sin(b)))
    for i in range(nt):
      i2 = (i + 1) % nt
      for j in range(nm):
        j2 = (j + 1) % nm
        F.append([base + i * nm + j, base + i2 * nm + j, base + i2 * nm + j2, base + i * nm + j2])
    V = np.vstack([V, np.array(tor)])
    # ears (riveted lugs) at +-x just under the rim
    ears = []
    for sx in (-1, 1):
      bm = bmesh.new()
      bmesh.ops.create_cube(bm, size=1.0)
      for v in bm.verts:
        v.co = Vector((sx * (rt + 0.004) + v.co.x * 0.008, v.co.y * 0.034, Hb - 0.028 + v.co.z * 0.04))
      bm.verts.index_update()
      b0 = len(V)
      ev = np.array([v.co[:] for v in bm.verts])
      F += [[b0 + v.index for v in f.verts] for f in bm.faces]
      V = np.vstack([V, ev])
      bm.free()
      ears.append(np.array([sx * (rt + 0.009), 0.0, Hb - 0.028]))
    # dents: smooth inward pushes (same on both skins so the wall keeps its thickness)
    for _ in range(int(rng.integers(3, 6))):
      ad, zd = rng.uniform(0, 2 * math.pi), rng.uniform(0.06, Hb - 0.02)
      rad, dep = rng.uniform(0.03, 0.075), rng.uniform(0.006, 0.02)
      c = np.array([rt * math.cos(ad), rt * math.sin(ad), zd])
      dist = np.linalg.norm(V - c, axis=1)
      k = dep * np.exp(-(dist / rad) ** 2)
      rr_ = np.linalg.norm(V[:, :2], axis=1, keepdims=True) + 1e-9
      V[:, :2] -= k[:, None] * V[:, :2] / rr_
    V[:, 0] *= np.where(V[:, 2] > Hb * 0.6, 1.0 + 0.04 * (V[:, 2] - Hb * 0.6) / (Hb * 0.4), 1.0)  # oval mouth
    # bail handle: wire arc between the ears, hanging down past the mouth when the bucket lies on its side
    rh = rt + 0.012
    beta = math.asin(min(0.98, (rt + 0.002) / rh))
    w = np.array([0.0, math.sin(beta), math.cos(beta)])   # local y points down once laid on its side
    mid = np.array([0.0, 0.0, Hb - 0.028])
    arc = [mid + rh * (math.cos(f) * np.array([1.0, 0, 0]) + math.sin(f) * w) for f in np.linspace(0, math.pi, 40)]
    hV, hF, _ = self.rope_geom_tube(np.array(arc), 0.0042, sides=8)
    hb = len(V)
    V = np.vstack([V, hV])
    F += [[hb + i for i in f] for f in hF]
    tip = mid + rh * w
    # lay it on its side: local z (axis) -> horizontal direction, local y -> down
    ax = th + math.radians(yaw_deg)
    A = np.array([math.cos(ax), math.sin(ax), 0.0])
    Y = np.array([0.0, 0.0, -1.0])
    X = np.cross(Y, A)
    M = np.stack([X, Y, A], 1)
    rl = math.radians(roll_deg)
    Rz = np.array([[math.cos(rl), -math.sin(rl), 0], [math.sin(rl), math.cos(rl), 0], [0, 0, 1]])
    M = M @ Rz
    # tilt about X so the lowest generator line lies level (the mouth is wider than the base)
    tilt = math.atan2(rt - rb, Hb)
    best = None
    for sg in (1, -1):
      t = sg * tilt
      Rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
      Vw = V @ (M @ Rx).T
      lo0 = Vw[np.abs(V[:, 2] - 0.0) < 0.01][:, 2].min()
      lo1 = Vw[np.abs(V[:, 2] - Hb) < 0.01][:, 2].min()
      if best is None or abs(lo0 - lo1) < best[0]:
        best = (abs(lo0 - lo1), M @ Rx)
    M = best[1]
    h = float(self.h_at(th))
    cxy = np.array(self.xy(th, 0.5 * self.T(h)))
    Vl = V @ M.T
    ctr = 0.5 * (Vl[:, :2].max(0) + Vl[:, :2].min(0))
    Vl[:, :2] -= ctr
    tip_l = tip @ M.T
    tip_l[:2] -= ctr
    # drop onto the wall top: smallest gap between the bucket's underside and the surface below it
    low = Vl[:, 2] < Vl[:, 2].min() + 0.05
    gaps = []
    for v in Vl[low][:: max(1, int(low.sum()) // 150)]:
      z = self.top_z(float(cxy[0] + v[0]), float(cxy[1] + v[1]), self.RIM + h - 0.2)
      if z is not None:
        gaps.append(v[2] - z)
    dz = -min(gaps) if gaps else self.RIM + h - Vl[:, 2].min()
    off = np.array([cxy[0], cxy[1], dz - 0.002])
    return Vl + off, F, tip_l + off, A

  def rope_geom_tube(self, C, rad, sides=8):
    np = self.np
    Tg = np.gradient(C, axis=0)
    Tg /= np.linalg.norm(Tg, axis=1, keepdims=True) + 1e-12
    N = np.empty_like(Tg)
    a = np.cross(Tg[0], [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-3:
      a = np.cross(Tg[0], [1.0, 0.0, 0.0])
    N[0] = a / np.linalg.norm(a)
    for i in range(1, len(C)):
      v = N[i - 1] - np.dot(N[i - 1], Tg[i]) * Tg[i]
      N[i] = v / (np.linalg.norm(v) + 1e-12)
    B = np.cross(Tg, N)
    psi = 2 * np.pi * np.arange(sides) / sides
    ring = C[:, None, :] + rad * (np.cos(psi)[None, :, None] * N[:, None, :] + np.sin(psi)[None, :, None] * B[:, None, :])
    n = len(C)
    idx = np.arange(n)[:, None] * sides + np.arange(sides)[None, :]
    i0, i1 = idx[:-1], idx[1:]
    F = np.stack([i0, np.roll(i0, -1, axis=1), np.roll(i1, -1, axis=1), i1], -1).reshape(-1, 4).tolist()
    F.append(list(range(sides))[::-1])
    F.append([(n - 1) * sides + k for k in range(sides)])
    return ring.reshape(-1, 3), F, None

  def chain(self, path, link_len=0.046, wire=0.0048):
    """Chain of oval links laid along a polyline (alternating 90 degrees)."""
    np = self.np
    P = np.asarray(path, float)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    pitch = link_len - 2 * wire * 1.1
    nl = int(s[-1] / pitch)
    V, F = [], []
    # one link centreline: stadium shape in the local x-y plane, x along the chain
    w_in = 0.5 * (0.026 - 2 * wire)
    straight = link_len * 0.5 - wire - w_in
    cl = []
    for k in range(28):
      t = k / 28.0 * 2 * math.pi
      if t < math.pi:
        cx = straight + w_in * math.sin(t)
        cy = w_in * math.cos(t)
      else:
        cx = -straight - w_in * math.sin(t - math.pi)
        cy = -w_in * math.cos(t - math.pi)
      cl.append((cx, cy))
    cl = np.array(cl)
    tg = np.gradient(np.vstack([cl[-1], cl, cl[0]]), axis=0)[1:-1]
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nrm = np.stack([tg[:, 1], -tg[:, 0]], 1)
    ns = 6
    up = np.array([0.0, 0.0, 1.0])
    for li in range(nl):
      sc = (li + 0.5) * pitch
      c = np.array([np.interp(sc, s, P[:, k]) for k in range(3)])
      t0 = np.array([np.interp(sc + 0.01, s, P[:, k]) for k in range(3)]) - np.array(
        [np.interp(sc - 0.01, s, P[:, k]) for k in range(3)])
      t0 /= np.linalg.norm(t0) + 1e-12
      side = np.cross(up, t0)
      if np.linalg.norm(side) < 1e-3:
        side = np.array([1.0, 0, 0])
      side /= np.linalg.norm(side)
      nn = np.cross(t0, side)
      if li % 2:
        side, nn = nn, -side
      tw = self.rng.uniform(-0.3, 0.3)
      side, nn = math.cos(tw) * side + math.sin(tw) * nn, -math.sin(tw) * side + math.cos(tw) * nn
      b0 = len(V)
      for k in range(len(cl)):
        p = c + cl[k, 0] * t0 + cl[k, 1] * side
        n2 = nrm[k, 0] * t0 + nrm[k, 1] * side
        for m in range(ns):
          ps = 2 * math.pi * m / ns
          V.append(p + wire * (math.cos(ps) * n2 + math.sin(ps) * nn))
      nk = len(cl)
      for k in range(nk):
        k2 = (k + 1) % nk
        for m in range(ns):
          m2 = (m + 1) % ns
          F.append([b0 + k * ns + m, b0 + k2 * ns + m, b0 + k2 * ns + m2, b0 + k * ns + m2])
    return np.array(V), F

  # ------------------------------------------------------------------ materials
  def materials(self):
    P = self.P
    k = P["albedo"]
    self.mat_stone = self._mat_stone("wellhead_stone", k)
    self.mat_mortar = self._mat_mortar("wellhead_mortar", k * float(P.get("mortar_value", 1.0)))
    self.mat_rope = self._mat_rope("wellhead_rope", k)
    self.mat_iron = self._mat_iron("wellhead_iron", k)
    self.mat_soil = self._mat_soil("wellhead_soil", k)

  def _nodes(self, name):
    m = self.bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links, m.node_tree.nodes["Principled BSDF"]

  def _noise(self, N, L, vec, scale, detail=4.0, rough=0.55, dist=0.0):
    n = N.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    n.inputs["Distortion"].default_value = dist
    if vec is not None:
      L.new(vec, n.inputs["Vector"])
    return n

  def _ramp(self, N, L, src, stops):
    r = N.new("ShaderNodeValToRGB")
    els = r.color_ramp.elements
    while len(els) < len(stops):
      els.new(0.5)
    for e, (p, c) in zip(els, stops):
      e.position = p
      e.color = (*c, 1.0) if len(c) == 3 else c
    L.new(src, r.inputs["Fac"])
    return r

  def _mul(self, N, L, a, b, blend="MULTIPLY", fac=1.0):
    m = N.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.blend_type = blend
    _sock(m.inputs, "Factor").default_value = fac
    if isinstance(a, tuple):
      _sock(m.inputs, "A").default_value = (*a, 1.0)
    else:
      L.new(a, _sock(m.inputs, "A"))
    if isinstance(b, tuple):
      _sock(m.inputs, "B").default_value = (*b, 1.0)
    else:
      L.new(b, _sock(m.inputs, "B"))
    return _sock(m.outputs, "Result"), m

  def _maprange(self, N, L, src, a, b, c, d, clamp=True):
    m = N.new("ShaderNodeMapRange")
    m.clamp = clamp
    L.new(src, m.inputs["Value"])
    m.inputs["From Min"].default_value = a
    m.inputs["From Max"].default_value = b
    m.inputs["To Min"].default_value = c
    m.inputs["To Max"].default_value = d
    return m.outputs["Result"]

  def _ao(self, N, L, dist, lo, samples=8):
    ao = N.new("ShaderNodeAmbientOcclusion")
    ao.samples = samples
    ao.only_local = True
    ao.inputs["Distance"].default_value = dist
    return self._maprange(N, L, ao.outputs["AO"], 0.0, 1.0, lo, 1.0)

  def _mat_stone(self, name, k):
    P = self.P
    m, N, L, bsdf = self._nodes(name)
    geo = N.new("ShaderNodeNewGeometry")
    rnd = N.new("ShaderNodeAttribute")
    rnd.attribute_name = "wh_rand"
    part = N.new("ShaderNodeAttribute")
    part.attribute_name = "wh_part"
    # per-stone offset so no texture pattern runs continuously across joints
    off = N.new("ShaderNodeVectorMath")
    off.operation = "MULTIPLY_ADD"
    L.new(rnd.outputs["Fac"], off.inputs[0])
    off.inputs[1].default_value = (37.1, 17.3, 23.9)
    L.new(geo.outputs["Position"], off.inputs[2])
    pv = off.outputs["Vector"]
    c = P["stone_contrast"]

    def tone(rgb):
      g = sum(rgb) / 3.0
      return tuple(k * (g + c * (v - g)) for v in rgb)
    base = self._ramp(N, L, rnd.outputs["Fac"], [
      (0.00, tone((0.27, 0.20, 0.13))), (0.14, tone((0.37, 0.27, 0.165))), (0.28, tone((0.22, 0.15, 0.095))),
      (0.42, tone((0.20, 0.185, 0.165))), (0.56, tone((0.32, 0.25, 0.175))), (0.70, tone((0.15, 0.12, 0.095))),
      (0.84, tone((0.40, 0.31, 0.20))), (1.00, tone((0.27, 0.235, 0.195)))])
    col = base.outputs["Color"]
    # second per-stone hash: overall brightness (stones of one wall differ a lot in value)
    h2 = N.new("ShaderNodeMath")
    h2.operation = "FRACT"
    h2m = N.new("ShaderNodeMath")
    h2m.operation = "MULTIPLY"
    L.new(rnd.outputs["Fac"], h2m.inputs[0])
    h2m.inputs[1].default_value = 7.31
    L.new(h2m.outputs[0], h2.inputs[0])
    bri = self._ramp(N, L, h2.outputs[0], [(0.0, (0.62, 0.62, 0.62)), (0.5, (1.0, 0.98, 0.96)), (1.0, (1.42, 1.36, 1.28))])
    col, _ = self._mul(N, L, col, bri.outputs["Color"])
    # speckle (grain) and blotches (iron staining)
    nsp = self._noise(N, L, pv, 210.0, 2.0, 0.5)
    col, _ = self._mul(N, L, col, self._ramp(N, L, nsp.outputs["Fac"], [(0.32, (0.8, 0.8, 0.8)), (0.68, (1.14, 1.12, 1.1))]).outputs["Color"])
    nbl = self._noise(N, L, pv, 12.0, 6.0, 0.65)
    col, _ = self._mul(N, L, col, self._ramp(N, L, nbl.outputs["Fac"], [(0.38, (0.78, 0.74, 0.72)), (0.5, (1.0, 1.0, 1.0)), (0.66, (1.12, 1.0, 0.86))]).outputs["Color"])
    # mottling inside each stone
    n1 = self._noise(N, L, pv, 3.0, 6.0, 0.6)
    col, _ = self._mul(N, L, col, self._ramp(N, L, n1.outputs["Fac"], [(0.3, (0.72, 0.70, 0.68)), (0.72, (1.18, 1.12, 1.06))]).outputs["Color"])
    n2 = self._noise(N, L, pv, 38.0, 3.0, 0.6)
    col, _ = self._mul(N, L, col, self._ramp(N, L, n2.outputs["Fac"], [(0.35, (0.86, 0.86, 0.86)), (0.65, (1.08, 1.07, 1.05))]).outputs["Color"])
    # inner face of a rubble parapet (wh_in = 1): toned toward the grey slate of the shaft below it
    if P.get("inner_slate", 0.0) > 0.0:
      inn = N.new("ShaderNodeAttribute")
      inn.attribute_name = "wh_in"
      bwn = N.new("ShaderNodeRGBToBW")
      L.new(col, bwn.inputs["Color"])
      gry = N.new("ShaderNodeCombineColor")
      L.new(bwn.outputs["Val"], gry.inputs["Red"])
      L.new(bwn.outputs["Val"], gry.inputs["Green"])
      L.new(bwn.outputs["Val"], gry.inputs["Blue"])
      slate, _ = self._mul(N, L, gry.outputs["Color"], (0.80, 0.83, 0.88))
      fin = N.new("ShaderNodeMath")
      fin.operation = "MULTIPLY"
      L.new(inn.outputs["Fac"], fin.inputs[0])
      fin.inputs[1].default_value = float(P["inner_slate"])
      mixi = N.new("ShaderNodeMix")
      mixi.data_type = "RGBA"
      L.new(fin.outputs[0], _sock(mixi.inputs, "Factor"))
      L.new(col, _sock(mixi.inputs, "A"))
      L.new(slate, _sock(mixi.inputs, "B"))
      col = _sock(mixi.outputs, "Result")
    # inner face (part 0) and capping (part 2): less saturated, so the wall top seen from the pit is not a row of
    # terracotta loaves
    if float(P.get("cap_desat", 0.0)) > 0.0:
      pa = part.outputs["Fac"]
      m0 = N.new("ShaderNodeMath")
      m0.operation = "LESS_THAN"
      L.new(pa, m0.inputs[0])
      m0.inputs[1].default_value = 0.5
      d2 = N.new("ShaderNodeMath")
      d2.operation = "COMPARE"
      L.new(pa, d2.inputs[0])
      d2.inputs[1].default_value = 2.0
      d2.inputs[2].default_value = 0.5
      mk = N.new("ShaderNodeMath")
      mk.operation = "MAXIMUM"
      L.new(m0.outputs[0], mk.inputs[0])
      L.new(d2.outputs[0], mk.inputs[1])
      fk = N.new("ShaderNodeMath")
      fk.operation = "MULTIPLY"
      L.new(mk.outputs[0], fk.inputs[0])
      fk.inputs[1].default_value = float(P["cap_desat"])
      bw2 = N.new("ShaderNodeRGBToBW")
      L.new(col, bw2.inputs["Color"])
      g2 = N.new("ShaderNodeCombineColor")
      for ch in ("Red", "Green", "Blue"):
        L.new(bw2.outputs["Val"], g2.inputs[ch])
      neu, _ = self._mul(N, L, g2.outputs["Color"], (1.02, 0.97, 0.9))
      mixd = N.new("ShaderNodeMix")
      mixd.data_type = "RGBA"
      L.new(fk.outputs[0], _sock(mixd.inputs, "Factor"))
      L.new(col, _sock(mixd.inputs, "A"))
      L.new(neu, _sock(mixd.inputs, "B"))
      col = _sock(mixd.outputs, "Result")
    # dark weathering crust (the black patina of the movie's parapet): patchy, on the outside (part >= 1) only;
    # the inner face (part 0) stays like the shaft
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs["Vector"])
    n3 = self._noise(N, L, geo.outputs["Position"], 1.6, 8.0, 0.62)
    crust = self._ramp(N, L, n3.outputs["Fac"], [(0.36, (1.0, 1.0, 1.0)), (0.56, (0.34, 0.33, 0.32))])
    pf = self._maprange(N, L, part.outputs["Fac"], 0.0, 5.0, 0.0, 1.0)
    ic = float(P.get("inner_crust", 0.0))
    pr = self._ramp(N, L, pf, [(0.0, (ic, ic, ic)), (0.19, (0.6, 0.6, 0.6)), (0.39, (0.5, 0.5, 0.5)),
                               (0.59, (0.35, 0.35, 0.35)), (0.79, (0.25, 0.25, 0.25)), (0.99, (0.25, 0.25, 0.25))])
    pr.color_ramp.interpolation = "CONSTANT"
    gr = N.new("ShaderNodeMath")
    gr.operation = "MULTIPLY"
    L.new(pr.outputs["Color"], gr.inputs[0])
    gr.inputs[1].default_value = P["grime"]
    crusted, _ = self._mul(N, L, col, crust.outputs["Color"])
    mixc = N.new("ShaderNodeMix")
    mixc.data_type = "RGBA"
    L.new(gr.outputs[0], _sock(mixc.inputs, "Factor"))
    L.new(col, _sock(mixc.inputs, "A"))
    L.new(crusted, _sock(mixc.inputs, "B"))
    col = _sock(mixc.outputs, "Result")
    # vertical rain streaks
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (9.0, 9.0, 0.8)
    L.new(geo.outputs["Position"], mp.inputs["Vector"])
    n4 = self._noise(N, L, mp.outputs["Vector"], 2.0, 4.0, 0.5)
    col, _ = self._mul(N, L, col, self._ramp(N, L, n4.outputs["Fac"], [(0.42, (1.0, 1.0, 1.0)), (0.62, (0.72, 0.70, 0.68))]).outputs["Color"])
    # soil splash near the ground
    zs = self._maprange(N, L, sep.outputs["Z"], self.RIM - 0.05, self.RIM + 0.28, 0.0, 1.0)
    splash = self._ramp(N, L, zs, [(0.0, (0.62, 0.55, 0.46)), (1.0, (1.0, 1.0, 1.0))])
    col, _ = self._mul(N, L, col, splash.outputs["Color"])
    # dust on upward faces
    nz = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], nz.inputs["Vector"])
    up = self._maprange(N, L, nz.outputs["Z"], 0.5, 0.95, 0.0, 0.45)
    n5 = self._noise(N, L, geo.outputs["Position"], 7.0, 5.0, 0.6)
    dmask = N.new("ShaderNodeMath")
    dmask.operation = "MULTIPLY"
    L.new(up, dmask.inputs[0])
    L.new(self._maprange(N, L, n5.outputs["Fac"], 0.35, 0.65, 0.3, 1.0), dmask.inputs[1])
    dmix = N.new("ShaderNodeMix")
    dmix.data_type = "RGBA"
    L.new(dmask.outputs[0], _sock(dmix.inputs, "Factor"))
    L.new(col, _sock(dmix.inputs, "A"))
    dt_ = P.get("dust_tone", (0.33, 0.27, 0.20))
    _sock(dmix.inputs, "B").default_value = (dt_[0] * k, dt_[1] * k, dt_[2] * k, 1)
    col = _sock(dmix.outputs, "Result")
    # crevice darkening
    col, _ = self._mul(N, L, col, self._ao(N, L, 0.07, 0.35))
    L.new(col, bsdf.inputs["Base Color"])
    L.new(self._maprange(N, L, n2.outputs["Fac"], 0.3, 0.7, 0.84, 0.97), bsdf.inputs["Roughness"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    # surface: grain, pits, broad undulation
    b1n = self._noise(N, L, pv, 90.0, 6.0, 0.65)
    b1 = N.new("ShaderNodeBump")
    b1.inputs["Strength"].default_value = 0.9
    b1.inputs["Distance"].default_value = 0.004
    L.new(b1n.outputs["Fac"], b1.inputs["Height"])
    vor = N.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 26.0
    vor.inputs["Randomness"].default_value = 1.0
    L.new(pv, vor.inputs["Vector"])
    pits = self._maprange(N, L, vor.outputs["Distance"], 0.0, 0.22, 0.0, 1.0)
    b2 = N.new("ShaderNodeBump")
    b2.inputs["Strength"].default_value = 0.6
    b2.inputs["Distance"].default_value = 0.007
    L.new(pits, b2.inputs["Height"])
    L.new(b1.outputs["Normal"], b2.inputs["Normal"])
    b3n = self._noise(N, L, pv, 5.0, 5.0, 0.62)
    b3 = N.new("ShaderNodeBump")
    b3.inputs["Strength"].default_value = 0.65
    b3.inputs["Distance"].default_value = 0.03
    L.new(b3n.outputs["Fac"], b3.inputs["Height"])
    L.new(b2.outputs["Normal"], b3.inputs["Normal"])
    fac = N.new("ShaderNodeTexVoronoi")                   # chipped facets a few cm across
    fac.inputs["Scale"].default_value = 11.0
    fac.inputs["Randomness"].default_value = 0.9
    L.new(pv, fac.inputs["Vector"])
    b4 = N.new("ShaderNodeBump")
    b4.inputs["Strength"].default_value = 0.45
    b4.inputs["Distance"].default_value = 0.015
    L.new(fac.outputs["Distance"], b4.inputs["Height"])
    L.new(b3.outputs["Normal"], b4.inputs["Normal"])
    L.new(b4.outputs["Normal"], bsdf.inputs["Normal"])
    return m

  def _mat_mortar(self, name, k):
    """Weathered lime/earth mortar: dark grey-brown on the faces, dustier and lighter where it faces the sky."""
    m, N, L, bsdf = self._nodes(name)
    geo = N.new("ShaderNodeNewGeometry")
    n1 = self._noise(N, L, geo.outputs["Position"], 4.0, 8.0, 0.65)
    base = self._ramp(N, L, n1.outputs["Fac"], [(0.25, (0.062 * k, 0.058 * k, 0.054 * k)),
                                               (0.55, (0.12 * k, 0.11 * k, 0.096 * k)),
                                               (0.80, (0.19 * k, 0.17 * k, 0.142 * k))])
    n2 = self._noise(N, L, geo.outputs["Position"], 120.0, 2.0, 0.5)
    col, _ = self._mul(N, L, base.outputs["Color"], self._ramp(N, L, n2.outputs["Fac"], [(0.3, (0.75, 0.75, 0.75)), (0.7, (1.15, 1.12, 1.08))]).outputs["Color"])
    nz = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], nz.inputs["Vector"])
    up = self._maprange(N, L, nz.outputs["Z"], 0.4, 0.95, 0.0, 0.7)
    dmix = N.new("ShaderNodeMix")
    dmix.data_type = "RGBA"
    L.new(up, _sock(dmix.inputs, "Factor"))
    L.new(col, _sock(dmix.inputs, "A"))
    _sock(dmix.inputs, "B").default_value = (0.29 * k, 0.24 * k, 0.18 * k, 1)
    col = _sock(dmix.outputs, "Result")
    col, _ = self._mul(N, L, col, self._ao(N, L, 0.06, 0.3))
    L.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.98
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    b = N.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.9
    b.inputs["Distance"].default_value = 0.004
    L.new(n2.outputs["Fac"], b.inputs["Height"])
    grit = N.new("ShaderNodeTexVoronoi")                  # sand and grit in the lime
    grit.inputs["Scale"].default_value = 160.0
    L.new(geo.outputs["Position"], grit.inputs["Vector"])
    bg = N.new("ShaderNodeBump")
    bg.inputs["Strength"].default_value = 0.5
    bg.inputs["Distance"].default_value = 0.002
    L.new(grit.outputs["Distance"], bg.inputs["Height"])
    L.new(b.outputs["Normal"], bg.inputs["Normal"])
    b2 = N.new("ShaderNodeBump")
    b2.inputs["Strength"].default_value = 0.6
    b2.inputs["Distance"].default_value = 0.02
    L.new(self._noise(N, L, geo.outputs["Position"], 9.0, 5.0, 0.62).outputs["Fac"], b2.inputs["Height"])
    L.new(bg.outputs["Normal"], b2.inputs["Normal"])
    L.new(b2.outputs["Normal"], bsdf.inputs["Normal"])
    return m

  def _mat_rope(self, name, k):
    m, N, L, bsdf = self._nodes(name)
    fib = N.new("ShaderNodeAttribute")
    fib.attribute_name = "wh_fiber"
    rnd = N.new("ShaderNodeAttribute")
    rnd.attribute_name = "wh_rand"
    geo = N.new("ShaderNodeNewGeometry")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.5, 22.0, 22.0)
    L.new(fib.outputs["Vector"], mp.inputs["Vector"])
    nf = self._noise(N, L, mp.outputs["Vector"], 6.0, 8.0, 0.7)
    tr, tg, tb = self.P["rope_tone"]
    base = self._ramp(N, L, rnd.outputs["Fac"], [(0.0, (0.36 * k * tr, 0.27 * k * tg, 0.15 * k * tb)),
                                                 (1.0, (0.44 * k * tr, 0.345 * k * tg, 0.21 * k * tb))])
    col, _ = self._mul(N, L, base.outputs["Color"], self._ramp(N, L, nf.outputs["Fac"], [(0.3, (0.62, 0.58, 0.52)), (0.7, (1.15, 1.12, 1.08))]).outputs["Color"])
    n2 = self._noise(N, L, geo.outputs["Position"], 5.0, 4.0, 0.6)
    col, _ = self._mul(N, L, col, self._ramp(N, L, n2.outputs["Fac"], [(0.35, (0.7, 0.68, 0.66)), (0.7, (1.08, 1.05, 1.0))]).outputs["Color"])
    col, _ = self._mul(N, L, col, self._ao(N, L, 0.03, 0.3))
    L.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    bsdf.inputs["Sheen Weight"].default_value = float(self.P["rope_sheen"])
    bsdf.inputs["Sheen Roughness"].default_value = 0.6
    bsdf.inputs["Sheen Tint"].default_value = (*self.P["rope_sheen_tint"], 1)
    b = N.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.6
    b.inputs["Distance"].default_value = 0.0015
    L.new(nf.outputs["Fac"], b.inputs["Height"])
    L.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m

  def _mat_iron(self, name, k):
    m, N, L, bsdf = self._nodes(name)
    geo = N.new("ShaderNodeNewGeometry")
    n1 = self._noise(N, L, geo.outputs["Position"], 9.0, 10.0, 0.68)
    rust = self._maprange(N, L, n1.outputs["Fac"], float(self.P["rust"][0]), float(self.P["rust"][1]), 0.0, 1.0)
    n2 = self._noise(N, L, geo.outputs["Position"], 60.0, 4.0, 0.6)
    iron = self._ramp(N, L, n2.outputs["Fac"], [(0.3, (0.035, 0.032, 0.03)), (0.7, (0.075, 0.066, 0.058))])
    rcol = self._ramp(N, L, n2.outputs["Fac"], [(0.2, (0.16, 0.065, 0.025)), (0.8, (0.34, 0.16, 0.06))])
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    L.new(rust, _sock(mix.inputs, "Factor"))
    L.new(iron.outputs["Color"], _sock(mix.inputs, "A"))
    L.new(rcol.outputs["Color"], _sock(mix.inputs, "B"))
    iv = float(self.P["iron_value"])
    col, _ = self._mul(N, L, _sock(mix.outputs, "Result"), (k * iv, k * iv, k * iv))
    col, _ = self._mul(N, L, col, self._ao(N, L, 0.05, 0.3))
    L.new(col, bsdf.inputs["Base Color"])
    L.new(self._maprange(N, L, rust, 0.0, 1.0, 0.55, 0.0), bsdf.inputs["Metallic"])
    L.new(self._maprange(N, L, rust, 0.0, 1.0, 0.5, 0.92), bsdf.inputs["Roughness"])
    b = N.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.35
    b.inputs["Distance"].default_value = 0.002
    L.new(n2.outputs["Fac"], b.inputs["Height"])
    L.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m

  def _mat_soil(self, name, k):
    m, N, L, bsdf = self._nodes(name)
    geo = N.new("ShaderNodeNewGeometry")
    u = N.new("ShaderNodeAttribute")
    u.attribute_name = "wh_u"
    n1 = self._noise(N, L, geo.outputs["Position"], 3.0, 8.0, 0.6)
    base = self._ramp(N, L, n1.outputs["Fac"], [(0.3, (0.27 * k, 0.20 * k, 0.13 * k)), (0.7, (0.40 * k, 0.31 * k, 0.21 * k))])
    n2 = self._noise(N, L, geo.outputs["Position"], 70.0, 3.0, 0.6)
    col, _ = self._mul(N, L, base.outputs["Color"], self._ramp(N, L, n2.outputs["Fac"], [(0.35, (0.75, 0.73, 0.7)), (0.7, (1.1, 1.08, 1.05))]).outputs["Color"])
    col, _ = self._mul(N, L, col, self._ao(N, L, 0.08, 0.4))
    L.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.97
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    b = N.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.5
    b.inputs["Distance"].default_value = 0.004
    L.new(n2.outputs["Fac"], b.inputs["Height"])
    L.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    # fade into whatever ground is there toward the outer edge
    out = N["Material Output"]
    tr = N.new("ShaderNodeBsdfTransparent")
    mixs = N.new("ShaderNodeMixShader")
    fad = self._maprange(N, L, u.outputs["Fac"], 0.55, 0.97, 0.0, 1.0)
    L.new(fad, mixs.inputs["Fac"])
    L.new(bsdf.outputs["BSDF"], mixs.inputs[1])
    L.new(tr.outputs["BSDF"], mixs.inputs[2])
    L.new(mixs.outputs["Shader"], out.inputs["Surface"])
    if hasattr(m, "blend_method"):
      m.blend_method = "HASHED"
    return m

  # ------------------------------------------------------------------ mesh objects
  def make_obj(self, name, acc, mats, point_vec=None, flat=True, subsurf=0):
    np = self.np
    V = np.concatenate(acc.V)
    me = self.bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], acc.F)
    me.polygons.foreach_set("material_index", acc.mat)
    for kname, vals in acc.fa.items():
      a = me.attributes.new(kname, "FLOAT", "FACE")
      a.data.foreach_set("value", vals)
    if point_vec is not None:
      a = me.attributes.new(point_vec[0], "FLOAT_VECTOR", "POINT")
      a.data.foreach_set("vector", np.asarray(point_vec[1], np.float32).ravel())
    me.validate()
    if flat and not subsurf:
      me.shade_flat()
    else:
      me.shade_smooth()
    if subsurf and self.P["crease"] > 0:                     # semi-sharp stone edges, soft mortar
      mi = np.zeros(len(me.polygons), int)
      me.polygons.foreach_get("material_index", mi)
      ev = np.zeros(len(me.edges) * 2, int)
      me.edges.foreach_get("vertices", ev)
      vstone = np.zeros(len(me.vertices), bool)
      for pl, mm in zip(me.polygons, mi):
        if mm == 0:
          vstone[list(pl.vertices)] = True
      ev = ev.reshape(-1, 2)
      cr = np.where(vstone[ev[:, 0]] & vstone[ev[:, 1]], self.P["crease"], 0.0).astype(np.float32)
      a = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", "FLOAT", "EDGE")
      a.data.foreach_set("value", cr)
    ob = self.ctx["new_obj"](name, me, mats[0])
    for mt in mats[1:]:
      ob.data.materials.append(mt)
    if subsurf:
      md = ob.modifiers.new("wellhead_round", "SUBSURF")
      md.levels = subsurf
      md.render_levels = subsurf
      md.subdivision_type = "CATMULL_CLARK"
      tex = self.bpy.data.textures.get("wellhead_lumps")
      if tex is None:
        tex = self.bpy.data.textures.new("wellhead_lumps", type="CLOUDS")
        tex.noise_scale = 0.05
        tex.noise_depth = 2
      dm = ob.modifiers.new("wellhead_lumps", "DISPLACE")
      dm.texture = tex
      dm.texture_coords = "LOCAL"
      dm.direction = "NORMAL"
      dm.mid_level = 0.5
      dm.strength = 0.02
    return ob

  # ------------------------------------------------------------------ main
  def run(self):
    np, P = self.np, self.P
    self.gap = self.find_gap()
    if self.gap is None:
      the = math.radians(self.ctx["exit_azimuth_deg"])
      self.th0, self.th1 = the + math.pi, the + 3 * math.pi    # full ring (seam on the far side)
    else:
      g0, g1 = self.gap
      self.th0, self.th1 = g1, g0 + 2 * math.pi
    self.materials()
    wall = _Acc()
    sub = int(P["subdiv"])
    if P["inner_style"] == "shaft":
      self.shaft_band()
      n_in = 0
    else:
      n_in = self.face_courses(wall, "in", rubble=P["inner_style"] == "rubble")
    n_out = self.face_courses(wall, "out")
    n_cap = self.capping(wall)
    n_hrt = self.hearting(wall)
    self.core(wall)
    wall_ob = self.make_obj("wellhead_wall", wall, [self.mat_stone, self.mat_mortar], subsurf=sub)
    rub = _Acc()
    n_rub = self.rubble(rub)
    n_rub += self.gravel(rub)
    if rub.V:
      self.make_obj("wellhead_rubble", rub, [self.mat_stone], subsurf=sub)
    self.build_bvh([wall_ob])
    if P["berm"]:
      self.berm()
    the = math.radians(self.ctx["exit_azimuth_deg"])
    if self.gap is not None:
      th_plus = self.th0 + (self.ramps[0] + 0.42) / self.rmid
      th_minus = self.th1 - (self.ramps[1] + 0.12) / self.rmid
    else:
      th_plus, th_minus = the + 2 * math.pi + math.radians(32), the + 2 * math.pi - math.radians(30)
    props = []
    if P["ropes"]:
      racc = _Acc()
      racc.W = []
      thc = math.radians(P["coil_az"]) if P["coil_az"] is not None else th_plus
      thc = self._wrap_into(thc)
      mound = P["coil_style"] == "mound"
      props.append(("coil", self.coil_on_wall(racc, thc, 0.27 if mound else 0.25, 15 if mound else 7,
                                              0.024 if mound else 0.022, tail=True, tone=0.35)))
      thf = math.radians(P["far_coil_az"]) if P["far_coil_az"] is not None else the + math.radians(165)
      thf = self._wrap_into(thf)
      props.append(("far_coil", self.coil_on_wall(racc, thf, 0.25 if mound else 0.23, 12 if mound else 5,
                                                  0.022 if mound else 0.021, tail=False, tone=0.7)))
      if P["ground_coil"]:
        thg = thc + 1.35 / self.rmid
        gxy = self.xy(thg, self.T0 + 0.75)
        if self.rdist(*gxy) > P["clearance"] + 0.5 and not self.blocks_view(gxy[0], gxy[1], 0.45):
          self.coil_on_ground(racc, gxy, 0.021, tone=0.55)
          props.append(("ground_coil", (gxy, 0.0)))
      self.make_obj("wellhead_rope", racc, [self.mat_rope], point_vec=("wh_fiber", np.concatenate(racc.W)), flat=False)
    if P["bucket"]:
      thb = math.radians(P["bucket_az"]) if P["bucket_az"] is not None else th_minus
      thb = self._wrap_into(thb)
      Vb, Fb, tip, A = self.bucket(thb, yaw_deg=P["bucket_yaw"], roll_deg=0.0)
      bacc = _Acc()
      bacc.add(Vb, Fb, 0)
      # chain from the handle over the outer edge of the wall, down the face to the ground
      h = float(self.h_at(thb))
      o = np.array([self.CX, self.CY, self.RIM])
      tht = math.atan2(tip[1] - self.CY, tip[0] - self.CX) + 0.06 / self.rmid
      er = np.array([math.cos(tht), math.sin(tht), 0.0])
      et = np.array([-math.sin(tht), math.cos(tht), 0.0])
      s0 = float((tip - o) @ et)

      def at(rho, s, z):
        return o + (self.ri + rho) * er + s * et + np.array([0.0, 0.0, z])
      q = at(self.T(h) - 0.035, s0 + 0.05, 0.0)
      zt = self.top_z(float(q[0]), float(q[1]), self.RIM + h - 0.2) or self.RIM + h
      q[2] = zt + 0.006
      path = [tip, tip + 0.05 * A + np.array([0, 0, -0.004]), q,
              at(self.T(h) + 0.03, s0 + 0.07, h - 0.05),
              at(self.T(0.4 * h) + 0.028, s0 + 0.09, 0.4 * h),
              at(self.T0 + 0.04, s0 + 0.10, 0.05),
              at(self.T0 + 0.16, s0 + 0.16, 0.006)]
      cV, cF = self.chain(self.catmull(path, 16))
      bacc.add(cV, cF, 0)
      self.make_obj("wellhead_bucket", bacc, [self.mat_iron], flat=False)
      props.append(("bucket", (self.xy(thb, 0.25), h)))
    # info for other modules (keep-out ring) and the log
    self.ctx["wellhead"] = dict(r_in=self.ri, r_out=self.ri + self.T0 + 0.3, top=self.RIM + self.h0 + 0.05,
                                gap=None if self.gap is None else tuple(math.degrees(g) for g in self.gap))
    dg = self.bpy.context.evaluated_depsgraph_get()
    dg.update()
    tris = 0
    for o in self.bpy.data.objects:
      if o.name.startswith("wellhead_") and o.type == "MESH":
        me = o.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        tris += len(me.loop_triangles)
        o.evaluated_get(dg).to_mesh_clear()
    print("[wellhead] task %s gap %s deg, stones in %d out %d cap %d hearting %d rubble %d, render triangles %d" % (
      self.ctx["task"], None if self.gap is None else "%.1f..%.1f" % tuple(math.degrees(g) for g in self.gap),
      n_in, n_out, n_cap, n_hrt, n_rub, tris))
    for nm, (xy, h) in props:
      print("[wellhead] %s at (%.2f, %.2f) wall top %.2f, robot dist %.2f" % (nm, xy[0], xy[1], self.RIM + h, self.rdist(*xy)))
    self.verify()
    if P["debug"]:
      self.debug_views(props)

  def _wrap_into(self, th):
    while th < self.th0:
      th += 2 * math.pi
    while th > self.th1:
      th -= 2 * math.pi
    return th

  def verify(self):
    """Independent check with the scene's own near_robot on every well-head vertex near the exit."""
    np = self.np
    near = self.ctx["near_robot"]
    bad = 0
    for ob in self.bpy.data.objects:
      if not ob.name.startswith("wellhead_") or ob.type != "MESH":
        continue
      co = np.zeros(len(ob.data.vertices) * 3)
      ob.data.vertices.foreach_get("co", co)
      co = co.reshape(-1, 3)
      ex = np.array([math.cos(math.radians(self.ctx["exit_azimuth_deg"])), math.sin(math.radians(self.ctx["exit_azimuth_deg"]))])
      d = np.hypot(co[:, 0] - (self.CX + self.R * ex[0]), co[:, 1] - (self.CY + self.R * ex[1]))
      sel = co[(d < 3.0) & (co[:, 2] > self.RIM - 0.03)]
      for x, y, _ in sel[:: max(1, len(sel) // 6000)]:
        if near(float(x), float(y), 0.4):
          bad += 1
      zone = (co[:, 0] > 0.5) & (co[:, 0] < 1.6) & (np.abs(co[:, 1]) < 0.8) & (co[:, 2] > self.RIM - 0.03)
      if self.ctx["task"] == "hero" and zone.any():
        print("[wellhead] verify: %s has %d vertices on the robot's walking ground" % (ob.name, int(zone.sum())))
        bad += int(zone.sum())
    print("[wellhead] verify: well-head vertices within 0.4 m of the robot path or on its walking ground: %d" % bad)

  def debug_views(self, props):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    scene = self.ctx["scene"]
    for f in (40, 100, 160, 220, 270, 300, 330, 380, 20, 180):
      if f > self.ctx["f_end"]:
        continue
      scene.frame_set(f)
      cam = scene.camera
      out = []
      for nm, (xy, h) in props:
        p = world_to_camera_view(scene, cam, Vector((xy[0], xy[1], self.RIM + h + 0.15)))
        out.append("%s(%.2f,%.2f,%.1f)" % (nm, p.x, p.y, p.z))
      print("[wellhead] frame %d cam %s at %s: %s" % (f, cam.name, tuple(round(v, 2) for v in cam.matrix_world.translation), " ".join(out)))
      if f in (270, 300, 330):
        row = []
        for az in range(-44, -14, 3):
          th = math.radians(az)
          xy = self.xy(th, 0.25)
          p = world_to_camera_view(scene, cam, Vector((xy[0], xy[1], self.RIM + 0.75)))
          row.append("%d:(%.2f,%.2f)" % (az, p.x, p.y))
        print("[wellhead]   wall-top az -> screen:", " ".join(row))


def build(ctx):
  P = dict(DEFAULTS)
  P.update(ctx["PIT"].get("wellhead", {}))
  _WellHead(ctx, P).run()


def post(ctx):
  """Runs after every module's build: re-sync the inner band with whatever the shaft became."""
  bpy = ctx["bpy"]
  band = bpy.data.objects.get("wellhead_band")
  shaft = bpy.data.objects.get("shaft")
  if band is not None and shaft is not None:
    mats = list(shaft.data.materials)
    if mats and list(band.data.materials) != mats:
      band.data.materials.clear()
      for m in mats:
        band.data.materials.append(m)
      print("[wellhead] post: inner band now uses the shaft materials", [m.name for m in mats])
    have = [(m.type, getattr(m, "texture", None), getattr(m, "strength", None)) for m in band.modifiers]
    want = [(m.type, getattr(m, "texture", None), getattr(m, "strength", None)) for m in shaft.modifiers
            if m.type == "DISPLACE"]
    if have != want:
      for m in list(band.modifiers):
        band.modifiers.remove(m)
      for m in shaft.modifiers:
        if m.type != "DISPLACE":
          continue
        d = band.modifiers.new(m.name, "DISPLACE")
        for attr in ("texture", "strength", "direction", "mid_level", "texture_coords", "texture_coords_object",
                     "space", "vertex_group", "uv_layer"):
          try:
            setattr(d, attr, getattr(m, attr))
          except (AttributeError, TypeError):
            pass
      print("[wellhead] post: inner band displacement re-synced with the shaft")
  scene = ctx["scene"]
  if scene.render.engine == "CYCLES":
    scene.cycles.transparent_max_bounces = max(scene.cycles.transparent_max_bounces, 8)
