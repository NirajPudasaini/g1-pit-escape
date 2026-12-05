"""fort: a Mehrangarh-style hill fort behind the pit for the end shots (realism module for build_scene.py).

Enable with PIT['modules'] += ['fort'] (after 'ground' if that module is used) and PIT['fort_style'] = 'none' so the
old fort is not built. Placement: PIT['fort_azimuth'] (deg from the pit centre, default 150). Tuning:
PIT['fort'] = {key: value} with the keys of DEFAULTS. Everything is modelled in a local fort frame (x to the right as
seen from the pit, y away from the pit, z up from the rim plane) under the empty 'fort_root'; the materials take
texture coordinates in that frame.

Built: a rocky ridge (rock shelf under the walls, a ledged bank with outcrops, a gentle slope with rubble, boulders,
dry grass, trees and shrubs); battered sandstone curtain walls with buttresses, string courses, slit rows, parapets,
merlons and bushes on the wall walk; towers built and rebuilt over centuries, each its own (TOWERS): round, half-round
engaged in the wall, 6-, 7- and 8-sided, square and oblong footprints of different size, height, batter, bulge, lean
and set-forward, on stepped bases that follow the rock and are broken here and there, rebuilt upper parts set back on
a ledge, different parapets (plain with loopholes, or with merlons, some missing or broken; the older towers have lost
a stretch of parapet), corbelled machicolations, a chhatri or a jharokha on some, and one lower, ruined tower whose
collapse took the walls next to it down in a broken slope to its rim (rubble at the foot); the curtain walls between
them differ in height, step up and down with the rock, have set-back ledges, their own parapets and buttress spacing;
a palace complex on the walls with stacked projecting bays on pendant corbels, rows of arched windows, jharokhas,
chhajja eaves, parapets with kanguras and chhatris. Repeated parts are instanced with geometry nodes. Sandstone
shading: coursed ashlar, per-block tone, stepped repair patches, broad tonal zones, rain streaks below wall tops
(vertex attribute 'dtop'), dirt at the foot ('hag'); each tower, wall stretch and rebuilt part is a masonry section
(vertex attribute 'fsec') with its own course height and block length, tone (pale cream, as is, red-brown or darker
weathered stone), share of patches, streaks and cracks. Aerial haze for camera rays follows the world's Nishita sky
(drivers, so per-shot suns work).

Brightness: the set is lit very brightly (see the calibration note in realism/ground.py), so albedos are scaled.
The hill uses rock_value (matches the ground module's soil). The stone uses `value`, or, if that is None, value_lit
when the sun of the shots whose camera is above the rim lights the fort front and value_backlit when it backlights it.

Interplay: if ctx['ground_z'] exists (the ground module ran first) the hill sits on that terrain. Exports
ctx['fort_ground_z'](X, Y) -> world z of the hill (or -inf off it) for modules that run later. The hill never comes
within R + 14 m of the pit centre; everything else is 50 m or more away.
"""
import math

import bmesh
import bpy
import numpy as np

TAG = "fort_"
DEFAULTS = dict(
    distance=78.0,      # pit centre -> front wall line (m)
    yaw=0.0,            # extra turn of the whole plan about its centre (deg, counterclockwise seen from above)
    shift=0.0,          # slide the plan sideways (m, + = to the right as seen from the pit)
    scale=1.0,          # overall size
    hill=15.0,          # wall foot above the plain at the front (m)
    rise=0.22,          # the ridge climbs away from the pit (m per m)
    plateau=15.0,       # rock shelf in front of the wall line that the bastions stand on (m)
    bank=12.0,          # steep rocky bank below the shelf (m, horizontal)
    slope=28.0,         # gentle lower slope from the hill foot to the bank (m)
    wall_h=26.0,        # curtain wall height (m)
    batter=0.16,        # wall batter (horizontal per vertical)
    haze_dist=650.0,    # aerial perspective: a fraction 1 - exp(-d / haze_dist) of the colour is haze (0 = off)
    haze_color=None,    # None: the world's sky just above the horizon in the view azimuth; or a fixed (r, g, b)
    haze_horizon_z=0.035,
    haze_strength=1.0,
    value=None,         # stone brightness (albedo scale). None: from the sun of the shots that see the fort (the set
                        # is lit very brightly, see the ground module note): value_lit if that sun lights the fort
                        # front, value_backlit if the front is in shade
    value_lit=0.35,
    value_backlit=0.85,
    rock_value=0.2,     # hill rock / grass / boulder brightness (matches the ground module's soil palette)
    ao=True,            # crevice darkening (ambient occlusion node)
    trees=True,
    rocks=True,
    seed=11,
    follow_ground=True,  # sit the hill on ctx['ground_z'] when the ground module ran first
    contrast=1.0,       # stone texture contrast: scales the spread of course, block, mottling, zone and patch tones
    rough=0.0,          # masonry unevenness 0..1: bulges and sags, an uneven tower outline, set-back ledges on the
                        # towers, uneven curtain wall faces (0 = smooth)
    sections=1.0,       # how much the masonry differs between sections (course size, tone, patches, streaks; 0 = alike)
    cracks=1.0,         # crack strength in the cracked sections (0 = none)
    merlon_drop=0.0,    # share of merlons missing (fallen), some in gaps of 2-4
    merlon_jitter=0.0,  # per-merlon size and tilt variation (fraction)
    window_jitter=0.0,  # per-window size variation (fraction)
    window_drop=0.0,    # extra share of palace windows left out
    boulders="round",   # "round": lumpy rounded boulders; "angular": fractured sandstone blocks with flat facets
    boulder_n=26,       # boulder clusters
    boulder_scale=1.0,  # boulder size multiplier
    streak_k=1.0,       # rain-streak strength multiplier on the stone
    stone_bump=1.0,     # bump strength multiplier on the stone
)

# The wall line as first laid out (sites of the first eleven bastions, fort frame). The palace stands on the walls of
# the near stretch, so the line and the wall heights between x = PALACE_X stay as they were laid out.
SITES0 = [(-175.0, 115.0), (-122.0, 66.0), (-72.0, 26.0), (-18.0, -2.0), (24.0, 4.0), (62.0, 16.0), (100.0, 38.0),
          (138.0, 66.0), (178.0, 98.0), (222.0, 132.0), (270.0, 170.0)]
PALACE_X = (-72.5, 100.5)

# The towers, left to right as seen from the pit; x is the site on the first wall line. Each is built its own way:
#   k      footprint: round | d (half-round engaged in the wall) | poly (n sides, irr: irregular) |
#          rect (asp: width along the wall / depth, cr: corner radius as a share of the half-width)
#   r      half-width (m); rot: turn of the footprint (deg); out: centre in front of the wall line (share of r,
#          negative = set back); bend: the wall line kinks at this site (m, + = away from the pit)
#   dh     top over the higher neighbouring wall top (m); H: height above the wall foot instead (at least 0.4 m over
#          the neighbouring walls); a ruin stands ruin_h x wall_h high and takes the walls next to it down
#   wall   height of the curtain wall to the right (m; default drawn per wall)
#   bat    batter below the knee, above it, knee height (share of the height); bulge: belly (m, - = sag);
#          lean: (slope, direction in deg counterclockwise from outward)
#   tiers  stepped base, bottom up: (height, outward offset, face slope); the tiers follow the rock in course-high
#          steps and are broken in places
#   top    parapet | mach (parapet on corbels) | drum (upper drum) | chhatri (domed pavilion) | jharokha | ruin
#   par    parapet height (m); course: string course under it; mer: merlons (drop share, broken share, width,
#          height, spacing) or None for a plain parapet; pslit: loopholes in the parapet every pslit m (None: none)
#   slits  loophole rows (depth below the top, spacing); None: one row, a second on tall towers
#   sec    masonry section 0..1: tone (< 0.25 paler, < 0.6 as is, < 0.8 red-brown, else darker), course size, patches,
#          streaks, cracks; up: (height share, sec) of a rebuilt upper part, set back on a ledge. Older work
#          (sec >= 0.6) has lost a stretch of its parapet on the side toward the pit
TOWER_DEF = dict(k="round", r=9.0, rot=0.0, out=0.35, bend=0.0, dh=2.5, H=None, wall=None, ruin_h=0.6,
                 bat=(0.14, 0.085, 0.32), bulge=0.0, lean=(0.0, 0.0), tiers=(), top="parapet", par=1.75, course=True,
                 mer=(0.14, 0.06, 1.0, 1.0, 1.85), pslit=None, slits=None, sec=0.5, up=None, chh=1.3)
TOWERS = [
    dict(x=-175.0, r=9.2, out=0.4, dh=1.6, bat=(0.12, 0.07, 0.3), tiers=[(2.4, 0.9, 0.2)], sec=0.62),
    dict(x=-126.0, k="poly", n=8, r=10.6, rot=6.0, dh=4.2, bat=(0.15, 0.09, 0.35), top="mach",
         tiers=[(1.5, 1.0, 0.0), (2.0, 0.5, 0.0)], sec=0.18),
    dict(x=-72.0, k="rect", asp=1.25, cr=0.06, r=8.8, rot=-7.0, out=0.5, dh=7.5, bat=(0.10, 0.05, 0.4), par=1.5,
         mer=(0.32, 0.12, 1.0, 1.0, 1.9), tiers=[(3.0, 0.7, 0.0)], sec=0.83, up=(0.7, 0.35)),
    dict(x=-18.0, k="poly", n=7, irr=0.12, r=12.8, rot=9.0, out=0.38, dh=3.2, bat=(0.17, 0.10, 0.42), par=2.3,
         mer=None, pslit=2.3, tiers=[(1.8, 1.1, 0.25), (2.6, 0.6, 0.0)], slits=[(3.4, 2.2), (11.0, 4.0)],
         sec=0.12, up=(0.62, 0.70)),
    dict(x=24.0, k="d", r=8.0, out=0.05, dh=0.7, bat=(0.13, 0.13, 0.5), top="mach", course=False, sec=0.45),
    dict(x=62.0, k="poly", n=8, r=9.0, rot=22.0, out=0.55, dh=6.2, bat=(0.09, 0.05, 0.3), bulge=0.5, top="chhatri",
         tiers=[(2.2, 0.8, 0.0)], sec=0.70, chh=1.6),
    dict(x=81.0, k="rect", asp=0.9, cr=0.1, r=5.4, rot=4.0, out=-0.15, dh=2.3, bat=(0.035, 0.02, 0.5), par=1.3,
         course=False, mer=(0.1, 0.0, 0.8, 0.8, 1.6), slits=[(2.6, 2.4)], sec=0.9),
    dict(x=100.0, r=11.5, out=0.45, top="ruin", ruin_h=0.55, bat=(0.16, 0.1, 0.4), bulge=0.6,
         tiers=[(1.4, 1.3, 0.3)], wall=23.5, sec=0.85),
    dict(x=137.0, k="rect", asp=0.85, cr=0.05, r=7.8, rot=11.0, out=0.6, H=33.0, bat=(0.08, 0.04, 0.5),
         lean=(0.018, 70.0), top="jharokha", par=1.6, tiers=[(2.0, 0.8, 0.0), (1.6, 0.5, 0.0)], wall=24.5, sec=0.12),
    dict(x=181.0, k="poly", n=6, r=9.6, rot=-8.0, H=30.0, bat=(0.13, 0.08, 0.6), lean=(0.022, -110.0), par=1.9,
         top="chhatri", chh=1.45, tiers=[(2.6, 0.9, 0.15)], wall=19.5, sec=0.70),
    dict(x=238.0, k="rect", asp=1.8, cr=0.06, r=12.4, rot=-4.0, out=0.25, H=22.0, bat=(0.15, 0.10, 0.4), par=1.7,
         mer=None, tiers=[(1.2, 0.7, 0.0), (1.2, 0.7, 0.0), (1.2, 0.7, 0.0)], wall=19.0, sec=0.95),
    dict(x=270.0, r=8.6, out=0.5, H=31.5, bat=(0.11, 0.06, 0.3), mer=None, tiers=[(2.0, 1.0, 0.35)], sec=0.45),
]


# ---------------------------------------------------------------------------------------------- small helpers
def smoothstep(a, b, x):
  t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


class VNoise:
  """Seeded 2D value noise (vectorised numpy)."""

  def __init__(self, seed, n=512):
    self.t = np.random.default_rng(seed).uniform(-1.0, 1.0, (n, n))
    self.n = n

  def __call__(self, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xf, yf = np.floor(x), np.floor(y)
    fx, fy = x - xf, y - yf
    xi = xf.astype(np.int64) % self.n
    yi = yf.astype(np.int64) % self.n
    x1, y1 = (xi + 1) % self.n, (yi + 1) % self.n
    u = fx * fx * (3 - 2 * fx)
    v = fy * fy * (3 - 2 * fy)
    t = self.t
    return (t[xi, yi] * (1 - u) + t[x1, yi] * u) * (1 - v) + (t[xi, y1] * (1 - u) + t[x1, y1] * u) * v

  def fbm(self, x, y, octaves=4, gain=0.5, lac=2.03):
    s, a, f, norm = 0.0, 1.0, 1.0, 0.0
    for i in range(octaves):
      s = s + a * self(np.asarray(x) * f + 31.7 * i, np.asarray(y) * f - 17.3 * i)
      norm += a
      a *= gain
      f *= lac
    return s / norm


def arch_pts(w, h, hs, n=7, point=0.35):
  """(x, z) outline of a pointed arch opening, counterclockwise seen from the front (-y)."""
  right = []
  for i in range(n + 1):
    a = (math.pi / 2) * i / n
    right.append(((w / 2) * math.cos(a) ** (1.0 + point), hs + (h - hs) * math.sin(a)))
  return [(-w / 2, 0.0), (w / 2, 0.0)] + right[:-1] + [(0.0, h)] + [(-x, z) for (x, z) in reversed(right[:-1])]


def offset_outline(pts, d):
  """Offset a counterclockwise (x, z) outline outward by d (vertex normals)."""
  P = np.array(pts, float)
  M = len(P)
  out = []
  for i in range(M):
    a, b, c = P[i - 1], P[i], P[(i + 1) % M]
    n1 = np.array([(b - a)[1], -(b - a)[0]])
    n2 = np.array([(c - b)[1], -(c - b)[0]])
    n1 /= np.linalg.norm(n1) + 1e-12
    n2 /= np.linalg.norm(n2) + 1e-12
    nb = n1 + n2
    nb /= np.linalg.norm(nb) + 1e-12
    cosh = max(0.35, float(np.dot(nb, n1)))
    out.append(b + nb * d / cosh)
  return out


def yaw_of(n):
  """Yaw that turns a template's front (-y) to face the horizontal direction n."""
  return math.atan2(n[0], -n[1])


class Geo:
  """Accumulates polygons (each with a material slot) for one mesh object."""

  def __init__(self):
    self.v, self.f, self.m, self.n, self.dt, self.sc = [], [], [], 0, [], []
    self.sec = None       # masonry section (0..1) of the pieces added from now on (None: no section)

  def add(self, verts, faces, mat=0, dtop=None, sec=None):
    """dtop: height of the local wall top (scalar) or per-vertex depth below it (for rain streaks).
    sec: masonry section (scalar or per vertex); None: the current self.sec."""
    verts = np.asarray(verts, float).reshape(-1, 3)
    k = self.n
    self.v.append(verts)
    for fc in faces:
      self.f.append([int(i) + k for i in fc])
      self.m.append(mat)
    self.n += len(verts)
    if dtop is None:
      self.dt.append(np.full(len(verts), np.nan))
    elif np.isscalar(dtop):
      self.dt.append(float(dtop) - verts[:, 2])
    else:
      self.dt.append(np.asarray(dtop, float).reshape(-1))
    s = self.sec if sec is None else sec
    if s is None:
      self.sc.append(np.full(len(verts), np.nan))
    elif np.isscalar(s):
      self.sc.append(np.full(len(verts), float(s)))
    else:
      self.sc.append(np.asarray(s, float).reshape(-1))

  def prism(self, bottom, top, mat=0, cap_top=True, cap_bot=True, dtop=None):
    """Two matching loops (M, 3) -> a closed solid."""
    bottom = np.asarray(bottom, float)
    top = np.asarray(top, float)
    M = len(bottom)
    faces = [[i, (i + 1) % M, M + (i + 1) % M, M + i] for i in range(M)]
    if cap_top:
      faces.append(list(range(M, 2 * M)))
    if cap_bot:
      faces.append(list(range(M - 1, -1, -1)))
    self.add(np.vstack([bottom, top]), faces, mat, dtop)

  def stack(self, loops, mat=0, cap_top=True, cap_bot=True, dtop=None, sec=None):
    """A list of matching loops (K, M, 3) stacked into a closed solid (e.g. a battered tower)."""
    L = np.asarray(loops, float)
    K, M, _ = L.shape
    faces = []
    for k in range(K - 1):
      for i in range(M):
        j = (i + 1) % M
        faces.append([k * M + i, k * M + j, (k + 1) * M + j, (k + 1) * M + i])
    if cap_top:
      faces.append([(K - 1) * M + i for i in range(M)])
    if cap_bot:
      faces.append(list(range(M - 1, -1, -1)))
    self.add(L.reshape(-1, 3), faces, mat, dtop, sec)

  def sweep(self, loops, mat=0, caps=True, closed_path=False, dtop=None, sec=None):
    """Cross-sections (K, M, 3) along a path -> a tube (closed cross-section), capped at the ends."""
    L = np.asarray(loops, float)
    K, M, _ = L.shape
    faces = []
    kk = K if closed_path else K - 1
    for k in range(kk):
      k2 = (k + 1) % K
      for i in range(M):
        j = (i + 1) % M
        faces.append([k * M + i, k * M + j, k2 * M + j, k2 * M + i])
    if caps and not closed_path:
      faces.append(list(range(M - 1, -1, -1)))
      faces.append([(K - 1) * M + i for i in range(M)])
    self.add(L.reshape(-1, 3), faces, mat, dtop, sec)

  def box(self, c, h, yaw=0.0, mat=0, dtop=None):
    cs, sn = math.cos(yaw), math.sin(yaw)
    loop = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
      lx, ly = dx * h[0], dy * h[1]
      loop.append((c[0] + cs * lx - sn * ly, c[1] + sn * lx + cs * ly))
    bot = [(x, y, c[2] - h[2]) for x, y in loop]
    top = [(x, y, c[2] + h[2]) for x, y in loop]
    self.prism(bot, top, mat, dtop=dtop)

  def revolve(self, profile, segs, center=(0.0, 0.0), mat=0, z_off=0.0):
    """Surface of revolution from (r, z) pairs, bottom to top; closed at the top if the last r is 0."""
    loops = []
    for r, z in profile:
      loops.append([(center[0] + r * math.cos(2 * math.pi * i / segs), center[1] + r * math.sin(2 * math.pi * i / segs),
                     z + z_off) for i in range(segs)])
    self.stack(loops, mat, cap_top=True, cap_bot=True)

  def extrude_xz(self, outline, y0, y1, mat=0, ox=0.0, oz=0.0):
    """Counterclockwise (x, z) outline extruded from y0 (front) to y1 (back)."""
    front = [(x + ox, y0, z + oz) for x, z in outline]
    back = [(x + ox, y1, z + oz) for x, z in outline]
    M = len(outline)
    faces = [list(range(M))]                                   # front, seen from -y
    faces.append([M + i for i in range(M - 1, -1, -1)])       # back
    for i in range(M):
      j = (i + 1) % M
      faces.append([j, i, M + i, M + j])
    self.add(front + back, faces, mat)

  def make(self, name, mats, parent=None, smooth_angle=None, recalc=True, collection=None, attr=None):
    if self.n == 0:
      return None
    V = np.vstack(self.v)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], self.f)
    me.polygons.foreach_set("material_index", self.m)
    for key, fn in (attr or {}).items():
      a = me.attributes.new(key, "FLOAT", "POINT")
      a.data.foreach_set("value", np.asarray(fn(V), np.float32))
    for key, arr in (("dtop", self.dt), ("fsec", self.sc)):     # stored as value + 100 (0: not set)
      DT = np.concatenate(arr)
      if np.isfinite(DT).any():
        a = me.attributes.new(key, "FLOAT", "POINT")
        a.data.foreach_set("value", np.where(np.isfinite(DT), DT + 100.0, 0.0).astype(np.float32))
    me.validate()
    if recalc:
      bm = bmesh.new()
      bm.from_mesh(me)
      bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
      bm.to_mesh(me)
      bm.free()
    for mt in mats:
      me.materials.append(mt)
    if smooth_angle is not None:
      me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
      if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(smooth_angle))
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    if parent is not None:
      ob.parent = parent
    return ob


class NT:
  """Tiny node-tree helper for materials."""

  def __init__(self, mat):
    self.nt = mat.node_tree
    self.N, self.L = self.nt.nodes, self.nt.links

  def _in(self, sock, x):
    if isinstance(x, bpy.types.NodeSocket):
      self.L.new(x, sock)
    elif isinstance(x, (tuple, list)):
      v = list(x)
      if sock.type == "RGBA" and len(v) == 3:
        v.append(1.0)
      sock.default_value = v
    else:
      sock.default_value = x

  def node(self, typ, **props):
    n = self.N.new(typ)
    for k, v in props.items():
      setattr(n, k, v)
    return n

  def math(self, op, a, b=0.0, c=0.0, clamp=False):
    n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
    for i, x in enumerate((a, b, c)):
      self._in(n.inputs[i], x)
    return n.outputs[0]

  def vmath(self, op, a, b=(0.0, 0.0, 0.0), scale=None):
    n = self.node("ShaderNodeVectorMath", operation=op)
    self._in(n.inputs[0], a)
    self._in(n.inputs[1], b)
    if scale is not None:
      self._in(n.inputs[3], scale)
    return n.outputs[0] if op not in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs[1]

  def mix(self, fac, a, b, blend="MIX", clamp=True):
    n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_result=clamp)
    self._in(n.inputs[0], fac)
    self._in(n.inputs[6], a)
    self._in(n.inputs[7], b)
    return n.outputs[2]

  def maprange(self, x, a, b, c, d, clamp=True):
    n = self.node("ShaderNodeMapRange", clamp=clamp)
    self._in(n.inputs["Value"], x)
    n.inputs["From Min"].default_value = a
    n.inputs["From Max"].default_value = b
    n.inputs["To Min"].default_value = c
    n.inputs["To Max"].default_value = d
    return n.outputs["Result"]

  def noise(self, vec, scale, detail=4.0, rough=0.55, distortion=0.0, out="Fac", kind=None):
    n = self.node("ShaderNodeTexNoise")
    if kind:
      n.noise_type = kind
    self._in(n.inputs["Vector"], vec)
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    n.inputs["Distortion"].default_value = distortion
    return n.outputs[out]

  def voronoi(self, vec, scale, out="Distance", feature="F1", metric="EUCLIDEAN", rand=1.0):
    n = self.node("ShaderNodeTexVoronoi", feature=feature, distance=metric)
    self._in(n.inputs["Vector"], vec)
    n.inputs["Scale"].default_value = scale
    n.inputs["Randomness"].default_value = rand
    return n.outputs[out]

  def ramp(self, fac, stops, interp="LINEAR"):
    n = self.node("ShaderNodeValToRGB")
    cr = n.color_ramp
    cr.interpolation = interp
    while len(cr.elements) > 1:
      cr.elements.remove(cr.elements[-1])
    for i, (pos, col) in enumerate(stops):
      el = cr.elements[0] if i == 0 else cr.elements.new(pos)
      el.position = pos
      if isinstance(col, (int, float)):
        el.color = (col, col, col, 1.0)
      else:
        el.color = (*col, 1.0) if len(col) == 3 else tuple(col)
    self._in(n.inputs["Fac"], fac)
    return n.outputs["Color"]

  def bw(self, col):
    n = self.node("ShaderNodeRGBToBW")
    self._in(n.inputs[0], col)
    return n.outputs[0]

  def sep(self, vec):
    n = self.node("ShaderNodeSeparateXYZ")
    self._in(n.inputs[0], vec)
    return n.outputs


# ---------------------------------------------------------------------------------------------- the fort
class Fort:

  def __init__(self, ctx):
    self.ctx = ctx
    self.scene = ctx["scene"]
    self.PIT = ctx["PIT"]
    c = dict(DEFAULTS)
    c.update(self.PIT.get("fort", {}))
    self.c = c
    self.rng = np.random.default_rng(int(c["seed"]))
    self.nz = VNoise(int(c["seed"]) + 1)
    self.az = math.radians(self.PIT.get("fort_azimuth", 150.0))
    self.base_z = None
    self.H0, self.rise = float(c["hill"]), float(c["rise"])
    self.plat, self.bank, self.slope_w = float(c["plateau"]), float(c["bank"]), float(c["slope"])
    self.toe = self.plat + self.bank + self.slope_w
    self.tb = float(c["batter"])
    self.col = bpy.data.collections.new(TAG + "set")
    self.scene.collection.children.link(self.col)
    self.g = {k: Geo() for k in ("wall", "palace", "rock_b")}
    self.inst = {}   # template key -> list of (pos, rot, scale)
    self.wall_plants = []
    self.haze_nodes = []
    self.jrng = np.random.default_rng(int(c["seed"]) + 77)    # palace merlon / window variation (separate stream)
    self.wrng = np.random.default_rng(int(c["seed"]) + 314)   # curtain wall dressing (own stream)
    self.mrng = np.random.default_rng(int(c["seed"]) + 57)    # merlons / balconies of the walls and towers
    self._mgap = 0

  # ---------------------------------------------------------------- frame and plan
  def make_root(self):
    c, ctx = self.c, self.ctx
    az, D = self.az, float(c["distance"])
    rx, ry = math.sin(az), -math.cos(az)      # to the right, seen from the pit
    cx = ctx["CX"] + D * math.cos(az) + c["shift"] * rx
    cy = ctx["CY"] + D * math.sin(az) + c["shift"] * ry
    root = bpy.data.objects.new(TAG + "root", None)
    self.col.objects.link(root)
    root.location = (cx, cy, ctx["RIM"])
    self.yaw = az - math.pi / 2 + math.radians(c["yaw"])
    root.rotation_euler = (0.0, 0.0, self.yaw)
    s = float(c["scale"])
    root.scale = (s, s, s)
    self.root = root
    # the pit centre in the fort frame (keep-out zone for the hill)
    dx, dy = ctx["CX"] - cx, ctx["CY"] - cy
    cyw, syw = math.cos(self.yaw), math.sin(self.yaw)
    self.pit = np.array([(cyw * dx + syw * dy) / s, (-syw * dx + cyw * dy) / s])
    self.pit_r = (ctx["R"] + 8.0) / s
    self.loc, self.cyw, self.syw, self.s = np.array([cx, cy]), cyw, syw, s
    # sit on the ground module's terrain if it ran before this module (otherwise the plain at the rim height)
    self.base_z = ctx.get("ground_z") if c.get("follow_ground", True) else None

  def to_world(self, x, y):
    x = np.asarray(x, float) * self.s
    y = np.asarray(y, float) * self.s
    return self.loc[0] + self.cyw * x - self.syw * y, self.loc[1] + self.syw * x + self.cyw * y

  def base(self, x, y):
    """Plain level under the hill (fort frame, relative to the rim)."""
    if self.base_z is None:
      return 0.0
    X, Y = self.to_world(x, y)
    shp = np.shape(X)
    return (np.asarray(self.base_z(np.ravel(X), np.ravel(Y)), float).reshape(shp) - self.ctx["RIM"]) / self.s

  def plan(self):
    """Towers (TOWERS) on the wall line, the curtain walls between them (height, steps with the rock, set-back,
    parapet, merlons, buttresses, slits, masonry sections), then each tower's top, stepped base and profile.
    The line recedes on both sides of the near stretch, more to the right. Every draw comes from a seeded stream."""
    c = self.c
    seed = int(c["seed"])
    wall_h = float(c["wall_h"])
    S0 = np.array(SITES0, float)
    self.WX0, self.WY0 = S0[:, 0], S0[:, 1]
    r0 = np.random.default_rng(seed)            # the wall heights as first laid out (the palace stands on them)
    self.seg_h0 = [wall_h * (0.9 + 0.2 * r0.random()) for _ in range(len(S0) - 1)]
    rv = np.random.default_rng(seed + 919)
    T = []
    for spec in TOWERS:
      t = dict(TOWER_DEF)
      t.update(spec)
      t["x"] = float(t["x"])
      t["y"] = float(np.interp(t["x"], self.WX0, self.WY0)) + float(t["bend"])
      t["r"] = float(t["r"]) * rv.uniform(0.97, 1.03)
      t["ruin"] = t["top"] == "ruin"
      T.append(t)
    self.T = T
    nT = len(T)
    self.WX = np.array([t["x"] for t in T])
    self.WY = np.array([t["y"] for t in T])
    sites = np.stack([self.WX, self.WY], 1)
    for i, t in enumerate(T):
      ns = []                                   # outward bisector of the walls meeting here
      for j in (i - 1, i):
        if 0 <= j < nT - 1:
          d = sites[j + 1] - sites[j]
          d /= np.linalg.norm(d)
          ns.append(np.array([d[1], -d[0]]))
      nb = np.sum(ns, 0)
      t["nb"] = nb / np.linalg.norm(nb)
      t["ctr"] = sites[i] + t["nb"] * float(t["out"]) * t["r"]
      t["shape"] = self.footprint(t, yaw_of(t["nb"]) + math.radians(float(t["rot"])), seed * 7 + i)
      ang = np.arctan2(t["shape"][:, 1], t["shape"][:, 0])
      o = np.argsort(ang)
      t["pol"] = (ang[o], np.hypot(t["shape"][o, 0], t["shape"][o, 1]))
      t["znom"] = float(self.zwall(t["x"]))
    # curtain walls
    wr = np.random.default_rng(seed + 313)
    self.S = []
    for i in range(nT - 1):
      P0, P1 = sites[i], sites[i + 1]
      L = float(np.linalg.norm(P1 - P0))
      tv = (P1 - P0) / L
      S = dict(P0=P0, P1=P1, L=L, t=tv, n=np.array([tv[1], -tv[0]]), ruined=[])
      if PALACE_X[0] <= T[i]["x"] and T[i + 1]["x"] <= PALACE_X[1]:      # under the palace: as laid out
        k0 = int(np.clip(np.searchsorted(self.WX0, 0.5 * (T[i]["x"] + T[i + 1]["x"])) - 1, 0, len(self.seg_h0) - 1))
        S["h"], steps, S["level"] = self.seg_h0[k0], [], False
      else:
        S["h"] = wall_h * wr.uniform(0.76, 1.06)
        if T[i]["wall"] is not None:
          S["h"] = float(T[i]["wall"])
        steps = []
        for _ in range(int(wr.integers(0, 3))):
          a, d = float(wr.uniform(0.25, 0.75) * L), float(wr.choice([-1.0, 1.0]) * wr.uniform(1.3, 3.2))
          if all(abs(a - q[0]) > 6.0 for q in steps):
            steps.append((a, d, 0.3))
        S["level"] = bool(wr.random() < 0.6)
        if S["level"]:          # level runs: the top steps where the rock has risen or fallen a few courses
          ss = np.linspace(0.0, L, 120)
          zz = self.zwall(P0[0] + ss * tv[0])
          zref = zz[0]
          for s_, z_ in zip(ss, zz):
            if 5.0 < s_ < L - 5.0 and abs(z_ - zref) > 2.6 and all(abs(s_ - q[0]) > 3.0 for q in steps):
              steps.append((float(s_), 0.0, 0.3))
              zref = z_
      S["steps"] = sorted(steps)
      S["tb"] = float(c["batter"]) * wr.uniform(0.72, 1.25)
      S["sb"] = (wr.uniform(0.3, 0.6), wr.uniform(0.45, 1.2)) if wr.random() < 0.55 else None
      S["par"] = wr.uniform(1.3, 2.1)
      S["course"] = bool(wr.random() < 0.75)
      S["mer"] = None if wr.random() < 0.15 else (wr.uniform(0.0, 0.3), wr.uniform(0.0, 0.15), wr.uniform(0.85, 1.2),
                                                   wr.uniform(0.85, 1.3), wr.uniform(1.6, 2.25))
      S["butt"] = [0.0, wr.uniform(11.0, 16.0), wr.uniform(17.0, 26.0)][int(wr.integers(0, 3))]
      S["slits"] = [(wr.uniform(2.8, 3.8), wr.uniform(1.2, 2.4))]
      if S["h"] > 19.0 and wr.random() < 0.7:
        S["slits"].append((wr.uniform(9.0, 12.0), wr.uniform(2.2, 3.4)))
      S["sec"] = float(wr.random())
      S["sec2"], S["sec_at"] = S["sec"], L + 1.0
      big = [q[0] for q in S["steps"] if abs(q[1]) > 0.5]
      if big and wr.random() < 0.7:            # rebuilt beyond a step
        S["sec_at"], S["sec2"] = big[0], float(wr.random())
      self.S.append(S)
    # a ruined tower took the walls next to it down: each wall breaks down along a slope over w m and meets the ruin
    # (where the wall line enters the middle of its shell) just below the ruin's broken rim there, so no cut end of
    # the wall stands above the rim (broken, no parapet)
    for i, t in enumerate(T):
      if not t["ruin"]:
        continue
      t["ztop"] = t["znom"] + float(t["ruin_h"]) * wall_h + 0.6
      self.prep_tower(i, t)
      for k, side in ((i - 1, 1), (i, 0)):       # side 1: the ruin is at the wall's far end (P1), 0: at its start
        if not 0 <= k < nT - 1:
          continue
        S = self.S[k]
        w = float(wr.uniform(12.0, 18.0))
        dvec = -S["t"] if side else S["t"]
        site = S["P1"] if side else S["P0"]
        d_sh = self.shell_cut(t, site, dvec)
        dt0 = float(t["ztop"] - t["znom"]) * S["tb"]          # the wall face's set-back near its top
        rims = []
        for dd in (dt0, dt0 + 2.5, dt0 + 5.0):                   # the rim over the wall's thickness at the junction
          ds = self.shell_cut(t, site - S["n"] * dd, dvec)
          if ds > 0.0:
            rims.append(self.rim_at(t, site - S["n"] * dd + ds * dvec))
        z_to = min(rims) - 1.2 if rims else t["ztop"] - 3.0
        s_j = S["L"] - d_sh if side else d_sh                  # where the wall meets the shell (along the wall)
        lo, hi = (s_j - w - 3.0, S["L"]) if side else (0.0, s_j + w + 3.0)
        S["steps"] = [q for q in S["steps"] if not lo <= q[0] <= hi]
        if side:
          S["steps"] = sorted(S["steps"] + [(s_j - w / 2, 0.0, w)])
          j = S["steps"].index((s_j - w / 2, 0.0, w))
          S["steps"][j] = (s_j - w / 2, float(z_to - self.seg_top(k, s_j)), w)
          S["ruined"].append((s_j - w - 0.5, S["L"]))
        else:
          S["h_full"] = S["h"]
          S["steps"] = sorted(S["steps"] + [(s_j + w / 2, 0.0, w)])
          d = float(self.seg_top(k, s_j) - z_to)
          S["h"] -= d
          j = S["steps"].index((s_j + w / 2, 0.0, w))
          S["steps"][j] = (s_j + w / 2, d, w)
          S["ruined"].append((0.0, s_j + w + 0.5))
        S["ruin_end"] = (s_j, side)
    # tower tops over the neighbouring walls, then stepped bases and profiles
    for i, t in enumerate(T):
      if t["ruin"]:
        continue
      adj = []
      if i > 0:
        adj.append(float(self.seg_top(i - 1, self.S[i - 1]["L"])))
      if i < nT - 1:
        adj.append(float(self.seg_top(i, 0.0)))
      if t["H"] is not None:
        t["ztop"] = max(t["znom"] + float(t["H"]), max(adj) + 0.4)
      else:
        t["ztop"] = max(adj) + float(t["dh"])
      self.prep_tower(i, t)
    self.bast_xy = [(t["ctr"][0], t["ctr"][1], t["reach"]) for t in T]

  def footprint(self, t, rot, seed):
    """Unit outline (M, 2) of a tower footprint, counterclockwise, its front (-y) turned by rot."""
    k = t["k"]
    if k == "d":            # half-round in front, straight sides running back into the wall
      bk = float(t.get("back", 0.9))
      a = np.linspace(math.pi, 2 * math.pi, 49)[:-1]
      P = np.vstack([np.stack([np.cos(a), np.sin(a)], 1),
                     np.stack([np.ones(5), np.linspace(0.0, bk, 6)[:-1]], 1),
                     np.stack([np.linspace(1.0, -1.0, 9)[:-1], np.full(8, bk)], 1),
                     np.stack([-np.ones(5), np.linspace(bk, 0.0, 6)[:-1]], 1)])
    elif k == "poly":       # n sides, a face to the front; irr: uneven corners and side lengths
      n, irr = int(t["n"]), float(t.get("irr", 0.0))
      jr = np.random.default_rng(seed)
      a = -math.pi / 2 + math.pi / n + 2 * math.pi * (np.arange(n) + irr * jr.uniform(-0.5, 0.5, n)) / n
      rad = math.cos(math.pi / n) ** -0.5 * (1.0 + irr * jr.uniform(-1.0, 1.0, n))
      V = np.stack([rad * np.cos(a), rad * np.sin(a)], 1)
      P = []
      for j in range(n):
        A_, B_ = V[j], V[(j + 1) % n]
        m = max(3, int(round(np.linalg.norm(B_ - A_) / 0.12)))
        P.append(A_[None, :] + np.linspace(0.0, 1.0, m, endpoint=False)[:, None] * (B_ - A_)[None, :])
      P = np.vstack(P)
    elif k == "rect":       # rounded rectangle; small cr: a square tower with worn corners
      asp, cr = float(t.get("asp", 1.0)), float(t.get("cr", 0.06))
      hx, hy = 0.93 * math.sqrt(asp), 0.93 / math.sqrt(asp)
      rc = max(cr * min(hx, hy), 0.02)
      nc = 2 if cr < 0.1 else 5
      corners = [[((hx - rc) * sx + rc * math.cos(a0 + 0.5 * math.pi * j / nc),
                   (hy - rc) * sy + rc * math.sin(a0 + 0.5 * math.pi * j / nc)) for j in range(nc + 1)]
                 for sx, sy, a0 in ((1, -1, -0.5 * math.pi), (1, 1, 0.0), (-1, 1, 0.5 * math.pi), (-1, -1, math.pi))]
      P = []
      for j in range(4):
        P += corners[j]
        A_, B_ = np.array(corners[j][-1]), np.array(corners[(j + 1) % 4][0])
        m = max(2, int(round(np.linalg.norm(B_ - A_) / 0.12)))
        P += [tuple(A_ + (B_ - A_) * u) for u in np.linspace(0.0, 1.0, m + 1)[1:-1]]
      P = np.array(P, float)
    else:
      a = np.linspace(0.0, 2 * math.pi, 96, endpoint=False)
      P = np.stack([np.cos(a), np.sin(a)], 1)
    if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) < 0:
      P = P[::-1].copy()
    cr_, sr_ = math.cos(rot), math.sin(rot)
    return np.stack([cr_ * P[:, 0] - sr_ * P[:, 1], sr_ * P[:, 0] + cr_ * P[:, 1]], 1)

  def prep_tower(self, i, t):
    """Stepped base following the rock (tier tops per outline vertex), body profile, lean, set-back ledges."""
    rb = np.random.default_rng(int(self.c["seed"]) * 31 + i)
    shape, r, znom, ztop = t["shape"], t["r"], t["znom"], t["ztop"]
    tiers = [tuple(float(v) for v in q) for q in t["tiers"]]
    t["tiers"] = tiers
    otot = sum(q[1] for q in tiers)
    t["reach"] = r * float(np.max(np.hypot(shape[:, 0], shape[:, 1]))) + otot
    seg = np.linalg.norm(np.roll(shape, -1, 0) - shape, axis=1)
    t["arc"] = np.concatenate([[0.0], np.cumsum(seg)[:-1]]) * r
    cumf = t["arc"] / (seg.sum() * r)
    ring_xy = t["ctr"][None, :] + shape * (r + otot + 0.6)
    zg = self.terrain(ring_xy[:, 0], ring_xy[:, 1])
    t["zbot"] = min(float(zg.min()) - 4.0, znom - 3.0)
    zsm = np.convolve(np.concatenate([zg[-2:], zg, zg[:2]]), np.ones(5) / 5.0, mode="valid")
    zl = np.clip(zsm, znom - 6.0, znom + 1.2)
    zq = znom + 1.1 * np.round((zl - znom) / 1.1)          # the rock under the base, in course-high steps
    tz, tbrk = [], []
    zprev = zq
    for h, o, sl in tiers:
      nsec = max(4, int(seg.sum() * r / 9.0))              # sectors of ~9 m: some lower, some ledges worn away
      sid = np.floor((cumf * nsec + rb.uniform(0.0, 1.0)) % nsec).astype(int) % nsec
      kz = rb.choice([0.0, 0.0, 0.0, -0.55, -1.1, 0.55], nsec)[sid]
      ko = rb.choice([1.0, 1.0, 1.0, 1.0, 0.5, 0.12], nsec)[sid]
      zj = np.maximum(zprev + h + kz, zprev + 0.35)
      tz.append(zj)
      tbrk.append(ko)
      zprev = zj
    t["tz"], t["tbrk"] = tz, tbrk
    t["zp"] = float(tz[-1].max()) + 0.3 if tiers else float(zq.max())
    t["zk"] = t["zp"] + float(t["bat"][2]) * (ztop - t["zp"])
    kr = float(self.c["rough"])
    t["sbk"] = []
    if kr > 0:
      for _ in range(int(rb.integers(0, 3))):
        t["sbk"].append((t["zp"] + rb.uniform(0.15, 0.75) * max(ztop - 4.0 - t["zp"], 1.0),
                         rb.uniform(0.25, 0.6) * kr * min(r / 10.0, 1.0)))
    if t["up"]:       # the rebuilt upper part stands set back on a ledge
      t["sbk"].append((t["zp"] + float(t["up"][0]) * (ztop - t["zp"]), 0.6))
    t["ph"] = rb.uniform(0.0, 2 * math.pi, 2)
    la, ld = t["lean"]
    a = math.atan2(t["nb"][1], t["nb"][0]) + math.radians(float(ld))
    t["lean_v"] = float(la) * np.array([math.cos(a), math.sin(a)])
    if t["ruin"]:     # broken top: fallen furthest on the side toward the pit, one fragment still standing on a flank;
      to_pit = self.pit - t["ctr"]       # the edge is broken block by block (course-high notches)
      phi = np.arctan2(shape[:, 1], shape[:, 0]) - math.atan2(to_pit[1], to_pit[0])
      side = float(rb.choice([-1.0, 1.0]))
      dphi = np.abs(np.arctan2(np.sin(phi - side * 1.75), np.cos(phi - side * 1.75)))
      blk = (t["arc"] / 1.3).astype(int)
      t["jag"] = (-2.0 - 2.4 * np.cos(phi) - 0.55 * rb.integers(0, 4, int(blk.max()) + 1)[blk]
                  + 4.2 * np.clip(1.0 - dphi / 0.3, 0.0, 1.0) ** 0.3
                  + 0.75 * self.nz(t["arc"] * 0.9 + 17.0 * i, 3.3) + rb.uniform(-0.2, 0.2, len(shape)))
      t["shell"] = min(2.4, 0.3 * r)
    t["rt"] = float(self.trad(t, ztop))

  def trad(self, t, z):
    """Body radius of tower t at height z: batter (eases above the knee), bulge, set-back ledges."""
    z = np.asarray(z, float)
    b_lo, b_hi, _ = t["bat"]
    zp, zk = t["zp"], t["zk"]
    r = t["r"] - b_lo * (np.minimum(z, zk) - zp) - b_hi * np.maximum(z - zk, 0.0)
    tt = np.clip((z - zp) / max(t["ztop"] - zp, 1.0), 0.0, 1.0)
    r = r + float(t["bulge"]) * np.sin(np.pi * tt) ** 1.5
    for z0, d in t["sbk"]:
      r = r - d * np.clip((z - z0) / 0.2, 0.0, 1.0)
    return r

  def tcen(self, t, z):
    """Centre of tower t at height z (it leans above the base)."""
    return t["ctr"] + t["lean_v"] * max(float(z) - t["zp"], 0.0)

  def extent(self, t, a):
    """Outline radius of tower t's unit footprint in direction a (rad)."""
    A, R = t["pol"]
    return float(np.interp(math.atan2(math.sin(a), math.cos(a)), A, R, period=2 * math.pi))

  def shell_cut(self, t, site, d):
    """Distance from a ruined tower's site along the wall direction d to the middle of its shell wall."""
    rad = t["rt"] - 0.5 * t["shell"]
    for s in np.arange(0.0, 3.0 * t["r"], 0.25):
      p = site + s * d
      dx, dy = p[0] - t["ctr"][0], p[1] - t["ctr"][1]
      if math.hypot(dx, dy) > self.extent(t, math.atan2(dy, dx)) * rad:
        return float(s)
    return 0.0

  def rim_at(self, t, p):
    """Height (z) of a ruined tower's broken top in the direction of the point p (fort frame) from its centre."""
    a = math.atan2(p[1] - t["ctr"][1], p[0] - t["ctr"][0])
    ang = np.arctan2(t["shape"][:, 1], t["shape"][:, 0])
    o = np.argsort(ang)
    return float(t["ztop"] + np.interp(a, ang[o], t["jag"][o], period=2 * math.pi))

  def in_tower(self, x, y, z, margin=0.4):
    """True if (x, y) at height z is inside a tower (outline at that height, or at its top if above it)."""
    for t in self.T:
      zz = min(max(float(z), t["zbot"]), t["ztop"])
      c_ = self.tcen(t, zz)
      dx, dy = x - c_[0], y - c_[1]
      d = math.hypot(dx, dy)
      if d > t["reach"] + margin + 3.0:
        continue
      if d < self.extent(t, math.atan2(dy, dx)) * float(self.trad(t, zz)) + margin:
        return True
    return False

  def yw(self, x):
    return np.interp(x, self.WX, self.WY)

  def zwall(self, x):
    """Smooth ground level along the wall line (no noise)."""
    return self.H0 + self.rise * np.maximum(self.yw(x), 0.0) + 1.5 * self.nz.fbm(np.asarray(x) * 0.012 + 5.0, 0.5, 2)

  def wall_top0(self, x):
    """Top of the curtain walls at x as first laid out (the palace blocks stand on these heights)."""
    x = float(x)
    k = int(np.clip(np.searchsorted(self.WX0, x) - 1, 0, len(self.seg_h0) - 1))
    return float(self.zwall(x)) + self.seg_h0[k]

  def seg_top(self, i, s):
    """Top (z) of curtain wall i at s m along it: its height plus steps (s, dh, ramp width: 0.3 m risers, or a
    slope where it broke down); a level wall keeps the ground level of each run's start, so its top steps with the
    rock instead of sloping."""
    S = self.S[i]
    s = np.asarray(s, float)
    h = S["h"] + sum(d * np.clip((s - sj + 0.5 * w) / w, 0.0, 1.0) for sj, d, w in S["steps"])
    if S["level"]:
      edges = [0.0] + [q[0] for q in S["steps"]]
      wid = [0.3] + [q[2] for q in S["steps"]]
      ze = [float(self.zwall(S["P0"][0] + e * S["t"][0])) for e in edges]
      zn = ze[0] + sum((ze[j] - ze[j - 1]) * np.clip((s - edges[j] + 0.5 * wid[j]) / wid[j], 0.0, 1.0)
                       for j in range(1, len(edges)))
    else:
      zn = self.zwall(S["P0"][0] + s * S["t"][0])
    return zn + h + 0.0 * s

  def bank_lines(self, x):
    """Offsets (y - wall line) of the shelf edge, the foot of the bank and the hill foot at x."""
    nz = self.nz
    d_top = -self.plat * (1.0 + 0.15 * nz.fbm(np.asarray(x) * 0.02, 3.1, 2))
    d_bot = d_top - self.bank * (1.0 + 0.35 * nz.fbm(np.asarray(x) * 0.025, 9.4, 3))
    d_toe = d_bot - self.slope_w * (1.0 + 0.2 * nz.fbm(np.asarray(x) * 0.015, 7.7, 3))
    return d_top, d_bot, d_toe

  def terrain(self, x, y):
    """Ground height of the fort hill (fort frame). In front of the wall line: a rock shelf the bastions stand
    on, a steep ledged bank below it, then a gentle slope down to the plain; behind it rises slowly."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    nz = self.nz
    yw = self.yw(x)
    zw = self.zwall(x)
    d = y - yw
    d_top, d_bot, d_toe = self.bank_lines(x)
    bk = d_top - d_bot
    low = 0.4 * zw
    a = np.clip((d - d_toe) / (d_bot - d_toe), 0.0, 1.0)
    b = smoothstep(0.0, 1.0, np.clip((d - d_bot) / bk, 0.0, 1.0))
    b = b * b * (3.0 - 2.0 * b)
    z = low * a ** 1.6 + (zw - low) * b
    # ledges on the bank (sandstone strata), rough rock on bank and shelf, softer swells on the slope
    step = 2.6
    zt = z / step
    terr = step * (np.floor(zt) + smoothstep(0.35, 0.75, zt - np.floor(zt)))
    bankw = np.clip((d - d_bot) / bk, 0.0, 1.0) * np.clip((d_top + 1.0 - d) / 3.0, 0.0, 1.0)
    z = z + 0.45 * bankw * (terr - z)
    rock = np.clip((d - d_bot + 2.0) / 4.0, 0.0, 1.0)
    ridged = 1.0 - np.abs(nz.fbm(x * 0.09 + 3.0, y * 0.09 - 8.0, 4))
    z = z + rock * (1.1 * ridged - 0.6) + (1.0 - rock) * (0.3 + 1.0 * a) * nz.fbm(x * 0.045, y * 0.045, 4)
    z = z + 0.8 * a * (1.0 - rock) * nz.fbm(x * 0.17 + 40.0, d * 0.035 + 50.0, 3)       # gullies down the slope
    z = z + 0.18 * nz.fbm(x * 0.7 + 9.0, y * 0.7, 2)
    z = z + np.where(d > 0.0, np.minimum(d * 0.15, 10.0), 0.0)
    foot = smoothstep(0.0, 5.0, d - d_toe)
    z = z * foot - 0.8 * (1.0 - foot)
    # never near the pit
    dp = np.hypot(x - self.pit[0], y - self.pit[1])
    z = np.where(dp < self.pit_r + 6.0, np.minimum(z, -0.8), z)
    return z + self.base(x, y)

  # ---------------------------------------------------------------- instancing helpers
  def put(self, key, p, rot=(0.0, 0.0, 0.0), scl=1.0, rng=None, drop=None, broken=0.0):
    """Queue an instance of template `key`. Merlons: share `drop` missing (default merlon_drop, some in runs),
    share `broken` stumps; rng: the random stream (default: the palace's)."""
    if isinstance(scl, (int, float)):
      scl = (scl, scl, scl)
    c = self.c
    r = self.jrng if rng is None else rng
    drop = c["merlon_drop"] if drop is None else drop
    if key == "merlon" and (drop > 0 or c["merlon_jitter"] > 0 or broken > 0):
      if self._mgap > 0:                       # inside a run of fallen merlons
        self._mgap -= 1
        return
      if r.random() < drop:
        if r.random() < 0.3:
          self._mgap = int(r.integers(1, 4))
        return
      j = float(c["merlon_jitter"])
      scl = (scl[0] * r.uniform(1 - j, 1 + 0.6 * j), scl[1] * r.uniform(1 - 0.5 * j, 1 + 0.5 * j),
             scl[2] * r.uniform(1 - 1.3 * j, 1 + 0.4 * j))
      rot = (rot[0] + r.normal(0, 0.35 * j), rot[1] + r.normal(0, 0.25 * j), rot[2] + r.normal(0, 0.3 * j))
      if broken > 0 and r.random() < broken:     # a broken stump
        scl = (scl[0] * r.uniform(0.7, 1.0), scl[1], scl[2] * r.uniform(0.28, 0.6))
        rot = (rot[0] + r.normal(0, 0.12), rot[1] + r.normal(0, 0.12), rot[2])
    elif key in ("window", "jharokha") and (c["window_jitter"] > 0 or c["window_drop"] > 0):
      if key == "window" and r.random() < c["window_drop"]:
        return
      j = float(c["window_jitter"])
      scl = (scl[0] * r.uniform(1 - j, 1 + j), scl[1], scl[2] * r.uniform(1 - j, 1 + 0.6 * j))
    self.inst.setdefault(key, []).append((tuple(p), tuple(rot), tuple(scl)))

  def inst_group(self):
    ng = bpy.data.node_groups.get(TAG + "instance")
    if ng is not None:
      return ng
    ng = bpy.data.node_groups.new(TAG + "instance", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Object", in_out="INPUT", socket_type="NodeSocketObject")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    oi = N.new("GeometryNodeObjectInfo")
    oi.transform_space = "ORIGINAL"
    oi.inputs["As Instance"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    ra = N.new("GeometryNodeInputNamedAttribute")
    ra.data_type = "FLOAT_VECTOR"
    ra.inputs["Name"].default_value = "rot"
    sa = N.new("GeometryNodeInputNamedAttribute")
    sa.data_type = "FLOAT_VECTOR"
    sa.inputs["Name"].default_value = "scl"
    L.new(gi.outputs[0], iop.inputs["Points"])
    L.new(gi.outputs[1], oi.inputs["Object"])
    L.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    L.new(ra.outputs["Attribute"], iop.inputs["Rotation"])
    L.new(sa.outputs["Attribute"], iop.inputs["Scale"])
    L.new(iop.outputs["Instances"], go.inputs[0])
    return ng

  def instancer(self, key, template):
    items = self.inst.get(key, [])
    if not items:
      return None
    P = np.array([i[0] for i in items], np.float32)
    R = np.array([i[1] for i in items], np.float32)
    S = np.array([i[2] for i in items], np.float32)
    me = bpy.data.meshes.new(TAG + key + "_pts")
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.ravel())
    a = me.attributes.new("rot", "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", R.ravel())
    a = me.attributes.new("scl", "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", S.ravel())
    ob = bpy.data.objects.new(TAG + key + "_inst", me)
    self.col.objects.link(ob)
    ob.parent = self.root
    ng = self.inst_group()
    mod = ob.modifiers.new("instance", "NODES")
    mod.node_group = ng
    sid = next(s.identifier for s in ng.interface.items_tree if getattr(s, "in_out", "") == "INPUT"
               and s.socket_type == "NodeSocketObject")
    mod[sid] = template
    return ob

  # ---------------------------------------------------------------- materials
  def haze(self, mat):
    """Aerial perspective for camera and glossy rays: surface * T + horizon sky * (1 - T). The haze colour is the
    world's Nishita sky seen just above the horizon in the view azimuth (copied and driven in post()), or a fixed
    colour if haze_color is set or the world has no sky texture."""
    c = self.c
    if c["haze_dist"] <= 0:
      return
    t = NT(mat)
    out = t.N["Material Output"]
    src = out.inputs["Surface"].links[0].from_socket
    cam = t.node("ShaderNodeCameraData")
    lp = t.node("ShaderNodeLightPath")
    e = t.math("EXPONENT", t.math("DIVIDE", cam.outputs["View Distance"], -float(c["haze_dist"])))
    f = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, e),
               t.math("MAXIMUM", lp.outputs["Is Camera Ray"], lp.outputs["Is Glossy Ray"]))
    em = t.node("ShaderNodeEmission")
    em.inputs["Strength"].default_value = float(c["haze_strength"])
    if c.get("haze_color") is not None:
      em.inputs["Color"].default_value = (*c["haze_color"], 1.0)
    else:
      geo = t.node("ShaderNodeNewGeometry")
      sp = t.sep(t.vmath("SCALE", geo.outputs["Incoming"], scale=-1.0))
      cmb = t.node("ShaderNodeCombineXYZ")
      t.L.new(sp[0], cmb.inputs[0])
      t.L.new(sp[1], cmb.inputs[1])
      cmb.inputs[2].default_value = float(c["haze_horizon_z"])
      sky = t.node("ShaderNodeTexSky", sky_type="NISHITA", sun_disc=False)
      t.L.new(t.vmath("NORMALIZE", cmb.outputs[0]), sky.inputs["Vector"])
      t.L.new(sky.outputs["Color"], em.inputs["Color"])
      em.inputs["Strength"].default_value = float(self.PIT.get("sky_strength", 0.22)) * float(c["haze_strength"])
      self.haze_nodes.append((sky, em))
    ms = t.node("ShaderNodeMixShader")
    t.L.new(f, ms.inputs[0])
    t.L.new(src, ms.inputs[1])
    t.L.new(em.outputs[0], ms.inputs[2])
    t.L.new(ms.outputs[0], out.inputs["Surface"])

  def haze_follow_world(self):
    """Copy the world's sky settings into the haze sky nodes; drivers keep per-shot suns in step."""
    world = self.scene.world
    wsky = wbg = None
    if world is not None and world.use_nodes:
      for nd in world.node_tree.nodes:
        if nd.bl_idname == "ShaderNodeTexSky" and wsky is None:
          wsky = nd
        if nd.bl_idname == "ShaderNodeBackground" and wbg is None:
          wbg = nd

    def drive(owner, prop, path):
      drv = owner.driver_add(prop).driver
      drv.type = "AVERAGE"
      var = drv.variables.new()
      var.type = "SINGLE_PROP"
      var.targets[0].id_type = "WORLD"
      var.targets[0].id = world
      var.targets[0].data_path = path
    k = float(self.c["haze_strength"])
    for sky, em in self.haze_nodes:
      if wsky is None or wsky.sky_type != "NISHITA":
        for l_ in list(em.inputs["Color"].links):
          em.id_data.links.remove(l_)
        em.inputs["Color"].default_value = (0.60, 0.66, 0.74, 1.0)
        em.inputs["Strength"].default_value = k
        continue
      for prop in ("sun_elevation", "sun_rotation", "altitude", "air_density", "dust_density", "ozone_density"):
        setattr(sky, prop, getattr(wsky, prop))
      sky.sun_disc = False
      for prop in ("sun_elevation", "sun_rotation"):
        drive(sky, prop, 'node_tree.nodes["%s"].%s' % (wsky.name, prop))
      if wbg is not None:
        em.inputs["Strength"].default_value = wbg.inputs["Strength"].default_value * k
        if k == 1.0:
          drive(em.inputs["Strength"], "default_value", 'node_tree.nodes["%s"].inputs[1].default_value' % wbg.name)
    if self.c["haze_dist"] <= 0:
      print("[fort] haze off")
    elif not self.haze_nodes:
      print("[fort] haze: fixed colour %s" % (tuple(self.c["haze_color"]),))
    else:
      print("[fort] haze follows the world sky: %s" % ("yes (%d materials)" % len(self.haze_nodes)
                                                      if wsky is not None and wsky.sky_type == "NISHITA" else
                                                      "no Nishita sky, fixed colour"))

  def texco(self, t):
    tc = t.node("ShaderNodeTexCoord", object=self.root)
    return tc.outputs["Object"]

  def attr_input(self, t, name, missing=999.0):
    """A vertex attribute stored as value + 100 ('hag': height above the hill, 'dtop': depth below the local wall
    top); geometry without it (instances, other meshes) reads as `missing`."""
    at = t.node("ShaderNodeAttribute", attribute_name=name)
    fac = at.outputs["Fac"]
    present = t.math("GREATER_THAN", fac, 50.0)
    return t.math("ADD", t.math("MULTIPLY", t.math("SUBTRACT", fac, 100.0), present),
                  t.math("MULTIPLY", t.math("SUBTRACT", 1.0, present), missing))

  def mat_stone(self, name, base, alt, alt2, patch=0.22, streak=0.5, course=(9.0, 9.0), bump=0.35, rough=0.88,
                dirt=0.8, block=(1.1, 1.1, 0.56)):
    """Sandstone ashlar: coursed blocks with per-block tone, stepped patches of other stone, mottling,
    rain streaks, dirt at the foot, dark crevices."""
    m = bpy.data.materials.new(TAG + name)
    m.use_nodes = True
    t = NT(m)
    bsdf = t.N["Principled BSDF"]
    P = self.texco(t)
    v = float(self.c["value"])
    # masonry sections (vertex attribute 'fsec', 0..1 per tower, wall stretch or rebuilt part): course height and
    # block length, tone, share of patches, streaks and cracks differ; without it (palace, instances) nothing changes
    sa = t.node("ShaderNodeAttribute", attribute_name="fsec")
    pres = t.math("GREATER_THAN", sa.outputs["Fac"], 50.0)
    sv = t.math("SUBTRACT", sa.outputs["Fac"], 100.0)
    ks = t.math("MULTIPLY", pres, float(self.c.get("sections", 1.0)))

    def hsh(k, o, lo, hi):
      """lo..hi drawn from the section value (decorrelated by k, o); 0 off the sections."""
      u = t.math("FRACT", t.math("MULTIPLY", t.math("ADD", sv, o), k))
      return t.math("MULTIPLY", ks, t.maprange(u, 0.0, 1.0, lo, hi))
    cxy = t.math("ADD", 1.0, hsh(7.31, 0.13, -0.3, 0.3))        # block length x 0.7..1.3
    cz = t.math("ADD", 1.0, hsh(13.7, 0.41, -0.32, 0.32))       # course height x 0.68..1.32
    csc = t.node("ShaderNodeCombineXYZ")
    t.L.new(cxy, csc.inputs[0])
    t.L.new(cxy, csc.inputs[1])
    t.L.new(cz, csc.inputs[2])
    P2 = t.vmath("ADD", t.vmath("MULTIPLY", P, csc.outputs[0]),
                 t.vmath("SCALE", (37.1, 23.3, 11.7), scale=t.math("MULTIPLY", sv, pres)))
    # coursed ashlar (image, box projection in the fort frame)
    mp = t.node("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0 / course[0], 1.0 / course[0], 1.0 / course[1])
    t.L.new(P2, mp.inputs["Vector"])
    im = t.node("ShaderNodeTexImage", image=self.img, projection="BOX", projection_blend=0.3, interpolation="Cubic")
    t.L.new(mp.outputs["Vector"], im.inputs["Vector"])
    ash_v = t.bw(im.outputs["Color"])
    kc = float(self.c.get("contrast", 1.0))
    ash = t.maprange(ash_v, 0.05, 0.6, 0.87 - 0.25 * kc, 0.87 + 0.25 * kc)
    # block-snapped coordinates: patches end on block joints, each block gets its own tone
    Pq = t.vmath("SNAP", P2, block)
    wn = t.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    t.L.new(Pq, wn.inputs["Vector"])
    jit = t.maprange(wn.outputs["Value"], 0.0, 1.0, 0.99 - 0.09 * kc, 0.99 + 0.09 * kc)
    dn = t.noise(Pq, 0.05, detail=2.0, out="Color")
    Pd = t.vmath("ADD", Pq, t.vmath("SCALE", t.vmath("SUBTRACT", dn, (0.5, 0.5, 0.5)), scale=8.0))
    Pd = t.vmath("MULTIPLY", Pd, (1.0, 1.0, 1.7))
    cell = t.bw(t.voronoi(Pd, 0.07, out="Color", metric="CHEBYCHEV"))
    cell = t.math("ADD", cell, hsh(3.91, 0.29, -0.13, 0.13))        # more or fewer repair patches by section
    pm = t.bw(t.ramp(cell, [(0.0, 1.0), (patch, 1.0), (patch + 0.004, 0.0)]))
    tone = t.maprange(t.noise(Pq, 0.045, detail=3.0), 0.32, 0.68, 0.0, 0.75)
    col = t.mix(tone, base, alt2)
    col = t.mix(t.math("MULTIPLY", pm, 0.62), col, alt)
    # mottling, and broad lighter / darker zones (weathering, different quarries)
    mot = t.maprange(t.noise(P, 0.35, detail=5.0), 0.3, 0.7, 0.99 - 0.11 * kc, 0.99 + 0.11 * kc)
    zone = t.maprange(t.noise(P, 0.022, detail=2.0), 0.35, 0.65, 0.97 - 0.17 * kc, 0.97 + 0.17 * kc)
    mot = t.math("MULTIPLY", mot, zone)
    col = t.mix(t.maprange(t.noise(P, 0.03, detail=2.0, distortion=0.5), 0.52, 0.66, 0.0, min(0.45 * kc, 0.8)), col, alt)
    # section tone: pale cream, as is, red-brown or darker weathered stone (x 1.12 after the ramp, so the common tone
    # is 1). Like the reference: the red-brown stretches are about a third darker and less yellow than the pale ones
    pale, same, red, dark = (1.08, 1.06, 0.98), (0.893, 0.893, 0.893), (0.60, 0.50, 0.54), (0.58, 0.56, 0.58)
    tint = t.ramp(sv, [(0.0, pale), (0.23, pale), (0.27, same), (0.58, same), (0.62, red), (0.78, red), (0.82, dark),
                       (1.0, dark)])
    col = t.mix(ks, col, t.vmath("SCALE", tint, scale=1.12), blend="MULTIPLY")
    # rain streaks: stretched vertical noise at two widths, strongest in the metres below wall tops
    s1 = t.noise(t.vmath("MULTIPLY", P, (0.7, 0.7, 0.03)), 1.0, detail=2.0)
    s2 = t.noise(t.vmath("MULTIPLY", P, (2.2, 2.2, 0.06)), 1.0, detail=2.0)
    sk = float(self.c.get("streak_k", 1.0))
    st = t.maprange(t.math("ADD", t.math("MULTIPLY", s1, 0.65), t.math("MULTIPLY", s2, 0.35)), 0.46, 0.62, 1.0,
                    max(0.22, 0.42 - 0.16 * (sk - 1.0)))
    near_top = t.maprange(self.attr_input(t, "dtop"), 0.5, 18.0 + 8.0 * (sk - 1.0), min(float(streak) * sk, 1.0), 0.0)
    smask = t.math("ADD", t.maprange(t.noise(P, 0.05, detail=2.0), 0.4, 0.6, 0.0, 0.45 * float(streak) * sk), near_top)
    smask = t.math("MULTIPLY", smask, t.math("ADD", 1.0, hsh(2.77, 0.61, -0.45, 0.6)))   # weathered by section
    smask = t.math("MINIMUM", smask, 1.0)
    stf = t.math("ADD", 1.0, t.math("MULTIPLY", t.math("SUBTRACT", st, 1.0), smask))
    # dirt and splash at the foot
    hag = self.attr_input(t, "hag")
    dirt_f = t.maprange(hag, 0.0, 4.5, 1.0 - 0.45 * dirt, 1.0)
    f = t.math("MULTIPLY", t.math("MULTIPLY", ash, jit), t.math("MULTIPLY", mot, stf))
    f = t.math("MULTIPLY", f, dirt_f)
    kcr = float(self.c.get("cracks", 1.0))
    if kcr > 0:     # cracks: thin wandering, mostly vertical lines in some sections
      crn = t.noise(t.vmath("MULTIPLY", P2, (0.21, 0.21, 0.06)), 1.0, detail=3.0, rough=0.6, distortion=0.35)
      crk = t.maprange(t.math("ABSOLUTE", t.math("SUBTRACT", crn, 0.5)), 0.01, 0.032, 1.0, 0.0)
      cm = t.math("MULTIPLY", t.maprange(t.noise(P, 0.04, detail=2.0), 0.5, 0.6, 0.0, 1.0),
                  hsh(9.13, 0.53, -1.2, 1.0), clamp=True)
      f = t.math("MULTIPLY", f, t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("MULTIPLY", crk, cm), 0.6 * kcr)))
    if self.c["ao"]:
      ao = t.node("ShaderNodeAmbientOcclusion", samples=8, only_local=True)
      ao.inputs["Distance"].default_value = 1.6
      f = t.math("MULTIPLY", f, t.maprange(ao.outputs["AO"], 0.0, 1.0, 0.5, 1.0))
    f = t.math("MULTIPLY", f, v)
    cfin = t.vmath("SCALE", col, scale=f)
    t.L.new(cfin, bsdf.inputs["Base Color"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    t.L.new(t.maprange(t.noise(P, 0.5, detail=3.0), 0.3, 0.7, rough - 0.06, rough + 0.06), bsdf.inputs["Roughness"])
    hb = t.math("ADD", t.math("MULTIPLY", ash_v, 0.7), t.math("MULTIPLY", t.noise(P, 4.0, detail=6.0), 0.3))
    bp = t.node("ShaderNodeBump")
    bp.inputs["Strength"].default_value = min(1.0, bump * float(self.c.get("stone_bump", 1.0)))
    bp.inputs["Distance"].default_value = 0.06
    t.L.new(hb, bp.inputs["Height"])
    t.L.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    self.haze(m)
    return m

  def mat_rock(self, name, grass=True):
    """Weathered sandstone bedrock (warped strata, lichen spots); dry grass and soil on the flatter parts."""
    m = bpy.data.materials.new(TAG + name)
    m.use_nodes = True
    t = NT(m)
    bsdf = t.N["Principled BSDF"]
    P = self.texco(t)
    v = float(self.c["rock_value"])
    warp = t.noise(P, 0.07, detail=3.0)
    zz = t.math("ADD", t.sep(P)[2], t.math("MULTIPLY", warp, 3.0))
    band = t.noise(t.vmath("MULTIPLY", P, (0.05, 0.05, 1.2)), 1.0, detail=4.0)
    strata = t.math("ADD", t.math("MULTIPLY", t.math("SINE", t.math("MULTIPLY", zz, 2.4)), 0.2), band)
    rock = t.ramp(strata, [(0.2, (0.17, 0.095, 0.055)), (0.45, (0.33, 0.195, 0.10)), (0.65, (0.45, 0.30, 0.15)),
                           (0.9, (0.28, 0.165, 0.09))])
    grey = t.maprange(t.noise(P, 0.03, detail=2.0), 0.4, 0.7, 0.0, 0.55)
    rock = t.mix(grey, rock, (0.30, 0.26, 0.22))
    mot = t.maprange(t.noise(P, 0.6, detail=6.0), 0.3, 0.7, 0.72, 1.15)
    spots = t.maprange(t.noise(P, 3.0, detail=2.0), 0.58, 0.7, 1.0, 0.62)
    rock = t.vmath("SCALE", rock, scale=t.math("MULTIPLY", mot, spots))
    col = rock
    if grass:
      geo = t.node("ShaderNodeNewGeometry")
      nzs = t.sep(geo.outputs["Normal"])[2]
      patchy = t.maprange(t.noise(P, 0.12, detail=4.0), 0.3, 0.52, 0.0, 1.0)
      gm = t.math("MULTIPLY", t.maprange(nzs, 0.72, 0.88, 0.0, 1.0), patchy)
      gcol = t.ramp(t.noise(P, 0.9, detail=5.0), [(0.3, (0.21, 0.14, 0.065)), (0.5, (0.44, 0.31, 0.12)),
                                                  (0.72, (0.57, 0.42, 0.17))])
      tuft = t.maprange(t.voronoi(P, 2.3, out="Distance"), 0.05, 0.55, 1.15, 0.5)
      gcol = t.vmath("SCALE", gcol, scale=t.math("MULTIPLY", tuft,
                                                 t.maprange(t.noise(P, 6.0, detail=3.0), 0.3, 0.7, 0.75, 1.1)))
      soil = t.maprange(t.noise(P, 0.07, detail=3.0), 0.45, 0.65, 0.0, 0.7)
      gcol = t.mix(soil, gcol, (0.24, 0.15, 0.07))
      col = t.mix(gm, rock, gcol)
    col = t.vmath("SCALE", col, scale=v)
    t.L.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.93
    bsdf.inputs["Specular IOR Level"].default_value = 0.25     # dry rock and soil: little sheen at grazing angles
    hb = t.math("ADD", t.math("MULTIPLY", t.noise(P, 0.9, detail=8.0), 0.7), t.math("MULTIPLY", band, 0.3))
    bp = t.node("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.7
    bp.inputs["Distance"].default_value = 0.2
    t.L.new(hb, bp.inputs["Height"])
    t.L.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    self.haze(m)
    return m

  def mat_leaf(self, name):
    """Leaf cards: per-leaf tone, a little translucency for the backlit sun."""
    m = bpy.data.materials.new(TAG + name)
    m.use_nodes = True
    t = NT(m)
    bsdf = t.N["Principled BSDF"]
    out = t.N["Material Output"]
    P = self.texco(t)
    geo = t.node("ShaderNodeNewGeometry")
    rnd = geo.outputs["Random Per Island"]
    col = t.ramp(rnd, [(0.0, (0.030, 0.050, 0.015)), (0.5, (0.060, 0.095, 0.030)), (0.85, (0.11, 0.14, 0.045)),
                       (1.0, (0.14, 0.13, 0.05))])
    col = t.vmath("SCALE", col, scale=t.maprange(t.noise(P, 0.4, detail=3.0), 0.3, 0.7, 0.75, 1.2))
    t.L.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.6
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    tr = t.node("ShaderNodeBsdfTranslucent")
    t.L.new(t.vmath("SCALE", col, scale=1.6), tr.inputs["Color"])
    ms = t.node("ShaderNodeMixShader")
    ms.inputs[0].default_value = 0.3
    t.L.new(bsdf.outputs[0], ms.inputs[1])
    t.L.new(tr.outputs[0], ms.inputs[2])
    t.L.new(ms.outputs[0], out.inputs["Surface"])
    self.haze(m)
    return m

  def mat_plain(self, name, rgb, rough):
    m = bpy.data.materials.new(TAG + name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    self.haze(m)
    return m

  def pick_value(self):
    """Stone albedo scale: explicit fort.value, or chosen from the sun of the shots whose camera is above the rim."""
    if self.c.get("value") is not None:
      self.c["value"] = float(self.c["value"])
      return
    PIT, ctx = self.PIT, self.ctx
    front = np.array([-math.cos(self.az), -math.sin(self.az)])      # fort front normal (toward the pit)
    lit = []
    for s_ in ctx["shots"]:
      if min(s_["pos"][2], s_.get("pos_end", s_["pos"])[2]) < ctx["RIM"] - 0.3:
        continue
      sun = s_.get("sun", {})
      el = math.radians(sun.get("elevation", PIT.get("sun_elevation", 62)))
      rot = math.radians(sun.get("azimuth", PIT.get("sun_azimuth", 200)))
      d = np.array([math.sin(rot) * math.cos(el), math.cos(rot) * math.cos(el)])
      lit.append(float(d @ front))
    front_lit = bool(lit) and max(lit) > 0.2
    self.c["value"] = float(self.c["value_lit"] if front_lit else self.c["value_backlit"])
    if lit:
      print("[fort] sun of the shots that see the fort %s its front (%s) -> stone value %.2f" %
            ("lights" if front_lit else "backlights", ", ".join("%.2f" % v for v in lit), self.c["value"]))
    else:
      print("[fort] no shot camera above the rim -> stone value %.2f" % self.c["value"])

  def make_materials(self):
    self.pick_value()
    self.img = bpy.data.images.load(str(self.ctx["ROOT"] / "assets" / "stone_courses.png"), check_existing=True)
    self.M = {
        "wall": self.mat_stone("wall_stone", (0.52, 0.33, 0.13), (0.42, 0.20, 0.10), (0.45, 0.28, 0.12),
                               patch=0.2, streak=0.65),
        "palace": self.mat_stone("palace_stone", (0.60, 0.43, 0.20), (0.53, 0.32, 0.15), (0.56, 0.39, 0.18),
                                 patch=0.1, streak=0.4, course=(6.0, 6.0), bump=0.25, dirt=0.3,
                                 block=(0.8, 0.8, 0.4)),
        "dark": self.mat_plain("opening", (0.028, 0.022, 0.018), 0.8),
        "rock": self.mat_rock("hill_rock", grass=True),
        "boulder": self.mat_rock("boulder_rock", grass=False),
        "leaf": self.mat_leaf("foliage"),
        "bark": self.mat_plain("bark", (0.06, 0.045, 0.03), 0.9),
    }

  # ---------------------------------------------------------------- terrain
  def make_terrain(self):
    xs = np.arange(-210.0, 300.0 + 1e-6, 1.0)
    d0 = -(self.plat * 1.15 + self.bank * 1.35 + self.slope_w * 1.2) - 4.0
    ds = np.concatenate([np.arange(d0, 12.0, 0.7), np.arange(12.0, 130.0, 3.0)])
    X = np.repeat(xs[:, None], len(ds), 1)
    Dd = np.repeat(ds[None, :], len(xs), 0)
    Y = self.yw(X) + Dd
    # keep the (buried) front edge of the hill well clear of the pit
    near = np.abs(X - self.pit[0]) < self.pit_r + 12.0
    ymin = self.pit[1] + np.sqrt(np.maximum((self.pit_r + 12.0) ** 2 - (X - self.pit[0]) ** 2, 0.0))
    Y = np.where(near, np.maximum(Y, ymin), Y)
    Z = self.terrain(X, Y)
    Z[:, 0] = np.minimum(Z[:, 0], -0.6)
    nx, ny = X.shape
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(nx * ny).reshape(nx, ny)
    F = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
    me = bpy.data.meshes.new(TAG + "hill")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.validate()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(self.M["rock"])
    ob = bpy.data.objects.new(TAG + "hill", me)
    self.col.objects.link(ob)
    ob.parent = self.root

  # ---------------------------------------------------------------- walls
  def make_walls(self):
    g = self.g["wall"]
    rng = self.wrng
    kr = float(self.c["rough"])
    for i, S in enumerate(self.S):
      P0, t, n, L, tb = S["P0"], S["t"], S["n"], S["L"], S["tb"]
      s_lo = self.shell_cut(self.T[i], P0, t) if self.T[i]["ruin"] else 0.0
      s_hi = L - self.shell_cut(self.T[i + 1], S["P1"], -t) if self.T[i + 1]["ruin"] else L
      K = max(2, int(L / 2.5) + 1)
      risers = [q[0] for q in S["steps"] if q[2] < 1.0]
      blocks = []                  # where the wall came down: broken blocks of uneven length
      for a, b in S["ruined"]:
        e = [a]
        while e[-1] < b:
          e.append(e[-1] + rng.uniform(0.5, 2.6))
        blocks.append(np.array(e))
      s = np.concatenate([np.linspace(0.0, L, K)] + [[q[0] - 0.5 * q[2], q[0] + 0.5 * q[2]] for q in S["steps"]] +
                         [np.concatenate([e[:-1], e[1:] - 0.12]) for e in blocks])
      s = np.unique(np.clip(np.concatenate([s, [s_lo, s_hi]]), s_lo, s_hi))
      pts = P0[None, :] + s[:, None] * t[None, :]
      zg = self.terrain(pts[:, 0], pts[:, 1])
      znom = self.zwall(pts[:, 0])
      ztop = self.seg_top(i, s)
      broken = np.zeros(len(s), bool)
      for (a, b), e in zip(S["ruined"], blocks):   # each block below the slope, in course-high steps, some deeper
        on = (s >= a) & (s <= b)
        broken |= on
        kb = np.clip(np.searchsorted(e, s[on], side="right") - 1, 0, len(e) - 2)
        e0, e1 = e[:-1], e[1:]
        zb_ = np.minimum(self.seg_top(i, e0), self.seg_top(i, e1)) - \
            2.4 * np.abs(self.nz.fbm(0.5 * (e0 + e1) * 0.08 + 7.0 * i, 4.4, 2))
        deep = rng.random(len(e0)) < 0.18
        notch = 0.55 * np.where(deep, rng.integers(2, 5, len(e0)), rng.integers(0, 2, len(e0)))
        zr = 0.55 * np.floor(zb_ / 0.55) - notch - rng.uniform(0.0, 0.2, len(e0))
        ztop[on] = zr[kb]
      zbot = np.minimum(zg, znom) - 4.0
      T = 5.5
      par = S["par"]
      sbz = float(np.mean(znom)) + S["sb"][0] * S.get("h_full", S["h"]) if S["sb"] else None   # set-back ledge
      sbd = S["sb"][1] if S["sb"] else 0.0

      def wbump(sv, z, zt, i=i, kr=kr):
        """Masonry unevenness of the front face at (along-wall s, z); none in the top courses."""
        f1 = 0.11 - 0.05 * kr
        b = (0.13 + 0.35 * kr) * float(self.nz.fbm(sv * f1 + 31.0 * i, z * f1 * 1.2, 3)) + \
            (0.04 + 0.1 * kr) * float(self.nz(sv * 0.5, z * 0.5 + 9.0 * i))
        if kr > 0:
          b += 0.08 * kr * float(self.nz(sv * 0.02 + 3.0 * i, z * 0.8))
        return b * min(max((zt - (2.6 if kr > 0 else 0.0) - z) / 1.5, 0.0), 1.0)

      def zsb(zb_, zt_):
        return min(max(sbz, zb_ + 1.0), zt_ - 3.5)
      body, cour, para, secs = [], [], [], []
      for k in range(len(s)):
        b = pts[k]

        def at(d_in, z, b=b):
          return (b[0] - n[0] * d_in, b[1] - n[1] * d_in, z)
        # front face in rows, with masonry unevenness (none at the top edge) and the set-back ledge
        if sbz is None:
          rows = np.linspace(zbot[k], ztop[k], 21 if kr > 0 else 13)
        else:
          z_s = zsb(zbot[k], ztop[k])
          rows = np.sort(np.concatenate([np.linspace(zbot[k], ztop[k], 19 if kr > 0 else 11), [z_s, z_s + 0.25]]))
        front = []
        for z in rows:
          d_in = (z - znom[k]) * tb - wbump(s[k], z, ztop[k])
          if sbz is not None:
            d_in += sbd * min(max((z - z_s) / 0.25, 0.0), 1.0)
          front.append(at(d_in, z))
        dt = (ztop[k] - znom[k]) * tb + sbd
        body.append(front + [at(dt + T, ztop[k]), at(dt + T, zbot[k])])
        z0, z1 = ztop[k] - 0.7, ztop[k] - 0.15
        cour.append([at(dt - 0.45, z0), at(dt - 0.45, z1), at(dt + 0.8, z1), at(dt + 0.8, z0)])
        para.append([at(dt - 0.3, ztop[k] - 0.15), at(dt - 0.3, ztop[k] + par), at(dt + 0.85, ztop[k] + par),
                     at(dt + 0.85, ztop[k] - 0.15)])
        secs.append(S["sec"] if s[k] < S["sec_at"] else S["sec2"])
      secs = np.array(secs)
      zt_rows = ztop[:, None]
      body, cour, para = np.asarray(body), np.asarray(cour), np.asarray(para)
      g.sweep(body, dtop=zt_rows - body[:, :, 2], sec=np.repeat(secs[:, None], body.shape[1], 1))
      k = 0
      while k < len(s):            # string course and parapet in pieces: none where the wall came down
        if broken[k]:
          k += 1
          continue
        k1 = k
        while k1 + 1 < len(s) and not broken[k1 + 1]:
          k1 += 1
        if k1 > k:
          for part, on in ((cour, S["course"]), (para, True)):
            if on:
              g.sweep(part[k:k1 + 1], dtop=zt_rows[k:k1 + 1] - part[k:k1 + 1, :, 2],
                      sec=np.repeat(secs[k:k1 + 1, None], 4, 1))
        k = k1 + 1
      yaw = yaw_of(n)
      tilt = -math.atan(tb)
      # merlons on the parapet (this wall's own size, spacing, gaps and broken stumps)
      if S["mer"] is not None:
        drop, brk, sx, sz, step = S["mer"]
        self._mgap = 0
        for sm in np.arange(0.6 * step, L - 0.4, step):
          if any(a - 0.6 <= sm <= b_ + 0.6 for a, b_ in S["ruined"]) or any(abs(sm - sj) < 0.55 for sj in risers):
            continue
          b = P0 + t * sm
          zt = float(np.interp(sm, s, ztop))
          if self.in_tower(b[0], b[1], zt + par, 0.9):
            continue
          dt = (zt - float(np.interp(sm, s, znom))) * tb + sbd
          self.put("merlon", (b[0] - n[0] * (dt - 0.05), b[1] - n[1] * (dt - 0.05), zt + par), (0.0, 0.0, yaw),
                   (sx, 1.0, sz * rng.uniform(0.85, 1.05)), rng=self.mrng, drop=drop, broken=brk)
      # bushes rooted on the wall walk, showing over the parapet here and there
      for sm in np.arange(6.0, L - 6.0, 9.0):
        if rng.random() < 0.22:
          b = P0 + t * (sm + rng.uniform(-3, 3))
          zt = float(np.interp(sm, s, ztop))
          dt = (zt - float(np.interp(sm, s, znom))) * tb + sbd
          self.wall_plants.append((b[0] - n[0] * (dt + 1.6), b[1] - n[1] * (dt + 1.6), zt, rng.uniform(0.7, 1.3)))
      # buttresses (battered piers), spaced per wall; none on the broken stretches or at steps
      piers = []
      if S["butt"] > 0:
        for sb in np.arange(7.0 + rng.uniform(0.0, 6.0), L - 7.0, S["butt"]):
          b = P0 + t * sb
          zn = float(np.interp(sb, s, znom))
          if self.in_tower(b[0], b[1], zn, 3.0) or any(abs(sb - sj) < 2.2 for sj in risers) or \
             any(a - 2.0 <= sb <= b_ + 2.0 for a, b_ in S["ruined"]):
            continue
          piers.append(sb)
          zt = float(np.interp(sb, s, ztop)) - 1.3
          zb = float(np.interp(sb, s, zbot))
          loops = []
          for z, out, half in ((zb, 1.3, 1.45), (zt, 0.3, 1.2)):
            d_in = (z - zn) * tb
            loop = []
            for a_, o in ((-half, -1.2), (half, -1.2), (half, out), (-half, out)):
              px = P0 + t * (sb + a_) - n * (d_in - o)
              loop.append((px[0], px[1], z))
            loops.append(loop)
          # winding: o is measured outward (+n)
          g.sec = S["sec"] if sb < S["sec_at"] else S["sec2"]
          g.prism(loops[0], loops[1])
          g.sec = None
      # slit rows (loopholes)
      for below, step in S["slits"]:
        for sm in np.arange(2.0, L - 2.0, step):
          if any(abs(sm - p_) < 2.0 for p_ in piers) or any(abs(sm - sj) < 1.2 for sj in risers) or \
             any(a - 1.0 <= sm <= b_ + 1.0 for a, b_ in S["ruined"]):
            continue
          b = P0 + t * sm
          zt = float(np.interp(sm, s, ztop))
          zn = float(np.interp(sm, s, znom))
          z = zt - below
          if z < zn + 2.5 or self.in_tower(b[0], b[1], z, 0.5):
            continue
          d_in = (z - zn) * tb - wbump(sm, z, zt)
          if sbz is not None:
            z_s = zsb(float(np.interp(sm, s, zbot)), zt)
            d_in += sbd * min(max((z - z_s) / 0.25, 0.0), 1.0)
          self.put("slit", (b[0] - n[0] * d_in, b[1] - n[1] * d_in, z), (tilt, 0.0, yaw))

  # ---------------------------------------------------------------- towers
  def make_bastions(self):
    g = self.g["wall"]
    for i, t in enumerate(self.T):
      self.tower(g, i, t)
    g.sec = None

  def tower(self, g, i, t):
    """One tower: stepped base on the rock, battered body (bulge, lean, set-back ledges, masonry unevenness), then
    its top: parapet with merlons, corbels, an upper drum, a chhatri or a jharokha; or a broken ruin."""
    kr = float(self.c["rough"])
    shape, r, ztop, zp = t["shape"], t["r"], t["ztop"], t["zp"]
    M = len(shape)
    nb, arc, ph_w = t["nb"], t["arc"], t["ph"]
    ang_s = np.arctan2(shape[:, 1], shape[:, 0])
    top_clear = 2.6 if kr > 0 else 0.0
    ruin = t["ruin"]
    zcut = ztop + t["jag"] if ruin else np.full(M, ztop)     # local top per outline vertex
    seg = np.linalg.norm(np.roll(shape, -1, 0) - shape, axis=1)
    to_pit = self.pit - t["ctr"]
    to_pit = to_pit / np.linalg.norm(to_pit)

    def bumpf(ar, z, ang):
      """Masonry unevenness (bulges, sags, proud / sunk courses, an uneven outline); none in the top courses."""
      f1, f2 = 0.12 - 0.065 * kr, 0.6 - 0.3 * kr
      b = (0.16 + 0.42 * kr) * self.nz.fbm(ar * f1 + 13.0 * i, z * f1 * 1.3, 3) + \
          (0.05 + 0.13 * kr) * self.nz(ar * f2 - 7.0 * i, z * f2)
      if kr > 0:
        b = b + 0.1 * kr * self.nz(ar * 0.015 + 5.0 * i, z * 0.85)
        b = b + kr * r * (0.03 * np.sin(2 * ang + ph_w[0]) + 0.018 * np.sin(3 * ang + ph_w[1]))
      return b * np.clip((ztop - top_clear - z) / 1.5, 0.0, 1.0)
    up = t["up"]
    z_sw = zp + float(up[0]) * (ztop - zp) if up else None      # rebuilt above this height
    loops, secs, dts = [], [], []

    def ring(zv, rad, bump_k=1.0):
      zv = np.broadcast_to(np.asarray(zv, float), (M,)).copy()
      rad = np.broadcast_to(np.asarray(rad, float), (M,))
      bp = bumpf(arc, zv, ang_s) * bump_k
      cen = t["ctr"][None, :] + t["lean_v"][None, :] * np.maximum(zv - zp, 0.0)[:, None]
      xy = cen + shape * (rad + bp)[:, None]
      loops.append(np.column_stack([xy, zv]))
      secs.append(np.where(zv < z_sw, float(t["sec"]), float(up[1])) if up else np.full(M, float(t["sec"])))
      dts.append(zcut - zv)
    # stepped base: each tier's top follows the rock (set in prep_tower), ledges worn away in places
    tiers, zbot = t["tiers"], t["zbot"]
    nt = len(tiers)
    if nt:
      Oj = [sum(tiers[m][1] * t["tbrk"][m] for m in range(j, nt)) for j in range(nt)]
      zb_ = np.full(M, zbot)
      for j, (h, o, sl) in enumerate(tiers):
        zt_ = t["tz"][j]
        ring(zb_, self.trad(t, zb_) + Oj[j] + sl * np.minimum(zt_ - zb_, h + 1.0), 0.6)
        ring(zt_, self.trad(t, zt_) + Oj[j], 0.6)
        zb_ = zt_
      ring(zb_, self.trad(t, zb_), 0.6)
      z0 = zp
    else:
      ring(zbot, self.trad(t, zbot))
      z0 = max(zp, zbot + 1.0)
    # body: rings every ~1.1 m, extra rings at the set-back ledges and where the rebuilt part starts
    z_end = float(zcut.min()) - 0.3 if ruin else ztop
    zs = list(np.arange(z0, z_end - 0.5, 1.1 if kr > 0 else 2.0))
    for z_, _ in t["sbk"]:
      zs += [z_, z_ + 0.2]
    if z_sw is not None:
      zs += [z_sw - 0.04, z_sw + 0.04]
    zs = np.unique(np.array([z for z in zs if z0 <= z < z_end - 0.05] + [z_end]))
    for z in zs:
      ring(z, self.trad(t, z))
    if ruin:       # broken edge, then the inside of the shell down to a rubble floor
      ring(zcut, self.trad(t, zcut))
      th = t["shell"]
      ring(zcut, self.trad(t, zcut) - th, 0.0)
      zf = zp + 3.0
      for z in np.arange(float(zcut.min()) - 0.3, zf + 0.5, -1.6):
        ring(z, self.trad(t, z) - th, 0.0)
      ring(zf, self.trad(t, zf) - th, 0.0)
    g.stack(np.asarray(loops), dtop=np.asarray(dts), sec=np.asarray(secs))
    rgen = np.random.default_rng(int(self.c["seed"]) * 31 + i + 1000)
    per_u = float(np.sum(seg))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    cum /= cum[-1]

    def along(step, rad_scale):
      """(index, weight, point, outward normal) every `step` m around the outline, pit side only."""
      n_it = max(int(per_u * rad_scale / step), 1)
      for u in (np.arange(n_it) + 0.5) / n_it:
        j = int(np.searchsorted(cum, u, side="right") - 1) % M
        j2 = (j + 1) % M
        w = (u - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
        q = shape[j] * (1 - w) + shape[j2] * w
        tang = shape[j2] - shape[j]
        nrm = np.array([tang[1], -tang[0]])
        nrm /= np.linalg.norm(nrm) + 1e-12
        if np.dot(nrm, q) < 0:
          nrm = -nrm
        if np.dot(nrm, to_pit) < -0.35:       # faces away from the pit: never seen
          continue
        yield j, w, q, nrm

    def slit_at(j, w, q, nrm, z):
      cz_ = self.tcen(t, z)
      ar_q = np.array(float(arc[j] + w * r * seg[j]))
      rad = float(self.trad(t, z)) + float(bumpf(ar_q, np.array(z), np.array(math.atan2(q[1], q[0]))))
      pos = cz_ + q * rad
      self.put("slit", (pos[0], pos[1], z), (-math.atan(min(float(t["bat"][0]), 0.2)), 0.0, yaw_of(nrm)))
    if ruin:     # a few loopholes left in the standing part
      zs_ = t["znom"] + 0.45 * (ztop - t["znom"])
      for j, w, q, nrm in along(2.6, r):
        if rgen.random() < 0.35 or zs_ > zcut[j] - 1.5:
          continue
        slit_at(j, w, q, nrm, zs_)
      return
    rt = t["rt"]
    ct = self.tcen(t, ztop)
    par = float(t["par"])
    g.sec = float(up[1]) if up else float(t["sec"])
    top = t["top"]
    mach = top == "mach"
    # older work (sec >= 0.6) has lost a stretch of its parapet on the side toward the pit: lower, broken block by
    # block, no merlons there
    uv = cum[:-1]                                            # arc position (0..1) of each outline vertex
    pdrop = np.zeros(M)
    brk_arc = None
    if float(t["sec"]) >= 0.6:
      u_pit = float(uv[int(np.argmax(shape @ to_pit))])
      brk_arc = ((u_pit + rgen.uniform(-0.1, 0.1)) % 1.0, 0.5 * rgen.uniform(0.15, 0.25))
      du = np.abs((uv - brk_arc[0] + 0.5) % 1.0 - 0.5)
      depth = rgen.uniform(0.6, 1.3) + 0.3 * rgen.integers(0, 3, M)
      pdrop = np.minimum(depth * np.clip((brk_arc[1] - du) / 0.02, 0.0, 1.0), par - 0.2)

    def in_break(j, w):
      if brk_arc is None:
        return False
      u = cum[j] + w * (cum[j + 1] - cum[j])
      return abs((u - brk_arc[0] + 0.5) % 1.0 - 0.5) < brk_arc[1] + 0.01
    if top == "drum":        # a stepped upper drum with its own parapet
      rd, hd = 0.55 * rt, 3.6
      g.stack([[(ct[0] + q[0] * rd, ct[1] + q[1] * rd, z) for q in shape] for z in (ztop - 0.5, ztop + hd)],
              dtop=ztop + hd)
      ring_ = [[(ct[0] + q[0] * ro, ct[1] + q[1] * ro, z0_) for ro, z0_ in
                ((rd + 0.3, ztop + hd), (rd + 0.3, ztop + hd + 1.5), (rd - 0.7, ztop + hd + 1.5), (rd - 0.7, ztop + hd))]
               for q in shape]
      g.sweep(ring_, closed_path=True, caps=False, dtop=ztop + hd)
      for j, w, q, nrm in along(1.85, rd):
        pos = ct + q * (rd + 0.05)
        self.put("merlon", (pos[0], pos[1], ztop + hd + 1.5), (0.0, 0.0, yaw_of(nrm)), rng=self.mrng)
    rings = []
    if mach:   # parapet carried on corbels (machicolation)
      rings.append((rt + 0.85, rt - 0.9, ztop - 0.3, ztop + par - pdrop))
      z_mer, r_mer, r_par = ztop + par, rt + 0.6, rt + 0.85
    else:
      if t["course"]:
        rings.append((rt + 0.45, rt - 1.0, ztop - 0.7, np.full(M, ztop - 0.15)))
      rings.append((rt + 0.3, rt - 0.85, ztop - 0.15, ztop + par - pdrop))
      z_mer, r_mer, r_par = ztop + par, rt + 0.05, rt + 0.3
    for ro, ri, z0_, z1_ in rings:
      ring_ = [[(ct[0] + q[0] * ro, ct[1] + q[1] * ro, z0_), (ct[0] + q[0] * ro, ct[1] + q[1] * ro, z1),
                (ct[0] + q[0] * ri, ct[1] + q[1] * ri, z1), (ct[0] + q[0] * ri, ct[1] + q[1] * ri, z0_)]
               for q, z1 in zip(shape, z1_)]
      g.sweep(ring_, closed_path=True, caps=False, dtop=ztop)
    g.sec = None
    # merlons (this tower's own size, spacing, gaps, broken stumps), corbels, loophole rows
    mer = t["mer"]
    if mer is not None:
      self._mgap = 0
      for j, w, q, nrm in along(float(mer[4]), rt):
        if in_break(j, w):
          continue
        pos = ct + q * r_mer
        self.put("merlon", (pos[0], pos[1], z_mer), (0.0, 0.0, yaw_of(nrm)), (float(mer[2]), 1.0, float(mer[3])),
                 rng=self.mrng, drop=float(mer[0]), broken=float(mer[1]))
    if t["pslit"]:     # loopholes through a plain parapet
      for j, w, q, nrm in along(float(t["pslit"]), r_par):
        if not in_break(j, w):
          pos = ct + q * r_par
          self.put("slit", (pos[0], pos[1], ztop + 0.5 * par - 0.5), (0.0, 0.0, yaw_of(nrm)), (1.0, 1.0, 0.75))
    if mach:
      for j, w, q, nrm in along(1.15, rt):
        pos = ct + q * rt
        self.put("corbel", (pos[0], pos[1], ztop - 1.0), (0.0, 0.0, yaw_of(nrm)))
    slits = t["slits"]
    if slits is None:
      slits = [(3.4, 1.6)] + ([(0.55 * (ztop - t["znom"]), 3.2)] if ztop - t["znom"] > 24.0 else [])
    for below, step in slits:
      z = ztop - below
      for j, w, q, nrm in along(step, float(self.trad(t, z))):
        slit_at(j, w, q, nrm, z)
    if top == "chhatri":     # a small domed pavilion on the middle of the tower top
      self.put("chhatri", (ct[0], ct[1], ztop), (0.0, 0.0, yaw_of(nb)), float(t["chh"]))
    elif top == "jharokha":  # a projecting balcony in the middle of the face that looks at the pit, below the parapet
      zj, js = ztop - 6.0, 1.5
      nxt = np.roll(shape, -1, 0)
      en = np.stack([nxt[:, 1] - shape[:, 1], shape[:, 0] - nxt[:, 0]], 1)
      en /= np.linalg.norm(en, axis=1)[:, None] + 1e-12          # outward edge normals (the outline is ccw)
      on = (en @ to_pit) > float(np.max(en @ to_pit)) - 0.02
      k0 = int(np.flatnonzero(~on)[0]) if (~on).any() else 0
      runs, cur = [], []
      for j in (np.arange(M) + k0) % M:                        # runs of edges on that face (may wrap around)
        if on[j]:
          cur.append(int(j))
        elif cur:
          runs.append(cur)
          cur = []
      if cur:
        runs.append(cur)
      run = max(runs, key=lambda r_: float(seg[r_].sum()))
      half, acc = 0.5 * float(seg[run].sum()), 0.0
      for j in run:                                             # the middle of the face (by length)
        if acc + seg[j] >= half:
          break
        acc += seg[j]
      w = (half - acc) / max(float(seg[j]), 1e-9)
      q = shape[j] * (1 - w) + nxt[j] * w
      nrm, tng = en[j], (nxt[j] - shape[j]) / max(float(seg[j]), 1e-9)
      # sit its back just inside the (uneven, battered) face over the whole balcony, bracket to roof
      cj = self.tcen(t, zj)
      offs = []
      for z in np.arange(zj - 1.6 * js, zj + 3.4 * js, 0.4):
        cz = self.tcen(t, z)
        for dl in np.linspace(-1.35 * js, 1.35 * js, 7):
          rz = float(self.trad(t, z))
          qq = q + tng * dl / rz
          ar_q = np.array(float(arc[j] + w * r * seg[j] + dl))
          rad = rz + float(bumpf(ar_q, np.array(z), np.array(math.atan2(qq[1], qq[0]))))
          offs.append(float((cz - cj + qq * rad) @ nrm))
      pos = cj + q * float(self.trad(t, zj)) + nrm * (min(offs) - float(q @ nrm) * float(self.trad(t, zj)) - 0.05)
      self.put("jharokha", (pos[0], pos[1], zj), (0.0, 0.0, yaw_of(nrm)), js, rng=self.mrng)

  def tower_rocks(self, n_var=6):
    """The rock the towers stand on breaks through at their feet; rubble below the ruin (instanced rocks)."""
    rng = np.random.default_rng(int(self.c["seed"]) + 505)
    for t in self.T:
      ruin = t["ruin"]
      to_pit = self.pit - t["ctr"]
      a0 = math.atan2(to_pit[1], to_pit[0])
      otot = sum(q[1] for q in t["tiers"])
      for _ in range(int(rng.integers(16, 22)) if ruin else int(rng.integers(1, 5))):
        a = a0 + rng.normal() * (1.1 if ruin else 0.8)
        R = self.extent(t, a) * float(self.trad(t, t["zp"])) + otot
        dist = R + (rng.uniform(-0.8, 8.0) if ruin else rng.uniform(-0.6, 1.8))
        p = t["ctr"] + dist * np.array([math.cos(a), math.sin(a)])
        sz = rng.uniform(0.6, 2.0) if ruin else rng.uniform(1.0, 2.4)
        z = float(self.terrain(p[0], p[1])) - 0.35 * sz
        self.put("rock%d" % int(rng.integers(n_var)), (p[0], p[1], z),
                 (rng.normal() * 0.15, rng.normal() * 0.15, rng.uniform(0, 2 * math.pi)),
                 (sz * rng.uniform(0.8, 1.4), sz, sz * rng.uniform(0.5, 0.9)))
    for S in self.S:     # fallen blocks at the foot of the walls that came down with the ruin
      if "ruin_end" not in S:
        continue
      s_j, side = S["ruin_end"]
      for _ in range(int(rng.integers(4, 7))):
        sm = s_j + (-1.0 if side else 1.0) * rng.uniform(0.5, 10.0)
        p = S["P0"] + S["t"] * sm + S["n"] * rng.uniform(0.3, 4.5)
        sz = rng.uniform(0.6, 1.8)
        z = float(self.terrain(p[0], p[1])) - 0.35 * sz
        self.put("rock%d" % int(rng.integers(n_var)), (p[0], p[1], z),
                 (rng.normal() * 0.15, rng.normal() * 0.15, rng.uniform(0, 2 * math.pi)),
                 (sz * rng.uniform(0.8, 1.4), sz, sz * rng.uniform(0.5, 0.9)))

  # ---------------------------------------------------------------- palace
  def chhajja(self, g, x0, x1, yf, z, proj=0.95, mat=0):
    """Sloped stone eave along a -y facade at height z."""
    loops = []
    for x in (x0, x1):
      loops.append([(x, yf + 0.3, z - 0.3), (x, yf + 0.3, z + 0.08), (x, yf - proj, z - 0.12), (x, yf - proj, z - 0.24)])
    g.sweep(loops, mat=mat)

  def bay(self, xc, yf, zb, floors, fh, w, p, roof="dome"):
    """Projecting half-octagonal bay over several floors, on a tapering corbel, with windows and eaves."""
    g = self.g["palace"]
    zt = zb + floors * fh
    foot = [(-w / 2, 0.4), (-w / 2 + p, -p), (w / 2 - p, -p), (w / 2, 0.4)]

    def loop(scale, z, cy=-p * 0.35, sy=None):
      sy = scale if sy is None else sy
      return [(xc + x * scale, yf + cy + (y - cy) * sy, z) for x, y in foot]
    g.prism(loop(1.0, zb), loop(1.0, zt))
    g.stack([loop(1.0, zb), loop(0.62, zb - 1.6), loop(0.2, zb - 3.6)], cap_top=True, cap_bot=False)  # corbel
    g.prism(loop(1.08, zb - 0.35), loop(1.08, zb + 0.15))                                 # base moulding
    for k in range(floors):
      zf = zb + k * fh
      g.prism(loop(1.0, zf + fh - 0.42), loop(1.22, zf + fh - 0.22, sy=1.32))              # eave
      for (ax, ay), (bx_, by_) in zip(foot[:-1], foot[1:]):
        u = np.array([bx_ - ax, by_ - ay])
        ln = np.linalg.norm(u)
        u /= ln
        nrm = np.array([u[1], -u[0]])
        mid = np.array([xc + (ax + bx_) / 2, yf + (ay + by_) / 2])
        nwin = 2 if ln > 3.0 else 1
        for q in range(nwin):
          off = (q - (nwin - 1) / 2) * ln / nwin
          pos = mid + u * off
          self.put("window", (pos[0], pos[1], zf + 0.55), (0.0, 0.0, yaw_of(nrm)), (0.9, 1.0, 0.95))
    # roof over the bay
    if roof == "dome":
      g.prism(loop(1.0, zt), loop(1.12, zt + 0.5))
      ctr = (xc, yf - p * 0.35)
      prof = [(w * 0.36, 0.0), (w * 0.38, 0.5), (w * 0.33, 1.2), (w * 0.22, 1.9), (w * 0.1, 2.3), (0.0, 2.45)]
      g.revolve(prof, 20, center=ctr, z_off=zt + 0.5)
      g.box((ctr[0], ctr[1], zt + 3.2), (0.07, 0.07, 0.45))
    else:
      self.put("chhatri", (xc, yf - p * 0.35, zt), (0.0, 0.0, 0.0), 0.8)

  def palace_block(self, x0, x1, yf, depth, floors, fh, bays=(), plain=False, jh=3, side=0, chhatris=(),
                   z_orn=None, top_style="kangura"):
    gw, gp = self.g["wall"], self.g["palace"]
    rng = self.rng
    xm = 0.5 * (x0 + x1)
    zg = float(self.terrain(xm, yf + depth * 0.5))
    z0 = zg - 6.0
    if z_orn is None:
      z_orn = self.wall_top0(xm) + 1.0
    z_roof = z_orn + floors * fh
    gw.box((xm, yf + depth / 2, (z0 + z_orn) / 2), ((x1 - x0) / 2, depth / 2, (z_orn - z0) / 2), dtop=z_orn)
    g = gw if plain else gp
    mat_win = "slit" if plain else "window"
    g.box((xm, yf + depth / 2, (z_orn + z_roof) / 2), ((x1 - x0) / 2, depth / 2, (z_roof - z_orn) / 2), dtop=z_roof)
    g.box((xm, yf - 0.15, z_orn + 0.3), ((x1 - x0) / 2 + 0.15, 0.35, 0.3))       # plinth moulding
    bay_spans = []
    for (bxc, k0, k1, bw, bp) in bays:
      bay_spans.append((bxc - bw / 2 - 0.4, bxc + bw / 2 + 0.4, k0, k1))
      self.bay(bxc, yf, z_orn + k0 * fh + 0.2, k1 - k0, fh, bw, bp, roof="dome" if k1 >= floors else "chhatri")

    def in_bay(x, k):
      return any(a <= x <= b and k0 <= k < k1 for a, b, k0, k1 in bay_spans)
    ncol = max(1, int((x1 - x0 - 1.0) / 2.7))
    for k in range(floors):
      zf = z_orn + k * fh
      if not plain:
        self.chhajja(g, x0 - 0.3, x1 + 0.3, yf, zf + fh - 0.15)
        g.box((xm, yf - 0.06, zf + 0.12), ((x1 - x0) / 2, 0.12, 0.12))           # floor band
      for ci in range(ncol):
        xc = x0 + (x1 - x0) * (ci + 0.5) / ncol
        if in_bay(xc, k):
          continue
        r = rng.random()
        if plain:
          if r < 0.5:
            self.put("slit", (xc, yf, zf + 1.4), (0.0, 0.0, 0.0), (1.3, 1.0, 1.2))
          continue
        kr_ = float(self.c["rough"])
        if (kr_ <= 0 and k % 2 == 1 and ci % jh == 1) or (kr_ > 0 and k > 0 and self.jrng.random() < 0.17):
          self.put("jharokha", (xc, yf, zf + 0.8))
        elif r < 0.05:
          continue
        else:
          self.put("window", (xc, yf, zf + 0.6), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0 if k > 0 else 1.1))
      # side facades
      for sgn in ((-1,) if side < 0 else (1,) if side > 0 else ()):
        xs_ = x0 if sgn < 0 else x1
        nside = max(1, int((depth - 2.0) / 3.0))
        for ci in range(nside):
          yc = yf + 1.5 + (depth - 3.0) * (ci + 0.5) / nside
          self.put(mat_win, (xs_, yc, zf + 0.6), (0.0, 0.0, yaw_of((sgn, 0.0))))
    # parapet and roofline
    g.box((xm, yf + 0.2, z_roof + 0.5), ((x1 - x0) / 2, 0.25, 0.5))
    if top_style == "kangura":
      for xk in np.arange(x0 + 0.5, x1 - 0.3, 1.05):
        self.put("merlon", (xk, yf + 0.2, z_roof + 1.0), (0.0, 0.0, 0.0), (0.6, 0.6, 0.6))
    for (xc_, dy, sc) in chhatris:
      self.put("chhatri", (xc_, yf + dy, z_roof), (0.0, 0.0, 0.0), sc)
    return z_roof

  def make_palace(self):
    self._mgap = 0     # no run of fallen merlons carried over from the towers: the palace depends on its seed only
    # main palace (Moti / Phool Mahal style) above the near stretch, stacked bays like the reference
    self.palace_block(-16.0, 13.0, 7.0, 16.0, floors=7, fh=4.3,
                      bays=[(-10.0, 1, 7, 5.6, 2.3), (-1.5, 0, 7, 6.6, 2.7), (7.5, 1, 6, 5.6, 2.3)],
                      side=-1, chhatris=[(-14.5, 2.0, 1.0), (11.5, 2.0, 1.0), (3.0, 3.0, 1.15)])
    # right wing, lower, then a further block set back behind the next bastion
    self.palace_block(13.0, 46.0, 11.0, 14.0, floors=4, fh=4.2, bays=[(21.0, 1, 4, 5.0, 1.9), (37.0, 1, 3, 5.0, 1.9)],
                      side=1, chhatris=[(29.0, 2.0, 0.9), (44.5, 2.0, 0.9)])
    self.palace_block(46.0, 80.0, 27.0, 14.0, floors=3, fh=4.2, jh=4, side=1, chhatris=[(60.0, 2.0, 0.9)])
    # behind the big bastion: a tall plain upper wall with few openings, stepping up to the palace
    self.palace_block(-52.0, -26.0, 16.0, 12.0, floors=4, fh=4.5, plain=True, side=-1)
    self.palace_block(-28.0, -15.0, 14.0, 14.0, floors=6, fh=4.3, jh=2, side=-1, chhatris=[(-21.5, 2.0, 0.9)])

  # ---------------------------------------------------------------- templates
  def templates(self):
    tm = {}
    Mp, Md, Mw = self.M["palace"], self.M["dark"], self.M["wall"]
    hide = []
    # arched window: dark opening, reveal, raised frame, sill
    g = Geo()
    P = arch_pts(1.05, 2.1, 1.38, n=7)
    Q = offset_outline(P, 0.16)
    M = len(P)
    verts = [(x, -0.01, z) for x, z in P] + [(x, -0.14, z) for x, z in P] + [(x, -0.14, z) for x, z in Q] + \
            [(x, 0.03, z) for x, z in Q]
    faces = []
    for i in range(M):
      j = (i + 1) % M
      faces += [[i, j, M + j, M + i], [M + i, M + j, 2 * M + j, 2 * M + i], [2 * M + i, 2 * M + j, 3 * M + j, 3 * M + i]]
    g.add(verts, faces, 0)
    g.add([(x, -0.01, z) for x, z in P], [list(range(M))], 1)
    g.box((0.0, -0.16, -0.07), (0.72, 0.19, 0.07), mat=0)
    tm["window"] = g.make(TAG + "tpl_window", [Mp, Md], recalc=False)
    # jharokha: projecting balcony window on a tapering bracket, eave and curved roof
    g = Geo()
    foot = [(-1.35, 0.2), (-0.8, -0.95), (0.8, -0.95), (1.35, 0.2)]

    def fl(s, z, cy=-0.4, sy=None):
      sy = s if sy is None else sy
      return [(x * s, cy + (y - cy) * sy, z) for x, y in foot]
    g.prism(fl(1.1, -0.25), fl(1.1, 0.0))
    g.stack([fl(1.1, -0.25), fl(0.6, -0.8), fl(0.15, -1.55)], cap_top=True, cap_bot=False)
    g.prism(fl(1.0, 0.0), fl(1.0, 2.3))
    for (ax, ay), (bx_, by_) in zip(foot[:-1], foot[1:]):
      u = np.array([bx_ - ax, by_ - ay])
      ln = np.linalg.norm(u)
      u /= ln
      nrm = np.array([u[1], -u[0]])
      mid = np.array([(ax + bx_) / 2, (ay + by_) / 2]) + nrm * 0.02
      pts = arch_pts(min(0.78 * ln, 1.15), 1.9, 1.25, n=6)
      g.add([(mid[0] + u[0] * x, mid[1] + u[1] * x, z + 0.18) for x, z in pts], [list(range(len(pts)))], 1)
    g.prism(fl(1.32, 2.3, sy=1.45), fl(1.32, 2.44, sy=1.45))
    g.stack([fl(1.12, 2.44), fl(0.95, 2.78), fl(0.62, 3.02), fl(0.14, 3.14)], cap_bot=False)
    g.box((0.0, -0.4, 3.3), (0.05, 0.05, 0.2))
    tm["jharokha"] = g.make(TAG + "tpl_jharokha", [Mp, Md], recalc=True, smooth_angle=None)
    # chhatri: domed pavilion on a plinth
    g = Geo()
    g.box((0.0, 0.0, 0.25), (1.6, 1.6, 0.25))
    for px in (-1.3, 0.0, 1.3):
      for py in (-1.3, 0.0, 1.3):
        if px == 0.0 and py == 0.0:
          continue
        g.box((px, py, 1.5), (0.13, 0.13, 1.0))
    for (cxx, cyy, hx, hy) in ((0, -1.3, 1.45, 0.15), (0, 1.3, 1.45, 0.15), (-1.3, 0, 0.15, 1.45), (1.3, 0, 0.15, 1.45)):
      g.box((cxx, cyy, 2.62), (hx, hy, 0.12))
    g.stack([[(x * 1.9, y * 1.9, 2.74) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
             [(x * 1.95, y * 1.95, 2.86) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
             [(x * 1.45, y * 1.45, 3.0) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]])
    g.revolve([(1.28, 0.0), (1.3, 0.32), (1.38, 0.62), (1.27, 1.05), (0.95, 1.45), (0.5, 1.72), (0.12, 1.83), (0.0, 1.86)],
              16, z_off=3.0)
    g.revolve([(0.14, 0.0), (0.16, 0.12), (0.05, 0.3), (0.02, 0.6), (0.0, 0.62)], 8, z_off=4.85)
    tm["chhatri"] = g.make(TAG + "tpl_chhatri", [Mp], recalc=True, smooth_angle=40)
    # merlon (kangura): rounded top
    g = Geo()
    out = [(-0.42, 0.0), (0.42, 0.0), (0.42, 0.62)]
    for i in range(1, 6):
      a = (math.pi / 2) * i / 6
      out.append((0.42 * math.cos(a), 0.62 + 0.46 * math.sin(a)))
    out.append((0.0, 1.08))
    out += [(-x, z) for x, z in reversed(out[3:-1])]
    out.append((-0.42, 0.62))
    g.extrude_xz(out, -0.26, 0.26, 0)
    tm["merlon"] = g.make(TAG + "tpl_merlon", [Mw], recalc=True)
    # corbel: stepped bracket under a projecting parapet (front = -y, back into the wall)
    g = Geo()
    g.box((0.0, -0.05, 0.12), (0.17, 0.35, 0.12), mat=0)
    g.box((0.0, -0.17, 0.35), (0.17, 0.47, 0.11), mat=0)
    g.box((0.0, -0.3, 0.57), (0.17, 0.6, 0.11), mat=0)
    tm["corbel"] = g.make(TAG + "tpl_corbel", [Mw], recalc=True)
    # slit (loophole): dark, slightly proud of the face
    g = Geo()
    g.box((0.0, -0.01, 0.45), (0.11, 0.06, 0.45), mat=0)
    tm["slit"] = g.make(TAG + "tpl_slit", [Md], recalc=True)
    for ob in tm.values():
      ob.hide_render = True
      ob.hide_viewport = True
    return tm

  # ---------------------------------------------------------------- dressing
  def boulder(self, g, x, y, r, rng, flat=0.6):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    sx, sy, sz = r * rng.uniform(0.9, 1.4), r * rng.uniform(0.8, 1.2), r * flat * rng.uniform(0.75, 1.1)
    yaw = rng.uniform(0, 2 * math.pi)
    seed = rng.uniform(0, 100)
    pts = np.array([v.co[:] for v in bm.verts])
    faces = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    if self.c.get("boulders", "round") == "angular":
      # fractured sandstone: flat bedding top and bottom, 6-9 sharp joint faces, small lumps
      lump = 1.0 + 0.06 * self.nz(pts[:, 0] * 2.3 + seed, pts[:, 1] * 2.3 + pts[:, 2] * 1.1)
      pts = pts * lump[:, None]
      for nrm in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])):
        nrm = nrm + rng.normal(size=3) * 0.12
        nrm /= np.linalg.norm(nrm)
        dd = pts @ nrm
        pts = pts - np.maximum(dd - rng.uniform(0.45, 0.7), 0.0)[:, None] * nrm[None, :]
      for _ in range(int(rng.integers(6, 10))):
        nrm = rng.normal(size=3)
        nrm[2] *= 0.35
        nrm /= np.linalg.norm(nrm)
        dd = pts @ nrm
        pts = pts - np.maximum(dd - rng.uniform(0.5, 0.85) * dd.max(), 0.0)[:, None] * nrm[None, :]
    else:
      # rounded sandstone: low-frequency lumps plus a few flattened facets
      lump = 1.0 + 0.18 * self.nz(pts[:, 0] * 1.3 + seed, pts[:, 1] * 1.3 + pts[:, 2] * 0.7) \
          + 0.07 * self.nz(pts[:, 0] * 3.1 - seed, pts[:, 2] * 3.1 + pts[:, 1])
      pts = pts * lump[:, None]
      for _ in range(3):
        nrm = rng.normal(size=3)
        nrm /= np.linalg.norm(nrm)
        dd = pts @ nrm
        cut = rng.uniform(0.7, 0.9)
        pts = pts - np.maximum(dd - cut, 0.0)[:, None] * nrm[None, :] * 0.8
    pts *= np.array([sx, sy, sz])
    cs, sn = math.cos(yaw), math.sin(yaw)
    pts = np.stack([cs * pts[:, 0] - sn * pts[:, 1], sn * pts[:, 0] + cs * pts[:, 1], pts[:, 2]], 1)
    ring = np.array([[x + sx * math.cos(a), y + sx * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
    zmin = min(float(self.terrain(x, y)), float(self.terrain(ring[:, 0], ring[:, 1]).min()))
    pts = pts + np.array([x, y, zmin + 0.25 * sz])
    g.add(pts, faces, 0)

  def clear_of_bastions(self, x, y, pad):
    return all(math.hypot(x - bx, y - by) > 1.25 * br + pad for bx, by, br in self.bast_xy)

  def make_boulders(self):
    """Clusters of rounded sandstone boulders along the foot of the bank and scattered down the slope."""
    rng = np.random.default_rng(int(self.c["seed"]) + 101)
    g = self.g["rock_b"]
    nb_ = int(self.c.get("boulder_n", 26))
    bsc = float(self.c.get("boulder_scale", 1.0))
    for k in range(nb_):
      x = rng.uniform(-120.0, 210.0)
      yw = float(self.yw(x))
      if k < int(round(nb_ * 16 / 26)):
        d = rng.uniform(-self.plat - self.bank - 4.0, -self.plat - 0.4 * self.bank)
        r0 = rng.uniform(2.2, 4.5) * bsc
      else:
        d = rng.uniform(-self.toe * 0.8, -self.plat - self.bank - 3.0)
        r0 = rng.uniform(1.0, 2.2) * bsc
      for j in range(int(rng.integers(2, 6))):
        r = r0 * (0.95 ** j) * rng.uniform(0.45, 1.0) if j else r0
        xx = x + rng.normal() * r0 * 1.4 * (j > 0)
        yy = yw + d + rng.normal() * r0 * 1.0 * (j > 0)
        if self.clear_of_bastions(xx, yy, r):
          self.boulder(g, xx, yy, r, rng, flat=rng.uniform(0.65, 0.95))

  def rock_templates(self, n=6):
    """Angular sandstone rocks: a squashed sphere clipped by random planes (sharp facets)."""
    rng = np.random.default_rng(int(self.c["seed"]) + 404)
    tms = []
    for k in range(n):
      bm = bmesh.new()
      bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
      pts = np.array([v.co[:] for v in bm.verts])
      faces = [[v.index for v in f.verts] for f in bm.faces]
      bm.free()
      pts *= np.array([1.0, rng.uniform(0.6, 0.95), rng.uniform(0.45, 0.75)])
      for _ in range(int(rng.integers(6, 10))):
        nrm = rng.normal(size=3)
        nrm /= np.linalg.norm(nrm)
        dd = pts @ nrm
        cut = rng.uniform(0.45, 0.8) * dd.max()
        pts = pts - np.maximum(dd - cut, 0.0)[:, None] * nrm[None, :]
      pts += rng.normal(size=pts.shape) * 0.012
      g = Geo()
      g.add(pts, faces, 0)
      ob = g.make(TAG + "tpl_rock%d" % k, [self.M["boulder"]], recalc=True, smooth_angle=35)
      ob.hide_render = True
      ob.hide_viewport = True
      tms.append(ob)
    return tms

  def make_rocks(self, n_var=6):
    """Outcrops breaking through the bank, rubble down the slope (instanced)."""
    rng = np.random.default_rng(int(self.c["seed"]) + 303)

    def place(x, y, sz, sq=(0.8, 1.3), flat=(0.55, 1.0), sink=0.3):
      z = float(self.terrain(x, y)) - sink * sz
      self.put("rock%d" % int(rng.integers(n_var)), (x, y, z),
               (rng.normal() * 0.12, rng.normal() * 0.12, rng.uniform(0, 2 * math.pi)),
               (sz * rng.uniform(*sq), sz, sz * rng.uniform(*flat)))
    for x in np.arange(-130.0, 230.0, 2.0):
      if rng.random() < 0.2:
        continue
      d_top, d_bot, _ = self.bank_lines(x)
      for _ in range(int(rng.integers(2, 4))):
        xx = x + rng.normal() * 0.8
        y = float(self.yw(xx)) + rng.uniform(float(d_bot) - 1.5, float(d_top) + 0.5)
        if self.clear_of_bastions(xx, y, 1.0):
          place(xx, y, rng.uniform(1.6, 4.4), sink=0.35)
    for _ in range(1800):
      x = rng.uniform(-120.0, 220.0)
      _, d_bot, d_toe = self.bank_lines(x)
      y = float(self.yw(x)) + rng.uniform(float(d_toe) + 6.0, float(d_bot) + 1.0)
      if self.clear_of_bastions(x, y, 0.5):
        place(x, y, 0.12 + 0.75 * rng.random() ** 2.5, sink=0.25)

  def leaves(self, g, centers, radii, n_per, rng, size=0.32):
    """Leaf cards filling clumps (spheres), denser toward each clump's surface."""
    P, A, B = [], [], []
    for c, r in zip(centers, radii):
      n = int(n_per * (r / 1.2) ** 2) + 20
      u = rng.normal(size=(n, 3))
      u /= np.linalg.norm(u, axis=1, keepdims=True)
      rr = r * rng.uniform(0.0, 1.0, n) ** 0.35
      P.append(c + u * rr[:, None] * np.array([1.0, 1.0, 0.85]))
      a = rng.normal(size=(n, 3))
      a /= np.linalg.norm(a, axis=1, keepdims=True)
      bb = np.cross(a, rng.normal(size=(n, 3)))
      bb /= np.linalg.norm(bb, axis=1, keepdims=True) + 1e-9
      A.append(a)
      B.append(bb)
    P, A, B = np.vstack(P), np.vstack(A), np.vstack(B)
    sz = size * rng.uniform(0.7, 1.3, len(P))[:, None]
    w, h = 0.5 * sz, 0.32 * sz
    V = np.stack([P - A * w - B * h, P + A * w - B * h, P + A * w + B * h, P - A * w + B * h], 1).reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 4)
    g.add(V, F.tolist(), 0)

  def make_trees(self):
    rng = np.random.default_rng(int(self.c["seed"]) + 202)
    leaf, bark = self.M["leaf"], self.M["bark"]
    gl, gb = Geo(), Geo()
    # trees at the foot of the walls and on the shelf (like the reference), shrubs on the bank and slope
    spots = [(-4.0, -self.plat + 2.0, 1.3), (40.0, -self.plat + 1.0, 0.85), (-45.0, -self.plat + 3.0, 1.05),
             (84.0, -self.plat + 2.0, 0.95), (118.0, -self.plat + 1.5, 0.75), (14.0, -self.plat - self.bank - 3.0, 0.7)]
    for x, dy, s in spots:
      y = float(self.yw(x)) + dy
      if not self.clear_of_bastions(x, y, 3.0 * s):
        y -= 6.0
      z0 = float(self.terrain(x, y))
      H = 6.5 * s
      lean = rng.normal(size=2) * 0.15
      top = np.array([x + lean[0] * H, y + lean[1] * H, z0 + 0.5 * H])
      ring = lambda c, r, z: [(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z) for a in np.linspace(0, 6.28, 7, endpoint=False)]
      gb.stack([ring((x, y), 0.32 * s, z0 - 0.6), ring(top, 0.2 * s, top[2])])
      # crown: clumps strung along a few main branches (lumpy, lopsided, with gaps), plus a cap
      cs, rs = [], []
      nbr = int(rng.integers(4, 7))
      az0 = rng.uniform(0, 2 * math.pi)
      for kb in range(nbr):
        az = az0 + 2 * math.pi * kb / nbr + rng.normal() * 0.35
        el = rng.uniform(0.35, 0.95)
        ln = rng.uniform(2.4, 3.6) * s
        dvec = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        tip = top + dvec * ln
        gb.stack([ring(top, 0.12 * s, top[2] - 0.2), ring(tip, 0.05 * s, tip[2])])
        for kc in range(int(rng.integers(2, 5))):
          f = rng.uniform(0.45, 1.05)
          cs.append(top + dvec * ln * f + rng.normal(size=3) * 0.45 * s + np.array([0, 0, 0.5 * s]))
          rs.append(rng.uniform(0.9, 1.6) * s * (0.7 + 0.5 * f))
      for kc in range(int(rng.integers(2, 4))):
        cs.append(top + np.array([0, 0, rng.uniform(1.6, 2.6) * s]) + rng.normal(size=3) * 0.7 * s)
        rs.append(rng.uniform(1.2, 1.7) * s)
      self.leaves(gl, cs, rs, 480, rng, size=0.34)
    for x, y, z0, s in self.wall_plants:
      cs = [np.array([x, y, z0 + 2.3 * s]) + rng.normal(size=3) * np.array([0.9, 0.6, 0.4]) * s
            for _ in range(int(2 + 3 * s))]
      cs += [np.array([x, y, z0 + 0.75 * s]), np.array([x + 0.4 * s, y, z0 + 1.5 * s])]   # rooted on the wall walk
      self.leaves(gl, cs, [rng.uniform(0.8, 1.2) * s for _ in cs], 420, rng, size=0.3)
    for _ in range(34):
      x = rng.uniform(-90.0, 170.0)
      _, d_bot, d_toe = self.bank_lines(x)
      y = float(self.yw(x)) + rng.uniform(float(d_toe) + 10.0, -self.plat + 1.0)
      if not self.clear_of_bastions(x, y, 2.0):
        continue
      z0 = float(self.terrain(x, y))
      s = rng.uniform(0.6, 1.4)
      cs = [np.array([x, y, z0 + 0.55 * s]) + rng.normal(size=3) * np.array([0.7, 0.7, 0.25]) * s
            for _ in range(int(2 + 3 * s))]
      self.leaves(gl, cs, [rng.uniform(0.7, 1.1) * s for _ in cs], 420, rng, size=0.28)
    gl.make(TAG + "foliage", [leaf], parent=self.root, recalc=False, collection=self.col)
    gb.make(TAG + "wood", [bark], parent=self.root, smooth_angle=60, recalc=True, collection=self.col)

  # ---------------------------------------------------------------- assemble
  def build(self):
    self.make_root()
    self.make_materials()
    self.plan()
    self.make_terrain()
    self.make_walls()
    self.make_bastions()
    self.make_palace()
    if self.c["rocks"]:
      self.make_boulders()
      self.make_rocks()
      self.tower_rocks()
    if self.c["trees"]:
      self.make_trees()
    hag = {"hag": lambda V: V[:, 2] - self.terrain(V[:, 0], V[:, 1]) + 100.0}
    self.g["wall"].make(TAG + "walls", [self.M["wall"]], parent=self.root, smooth_angle=30, collection=self.col,
                        attr=hag)
    self.g["palace"].make(TAG + "palace", [self.M["palace"]], parent=self.root, smooth_angle=30, collection=self.col,
                          attr=hag)
    self.g["rock_b"].make(TAG + "boulders", [self.M["boulder"]], parent=self.root,
                          smooth_angle=28 if self.c.get("boulders", "round") == "angular" else 70, collection=self.col)
    tm = self.templates()
    if self.c["rocks"]:
      for k, ob in enumerate(self.rock_templates()):
        tm["rock%d" % k] = ob
    for key, ob in tm.items():
      self.instancer(key, ob)
    ctx = self.ctx

    def fort_ground_z(X, Y):
      """World z of the fort hill at world (X, Y), or -inf off the hill (for modules that run after this one)."""
      X = np.asarray(X, float)
      Y = np.asarray(Y, float)
      dx, dy = X - self.loc[0], Y - self.loc[1]
      x = (self.cyw * dx + self.syw * dy) / self.s
      y = (-self.syw * dx + self.cyw * dy) / self.s
      z = self.terrain(x, y)
      _, _, d_toe = self.bank_lines(x)
      on = (y - self.yw(x) > d_toe) & (x > -210.0) & (x < 300.0)
      return np.where(on, ctx["RIM"] + z * self.s, -np.inf)
    ctx["fort_ground_z"] = fort_ground_z
    n_inst = {k: len(v) for k, v in self.inst.items()}
    print("[fort] built at az %.1f deg, %.1f m; instances %s" % (math.degrees(self.az), self.c["distance"], n_inst))


_STATE = {}


def build(ctx):
  f = Fort(ctx)
  f.build()
  _STATE["fort"] = f


def post(ctx):
  if "fort" in _STATE:
    _STATE["fort"].haze_follow_world()
  tris = 0
  for ob in bpy.data.objects:
    if ob.name.startswith(TAG) and ob.type == "MESH" and not ob.hide_render:
      tris += sum(len(p.vertices) - 2 for p in ob.data.polygons)
  print("[fort] post: %d mesh triangles (before instancing)" % tris)
