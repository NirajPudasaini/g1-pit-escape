"""integrate: glue for the realism modules (ground, pit, wellhead, fort, vegetation) in the final shot files.

List it LAST in SH['pit']['modules']. It fixes interplay between the other modules and checks the shots:
  * camera moves build_scene cannot express: a shot may give 'at_end' (the aim point moves from 'at' to 'at_end',
    e.g. a tilt-up), 'lens_end' (a zoom) and 'ease' (None/'smooth': build_scene's smoothstep; ['out', p]: fast start,
    gentle settle, 1 - (1 - u)^p). build() re-keys that shot's camera, aim empty and lens; it runs before every
    module's post(), so post()-time users of the cameras (vegetation's bush anchor) see the final move.
  * per-shot suns: build_scene keys the world's sky node (sun direction, background strength) on the world node tree,
    whose keys it leaves at Bezier interpolation, so the sky's sun drifts during the shot before a sun change.
    post() makes those keys CONSTANT, like the sun lamp's.
  * camera checks (log only): every camera outside the shaft stays `cam_ground_clear` above the terrain
    (ctx['ground_z'] from the ground module), every camera inside the shaft stays `cam_wall_clear` from the wall
    (the pit shots run close to the wall by design; the pit module keeps its relief off those lenses), and no camera
    comes within `cam_robot_clear` of any robot part (link origins) during its shot.
  * debug (SH['pit']['integrate']['debug_frames'] = [..]): prints where the robot, the props and the fort land on
    screen at those frames.
  * grade (SH['pit']['integrate']['grade']): a film grade in the compositor (scene-linear, before the view transform):
    ASC-CDL slope/offset (warm highlights, teal-leaning shadows), a hue correction that turns the physical sky's blue
    toward the movie's pale teal and lifts the saturation of the warm earth / sandstone / rope hues, optional view
    look. Same grade on every shot.
  * per-shot exposure: a shot may give 'exposure' (EV added to the scene exposure while it runs; CONSTANT keys), e.g.
    to bleach the opening in the look-up shots like the movie.
  * bats: optional warm-brown, backlit-translucent bat material (bats_warm).
  * prop check (log only): closest approach of the well-head props (rope coils, bucket, chain) to the robot's hands
    and to any robot part, over every frame, measured on posed mesh vertices.
It creates no objects; it only edits the bat material if bats_warm is set.
"""

import math

DEFAULTS = dict(
  cam_ground_clear=0.25,
  cam_wall_clear=0.12,
  cam_robot_clear=0.25,
  debug_frames=[],
  grade=None,          # {"look", "slope", "offset", "power", "sky_shift", "sky_sat", "sky_value", "warm_sat", "mask",
                       #  "glow"}; None = off. mask [lo, hi]: the hue correction fades in over this scene-linear
                       #  luminance range (sky and haze only)
  bats_warm=False,     # warm-brown bats whose wings glow when backlit
  prop_hand_clear=0.5, # the prop check flags props closer than this to the robot's hands (m)
)


def _cfg(ctx):
  c = dict(DEFAULTS)
  c.update(ctx["PIT"].get("integrate", {}) or {})
  return c


def _check_cameras(ctx, cfg):
  np = ctx["np"]
  CX, CY, R, RIM = ctx["CX"], ctx["CY"], ctx["R"], ctx["RIM"]
  POS, T2F, F2T = ctx["POS"], ctx["T2F"], ctx["F2T"]
  gz = ctx.get("ground_z")
  worst = []
  for si, s in enumerate(ctx["shots"]):
    t_lo, t_hi = s["t0"], min(s["t1"], ctx["T_SIM_END"])
    if t_hi <= t_lo:
      continue
    p0 = np.array(s["pos"], float)
    p1 = np.array(s.get("pos_end", s["pos"]), float)
    min_g, min_w, min_r = 1e9, 1e9, 1e9
    for u in np.linspace(0.0, 1.0, 41):
      w = u * u * (3 - 2 * u)
      p = (1 - w) * p0 + w * p1
      t = t_lo + u * (t_hi - t_lo)
      rr = math.hypot(p[0] - CX, p[1] - CY)
      if rr < R and p[2] < RIM + 0.5:
        min_w = min(min_w, R - rr)
      elif gz is not None:
        min_g = min(min_g, float(p[2] - np.asarray(gz(np.array([p[0]]), np.array([p[1]])))[0]))
      i = min(int(round(min(t, ctx["T_ANIM_END"]) * ctx["SIM_FPS"])), POS.shape[0] - 1)
      lo = max(0, i - 3)
      d = np.linalg.norm(POS[lo:i + 4] - p, axis=-1).min()
      min_r = min(min_r, float(d))
    msg = "[integrate] shot %d (t %.2f-%.2f): min height over terrain %s, min wall clearance %s, min robot distance %.2f" % (
      si, t_lo, t_hi, "%.2f" % min_g if min_g < 1e8 else "-", "%.2f" % min_w if min_w < 1e8 else "-", min_r)
    bad = (min_g < cfg["cam_ground_clear"]) or (min_w < cfg["cam_wall_clear"]) or (min_r < cfg["cam_robot_clear"])
    print(msg + ("  <-- TOO CLOSE" if bad else ""))
    if bad:
      worst.append(si)
  return worst


def _ease(u, mode):
  """Shot easing: None/'smooth' = build_scene's smoothstep; ['out', p] = fast start, gentle settle (1-(1-u)^p)."""
  if mode is None or mode == "smooth":
    return u * u * (3 - 2 * u)
  if isinstance(mode, (list, tuple)) and mode and mode[0] == "out":
    return 1.0 - (1.0 - u) ** float(mode[1] if len(mode) > 1 else 2.0)
  raise ValueError("unknown ease %r" % (mode,))


def _rekey_moving_shots(ctx):
  """Shots may give 'at_end' (aim point at the end of the shot), 'lens_end' and 'ease'; build_scene only moves the
  camera position with a smoothstep, so re-key the camera, its aim empty and its lens with the requested timing."""
  np, bpy = ctx["np"], ctx["bpy"]
  POS, tk, F2T, T2F = ctx["POS"], ctx["torso_k"], ctx["F2T"], ctx["T2F"]
  for si, s in enumerate(ctx["shots"]):
    if not any(k in s for k in ("at_end", "lens_end", "ease")):
      continue
    aim = bpy.data.objects.get("aim_%d" % si)
    cam = bpy.data.objects.get("cam_%d" % si)
    if aim is None or cam is None:
      continue
    f0 = int(math.ceil(float(T2F(s["t0"]))))
    f1 = int(math.floor(float(T2F(min(s["t1"], ctx["T_SIM_END"])))))
    cf = np.arange(f0 - 2, f1 + 3, dtype=np.float64)
    t_lo, t_hi = s["t0"], min(s["t1"], ctx["T_SIM_END"])
    p0 = np.array(s["pos"], float)
    p1 = np.array(s.get("pos_end", s["pos"]), float)
    a0 = np.array(s["at"], float)
    a1 = np.array(s.get("at_end", s["at"]), float)
    l0 = float(s.get("lens", 32))
    l1 = float(s.get("lens_end", l0))
    wgt = s.get("follow", 0.5)
    cpos, apos, lens = [], [], []
    for fr in cf:
      t = float(np.clip(F2T(fr), t_lo, t_hi))
      u = float(np.clip((t - t_lo) / max(t_hi - t_lo, 1e-6), 0, 1))
      u = _ease(u, s.get("ease"))
      i = min(int(round(min(t, ctx["T_ANIM_END"]) * ctx["SIM_FPS"])), POS.shape[0] - 1)
      cpos.append((1 - u) * p0 + u * p1)
      apos.append((1 - wgt) * ((1 - u) * a0 + u * a1) + wgt * POS[i, tk])
      lens.append((1 - u) * l0 + u * l1)
    cpos, apos = np.array(cpos), np.array(apos)
    ctx["key_channels"](cam, cf, [("location", k, cpos[:, k]) for k in range(3)])
    ctx["key_channels"](aim, cf, [("location", k, apos[:, k]) for k in range(3)])
    if l1 != l0:
      cd = cam.data
      cd.keyframe_insert("lens", frame=float(cf[0]))
      fc = next(f for f in ctx["fcurves_of"](cd) if f.data_path == "lens")
      fc.keyframe_points.clear()
      fc.keyframe_points.add(len(cf))
      co = np.empty(2 * len(cf), np.float32)
      co[0::2] = cf
      co[1::2] = lens
      fc.keyframe_points.foreach_set("co", co)
      fc.keyframe_points.foreach_set("interpolation", np.ones(len(cf), np.int32))
      fc.update()
    print("[integrate] shot %d re-keyed: ease %s, aim %s -> %s%s" % (
      si, s.get("ease", "smooth"), tuple(a0), tuple(a1), ", lens %.0f -> %.0f mm" % (l0, l1) if l1 != l0 else ""))


def _posed_points(ctx, parts=None, per_part=160, step=1):
  """World points on robot parts (decimated mesh vertices posed at every `step`-th sim frame). parts: substrings of
  geom mesh names to keep (None = all)."""
  np = ctx["np"]
  POS, QUAT, geoms = ctx["POS"], ctx["QUAT"], ctx["geoms"]
  rng = np.random.default_rng(3)
  out = []
  for k, ob in enumerate(ctx["robot_objs"]):
    name = geoms[k]["mesh"] if k < len(geoms) else ob.name
    if parts is not None and not any(p in name for p in parts):
      continue
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    if n > per_part:
      co = co[rng.choice(n, per_part, replace=False)]
    q = QUAT[::step, k].astype(np.float64)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Rm = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                   np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                   np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    out.append((POS[::step, k][:, None, :].astype(np.float64) + np.einsum("tij,nj->tni", Rm, co)).reshape(-1, 3))
  return np.vstack(out) if out else np.zeros((0, 3))


def _check_props(ctx, cfg):
  """Closest approach of the well-head props to the robot's hands / any robot part (posed mesh vertices)."""
  np, bpy = ctx["np"], ctx["bpy"]
  from mathutils.kdtree import KDTree
  props = [ob for ob in bpy.data.objects if ob.type == "MESH" and ob.name in ("wellhead_rope", "wellhead_bucket")]
  if not props:
    return
  hands = _posed_points(ctx, parts=("wrist", "hand"))
  body = _posed_points(ctx, per_part=80, step=2)
  for nm, pts in (("hands", hands), ("any part", body)):
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
      kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
    kd.balance()
    for ob in props:
      co = np.empty(len(ob.data.vertices) * 3)
      ob.data.vertices.foreach_get("co", co)
      V = co.reshape(-1, 3) @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
      V = V[:: max(1, len(V) // 20000)]
      d = min(kd.find((float(v[0]), float(v[1]), float(v[2])))[2] for v in V)
      flag = "  <-- TOO CLOSE" if (nm == "hands" and d < cfg["prop_hand_clear"]) else ""
      print("[integrate] props: %s closest to the robot's %s: %.2f m%s" % (ob.name, nm, d, flag))


def _bats_warm(ctx):
  """Warm-brown bats; wings mix in a translucent BSDF so they glow orange when backlit (movie bats_to_light)."""
  mat = ctx["MAT_BAT"]
  nt = mat.node_tree
  bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
  out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
  if bsdf is None or out is None:
    return
  bsdf.inputs["Base Color"].default_value = (0.055, 0.03, 0.02, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.65
  tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
  tr.inputs["Color"].default_value = (0.30, 0.11, 0.045, 1.0)
  mx = nt.nodes.new("ShaderNodeMixShader")
  mx.inputs["Fac"].default_value = 0.35
  nt.links.new(bsdf.outputs["BSDF"], mx.inputs[1])
  nt.links.new(tr.outputs["BSDF"], mx.inputs[2])
  nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])
  print("[integrate] bats: warm brown, translucent wings")


def build(ctx):
  cfg = _cfg(ctx)
  _rekey_moving_shots(ctx)
  _check_cameras(ctx, cfg)
  if cfg.get("bats_warm"):
    _bats_warm(ctx)
  if ctx["task"] == "hero":
    _check_props(ctx, cfg)


def _constant_world_keys(ctx):
  """Per-shot suns: make the sky node / background keys (on the world node tree) CONSTANT like the lamp's."""
  world = ctx["world"]
  nt = world.node_tree
  ad = getattr(nt, "animation_data", None)
  if not ad or not ad.action:
    return 0
  n = 0
  for fc in ctx["fcurves_of"](nt):
    for kp in fc.keyframe_points:
      kp.interpolation = "CONSTANT"
      n += 1
    fc.update()
  return n


def _debug(ctx, cfg):
  frames = [int(f) for f in cfg.get("debug_frames") or [] if f <= ctx["f_end"]]
  if not frames:
    return
  from bpy_extras.object_utils import world_to_camera_view
  bpy, scene, np, V = ctx["bpy"], ctx["scene"], ctx["np"], ctx["Vector"]
  names = [n for n in ("wellhead_bucket", "wellhead_rope", "vegetation_bush_0", "fort_palace", "fort_walls")
           if bpy.data.objects.get(n) is not None]
  old = scene.frame_current
  for f in frames:
    scene.frame_set(f)
    cam = scene.camera
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    pts = np.array([ob.matrix_world.translation[:] for ob in ctx["robot_objs"]])
    sc = np.array([world_to_camera_view(scene, cam, V(p))[:] for p in pts])
    out.append("robot x %.2f..%.2f y %.2f..%.2f" % (sc[:, 0].min(), sc[:, 0].max(), 1 - sc[:, 1].max(), 1 - sc[:, 1].min()))
    for n in names:
      ob = bpy.data.objects[n]
      bb = [ob.matrix_world @ V(c) for c in ob.bound_box]
      c = sum(bb, V((0, 0, 0))) / 8.0
      p = world_to_camera_view(scene, cam, c)
      out.append("%s (%.2f, %.2f)" % (n, p.x, 1 - p.y))
    print("[integrate] frame %d cam %s at %s: %s" % (f, cam.name, tuple(round(v, 2) for v in cam.matrix_world.translation),
                                                      "; ".join(out)))
  scene.frame_set(old)


def _shot_exposure(ctx):
  """Shots with 'exposure' (EV) get scene exposure base + EV while they run (CONSTANT keys on the scene)."""
  scene, T2F = ctx["scene"], ctx["T2F"]
  shots = ctx["shots"]
  if not any("exposure" in s for s in shots):
    return 0
  base = float(scene.view_settings.exposure)
  for si, s in enumerate(shots):
    f0 = 0 if si == 0 else int(math.ceil(float(T2F(s["t0"]))))
    scene.view_settings.exposure = base + float(s.get("exposure", 0.0))
    scene.keyframe_insert("view_settings.exposure", frame=f0)
  scene.view_settings.exposure = base
  n = 0
  for fc in ctx["fcurves_of"](scene):
    if fc.data_path == "view_settings.exposure":
      for kp in fc.keyframe_points:
        kp.interpolation = "CONSTANT"
        n += 1
      fc.update()
  return n


def _set_curve(cm, pts):
  """Replace the points of a CurveMap with pts [(x, y), ...]."""
  while len(cm.points) > 2:
    cm.points.remove(cm.points[-1])
  cm.points[0].location = pts[0]
  cm.points[1].location = pts[-1]
  for x, y in pts[1:-1]:
    cm.points.new(x, y)


def _grade(ctx, cfg):
  g = cfg.get("grade")
  if not g:
    return
  scene = ctx["scene"]
  if g.get("look"):
    try:
      scene.view_settings.look = g["look"]
    except TypeError:
      print("[integrate] grade: look %r not available" % g["look"])
  scene.use_nodes = True
  nt = scene.node_tree
  for n in list(nt.nodes):
    nt.nodes.remove(n)
  rl = nt.nodes.new("CompositorNodeRLayers")
  cdl = nt.nodes.new("CompositorNodeColorBalance")
  cdl.correction_method = "OFFSET_POWER_SLOPE"
  cdl.slope = tuple(g.get("slope", (1.04, 1.0, 0.93)))
  cdl.offset = tuple(g.get("offset", (0.0, 0.0, 0.0)))
  cdl.power = tuple(g.get("power", (1.0, 1.0, 1.0)))
  hc = nt.nodes.new("CompositorNodeHueCorrect")
  sh = float(g.get("sky_shift", -0.12))
  ws = float(g.get("warm_sat", 1.0))
  ss = float(g.get("sky_sat", 1.0))
  sv = float(g.get("sky_value", 1.0))
  H, S, V = hc.mapping.curves[0], hc.mapping.curves[1], hc.mapping.curves[2]
  # Blender evaluates S and V at the already shifted hue: the sky lands near 0.59 + sky_shift
  hs = 0.59 + sh
  _set_curve(H, [(0.0, 0.5), (0.38, 0.5), (0.5, 0.5 + 0.35 * sh), (0.59, 0.5 + sh), (0.667, 0.5 + 0.7 * sh),
                 (0.78, 0.5), (1.0, 0.5)])
  _set_curve(S, [(0.0, 0.5 * (1 + ws) / 2), (0.04, 0.5 * ws), (0.13, 0.5 * ws), (0.2, 0.5), (hs - 0.1, 0.5),
                 (hs - 0.03, 0.5 * ss), (hs + 0.04, 0.5 * ss), (hs + 0.12, 0.5), (0.93, 0.5), (1.0, 0.5 * (1 + ws) / 2)])
  _set_curve(V, [(0.0, 0.5), (hs - 0.1, 0.5), (hs, 0.5 * sv), (hs + 0.12, 0.5), (1.0, 0.5)])
  hc.mapping.update()
  if g.get("mask"):
    # hue / saturation correction only on bright pixels (sky, haze): dark stone and shadows keep their colour
    bw = nt.nodes.new("CompositorNodeRGBToBW")
    mr = nt.nodes.new("CompositorNodeMapRange")
    mr.use_clamp = True
    mr.inputs["From Min"].default_value = float(g["mask"][0])
    mr.inputs["From Max"].default_value = float(g["mask"][1])
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    nt.links.new(cdl.outputs["Image"], bw.inputs["Image"])
    nt.links.new(bw.outputs["Val"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Value"], hc.inputs["Fac"])
  comp = nt.nodes.new("CompositorNodeComposite")
  nt.links.new(rl.outputs["Image"], cdl.inputs["Image"])
  nt.links.new(cdl.outputs["Image"], hc.inputs["Image"])
  last = hc.outputs["Image"]
  if g.get("glow", 0.0) > 0.0:
    gl = nt.nodes.new("CompositorNodeGlare")
    gl.glare_type = "FOG_GLOW"
    gl.quality = "MEDIUM"
    try:
      gl.inputs["Threshold"].default_value = float(g.get("glow_threshold", 1.0))
      gl.inputs["Strength"].default_value = float(g["glow"])
      gl.inputs["Size"].default_value = float(g.get("glow_size", 0.6))
    except KeyError:
      gl.threshold = float(g.get("glow_threshold", 1.0))
      gl.mix = float(g["glow"]) - 1.0
      gl.size = 8
    nt.links.new(last, gl.inputs["Image"])
    last = gl.outputs["Image"]
  nt.links.new(last, comp.inputs["Image"])
  scene.render.use_compositing = True
  print("[integrate] grade: look %s, slope %s offset %s, sky hue shift %.3f, sky sat x%.2f, warm sat x%.2f, glow %s" % (
    scene.view_settings.look, tuple(round(v, 3) for v in cdl.slope), tuple(round(v, 4) for v in cdl.offset), sh, ss, ws,
    g.get("glow", 0.0)))


def post(ctx):
  cfg = _cfg(ctx)
  n = _constant_world_keys(ctx)
  if n:
    print("[integrate] post: %d sky/background keys set to CONSTANT (per-shot suns no longer drift)" % n)
  ne = _shot_exposure(ctx)
  if ne:
    print("[integrate] post: per-shot exposure keys %d (base %.2f EV)" % (ne, float(ctx["scene"].view_settings.exposure)))
  _grade(ctx, cfg)
  _debug(ctx, cfg)
