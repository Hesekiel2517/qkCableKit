# -*- coding: utf-8 -*-
"""Scene reading for qk.cable.simulate. The only place with Modo access
during a bake; hands plain numpy data to the qkcable package.

Patterns used:
  * World matrix at a time: lx.object.Locator(item).WorldTransform(
    ChannelRead) with scene.Channels(None, t). Row convention
    p_world = p_local @ M3 + pos.
  * Base mesh without the stack: MeshProvider.meshFromMeshChannel(item, 'read').
  * Instance -> source: itemGraph('source').forward().
  * Op -> mesh: graph 'deformers', forward(). If that fails, a co-selected
    mesh counts.
  * Bounding box: mesh.BoundingBox(iMARK_ANY); points: PointCount,
    SelectByIndex, Pos.
  * Channel value at a time: modo Channel.get(time=t).
"""

import lx
import modo
import numpy as np
from modo.meshgeometry import MeshProvider

from . import meshio

OP_TYPE = "qkcablesim"
MAX_PIN_POINTS = 300000


def log(msg):
    meshio.log(msg)


def lx_item(item):
    return getattr(item, "internalItem", item)


_XFRM_NOTE = [False]


def _from_channel(raw, chan_read):
    """Channel worldMatrix via ChannelRead.ValueObj -> Matrix.Get4(). Row
    form with the translation in row 3."""
    idx = raw.ChannelLookup("worldMatrix")
    m = lx.object.Matrix(chan_read.ValueObj(raw, idx)).Get4()
    m = np.array([list(r) for r in m], dtype=float)
    return m[:3, :3].copy(), m[3, :3].copy()


def _from_locator(raw, chan_read):
    """Locator.WorldTransform.

    The 3x3 matrix comes in column convention (p_world = M p) and is
    TRANSPOSED here to match the kit's row convention (untransposed, the
    cable rotates the wrong way). The 4x4 from Get4() is row convention --
    that is how Foundry's TD SDK multiplies (modo/mathutils.py,
    _matrix_vectorMultiply)."""
    m3, pos = lx.object.Locator(raw).WorldTransform(chan_read)
    return (np.array([list(m3[0]), list(m3[1]), list(m3[2])], dtype=float).T,
            np.array([pos[0], pos[1], pos[2]], dtype=float))


def world_xfrm(item, t):
    """(M3, pos) of the item at time t in seconds.

    The worldMatrix channel is authoritative; the locator path is the
    fallback and a cross-check. If both disagree, the log says so ONCE.
    """
    raw = lx_item(item)
    scene = raw.Context()
    chan_read = lx.object.ChannelRead(scene.Channels(None, t))
    a = b = None
    try:
        a = _from_channel(raw, chan_read)
    except Exception as exc:
        if not _XFRM_NOTE[0]:
            log("worldMatrix channel not readable (%s), using WorldTransform." % exc)
    try:
        b = _from_locator(raw, chan_read)
    except Exception as exc:
        if a is None:
            raise
    if a is not None and b is not None and not _XFRM_NOTE[0]:
        if np.abs(a[0] - b[0]).max() > 1e-6 or np.abs(a[1] - b[1]).max() > 1e-6:
            same_t = np.abs(a[0] - b[0].T).max() < 1e-6
            log("The two ways of reading the world matrix disagree (%s). Using "
                "the worldMatrix channel."
                % ("they are transposed to each other" if same_t
                   else "difference %.3g" % np.abs(a[0] - b[0]).max()))
            _XFRM_NOTE[0] = True
    if a is None:
        _XFRM_NOTE[0] = True
    return a if a is not None else b


def describe_motion(poses):
    """Rotation angle (degrees) and travel (m) between first and last pose."""
    (Ma, pa), (Mb, pb) = poses[0], poses[-1]
    try:
        rel = np.linalg.inv(Ma) @ Mb
    except np.linalg.LinAlgError:
        return 0.0, float(np.linalg.norm(pb - pa))
    scale = max(np.cbrt(abs(np.linalg.det(rel))), 1e-12)
    cos = np.clip((np.trace(rel / scale) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos))), float(np.linalg.norm(pb - pa))


def selected_op_and_mesh(op_type=OP_TYPE):
    """The selected op (Cable Sim or Cable Geometry) and the mesh it sits on."""
    scene = modo.Scene()
    ops = [i for i in scene.selected if i.type == op_type]
    if not ops:
        return None, None, "No %s op selected." % (
            "Cable Sim" if op_type == OP_TYPE else "Cable Geometry")
    op = ops[0]
    mesh = None
    try:
        for other in modo.ItemGraph(op, "deformers").forward():
            if other.type == "mesh":
                mesh = other
                break
    except Exception as exc:
        log("graph 'deformers' not readable: %s" % exc)
    if mesh is None:
        meshes = [i for i in scene.selected if i.type == "mesh"]
        if meshes:
            mesh = meshes[0]
    if mesh is None:
        return op, None, ("Could not find the mesh of the op. Please select the "
                          "op AND the cable mesh together.")
    return op, mesh, None


def base_mesh(item):
    return MeshProvider.meshFromMeshChannel(lx_item(item), "read")


def evaluated_mesh(item):
    """The evaluated mesh (with mesh ops): MeshProvider.meshFromMeshChannel(
    item, 'deformed'). Only from commands, never from an evaluation or a UI
    callback."""
    return MeshProvider.meshFromMeshChannel(lx_item(item), "deformed")


RADIUS_MAP = "cable_radius"      # weight map, value in millimetres (default name)
GOAL_MAP = "cable_goal"          # relative morph map (default name)
STIFFNESS_MAP = "cable_stiffness"  # weight map, stiffness factor (100 % = 1)


def map_names(radius=None, goal=None, stiffness=None):
    """Names of the input maps, empty/None = default. The names are string
    channels on the op (radiusMapName etc.), passed in by qk.cable.simulate."""
    return {"radius": (radius or "").strip() or RADIUS_MAP,
            "goal": (goal or "").strip() or GOAL_MAP,
            "stiffness": (stiffness or "").strip() or STIFFNESS_MAP}


MAP_NOTES = []          # plain text on why a map was (not) read; the command logs it


def _note(text):
    if text not in MAP_NOTES:
        MAP_NOTES.append(text)


HOW_TO_SET = ("To set it: disable the Cable Sim op in the mesh ops list (otherwise you "
              "only see its output), select points of the drawn curves, paint weight map "
              "'%s' with the radius in mm (500 %% = 5 mm), enable the op again.")


def _map_values(mesh, map_type_symbol, name, vertex_ids, dim, missing_note=None):
    """Values of a vertex map for the given point IDs, or None if the map does
    not exist. Calls as in the TD SDK (modo/meshgeometry.py):
    MeshMap.SelectByName, Point.Select, Point.MapValue(map_id, storage)."""
    vtype = getattr(lx.symbol, map_type_symbol, None)
    if vtype is None:
        _note("Map '%s': symbol %s is missing in this build." % (name, map_type_symbol))
        return None
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
        maps.SelectByName(vtype, name)
        map_id = maps.ID()
    except Exception as exc:
        if missing_note != "-":
            _note(missing_note or ("Map '%s' not found (%s). The name must match exactly, "
                                   "and the map must be in the cable mesh." % (name, exc)))
        return None
    point = lx.object.Point(mesh.PointAccessor())
    out = np.zeros((len(vertex_ids), dim))
    has = np.zeros(len(vertex_ids), dtype=bool)
    errors = 0
    for i, vid in enumerate(vertex_ids):
        try:
            point.Select(vid)
            buf = lx.object.storage("f", dim)
            if point.MapValue(map_id, buf):
                out[i] = buf.get()
                has[i] = True
        except Exception as exc:
            errors += 1
            last = exc
    if errors:
        _note("Map '%s': %d read error(s), last one: %s" % (name, errors, last))
    return out, has


def curve_extras(mesh, entry, n_points, default_radius, names=None):
    """Radius (m) and goal offset (n_points,3) of a curve from its maps.

    Radius: mean of the values > 0 of `cable_radius` (mm) over the control
    points, otherwise the Radius channel. Goal: the morph offset of the
    control points, interpolated onto the particles along the chord length."""
    names = names or map_names()
    r_name, g_name = names["radius"], names["goal"]
    radius = default_radius
    delta = np.zeros((n_points, 3))
    if entry is None:
        return radius, delta, False
    got = _map_values(mesh, "i_VMAP_WEIGHT", r_name, entry["vertices"], 1,
                      missing_note=("The drawn curves have no weight map '%s': all use "
                                    "the Radius channel (%.1f mm). " + HOW_TO_SET)
                      % (r_name, 1e3 * default_radius, r_name))
    if got is not None:
        values = got[0][got[1], 0]
        positive = values[values > 0.0]
        if len(positive):
            # Points with 0 % do not count: they would pull the mean down, and
            # a radius that is too small makes the bake very slow.
            mm = float(positive.mean())
            radius = mm / 1000.0
            _note("Map '%s', curve with %d points: radius %.3f mm"
                  % (r_name, len(entry["vertices"]), mm))
        else:
            _note("Map '%s' found, but a curve with %d points has no value above 0 "
                  "in it: it uses the Radius channel (%.1f mm)."
                  % (r_name, len(entry["vertices"]), 1e3 * default_radius))
    got = _map_values(mesh, "i_VMAP_MORPH", g_name, entry["vertices"], 3)
    has_goal = False
    if got is not None and np.any(got[1]) and len(entry["positions"]) >= 2:
        ctrl = np.array(entry["positions"], dtype=float)
        chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1))])
        if chord[-1] > 0:
            sigma = chord / chord[-1]
            u = np.linspace(0.0, 1.0, n_points)
            for c in range(3):
                delta[:, c] = np.interp(u, sigma, got[0][:, c])
            has_goal = bool(np.abs(delta).max() > 0.0)
    return radius, delta, has_goal


def curve_stiffness(mesh, entry, names=None):
    """Stiffness factor of a curve from the weight map cable_stiffness: mean
    of the values > 0 over its control points (Modo shows 100 % for 1),
    otherwise 1.

    Bending stiffness grows with r^4 and all cables share one material, so a
    4 mm sheath would be 120 times stiffer than a 1.2 mm wire -- a real
    sheath is a hose, more like 10 to 30 times. The map sets this per curve."""
    if entry is None:
        return 1.0
    s_name = (names or map_names())["stiffness"]
    got = _map_values(mesh, "i_VMAP_WEIGHT", s_name, entry["vertices"], 1,
                      missing_note="-")
    if got is None:
        return 1.0
    values = got[0][got[1], 0]
    positive = values[values > 0.0]
    if not len(positive):
        return 1.0
    f = float(positive.mean())
    _note("Map '%s', curve with %d points: stiffness x %.2f" % (s_name, len(entry["vertices"]), f))
    return f


def read_cables(mesh_item, radius, segment_factor=3.0, names=None):
    """Drawn curves as resampled polylines in the LOCAL space of the cable
    item. List of dicts: points, tags, radius, delta, has_goal, source,
    n_sources.

    source is the index of the matched polygon in the order of
    meshio.read_polygons (-1 = none), n_sources the number of these polygons.
    The op sees exactly this order again during playback; the CurveGroup
    counter would be a different one."""
    del MAP_NOTES[:]
    names = names or map_names()
    mesh = base_mesh(mesh_item)
    entries = meshio.read_polygons(mesh, with_positions=True)
    if not entries:
        return []
    by_id = {e["poly_id"]: e for e in entries}
    index_of = {e["poly_id"]: k for k, e in enumerate(entries)}
    out, used = [], set()
    group = meshio.curve_group(mesh)
    count = 0
    if group is not None:
        try:
            count = group.Count()
        except Exception:
            count = 0
    for i in range(count):
        try:
            curve = lx.object.Curve(group.ByIndex(i))
        except Exception:
            continue
        coarse = meshio.sample_curve(curve, 64)
        if coarse is None:
            break
        pid = meshio.curve_polygon_id(curve)
        entry = by_id.get(pid)
        if entry is None:
            # Curve -> polygon via the "polygon" attribute does not work in
            # Python, so match by geometry: the polygon whose first and last
            # control points lie closest to the ends of the sampled curve.
            a, b = np.array(coarse[0]), np.array(coarse[-1])
            best = None
            for e in entries:
                if e["poly_id"] in used or len(e["positions"]) < 2:
                    continue
                p0, p1 = np.array(e["positions"][0]), np.array(e["positions"][-1])
                d = min(np.linalg.norm(a - p0) + np.linalg.norm(b - p1),
                        np.linalg.norm(a - p1) + np.linalg.norm(b - p0))
                if best is None or d < best[0]:
                    best = (d, e)
            if best is not None:
                entry = best[1]
            else:
                _note("Curve %d: no polygon could be matched -- radius map, goal and tags "
                      "of this curve are not read." % i)
        if entry is not None:
            used.add(entry["poly_id"])
        r_curve, _d, _g = curve_extras(mesh, entry, 2, radius, names)
        length = float(np.linalg.norm(np.diff(np.array(coarse), axis=0), axis=1).sum())
        n = int(np.clip(round(length / (segment_factor * r_curve)), 8, 400))
        fine = meshio.sample_curve(curve, n + 1)
        if fine is None:
            break
        r_curve, delta, has_goal = curve_extras(mesh, entry, n + 1, radius, names)
        fine = np.array(fine, dtype=float)
        if entry is not None and len(entry["positions"]) >= 2:
            # B-splines stop short of their end vertices: pin the ends so
            # snapped junctions meet exactly (same as Cable Geometry).
            from qkcable.geo import inputs as geo_inputs
            c0 = np.array(entry["positions"][0], dtype=float)
            c1 = np.array(entry["positions"][-1], dtype=float)
            if (np.linalg.norm(fine[0] - c0) + np.linalg.norm(fine[-1] - c1)
                    > np.linalg.norm(fine[0] - c1) + np.linalg.norm(fine[-1] - c0)):
                c0, c1 = c1, c0
            span = max(1, int(round(n / max(len(entry["positions"]) - 1, 1))))
            fine = geo_inputs.pin_ends(fine, c0, c1, span)
        out.append({"points": fine,
                    "tags": entry["tags"] if entry else {},
                    "radius": r_curve, "delta": delta, "has_goal": has_goal,
                    "stiffness": curve_stiffness(mesh, entry, names),
                    "source": index_of[entry["poly_id"]] if entry else -1,
                    "n_sources": len(entries)})
    if not out:
        # Fallback: the polygon points themselves, resampled evenly by arc
        # length. Only an approximation for Bezier/B-spline.
        from qkcable import graph
        log("Curve API not usable, resampling the polygon points.")
        for k, e in enumerate(entries):
            pts = np.array(e["positions"], dtype=float)
            if len(pts) >= 2:
                r_curve, _d, _g = curve_extras(mesh, e, 2, radius, names)
                fine = graph.resample_polyline(pts, segment_factor * r_curve)
                r_curve, delta, has_goal = curve_extras(mesh, e, len(fine), radius, names)
                out.append({"points": fine, "tags": e["tags"], "radius": r_curve,
                            "delta": delta, "has_goal": has_goal,
                            "stiffness": curve_stiffness(mesh, e, names),
                            "source": k, "n_sources": len(entries)})
    return out


def pin_candidates(cable_item, t_open):
    """All mesh items and mesh instances except the cable, as
    (name, bbox_min, bbox_max, M3, pos, loader, item)."""
    scene = modo.Scene()
    items = list(scene.items("mesh", superType=False))
    try:
        items += list(scene.items("meshInst", superType=False))
    except Exception:
        pass
    out = []
    for item in items:
        if item.id == cable_item.id:
            continue
        source = item
        try:
            fwd = item.itemGraph("source").forward()
            if fwd:
                source = fwd[0]
        except Exception:
            pass
        try:
            mesh = base_mesh(source)
            if mesh.PointCount() == 0:
                continue
            lo, hi = mesh.BoundingBox(lx.symbol.iMARK_ANY)
            M3, pos = world_xfrm(item, t_open)
        except Exception as exc:
            log("%s skipped: %s" % (item.name, exc))
            continue

        def load(_source=source, _name=item.name):
            m = base_mesh(_source)
            n = m.PointCount()
            if n > MAX_PIN_POINTS:
                log("%s has %d points and is not read for the pin search "
                    "(limit %d)." % (_name, n, MAX_PIN_POINTS))
                return None
            point = lx.object.Point(m.PointAccessor())
            pts = np.empty((n, 3))
            for k in range(n):
                point.SelectByIndex(k)
                pts[k] = point.Pos()
            return pts

        out.append((item.name, tuple(lo), tuple(hi), M3, pos, load, item))
    return out


def transform_or_none(item, t=0.0):
    """(M3, pos) of the item or None if it has no world matrix. Same two ways
    as world_xfrm, but silent: only tests whether a selected item can serve
    as a pin part (locators and the like)."""
    raw = lx_item(item)
    try:
        chan_read = lx.object.ChannelRead(raw.Context().Channels(None, t))
    except Exception:
        return None
    for reader in (_from_channel, _from_locator):
        try:
            return reader(raw, chan_read)
        except Exception:
            continue
    return None


def items_by_id(ids):
    """Items for idents, for pin parts that are not meshes.

    Way 1: scene.items('locator', superType=True) -- all items with locator
    as supertype (locators, groups, meshes, cameras).
    Way 2 for the rest: scene.ItemLookupIdent(ident); modo.Scene passes the
    call through to the lx scene object, modo.Item accepts an lx.object.Item.
    What neither finds is missing from the result; the caller reports it."""
    want = [i for i in ids if i]
    found = {}
    scene = modo.Scene()
    try:
        for item in scene.items("locator", superType=True):
            if item.id in want:
                found[item.id] = item
    except Exception as exc:
        log("scene.items('locator', superType=True) failed: %s" % exc)
    for ident in want:
        if ident in found:
            continue
        try:
            raw = scene.ItemLookupIdent(ident)
            if raw is not None:
                item = modo.Item(raw)
                if item.id == ident:
                    found[ident] = item
        except Exception as exc:
            log("Pin part %s not found (%s)." % (ident, exc))
    return [found[i] for i in want if i in found]


def transform_candidates(items, cable_item, t_open):
    """Pin candidates for items WITHOUT a mesh (locator, group, null). Same
    form as pin_candidates: (name, bbox_min, bbox_max, M3, pos, loader, item).
    The box is a point at the item centre; the exit direction rotates with
    the item because pins.make_pose_fn carries the pinned segments along."""
    out = []
    for item in items:
        if item.id == cable_item.id:
            continue
        pose = transform_or_none(item, t_open)
        if pose is None:
            log("%s has no world matrix and cannot be a pin part." % item.name)
            continue
        zero = (0.0, 0.0, 0.0)
        out.append((item.name, zero, zero, pose[0], pose[1], None, item))
    return out


def sample_times(t_closed, t_open, n_samples, driver=None, fps=None):
    """Times t_k for p_k = k/N. Without a driver linear in time. With a
    driver (item, channel name) evenly spaced in the driver value.
    Returns (times, value at start, value at end, error); fps only for frame
    numbers in error messages."""
    N = int(n_samples)
    if driver is None:
        return [t_closed + (t_open - t_closed) * k / N for k in range(N + 1)], 0.0, 1.0, None
    item, chan_name = driver
    try:
        chan = item.channel(chan_name)
    except Exception:
        chan = None
    if chan is None:
        return None, 0.0, 1.0, "Driver channel '%s' not found." % chan_name

    # Every channel query at time t evaluates the scene (chan.get(time=t)),
    # possibly including this kit's own Python mesh ops. A bisection needed
    # thousands of evaluations and could crash Modo. So: ONE dense grid (257
    # values), inverted by interpolation (the channel is strictly monotonic,
    # so np.interp is exact up to the grid).
    def value(t):
        return float(chan.get(time=t))

    M = 256
    grid = [t_closed + (t_open - t_closed) * i / float(M) for i in range(M + 1)]
    try:
        probe = np.array([value(t) for t in grid], dtype=float)
    except Exception as exc:
        return None, 0.0, 1.0, ("Driver channel '%s' could not be read as a number "
                                "(%s). Integer channels with text hints return the "
                                "hint text; please use a float channel."
                                % (chan_name, exc))
    steps = np.diff(probe)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        # Tell the user WHERE the channel reverses or stands still, and which
        # section would be the longest strictly monotonic one -- as a
        # suggestion for Start/End Frame.
        def fmt(t):
            return ("Frame %.1f" % (t * fps)) if fps else ("%.2f s" % t)

        sign = np.sign(steps)
        trouble = []
        if sign[0] == 0:
            trouble.append("stands still from %s" % fmt(grid[0]))
        for i in range(1, len(sign)):
            if sign[i] != sign[i - 1] and len(trouble) < 4:
                kind = ("stands still" if sign[i] == 0 else
                        "moves again" if sign[i - 1] == 0 else "reverses")
                trouble.append("%s from %s" % (kind, fmt(grid[i])))
        best_lo = best_hi = lo = 0
        for i in range(1, len(sign) + 1):
            if i == len(sign) or sign[i] != sign[lo] or sign[i] == 0:
                if sign[lo] != 0 and i - lo > best_hi - best_lo:
                    best_lo, best_hi = lo, i
                lo = i
        hint = ""
        if best_hi > best_lo:
            hint = (" Longest strictly monotonic section: %s to %s -- put "
                    "Start/End Frame there; afterwards any motion can be "
                    "played back, also backwards."
                    % (fmt(grid[best_lo]), fmt(grid[best_hi])))
        return None, 0.0, 1.0, ("The driver does not change strictly "
                                "monotonically between the two frames (%s).%s"
                                % ("; ".join(trouble) or "direction changes",
                                   hint))
    d0, d1 = float(probe[0]), float(probe[-1])
    p_sorted = probe if d1 > d0 else probe[::-1]
    g_sorted = np.asarray(grid) if d1 > d0 else np.asarray(grid)[::-1]
    want = d0 + (d1 - d0) * np.arange(N + 1) / float(N)
    times = np.interp(want, p_sorted, g_sorted).tolist()
    return times, d0, d1, None


def read_triangles(source_item, max_polys=4000000):
    """Triangles of a mesh in local space: (V (n,3), F (m,3)).

    Calls as in the TD SDK (modo/meshgeometry.py): PointCount, SelectByIndex,
    Pos; PolygonCount, SelectByIndex, GenerateTriangles, TriangleByIndex;
    Point.Select(id) and Index() to get from point ID to index.
    Curves and lines do not count as surfaces.
    """
    mesh = base_mesh(source_item)
    n = mesh.PointCount()
    point = lx.object.Point(mesh.PointAccessor())
    V = np.empty((n, 3))
    index_of = {}
    for i in range(n):
        point.SelectByIndex(i)
        V[i] = point.Pos()
        try:
            index_of[point.ID()] = i
        except Exception:
            index_of = None
            break
    if index_of is None:            # without ID(): slow way via Select/Index
        for i in range(n):
            point.SelectByIndex(i)
            V[i] = point.Pos()
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    skip = meshio.curve_type_ids() | {meshio.id4("LINE")}
    F = []
    count = mesh.PolygonCount()
    if count > max_polys:
        log("%d polygons: too large, not read as a collider." % count)
        return V, np.zeros((0, 3), dtype=np.intp)
    for i in range(count):
        poly.SelectByIndex(i)
        if poly.Type() in skip:
            continue
        for k in range(poly.GenerateTriangles()):
            ids = poly.TriangleByIndex(k)
            if index_of is not None:
                F.append((index_of[ids[0]], index_of[ids[1]], index_of[ids[2]]))
            else:
                tri = []
                for pid in ids:
                    point.Select(pid)
                    tri.append(int(point.Index()))
                F.append(tuple(tri))
    return V, np.array(F, dtype=np.intp).reshape(-1, 3)


_TRI_CACHE = {}


def read_triangles_cached(source_item):
    """Read triangles only once per source mesh. Instances share their source
    mesh, and a second bake in the same session reads nothing at all. Key:
    item ID plus point and polygon count (a changed mesh is read again)."""
    mesh = base_mesh(source_item)
    key = (source_item.id, mesh.PointCount(), mesh.PolygonCount())
    hit = _TRI_CACHE.get(source_item.id)
    if hit is not None and hit[0] == key:
        return hit[1], hit[2]
    V, F = read_triangles(source_item)
    _TRI_CACHE[source_item.id] = (key, V, F)
    return V, F


def box_corners(lo, hi):
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])])
