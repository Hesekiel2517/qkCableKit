"""Curve access on a Modo mesh.

The polygon walk is the reliable part: it hands back polygon IDs, vertex IDs
and positions, and it is used exactly like this in Modo's own scripts.

Accurate arc length sampling through CurveGroup sits on top of that. If one of
the methods not yet verified from Python fails, the module falls back to
polyline sampling through the vertex positions. For polylines that is exact,
for bezier and B-spline it is an approximation over the control points.

On the output side write_polylines replaces the curve polygons with polylines.
The route via point.New / polygon.New / polygon.Remove / point.Remove follows
Modo's own Python examples (stl_loader.py, modo/meshgeometry.py).
"""

import lx
import lxifc

from . import curve_tree as ct


DEBUG = False

# Remembers which matrix form CurveGroupFromMesh accepts on this Modo build.
# See curve_group().
_WORKING_MATRIX = [None]


def log(msg):
    if DEBUG:
        lx.out("[qkCable Grow] %s" % msg)


# Optional step tracer, installed by the meshop when Trace is on. It writes to
# a file, never to Modo, so it can report the step right before a hang.
TRACE = None


def trace(step):
    if TRACE is not None:
        TRACE(step)


def id4(text):
    """Convert a four character tag into the LXtID4 integer."""
    return ((ord(text[0]) << 24) | (ord(text[1]) << 16) |
            (ord(text[2]) << 8) | ord(text[3]))


def type_name(type_id):
    """LXtID4 back into its four character tag, e.g. CURV or BEZR."""
    try:
        return "".join(chr((type_id >> shift) & 0xFF) for shift in (24, 16, 8, 0))
    except Exception:
        return "????"


def curve_type_ids():
    """IDs of every polygon type we treat as a curve."""
    types = set()
    for name in ("iPTYP_CURVE", "iPTYP_BEZIER", "iPTYP_BEZR", "iPTYP_LINE"):
        value = getattr(lx.symbol, name, None)
        if value is not None:
            types.add(value)
    # B-spline has no entry in the Python symbol table, so build it directly.
    for tag in ("CURV", "BEZR", "BSPL", "LINE"):
        types.add(id4(tag))
    return types


class _CurveVisitor(lxifc.Visitor):
    """Collects every curve polygon of a mesh."""

    def __init__(self, poly, point, types):
        self.poly = poly
        self.point = point
        self.types = types
        self.found = []

    def vis_Evaluate(self):
        try:
            ptype = self.poly.Type()
        except Exception:
            return
        if ptype not in self.types:
            return

        count = self.poly.VertexCount()
        if count < 2:
            return

        verts = []
        positions = []
        for i in range(count):
            vid = self.poly.VertexByIndex(i)
            self.point.Select(vid)
            verts.append(vid)
            positions.append(tuple(self.point.Pos()))

        # Carry the material and part tag along so the polyline ends up with
        # the same material as the curve. Access goes through the accessor's
        # StringTag interface, as in Modo's meshgeometry.py.
        tags = {}
        try:
            reader = lx.object.StringTag(self.poly)
        except Exception:
            reader = None
        if reader is not None:
            for name in ("i_POLYTAG_MATERIAL", "i_POLYTAG_PART",
                         "i_POLYTAG_PICK"):
                tag_type = getattr(lx.symbol, name, None)
                if tag_type is None:
                    continue
                try:
                    value = reader.Get(tag_type)
                except Exception:
                    continue
                if value:
                    tags[tag_type] = value

        self.found.append({
            "poly_id": self.poly.ID(),
            "type": ptype,
            "vertices": verts,
            "positions": positions,
            "marked": False,
            "tags": tags,
        })


def _polyline_samples(positions, count):
    """Points spaced evenly along the arc length of a polyline.

    Returns (samples, total_length, vertex_fractions).
    """
    cumulative = [0.0]
    for i in range(1, len(positions)):
        step = ct.dist2(positions[i - 1], positions[i]) ** 0.5
        cumulative.append(cumulative[-1] + step)
    total = cumulative[-1]

    if total <= 1e-12:
        return list(positions), 0.0, [0.0] * len(positions)

    vertex_fracs = [c / total for c in cumulative]

    samples = []
    seg = 0
    for i in range(count):
        target = (i / float(count - 1)) * total if count > 1 else 0.0
        while seg < len(cumulative) - 2 and cumulative[seg + 1] < target:
            seg += 1
        span = cumulative[seg + 1] - cumulative[seg]
        t = 0.0 if span <= 1e-12 else (target - cumulative[seg]) / span
        samples.append(ct.lerp3(positions[seg], positions[seg + 1], t))
    return samples, total, vertex_fracs


def _identity_matrices():
    """Candidates for the matrix argument of CurveGroupFromMesh."""
    rows = ((1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0))
    flat = tuple(v for row in rows for v in row)
    return (rows, flat)


def curve_group(mesh):
    """Get the CurveGroup for a mesh. Returns None if the API does not work."""
    try:
        svc = lx.service.Mesh()
    except Exception:
        return None
    if not hasattr(svc, "CurveGroupFromMesh"):
        log("CurveGroupFromMesh not present, using the polyline approximation")
        return None

    candidates = _identity_matrices()
    if _WORKING_MATRIX[0] is not None:
        candidates = (_WORKING_MATRIX[0],)

    for matrix in candidates:
        try:
            group = svc.CurveGroupFromMesh(mesh, matrix)
        except Exception as exc:
            log("CurveGroupFromMesh with %d values: %s" % (len(matrix), exc))
            continue
        if group is None:
            continue
        try:
            group = lx.object.CurveGroup(group)
        except Exception:
            pass
        try:
            group.Count()
        except Exception as exc:
            log("CurveGroup has no Count: %s" % exc)
            continue
        # Remember the form that worked. A second attempt with the wrong
        # argument form may hand the binding a buffer that is too short, and
        # that can take Modo down instead of merely failing.
        _WORKING_MATRIX[0] = matrix
        return group
    return None


def _curve_polygon_id(curve):
    """Polygon ID of a curve via the Attributes interface."""
    try:
        attrs = lx.object.Attributes(curve)
        index = attrs.FindIndex("polygon")
        if index < 0:
            return None
    except Exception:
        return None
    for getter in ("ObjectRO", "Value"):
        method = getattr(attrs, getter, None)
        if method is None:
            continue
        try:
            obj = method(index) if getter == "ObjectRO" else method(index, 0)
            return lx.object.Polygon(obj).ID()
        except Exception:
            continue
    return None


def _sample_curve(curve, count):
    """Sample a curve via SetLenFraction. Returns (samples, length) or None."""
    samples = []
    try:
        for i in range(count):
            curve.SetLenFraction(i / float(count - 1) if count > 1 else 0.0)
            samples.append(tuple(curve.Position()))
    except Exception as exc:
        log("SetLenFraction/Position failed: %s" % exc)
        return None
    length = 0.0
    for i in range(1, len(samples)):
        length += ct.dist2(samples[i - 1], samples[i]) ** 0.5
    return samples, length


def _match_by_endpoints(entries, samples, tolerance):
    """Match a curve to a polygon when the polygon ID could not be read."""
    start, end = samples[0], samples[-1]
    tol2 = tolerance * tolerance
    best = None
    for entry in entries:
        positions = entry["positions"]
        d = min(ct.dist2(start, positions[0]) + ct.dist2(end, positions[-1]),
                ct.dist2(start, positions[-1]) + ct.dist2(end, positions[0]))
        if d <= tol2 * 4.0 and (best is None or d < best[0]):
            best = (d, entry)
    return best[1] if best else None


def _vertex_fractions(samples, positions):
    """Arc length fraction of every polygon vertex on the sampled curve.

    Found by exact projection onto the polyline, not via the nearest sample:
    otherwise the sampling raster shows up as an offset in every vertex.

    Modo does not necessarily parameterise a curve in the order of the polygon
    vertices. If it runs the other way, the samples are reversed.

    Returns (fractions, samples), since the samples may have been flipped.
    """
    if len(samples) < 2 or not positions:
        return [0.0] * len(positions), samples

    raw = [ct.closest_on_polyline(pos, samples)[1] for pos in positions]

    rising = sum(1 for i in range(1, len(raw)) if raw[i] > raw[i - 1])
    falling = sum(1 for i in range(1, len(raw)) if raw[i] < raw[i - 1])
    if falling > rising:
        samples = list(reversed(samples))
        raw = [1.0 - f for f in raw]

    # Now that the direction matches, the running maximum only smooths out
    # genuine small outliers, e.g. bezier control points beside the curve.
    fracs = []
    running = 0.0
    for frac in raw:
        running = max(running, min(max(frac, 0.0), 1.0))
        fracs.append(running)
    return fracs, samples


def in_selection_set(tags, name):
    """Does a polygon's PICK tag list the selection set called name?

    Modo stores a polygon's selection sets in one tag, separated by
    semicolons. The comparison ignores case and surrounding spaces.
    """
    if not name:
        return False
    pick_type = getattr(lx.symbol, "i_POLYTAG_PICK", None)
    value = tags.get(pick_type, "") if pick_type is not None else ""
    wanted = name.strip().lower()
    return any(part.strip().lower() == wanted for part in value.split(";"))


def read_polygons(mesh, root_set=None):
    """Run the polygon walk only. Cheap enough for every evaluation.

    root_set names a polygon selection set; polygons in it count as marked.
    This replaces the earlier mark-mode approach: a mesh operation that
    declares selection types gets a selection evaluation attached to every
    evaluation, and that ties the operation to UI selection state. Reading a
    tag off the polygon depends on nothing but the mesh.
    """
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    point = lx.object.Point(mesh.PointAccessor())
    if not poly.test() or not point.test():
        return []
    trace("read: enumerate polygons")
    visitor = _CurveVisitor(poly, point, curve_type_ids())
    poly.Enumerate(lx.symbol.iMARK_ANY, visitor, 0)
    found = visitor.found
    trace("read: %d curve polygons" % len(found))

    if root_set:
        for entry in found:
            entry["marked"] = in_selection_set(entry["tags"], root_set)
    return found


def fingerprint(entries):
    """Fingerprint of the input geometry, used as the cache key.

    Covers every point position so that a changed curve reliably invalidates
    the cache.
    """
    value = hash(len(entries))
    for entry in entries:
        value = hash((value, entry["type"], len(entry["vertices"]),
                      entry["marked"]))
        for pos in entry["positions"]:
            value = hash((value, round(pos[0], 7), round(pos[1], 7),
                          round(pos[2], 7)))
    return value


def build_curves(mesh, entries, sample_count=48, use_curve_group=True,
                 match_tolerance=0.001):
    """Build sampled curves from the polygons that were read.

    This is the expensive part: sample_count positions are evaluated along the
    arc length of every curve.
    """
    if not entries:
        return []
    trace("build: sampling %d curves via CurveGroup" % len(entries))

    by_poly_id = dict((e["poly_id"], e) for e in entries)
    accurate = {}

    if use_curve_group:
        group = curve_group(mesh)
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
                sampled = _sample_curve(curve, sample_count)
                if sampled is None:
                    break
                samples, length = sampled

                entry = by_poly_id.get(_curve_polygon_id(curve))
                if entry is None or entry["poly_id"] in accurate:
                    # Exclude polygons already taken: in a tree, branches
                    # share their endpoints, and without this guard a later
                    # curve can overwrite an earlier assignment.
                    entry = _match_by_endpoints(
                        [e for e in entries if e["poly_id"] not in accurate],
                        samples, match_tolerance)
                if entry is None:
                    continue

                accurate[entry["poly_id"]] = (samples, length)
            log("CurveGroup returned %d of %d curves" % (len(accurate), len(entries)))

    curves = []
    for index, entry in enumerate(entries):
        exact = accurate.get(entry["poly_id"])
        source = "polygon"
        fracs = None
        if exact is not None:
            samples, length = exact
            fracs, samples = _vertex_fractions(samples, entry["positions"])
            offsets = _offsets_for(samples, entry["positions"], fracs)
            worst = max((o[0] * o[0] + o[1] * o[1] + o[2] * o[2]) ** 0.5
                        for o in offsets) if offsets else 0.0
            # Sanity check: the polygon vertices have to sit close to the
            # sampled curve. If they do not, the sampling belongs to a
            # different curve or is unusable, and carrying on with it would
            # produce a curve that never matches the drawn one.
            if worst > max(length * 0.15, 0.002):
                log("sampling does not match polygon %d (deviation %.4f m "
                    "over %.4f m length), falling back to the polygon points"
                    % (index, worst, length))
                fracs = None
            else:
                source = "curve"
        if fracs is None:
            samples, length, fracs = _polyline_samples(entry["positions"],
                                                       sample_count)
        closed = ct.is_closed_by_geometry(samples, length)

        curve = ct.Curve(index, samples, length, closed=closed, marked=entry["marked"])
        curve.poly_id = entry["poly_id"]
        curve.type_name = type_name(entry["type"])
        curve.sampling = source
        curve.entry = index
        curve.vertices = list(zip(entry["vertices"], fracs))
        curve.tags = entry.get("tags", {})
        curves.append(curve)

    return curves


def _offsets_for(samples, positions, fracs):
    """Deviation of every vertex from the sampled curve.

    Zero for a polyline. Used as a sanity measure for the sampling.
    """
    probe = ct.Curve(0, samples, 1.0)
    offsets = []
    for pos, frac in zip(positions, fracs):
        base = probe.pos_at(frac)
        offsets.append((pos[0] - base[0], pos[1] - base[1], pos[2] - base[2]))
    return offsets


class _MapInfoVisitor(lxifc.Visitor):
    """(name, type) per map; errors are caught INSIDE the visitor (Modo
    reports an escaping exception as an unhandled exception)."""

    def __init__(self, maps, types):
        self.maps, self.types, self.found = maps, types, []

    def vis_Evaluate(self):
        try:
            name = self.maps.Name()
            if not name:
                return
            map_type = self.maps.Type()
        except Exception:
            return
        if self.types and map_type not in self.types:
            return
        self.found.append((name, map_type))


def vmap_type_id(kind):
    """Map type ID for 'weight'/'rgb'/'rgba'; symbols as in the TD SDK
    (modo/meshgeometry.py, MeshMaps.__classFromSymbol), ID4 as fallback."""
    sym, tag = {"weight": ("i_VMAP_WEIGHT", "WGHT"),
                "rgb": ("i_VMAP_RGB", "RGB "),
                "rgba": ("i_VMAP_RGBA", "RGBA")}[kind]
    value = getattr(lx.symbol, sym, None)
    return value if value is not None else id4(tag)


def list_maps(mesh, map_types):
    """(name, type) of all maps of the given types; like MeshMaps.__poll in the TD SDK."""
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
        if not maps.test():
            return [], "MeshMapAccessor invalid"
        visitor = _MapInfoVisitor(maps, list(map_types))
        maps.Enumerate(lx.symbol.iMARK_ANY, visitor, 0)
        return list(visitor.found), None
    except Exception as exc:
        return [], "%s: %s" % (type(exc).__name__, exc)


def map_values(mesh, map_type, name, vertex_ids, dim):
    """Values of a map for point IDs: (values, has) or None without the map.
    Same calls as scene_reader._map_values: MeshMap.SelectByName,
    Point.Select, Point.MapValue(map_id, storage)."""
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
        maps.SelectByName(map_type, name)
        map_id = maps.ID()
    except Exception:
        return None
    point = lx.object.Point(mesh.PointAccessor())
    out, has = [], []
    buf = lx.object.storage("f", dim)
    for vid in vertex_ids:
        try:
            point.Select(vid)
            if point.MapValue(map_id, buf):
                out.append(tuple(buf.get()))
                has.append(True)
            else:
                out.append((0.0,) * dim)
                has.append(False)
        except Exception:
            out.append((0.0,) * dim)
            has.append(False)
    return out, has


def weight_maps(mesh, names):
    """Look up, or create, one float vertex map per name.

    An existing map of the same name is reused rather than duplicated, so
    re-evaluating does not pile up CG_Thickness, CG_Thickness2 and so on.
    Returns the list of map IDs, possibly shorter than names if the build
    refuses one.
    """
    if not names:
        return []
    vmap_type = getattr(lx.symbol, "i_VMAP_WEIGHT", None)
    if vmap_type is None:
        log("i_VMAP_WEIGHT is unknown to this build, no weight maps written")
        return []
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
    except Exception as exc:
        log("no MeshMapAccessor: %s" % exc)
        return []

    ids = []
    for name in names:
        map_id = None
        try:
            maps.SelectByName(vmap_type, name)
            map_id = maps.ID()
        except Exception:
            map_id = None
        if map_id is None:
            try:
                map_id = maps.New(vmap_type, name)
            except Exception as exc:
                log("weight map %s could not be created: %s" % (name, exc))
                continue
        ids.append(map_id)
    return ids


def write_polylines(mesh, entries, polylines, weights=None, names=(),
                    extra=None):
    """Replace curve polygons with polylines.

    polylines: list of (positions, tags). A LINE polygon with fresh points is
    created for each. The curve polygons are removed first, then their points
    once PolygonCount() confirms nothing else uses them; a point shared with
    a face stays.

    Two things here are the way they are because of Modo's Playblast viewport,
    found by bisection rather than by reasoning:

    - Points are always created fresh. Reusing the curve's own points inside
      the new polylines (moving them with SetPos) froze the Playblast
      viewport every time; fresh points never did.
    - A point left without a polygon freezes it as well, so removal is not
      optional, and pieces are never emitted so short that the viewport
      would drop them as degenerate (see COLLAPSE_FRACTION).

    weights, if given, holds one value tuple per point of each polyline, in
    the order of names, written onto the points as float vertex maps.

    extra, if given, holds one dict per polyline: map name ->
    (lx map type, list of value tuples, one per point). Existing maps of the
    same name and type are reused, otherwise created -- the write calls are
    the ones the radius map above already uses (SelectByName/New,
    Point.SetMapValue), only with another type, like MeshMaps.addMap /
    VertexMap.__setitem__ in the TD SDK.

    Returns the number of polylines created.
    """
    point = lx.object.Point(mesh.PointAccessor())
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    if not point.test() or not poly.test():
        return 0

    line_type = getattr(lx.symbol, "iPTYP_LINE", None)
    if line_type is None:
        line_type = id4("LINE")

    # The curve polygons go first. Polygons do not own their points.
    trace("write: removing %d old polygons" % len(entries))
    old_points = set()
    for entry in entries:
        old_points.update(entry["vertices"])
        try:
            poly.Select(entry["poly_id"])
            poly.Remove()
        except Exception as exc:
            log("polygon %r could not be removed: %s"
                % (entry["poly_id"], exc))

    trace("write: weight maps" if weights else "write: begin")
    map_ids = weight_maps(mesh, names) if weights else []
    weight_buffer = lx.object.storage("f", 1) if map_ids else None

    extra_ids, extra_buffers = {}, {}
    if extra:
        accessor = None
        try:
            accessor = lx.object.MeshMap(mesh.MeshMapAccessor())
        except Exception as exc:
            log("no MeshMapAccessor for pass-through maps: %s" % exc)
        for per_poly in extra:
            for name, (map_type, rows) in (per_poly or {}).items():
                if name in extra_ids or accessor is None or map_type is None:
                    continue
                map_id = None
                try:
                    accessor.SelectByName(map_type, name)
                    map_id = accessor.ID()
                except Exception:
                    try:
                        map_id = accessor.New(map_type, name)
                    except Exception as exc:
                        log("pass-through map %s could not be created: %s"
                            % (name, exc))
                extra_ids[name] = map_id
                if rows and map_id is not None:
                    dim = len(rows[0])
                    if dim not in extra_buffers:
                        extra_buffers[dim] = lx.object.storage("f", dim)

    created = 0
    for index, (positions, tags) in enumerate(polylines):
        if len(positions) < 2:
            continue
        rows = weights[index] if (map_ids and weights) else None
        per_poly = extra[index] if (extra and index < len(extra)) else None
        plan = []
        if per_poly:
            for name, (map_type, prows) in per_poly.items():
                map_id = extra_ids.get(name)
                if map_id is not None and prows and len(prows) == len(positions):
                    plan.append((map_id, prows, extra_buffers[len(prows[0])]))
        ids = []
        for slot, pos in enumerate(positions):
            vertex_id = point.New(tuple(pos))
            ids.append(vertex_id)
            need_maps = (rows is not None and slot < len(rows)) or plan
            if not need_maps:
                continue
            point.Select(vertex_id)
            if rows is not None and slot < len(rows):
                for map_id, weight in zip(map_ids, rows[slot]):
                    weight_buffer.set((float(weight),))
                    point.SetMapValue(map_id, weight_buffer)
            for map_id, prows, buf in plan:
                buf.set(tuple(float(v) for v in prows[slot]))
                point.SetMapValue(map_id, buf)
        if index == 0:
            trace("write: first polyline, %d points created" % len(ids))
        storage = lx.object.storage("p", len(ids))
        storage.set(ids)
        poly_id = poly.New(line_type, storage, len(ids), 0)
        if tags:
            try:
                poly.Select(poly_id)
                writer = lx.object.StringTag(poly)
                for tag_type, value in tags.items():
                    writer.Set(tag_type, value)
            except Exception as exc:
                log("polygon tag could not be set: %s" % exc)
        created += 1

    # The old points, unless a face still uses them. A point that cannot be
    # verified is left alone: a loose point stalls Playblast, but removing a
    # point a face still uses corrupts the mesh, which is worse.
    trace("write: %d polylines created, removing %d old points"
          % (created, len(old_points)))
    stuck = 0
    for vertex_id in old_points:
        try:
            point.Select(vertex_id)
            if point.PolygonCount() > 0:
                continue
            point.Remove()
        except Exception:
            stuck += 1
    if stuck:
        log("%d old points could not be verified free and were left in "
            "place; Playblast may stall on them" % stuck)
    trace("write: done")
    return created
