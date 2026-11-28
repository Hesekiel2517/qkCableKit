# -*- coding: utf-8 -*-
"""Mesh access for the kit's mesh ops.

Order and form of the calls matter here -- they were found by bisection
against a playblast freeze:

  * Polylines are ALWAYS built from fresh points. Reusing points of a removed
    polygon in a new one froze the playblast viewport.
  * No point without a polygon: old points are removed as soon as
    PolygonCount() reports zero. What cannot be checked stays.

Only curve types count as a source for Cable Sim (not LINE -- otherwise the
output of a second Cable Sim op would become input again).

Reading curves (CurveGroupFromMesh, SetLenFraction, the curve/polygon
matching) follows what we learned from Taz (Yoshiaki Tazaki) and his
CurveToPolyline plug-in: https://github.com/tazee/CurveToPolyline -- thanks!
"""

import lx
import lxifc

# Output of Cable Sim. It must never share its name with the input map: the
# viewport shows the op's output, and painting on it would have no effect.
RADIUS_MAP = "cable_sim_radius"
INPUT_RADIUS_MAP = "cable_radius"    # input: on the drawn curves, value in mm
NORMAL_MAP = "cable_normal"      # RGB map with raw values -1..1


def log(msg):
    try:
        lx.out("[qkCable] %s" % msg)
    except Exception:
        pass


def id4(text):
    """Four characters into the LXtID4 integer."""
    return ((ord(text[0]) << 24) | (ord(text[1]) << 16) |
            (ord(text[2]) << 8) | ord(text[3]))


def curve_type_ids():
    types = set()
    for name in ("iPTYP_CURVE", "iPTYP_BEZIER", "iPTYP_BEZR"):
        value = getattr(lx.symbol, name, None)
        if value is not None:
            types.add(value)
    # B-Spline is missing from the Python symbol table.
    for tag in ("CURV", "BEZR", "BSPL"):
        types.add(id4(tag))
    return types


class _CurveVisitor(lxifc.Visitor):
    """Collects every curve polygon of a mesh."""

    def __init__(self, poly, types, point=None):
        self.poly = poly
        self.point = point
        self.types = types
        self.found = []
        self.errors = 0

    def vis_Evaluate(self):
        # Never let an exception escape the callback: Modo would report it as
        # an "Unhandled exception".
        try:
            self._visit()
        except Exception:
            self.errors += 1

    def _visit(self):
        try:
            ptype = self.poly.Type()
        except Exception:
            return
        if ptype not in self.types:
            return
        count = self.poly.VertexCount()
        if count < 2:
            return
        verts = [self.poly.VertexByIndex(i) for i in range(count)]
        positions = []
        if self.point is not None:
            for vid in verts:
                self.point.Select(vid)
                positions.append(tuple(self.point.Pos()))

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

        self.found.append({"poly_id": self.poly.ID(), "vertices": verts,
                           "positions": positions, "tags": tags, "type": ptype})


def read_polygons(mesh, with_positions=False):
    """Only the polygon pass. Cheap enough for every evaluation.
    with_positions: also read the vertex positions (needed by the bake)."""
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    if not poly.test():
        return []
    point = lx.object.Point(mesh.PointAccessor()) if with_positions else None
    visitor = _CurveVisitor(poly, curve_type_ids(), point)
    poly.Enumerate(lx.symbol.iMARK_ANY, visitor, 0)
    return visitor.found


def vmap_type(kind):
    """Map type ID: 'weight', 'rgb', 'rgba'. i_VMAP_RGB and i_VMAP_RGBA are
    what the TD SDK uses itself (modo/meshgeometry.py,
    MeshMaps.__classFromSymbol); the ID4 is only the fallback."""
    sym, tag = {"weight": ("i_VMAP_WEIGHT", "WGHT"), "rgb": ("i_VMAP_RGB", "RGB "),
                "rgba": ("i_VMAP_RGBA", "RGBA")}[kind]
    value = getattr(lx.symbol, sym, None)
    return value if value is not None else id4(tag)


def _vertex_map(mesh, map_type, name, what="Map"):
    """Reuse an existing map of the same name and type, otherwise create it.
    SelectByName/ID/New as for the weight map; for RGB the same call with
    another type, as in the TD SDK (MeshMaps.addMap: New(type, name);
    VertexMap.__setitem__: SetMapValue)."""
    if map_type is None:
        log("%s %s: map type unknown in this build" % (what, name))
        return None
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
    except Exception as exc:
        log("no MeshMapAccessor: %s" % exc)
        return None
    try:
        maps.SelectByName(map_type, name)
        return maps.ID()
    except Exception:
        pass
    try:
        return maps.New(map_type, name)
    except Exception as exc:
        log("%s %s could not be created: %s" % (what, name, exc))
        return None


def _weight_map(mesh, name):
    """Reuse an existing map of the same name, otherwise create it."""
    vtype = getattr(lx.symbol, "i_VMAP_WEIGHT", None)
    if vtype is None:
        log("i_VMAP_WEIGHT is unknown in this build, no weight map")
        return None
    return _vertex_map(mesh, vtype, name, "Weight Map")


class _MapInfoVisitor(lxifc.Visitor):
    """Collects (name, type) of the maps MeshMap.Enumerate visits. As in the
    TD SDK (modo/meshgeometry.py, MeshMaps.__poll / QueryMapsVisitor): inside
    the visitor the accessor sits on the current map, Name() and Type() read
    it, maps without a name are skipped, the type is filtered HERE."""

    def __init__(self, maps, types):
        self.maps = maps
        self.types = types
        self.found = []
        self.skipped = 0

    def vis_Evaluate(self):
        # Name() raises RuntimeError "bad result: FAILED" for some maps. An
        # exception escaping this callback is reported by Modo as "Unhandled
        # exception" -- a try around Enumerate is too late. So catch it HERE.
        try:
            name = self.maps.Name()
            if not name:
                return
            map_type = self.maps.Type()
        except Exception:
            self.skipped += 1
            return
        if self.types and map_type not in self.types:
            return
        self.found.append((name, map_type))


def list_maps(mesh, map_types):
    """(name, type) of all maps of the given types; returns (list, error).
    Called like MeshMaps.__poll in the TD SDK: Enumerate(iMARK_ANY, visitor, 0)
    over all maps. On failure the error text is returned and the op reports
    it once -- only the colours are missing then."""
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
        if not maps.test():
            return [], "MeshMapAccessor invalid"
        visitor = _MapInfoVisitor(maps, list(map_types))
        maps.Enumerate(lx.symbol.iMARK_ANY, visitor, 0)
        return list(visitor.found), None
    except Exception as exc:
        return [], "%s: %s" % (type(exc).__name__, exc)


def map_medians(mesh, map_type, name, dim, vertex_lists):
    """Median per point list over the points that have a value in the map.
    A list with one tuple (dim values) or None per point list.
    Calls as in scene_reader._map_values and VertexMap.__getitem__ in the TD
    SDK (RGBMap: ('f', 3), RGBAMap: ('f', 4)): MeshMap.SelectByName,
    Point.Select, Point.MapValue(map_id, storage)."""
    try:
        maps = lx.object.MeshMap(mesh.MeshMapAccessor())
        maps.SelectByName(map_type, name)
        map_id = maps.ID()
    except Exception:
        return [None] * len(vertex_lists)
    point = lx.object.Point(mesh.PointAccessor())
    buf = lx.object.storage("f", dim)
    out = []
    for verts in vertex_lists:
        values = []
        for vid in verts:
            try:
                point.Select(vid)
                if point.MapValue(map_id, buf):
                    values.append(tuple(buf.get())[:dim])
            except Exception:
                continue
        if not values:
            out.append(None)
            continue
        cols = list(zip(*values))
        out.append(tuple(_median(c) for c in cols))
    return out


def _median(values):
    v = sorted(float(x) for x in values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def output_type_id(kind):
    """0 Polyline, 1 Curve, 2 B-Spline (poly.New(<curve type>, ...)).
    B-Spline is missing from some symbol tables, hence the ID4 fallback."""
    names = {0: ("iPTYP_LINE", "LINE"), 1: ("iPTYP_CURVE", "CURV"),
             2: ("iPTYP_BSPLINE", "BSPL")}
    sym, tag = names.get(int(kind), names[0])
    value = getattr(lx.symbol, sym, None)
    return value if value is not None else id4(tag)


def write_polylines(mesh, entries, polylines, radius_map=True, kind=0):
    """Replace the curve polygons by polylines.

    polylines: list of (positions, radii, tags) or (positions, radii, tags,
    maps). Radii in metres; the map receives millimetres.
    maps: {name: (map_type, values)}; values is EITHER one tuple (for all
    points of the polyline, e.g. the colour of the source curve) OR a
    sequence with one tuple per point (e.g. cable_normal).
    Returns the number of polylines created.
    """
    point = lx.object.Point(mesh.PointAccessor())
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    if not point.test() or not poly.test():
        return 0

    line_type = output_type_id(kind)

    # The curve polygons first. Polygons do not own their points.
    old_points = set()
    for entry in entries:
        old_points.update(entry["vertices"])
        try:
            poly.Select(entry["poly_id"])
            poly.Remove()
        except Exception as exc:
            log("polygon %r could not be removed: %s"
                % (entry["poly_id"], exc))

    map_id = _weight_map(mesh, RADIUS_MAP) if radius_map else None
    weight_buffer = lx.object.storage("f", 1) if map_id is not None else None

    # Further maps: IDs and storages ONCE before the loop. If one map fails,
    # only that one is missing.
    extra_ids, buffers = {}, {}
    for line in polylines:
        maps = line[3] if len(line) > 3 and line[3] else {}
        for name, (map_type, _values) in maps.items():
            if name not in extra_ids:
                extra_ids[name] = _vertex_map(mesh, map_type, name)

    def _buffer(dim):
        if dim not in buffers:
            buffers[dim] = lx.object.storage("f", dim)
        return buffers[dim]

    created = 0
    for line in polylines:
        positions, radii, tags = line[0], line[1], line[2]
        if len(positions) < 2:
            continue
        maps = line[3] if len(line) > 3 and line[3] else {}
        # (map_id, constant value or None, values per point or None)
        plan = []
        for name, (map_type, values) in maps.items():
            mid = extra_ids.get(name)
            if mid is None or values is None:
                continue
            if len(values) and not hasattr(values[0], "__len__"):
                plan.append((mid, tuple(float(v) for v in values), None))
            elif len(values) == len(positions):
                plan.append((mid, None, [tuple(float(v) for v in row) for row in values]))
        for mid, const, _rows in plan:
            if const is not None:
                _buffer(len(const))
        ids = []
        for slot, pos in enumerate(positions):
            vertex_id = point.New((float(pos[0]), float(pos[1]), float(pos[2])))
            ids.append(vertex_id)
            if map_id is not None or plan:
                point.Select(vertex_id)
            if map_id is not None:
                weight_buffer.set((float(radii[slot]) * 1000.0,))
                point.SetMapValue(map_id, weight_buffer)
            for mid, const, rows in plan:
                value = const if const is not None else rows[slot]
                buf = _buffer(len(value))
                buf.set(value)
                point.SetMapValue(mid, buf)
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

    # Old points, if no polygon uses them any more.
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
        log("%d old point(s) could not be confirmed as unused and stay; "
            "a playblast may hang on them" % stuck)
    return created


# -- Sample curves by arc length --------------------------------------------
# How to read Modo curves from Python (CurveGroupFromMesh, SetLenFraction)
# we learned from Taz' CurveToPolyline: https://github.com/tazee/CurveToPolyline

_WORKING_MATRIX = [None]


def _identity_matrices():
    """Candidates for the matrix argument of CurveGroupFromMesh."""
    rows = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    return (rows, tuple(v for row in rows for v in row))


def curve_group(mesh):
    """CurveGroup of a mesh, or None if the API does not cooperate."""
    try:
        svc = lx.service.Mesh()
    except Exception:
        return None
    if not hasattr(svc, "CurveGroupFromMesh"):
        log("CurveGroupFromMesh is missing, using the polygon points")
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
            log("CurveGroup without Count: %s" % exc)
            continue
        # Remember the working form: a second attempt with the wrong form can
        # take Modo down instead of just failing.
        _WORKING_MATRIX[0] = matrix
        return group
    return None


def curve_polygon_id(curve):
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


def sample_curve(curve, count):
    """Sample a curve with SetLenFraction. List of tuples or None."""
    samples = []
    try:
        for i in range(count):
            curve.SetLenFraction(i / float(count - 1) if count > 1 else 0.0)
            samples.append(tuple(curve.Position()))
    except Exception as exc:
        log("SetLenFraction/Position failed: %s" % exc)
        return None
    return samples


# -- Cable Geometry: read paths, write faces ----------------------------------

STRAND_PART = "strand"       # the op's own strand output is never input again
TIE_PART = "qk_tie"          # face polygons with this part tag: tie template
PROFILE_PART = "qk_profile"  # one face polygon with this part tag: cable profile (1.9.0)


def read_tie_template(mesh):
    """Face polygons with the part tag TIE_PART: the cable-tie template.

    Same visitor as read_paths, only with the face types. Vertex IDs are
    used within this one evaluation only. Returns None without a template,
    otherwise a dict with 'points' (deduplicated positions, template order),
    'polys' (index lists into points), 'tags' (of the first polygon, without
    the part tag -- the stamped ties must never look like a template again),
    'entries' (for removal by write_faces) and 'extent' (dx, dy, dz)."""
    entries = _part_faces(mesh, TIE_PART)
    if not entries:
        return None
    part = getattr(lx.symbol, "i_POLYTAG_PART", None)
    index_of, points, polys = {}, [], []
    for entry in entries:
        vertices = []
        for vid, pos in zip(entry["vertices"], entry["positions"]):
            k = index_of.get(vid)
            if k is None:
                k = index_of[vid] = len(points)
                points.append(pos)
            vertices.append(k)
        polys.append(vertices)
    lo = [min(p[c] for p in points) for c in range(3)]
    hi = [max(p[c] for p in points) for c in range(3)]
    tags = {k: v for k, v in entries[0]["tags"].items() if k != part}
    return {"points": points, "polys": polys, "tags": tags,
            "entries": entries,
            "extent": (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])}


def _part_faces(mesh, part_name):
    """Face polygons (faces, SubD, Catmull-Clark) carrying the part tag
    `part_name`, as visitor entries (vertices, positions, tags). Called only
    after the curves were sampled (1.7.3: no accessor across the rebuild)."""
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    if not poly.test():
        return []
    point = lx.object.Point(mesh.PointAccessor())
    types = set()
    for kind, tag in (("faces", "FACE"), ("subd", "SUBD"), ("psub", "PSUB")):
        types.add(face_type_id(kind))
        types.add(id4(tag))
    visitor = _CurveVisitor(poly, types, point)
    poly.Enumerate(lx.symbol.iMARK_ANY, visitor, 0)
    part = getattr(lx.symbol, "i_POLYTAG_PART", None)
    return [e for e in visitor.found if e["tags"].get(part) == part_name]


def read_profile_template(mesh):
    """The cable profile: the face polygon with the part tag PROFILE_PART
    (the one with the most points if there are several), drawn in the XY
    plane around the origin -- the cable runs through the origin. Returns
    None or {'points': [(x, y, z)...] in polygon order, 'entries': all tagged
    polygons (removed from the output), 'count': how many were tagged}."""
    entries = _part_faces(mesh, PROFILE_PART)
    if not entries:
        return None
    best = max(entries, key=lambda e: len(e["positions"]))
    return {"points": [tuple(p) for p in best["positions"]], "entries": entries,
            "count": len(entries)}


def line_type_id():
    return output_type_id(0)


def face_type_id(kind):
    """'faces', 'subd', 'psub'. iPTYP_FACE/SUBD/PSUB exist in the binding;
    ID4 as fallback like for B-Spline."""
    sym, tag = {"faces": ("iPTYP_FACE", "FACE"), "subd": ("iPTYP_SUBD", "SUBD"),
                "psub": ("iPTYP_PSUB", "PSUB")}[kind]
    value = getattr(lx.symbol, sym, None)
    return value if value is not None else id4(tag)


def read_paths(mesh):
    """All path polygons: LINE (output of Cable Sim) and curves (CURV, BEZR,
    BSPL), with positions, tags and type, in enumeration order. Paths with
    the part tag 'strand' do not count (the op's own output)."""
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    if not poly.test():
        return []
    point = lx.object.Point(mesh.PointAccessor())
    visitor = _CurveVisitor(poly, curve_type_ids() | {line_type_id()}, point)
    poly.Enumerate(lx.symbol.iMARK_ANY, visitor, 0)
    part = getattr(lx.symbol, "i_POLYTAG_PART", None)
    return [e for e in visitor.found if e["tags"].get(part) != STRAND_PART]


class MapReader(object):
    """Values of ONE vertex map per point ID. Map ID and storage are resolved
    once. Calls as in scene_reader._map_values: MeshMap.SelectByName,
    Point.Select, Point.MapValue."""

    def __init__(self, mesh, map_type, name, dim):
        self.ok = False
        self.dim = dim
        try:
            maps = lx.object.MeshMap(mesh.MeshMapAccessor())
            maps.SelectByName(map_type, name)
            self.map_id = maps.ID()
            self.point = lx.object.Point(mesh.PointAccessor())
            self.buf = lx.object.storage("f", dim)
            self.ok = True
        except Exception:
            pass

    def values(self, vertex_ids):
        """(values (n, dim), set (n,)) as numpy."""
        import numpy as np
        out = np.zeros((len(vertex_ids), self.dim))
        has = np.zeros(len(vertex_ids), dtype=bool)
        if not self.ok:
            return out, has
        for i, vid in enumerate(vertex_ids):
            try:
                self.point.Select(vid)
                if self.point.MapValue(self.map_id, self.buf):
                    out[i] = tuple(self.buf.get())[:self.dim]
                    has[i] = True
            except Exception:
                continue
        return out, has


def sample_spline_paths(mesh, entries, segments, tolerance=1e-4):
    """Sample splines (CURV, BEZR, BSPL) with a FIXED point count:
    (control points - 1) * segments + 1. CurveGroup and SetLenFraction as in
    scene_reader.read_cables; each curve is matched to its polygon by its
    ends, because the 'polygon' attribute returns nothing in Python.
    Sets entry['samples']; returns the number without a match."""
    import numpy as np
    line = line_type_id()
    todo = [e for e in entries if e["type"] != line]
    if not todo:
        return 0
    group = curve_group(mesh)
    count = 0
    if group is not None:
        try:
            count = group.Count()
        except Exception:
            count = 0
    used = set()
    for i in range(count):
        try:
            curve = lx.object.Curve(group.ByIndex(i))
        except Exception:
            continue
        ends = sample_curve(curve, 2)
        if ends is None:
            break
        a, b = np.array(ends[0]), np.array(ends[-1])
        best = None
        for k, e in enumerate(todo):
            if k in used or len(e["positions"]) < 2:
                continue
            p0, p1 = np.array(e["positions"][0]), np.array(e["positions"][-1])
            d = min(np.linalg.norm(a - p0) + np.linalg.norm(b - p1),
                    np.linalg.norm(a - p1) + np.linalg.norm(b - p0))
            # B-splines do not necessarily pass through their end control
            # points: tolerance relative to the control polygon length.
            ctrl = np.array(e["positions"], dtype=float)
            reach = max(tolerance, 0.1 * float(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum()))
            if d <= reach and (best is None or d < best[0]):
                best = (d, k)
        if best is None:
            continue
        e = todo[best[1]]
        pts = sample_curve(curve, (len(e["positions"]) - 1) * int(segments) + 1)
        if pts is None:
            break
        pts = np.array(pts, dtype=float)
        # Same direction as the polygon (first control point first)
        if np.linalg.norm(pts[0] - np.array(e["positions"][0])) > \
                np.linalg.norm(pts[-1] - np.array(e["positions"][0])):
            pts = pts[::-1]
        e["samples"] = pts
        used.add(best[1])
    return len(todo) - len(used)


def write_faces(mesh, sources, points, polys, poly_path, poly_type, path_tags,
                keep_sources=False, flip=False, probe=None, remove_also=(),
                face_paths=()):
    """Write the geometry core's array package into the mesh.

    Same order as write_polylines: remove the source polygons, create points
    FRESH, polygons with tags, finally remove old points no polygon uses any
    more. With keep_sources the paths and their points stay. remove_also:
    entries removed REGARDLESS of keep_sources (the tie template -- it is
    input for the op, never output).

    points (P, 3); polys index lists; poly_path path per polygon; path_tags
    per path a dict {tag_type: value}. flip reverses the point order (if Modo
    treats the other side as the front). probe: index of a polygon whose
    Modo normal is returned (Polygon.Normal()). Returns (polygons created,
    normal or None)."""
    point = lx.object.Point(mesh.PointAccessor())
    poly = lx.object.Polygon(mesh.PolygonAccessor())
    if not point.test() or not poly.test():
        return 0, None

    old_points = set()
    doomed = list(remove_also)
    if not keep_sources:
        doomed.extend(sources)
    for entry in doomed:
        old_points.update(entry["vertices"])
        try:
            poly.Select(entry["poly_id"])
            poly.Remove()
        except Exception as exc:
            log("polygon %r could not be removed: %s" % (entry["poly_id"], exc))

    coords = points.tolist() if hasattr(points, "tolist") else list(points)
    ids = [point.New((p[0], p[1], p[2])) for p in coords]

    storages = {}
    probe_id = None
    created = 0
    face_paths = frozenset(face_paths)
    plain_face = face_type_id("faces") if face_paths else None
    for k, (vertices, path) in enumerate(zip(polys, poly_path)):
        n = len(vertices)
        st = storages.get(n)
        if st is None:
            st = storages[n] = lx.object.storage("p", n)
        order = vertices[::-1] if flip else vertices
        st.set([ids[i] for i in order])
        pid = poly.New(plain_face if path in face_paths else poly_type,
                       st, n, 0)
        created += 1
        if k == probe:
            probe_id = pid
        tags = path_tags[path] if path < len(path_tags) else None
        if tags:
            try:
                poly.Select(pid)
                writer = lx.object.StringTag(poly)
                for tag_type, value in tags.items():
                    writer.Set(tag_type, value)
            except Exception as exc:
                log("polygon tag could not be set: %s" % exc)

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
        log("%d old point(s) could not be confirmed as unused and stay; "
            "a playblast may hang on them" % stuck)

    normal = None
    if probe_id is not None:
        try:
            poly.Select(probe_id)
            normal = tuple(poly.Normal())
        except Exception as exc:
            log("Polygon.Normal() not readable: %s" % exc)
    return created, normal
