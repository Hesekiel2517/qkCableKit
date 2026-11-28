#python
"""Cable Geometry -- mesh operation that builds cable meshes from curves and
polylines.

Same structure as qk_cable_op.py: the Package defines the channels, the
EvalModifier creates one Modifier per item, which reads the channels and
writes a MeshOp object to meshOpObj.

Four steps per evaluation, only the first and the last touch lx:
    meshio.read_paths -> geo.inputs -> geo.build -> meshio.write_faces

The op never reads the scene, never writes files, starts no threads and
keeps no lx objects between evaluations. Without paths in the mesh it does
nothing.
"""

import time
import traceback

import lx
import lxifc

import qk_cable_bootstrap as _boot

_boot.install_libs_path()      # before the first numpy import

from qkcable_modo import meshio

SERVER_NAME = "qkcablegeo"
# Empty channel = Automatic: the output of Cable Sim first, otherwise the map
# painted on drawn curves. Both in millimetres.
RADIUS_AUTO = ("cable_sim_radius", "cable_radius")
NONE = "(none)"

HINT_RMODE = [(0, "Millimeters"), (1, "Factor")]
HINT_OUTPUT = [(0, "Faces"), (1, "Subdivision"), (2, "Catmull-Clark")]
HINT_STRIP = [(0, "None"), (1, "Free Ends"), (2, "Start"), (3, "End"), (4, "Both")]
HINT_STRAND = [(0, "Coarse"), (1, "Tubes"), (2, "Polylines")]
HINT_COUNT = [(7, "Seven"), (19, "Nineteen"), (37, "Thirty-Seven")]   # no leading digits (see HINT_SUB)
# Text hint names must not start with a digit: Modo then drops the whole
# list and shows bare numbers (TextHintEncode, Modo 17.1).
HINT_PROFILE = [(0, "Round"), (1, "Flat Oval"), (2, "Rectangle"), (3, "Twin"),
                (4, "Ribbon"), (5, "Custom")]
HINT_SUB = [(0, "Auto"), (1, "x1"), (2, "x2"), (3, "x3"), (4, "x4"), (6, "x6"), (8, "x8")]
HINT_SEG = [(1, "&min"), (32, "&max")]
HINT_SIDES = [(4, "&min"), (32, "&max")]
HINT_EDGE = [(0, "%min"), (3000, "%max")]
HINT_WALL = [(200, "%min"), (9000, "%max")]
HINT_BUNDLE = [(0, "&min"), (37, "&max")]
KINDS = ("faces", "subd", "psub")

FLOAT_CHANNELS = ("radius", "wireRadius", "radiusScale", "upVectorX", "upVectorY", "upVectorZ", "twist", "edgeWidth",
                  "wall", "insertDepth", "fanLength", "stripLength", "conductorRatio",
                  "strandLay", "strandJitter", "strandSplay",
                  "bundleTwist", "bundleSnap", "tieSpacing", "tieOffset", "tieRotation",
                  "tieJitter", "tieScale", "tieFitDiameter", "tieBulge", "tieTail",
                  "profileAspect", "profileCorner", "profileRotation")
INT_CHANNELS = ("radiusMode", "keepCurves", "subdivide", "curveSegments", "sides",
                "coreSides", "openEnds", "simFrames", "output",
                "stripEnds", "strandDetail", "strandCount", "strandRings", "seed",
                "bundleCount", "bundleConnect", "tieEnable", "tieAutoSize",
                "profile", "profilePoints", "profileConductors")
STRING_CHANNELS = ("radiusMap", "slotOrder", "cableMaterials", "conductorMaterial",
                   "tieMaterial")

_WARNED = {}
# Item ident -> report of the last evaluation: for Check Geometry and the slot
# suggestion of Assign Slots. The op itself never writes to the scene.
_REPORTS = {}
try:
    import threading as _threading
    _LOCK = _threading.Lock()
except Exception:
    _LOCK = None


def _say(text):
    try:
        lx.out("[qkCable Geo] %s" % text)
    except Exception:
        pass


def _say_once(key, text):
    """The same message at most every 30 s: the op runs per frame."""
    now = time.time()
    if now - _WARNED.get(key, 0.0) > 30.0:
        _WARNED[key] = now
        _say(text)


def _edit_flags():
    flags = lx.symbol.f_MESHEDIT_GEOMETRY
    for name in ("f_MESHEDIT_POSITION", "f_MESHEDIT_POL_TAGS", "f_MESHEDIT_POL_TYPE"):
        flags |= getattr(lx.symbol, name, 0)
    return flags


class Instance(lxifc.PackageInstance):
    pass


class Package(lxifc.Package):

    def pkg_SetupChannels(self, addChan):
        chan = lx.object.AddChannel(addChan)

        def add(name, ctype, default=0.0, as_int=False, hint=None):
            chan.NewChannel(name, ctype)
            chan.SetDefault(float(default), int(default) if as_int else 0)
            if hint:
                try:
                    chan.SetHint(hint)
                except Exception:
                    pass

        # Empty = Automatic (cable_sim_radius, otherwise cable_radius),
        # "(none)" = no map. Set through the qk.cablegeo.radiusMap popup.
        chan.NewChannel("radiusMap", lx.symbol.sTYPE_STRING)
        chan.SetStorage(lx.symbol.sTYPE_STRING)
        add("radiusMode", lx.symbol.sTYPE_INTEGER, 0, True, HINT_RMODE)
        # Multiplier on every point radius (channel and map).
        add("radiusScale", lx.symbol.sTYPE_PERCENT, 1.0)
        add("radius", lx.symbol.sTYPE_DISTANCE, 0.003)
        # Sheath with wires without a radius map: paths branching off another
        # path get this radius (inputs.assign_wire_radius). 0 = off.
        add("wireRadius", lx.symbol.sTYPE_DISTANCE, 0.0)
        # 1.9.0: cross-section of single cables. Radius = half the HEIGHT;
        # Aspect = width / height; Custom = the face polygon tagged qk_profile.
        add("profile", lx.symbol.sTYPE_INTEGER, 0, True, HINT_PROFILE)
        add("profilePoints", lx.symbol.sTYPE_INTEGER, 32, True)
        add("profileAspect", lx.symbol.sTYPE_FLOAT, 3.0)
        add("profileCorner", lx.symbol.sTYPE_PERCENT, 0.3)
        add("profileConductors", lx.symbol.sTYPE_INTEGER, 3, True)
        add("profileRotation", lx.symbol.sTYPE_FLOAT, 0.0)
        add("keepCurves", lx.symbol.sTYPE_BOOLEAN, 0, True)
        # 0 = Auto: drawn curves as fine as needed for at most ~12 degrees per
        # ring; polylines stay at 1 (stable ring count over time).
        add("subdivide", lx.symbol.sTYPE_INTEGER, 0, True, HINT_SUB)
        add("curveSegments", lx.symbol.sTYPE_INTEGER, 8, True, HINT_SEG)
        add("sides", lx.symbol.sTYPE_INTEGER, 12, True, HINT_SIDES)
        add("coreSides", lx.symbol.sTYPE_INTEGER, 8, True, HINT_SIDES)
        add("wall", lx.symbol.sTYPE_PERCENT, 0.2, hint=HINT_WALL)
        add("insertDepth", lx.symbol.sTYPE_FLOAT, 3.0)
        add("fanLength", lx.symbol.sTYPE_FLOAT, 4.0)
        add("openEnds", lx.symbol.sTYPE_BOOLEAN, 0, True)
        # Stripping and strands
        add("stripEnds", lx.symbol.sTYPE_INTEGER, 1, True, HINT_STRIP)
        add("stripLength", lx.symbol.sTYPE_DISTANCE, 0.008)
        add("conductorRatio", lx.symbol.sTYPE_PERCENT, 0.55)
        add("strandDetail", lx.symbol.sTYPE_INTEGER, 0, True, HINT_STRAND)
        add("strandCount", lx.symbol.sTYPE_INTEGER, 19, True, HINT_COUNT)
        add("strandLay", lx.symbol.sTYPE_FLOAT, 12.0)
        add("strandRings", lx.symbol.sTYPE_INTEGER, 8, True, HINT_SEG)
        add("strandJitter", lx.symbol.sTYPE_PERCENT, 0.15)
        add("strandSplay", lx.symbol.sTYPE_PERCENT, 0.20)
        add("seed", lx.symbol.sTYPE_INTEGER, 1, True)
        # Bundle mode: >= 1 packs this many cables around every path (the
        # path becomes a guide) and disables jacket/junction structure.
        add("bundleCount", lx.symbol.sTYPE_INTEGER, 0, True, HINT_BUNDLE)
        add("bundleTwist", lx.symbol.sTYPE_FLOAT, 0.0)
        # Ends drawn as short curves touching a guide become its leads:
        # every packed cable fans onto one lead, one continuous tube.
        add("bundleConnect", lx.symbol.sTYPE_BOOLEAN, 1, True)
        add("bundleSnap", lx.symbol.sTYPE_DISTANCE, 0.005)
        # Ties: face polygons with the part tag 'qk_tie' in the input mesh
        # are the template (modelled around the origin, cable along +Z).
        add("tieEnable", lx.symbol.sTYPE_BOOLEAN, 1, True)
        add("tieSpacing", lx.symbol.sTYPE_DISTANCE, 0.05)
        add("tieOffset", lx.symbol.sTYPE_DISTANCE, 0.0)
        add("tieRotation", lx.symbol.sTYPE_FLOAT, 0.0)
        add("tieJitter", lx.symbol.sTYPE_PERCENT, 0.0)
        add("tieScale", lx.symbol.sTYPE_PERCENT, 1.0)
        add("tieFitDiameter", lx.symbol.sTYPE_DISTANCE, 0.0)
        add("tieBulge", lx.symbol.sTYPE_PERCENT, 0.0)
        # Wrapped built-in tie: leftover strap past one wrap, like a cut tie.
        add("tieTail", lx.symbol.sTYPE_DISTANCE, 0.02)
        # Strap too short for the bundle: scale the tie up just enough.
        add("tieAutoSize", lx.symbol.sTYPE_BOOLEAN, 1, True)
        # Slot order of the wires, written by Assign Slots: "3,1,2@40; 7,6"
        chan.NewChannel("slotOrder", lx.symbol.sTYPE_STRING)
        chan.SetStorage(lx.symbol.sTYPE_STRING)
        # Material tags per element (qkcable.geo.materials); empty = automatic
        # names. Same pattern as slotOrder.
        for name in ("cableMaterials", "conductorMaterial", "tieMaterial"):
            chan.NewChannel(name, lx.symbol.sTYPE_STRING)
            chan.SetStorage(lx.symbol.sTYPE_STRING)
        add("output", lx.symbol.sTYPE_INTEGER, 0, True, HINT_OUTPUT)
        add("edgeWidth", lx.symbol.sTYPE_PERCENT, 0.06, hint=HINT_EDGE)
        add("upVectorX", lx.symbol.sTYPE_FLOAT, 0.0)
        add("upVectorY", lx.symbol.sTYPE_FLOAT, 1.0)
        add("upVectorZ", lx.symbol.sTYPE_FLOAT, 0.0)
        add("twist", lx.symbol.sTYPE_FLOAT, 0.0)
        # On: cable_normal from Cable Sim is the frame (real torsion, rotates
        # with the connector). Off: rotation minimizing frame, no torsion.
        add("simFrames", lx.symbol.sTYPE_BOOLEAN, 1, True)

    def pkg_TestInterface(self, guid):
        return lx.service.GUID().Compare(guid, lx.symbol.u_PACKAGEINSTANCE) == 0

    def pkg_Attach(self):
        return Instance()


class MeshOp(lxifc.MeshOperation):

    def __init__(self):
        self.values = {"radiusMap": "", "radiusMode": 0, "radius": 0.003, "wireRadius": 0.0,
                       "profile": 0, "profilePoints": 32, "profileAspect": 3.0,
                       "profileCorner": 0.3, "profileConductors": 3, "profileRotation": 0.0,
                       "radiusScale": 1.0, "keepCurves": 0,
                       "subdivide": 0, "curveSegments": 8, "sides": 12, "coreSides": 8,
                       "output": 0, "edgeWidth": 0.06, "upVectorX": 0.0, "upVectorY": 1.0,
                       "upVectorZ": 0.0, "twist": 0.0, "wall": 0.2, "insertDepth": 3.0,
                       "fanLength": 4.0, "openEnds": 0, "slotOrder": "", "simFrames": 1,
                       "stripEnds": 1, "stripLength": 0.008, "conductorRatio": 0.55,
                       "strandDetail": 0, "strandCount": 19, "strandLay": 12.0,
                       "strandRings": 8, "strandJitter": 0.15, "strandSplay": 0.20,
                       "seed": 1,
                       "bundleCount": 0, "bundleTwist": 0.0, "bundleConnect": 1,
                       "bundleSnap": 0.005, "tieEnable": 1,
                       "tieSpacing": 0.05, "tieOffset": 0.0, "tieRotation": 0.0,
                       "tieJitter": 0.0, "tieScale": 1.0, "tieFitDiameter": 0.0,
                       "tieBulge": 0.0, "tieTail": 0.02, "tieAutoSize": 1,
                       "cableMaterials": "", "conductorMaterial": "", "tieMaterial": ""}
        self.ident = ""

    def mop_Compare(self, other):
        return lx.symbol.iMESHOP_DIFFERENT

    def mop_SetTransform(self, matrix):
        pass

    def mop_Clone(self, target, source):
        clone = MeshOp()
        clone.values = dict(self.values)
        clone.ident = self.ident
        return clone

    def mop_Evaluate(self, mesh_obj, type, mode):
        try:
            self._evaluate(mesh_obj)
        except Exception:
            for line in traceback.format_exc().splitlines():
                _say(line)

    # -- Evaluation ---------------------------------------------------------

    def _settings(self):
        from qkcable.geo import build
        v = self.values
        kind = KINDS[min(max(int(v["output"]), 0), 2)]
        return build.Settings(sides=v["sides"], subdivide=v["subdivide"], kind=kind,
                              edge=v["edgeWidth"],
                              up=(v["upVectorX"], v["upVectorY"], v["upVectorZ"]),
                              twist=v["twist"], core_sides=v["coreSides"], wall=v["wall"],
                              insert_depth=v["insertDepth"], fan_length=v["fanLength"],
                              open_ends=bool(v["openEnds"]), slot_order=v["slotOrder"] or "",
                              strip_ends=int(v["stripEnds"]), strip_length=v["stripLength"],
                              conductor_ratio=v["conductorRatio"],
                              strand_detail=int(v["strandDetail"]),
                              strand_count=int(v["strandCount"]), strand_lay=v["strandLay"],
                              strand_rings=int(v["strandRings"]),
                              strand_jitter=v["strandJitter"], strand_splay=v["strandSplay"],
                              seed=int(v["seed"]))

    def _evaluate(self, mesh_obj):
        if not _boot.numpy_available():
            # No traceback per evaluation: one clear sentence, every 30 s.
            _say_once(("numpy",), _boot.MISSING_TEXT)
            return
        import numpy as np
        from qkcable.geo import build, inputs

        v = self.values
        mesh = lx.object.Mesh(mesh_obj)
        if not mesh.test():
            return
        entries = meshio.read_paths(mesh)
        if not entries:
            return

        # Radius map: empty = Automatic, "(none)" = none.
        chosen = (v["radiusMap"] or "").strip()
        reader = None
        if chosen != NONE:
            for name in ((chosen,) if chosen else RADIUS_AUTO):
                reader = meshio.MapReader(mesh, meshio.vmap_type("weight"), name, 1)
                if reader.ok:
                    break
                reader = None
            if reader is None and chosen:
                _say_once(("nomap", chosen), "Radius map '%s' is missing in the mesh: the "
                          "Radius channel applies." % chosen)
        normals = meshio.MapReader(mesh, meshio.vmap_type("rgb"), meshio.NORMAL_MAP, 3)
        if not v["simFrames"]:
            normals.ok = False                     # deliberately ignore the sim frames

        # Read EVERY map value BEFORE the spline sampling and release the
        # readers: CurveGroupFromMesh rebuilds the mesh's curve data, and a
        # point accessor created before it can then point into freed memory --
        # MapValue on it took Modo down (SIGSEGV at 0x30, drawn curves plus a
        # radius map, 1.7.3). Nothing created before the curve group is used
        # after it.
        line = meshio.line_type_id()
        per_entry = []
        for e in entries:
            raw = has = nv = nh = None
            if reader is not None:
                raw, has = reader.values(e["vertices"])
            if e["type"] == line and normals.ok:
                nv, nh = normals.values(e["vertices"])
            per_entry.append((raw, has, nv, nh))
        map_used = reader is not None
        reader = normals = None

        segments = min(max(int(v["curveSegments"]), 1), 32)
        missing = meshio.sample_spline_paths(mesh, entries, segments)
        if missing:
            _say_once(("nospline", missing), "%d spline(s) could not be sampled: their "
                      "control points are used (Catmull-Rom)." % missing)

        auto_sub = int(v["subdivide"]) <= 0
        paths = []
        for e, (raw, has, nv, nh) in zip(entries, per_entry):
            ctrl = np.array(e["positions"], dtype=float)
            if raw is not None:
                rad = inputs.radii(raw[:, 0], has, int(v["radiusMode"]), v["radius"])
            else:
                rad = np.full(len(ctrl), float(v["radius"]))
            rad = rad * max(float(v.get("radiusScale", 1.0)), 1e-6)
            path = {"points": ctrl, "radius": rad}
            if e["type"] == line:
                if nv is not None and nh.all():
                    path["normals"] = nv
                # Polylines (Cable Sim, Cable Grow) keep Auto = 1: a shape-
                # dependent factor would change the ring count from frame to
                # frame. Their density comes from Output Detail.
            elif e.get("samples") is not None:
                # B-splines stop short of their end vertices -- pin the ends
                # so snapped junctions (sheath/wires, leads) are found.
                path["points"] = inputs.pin_ends(e["samples"], ctrl[0], ctrl[-1],
                                                 segments)
                path["radius"] = inputs.chord_interp(ctrl, rad, len(e["samples"]))
                # Until 1.8.0 fixed at 1: Subdivide had no effect on drawn
                # curves although the faceting note recommended it.
                path["subdivide"] = (inputs.auto_subdivide(path["points"]) if auto_sub
                                     else max(int(v["subdivide"]), 1))
            else:
                path["subdivide"] = segments
            paths.append(path)
        # Catch slivers (pieces of Cable Grow that have not grown yet) and
        # duplicate points -- they cause clumps at wire ends and flickering
        # thickness. entries is filtered along so write_faces sees the right
        # source for every remaining path.
        pairs = [(p, e) for p, e in zip(paths, entries)]
        paths, dropped, merged = inputs.condition(paths)
        if dropped or merged:
            keep_ids = {id(p) for p in paths}
            entries = [e for p, e in pairs if id(p) in keep_ids]
            _say_once(("degen", dropped > 0),
                      "%d path(s) shorter than 3/4 diameter skipped, %d duplicate "
                      "point(s) merged (e.g. pieces of Cable Grow that have not "
                      "grown yet)." % (dropped, merged))
        if not paths:
            # Every evaluation starts fresh from the stack input: nothing to
            # remove, the source curves simply stay.
            return
        wire_radius = float(v.get("wireRadius", 0.0))
        if wire_radius > 0.0 and not map_used and int(v["bundleCount"]) < 1:
            # A radius map always wins; bundles have their own lead logic.
            inputs.assign_wire_radius(
                paths, wire_radius * max(float(v.get("radiusScale", 1.0)), 1e-6))
        inputs.junction_radius(paths)

        settings = self._settings()
        profile_entries = ()
        prof_kind = int(v.get("profile", 0))
        if prof_kind:
            from qkcable.geo import profiles
            custom = None
            if prof_kind == profiles.CUSTOM:
                # after sample_spline_paths: no accessor across the rebuild (1.7.3)
                tpl = meshio.read_profile_template(mesh)
                if tpl is not None:
                    custom, profile_entries = tpl["points"], tpl["entries"]
                    if tpl["count"] > 1:
                        _say_once(("profmany",), "Profile: %d polygons carry the part tag "
                                  "'%s'; the one with the most points is used."
                                  % (tpl["count"], meshio.PROFILE_PART))
            if int(v["bundleCount"]) >= 1:
                _say_once(("profbundle",), "Profile: bundles stay round (set Bundle "
                          "Count 0 for profiled cables).")
            else:
                try:
                    settings.profile = profiles.get(
                        prof_kind, int(v["profilePoints"]), float(v["profileAspect"]),
                        float(v["profileCorner"]), int(v["profileConductors"]),
                        float(v["profileRotation"]), custom)
                except profiles.ProfileError as exc:
                    _say_once(("proferr", str(exc)), "Profile: %s -- the cables stay round."
                              % exc)
        pick = getattr(lx.symbol, "i_POLYTAG_PICK", None)
        entry_tags = [{k: val for k, val in e["tags"].items() if k != pick}
                      for e in entries]
        tags_for = list(range(len(paths)))
        guides, template, remove_also, n_ties = None, None, (), 0
        tie_face_paths = ()
        tie_tag_index = None
        n_bundle = int(v["bundleCount"])
        spacing = max(float(v["tieSpacing"]), 0.0)
        if n_bundle >= 1:
            from qkcable.geo import bundle
            settings.structure = False           # every guide is plain
            template = meshio.read_tie_template(mesh)
            if template is None:
                from qkcable.geo import tie_data
                built = tie_data.template()
                if built is not None:
                    mat = getattr(lx.symbol, "i_POLYTAG_MATERIAL", None)
                    lo = built["points"].min(axis=0)
                    hi = built["points"].max(axis=0)
                    template = {"points": built["points"],
                                "polys": built["polys"],
                                "tags": ({mat: built["material"]}
                                         if mat is not None else {}),
                                "entries": (), "fit": built["fit"],
                                "wrap": built.get("wrap"),
                                "extent": tuple((hi - lo).tolist())}
            ties_on = bool(v["tieEnable"]) and spacing > 0.0 and template is not None
            paths, tags_for, guides, bundle_notes = bundle.expand(
                paths, n_bundle, float(v["bundleTwist"]), settings.up,
                settings.subdivide,
                tie_spacing=spacing if ties_on else 0.0,
                tie_offset=float(v["tieOffset"]),
                bulge=float(v["tieBulge"]) if ties_on else 0.0,
                fan_length=settings.fan_length,
                connect=bool(v["bundleConnect"]),
                snap=max(float(v["bundleSnap"]), 0.0))
            if auto_sub:
                # expand emits its cables with subdivide 1; the bend into a
                # connected lead appears only there. Cables of DRAWN guides
                # get Auto on their final path (1.8.0: 36 degrees per ring at
                # the lead before); guides from Cable Sim stay at 1 (stable
                # ring count over time).
                for pi, pth in enumerate(paths):
                    src = tags_for[pi] if pi < len(tags_for) else None
                    if (src is not None and 0 <= src < len(entries)
                            and entries[src]["type"] != line):
                        pth["subdivide"] = inputs.auto_subdivide(pth["points"])
            if bool(v["tieEnable"]) and spacing > 0.0 and template is None:
                _say_once(("notie",), "No tie template: give the template's face "
                          "polygons the part tag '%s' in this mesh (Polygon > "
                          "Set Part), modelled around the origin, cable along +Z."
                          % meshio.TIE_PART)

        geo = build.build(paths, settings)
        if guides is not None:
            geo.notes.extend(bundle_notes)
        path_tags = [entry_tags[i] if 0 <= i < len(entry_tags) else {}
                     for i in tags_for]
        points, polys, poly_path = geo.points, geo.polys, geo.poly_path

        if guides is not None and template is not None:
            remove_also = template["entries"]    # the template is input only
            if bool(v["tieEnable"]) and spacing > 0.0:
                from qkcable.geo import bundle
                t_pts = np.asarray(template["points"], dtype=float)
                dx, dy, dz = template["extent"]
                tie_scale = max(float(v["tieScale"]), 1e-6)
                wrap = template.get("wrap")
                tag_index = len(path_tags)
                path_tags = path_tags + [dict(template["tags"])]
                tie_face_paths = (tag_index,)   # ties stay faces in every mode
                tie_tag_index = tag_index
                if wrap:
                    # Flat built-in tie: bent around each bundle, real size.
                    margins = [0.5 * dz * tie_scale for _g in guides]
                    tie_list, clipped = bundle.ties(
                        guides, spacing, float(v["tieOffset"]),
                        float(v["bundleTwist"]), float(v["tieRotation"]),
                        float(v["tieJitter"]), int(v["seed"]), margins)
                    refs = [{"offsets": g["offsets"], "r_max": g["r_max"]}
                            for g in guides]
                    points, short, sized = bundle.stamp_wrap(
                        points, polys, poly_path, tie_list, refs,
                        t_pts, template["polys"], wrap, tag_index, tie_scale,
                        max(float(v["tieTail"]), 0.0),
                        bool(v["tieAutoSize"]))
                    if short:
                        _say_once(("tieshort",), "%d tie(s) do not reach "
                                  "around: the bundle is thicker than the "
                                  "tie's strap (turn on Tie Auto Length?)."
                                  % short)
                    if sized:
                        if wrap.get("module"):
                            msg = ("%d tie(s) got a longer strap to close "
                                   "around a thick bundle." % sized)
                        else:
                            msg = ("%d tie(s) auto-sized up to close around "
                                   "a thick bundle." % sized)
                        _say_once(("tiesized", sized), msg)
                else:
                    t_pts = t_pts - 0.5 * (t_pts.min(axis=0) + t_pts.max(axis=0))
                    fit = float(v["tieFitDiameter"])
                    if fit <= 0.0:
                        fit = float(template.get("fit") or 0.0)
                    if fit <= 0.0:
                        fit = max(min(dx, dy), 1e-6)
                        _say_once(("tiefit", round(fit, 6)),
                                  "Tie Fits Diameter is 0: using the template's "
                                  "smaller X/Y extent, %.1f mm. Set the channel to "
                                  "the bundle diameter the tie was modelled for."
                                  % (1e3 * fit))
                    margins = []
                    for g in guides:
                        r_hi = float(np.max(g["cl"].radius)) if len(g["cl"].radius) else 0.0
                        margins.append(0.5 * dz * tie_scale
                                       * 2.0 * (g["rho_max"] + r_hi) / fit)
                    tie_list, clipped = bundle.ties(
                        guides, spacing, float(v["tieOffset"]),
                        float(v["bundleTwist"]), float(v["tieRotation"]),
                        float(v["tieJitter"]), int(v["seed"]), margins)
                    scales = [tie_scale * 2.0
                              * (guides[t["guide"]]["rho_max"] + t["radius"]) / fit
                              for t in tie_list]
                    points = bundle.stamp(points, polys, poly_path, tie_list,
                                          scales, t_pts, template["polys"],
                                          tag_index)
                n_ties = len(tie_list)
                if clipped:
                    _say_once(("tieclip",), "More than %d ties on one cable: "
                              "check Tie Spacing; the extra ties are skipped."
                              % bundle.MAX_TIES)
        if guides is not None:
            geo.report.insert(0, "Bundle: %d cable(s) per guide, %d tie(s)"
                              % (n_bundle, n_ties))
        if settings.profile is not None:
            prof = settings.profile
            geo.report.insert(0, "Profile: %s, %d points, on path(s) %s"
                              % (prof.name, prof.count,
                                 ", ".join(str(k) for k in geo.profiled) or "none"))
            round_paths = [k for k in range(len(paths)) if k not in geo.profiled]
            if round_paths:
                geo.notes.append("Profile applies to single cables: sheaths and wires stay "
                                 "round (path(s) %s)" % ", ".join(str(k) for k in round_paths[:8]))
        if profile_entries:
            remove_also = tuple(remove_also) + tuple(profile_entries)   # input only

        # Material tags per element: own curve tags win, generated
        # elements get predictable names (materials.py).
        from qkcable.geo import materials
        mat_key = getattr(lx.symbol, "i_POLYTAG_MATERIAL", None)
        cables_info = {}
        for pi, pth in enumerate(paths):
            slot = pth.get("bundle_slot") if isinstance(pth, dict) else None
            if slot:
                leads = [entry_tags[li].get(mat_key)
                         if li is not None and 0 <= li < len(entry_tags) else None
                         for li in pth.get("bundle_leads", (None, None))]
                cables_info[pi] = (slot, leads)
        path_tags, poly_path = materials.assign(
            path_tags, poly_path, geo.poly_elem, mat_key, cores=geo.cores,
            cables=cables_info, cable_names=materials.names(v["cableMaterials"]),
            conductor=v["conductorMaterial"], tie_index=tie_tag_index,
            tie_material=v["tieMaterial"])

        created, _normal = meshio.write_faces(
            mesh, entries, points, polys, poly_path,
            meshio.face_type_id(settings.kind), path_tags,
            keep_sources=bool(v["keepCurves"]), remove_also=remove_also,
            face_paths=tie_face_paths)
        mesh.SetMeshEdits(_edit_flags())

        for note in geo.notes:
            _say_once(("note", note), note)
        report = {"report": list(geo.report), "notes": list(geo.notes),
                  "suggestion": geo.slot_suggestion, "points": len(points),
                  "polys": created, "paths": len(entries)}
        if _LOCK is not None:
            with _LOCK:
                _REPORTS[self.ident] = report
        else:
            _REPORTS[self.ident] = report


class Modifier(lxifc.Modifier):

    def __init__(self, item, evaluation):
        self.attr = lx.object.Attributes(evaluation)
        self.indices = {}
        self.ident = ""
        item = lx.object.Item(item)
        if not item.test():
            return
        try:
            self.ident = item.Ident()
        except Exception:
            self.ident = ""
        self.output = evaluation.AddChannelName(
            item, lx.symbol.sICHAN_MESHOP_OBJ, lx.symbol.fECHAN_WRITE)
        for name in FLOAT_CHANNELS + INT_CHANNELS + STRING_CHANNELS:
            self.indices[name] = evaluation.AddChannelName(item, name, lx.symbol.fECHAN_READ)

    def mod_Test(self, item, index):
        return True

    def mod_Evaluate(self):
        op = MeshOp()
        op.ident = self.ident
        for name in FLOAT_CHANNELS:
            op.values[name] = self._read(name, self.attr.GetFlt, op.values[name])
        for name in INT_CHANNELS:
            op.values[name] = self._read(name, self.attr.GetInt, op.values[name])
        for name in STRING_CHANNELS:
            op.values[name] = self._read(name, self.attr.GetString, "") or ""
        reference = lx.object.ValueReference(self.attr.Value(self.output, 1))
        reference.SetObject(op)

    def _read(self, name, getter, default):
        index = self.indices.get(name)
        if index is None:
            return default
        try:
            return getter(index)
        except Exception:
            return default


class EvalModifier(lxifc.EvalModifier):

    def __init__(self):
        self.item_type = lx.service.Scene().ItemTypeLookup(SERVER_NAME)
        self.scene = None
        self.index = 0
        self.count = 0

    def eval_Reset(self, scene):
        self.scene = lx.object.Scene(scene)
        self.index = 0
        self.count = self.scene.ItemCount(self.item_type)

    def eval_Next(self):
        if self.index >= self.count:
            return (0, 0)
        item = self.scene.ItemByIndex(self.item_type, self.index)
        self.index += 1
        return (item, 0)

    def eval_Alloc(self, item, index, evaluation):
        return Modifier(item, lx.object.Evaluation(evaluation))


lx.bless(EvalModifier, SERVER_NAME, {lx.symbol.sMOD_TYPELIST: SERVER_NAME})

_PACKAGE_TAGS = {
    lx.symbol.sPKG_SUPERTYPE: lx.symbol.sITYPE_MESHOP,
    lx.symbol.sPMODEL_SELECTIONTYPES: lx.symbol.sSELOP_TYPE_NONE,
}
if hasattr(lx.symbol, "sPMODEL_NOTRANSFORM"):
    _PACKAGE_TAGS[lx.symbol.sPMODEL_NOTRANSFORM] = "true"

lx.bless(Package, SERVER_NAME, _PACKAGE_TAGS)
