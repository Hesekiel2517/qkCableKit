#python
"""qkcablegrow -- Cable Grow, the growth op of the kit.

Weight, RGB and RGBA maps of the drawn curves are interpolated along the arc
length onto the fresh output points (channel Pass Maps, on by default), so
cable_radius and friends survive the growth.

Built along the lines of a manually implemented MeshOperation: the package
defines the channels, the EvalModifier allocates one modifier per item, and
the modifier reads the channels and writes a MeshOp object into meshOpObj.

The meshop replaces every curve polygon with polylines whose points lie
exactly on the input curve at any Growth value. Hierarchy and timing are
computed once and cached; per frame only the polylines are written.
"""

import time
import traceback

import lx
import lxifc

from qkgrow import curve_tree as ct
from qkgrow import sampling


SERVER_NAME = "qkcablegrow"

# Growth
CH_GROWTH = "growth"
CH_TRAIL = "trail"
CH_DIRECTION = "direction"
CH_EASING = "easing"
# Hierarchy
CH_HIERARCHY = "hierarchy"
CH_ROOT_MODE = "rootMode"
CH_ROOT_SET = "rootSet"
CH_ROOT_AXIS = "rootAxis"
CH_TOLERANCE = "attachTolerance"
# Timing
CH_TIMING = "timing"
CH_DELAY = "branchDelay"
CH_VARIATION = "delayVariation"
CH_SEED = "seed"
# Output
CH_GROW_MODE = "growMode"
CH_SEGMENT_MODE = "segmentMode"
CH_SAMPLES = "samples"            # segments per curve; name kept for old scenes
CH_SEGMENT_LENGTH = "segmentLength"
CH_WEIGHTS = "weightMaps"
CH_PASS = "passMaps"
CH_MIN_TIP = "minTip"

FLOAT_CHANNELS = (CH_GROWTH, CH_TRAIL, CH_TOLERANCE, CH_DELAY, CH_VARIATION,
                  CH_SEGMENT_LENGTH, CH_MIN_TIP)
INT_CHANNELS = (CH_DIRECTION, CH_EASING, CH_HIERARCHY, CH_ROOT_MODE,
                CH_ROOT_AXIS, CH_TIMING, CH_SEED, CH_GROW_MODE,
                CH_SEGMENT_MODE, CH_SAMPLES, CH_WEIGHTS, CH_PASS)
STRING_CHANNELS = (CH_ROOT_SET,)

HINT_DIRECTION = [(0, "From Root"), (1, "To Root")]
HINT_ROOT_MODE = [(0, "Selection Set"), (1, "Lowest Point"), (2, "Longest Curve")]
HINT_TIMING = [(0, "Arc Length"), (1, "Normalized"), (2, "Simultaneous")]
HINT_EASING = [(0, "Linear"), (1, "Smoothstep"), (2, "Ease In"), (3, "Ease Out")]
HINT_GROW_MODE = [(0, "Stretch"), (1, "Fixed")]
HINT_SEGMENT_MODE = [(0, "Count"), (1, "Length")]
SEGMENT_BY_COUNT = 0
SEGMENT_BY_LENGTH = 1

# Range hints are typed by prefix: "%min"/"%max" for FLOAT channels (read as
# value x 10000), "&min"/"&max" for INTEGER channels (read as-is).
HINT_PERCENT = [(0, "%min"), (10000, "%max")]
HINT_SEGMENTS = [(2, "&min"), (512, "&max")]
HINT_SEED = [(0, "&min"), (100000, "&max")]
SEGMENTS_DEFAULT = 32
ROOT_SET_DEFAULT = "root"

# Selection sets written onto the output polylines, for Select By Set
# downstream. Structural ones are per piece, state ones change with Growth.
SET_ROOT = "CG_Root"
SET_TERMINAL = "CG_Terminal"
SET_WAITING = "CG_Waiting"
SET_GROWING = "CG_Growing"
SET_DONE = "CG_Done"

# Hierarchy and splitting do not depend on Growth, so they are cached. The
# limit is per process and has to cover every Cable Grow item in the scene.
_CACHE = {}
_CACHE_ORDER = []
_CACHE_LIMIT = 16

# A rebuild on every evaluation means the input geometry changes every frame,
# which is worth one line in the Event Log.
_REBUILDS = []
_REBUILD_WARNED = [0.0]


def _say(text):
    """lx.out that never takes the evaluation down with it. Only used on
    rebuilds and errors, never on the per-frame path."""
    try:
        lx.out("[qkCable] %s" % text)
    except Exception:
        pass


def _edit_flags(with_maps):
    """Every LXf_MESHEDIT flag this operation can trigger: geometry, the
    positions of new points, tags on new polygons, and the polygon type
    (curve polygons become line polygons)."""
    flags = lx.symbol.f_MESHEDIT_GEOMETRY
    for name in ("f_MESHEDIT_POSITION", "f_MESHEDIT_POL_TAGS",
                 "f_MESHEDIT_POL_TYPE"):
        flags |= getattr(lx.symbol, name, 0)
    if with_maps:
        flags |= getattr(lx.symbol, "f_MESHEDIT_MAP_OTHER", 0)
    return flags


def _with_sets(tags, names):
    """The piece's tags plus output selection sets in the PICK tag."""
    pick_type = getattr(lx.symbol, "i_POLYTAG_PICK", None)
    if pick_type is None:
        return tags
    existing = [part.strip() for part in (tags or {}).get(pick_type, "").split(";")
                if part.strip() and not part.strip().startswith("CG_")]
    merged = dict(tags or {})
    merged[pick_type] = ";".join(existing + list(names))
    return merged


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

        # Growth
        add(CH_GROWTH, lx.symbol.sTYPE_PERCENT, 1.0, hint=HINT_PERCENT)
        add(CH_TRAIL, lx.symbol.sTYPE_PERCENT, 0.0, hint=HINT_PERCENT)
        add(CH_DIRECTION, lx.symbol.sTYPE_INTEGER, 0, True, HINT_DIRECTION)
        add(CH_EASING, lx.symbol.sTYPE_INTEGER, 0, True, HINT_EASING)
        # Hierarchy
        add(CH_HIERARCHY, lx.symbol.sTYPE_BOOLEAN, 1, True)
        add(CH_ROOT_MODE, lx.symbol.sTYPE_INTEGER, 1, True, HINT_ROOT_MODE)
        chan.NewChannel(CH_ROOT_SET, lx.symbol.sTYPE_STRING)
        chan.SetStorage(lx.symbol.sTYPE_STRING)
        add(CH_ROOT_AXIS, lx.symbol.sTYPE_AXIS, 1, True)
        add(CH_TOLERANCE, lx.symbol.sTYPE_DISTANCE, 0.01)
        # Timing
        add(CH_TIMING, lx.symbol.sTYPE_INTEGER, 0, True, HINT_TIMING)
        add(CH_DELAY, lx.symbol.sTYPE_PERCENT, 0.0, hint=HINT_PERCENT)
        add(CH_VARIATION, lx.symbol.sTYPE_PERCENT, 0.0, hint=HINT_PERCENT)
        add(CH_SEED, lx.symbol.sTYPE_INTEGER, 0, True, HINT_SEED)
        # Output
        add(CH_GROW_MODE, lx.symbol.sTYPE_INTEGER, 0, True, HINT_GROW_MODE)
        add(CH_SEGMENT_MODE, lx.symbol.sTYPE_INTEGER, 0, True, HINT_SEGMENT_MODE)
        add(CH_SAMPLES, lx.symbol.sTYPE_INTEGER, SEGMENTS_DEFAULT, True,
            HINT_SEGMENTS)
        add(CH_SEGMENT_LENGTH, lx.symbol.sTYPE_DISTANCE, 0.02)
        add(CH_WEIGHTS, lx.symbol.sTYPE_BOOLEAN, 0, True)
        # Interpolate input maps (weight/RGB/RGBA) onto the output points.
        add(CH_PASS, lx.symbol.sTYPE_BOOLEAN, 1, True)
        # Minimum tip length: no piece ever becomes visible shorter than this.
        # Behind Cable Geometry the sheath keeps its junction that way, and
        # the strands sit on the wires instead of the remaining sheath.
        # Useful from about one cable diameter; 0 = sliver.
        add(CH_MIN_TIP, lx.symbol.sTYPE_DISTANCE, 0.0)

    def pkg_TestInterface(self, guid):
        return lx.service.GUID().Compare(guid, lx.symbol.u_PACKAGEINSTANCE) == 0

    def pkg_Attach(self):
        return Instance()


class MeshOp(lxifc.MeshOperation):

    def __init__(self):
        self.growth = 1.0
        self.trail = 0.0
        self.direction = ct.DIR_FROM_ROOT
        self.easing = ct.EASE_LINEAR
        self.hierarchy = True
        self.root_mode = ct.ROOT_LOWEST
        self.root_set = ROOT_SET_DEFAULT
        self.root_axis = 1
        self.tolerance = 0.01
        self.timing = ct.TIMING_ARCLENGTH
        self.delay = 0.0
        self.variation = 0.0
        self.seed = 0
        self.grow_mode = ct.GROW_STRETCH
        self.segment_mode = SEGMENT_BY_COUNT
        self.segments = SEGMENTS_DEFAULT
        self.segment_length = 0.02
        self.weight_maps = False
        self.pass_maps = True
        self.min_tip = 0.0

    # -- what the hierarchy depends on -----------------------------------

    def _topology_key(self, fingerprint):
        """Everything that affects the hierarchy. Growth and trail excluded."""
        return (fingerprint, round(self.tolerance, 9), self.hierarchy,
                self.root_mode, self.root_set, self.root_axis, self.timing,
                round(self.delay, 6), round(self.variation, 6), self.seed,
                self._sample_count())

    def _sample_count(self):
        """Internal sampling density: finer than the output so the polyline
        sits on the curve at small Growth values. Capped, because crossing
        and attachment search grow with it."""
        if self.segment_mode == SEGMENT_BY_LENGTH:
            return 128
        return min(max(48, self.segments * 2), 256)

    def _prepare(self, mesh):
        """Read curves, split, build the tree. Cached when possible.

        Returns (entries, pieces, total_duration, weight_context).
        """
        root_set = self.root_set if self.root_mode == ct.ROOT_SELECTION else None
        entries = sampling.read_polygons(mesh, root_set)
        if not entries:
            return entries, None, 0.0, None

        key = self._topology_key(sampling.fingerprint(entries))
        cached = _CACHE.get(key)
        if cached is not None:
            return (entries,) + cached

        curves = sampling.build_curves(mesh, entries,
                                       sample_count=self._sample_count())
        if not curves:
            return entries, None, 0.0, None

        pieces, total, _splits = ct.prepare(
            curves,
            tolerance=max(self.tolerance, 1e-6),
            root_mode=self.root_mode,
            root_axis=self.root_axis,
            timing=self.timing,
            delay=self.delay,
            hierarchy=self.hierarchy,
            variation=self.variation,
            seed=self.seed)
        wctx = ct.weight_context(pieces)
        self._note_rebuild()

        _CACHE[key] = (pieces, total, wctx)
        _CACHE_ORDER.append(key)
        while len(_CACHE_ORDER) > _CACHE_LIMIT:
            _CACHE.pop(_CACHE_ORDER.pop(0), None)
        return entries, pieces, total, wctx

    def _note_rebuild(self):
        """Warn once when the hierarchy is rebuilt on every evaluation."""
        now = time.time()
        _REBUILDS.append(now)
        del _REBUILDS[:-12]
        if len(_REBUILDS) >= 12 and now - _REBUILDS[0] < 30.0 \
                and now - _REBUILD_WARNED[0] > 60.0:
            _REBUILD_WARNED[0] = now
            _say("NOTE: the hierarchy has been rebuilt %d times in %.0f s. "
                 "The input curves change on every evaluation, so nothing "
                 "can be cached. Typical causes: a deformer above Cable "
                 "Grow, or a second Cable Grow reading the output of the "
                 "first." % (len(_REBUILDS), now - _REBUILDS[0]))

    # -- the MeshOperation interface ----------------------------------------

    def mop_Compare(self, other):
        return lx.symbol.iMESHOP_DIFFERENT

    def mop_SetTransform(self, matrix):
        # Accepted and ignored: everything here works in local space.
        pass

    def mop_Clone(self, target, source):
        # Our state is nothing but the channel values, so a fresh MeshOp
        # with the same settings is a faithful clone.
        clone = MeshOp()
        clone.__dict__.update(self.__dict__)
        return clone

    def mop_Evaluate(self, mesh_obj, type, mode):
        try:
            self._evaluate(mesh_obj)
        except Exception:
            # A silent exception makes the meshop look like it does nothing.
            for line in traceback.format_exc().splitlines():
                _say(line)

    def _evaluate(self, mesh_obj):
        mesh = lx.object.Mesh(mesh_obj)
        if not mesh.test():
            return

        entries, pieces, total, wctx = self._prepare(mesh)
        if not pieces:
            return

        # Ease once, globally. Per curve it would break the coupling between
        # a parent branch and its children.
        head = ct.ease(self.growth, self.easing)
        tail = head - self.trail if self.trail > 0.0 else None
        segment_length = (self.segment_length
                          if self.segment_mode == SEGMENT_BY_LENGTH else 0.0)

        extra = None
        if self.pass_maps:
            extra = []
            types = {sampling.vmap_type_id("weight"): 1,
                     sampling.vmap_type_id("rgb"): 3,
                     sampling.vmap_type_id("rgba"): 4}
            found, err = sampling.list_maps(mesh, [t for t in types if t is not None])
            if err:
                _say("Maps could not be listed (%s): nothing is passed "
                     "through." % err)
                found = []
            # Read the values fresh in EVERY evaluation via the entry
            # vertices. The cached pieces carry vertex IDs from the time the
            # cache was built, and point IDs are not stable between two
            # evaluations (that caused flickering thickness).
            used = sorted({piece.entry for piece in pieces})
            entry_fracs = {e: ct.chord_fractions(entries[e]["positions"])
                           for e in used}
            per_map = []           # (name, {entry: (values, has)})
            for name, map_type in found:
                if name.startswith("CG_"):
                    continue       # never read our own output as input
                by_entry = {}
                for e in used:
                    got = sampling.map_values(mesh, map_type, name,
                                              entries[e]["vertices"],
                                              types[map_type])
                    if got is not None:
                        by_entry[e] = got
                if by_entry:
                    per_map.append((name, map_type, by_entry))

        # First pass: visible share per piece, with the Min Tip floor.
        locals_by_index = {}
        for piece in pieces:
            local = ct.progress(piece, head, total, self.direction)
            if self.min_tip > 0.0 and piece.length > 1e-12:
                local = max(local, min(self.min_tip / piece.length, 1.0))
            locals_by_index[piece.index] = local

        # Ride along: until the front of the PARENT piece reaches the
        # junction, the Min Tip stub rides on the growing parent tip -- as a
        # RIGID body: moved AND turned by the parent's tangent turn between
        # junction and front (ct.ride_transform), so wires leave a bent,
        # still-growing sheath at their drawn angle instead of kinking.
        # Composed over the hierarchy (grandchildren ride their riding
        # parent); identity when the front arrives -> seamless get-off.
        by_index = {piece.index: piece for piece in pieces}
        transforms = {}
        no_move = (ct.IDENTITY3, (0.0, 0.0, 0.0))

        def transform_of(piece):
            got = transforms.get(piece.index)
            if got is not None:
                return got
            out = no_move
            par = by_index.get(piece.parent) if piece.parent is not None else None
            if par is not None and par.length > 1e-12:
                a_p, b_p = transform_of(par)
                loc_p = locals_by_index.get(par.index, 1.0)
                from_start = ct.grows_from_start(par, self.direction)
                front = loc_p if from_start else 1.0 - loc_p
                reached = (front >= piece.parent_frac) if from_start \
                    else (front <= piece.parent_frac)
                if reached:
                    out = (a_p, b_p)
                else:
                    rot, goal, now = ct.ride_transform(par, piece.parent_frac, front)
                    rg = ct.mat_vec(rot, goal)
                    b_l = (now[0] - rg[0], now[1] - rg[1], now[2] - rg[2])
                    ab = ct.mat_vec(a_p, b_l)
                    out = (ct.mat_mul(a_p, rot),
                           (ab[0] + b_p[0], ab[1] + b_p[1], ab[2] + b_p[2]))
            transforms[piece.index] = out
            return out

        polylines = []
        rows = [] if self.weight_maps else None
        for piece in pieces:
            local = locals_by_index[piece.index]
            tail_local = (ct.progress(piece, tail, total, self.direction)
                          if tail is not None else 0.0)
            fractions = ct.polyline_fractions(
                piece, local, self.direction, self.segments, self.grow_mode,
                tail=tail_local, segment_length=segment_length)
            points = ct.polyline_points(piece, fractions)
            mat, off = transform_of(piece)
            if mat is not ct.IDENTITY3 or off != (0.0, 0.0, 0.0):
                points = [ct.mat_vec(mat, pt) for pt in points]
                points = [(pt[0] + off[0], pt[1] + off[1], pt[2] + off[2])
                          for pt in points]

            sets = []
            if piece.is_root:
                sets.append(SET_ROOT)
            if wctx.terminal.get(piece.index):
                sets.append(SET_TERMINAL)
            if local <= 0.0 or tail_local >= 1.0:
                sets.append(SET_WAITING)
            elif local >= 1.0:
                sets.append(SET_DONE)
            else:
                sets.append(SET_GROWING)
            polylines.append((points, _with_sets(piece.tags, sets)))

            if rows is not None:
                rows.append(ct.polyline_weights(piece, fractions, local,
                                                self.direction, wctx, head,
                                                total))
            if extra is not None:
                per_poly = {}
                span = piece.span_hi - piece.span_lo
                u_list = [piece.span_lo + f * span for f in fractions]
                for name, map_type, by_entry in per_map:
                    got = by_entry.get(piece.entry)
                    if got is None:
                        continue
                    values, has = got
                    prows = ct.interp_fraction_values(
                        entry_fracs[piece.entry], values, has, u_list)
                    if prows is not None:
                        per_poly[name] = (map_type, prows)
                extra.append(per_poly)

        sampling.write_polylines(mesh, entries, polylines, weights=rows,
                                 names=ct.WEIGHT_NAMES, extra=extra)
        mesh.SetMeshEdits(_edit_flags(self.weight_maps or bool(extra)))


class Modifier(lxifc.Modifier):

    def __init__(self, item, evaluation):
        self.attr = lx.object.Attributes(evaluation)
        self.indices = {}

        item = lx.object.Item(item)
        if not item.test():
            return

        self.output = evaluation.AddChannelName(
            item, lx.symbol.sICHAN_MESHOP_OBJ, lx.symbol.fECHAN_WRITE)
        # No AddTime(): the animated inputs are read below, and that is
        # dependency enough.
        for name in FLOAT_CHANNELS + INT_CHANNELS + STRING_CHANNELS:
            self.indices[name] = evaluation.AddChannelName(
                item, name, lx.symbol.fECHAN_READ)

    def mod_Test(self, item, index):
        return True

    def _read(self, name, getter, default):
        index = self.indices.get(name)
        if index is None:
            return default
        try:
            return getter(index)
        except Exception:
            return default

    def mod_Evaluate(self):
        flt = lambda name, default: self._read(name, self.attr.GetFlt, default)
        integer = lambda name, default: self._read(name, self.attr.GetInt, default)

        op = MeshOp()
        op.growth = min(max(flt(CH_GROWTH, 1.0), 0.0), 1.0)
        op.trail = min(max(flt(CH_TRAIL, 0.0), 0.0), 1.0)
        op.direction = integer(CH_DIRECTION, 0)
        op.easing = integer(CH_EASING, 0)

        op.hierarchy = bool(integer(CH_HIERARCHY, 1))
        op.root_mode = integer(CH_ROOT_MODE, 1)
        op.root_set = (self._read(CH_ROOT_SET, self.attr.GetString, "") or "").strip() \
            or ROOT_SET_DEFAULT
        op.root_axis = integer(CH_ROOT_AXIS, 1)
        op.tolerance = flt(CH_TOLERANCE, 0.01)

        op.timing = integer(CH_TIMING, 0)
        op.delay = min(max(flt(CH_DELAY, 0.0), 0.0), 1.0)
        op.variation = min(max(flt(CH_VARIATION, 0.0), 0.0), 1.0)
        op.seed = integer(CH_SEED, 0)

        op.grow_mode = integer(CH_GROW_MODE, 0)
        op.segment_mode = integer(CH_SEGMENT_MODE, 0)
        # A scene saved while an old build had the field stuck at 0 still
        # carries that 0: anything below the minimum means "use the default".
        segments = integer(CH_SAMPLES, SEGMENTS_DEFAULT)
        op.segments = SEGMENTS_DEFAULT if segments < 2 else min(segments, 512)
        op.segment_length = max(flt(CH_SEGMENT_LENGTH, 0.02), 1e-5)
        op.weight_maps = bool(integer(CH_WEIGHTS, 0))
        op.pass_maps = bool(integer(CH_PASS, 1))
        op.min_tip = max(flt(CH_MIN_TIP, 0.0), 0.0)

        reference = lx.object.ValueReference(self.attr.Value(self.output, 1))
        reference.SetObject(op)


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
    # No selection evaluation attached: the root is picked by a selection
    # set read off the polygon tags, so evaluation depends on the mesh alone.
    lx.symbol.sPMODEL_SELECTIONTYPES: lx.symbol.sSELOP_TYPE_NONE,
}
if hasattr(lx.symbol, "sPMODEL_NOTRANSFORM"):
    _PACKAGE_TAGS[lx.symbol.sPMODEL_NOTRANSFORM] = "true"

lx.bless(Package, SERVER_NAME, _PACKAGE_TAGS)
