#python
"""Cable Sim -- mesh operation that plays back a baked cable cache.

The Package defines the channels, the EvalModifier creates one Modifier per
item, which reads the channels and writes a MeshOp object to meshOpObj.

The operation is a pure function of channel values and the cache file. It
never reads the scene, never writes files, starts no threads and keeps no lx
objects between two evaluations.

Without a loadable cache it does nothing: the drawn curves pass through.
"""

import os
import time
import traceback

import lx
import lxifc

import qk_cable_bootstrap as _boot

_boot.install_libs_path()      # before the first numpy import

from qkcable_modo import meshio

SERVER_NAME = "qkcablesim"

CH_INPUT = "inputMode"
CH_PROGRESS = "progress"
CH_DRIVER = "driverValue"
CH_DRIVER_MIN = "driverMin"
CH_DRIVER_MAX = "driverMax"
CH_CACHE = "cacheFile"
CH_SCENE_DIR = "sceneDir"
CH_RADIUS_MAP = "radiusMap"
CH_NORMAL_MAP = "normalMap"
CH_COLOR_MAPS = "colorMaps"
CH_BEFORE = "beforeStart"
CH_AFTER = "afterEnd"
CH_OUT_TYPE = "outputType"
CH_OUT_DETAIL = "outputDetail"

CH_GROWTH = "growth"
CH_MIN_TIP = "growthMinTip"
FLOAT_CHANNELS = (CH_PROGRESS, CH_DRIVER, CH_DRIVER_MIN, CH_DRIVER_MAX,
                  CH_GROWTH, CH_MIN_TIP)
INT_CHANNELS = (CH_INPUT, CH_RADIUS_MAP, CH_NORMAL_MAP, CH_COLOR_MAPS,
                CH_OUT_TYPE, CH_OUT_DETAIL, CH_BEFORE, CH_AFTER)
STRING_CHANNELS = (CH_CACHE, CH_SCENE_DIR)

INPUT_PERCENT = 0
INPUT_DRIVER = 1
INPUT_TIMELINE = 2
HINT_INPUT = [(INPUT_PERCENT, "Percent"), (INPUT_DRIVER, "Driver Value"),
              (INPUT_TIMELINE, "Timeline")]
# Range hints are typed by prefix: "%min"/"%max" for FLOAT channels
# (value times 10000), "&min"/"&max" for INTEGER channels.
HINT_PERCENT = [(0, "%min"), (10000, "%max")]
HINT_SAMPLES = [(4, "&min"), (500, "&max")]
HINT_OUT_TYPE = [(0, "Polyline"), (1, "Curve"), (2, "B-Spline")]
HINT_DETAIL = [(1, "&min"), (16, "&max")]
HINT_GOAL = [(0, "Off"), (1, "Hint"), (2, "Hold")]
HINT_OUTSIDE = [(0, "Hold"), (1, "Loop"), (2, "Ping-Pong")]
HINT_QUALITY = [(0, "Fine"), (1, "Normal")]
# No commas in hint texts (suspected to break loading the form).
HINT_PRESET = [(0, "Silicone"), (1, "Sheathed Soft"),
               (2, "Single Strand"), (3, "Sheathed Stiff")]

# Loaded caches per path: (mtime, Cache or None).
_CACHES = {}
_CACHE_LIMIT = 16
_WARNED = {}
# Resolved paths: (cacheFile, sceneDir) -> file found. Evaluation may come
# from worker threads, hence a lock.
_RESOLVED = {}
_LOCK = None
try:
    import threading as _threading
    _LOCK = _threading.Lock()
except Exception:
    _LOCK = None


def _say(text):
    """lx.out that never takes the evaluation down. Never in the per-frame path."""
    try:
        lx.out("[qkCable] %s" % text)
    except Exception:
        pass


def _say_once(key, text):
    """The same message at most every 30 s: the op is evaluated per frame,
    a missing cache must not flood the log."""
    now = time.time()
    if now - _WARNED.get(key, 0.0) > 30.0:
        _WARNED[key] = now
        _say(text)


def _resolve(cache_file, scene_dir):
    """Find the file for the channel value: relative to every folder in
    sceneDir, absolute, or for an old absolute path as cablesim/<name> in one
    of the folders (qkcable.paths). None if nothing is there -- then the log
    says once where it looked."""
    from qkcable import paths
    key = (cache_file, scene_dir)
    hit = _RESOLVED.get(key)
    if hit is not None and os.path.isfile(hit):
        return hit
    found, tried = paths.resolve(cache_file, paths.split_dirs(scene_dir))
    if found is None:
        if not paths.looks_absolute(cache_file) and not paths.split_dirs(scene_dir):
            _say_once(("nodir", cache_file), "Cache path %s is relative, but the Scene "
                      "Folders channel is empty. Select the op and press Relink Cache."
                      % cache_file)
        else:
            _say_once(("missing", key), "Cache not found: %s. Searched in: %s. Press "
                      "Relink Cache once on this machine (with the op selected)."
                      % (cache_file, "; ".join(tried) or "-"))
        return None
    if _LOCK is not None:
        with _LOCK:
            _RESOLVED[key] = found
            while len(_RESOLVED) > 64:
                _RESOLVED.pop(next(iter(_RESOLVED)))
    else:
        _RESOLVED[key] = found
    return found


def _load(path):
    """Get the cache; reload when the file's timestamp changes."""
    try:
        mtime = os.path.getmtime(path)
    except Exception:
        _say_once(("missing", path), "Cache not found: %s" % path)
        return None
    hit = _CACHES.get(path)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    try:
        from qkcable import cacheio
        cache = cacheio.read(path)
        _say("Cache loaded: %s (%d samples, %d particles)"
             % (os.path.basename(path), cache.n_samples, cache.poses.shape[1]))
    except Exception as exc:
        cache = None
        _say("Cache not readable (%s): %s" % (exc, path))
    _CACHES[path] = (mtime, cache)
    while len(_CACHES) > _CACHE_LIMIT:
        _CACHES.pop(next(iter(_CACHES)))
    return cache


def _edit_flags(with_maps):
    """Every LXf_MESHEDIT flag this operation can trigger: geometry,
    positions of new points, tags of new polygons, polygon type."""
    flags = lx.symbol.f_MESHEDIT_GEOMETRY
    for name in ("f_MESHEDIT_POSITION", "f_MESHEDIT_POL_TAGS",
                 "f_MESHEDIT_POL_TYPE"):
        flags |= getattr(lx.symbol, name, 0)
    if with_maps:
        flags |= getattr(lx.symbol, "f_MESHEDIT_MAP_OTHER", 0)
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

        add(CH_INPUT, lx.symbol.sTYPE_INTEGER, INPUT_TIMELINE, True, HINT_INPUT)
        # Growth: trims the played polylines by arc length -- growing cables
        # without ever re-simulating. 100 % (default) = fully grown, no change.
        add(CH_GROWTH, lx.symbol.sTYPE_PERCENT, 1.0)
        # Minimum tip length while growing: no visible rod gets shorter than
        # this; useful from about one cable diameter.
        add(CH_MIN_TIP, lx.symbol.sTYPE_DISTANCE, 0.0)
        # Playback outside the baked range (Input = Timeline only)
        add(CH_BEFORE, lx.symbol.sTYPE_INTEGER, 0, True, HINT_OUTSIDE)
        add(CH_AFTER, lx.symbol.sTYPE_INTEGER, 0, True, HINT_OUTSIDE)
        add(CH_PROGRESS, lx.symbol.sTYPE_PERCENT, 1.0, hint=HINT_PERCENT)
        add(CH_DRIVER, lx.symbol.sTYPE_FLOAT, 0.0)
        add(CH_DRIVER_MIN, lx.symbol.sTYPE_FLOAT, 0.0)
        add(CH_DRIVER_MAX, lx.symbol.sTYPE_FLOAT, 1.0)
        chan.NewChannel(CH_CACHE, lx.symbol.sTYPE_STRING)
        chan.SetStorage(lx.symbol.sTYPE_STRING)
        # Scene folder per machine, separated by |. Set by Simulate and
        # qk.cable.relink; the op reads it because it must not read the scene.
        chan.NewChannel(CH_SCENE_DIR, lx.symbol.sTYPE_STRING)
        chan.SetStorage(lx.symbol.sTYPE_STRING)
        add(CH_RADIUS_MAP, lx.symbol.sTYPE_BOOLEAN, 1, True)
        add(CH_NORMAL_MAP, lx.symbol.sTYPE_BOOLEAN, 1, True)
        add(CH_COLOR_MAPS, lx.symbol.sTYPE_BOOLEAN, 1, True)
        add(CH_OUT_TYPE, lx.symbol.sTYPE_INTEGER, 1, True, HINT_OUT_TYPE)
        add(CH_OUT_DETAIL, lx.symbol.sTYPE_INTEGER, 1, True, HINT_DETAIL)

        # Settings for qk.cable.simulate. The modifier does not read them, so
        # they trigger no re-evaluation.
        add("frameStart", lx.symbol.sTYPE_INTEGER, 0, True)
        add("frameEnd", lx.symbol.sTYPE_INTEGER, 24, True)
        add("frameRest", lx.symbol.sTYPE_INTEGER, 0, True)
        add("goalMode", lx.symbol.sTYPE_INTEGER, 1, True, HINT_GOAL)
        add("goalStrength", lx.symbol.sTYPE_PERCENT, 0.5, hint=HINT_PERCENT)
        add("goalFade", lx.symbol.sTYPE_PERCENT, 0.5, hint=HINT_PERCENT)
        chan.NewChannel("driverChannel", lx.symbol.sTYPE_STRING)
        chan.SetStorage(lx.symbol.sTYPE_STRING)
        # Sim Radius Scale: the bake computes with radius * simScale. Particle
        # and collision point counts drop ~ 1/scale and 1/scale^2; the output
        # (cable_sim_radius, junction radius) carries the REAL radius. The
        # physics are those of the thicker cable (larger bend radii).
        add("simScale", lx.symbol.sTYPE_PERCENT, 1.0)
        # Names of the input maps, empty = default. qk.cable.add fills in the
        # default names so they are visible in the UI.
        for name in ("radiusMapName", "stiffnessMapName", "goalMapName"):
            chan.NewChannel(name, lx.symbol.sTYPE_STRING)
            chan.SetStorage(lx.symbol.sTYPE_STRING)
        add("samples", lx.symbol.sTYPE_INTEGER, 100, True, HINT_SAMPLES)
        add("forwardPass", lx.symbol.sTYPE_BOOLEAN, 1, True)
        add("preset", lx.symbol.sTYPE_INTEGER, 1, True, HINT_PRESET)
        add("radius", lx.symbol.sTYPE_DISTANCE, 0.003)
        add("stiffness", lx.symbol.sTYPE_PERCENT, 1.0)
        add("restShape", lx.symbol.sTYPE_PERCENT, 1.0, hint=HINT_PERCENT)
        add("pinTolerance", lx.symbol.sTYPE_DISTANCE, 0.001)
        for name in ("pinItems", "colliderItems"):
            chan.NewChannel(name, lx.symbol.sTYPE_STRING)
            chan.SetStorage(lx.symbol.sTYPE_STRING)
        add("collide", lx.symbol.sTYPE_BOOLEAN, 1, True)
        add("skin", lx.symbol.sTYPE_DISTANCE, 0.0002)
        # Bake quality (newton.QUALITY). Normal is about four times faster for
        # thin cables.
        add("quality", lx.symbol.sTYPE_INTEGER, 1, True, HINT_QUALITY)

    def pkg_TestInterface(self, guid):
        return lx.service.GUID().Compare(guid, lx.symbol.u_PACKAGEINSTANCE) == 0

    def pkg_Attach(self):
        return Instance()


class MeshOp(lxifc.MeshOperation):

    def __init__(self):
        self.input_mode = INPUT_PERCENT
        self.progress = 1.0
        self.growth = 1.0
        self.growth_min_tip = 0.0
        self.driver = 0.0
        self.driver_min = 0.0
        self.driver_max = 1.0
        self.cache_file = ""
        self.scene_dir = ""
        self.radius_map = True
        self.normal_map = True
        self.color_maps = True
        self.time = 0.0
        self.out_type = 1
        self.out_detail = 1
        self.before = 0
        self.after = 0

    def mop_Compare(self, other):
        return lx.symbol.iMESHOP_DIFFERENT

    def mop_SetTransform(self, matrix):
        pass        # everything here works in local space

    def mop_Clone(self, target, source):
        clone = MeshOp()
        clone.__dict__.update(self.__dict__)
        return clone

    def mop_Evaluate(self, mesh_obj, type, mode):
        try:
            self._evaluate(mesh_obj)
        except Exception:
            # A silent exception would make the op look as if it did nothing.
            for line in traceback.format_exc().splitlines():
                _say(line)

    def _evaluate(self, mesh_obj):
        path = (self.cache_file or "").strip()
        if not path:
            return                              # nothing baked: pass through
        if not _boot.numpy_available():
            _say_once(("numpy",), _boot.MISSING_TEXT)
            return
        path = _resolve(path, self.scene_dir or "")
        if path is None:
            return
        cache = _load(path)
        if cache is None:
            return

        mesh = lx.object.Mesh(mesh_obj)
        if not mesh.test():
            return

        from qkcable import cacheio
        if self.input_mode == INPUT_DRIVER:
            p = cacheio.progress_from_driver(self.driver, self.driver_min,
                                             self.driver_max)
        elif self.input_mode == INPUT_TIMELINE:
            # The cache knows the scene time of every sample: the cable runs
            # with the timeline without keying Progress.
            t_play = self.time
            if cache.times is not None and len(cache.times) >= 2:
                t_play = cacheio.wrap_time(self.time, float(cache.times[0]), float(cache.times[-1]),
                                           int(self.before), int(self.after))
            p = cacheio.progress_from_time(cache, t_play)
            if p is None:
                _say_once(("notimes", path), "This cache holds no times (old "
                          "bake): Input = Timeline falls back to Progress.")
                p = min(max(self.progress, 0.0), 1.0)
        else:
            p = min(max(self.progress, 0.0), 1.0)

        entries = meshio.read_polygons(mesh)
        sources = self._sources(cache, entries, path)
        pick = getattr(lx.symbol, "i_POLYTAG_PICK", None)

        def tags_of(entry):
            return {k: v for k, v in entry["tags"].items() if k != pick}

        # Tags per rod from its source curve. Without sources: material and
        # part of the first curve for all.
        first = tags_of(entries[0]) if entries else {}
        rod_tags = [tags_of(entries[s]) if s is not None else first for s in sources]

        detail = min(max(int(self.out_detail), 1), 16)
        x = cacheio.interpolate(cache, p)
        polys = cacheio.polylines(cache, p, detail, x)
        rod_maps = [dict() for _ in polys]
        if self.color_maps:
            self._color_maps(mesh, entries, sources, rod_maps, path)
        if self.normal_map:
            self._normals(cache, p, detail, x, polys, rod_maps, path)

        if self.growth < 1.0 - 1e-9:
            polys, rod_tags, rod_maps = self._grow(cache, path, polys,
                                                   rod_tags, rod_maps)
        lines = [(pos, rad, rod_tags[r], rod_maps[r]) for r, (pos, rad) in enumerate(polys)]
        meshio.write_polylines(mesh, entries, lines, radius_map=self.radius_map,
                               kind=self.out_type)
        mesh.SetMeshEdits(_edit_flags(self.radius_map or any(rod_maps)))

    def _grow(self, cache, path, polys, rod_tags, rod_maps):
        """Growth < 100 %: trim every played polyline to its arc length window
        (qkcable.growth). Per-point map rows (normals) are trimmed along,
        constant ones (colours) stay. A rod that is not visible yet or too
        short is dropped -- the write path then simply removes its curve."""
        from qkcable import growth
        pl = getattr(cache, "_growth_plan", None)
        if pl is None:
            pl = growth.plan(cache.rods, cache.poses[0].astype(float))
            cache._growth_plan = pl        # lives and dies with the cache object
        wins = growth.windows(pl, self.growth, self.growth_min_tip)
        out_p, out_t, out_m = [], [], []
        for r, (pos, rad) in enumerate(polys):
            per_point = [(name, tv) for name, tv in rod_maps[r].items()
                         if tv[1] is not None and hasattr(tv[1], "__len__")
                         and len(tv[1]) == len(pos)
                         and hasattr(tv[1][0], "__len__")]
            cut = growth.trim(pos, wins[r], rad,
                              *[tv[1] for _n, tv in per_point])
            if cut is None:
                continue
            new_maps = dict(rod_maps[r])
            for (name, tv), rows in zip(per_point, cut[2:]):
                new_maps[name] = (tv[0], [tuple(v) for v in rows])
            out_p.append((cut[0], cut[1]))
            out_t.append(rod_tags[r])
            out_m.append(new_maps)
        return out_p, out_t, out_m

    @staticmethod
    def _sources(cache, entries, path):
        """Source curve per rod as an index into entries, None = unknown.
        If the curve count does not match the bake, all are None."""
        R = len(cache.rods)
        src = cache.rod_source
        if src is None:
            if len(entries) > 1:
                _say_once(("nosrc", path), "Cache without source per cable (old bake): "
                          "tags of the first curve for all, no colours. Simulate again.")
            return [None] * R
        if cache.n_sources != len(entries):
            _say_once(("count", path), "The bake had %d curves, now there are %d: tags "
                      "of the first curve for all, no colours. Simulate again."
                      % (cache.n_sources, len(entries)))
            return [None] * R
        return [int(s) if 0 <= int(s) < len(entries) else None for s in src]

    @staticmethod
    def _color_maps(mesh, entries, sources, rod_maps, path):
        """Pass RGB and RGBA maps of the source curves through: median per
        curve, onto all output points of its rod. Read during playback: a
        colour change needs no new bake."""
        used = sorted(set(s for s in sources if s is not None))
        if not used:
            return
        dims = {meshio.vmap_type("rgb"): 3, meshio.vmap_type("rgba"): 4}
        found, err = meshio.list_maps(mesh, list(dims))
        if err:
            _say_once(("listmaps", path), "RGB/RGBA maps could not be listed (%s); "
                      "colours are not passed through." % err)
            return
        for name, map_type in found:
            if name == meshio.NORMAL_MAP:
                continue
            medians = meshio.map_medians(mesh, map_type, name, dims[map_type],
                                         [entries[s]["vertices"] for s in used])
            value_of = dict(zip(used, medians))
            for r, s in enumerate(sources):
                value = value_of.get(s) if s is not None else None
                if value is not None:
                    rod_maps[r][name] = (map_type, value)

    @staticmethod
    def _normals(cache, p, detail, x, polys, rod_maps, path):
        """cable_normal per output point from the frames in the cache."""
        from qkcable import cacheio
        if cache.frames is None:
            return
        if getattr(cache, "version", 3) < 3:
            _say_once(("oldframes", path), "Old cache: its frames are in world space, "
                      "cable_normal is not written. Simulate again.")
            return
        normals = cacheio.frame_normals(cache, p, detail, x)
        if normals is None:
            _say_once(("frames", path), "The frames in the cache do not match the rods: "
                      "cable_normal is not written.")
            return
        map_type = meshio.vmap_type("rgb")
        for r, n in enumerate(normals):
            if len(n) == len(polys[r][0]):
                rod_maps[r][meshio.NORMAL_MAP] = (map_type, n.tolist())


class Modifier(lxifc.Modifier):

    def __init__(self, item, evaluation):
        self.attr = lx.object.Attributes(evaluation)
        self.indices = {}

        item = lx.object.Item(item)
        if not item.test():
            return

        self.output = evaluation.AddChannelName(
            item, lx.symbol.sICHAN_MESHOP_OBJ, lx.symbol.fECHAN_WRITE)
        # Scene time for Input = Timeline. In an eval modifier the call is
        # ReadTime() ("integer attr = ReadTime()", lxu/attrdesc.py,
        # eval_attach); the value is read with GetFlt. AddTime() belongs to
        # ChannelModSetup and fails silently here.
        self.time_index = None
        try:
            self.time_index = evaluation.ReadTime()
        except Exception as exc:
            _say("ReadTime() not available (%s): Input = Timeline has no "
                 "effect." % exc)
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
        op.input_mode = integer(CH_INPUT, INPUT_PERCENT)
        op.progress = flt(CH_PROGRESS, 1.0)
        op.driver = flt(CH_DRIVER, 0.0)
        op.growth = min(max(flt(CH_GROWTH, 1.0), 0.0), 1.0)
        op.growth_min_tip = max(flt(CH_MIN_TIP, 0.0), 0.0)
        op.driver_min = flt(CH_DRIVER_MIN, 0.0)
        op.driver_max = flt(CH_DRIVER_MAX, 1.0)
        op.cache_file = self._read(CH_CACHE, self.attr.GetString, "") or ""
        op.scene_dir = self._read(CH_SCENE_DIR, self.attr.GetString, "") or ""
        op.radius_map = bool(integer(CH_RADIUS_MAP, 1))
        op.normal_map = bool(integer(CH_NORMAL_MAP, 1))
        op.color_maps = bool(integer(CH_COLOR_MAPS, 1))
        op.out_type = integer(CH_OUT_TYPE, 1)
        op.out_detail = integer(CH_OUT_DETAIL, 1)
        op.before = integer(CH_BEFORE, 0)
        op.after = integer(CH_AFTER, 0)
        if self.time_index is not None:
            try:
                op.time = float(self.attr.GetFlt(self.time_index))
            except Exception:
                op.time = 0.0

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
    # No selection evaluation: the op depends only on the mesh and the cache.
    lx.symbol.sPMODEL_SELECTIONTYPES: lx.symbol.sSELOP_TYPE_NONE,
}
if hasattr(lx.symbol, "sPMODEL_NOTRANSFORM"):
    _PACKAGE_TAGS[lx.symbol.sPMODEL_NOTRANSFORM] = "true"

lx.bless(Package, SERVER_NAME, _PACKAGE_TAGS)
