#python
"""Commands for Cable Geometry.

    qk.cablegeo.add          add the op to the selected mesh; set a Cable Sim
                             op on the same mesh to Output Type = Polyline
    qk.cablegeo.radiusMap    popup of the weight maps for the radiusMap channel
    qk.cablegeo.check        roles, junctions, ring counts and warnings of the
                             last evaluation
    qk.cablegeo.assignSlots  slot order of the wires by exit angle into slotOrder

The popup follows the pattern of the python3kit (lxserv/cmd_SelSetHelper.py):
a string argument with fCMDARG_QUERY, cmd_Query writes via
ValueArray.AddString, arg_UIValueHints returns BasicHints with
fVALHINT_POPUPS. The native vertex map popup (sTYPE_VERTMAPNAME) would need
uiv_VertmapType, which lxifc.py lacks.
"""

import traceback

import lx
import lxu.command

import qk_cable_bootstrap as _boot

_boot.install_libs_path()

GEO_TYPE = "qkcablegeo"
SIM_TYPE = "qkcablesim"
DEFAULT_INTERNAL = "(default)"
NONE = "(none)"
MISSING = " (missing)"


def _out(text):
    lx.out("[qkCable Geo] %s" % text)


def _set(channel, value, item_type=GEO_TYPE, item=None):
    """item.channel on the selection, or with item:<ident> on exactly that
    item."""
    if isinstance(value, str):
        value = "{%s}" % value
    target = " item:{%s}" % item if item else ""
    lx.eval("item.channel %s$%s %s%s" % (item_type, channel, value, target))


class AddCommand(lxu.command.BasicCommand):
    """meshop.create like qk.cable.add. If the mesh already has Cable Sim,
    that op should output polylines: otherwise the curves are sampled twice."""

    def cmd_Flags(self):
        return lx.symbol.fCMD_UNDO

    def basic_Execute(self, msg, flags):
        try:
            self._run()
        except Exception:
            for line in traceback.format_exc().splitlines():
                _out(line)

    def _run(self):
        import modo
        from qkcable_modo import setup_ui
        setup_ui.numpy_ready()           # offers the one-time setup if needed
        meshes = [i for i in modo.Scene().selected if i.type == "mesh"]
        if not meshes:
            _out("Select the mesh that holds your curves first (draw the curves, "
                 "then add Cable Geometry).")
        lx.eval("meshop.create %s" % GEO_TYPE)
        if not meshes:
            return
        _out("Cable Geometry added to %s. Cables have real-world size: Radius is "
             "3 mm by default -- zoom in or raise Radius. For a sheath with wires "
             "set Wire Radius." % ", ".join(m.name for m in meshes))
        mesh_ids = set(m.id for m in meshes)
        for op in modo.Scene().items(SIM_TYPE):
            try:
                targets = [o.id for o in modo.ItemGraph(op, "deformers").forward()]
            except Exception:
                continue
            if not mesh_ids.intersection(targets):
                continue
            current = self._channel(op, "outputType")
            if current in (0, "0", "Polyline"):
                continue
            _set("outputType", 0, SIM_TYPE, item=op.id)
            after = self._channel(op, "outputType")
            if after in (0, "0", "Polyline"):
                _out("%s: Output Type set to Polyline (Cable Geometry samples by itself). "
                     "Output Detail 2 to 4 recommended." % op.name)
            else:
                _out("%s: please set Output Type to Polyline by hand (it is %s)."
                     % (op.name, after))
        _out("Cable Geometry must sit ABOVE Cable Sim in the stack (evaluated after it).")

    @staticmethod
    def _channel(item, name):
        try:
            return item.channel(name).get()
        except Exception:
            return None


class _MapHints(lxu.command.BasicHints):
    """Like hint_PickWorkingSet in cmd_SelSetHelper.py."""

    def __init__(self, entries):
        self._entries = entries
        # Selection notifier only. With sNOTIFIER_MESHES Modo rebuilt the list
        # on EVERY mesh change -- every frame while scrubbing. A newly created
        # map therefore shows up after the selection changes.
        self._notifiers = [(lx.symbol.sNOTIFIER_SELECT, "item +t")]

    def uiv_Flags(self):
        return lx.symbol.fVALHINT_POPUPS

    def uiv_PopCount(self):
        return len(self._entries)

    def uiv_PopInternalName(self, index):
        return self._entries[index][0]

    def uiv_PopUserName(self, index):
        return self._entries[index][1]


class _MapCommand(lxu.command.BasicCommand):
    """Popup of a vertex map for a string channel of the selected op.
    Empty channel = Automatic (AUTO_MAPS in order); "(none)" = no map."""
    CHANNEL = ""
    AUTO_MAPS = ()
    MAP_KIND = "weight"

    def __init__(self):
        lxu.command.BasicCommand.__init__(self)
        self.dyna_Add("name", lx.symbol.sTYPE_STRING)
        self.basic_SetFlags(0, lx.symbol.fCMDARG_QUERY)

    def cmd_Flags(self):
        return lx.symbol.fCMD_UNDO

    def _stored(self):
        import modo
        ops = [i for i in modo.Scene().selected if i.type == GEO_TYPE]
        if not ops:
            return None
        try:
            return ops[0].channel(self.CHANNEL).get() or ""
        except Exception:
            return ""

    def _map_names(self):
        """Maps of the base mesh (MeshProvider 'read'). The popup deliberately
        does NOT read the evaluated mesh: that would evaluate the whole stack
        including this op from the UI. The output of Cable Sim
        (cable_sim_radius) is therefore covered by Automatic."""
        try:
            from qkcable_modo import meshio, scene_reader as sr
            _op, mesh_item, err = sr.selected_op_and_mesh(GEO_TYPE)
            if err or mesh_item is None:
                return []
            found, err = meshio.list_maps(sr.base_mesh(mesh_item), [meshio.vmap_type(self.MAP_KIND)])
            return [] if err else sorted(set(name for name, _t in found))
        except Exception:
            return []

    def _entries(self):
        stored = self._stored() or ""
        names = self._map_names()
        entries = [(DEFAULT_INTERNAL, "Automatic (%s)" % " / ".join(self.AUTO_MAPS)), (NONE, NONE)]
        entries += [(n, n) for n in names]
        if stored and stored != NONE and stored not in names:
            entries.append((stored, stored + MISSING))
        return entries

    def basic_Execute(self, msg, flags):
        name = (self.dyna_String(0, "") or "").strip()
        if name.endswith(MISSING):
            name = name[:-len(MISSING)]
        if name == DEFAULT_INTERNAL:
            name = ""
        try:
            _set(self.CHANNEL, name)
        except Exception as exc:
            _out("%s could not be set: %s" % (self.CHANNEL, exc))

    def cmd_Query(self, index, va):
        stored = self._stored()
        value = DEFAULT_INTERNAL if not stored else stored
        va = lx.object.ValueArray(va)
        va.AddString(value)
        return lx.result.OK

    def arg_UIValueHints(self, index):
        return _MapHints(self._entries())


class RadiusMapCommand(_MapCommand):
    CHANNEL, AUTO_MAPS, MAP_KIND = "radiusMap", ("cable_sim_radius", "cable_radius"), "weight"


class CheckCommand(lxu.command.BasicCommand):
    """qk.cablegeo.check -- reports how the last evaluation built the cables:
    roles, junctions, ring counts, warnings, point and polygon counts."""

    def cmd_Flags(self):
        return lx.symbol.fCMD_UI

    def basic_Execute(self, msg, flags):
        try:
            self._run()
        except Exception:
            for line in traceback.format_exc().splitlines():
                _out(line)

    def _run(self):
        from qkcable_modo import scene_reader as sr
        op, _mesh_item, err = sr.selected_op_and_mesh(GEO_TYPE)
        if err:
            _out(err)
            return
        rep = _last_report(op)
        if rep is None:
            _out("No report for this op yet: let it evaluate once (change the frame).")
            return
        _out("Check Geometry: %d paths -> %d points, %d polygons"
             % (rep["paths"], rep["points"], rep["polys"]))
        for line in rep["report"]:
            _out("  " + line)
        for line in rep["notes"]:
            _out("  Warning: " + line)
        if not rep["notes"]:
            _out("  No warnings.")


def _last_report(op):
    """Report of this op's last evaluation (qk_cable_geo_op._REPORTS). Modo
    loads lxserv modules by name, so they are in sys.modules."""
    try:
        import qk_cable_geo_op
        return qk_cable_geo_op._REPORTS.get(op.id)
    except Exception:
        return None


class AssignSlotsCommand(lxu.command.BasicCommand):
    """qk.cablegeo.assignSlots -- sort the wires' slot order at the current
    frame by exit angle so nothing crosses, and write it as text into the
    slotOrder channel. The op does NOT sort in every evaluation (that would
    not be stable over time); it only remembers the suggestion, and this
    command applies it once."""

    def cmd_Flags(self):
        return lx.symbol.fCMD_UNDO

    def basic_Execute(self, msg, flags):
        try:
            import modo
            ops = [i for i in modo.Scene().selected if i.type == GEO_TYPE]
            if not ops:
                _out("Assign Slots: please select the Cable Geometry op.")
                return
            rep = _last_report(ops[0])
            if rep is None:
                _out("Assign Slots: this op has not been evaluated yet (change the frame).")
                return
            if not rep["suggestion"]:
                _out("Assign Slots: no mouth with wires found.")
                return
            _set("slotOrder", rep["suggestion"])
            _out("Assign Slots: slot order %s set (wires as input index, @ start angle)."
                 % rep["suggestion"])
        except Exception:
            for line in traceback.format_exc().splitlines():
                _out(line)


lx.bless(AddCommand, "qk.cablegeo.add")
lx.bless(AssignSlotsCommand, "qk.cablegeo.assignSlots")
lx.bless(CheckCommand, "qk.cablegeo.check")
lx.bless(RadiusMapCommand, "qk.cablegeo.radiusMap")
