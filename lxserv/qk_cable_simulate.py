#python
"""qk.cable.simulate, add, checkPins, pinItems, colliderItems, relink.

simulate: reads the drawn curves of the selected Cable Sim op, finds the
pins, collects the world matrices of all pin items per sample, runs the
bake, writes the cache and stores its path on the op. The timeline is never
moved.

add: `meshop.create qkcablesim`.
"""

import os
import tempfile
import time
import traceback

import lx
import lxu.command

import qk_cable_bootstrap as _boot

_boot.install_libs_path()

OP_TYPE = "qkcablesim"
PRESET_KEYS = ("silicone", "sheath_soft", "strand", "sheath_stiff")
# Same texts as HINT_PRESET in qk_cable_op.py. modo.Channel.get() returns the
# hint TEXT for an integer channel with text hints, not the number.
PRESET_LABELS = ("Silicone", "Sheathed Soft", "Single Strand", "Sheathed Stiff")


def _as_index(value, labels, default):
    """Value of a popup channel as an index, whether number or hint text."""
    if isinstance(value, str):
        key = value.replace(",", "").strip().lower()
        for i, label in enumerate(labels):
            if label.lower() == key or label.lower().replace(" ", "") == key.replace(" ", ""):
                return i
        # older hint texts
        legacy = {"silicone very soft": 0, "sheathed soft": 1,
                  "single strand": 2, "sheathed stiff": 3}
        return legacy.get(key, default)
    try:
        return int(value)
    except Exception:
        return default


def _as_int(value, default):
    try:
        return int(value)
    except Exception:
        return default


def _out(text):
    lx.out("[qkCable] %s" % text)


def _set(channel, value, item=None):
    """Set a channel of the selected op. Strings in curly braces.

    item: ident of a specific op instead of the selection (the item: argument
    of item.channel, as used by Foundry's playblast.py). Without item the
    selection applies."""
    if isinstance(value, str):
        value = "{%s}" % value
    target = " item:{%s}" % item if item else ""
    lx.eval("item.channel %s$%s %s%s" % (OP_TYPE, channel, value, target))


def _scene_dir():
    """Folder of the saved scene or None (modo.Scene().filename)."""
    import modo
    try:
        name = modo.Scene().filename
    except Exception:
        name = None
    return (os.path.dirname(name), name) if name else (None, None)


def _cache_path(op):
    """(absolute path to write, value for the cacheFile channel, scene folder).

    The channel gets the path RELATIVE to the scene folder
    (cablesim/<scene>_<op>.qkcable) so the scene can move between machines
    (qkcable.paths). Unsaved scene: temp folder, absolute."""
    from qkcable import paths
    folder_scene, name = _scene_dir()
    if name:
        folder = os.path.join(folder_scene, paths.CACHE_FOLDER)
        try:
            os.makedirs(folder, exist_ok=True)
            stem = os.path.splitext(os.path.basename(name))[0]
            path = os.path.join(folder, "%s_%s.qkcable" % (stem, op.id))
            rel = paths.relative_to(path, folder_scene)
            return path, rel or path, folder_scene
        except Exception as exc:
            _out("Cannot create folder %s (%s), using the temp folder." % (folder, exc))
    else:
        _out("The scene is not saved: the cache goes to the temp folder and may "
             "get cleaned up. Save the scene first to keep it.")
    path = os.path.join(tempfile.gettempdir(), "qkcable_%s.qkcable" % op.id)
    return path, path, None


class AddCommand(lxu.command.BasicCommand):
    def cmd_Flags(self):
        return lx.symbol.fCMD_UNDO

    def basic_Execute(self, msg, flags):
        try:
            from qkcable_modo import setup_ui
            setup_ui.numpy_ready()       # offers the one-time setup if needed
        except Exception:
            pass
        lx.eval("meshop.create %s" % OP_TYPE)
        # Fill in the default input map names so they are visible in the UI.
        # A failure is harmless (empty = default).
        try:
            for chan_name, value in (("radiusMapName", "cable_radius"),
                                     ("stiffnessMapName", "cable_stiffness"),
                                     ("goalMapName", "cable_goal")):
                lx.eval("item.channel %s$%s {%s}" % (OP_TYPE, chan_name, value))
        except Exception:
            pass


class SimulateCommand(lxu.command.BasicCommand):
    def cmd_Flags(self):
        return lx.symbol.fCMD_UI

    CHECK_ONLY = False
    PROFILE = False

    def basic_Execute(self, msg, flags):
        try:
            from qkcable_modo import setup_ui
            if not setup_ui.numpy_ready():
                return
        except Exception:
            pass
        try:
            if self.PROFILE:
                self._run_profiled()
            else:
                self._run()
        except Exception:
            for line in traceback.format_exc().splitlines():
                _out(line)

    def _run_profiled(self):
        """The same bake, wrapped in cProfile (stdlib, no Modo API).

        Writes qkcable_profile.prof (raw stats, for pstats/snakeviz) and
        qkcable_profile.txt (top functions by cumulative and by own time)
        to the temp folder and logs both paths. Covers everything the
        command does: reading the scene, building the graph, solving,
        collision, writing the cache.
        """
        import cProfile
        import io
        import pstats

        prof = cProfile.Profile()
        started = time.time()
        prof.enable()
        try:
            self._run()
        finally:
            prof.disable()
            wall = time.time() - started
            base = os.path.join(tempfile.gettempdir(), "qkcable_profile")
            try:
                prof.dump_stats(base + ".prof")
                buf = io.StringIO()
                stats = pstats.Stats(prof, stream=buf)
                stats.sort_stats("cumulative").print_stats(45)
                stats.sort_stats("tottime").print_stats(45)
                with open(base + ".txt", "w", encoding="utf-8") as fh:
                    fh.write("qkCableKit profile run, %.1f s wall time\n\n"
                             % wall)
                    fh.write(buf.getvalue())
                _out("Profile written: %s.txt (raw data: %s.prof)"
                     % (base, base))
            except Exception as exc:
                _out("Profile could not be written: %s" % exc)

    def _run(self):
        check_only = self.CHECK_ONLY
        ok, text = _boot.numpy_status()
        if not ok:
            _out("Cannot simulate -- %s" % text)
            return
        import modo
        import numpy as np
        from qkcable import cacheio, collider, driver, graph, pins
        from qkcable_modo import scene_reader as sr

        started = time.time()
        try:
            from qkcable import __version__ as kit_version
        except Exception:
            kit_version = "?"
        _out("qkCableKit %s" % kit_version)
        op, mesh_item, err = sr.selected_op_and_mesh()
        if err:
            _out(err)
            return
        n_ops = len([i for i in modo.Scene().selected if i.type == OP_TYPE])
        if n_ops > 1 and not check_only:
            # item.channel acts on the selection: all selected ops would get
            # the same cache.
            _out("%d Cable Sim ops selected. Please select exactly one "
                 "(plus at most its cable mesh)." % n_ops)
            return

        def ch(name, default):
            try:
                value = op.channel(name).get()
                return default if value is None else value
            except Exception:
                return default

        radius = max(float(ch("radius", 0.003)), 1e-5)
        # Sim Radius Scale: bakes with a thicker cable, the output carries the
        # real radius.
        sim_scale = float(np.clip(float(ch("simScale", 1.0)), 0.25, 10.0))
        map_names = sr.map_names(radius=str(ch("radiusMapName", "") or ""),
                                 goal=str(ch("goalMapName", "") or ""),
                                 stiffness=str(ch("stiffnessMapName", "") or ""))
        from qkcable_modo import meshio as _meshio
        clash = [n for n in map_names.values() if n == _meshio.RADIUS_MAP]
        if clash:
            _out("Input map '%s' has the name of the op's output map. An op never "
                 "reads a map it writes itself -- please rename it." % clash[0])
            return
        fps = float(modo.Scene().fps)
        f_start = _as_int(ch("frameStart", 0), 0)
        f_end = _as_int(ch("frameEnd", 24), 24)
        f_rest = _as_int(ch("frameRest", f_start), f_start)
        if f_start == f_end:
            _out("Start Frame and End Frame are the same.")
            return
        if not (min(f_start, f_end) <= f_rest <= max(f_start, f_end)):
            _out("Rest Frame %d lies outside of %d..%d." % (f_rest, f_start, f_end))
            return
        # Sample 0 = Start Frame (progress 0 %), sample N = End Frame.
        t_closed, t_open = f_start / fps, f_end / fps
        t_rest = f_rest / fps
        N = int(np.clip(_as_int(ch("samples", 100), 100), 4, 500))
        preset = PRESET_KEYS[int(np.clip(_as_index(ch("preset", 1), PRESET_LABELS, 1), 0, 3))]
        stiffness = max(float(ch("stiffness", 1.0)), 1e-4)
        rest_shape = float(np.clip(float(ch("restShape", 1.0)), 0.0, 1.0))
        forward = bool(_as_int(ch("forwardPass", 1), 1))
        tolerance = max(float(ch("pinTolerance", 0.001)), 0.0)
        pin_ids = [x for x in (ch("pinItems", "") or "").split(";") if x]
        col_ids = [x for x in (ch("colliderItems", "") or "").split(";") if x]
        use_colliders = bool(_as_int(ch("collide", 1), 1))
        skin = max(float(ch("skin", 0.0002)), 0.0)
        from qkcable import newton
        quality = newton.QUALITY_NAMES[int(np.clip(_as_index(ch("quality", 1), ("Fine", "Normal"), 1), 0, 1))]
        qual = newton.QUALITY[quality]
        _out("Quality %s: segments %.0f r, substeps %.0f r, tolerance %.0f %% r"
             % (quality.capitalize(), qual["segment"], qual["substep"], 100 * qual["tol_contact"]))

        driver_spec = (ch("driverChannel", "") or "").strip()
        drv = None
        # Dragging the driving channel onto 'Driver Value' in the Schematic is
        # enough: the same link that feeds playback (Input = Driver Value) also
        # sets the sample distribution. Read via Channel.revLinked, a pure
        # graph query that evaluates nothing. The Driver Channel text field is
        # the fallback without a Schematic link.
        linked = []
        link_err = None
        try:
            linked = op.channel("driverValue").revLinked or []
        except Exception as exc:
            link_err = exc
            linked = []
        if linked:
            src = linked[0]
            drv = (src.item, src.name)
            _out("Driver: %s:%s (Schematic link on Driver Value)"
                 % (src.item.name, src.name))
            if len(linked) > 1:
                _out("Several channels are linked to Driver Value; using the first.")
            if driver_spec:
                _out("The Driver Channel field ('%s') is ignored: the Schematic "
                     "link takes precedence." % driver_spec)
        elif driver_spec:
            if link_err is not None:
                _out("Schematic query on Driver Value failed (%s); using the "
                     "Driver Channel field." % link_err)
            if ":" not in driver_spec:
                _out("Please give the driver channel as ItemName:channelName -- "
                     "or simply drag the channel onto Driver Value of the op in "
                     "the Schematic.")
                return
            item_name, chan_name = driver_spec.rsplit(":", 1)
            try:
                drv = (modo.Scene().item(item_name.strip()), chan_name.strip())
            except Exception:
                _out("Driver item '%s' not found." % item_name)
                return
            _out("Driver: %s:%s (Driver Channel field)" % (drv[0].name, drv[1]))
        times, d_min, d_max, err = sr.sample_times(t_closed, t_open, N, drv, fps=fps)
        if err:
            _out(err)
            return
        if drv:
            # d_min/d_max are the driver values AT THE START and AT THE END
            # frame, not the smaller/larger one: with a falling driver the
            # larger value is in "Driver at Start". The op computes
            # progress = (value - start) / (end - start), clamped to 0..1.
            # chan.get returns angle channels in RADIANS (Modo's internal unit;
            # the UI shows degrees): 90 degrees arrive as 1.5708.
            deg = ""
            try:
                if drv[0].channel(drv[1]).storageType == "angle":
                    deg = (" -- angle channel, in degrees: %.4g to %.4g"
                           % (np.degrees(d_min), np.degrees(d_max)))
            except Exception:
                pass
            _out("Driver value at the Start Frame: %.6g, at the End Frame: %.6g "
                 "(fields Driver at Start / Driver at End)%s." % (d_min, d_max, deg))
            # Does the same channel feed playback? If Driver Value currently
            # sits far outside the sampled range, playback probably reads a
            # DIFFERENT channel (or degrees instead of radians).
            v_now = float(ch("driverValue", 0.0))
            lo, hi = min(d_min, d_max), max(d_min, d_max)
            span = max(hi - lo, 1e-12)
            if v_now < lo - 0.5 * span or v_now > hi + 0.5 * span:
                _out("NOTE: Driver Value is currently %.4g, but the sampled driver "
                     "runs from %.4g to %.4g. Bake and playback must read the same "
                     "channel (angle channels arrive in radians, 90 degrees = "
                     "1.5708) -- otherwise set Driver at Start/End by hand to the "
                     "range Driver Value really covers." % (v_now, d_min, d_max))
        # The sample closest to the Rest Frame is placed exactly on it.
        kr = int(np.argmin(np.abs(np.asarray(times) - t_rest)))
        times = list(times)
        times[kr] = t_rest
        goal_mode = _as_index(ch("goalMode", 1), ("Off", "Hint", "Hold"), 1)
        goal_strength = float(np.clip(float(ch("goalStrength", 0.5)), 0.0, 1.0))
        goal_fade = float(np.clip(float(ch("goalFade", 0.5)), 0.01, 1.0))

        # 1) Read the curves (local space of the cable item), move them to world.
        if sim_scale != 1.0:
            _out("Sim Radius Scale %.0f %%: baking with %.1f x the radius (fewer "
                 "particles and collision points), the output carries the real "
                 "radius. The shape is that of the thicker cable." % (100 * sim_scale, sim_scale))
        cables = sr.read_cables(mesh_item, radius * sim_scale,
                                segment_factor=qual["segment"], names=map_names)
        for c in cables:
            # Map radii are real radii; scale them for the sim as well.
            if abs(c["radius"] - radius * sim_scale) > 1e-12:
                c["radius"] = float(c["radius"]) * sim_scale
        if not cables:
            _out("There is no curve in mesh '%s'." % mesh_item.name)
            return
        for note in getattr(sr, "MAP_NOTES", []):
            _out(note)
        Mc_open, pc_open = sr.world_xfrm(mesh_item, t_rest)
        world = [c["points"] @ Mc_open + pc_open for c in cables]
        radii = [c["radius"] for c in cables]
        # Bulge exactly planar curves slightly, otherwise the cable snaps
        # across in one sample when evading sideways (graph.break_symmetry).
        world, bent = graph.break_symmetry(world, radii)
        if bent:
            _out("%d curve(s) lie exactly in a plane: rest shape bulged by 0.1 radius "
                 "out of the plane so the cable does not snap across." % bent)
        r_lo, r_hi = float(min(radii)), float(max(radii))
        # Junctions with a tolerance, also in the middle of another curve.
        # Tolerance: a quarter of the thinnest radius, at least the pin tolerance.
        junction_tol = max(tolerance, 0.25 * r_lo, 1e-6)
        factors = [float(c.get("stiffness", 1.0)) for c in cables]
        if any(abs(f - 1.0) > 1e-6 for f in factors):
            _out("Stiffness per curve (cable_stiffness): %s"
                 % " / ".join("%.2f" % f for f in factors))
        s = graph.build(world, radii, preset=preset, stiffness=stiffness, factors=factors,
                        rest_shape=rest_shape, merge_tol=1e-6, junction_tol=junction_tol)
        branch = int((np.bincount(s.seg.ravel(), minlength=s.n_particles) >= 3).sum())
        if branch:
            _out("%d junction(s) found: %d curves became %d pieces "
                 "(junction tolerance %.1f mm)." % (branch, len(world), len(s.rods), 1e3 * junction_tol))
        elif len(world) > 1:
            _out("No junction found: the %d curves are simulated as separate cables. "
                 "For a junction a curve end must lie on another curve (closer "
                 "than %.1f mm)." % (len(world), 1e3 * junction_tol))
        if s.n_particles > 1500 and sim_scale == 1.0:
            _out("Note: %d particles. If the bake gets too slow, set Sim Radius Scale "
                 "to 200-400 %% (particles ~ 1/scale, collision points "
                 "~ 1/scale^2)." % s.n_particles)
        _out("%d curve(s), %d particles, length %.1f mm, preset %s, radius %s mm"
             % (len(world), s.n_particles, 1e3 * s.total_length(), preset,
                "/".join("%.1f" % (1e3 * r) for r in sorted(set(radii)))))
        # Goal offset per particle (world). Assigned via the nearest drawn
        # position: build may reverse and split rods and snap ends.
        delta_w = np.zeros((s.n_particles, 3))
        if goal_mode and any(c["has_goal"] for c in cables):
            pts_all = np.concatenate([w for c, w in zip(cables, world) if c["has_goal"]])
            del_all = np.concatenate([c["delta"] @ Mc_open for c in cables if c["has_goal"]])
            for i in range(s.n_particles):
                d = np.linalg.norm(pts_all - s.x_rest[i], axis=1)
                j = int(np.argmin(d))
                if d[j] <= 2.0 * junction_tol + 1e-9:
                    delta_w[i] = del_all[j]

        # 2) Pins: every free end (particle with exactly one segment).
        raw = sr.pin_candidates(mesh_item, t_rest)
        cands = []
        flat = []
        for n, lo, hi, M3, pos, load, it in raw:
            if pins.is_degenerate(M3):
                flat.append(n)
                continue
            c = pins.Candidate(n, lo, hi, M3, pos, load)
            c.ref = it          # CAD scenes often have items with the same name: never match by name

            def surface(end_w, reach, c=c):
                """Surface sample points within `reach` around the end (world)."""
                source = c.ref
                try:
                    fwd = c.ref.itemGraph("source").forward()
                    if fwd:
                        source = fwd[0]
                except Exception:
                    pass
                V, F = sr.read_triangles_cached(source)
                if not len(F):
                    return None
                scale = max(float(np.cbrt(abs(np.linalg.det(c.M3)))), 1e-12)
                loc = c.to_local(end_w)[0]
                pad = 1.5 * reach / scale
                tri = V[F]
                near = (np.all(tri.max(axis=1) >= loc - pad, axis=1)
                        & np.all(tri.min(axis=1) <= loc + pad, axis=1))
                if not np.any(near):
                    return None
                pts, _used = collider.sample_triangles(V, F[near], max(reach / scale / 8.0, 1e-5))
                pts = pts[np.all(np.abs(pts - loc) <= pad, axis=1)]
                return c.to_world(pts) if len(pts) else None

            c.load_surface = surface
            cands.append(c)
        if flat:
            _out("%d part(s) with a degenerate world matrix (scale 0) skipped: %s%s"
                 % (len(flat), ", ".join(flat[:5]), " ..." if len(flat) > 5 else ""))
        pin_cands = cands
        if pin_ids:
            pin_cands = [c for c in cands if c.ref.id in pin_ids]
            # Entries without a mesh: locators, groups, nulls (assembly
            # animation). Pins only, never colliders -- they have no surface.
            have = set(c.ref.id for c in pin_cands)
            missing = [i for i in pin_ids if i not in have]
            if missing:
                for n, lo, hi, M3, pos, load, it in sr.transform_candidates(
                        sr.items_by_id(missing), mesh_item, t_rest):
                    if pins.is_degenerate(M3):
                        _out("Pin part %s has a degenerate world matrix (scale 0) "
                             "and is skipped." % n)
                        continue
                    c = pins.Candidate(n, lo, hi, M3, pos, load)
                    c.ref = it
                    c.is_locator = True
                    pin_cands.append(c)
                    _out("Pin part without mesh: %s (%s), the end is bound to its centre."
                         % (n, getattr(it, "type", "?")))
            _out("Pin list: %d of %d listed parts found." % (len(pin_cands), len(pin_ids)))
        col_cands_all = [c for c in cands if c.ref.id in col_ids] if col_ids else cands
        _out("%d parts in the scene, %d pin candidates, %d possible colliders."
             % (len(cands), len(pin_cands), len(col_cands_all)))
        valence = np.bincount(s.seg.ravel(), minlength=s.n_particles)
        found = []
        for ids in s.rods:
            for order in (ids, ids[::-1]):
                if valence[order[0]] != 1:
                    continue
                rod_len = float(np.linalg.norm(np.diff(s.x[ids], axis=0), axis=1).sum())
                pin = pins.find_pin(order, s.x, float(s.radius[order[0]]), rod_len, pin_cands, tolerance,
                                    forced=bool(pin_ids), system_length=s.total_length())
                if pin is None:
                    _out("End at (%.0f, %.0f, %.0f) mm stays FREE: no part in "
                         "reach." % tuple(1e3 * s.x[order[0]]))
                else:
                    _out("Pin: end -> %s (%s)" % (pin.candidate.name, pin.how))
                    found.append(pin)
        if check_only:
            _out("Check Pins: %d end(s) pinned. Nothing simulated, nothing written." % len(found))
            return
        if not found:
            _out("Not a single end is pinned; the cable would just fall. Aborted. "
                 "Draw the ends into the clamp geometry or increase Pin Tolerance.")
            return

        # 3) Poses of all pin items and of the cable item per sample.
        monitor = None
        total = (N + 1) + (2 * N + 1 if forward else N + 1)
        try:
            monitor = lx.Monitor(total)
        except Exception:
            monitor = None

        def tick(*_args):
            # If the user aborts in the progress dialog, step() raises.
            if monitor is not None:
                try:
                    monitor.step()
                except Exception:
                    return False
            return True

        unique = []
        for pin in found:
            if not any(pin.candidate is c for c in unique):
                unique.append(pin.candidate)
        per_item = [[] for _ in unique]
        cable_poses = []
        for t in times:
            for slot, c in enumerate(unique):
                per_item[slot].append(sr.world_xfrm(c.ref, t))
            cable_poses.append(sr.world_xfrm(mesh_item, t))
            tick()
        for slot, c in enumerate(unique):
            angle, way = sr.describe_motion(per_item[slot])
            _out("Pin part %s: rotates %.1f degrees, moves %.1f mm over the range"
                 % (c.name, angle, 1e3 * way))
        poses_by_pin = []
        for pin in found:
            slot = [i for i, c in enumerate(unique) if c is pin.candidate][0]
            poses_by_pin.append(per_item[slot])

        # 3b) Colliders. Parts with the SAME world motion are merged into one
        # point cloud (typically two groups: static, moving with the lid),
        # triangles are read once per source mesh (instances!), and the reach
        # follows from the cable length instead of the radius. Otherwise every
        # query would run over hundreds of CAD parts.
        scene_c, ignore_p, ignore_m = None, None, None
        if use_colliders:
            t_col = time.time()
            rod_max = max(float(np.linalg.norm(np.diff(s.x[ids], axis=0), axis=1).sum())
                          for ids in s.rods)
            pts_all = [s.x[pin.particles] for pin in found]
            for i, pin in enumerate(found):
                for M3, pos in poses_by_pin[i][::max(N // 8, 1)]:
                    pts_all.append(pin.local_points @ M3 + pos)
            pts_all = np.concatenate(pts_all, axis=0)
            if any(valence[ids[0]] == 1 and not any(ids[0] in p.particles for p in found)
                   or valence[ids[-1]] == 1 and not any(ids[-1] in p.particles for p in found)
                   for ids in s.rods):
                grow = rod_max + 4.0 * r_hi              # a free end can go anywhere
            else:
                grow = 0.5 * rod_max + 4.0 * r_hi        # the cable stays in the ellipsoid around its pins
            reach_lo, reach_hi = pts_all.min(0) - grow, pts_all.max(0) + grow
            reach_c = sr.box_corners(reach_lo, reach_hi)
            picks = sorted(set(list(range(0, N + 1, max(N // 4, 1))) + [N, kr]))
            rest_pick = picks.index(kr)
            pin_refs = [pin.candidate for pin in found]

            groups = {}          # motion signature -> {"pts": [...], "rep": cand, "names": [...]}
            n_tris = n_parts = 0
            spacing_used = qual["spacing"] * r_lo
            for c in col_cands_all:
                plist = [sr.world_xfrm(c.ref, times[k]) for k in picks]
                if any(pins.is_degenerate(M3) for M3, _p in plist):
                    continue
                corners = sr.box_corners(c.bbox_min, c.bbox_max)
                near = False
                loc_lo, loc_hi = None, None
                for M3, pos in plist:
                    w = corners @ M3 + pos
                    if np.all(w.max(0) >= reach_lo) and np.all(w.min(0) <= reach_hi):
                        near = True
                    rl = (reach_c - pos) @ pins.safe_inv(M3)
                    loc_lo = rl.min(0) if loc_lo is None else np.minimum(loc_lo, rl.min(0))
                    loc_hi = rl.max(0) if loc_hi is None else np.maximum(loc_hi, rl.max(0))
                if not near:
                    continue
                source = c.ref
                try:
                    fwd = c.ref.itemGraph("source").forward()
                    if fwd:
                        source = fwd[0]
                except Exception:
                    pass
                V, F = sr.read_triangles_cached(source)
                if not len(F):
                    continue
                tri = V[F]
                inside = (np.all(tri.max(axis=1) >= loc_lo, axis=1)
                          & np.all(tri.min(axis=1) <= loc_hi, axis=1))
                if not np.any(inside):
                    continue
                pts, used = collider.sample_triangles(V, F[inside], qual["spacing"] * r_lo)
                pts = pts[np.all((pts >= loc_lo) & (pts <= loc_hi), axis=1)]
                if not len(pts):
                    continue
                spacing_used = max(spacing_used, used)
                M_o, p_o = plist[rest_pick]
                inv_o = pins.safe_inv(M_o)
                sig = []
                for M3, pos in plist:
                    A = inv_o @ M3
                    sig.append(np.round(np.concatenate([A.ravel(), pos - p_o @ A]), 6).tobytes())
                is_pin = any(c is pr for pr in pin_refs)
                key = (tuple(sig), id(c) if is_pin else None)   # pin parts stay separate
                g = groups.setdefault(key, {"pts": [], "rep": c, "names": [], "pin": c if is_pin else None})
                g["pts"].append(pts @ M_o + p_o)                # world, rest pose
                g["names"].append(c.name)
                n_tris += int(inside.sum())
                n_parts += 1

            cols, col_poses, col_pin = [], [], []
            for g in groups.values():
                rep = g["rep"]
                full = [sr.world_xfrm(rep.ref, tk) for tk in times]
                M_o, p_o = full[kr]
                inv_o = pins.safe_inv(M_o)
                motion = []
                for M3, pos in full:
                    A = inv_o @ M3
                    motion.append((A, pos - p_o @ A))
                cloud = np.concatenate(g["pts"], axis=0)
                label = g["names"][0] if len(g["names"]) == 1 else "%d parts (%s, ...)" % (len(g["names"]), g["names"][0])
                cols.append(collider.PointCollider(label, cloud, 3.0 * r_hi, spacing_used))
                col_poses.append(motion)
                col_pin.append(set([g["pin"]]) if g["pin"] is not None else set())
                # Locator as pin: a connector made of CAD parts hangs below the
                # locator, the cable end sits in these parts, but they are not
                # the pin part. If the group moves exactly like the locator AND
                # lies at the cable end, it counts as pin part for that end --
                # otherwise the penetration check would abort.
                for i, pin in enumerate(found):
                    if not getattr(pin.candidate, "is_locator", False):
                        continue
                    L = poses_by_pin[i]
                    inv_l = pins.safe_inv(L[kr][0])
                    same = True
                    for (A, b), (M3, pos) in zip(motion, L):
                        Al = inv_l @ M3
                        if (np.abs(A - Al).max() > 1e-5
                                or np.abs(b - (pos - L[kr][1] @ Al)).max() > 1e-6):
                            same = False
                            break
                    if not same:
                        continue
                    r_end = float(s.radius[pin.particles[0]])
                    gap = float(np.linalg.norm(cloud - s.x[pin.particles[0]], axis=1).min())
                    if gap <= max(10.0 * r_end, tolerance):
                        col_pin[-1].add(pin.candidate)
                        _out("Collider group %s moves like pin part %s and lies at the "
                             "cable end (%.1f mm): contact there does not count."
                             % (label, pin.candidate.name, 1e3 * gap))
                angle, way = sr.describe_motion(motion)
                _out("Collider group %s: %d points, %s"
                     % (label, len(cloud), "static" if angle < 1e-3 and way < 1e-6
                        else "rotates %.1f degrees, moves %.1f mm" % (angle, 1e3 * way)))
            if cols:
                scene_c = collider.Scene(cols, col_poses, skin, rest_index=kr)
                # A pinned end sits inside its part: there and on the next six
                # particles contact with EXACTLY that part does not count,
                # otherwise collision would push the cable out of the clamp.
                ignore_p = [None] * len(cols)
                ignore_m = [None] * len(cols)
                for pin in found:
                    for ci, pcs in enumerate(col_pin):
                        if not any(pc is pin.candidate for pc in pcs):
                            continue
                        rod = [ids for ids in s.rods if pin.particles[0] in (ids[0], ids[-1])][0]
                        order = rod if rod[0] == pin.particles[0] else rod[::-1]
                        skip = np.asarray(order[:len(pin.particles) + 6], dtype=np.intp)
                        mask_p = np.zeros(s.n_particles, dtype=bool)
                        mask_p[skip] = True
                        if ignore_p[ci] is not None:
                            mask_p |= ignore_p[ci]
                        ignore_p[ci] = mask_p
                        ignore_m[ci] = mask_p[s.seg[:, 0]] | mask_p[s.seg[:, 1]]
                _out("%d parts in reach (%d triangles) merged into %d collider groups, %.1f s."
                     % (n_parts, n_tris, len(cols), time.time() - t_col))
            else:
                _out("No part comes within reach of the cable: baking without collision.")

        # 4) Bake.
        segs = pins.apply_pins(s, found)
        pose_fn = pins.make_pose_fn(found, segs, poses_by_pin, N, kr)
        E = graph.PRESETS[preset][0] * stiffness
        goal = None
        mask = (np.linalg.norm(delta_w, axis=1) > 0.05 * r_lo) & (s.w > 0.0)
        if goal_mode and np.any(mask):
            # The goal applies at the end of the range farther from the Rest Frame.
            ge = 0 if kr >= N - kr else N
            goal = dict(target_fn=pins.make_goal_targets(s, found, poses_by_pin, kr, delta_w, N),
                        mask=mask, strength=goal_strength, fade=goal_fade,
                        end_index=ge, hold=(goal_mode == 2))
            _out("Goal from morph map '%s': %d particles, mode %s, acts at the %s Frame, "
                 "largest offset %.1f mm"
                 % (map_names["goal"], int(mask.sum()), "Hold" if goal_mode == 2 else "Hint",
                    "Start" if ge == 0 else "End", 1e3 * np.linalg.norm(delta_w, axis=1).max()))
        def poll():
            if monitor is None:
                return True
            try:
                monitor.step(0)
            except Exception:
                return False
            return True

        bake_settings = newton.settings_for(quality)
        bake_settings.poll = poll
        # Branched systems (wires at one or both ends) leave the fast banded
        # solver; the cost of the dense solve grows cubically. Say so up front
        # so a long bake does not look like a hang.
        n_seg, n_jnt = int(s.seg.shape[0]), int(s.joint.shape[0])
        if n_jnt and not bool(np.all(s.joint[:, 1] == s.joint[:, 0] + 1)):
            m = 3 * (n_seg + n_jnt)
            _out("Branched system (%d segments, %d joints): dense solver, equation "
                 "system ~%.0f MB per Newton step. Above ~500 segments this gets VERY "
                 "slow -- increase Sim Radius Scale (longer segments) or simulate "
                 "the strands separately." % (n_seg, n_jnt, m * m * 8 / 1e6))
        try:
            result = driver.bake(s, E, pose_fn, N, forward=forward, progress=tick,
                                 settings=bake_settings,
                                 scene=scene_c, ignore_p=ignore_p, ignore_m=ignore_m,
                                 rest_index=kr, goal=goal)
        except ValueError as exc:
            _out("ABORTED: %s" % exc)
            return
        except MemoryError:
            _out("ABORTED: not enough memory for the equation system (branched "
                 "system, dense solver). Increase Sim Radius Scale or simulate the "
                 "strands separately.")
            return
        if result is None:
            _out("Aborted. The previous cache stays unchanged.")
            return
        poses_w, frames, notes = result

        # 5) Back into the local space of the cable item, per pose. The frames
        # as well, otherwise cable_normal would only be right for an unrotated,
        # static cable item.
        poses_l = np.empty_like(poses_w)
        worst = 0.0
        seg_a, seg_b = s.seg[:, 0], s.seg[:, 1]
        for k in range(N + 1):
            Mc, pc = cable_poses[k]
            poses_l[k] = (poses_w[k].astype(float) - pc) @ pins.safe_inv(Mc)
            seg_len = np.linalg.norm(poses_w[k][seg_b].astype(float)
                                     - poses_w[k][seg_a].astype(float), axis=1)
            worst = max(worst, float(np.abs(seg_len / s.l - 1.0).max()))
        frames_l = cacheio.frames_to_local(frames, [Mc for Mc, _pc in cable_poses])

        cache = cacheio.Cache()
        cache.rods = [np.asarray(ids) for ids in s.rods]
        cache.radius = (s.radius / sim_scale).astype(np.float32)
        cache.poses, cache.frames = poses_l.astype(np.float32), frames_l
        cache.driver_min, cache.driver_max = float(d_min), float(d_max)
        cache.mode = 1 if drv else 0
        cache.times = np.asarray(times, dtype=float)
        # Source per rod: piece -> input curve (graph) -> polygon index in the
        # order of meshio.read_polygons (scene_reader).
        cache.rod_source = np.array([int(cables[i].get("source", -1)) if 0 <= i < len(cables)
                                     else -1 for i in s.rod_source], dtype=int)
        cache.n_sources = int(cables[0].get("n_sources", 0))
        lines = list(notes)
        if worst > 1e-3:
            lines.append("WARNING: stretch above 0.1 percent -- the cable is too short "
                         "or under tension in at least one pose.")
        cache.notes = "\n".join(lines)
        path, stored, folder = _cache_path(op)
        cacheio.write(path, cache)

        _set("cacheFile", stored)
        if folder:
            from qkcable import paths
            _set("sceneDir", paths.add_dir(ch("sceneDir", "") or "", folder))
        if drv:
            _set("driverMin", repr(float(d_min)))
            _set("driverMax", repr(float(d_max)))
        for line in lines:
            _out(line)
        unknown = int((cache.rod_source < 0).sum())
        if unknown:
            _out("%d of %d cable pieces have no source curve: they get tags and "
                 "colours of the first curve." % (unknown, len(cache.rods)))
        _out("Done in %.1f s: %s%s" % (time.time() - started, path,
             "" if stored == path else " (stored relative: %s)" % stored))


class _ItemListCommand(lxu.command.BasicCommand):
    """Write the selected mesh items and instances into a list channel of the
    selected Cable Sim op. With no parts selected: clear the list (the
    automatic mode applies again).

    TRANSFORMS: also allow items without a mesh if they have a world matrix
    (locators, groups, nulls). Pin list only."""
    CHANNEL = ""
    WHAT = ""
    TRANSFORMS = False

    def cmd_Flags(self):
        return lx.symbol.fCMD_UNDO

    def basic_Execute(self, msg, flags):
        import modo
        selected = list(modo.Scene().selected)
        ops = [i for i in selected if i.type == OP_TYPE]
        if not ops:
            _out("Please select the Cable Sim op together with the parts.")
            return
        picked, skipped = [], []
        for item in selected:
            if item.type == OP_TYPE:
                continue
            if item.type in ("mesh", "meshInst"):
                picked.append(item)
            elif self.TRANSFORMS and self._has_transform(item):
                picked.append(item)
            else:
                skipped.append(item.name)
        _set(self.CHANNEL, ";".join(i.id for i in picked))
        if picked:
            _out("%s: %d part(s) -- %s%s" % (self.WHAT, len(picked),
                 ", ".join(i.name for i in picked[:6]), " ..." if len(picked) > 6 else ""))
        else:
            _out("%s cleared: automatic mode applies again." % self.WHAT)
        if skipped:
            _out("Not added (%s): %s%s" % (
                "no world matrix" if self.TRANSFORMS else "no mesh",
                ", ".join(skipped[:6]), " ..." if len(skipped) > 6 else ""))

    @staticmethod
    def _has_transform(item):
        try:
            from qkcable_modo import scene_reader as sr
        except Exception as exc:
            _out("scene_reader could not be loaded (%s)" % exc)
            return False
        return sr.transform_or_none(item) is not None


class PinItemsCommand(_ItemListCommand):
    CHANNEL, WHAT, TRANSFORMS = "pinItems", "Pin list", True


class ColliderItemsCommand(_ItemListCommand):
    CHANNEL, WHAT = "colliderItems", "Collider list"


class RelinkCommand(lxu.command.BasicCommand):
    """qk.cable.relink -- add the scene folder on THIS machine to the selected
    Cable Sim ops (channel sceneDir, in front of the list). Once per machine
    and scene; afterwards the op finds the cache on every machine that was
    added once."""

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
        from qkcable import paths
        folder, _name = _scene_dir()
        if not folder:
            _out("Relink: the scene is not saved, there is no scene folder.")
            return
        ops = [i for i in modo.Scene().selected if i.type == OP_TYPE]
        if not ops:
            _out("Relink: please select the Cable Sim op(s).")
            return

        def ch(op, name):
            try:
                return op.channel(name).get() or ""
            except Exception:
                return ""

        # Every op separately via item:<ident>, with its own list: do not rely
        # on item.channel without item: reaching all selected ops. Read back
        # afterwards -- a failure shows up in the log.
        _out("Relink: scene folder %s, %d op(s)." % (folder, len(ops)))
        for op in ops:
            value = paths.add_dir(ch(op, "sceneDir"), folder)
            try:
                _set("sceneDir", value, item=op.id)
            except Exception as exc:
                _out("  %s: item.channel failed (%s)." % (op.name, exc))
                continue
            got = ch(op, "sceneDir")
            if got != value:
                _out("  %s: channel not updated (it is '%s'). Workaround: select "
                     "the op alone and run Simulate." % (op.name, got))
                continue
            stored = ch(op, "cacheFile")
            if not stored:
                _out("  %s: not simulated yet." % op.name)
                continue
            found, tried = paths.resolve(stored, paths.split_dirs(value))
            if found:
                _out("  %s: cache found: %s" % (op.name, found))
            else:
                _out("  %s: cache MISSING. Searched: %s" % (op.name, "; ".join(tried)))


lx.bless(RelinkCommand, "qk.cable.relink")


class CheckPinsCommand(SimulateCommand):
    """qk.cable.checkPins -- reads the scene like Simulate, reports curves,
    radii and the pin assignment per end, and stops there."""
    CHECK_ONLY = True


lx.bless(CheckPinsCommand, "qk.cable.checkPins")
lx.bless(PinItemsCommand, "qk.cable.pinItems")
lx.bless(ColliderItemsCommand, "qk.cable.colliderItems")
lx.bless(AddCommand, "qk.cable.add")
lx.bless(SimulateCommand, "qk.cable.simulate")


class ProfileBakeCommand(SimulateCommand):
    """qk.cable.profileBake -- identical to Simulate, plus a cProfile report.

    Intentionally has no UI button: it is a measuring tool, typed into the
    command line when a bake needs to be profiled.
    """
    PROFILE = True


lx.bless(ProfileBakeCommand, "qk.cable.profileBake")
