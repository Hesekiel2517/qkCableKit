# -*- coding: utf-8 -*-
"""Cable bundles (looms) and cable ties. No lx.

Bundle mode (`Bundle Count` >= 1): every input path is a GUIDE. The guide is
refined once here (the emitted paths carry subdivide = 1), its frame comes
from cable_normal when present, and `Bundle Count` cables of the guide's
radius are packed around it: up to six as a plain ring, seven and more as
hexagonal layers (1 + 6 + 12 + ...), each with 5 % clearance. `Bundle Twist`
(degrees per metre) turns the whole pack around the guide like a lay. Every
cable gets its radial direction as its frame normal, so the ring seams stay
put over time as long as the guide's frame does (Sim Frames). Jacket and
junction structure is off in this mode: every path is plain.

Ties: `stamp` copies a template every `Tie Spacing` of arc length along each
guide. The template is modelled around the origin with the cable running
along +Z; the caller scales it so its fit diameter matches the bundle's
outer diameter at that spot. Between ties the pack radius can breathe
(`Tie Bulge`): the factor is 1 at every tie position (offset + k spacing)
and 1 + bulge halfway between -- a plain sin^2 over the tie interval, over
the whole length.
"""

import numpy as np

from . import frames, sections, topology
from .build import Centerline, _smoothstep_fall

SLOT_CLEAR = 1.05          # packed cables keep 5 % air between each other
MAX_TIES = 200             # per guide; more is a modelling accident


def classify(paths, snap=0.0):
    """Guides and leads (drawn connector tails).

    Ends that coincide (tolerance as in topology.plan, widened to at least
    `snap` -- drawn ends rarely land exactly) form a node; at every
    node the LONGEST path is the guide, every other path becomes a lead and
    connects with that end. A path that is a guide at one node stays a guide
    everywhere; a lead connects with one end only (the node of the longer
    guide wins), its other end stays free. Returns (guide_indices, connect)
    with connect[lead] = (guide, guide_end, lead_end)."""
    n = len(paths)
    pts = [np.asarray(p["points"], dtype=float) for p in paths]
    med = [topology.median_radius(np.broadcast_to(
        np.asarray(p["radius"], dtype=float), (len(q),)))
        for p, q in zip(paths, pts)]
    length = [float(frames.arc_length(q)[-1]) if len(q) >= 2 else 0.0
              for q in pts]
    ends = [(k, w) for k in range(n) if len(pts[k]) >= 2 for w in (0, 1)]
    pos = {(k, w): pts[k][0 if w == 0 else -1] for k, w in ends}
    parent = {e: e for e in ends}

    def find(e):
        while parent[e] != e:
            parent[e] = parent[parent[e]]
            e = parent[e]
        return e

    for i, ei in enumerate(ends):
        for ej in ends[i + 1:]:
            if ei[0] == ej[0]:
                continue
            tol = max(topology._tol(med[ei[0]], med[ej[0]]), float(snap))
            if np.linalg.norm(pos[ei] - pos[ej]) <= tol:
                parent[find(ei)] = find(ej)
    groups = {}
    for e in ends:
        groups.setdefault(find(e), []).append(e)
    nodes = [sorted(g) for g in groups.values()
             if len(set(k for k, _w in g)) >= 2]
    nodes.sort(key=lambda g: -max(length[k] for k, _w in g))

    role, connect = {}, {}
    for node in nodes:
        guide = None
        for k in sorted(set(k for k, _w in node), key=lambda k: -length[k]):
            if role.get(k) != "lead":
                guide = k
                break
        if guide is None:
            continue
        role[guide] = "guide"
        gw = next(w for k, w in node if k == guide)
        for k, w in node:
            if k == guide or role.get(k) == "guide" or k in connect:
                continue
            role[k] = "lead"
            connect[k] = (guide, gw, w)
    return [k for k in range(n) if role.get(k) != "lead"], connect



def pack(count):
    """(rho_factor, phi) per cable in multiples of the cable radius, plus the
    outer radius factor (bundle radius = outer * r + nothing else).

    1: centre only. 2..6: plain ring, neighbours at 2 * SLOT_CLEAR * r.
    7+: hexagonal layers, ring j holds up to 6 j cables at rho = 2 j * clear;
    a partial outer ring is spread evenly, odd rings offset by half a slot."""
    count = max(int(count), 1)
    if count == 1:
        return [(0.0, 0.0)], 1.0
    if count <= 6:
        rho = SLOT_CLEAR / np.sin(np.pi / count)
        out = [(float(rho), 2.0 * np.pi * k / count) for k in range(count)]
        return out, float(rho) + 1.0
    out = [(0.0, 0.0)]
    left, j = count - 1, 0
    while left > 0:
        j += 1
        n_ring = min(6 * j, left)
        rho = 2.0 * j * SLOT_CLEAR
        phi0 = (j % 2) * np.pi / n_ring
        out.extend((float(rho), phi0 + 2.0 * np.pi * k / n_ring)
                   for k in range(n_ring))
        left -= n_ring
    return out, max(rho for rho, _phi in out) + 1.0


def _bulge_factor(arc, spacing, offset, amount):
    """1 at every tie position, 1 + amount halfway between."""
    if amount <= 0.0 or spacing <= 0.0:
        return np.ones_like(arc)
    return 1.0 + float(amount) * np.sin(np.pi * (arc - float(offset))
                                        / float(spacing)) ** 2


def _refine_path(path, subdivide):
    """Refine like build._prepare, but here: the emitted paths carry
    subdivide 1 so build does not smooth twice."""
    pts = np.asarray(path["points"], dtype=float)
    rad = np.broadcast_to(np.asarray(path["radius"], dtype=float),
                          (len(pts),)).astype(float).copy()
    given = path.get("normals")
    sub = int(path.get("subdivide", subdivide))
    attrs = [rad] + ([np.asarray(given, dtype=float)] if given is not None
                     else [])
    fine, fattrs = sections.refine(pts, sub, attrs)
    fine, _moved = sections.separate_duplicates(fine, fattrs[0])
    return fine, fattrs[0], (fattrs[1] if given is not None else None)


def _lead_blend(fine, rad, offset_vec, fan):
    """A lead, offset by the pack vector that fades over `fan` of arc length
    (smoothstep, like insert_core). fine/rad: refined lead points with the
    CONNECTION at index 0. offset_vec is the cable's WORLD offset at the
    junction (rho x radial direction, bulge included); its direction is
    carried along the lead by double reflection. Projecting the vector
    itself (not the guide normal) keeps leads stable that exit almost
    radially -- the old angle carry collapsed there and pinched the tube."""
    tc = frames.tangents(fine)
    v = np.asarray(offset_vec, dtype=float)
    rho = float(np.linalg.norm(v))
    start = v - np.dot(v, tc[0]) * tc[0]
    norm = float(np.linalg.norm(start))
    if norm < max(1e-9, 0.05 * rho):
        start, _fb = frames.start_normal(tc[0], v if rho > 1e-12
                                         else (0.0, 1.0, 0.0))
    else:
        start = start / norm
    rc = frames.double_reflection(fine, tc, start)
    wgt = _smoothstep_fall(frames.arc_length(fine) / max(fan, 1e-9))
    return fine + (wgt * rho)[:, None] * rc


def _bridge(lp, seam, t_out, fan):
    """Smooth departure: the first `fan` of the (already offset) lead is
    replaced by a Hermite curve from the cable's TRUE seam point (the helix
    end -- a lead running parallel to its offset vector cannot reach it on
    its own) that LEAVES along t_out (the bundle's direction there) and
    lands on the drawn lead with its tangent. Drawn ends often head
    straight back along the guide -- the hard concatenation folded 180
    degrees there. Same stations, same count."""
    arc = frames.arc_length(lp)
    if arc[-1] <= 1e-12:
        return lp
    fb = min(max(float(fan), 1e-6), 0.5 * float(arc[-1]))
    sel = arc <= fb
    j = int(sel.sum()) - 1
    if j < 2 or j + 1 >= len(lp):
        return lp
    ta = np.asarray(t_out, dtype=float)
    ta = ta / max(np.linalg.norm(ta), 1e-300)
    tb = lp[j + 1] - lp[j - 1]
    tb = tb / max(np.linalg.norm(tb), 1e-300)
    if float(np.dot(ta, tb)) < 0.2:
        # The lead heads back against the departure: give the hairpin room.
        fb = min(2.5 * fb, 0.5 * float(arc[-1]))
        sel = arc <= fb
        j = int(sel.sum()) - 1
        tb = lp[j + 1] - lp[j - 1]
        tb = tb / max(np.linalg.norm(tb), 1e-300)
    A, B = np.asarray(seam, dtype=float), lp[j]
    chord = max(float(np.linalg.norm(B - A)), 1e-9)
    u = (arc[sel] / max(float(arc[j]), 1e-9))[:, None]
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    h11 = u ** 3 - u ** 2
    lp = lp.copy()
    # Opposing tangents (a lead drawn heading back along the guide) make a
    # hairpin; wrong Hermite weights cusp or leave the seam backwards. Try a
    # few weights and keep the one with the gentlest sampled turn, seam
    # direction included.
    best, best_min = None, -2.0
    for c in (1.0, 0.7, 0.45, 0.25):
        h = chord * c
        cand = (h00 * A[None, :] + h10 * (h * ta)[None, :]
                + h01 * B[None, :] + h11 * (h * tb)[None, :])
        chain = np.vstack([(A - 1e-4 * ta)[None, :], cand, lp[j + 1][None, :]])
        seg = np.diff(chain, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        t2 = seg / np.maximum(ln, 1e-300)[:, None]
        low = float(np.einsum("ij,ij->i", t2[:-1], t2[1:]).min())
        if low > best_min:
            best, best_min = cand, low
        if low > 0.5:
            break
    lp[sel] = best
    return lp


def _assign(lead_angles, cable_angles):
    """leads (key, theta) -> cable index with the nearest pack angle; sorted
    by theta so neighbouring leads do not cross. Returns (mapping, leftover
    keys)."""
    free = set(range(len(cable_angles)))
    mapping, leftover = {}, []
    for key, theta in sorted(lead_angles, key=lambda kt: kt[1]):
        if not free:
            leftover.append(key)
            continue
        best = min(free, key=lambda i: abs(
            (cable_angles[i] - theta + np.pi) % (2.0 * np.pi) - np.pi))
        mapping[key] = best
        free.remove(best)
    return mapping, leftover


def expand(paths, count, twist_deg_m, up, subdivide,
           tie_spacing=0.0, tie_offset=0.0, bulge=0.0,
           fan_length=4.0, connect=True, snap=0.0):
    """Guides -> packed cables, leads -> their connector tails.

    paths: dicts as in the op ('points', 'radius', optional 'normals',
    'subdivide'). With connect, ends that touch a longer path make that path
    the guide and become leads: cable i then runs along the guide on its
    pack slot and fans onto its lead over fan_length x bundle radius --
    ONE continuous tube per cable, tagged like the guide. Leads without a
    free slot stay single plain cables.

    Returns (cables, sources, guides, notes): sources[i] is the input path
    index cable i takes its tags from, guides one dict per guide path with
    the Centerline, arc lengths and pack radius for tie placement."""
    offsets, _outer = pack(count)
    rate = np.radians(float(twist_deg_m))
    guide_idx = list(range(len(paths)))
    links = {}
    if connect:
        guide_idx, links = classify(paths, snap)
    by_guide = {}
    for lead, (gk, gw, lw) in links.items():
        by_guide.setdefault((gk, gw), []).append((lead, lw))

    refined = {k: _refine_path(paths[k], subdivide) for k in range(len(paths))}
    cables, sources, guides, notes = [], [], [], []
    connected, leftover_leads = 0, []
    for k in guide_idx:
        fine, rad, g = refined[k]
        t, n, info = frames.path_frames(fine, up, g, 0.0)
        b = np.cross(t, n)
        b /= np.maximum(np.linalg.norm(b, axis=1), 1e-300)[:, None]
        arc = frames.arc_length(fine)
        positive = rad[rad > 0.0]
        r_ref = float(np.median(positive)) if len(positive) else 0.0
        factor = _bulge_factor(arc, tie_spacing, tie_offset, bulge)
        psi0 = rate * arc
        cl = Centerline(fine, rad, t, n)
        rho_max = max(rho for rho, _phi in offsets) * r_ref
        fan = max(float(fan_length), 0.01) * max(rho_max + r_ref, 1e-6)

        # A short curve attached to nothing is almost always a lead that
        # missed its snap -- bundling it makes the broken stubs the user
        # saw. Keep it a single tube and say how far off it sits.
        has_leads = any((k, gw) in by_guide for gw in (0, 1))
        if (connect and count >= 2 and not has_leads
                and arc[-1] < 16.0 * max(r_ref, 1e-9)):
            gap = None
            for k2 in guide_idx:
                if k2 == k:
                    continue
                q = np.asarray(paths[k2]["points"], dtype=float)
                if len(q) < 2:
                    continue
                for own in (fine[0], fine[-1]):
                    for other in (q[0], q[-1]):
                        d = float(np.linalg.norm(own - other))
                        gap = d if gap is None else min(gap, d)
            cables.append({"points": fine, "radius": rad, "normals": g,
                           "subdivide": 1})
            sources.append(k)
            msg = ("Bundle: short curve (%.0f mm) attached to nothing -- "
                   "kept as a single tube" % (1e3 * arc[-1]))
            if gap is not None:
                msg += (", nearest guide end is %.1f mm away (snap it or "
                        "raise Bundle Snap)" % (1e3 * gap))
            notes.append(msg)
            continue

        # Leads per end, matched to the cables by exit angle.
        lead_of = {}                       # (cable index, end) -> lead path
        for gw in (0, 1):
            entries = by_guide.get((k, gw), [])
            if not entries:
                continue
            e = -1 if gw == 1 else 0
            angles = [phi + psi0[e] for _rho, phi in offsets]
            lead_angles = []
            for lead, lw in entries:
                lf, lr, _lg = refined[lead]
                if lw == 1:
                    lf, lr = lf[::-1].copy(), lr[::-1].copy()
                refined[lead] = (lf, lr, None)          # connection first
                d = lf[min(1, len(lf) - 1)] - lf[0]
                lead_angles.append((lead, float(np.arctan2(
                    np.dot(d, b[e]), np.dot(d, n[e])))))
            mapping, rest = _assign(lead_angles, angles)
            for lead, ci in mapping.items():
                lead_of[(ci, gw)] = lead
            leftover_leads.extend(rest)
            connected += len(mapping)

        for ci, (rho_f, phi) in enumerate(offsets):
            psi = phi + psi0
            e_r = np.cos(psi)[:, None] * n + np.sin(psi)[:, None] * b
            rho = rho_f * r_ref
            parts_x = [fine + (rho * factor)[:, None] * e_r]
            parts_r = [rad.copy()]
            parts_n = [e_r]
            for gw in (0, 1):
                lead = lead_of.get((ci, gw))
                if lead is None:
                    continue
                lf, lr, _lg = refined[lead]
                e = -1 if gw == 1 else 0
                lead_arc = float(frames.arc_length(lf)[-1])
                fan_lead = min(fan, 0.5 * lead_arc) if lead_arc > 0 else fan
                seam = fine[e] + rho * float(factor[e]) * e_r[e]
                lp = _lead_blend(lf, lr, rho * float(factor[e]) * e_r[e],
                                 fan_lead)
                lp = _bridge(lp, seam, t[e] if gw == 1 else -t[0], fan_lead)
                if len(lp) > 1:
                    step = float(np.linalg.norm(lp[1] - lp[0]))
                    if step > fan and "coarser" not in "".join(notes):
                        notes.append("Bundle: a lead is sampled coarser than "
                                     "the fan (%.0f over %.0f mm) -- raise "
                                     "Curve Segments or Subdivide on the "
                                     "leads for a smooth fan-out"
                                     % (1e3 * step, 1e3 * fan))
                zeros = np.zeros((len(lp) - 1, 3))
                if gw == 1:
                    parts_x.append(lp[1:])
                    parts_r.append(lr[1:])
                    parts_n.append(zeros)
                else:
                    parts_x.insert(0, lp[::-1][:-1])
                    parts_r.insert(0, lr[::-1][:-1])
                    parts_n.insert(0, zeros)
            cables.append({"points": np.concatenate(parts_x, axis=0),
                           "radius": np.concatenate(parts_r, axis=0),
                           "normals": np.concatenate(parts_n, axis=0),
                           "subdivide": 1,
                           # for the material tags (materials.assign)
                           "bundle_slot": ci + 1,
                           "bundle_leads": (lead_of.get((ci, 0)),
                                            lead_of.get((ci, 1)))})
            sources.append(k)
        guides.append({"cl": cl, "arc": arc, "rho_max": rho_max,
                       "offsets": [(rho_f * r_ref, phi)
                                   for rho_f, phi in offsets],
                       "r_max": float(rad.max()) if len(rad) else r_ref,
                       "frame_source": info["source"]})

    for lead in sorted(leftover_leads):
        fine, rad, g = refined[lead]
        cables.append({"points": fine, "radius": rad,
                       "normals": g, "subdivide": 1})
        sources.append(lead)
    if connected:
        notes.append("Bundle: %d lead(s) connected to their cables"
                     % connected)
    if leftover_leads:
        notes.append("Bundle: %d lead(s) more than free cables -- they stay "
                     "single tubes (raise Bundle Count? For a sheath with "
                     "wires coming out of it set Bundle Count to 0)"
                     % len(leftover_leads))
    if not connect and len(paths) > 1:
        ends = [np.asarray(p["points"], dtype=float)[[0, -1]] for p in paths]
        rad = [float(np.median(np.broadcast_to(np.asarray(p["radius"], dtype=float),
                                               (len(p["points"]),))))
               for p in paths]
        meet = False
        for a in range(len(paths)):
            for b in range(a + 1, len(paths)):
                tol = max(float(snap), 0.25 * min(rad[a], rad[b]), 1e-6)
                if np.min(np.linalg.norm(ends[a][:, None, :] - ends[b][None, :, :],
                                         axis=2)) <= tol:
                    meet = True
                    break
            if meet:
                break
        if meet:
            notes.append("Bundle: curves meeting at an end stay separate "
                         "cables here -- Connect Leads joins them into the "
                         "loom; Bundle Count 0 builds a sheath with wires")
    return cables, sources, guides, notes


def ties(guides, spacing, offset, twist_deg_m, rotation_deg, jitter, seed,
         margins):
    """Tie transforms: one dict per tie with 'pos' (3,), 'm' (3x3, columns
    x/y/z of the template: x radial, y across, z along the cable), 's',
    'guide' and 'radius' (cable radius at s). margins: per guide, no tie
    centre closer than this to either end. Rotation = the pack twist at s
    plus rotation_deg plus jitter (share of a full turn, deterministic from
    seed, guide and tie index). offset slides the row (any value; ties
    always cover the guide). Returns (instances, clipped)."""
    spacing = float(spacing)
    out, clipped = [], False
    if spacing <= 1e-9:
        return out, clipped
    rate = np.radians(float(twist_deg_m))
    for gi, g in enumerate(guides):
        cl = g["cl"]
        margin = float(margins[gi]) if gi < len(margins) else 0.0
        # Tie Offset SLIDES the whole row: tie j sits at offset + j * spacing
        # for every integer j inside the margins, so a large offset never
        # empties the start (the Tie Bulge pinches there keep their ties).
        # j names the tie: sliding the offset keeps each tie's jitter.
        off = float(offset)
        j = int(np.ceil((margin - off) / spacing - 1e-9))
        placed = 0
        while True:
            s = off + j * spacing
            k = j + 1 if j >= 0 else (1 << 31) - j     # seed key, >= 0
            j += 1
            if s > cl.length - margin + 1e-12:
                break
            if s < margin - 1e-12:
                continue
            if placed >= MAX_TIES:
                clipped = True
                break
            pos, tan, nrm, rad = cl.at(s)
            b = np.cross(tan[0], nrm[0])
            norm = np.linalg.norm(b)
            if norm < 1e-12:
                continue
            b /= norm
            rng = np.random.default_rng([int(seed), gi, k])
            ang = (rate * s + np.radians(float(rotation_deg))
                   + float(jitter) * 2.0 * np.pi * float(rng.uniform(-0.5, 0.5)))
            c, sn = np.cos(ang), np.sin(ang)
            n2 = c * nrm[0] + sn * b
            b2 = -sn * nrm[0] + c * b
            out.append({"pos": pos[0], "m": np.stack([n2, b2, tan[0]], axis=1),
                        "s": float(s), "guide": gi, "radius": float(rad[0]),
                        "extra": float(ang - rate * s)})
            placed += 1
    return out, clipped


def hull_path(centers, r):
    """Closed convex path around circles of equal radius r at 2D centers --
    the shape of a taut cable tie: arcs on the outer cables, straight
    tangents between them. Counter-clockwise; u = 0 lies where the outward
    normal points along +x (the tie head's anchor). Returns {'pieces',
    'length'}; evaluate with hull_eval."""
    two_pi = 2.0 * np.pi
    C = np.asarray(centers, dtype=float).reshape(-1, 2)
    keep = []
    for c in C:
        if not any(np.linalg.norm(c - k) < 1e-12 for k in keep):
            keep.append(c)
    C = np.array(keep)
    if len(C) == 1:
        return {"length": two_pi * float(r),
                "pieces": [{"kind": "arc", "c": C[0], "r": float(r),
                            "a0": 0.0, "a1": two_pi,
                            "u0": 0.0, "u1": two_pi * float(r)}]}
    # Strictly convex hull, gift wrapping (n <= 37).
    start = int(np.lexsort((C[:, 1], C[:, 0]))[0])
    hull = [start]
    while True:
        p = C[hull[-1]]
        cand = None
        for j in range(len(C)):
            if j == hull[-1]:
                continue
            if cand is None:
                cand = j
                continue
            cr = float(np.cross(C[cand] - p, C[j] - p))
            if cr < -1e-15 or (abs(cr) <= 1e-15
                               and np.linalg.norm(C[j] - p)
                               > np.linalg.norm(C[cand] - p)):
                cand = j
        if cand == start:
            break
        hull.append(cand)
        if len(hull) > len(C):
            break
    V = C[hull]
    m = len(V)
    A, ext, seg_len, seg_t, seg_n = [], [], [], [], []
    for j in range(m):
        e = V[(j + 1) % m] - V[j]
        ln = float(np.linalg.norm(e))
        t = e / max(ln, 1e-300)
        n = np.array([t[1], -t[0]])
        A.append(float(np.arctan2(n[1], n[0])))
        seg_len.append(ln)
        seg_t.append(t)
        seg_n.append(n)
    for j in range(m):
        ext.append((A[(j + 1) % m] - A[j]) % two_pi)
    k, c_off = 0, 0.0
    for j in range(m):
        t = (0.0 - A[j]) % two_pi
        if t <= ext[j] + 1e-12:
            k, c_off = j, min(t, ext[j])
            break
    pieces, u = [], 0.0

    def add_arc(center, a0, span):
        nonlocal u
        if span <= 1e-12:
            return
        pieces.append({"kind": "arc", "c": center, "r": float(r),
                       "a0": a0, "a1": a0 + span,
                       "u0": u, "u1": u + float(r) * span})
        u += float(r) * span

    def add_seg(j):
        nonlocal u
        if seg_len[j] <= 1e-12:
            return
        pieces.append({"kind": "seg", "p0": V[j] + r * seg_n[j],
                       "t": seg_t[j], "n": seg_n[j],
                       "u0": u, "u1": u + seg_len[j]})
        u += seg_len[j]

    add_arc(V[(k + 1) % m], 0.0, ext[k] - c_off)      # rest of the cut arc
    for step in range(1, m):
        j = (k + step) % m
        add_seg(j)
        add_arc(V[(j + 1) % m], A[j], ext[j])
    add_seg(k)
    add_arc(V[(k + 1) % m], A[k], c_off)              # first part of cut arc
    return {"pieces": pieces, "length": u}


def hull_eval(path, us):
    """(pos (n, 2), nrm (n, 2)) of the hull path at arc positions us
    (clamped to [0, length])."""
    us = np.clip(np.asarray(us, dtype=float).reshape(-1), 0.0, path["length"])
    pos = np.zeros((len(us), 2))
    nrm = np.zeros((len(us), 2))
    for p in path["pieces"]:
        sel = (us >= p["u0"] - 1e-9) & (us <= p["u1"] + 1e-9)
        if not sel.any():
            continue
        if p["kind"] == "seg":
            pos[sel] = (p["p0"][None, :]
                        + (us[sel] - p["u0"])[:, None] * p["t"][None, :])
            nrm[sel] = p["n"][None, :]
        else:
            a = p["a0"] + (us[sel] - p["u0"]) / p["r"]
            n = np.stack([np.cos(a), np.sin(a)], axis=1)
            nrm[sel] = n
            pos[sel] = p["c"][None, :] + p["r"] * n
    return pos, nrm


BEND_R = 1.0               # strap bend into the buckle: mid radius / thickness


def _exit_plan(path, P0, N0, T0, hole_u, thick, r_b):
    """Where the strap leaves the hull and how it bends into the buckle.

    The channel line is fixed in HEAD coordinates: mid-line at tangent
    offset -hole_u from the head seam, running along the head axis N0. The
    strap leaves the hull at s_h and bends outwards on a circle of radius
    r_b (centre on the teeth side) until it runs along N0 exactly on that
    line. t_c(s) -- the line a bend starting at s would end on -- grows
    monotonically with s, so s_h is found by bisection between the hull's
    side (normal perpendicular to N0) and the seam. No root means the
    channel lies beyond the bundle's side (a tie much larger than the
    bundle): a smooth S-curve from the side point to the channel line.
    Returns (s_h, mids (K, 2), ms (K, 2), cum (K,), direct)."""
    L = float(path["length"])
    us = np.linspace(0.25 * L, L, 1025)
    pos, nrm = hull_eval(path, us)
    past = np.nonzero(nrm @ N0 <= 1e-9)[0]
    i_lo = int(past[-1]) if len(past) else 0
    s_lo = float(us[i_lo])

    def t_c(pq, nq):
        a2 = pq + 0.5 * thick * nq
        return (a2 - P0) @ T0 + r_b * (1.0 + nq @ T0)

    target = -hole_u
    K = 49
    tc = t_c(pos[i_lo:], nrm[i_lo:])
    if tc[0] <= target:
        # t_c grows with s: bracket on the coarse grid, then on a fine grid
        # inside the bracket, then linear interpolation (two vector calls)
        j = i_lo + int(np.searchsorted(tc, target, side="right"))
        j = min(max(j, i_lo + 1), len(us) - 1)
        fine = np.linspace(us[j - 1], us[j], 257)
        fp, fn = hull_eval(path, fine)
        ft = t_c(fp, fn)
        k = int(np.clip(np.searchsorted(ft, target, side="right"), 1, 256))
        a, b = ft[k - 1], ft[k]
        w = 0.0 if b <= a else float(np.clip((target - a) / (b - a), 0.0, 1.0))
        s_h = float(fine[k - 1] + w * (fine[k] - fine[k - 1]))
        Ph, Nh = hull_eval(path, [s_h])
        Ph, Nh = Ph[0], Nh[0]
        C = Ph + (0.5 * thick + r_b) * Nh
        a_n = float(np.arctan2(Nh[1], Nh[0]))
        a_e = float(np.arctan2(-T0[1], -T0[0]))
        beta = (a_n - a_e) % (2.0 * np.pi)
        if beta > np.pi:
            beta = 0.0
        phi = np.linspace(0.0, beta, K)
        ms = np.stack([np.cos(a_n - phi), np.sin(a_n - phi)], axis=1)
        return s_h, C[None, :] - r_b * ms, ms, r_b * phi, True
    Ps, Ns = pos[i_lo], nrm[i_lo]
    A2 = Ps + 0.5 * thick * Ns
    ta = np.array([-Ns[1], Ns[0]])
    lateral = abs(float((A2 - P0) @ T0) - target)
    h0 = float((A2 - P0) @ N0)
    E = P0 + target * T0 + (h0 + max(2.5 * lateral, r_b)) * N0
    w = float(np.linalg.norm(E - A2))
    lam = np.linspace(0.0, 1.0, K)[:, None]
    mids = ((2 * lam ** 3 - 3 * lam ** 2 + 1) * A2[None, :]
            + (lam ** 3 - 2 * lam ** 2 + lam) * (w * ta)[None, :]
            + (-2 * lam ** 3 + 3 * lam ** 2) * E[None, :]
            + (lam ** 3 - lam ** 2) * (w * N0)[None, :])
    tau = np.gradient(mids, axis=0)
    tau /= np.maximum(np.linalg.norm(tau, axis=1), 1e-300)[:, None]
    ms = np.stack([tau[:, 1], -tau[:, 0]], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(mids, axis=0),
                                                          axis=1))])
    return s_lo, mids, ms, cum, False


def _head_top(t_points, wrap):
    p = np.asarray(t_points, dtype=float)
    head = p[:, 0] > float(wrap["head_x0"])
    if not head.any():
        return 2.0 * float(wrap["thick"])
    return float(p[head, 1].max()) - float(wrap["y0"])


def tie_zones(path, wrap, sc, head_top=None):
    """Installation plan of the flat tie on one hull path at scale sc:
    seam frame (P0, N0, T0), leave point s_h, bend polyline, bend end E
    and s_need = strap length (scaled) needed to reach the head top."""
    thick = float(wrap["thick"]) * sc
    hole_u = float(wrap.get("hole_u") or 0.5 * float(wrap["head_len"])) * sc
    r_b = BEND_R * thick
    P0, N0 = hull_eval(path, [0.0])
    P0, N0 = P0[0], N0[0]
    T0 = np.array([-N0[1], N0[0]])
    s_h, mids, ms, cum, direct = _exit_plan(path, P0, N0, T0, hole_u, thick,
                                            r_b)
    E = mids[-1]
    E_h = float((E - P0) @ N0)
    top = (head_top if head_top is not None else 2.0 * thick / sc) * sc
    s_need = s_h + float(cum[-1]) + max(0.0, top - E_h)
    return {"P0": P0, "N0": N0, "T0": T0, "s_h": s_h, "mids": mids,
            "ms": ms, "cum": cum, "E": E, "E_h": E_h, "direct": direct,
            "s_need": s_need, "thick": thick}


def _auto_scale(path, wrap, sc0, avail, head_top):
    """Smallest scale >= sc0 at which the strap reaches through the head
    with ~8 % of it left as tail (a bigger tie from the drawer)."""
    sc = sc0
    for _ in range(30):
        z = tie_zones(path, wrap, sc, head_top)
        need = z["s_need"] + 0.08 * avail * sc
        if avail * sc >= need:
            break
        sc *= max(1.02, need / max(avail * sc, 1e-12))
    return sc


def _apply_zones(p, path, wrap, z, sc, tail_len=None):
    """Template points (scaled) -> installed positions. tail_len: compress
    the part above the head top into this length (only when the strap
    cannot be cut)."""
    y0 = float(wrap["y0"]) * sc
    hx0 = float(wrap["head_x0"]) * sc
    thick = z["thick"]
    P0, N0, T0 = z["P0"], z["N0"], z["T0"]
    s = hx0 - p[:, 0]
    vh = p[:, 1] - y0
    dv = vh - 0.5 * thick
    out = np.empty_like(p)
    out[:, 2] = p[:, 2]
    head = p[:, 0] > hx0
    out[head, 0:2] = (P0[None, :] + vh[head, None] * N0[None, :]
                      - (p[head, 0] - hx0)[:, None] * T0[None, :])
    s_h, cum = z["s_h"], z["cum"]
    len_b = float(cum[-1])
    za = (~head) & (s <= s_h)
    Pa, Na = hull_eval(path, s[za])
    out[za, 0:2] = Pa + vh[za, None] * Na
    zb = (~head) & (s > s_h) & (s <= s_h + len_b)
    if zb.any() and len_b > 1e-12:
        q = s[zb] - s_h
        mid = np.stack([np.interp(q, cum, z["mids"][:, 0]),
                        np.interp(q, cum, z["mids"][:, 1])], axis=1)
        m = np.stack([np.interp(q, cum, z["ms"][:, 0]),
                      np.interp(q, cum, z["ms"][:, 1])], axis=1)
        m /= np.maximum(np.linalg.norm(m, axis=1), 1e-300)[:, None]
        out[zb, 0:2] = mid + dv[zb, None] * m
    zc = (~head) & (s > s_h + len_b)
    if zc.any():
        lam = s[zc] - s_h - len_b
        if tail_len is not None:
            lam_max = float(lam.max())
            if lam_max > tail_len > 0.0:
                lam = lam * (tail_len / lam_max)
        out[zc, 0:2] = (z["E"][None, :] + lam[:, None] * N0[None, :]
                        - dv[zc, None] * T0[None, :])
    return out


def wrap_tie_path(t_points, path, wrap, tie_scale=1.0, tail=0.0,
                  auto_size=False, compress=True):
    """Flat cable-tie template installed along a hull path (hull_path), in
    tie local coordinates (cable along +Z).

    Template convention (tools/obj_to_tie.py --wrap): strap along -X, head
    at +X beyond head_x0, inner face at y0, width along Z. The head stays
    RIGID at u = 0. The strap follows the bundle's real silhouette, leaves
    it where a bend of radius BEND_R x thickness ends exactly on the buckle
    channel, and runs along the HEAD axis through the channel (smooth face
    on the seam-side wall, teeth towards the pawl) -- for any bundle size
    and any Tie Scale; the exit is built in head coordinates, never from a
    local hull normal. tail > 0 with compress: the strap above the head
    top is compressed into `tail` (fallback when it cannot be cut; see
    stamp_wrap). auto_size: a strap too short to reach through the head is
    scaled up just enough. Orientation preserving (no mirroring).
    Returns (points, closes, scale): scale = extra auto factor."""
    sc0 = max(float(tie_scale), 1e-9)
    p_raw = np.asarray(t_points, dtype=float)
    avail = float(wrap["head_x0"]) - float(p_raw[:, 0].min())
    top = _head_top(p_raw, wrap)
    sc = _auto_scale(path, wrap, sc0, avail, top) if auto_size else sc0
    z = tie_zones(path, wrap, sc, top)
    tail_len = None
    if compress and float(tail) > 0.0:
        tail_len = max(0.0, top * sc - z["E_h"]) + float(tail) * sc
    out = _apply_zones(p_raw * sc, path, wrap, z, sc, tail_len)
    closes = bool(avail * sc >= z["s_need"] - 1e-12)
    return out, closes, sc / sc0


def wrap_tie(t_points, R, wrap, tie_scale=1.0, tail=0.0):
    """Single-cable case of wrap_tie_path: the path is a plain circle of
    radius R. Returns (points, closes)."""
    path = hull_path(np.zeros((1, 2)), float(R))
    out, closes, _f = wrap_tie_path(t_points, path, wrap, tie_scale, tail)
    return out, closes


def _grow_strap(T, TP, wrap, n_extra):
    """The built-in strap made longer by n_extra copies of its repeatable
    tooth module wrap['module'] = [a, b] (template arc lengths): inserted at
    b, welded station to station (the module's start and end cross-sections
    match point for point in (y, z)), everything past b -- the tip -- moved
    on by n_extra periods. Same teeth, same cross-section, no seams.
    Returns (points, polys, stations); the template itself for 0 or when
    the module does not repeat cleanly."""
    stations = sorted(float(v) for v in (wrap.get("stations") or ()))
    module = wrap.get("module")
    if n_extra <= 0 or not module:
        return T, TP, stations
    a, b = float(module[0]), float(module[1])
    per = b - a
    hx0 = float(wrap["head_x0"])
    S = hx0 - T[:, 0]
    tol = 1e-5                 # 10 um: far above modelling noise, far below teeth
    # A module owns the polygons of [a, b) -- including a face lying IN its
    # start plane (the steep tooth flank at the station), never one lying in
    # its end plane: that one belongs to what follows and moves on with it.
    in_end = [bool(np.all(np.abs(S[pv] - b) < tol)) for pv in TP]
    mod = [i for i, pv in enumerate(TP)
           if S[pv].min() >= a - tol and S[pv].max() <= b + tol
           and not in_end[i]]
    mv = sorted(set(v for i in mod for v in TP[i]))
    start = [v for v in mv if abs(S[v] - a) < tol]
    end = [v for v in mv if abs(S[v] - b) < tol]
    if not mod or not start or len(start) != len(end):
        return T, TP, stations
    edge = set(start) | set(end)
    inner = [v for v in mv if v not in edge]
    E = T[end][:, 1:3]
    match = {}
    for v in start:
        d = np.linalg.norm(E - T[v, 1:3], axis=1)
        k = int(np.argmin(d))
        if d[k] > 1e-6:
            return T, TP, stations
        match[v] = end[k]
    if len(set(match.values())) != len(end):
        return T, TP, stations
    end_set = set(end)
    out = T.copy()
    past = (S > b + tol) | ((np.abs(S - b) < tol)
                            & ~np.isin(np.arange(len(T)), end))
    out[past, 0] -= n_extra * per
    new_pts, nxt = [], len(T)
    cur = {e: e for e in end}              # station b: the module's own end
    added = []
    for j in range(1, n_extra + 1):
        shift = np.array([j * per, 0.0, 0.0])
        new_end, new_in = {}, {}
        for e in end:
            new_end[e] = nxt
            new_pts.append(T[e] - shift)
            nxt += 1
        for v in inner:
            new_in[v] = nxt
            new_pts.append(T[v] - shift)
            nxt += 1
        for i in mod:
            added.append([cur[match[v]] if v in match
                          else new_end[v] if v in new_end else new_in[v]
                          for v in TP[i]])
        cur = new_end
    polys = []
    for i, pv in enumerate(TP):
        if S[pv].max() > b + tol or in_end[i]:
            polys.append([cur[v] if v in end_set else v for v in pv])
        else:
            polys.append(list(pv))
    points = np.concatenate([out, np.array(new_pts)], axis=0)
    st = ([v for v in stations if v <= b + tol]
          + [b + j * per for j in range(1, n_extra + 1)]
          + [v + n_extra * per for v in stations if v > b + tol])
    return points, polys + added, st


def _cut_plan(t_polys, smax, S, station, eps=1e-6):
    """Polygons kept when the strap is cut at `station` (template arc
    length), the points they use, and the cap loop(s) closing the cut --
    boundary edges at the station, reversed, chained. A branching cut
    yields no cap for that loop (never a broken polygon)."""
    kept = [i for i in range(len(t_polys)) if smax[i] <= station + eps]
    count = {}
    for i in kept:
        pv = t_polys[i]
        for a, b in zip(pv, pv[1:] + pv[:1]):
            key = (a, b) if a < b else (b, a)
            count[key] = count.get(key, 0) + 1
    nxt = {}
    for i in kept:
        pv = t_polys[i]
        for a, b in zip(pv, pv[1:] + pv[:1]):
            key = (a, b) if a < b else (b, a)
            if (count[key] == 1 and abs(S[a] - station) < 1e-6
                    and abs(S[b] - station) < 1e-6):
                nxt.setdefault(b, []).append(a)
    caps = []
    if nxt and all(len(v) == 1 for v in nxt.values()):
        seen = set()
        for st in list(nxt):
            if st in seen:
                continue
            loop, cur = [], st
            while cur not in seen and cur in nxt:
                seen.add(cur)
                loop.append(cur)
                cur = nxt[cur][0]
            if cur == st and len(loop) >= 3:
                caps.append(loop)
    used = sorted(set(v for i in kept for v in t_polys[i]))
    return kept, used, caps


def stamp_wrap(points, polys, poly_path, instances, refs, t_points,
               t_polys, wrap, tag_index, tie_scale=1.0, tail=0.0,
               auto_size=False):
    """Stamp the flat tie template: every instance is INSTALLED around its
    own bundle cross-section -- the convex hull of the pack circles at that
    tie's cable radius, rotated by the instance's extra rotation so the
    hull stays on the cables while Tie Rotation turns the head.

    refs per guide: {'offsets': [(rho, phi)], 'r_max': float} (or a bare
    offsets list). With tail > 0 and clean cut stations (wrap['stations'])
    the strap is CUT a Tie Tail above the head top and capped -- the
    leftover strap is dropped, not squeezed. auto_size: a strap too short
    for the bundle GROWS tooth by tooth (wrap['module'], _grow_strap) --
    head, width and thickness stay as modelled; a template without a
    repeatable module is scaled up instead. Cut, growth and scale are
    decided on the guide's THICKEST radius, so the polygon count of a tie
    never depends on the pose (fixed topology over time).
    Returns (points, short, sized): sized = ties grown or scaled."""
    chunks = [np.asarray(points, dtype=float).reshape(-1, 3)]
    base = len(chunks[0])
    T = np.asarray(t_points, dtype=float).reshape(-1, 3)
    hx0 = float(wrap["head_x0"])
    avail = float((hx0 - T[:, 0]).max())
    top = _head_top(T, wrap)
    stations = sorted(float(v) for v in (wrap.get("stations") or ()))
    tail = float(tail)
    module = wrap.get("module")
    grow = bool(auto_size) and bool(module) and len(module) == 2
    if grow:
        m_b = float(module[1])
        m_p = m_b - float(module[0])
        grow = m_p > 1e-9
    straps, plans = {}, {}

    def strap(n):
        got = straps.get(n)
        if got is None:
            pts_e, polys_e, _st = (_grow_strap(T, t_polys, wrap, n) if n > 0
                                   else (T, t_polys, stations))
            got = straps[n] = {"pts": pts_e, "polys": polys_e,
                               "S": hx0 - pts_e[:, 0], "smax": None}
        return got

    sc0 = max(float(tie_scale), 1e-9)
    short, sized = 0, 0
    for inst in instances:
        ref = refs[inst["guide"]]
        if isinstance(ref, dict):
            offs, r_max = ref["offsets"], ref.get("r_max")
        else:
            offs, r_max = ref, None
        extra = float(inst.get("extra", 0.0))
        centers = [(rho * np.cos(phi - extra), rho * np.sin(phi - extra))
                   for rho, phi in offs]
        r_loc = max(float(inst["radius"]), 1e-9)
        r_ref = max(float(r_max), r_loc) if r_max is not None else r_loc
        ref_path = hull_path(centers, r_ref)
        path = hull_path(centers, r_loc) if r_ref != r_loc else ref_path
        if auto_size and not grow:
            sc = _auto_scale(ref_path, wrap, sc0, avail, top)
        else:
            sc = sc0
        z = tie_zones(path, wrap, sc, top)
        z_ref = tie_zones(ref_path, wrap, sc, top) if path is not ref_path else z
        n_extra, station = 0, None
        if tail > 0.0:
            need = (z_ref["s_need"] + tail * sc) / sc + 3e-4
            if grow and need > m_b + 1e-9:
                n_extra = int(np.ceil((need - m_b) / m_p - 1e-9))
                station = m_b + n_extra * m_p
            elif stations:
                station = next((st for st in stations if st >= need), None)
        elif grow:
            need = z_ref["s_need"] / sc + 0.08 * avail      # ~10 mm tail
            if need > avail + 1e-9:
                n_extra = int(np.ceil((need - avail) / m_p - 1e-9))
        if n_extra > 0 or sc > sc0 * (1.0 + 1e-9):
            sized += 1
        st_data = strap(n_extra)
        reach = float(st_data["S"].max()) if station is None else station
        if reach * sc < z["s_need"] - 1e-12:
            short += 1
        tail_len = None
        if station is None and tail > 0.0:
            tail_len = max(0.0, top * sc - z["E_h"]) + tail * sc
        key = (n_extra, station)
        plan = plans.get(key)
        if plan is None:
            polys_e = st_data["polys"]
            if station is None:
                plan = (np.arange(len(st_data["pts"])), polys_e, [])
            else:
                if st_data["smax"] is None:
                    Se = st_data["S"]
                    st_data["smax"] = np.array([float(Se[pv].max())
                                                for pv in polys_e])
                kept, used, caps = _cut_plan(polys_e, st_data["smax"],
                                             st_data["S"], station)
                remap = {v: k for k, v in enumerate(used)}
                plan = (np.array(used, dtype=int),
                        [[remap[v] for v in polys_e[i]] for i in kept],
                        [[remap[v] for v in c] for c in caps])
            plans[key] = plan
        used, body, caps = plan
        local = _apply_zones(st_data["pts"][used] * sc, path, wrap, z, sc,
                             tail_len)
        chunks.append(inst["pos"] + local @ inst["m"].T)
        for vertices in body:
            polys.append([base + i for i in vertices])
            poly_path.append(tag_index)
        for vertices in caps:
            polys.append([base + i for i in vertices])
            poly_path.append(tag_index)
        base += len(used)
    return np.concatenate(chunks, axis=0), short, sized


def stamp(points, polys, poly_path, instances, scales, t_points, t_polys,
          tag_index):
    """Append one template copy per instance to the array package.

    points (P, 3); polys and poly_path are extended IN PLACE, every new
    polygon points at tag_index. Returns the new points array."""
    chunks = [np.asarray(points, dtype=float).reshape(-1, 3)]
    base = len(chunks[0])
    T = np.asarray(t_points, dtype=float).reshape(-1, 3)
    for inst, scale in zip(instances, scales):
        chunks.append(inst["pos"] + (float(scale) * T) @ inst["m"].T)
        for vertices in t_polys:
            polys.append([base + i for i in vertices])
            poly_path.append(tag_index)
        base += len(T)
    return np.concatenate(chunks, axis=0)
