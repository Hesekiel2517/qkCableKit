# -*- coding: utf-8 -*-
"""Cable geometry as plain arrays. No lx.

Roles come from the topology (topology.py). A sheath with wires gets a hollow
mouth at that end (outer bevel, end ring, inner bevel, inner wall down to the
insert depth, hidden cap). Every wire starts hidden inside the sheath on its
packing slot, runs out of the mouth and fans out onto its curve over Fan
Length. Free ends get bevelled caps.

The output is ONE package (Geometry): points (P, 3), polys (index lists,
quads only), poly_path (input path per polygon, for tags), poly_elem (element
per polygon: ELEM_BODY or ELEM_CONDUCTOR -- bare conductor/strands at
stripped ends) and cores ({wire path: (jacket path, number in that jacket)})
for the material tags (materials.py). Tubes come in the
order of their first input path; every count depends only on the input
topology and the channels (fixed topology).

Orientation: frame (t, n, b) with b = t x n, ring point j at
phi_j = pi + 2 pi (j + 1/2) / n. A band quad
(R_i[j], R_i[j+1], R_{i+1}[j+1], R_{i+1}[j]) has the right-hand normal
e_phi x (R_{i+1} - R_i). Where the ring sequence runs in +t on the outer wall
it points outward; on the inner wall it runs in -t and points to the axis; on
the end face it runs inward and points out of the mouth. All faces thus
point away from the material (test_geo_build checks the volume).
"""

import numpy as np

from . import frames, profiles, sections, strands, topology

KINDS = ("faces", "subd", "psub")
ELEM_BODY = 0        # tube of its path: jacket, wire insulation, plain cable
ELEM_CONDUCTOR = 1   # bare conductor or strands at a stripped end
TURN_LIMIT = {"faces": 15.0, "subd": 30.0, "psub": 30.0}   # degrees per ring
K_INNER = 4          # rings of the inner wall down to the insert depth (fixed)
K_INSERT = 4         # points of a wire inside the sheath (fixed)
CORE_DEPTH = 0.85    # wires end before the inner cap
GROW_STRIP = 0.35    # strip at most this share of the free length
# 1.9.0: an end that is to be stripped refines its last END_SEGMENTS segments
# by END_FACTOR -- a FIXED number of extra rings (+12 per end), so the cut has
# room on gentle, coarsely sampled curves too and the topology never depends
# on the pose (Cable Grow, Cable Sim).
END_SEGMENTS = 4
END_FACTOR = 4
MAX_DEPTH = 0.4      # insert depth at most 40 % of the sheath length


class Settings(object):
    def __init__(self, sides=12, subdivide=1, kind="faces", edge=0.06,
                 up=(0.0, 1.0, 0.0), twist=0.0, caps=True, core_sides=8, wall=0.2,
                 insert_depth=3.0, fan_length=4.0, open_ends=False, slot_order="",
                 structure=True, strip_ends=0, strip_length=0.008,
                 conductor_ratio=0.55, strand_detail=0, strand_count=19,
                 strand_lay=12.0, strand_rings=8, strand_jitter=0.15,
                 strand_splay=0.20, seed=1, profile=None):
        self.sides = even_sides(sides)
        self.profile = profile          # profiles.Profile for single cables, or None (round)
        self.core_sides = even_sides(core_sides)
        self.subdivide = max(int(subdivide), 1)
        self.kind = kind if kind in KINDS else "faces"
        self.edge = min(max(float(edge), 0.0), 0.3)
        self.up = np.asarray(up, dtype=float)
        self.twist = float(twist)
        self.caps = bool(caps)
        self.wall = min(max(float(wall), 0.02), 0.9)
        self.insert_depth = max(float(insert_depth), 0.1)
        self.fan_length = max(float(fan_length), 0.01)
        self.open_ends = bool(open_ends)
        self.slot_order = slot_order or ""
        self.structure = bool(structure)
        # Stripping and strands
        self.strip_ends = int(strip_ends)
        self.strip_length = max(float(strip_length), 0.0)
        self.conductor_ratio = min(max(float(conductor_ratio), 0.1), 0.95)
        self.strand_detail = int(strand_detail)
        self.strand_count = strands.snap_count(strand_count)
        self.strand_lay = max(float(strand_lay), 1.0)
        self.strand_rings = min(max(int(strand_rings), 3), 32)
        self.strand_jitter = min(max(float(strand_jitter), 0.0), 1.0)
        self.strand_splay = min(max(float(strand_splay), 0.0), 2.0)
        self.seed = int(seed)


def even_sides(n):
    """Even side count 4 to 32 (caps made of quads need it)."""
    n = int(min(max(int(n), 4), 32))
    return n + (n % 2)


class Geometry(object):
    def __init__(self):
        self.points = []
        self.polys = []
        self.poly_path = []
        self.poly_elem = []           # ELEM_* per polygon (materials)
        self.elem_now = ELEM_BODY     # element emit() is producing right now
        self.cores = {}               # wire path -> (jacket path, number)
        self.rings = []
        self.notes = []
        self.report = []
        self.probe = None             # (polygon index, point on the tube axis)
        self.worst_bend = None
        self.worst_turn = 0.0
        self.moved = 0
        self.slot_suggestion = ""
        self.kind = "faces"           # output kind (profile compensation)
        self.frames_last = None       # (n, b) of the last path_rings call
        self.profiled = []            # path indices built with a profile
        self.structure = ()           # roles and ends per tube (fixed topology check)
        self._count = 0

    def add_points(self, pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        base = self._count
        self.points.append(pts)
        self._count += len(pts)
        return base

    def finish(self):
        self.points = (np.concatenate(self.points, axis=0) if self.points
                       else np.zeros((0, 3)))
        return self

    @property
    def signature(self):
        return (len(self.points), len(self.polys), tuple(self.rings))


class Centerline(object):
    """Centre line with frames, queryable at any arc length."""

    def __init__(self, x, radius, t, n):
        self.x = np.asarray(x, dtype=float)
        self.radius = np.asarray(radius, dtype=float)
        self.t = np.asarray(t, dtype=float)
        self.n = np.asarray(n, dtype=float)
        self.s = frames.arc_length(self.x)
        self.length = float(self.s[-1])

    def at(self, s):
        s = np.clip(np.atleast_1d(np.asarray(s, dtype=float)), 0.0, self.length)
        pos = np.stack([np.interp(s, self.s, self.x[:, c]) for c in range(3)], 1)
        tan = np.stack([np.interp(s, self.s, self.t[:, c]) for c in range(3)], 1)
        tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-300)[:, None]
        nrm = np.stack([np.interp(s, self.s, self.n[:, c]) for c in range(3)], 1)
        nrm -= np.einsum("ij,ij->i", nrm, tan)[:, None] * tan
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]
        rad = np.interp(s, self.s, self.radius)
        return pos, tan, nrm, rad


def _dirs(n_vec, b_vec, sides, kind="faces", inset=0.0):
    if isinstance(sides, profiles.Profile):
        q = sides.ring(inset, kind)                  # (k, 2): X along b, Y along n
        return (q[:, 0][None, :, None] * b_vec[:, None, :]
                + q[:, 1][None, :, None] * n_vec[:, None, :])
    phi = np.pi + 2.0 * np.pi * (np.arange(sides) + 0.5) / sides
    return (np.cos(phi)[None, :, None] * n_vec[:, None, :]
            + np.sin(phi)[None, :, None] * b_vec[:, None, :])


def path_rings(geo, index, x, radius, normals, sides, comp):
    """Rings at the path points, with mitre correction.
    Returns (rings (m, sides, 3), dirs (m, sides, 3), u segment directions, h)."""
    m = len(x)
    seg = np.diff(x, axis=0)
    h = np.linalg.norm(seg, axis=1)
    u = seg / np.maximum(h, 1e-300)[:, None]
    t_ring = np.empty_like(x)
    t_ring[0], t_ring[-1] = u[0], u[-1]
    theta = np.zeros(m)
    kdir = np.zeros_like(x)
    if m > 2:
        bis = u[:-1] + u[1:]
        ln = np.linalg.norm(bis, axis=1)
        ok = ln > 1e-9
        t_ring[1:-1] = np.where(ok[:, None], bis / np.maximum(ln, 1e-300)[:, None], u[1:])
        cos = np.clip(np.einsum("ij,ij->i", u[:-1], u[1:]), -1.0, 1.0)
        theta[1:-1] = np.arccos(cos)
        k = u[1:] - u[:-1]
        k = k - np.einsum("ij,ij->i", k, t_ring[1:-1])[:, None] * t_ring[1:-1]
        kl = np.linalg.norm(k, axis=1)
        kdir[1:-1] = np.where((kl > 1e-12)[:, None], k / np.maximum(kl, 1e-300)[:, None], 0.0)
    n_vec = normals - np.einsum("ij,ij->i", normals, t_ring)[:, None] * t_ring
    n_vec = n_vec / np.maximum(np.linalg.norm(n_vec, axis=1), 1e-300)[:, None]
    b_vec = np.cross(t_ring, n_vec)
    dirs = _dirs(n_vec, b_vec, sides, geo.kind)
    geo.frames_last = (n_vec, b_vec)
    off = dirs * (radius * comp)[:, None, None]
    # Mitre: a round ring in the mitre plane is cos(theta/2) too narrow across
    # the segment -> stretch by 1/cos(theta/2) in the direction of curvature.
    stretch = 1.0 / np.maximum(np.cos(0.5 * theta), 0.25)
    along = np.einsum("msk,mk->ms", off, kdir)
    off = off + ((stretch - 1.0)[:, None] * along)[:, :, None] * kdir[:, None, :]
    if m > 2:
        hmin = np.minimum(h[:-1], h[1:])
        reach = sides.reach if isinstance(sides, profiles.Profile) else 1.0
        ratio = reach * radius[1:-1] * np.tan(0.5 * theta[1:-1]) / np.maximum(0.5 * hmin, 1e-300)
        i = int(np.argmax(ratio))
        if ratio[i] > 1.0 and (geo.worst_bend is None or ratio[i] > geo.worst_bend[0]):
            geo.worst_bend = (float(ratio[i]), index, x[i + 1].copy())
        geo.worst_turn = max(geo.worst_turn, float(np.degrees(theta.max())))
    return x[:, None, :] + off, dirs, u, h


def _ring(center, dirs, r):
    return center[None, :] + dirs * r


def end_rings(end, cl, rings, dirs, u, h, s, depth, geo, index, mouth, wall=None):
    """Rings at one end, ordered from the tube towards the end and, for a
    mouth, further inward. The first one replaces the path ring at the end.
    Returns (list, centre of the cap).

    Cap: bevel of width w = Edge Width x r; in SubD a support ring at the
    same distance on both sides.
    Mouth: outer bevel, end ring down to the inner wall, inner bevel, then the
    inner wall with K_INNER rings down to the insert depth and a hidden cap.
    The bevel is limited so that wall remains between both bevels (and
    support rings)."""
    m = len(cl.x)
    i = m - 1 if end == 1 else 0
    o = u[-1] if end == 1 else -u[0]               # points out of the tube
    xe, d = cl.x[i], dirs[i]
    comp = sections.radius_factor(s.kind, dirs.shape[1])
    R = float(cl.radius[i])
    w = s.edge * R
    subd = s.kind != "faces"
    seq = []
    if not s.caps and not mouth:
        return [rings[i]], None                   # open (tests and measurements only)
    if not mouth:
        if w > 0.0:
            if subd:
                seq.append(_ring(xe - 2.0 * w * o, d, R * comp))
            seq.append(_ring(xe - w * o, d, R * comp))
            seq.append(_ring(xe, d, (R - w) * comp))
            if subd:
                seq.append(_ring(xe, d, (R - 2.0 * w) * comp))
            if h[-1 if end == 1 else 0] < (3.0 if subd else 1.5) * w:
                geo.notes.append("Path %d: the end segment is shorter than the bevel "
                                 "(reduce Edge Width)" % index)
        else:
            seq.append(rings[i])
        return seq, xe.copy()
    r_in = R * (1.0 - (s.wall if wall is None else wall))
    wm = min(w, (R - r_in) / (5.0 if subd else 3.0))
    if wm > 0.0:
        if subd:
            seq.append(_ring(xe - 2.0 * wm * o, d, R * comp))
        seq.append(_ring(xe - wm * o, d, R * comp))
        seq.append(_ring(xe, d, (R - wm) * comp))
        if subd:
            seq.append(_ring(xe, d, (R - 2.0 * wm) * comp))
            seq.append(_ring(xe, d, (r_in + 2.0 * wm) * comp))
        seq.append(_ring(xe, d, (r_in + wm) * comp))
        seq.append(_ring(xe - wm * o, d, r_in * comp))
        if subd:
            seq.append(_ring(xe - 2.0 * wm * o, d, r_in * comp))
    else:
        seq.append(rings[i])
        seq.append(_ring(xe, d, r_in * comp))
    s_end = cl.length if end == 1 else 0.0
    sign = -1.0 if end == 1 else 1.0
    dk = depth * np.arange(1, K_INNER + 1) / K_INNER
    pos, tan, nrm, rad = cl.at(s_end + sign * dk)
    ddir = _dirs(nrm, np.cross(tan, nrm), dirs.shape[1])
    for k in range(K_INNER):
        seq.append(_ring(pos[k], ddir[k], rad[k] * (1.0 - s.wall) * comp))
    center = cl.at(s_end + sign * depth)[0][0]
    return seq, center


def emit(geo, index, all_rings, c0, c1, probe_ring, prof_caps=None):
    """Points and quads of a tube: ring sequence plus a cap at both ends
    (fans of quads around a centre point; a single quad for 4 sides)."""
    R = len(all_rings)
    sides = all_rings[0].shape[0]
    fan0 = c0 is not None and sides > 4
    fan1 = c1 is not None and sides > 4
    stack = [np.asarray(all_rings).reshape(-1, 3)]
    if fan0:
        stack = [c0[None, :]] + stack
    if fan1:
        stack = stack + [c1[None, :]]
    base = geo.add_points(np.concatenate(stack, axis=0))
    cs = base if fan0 else None
    r0 = base + (1 if fan0 else 0)
    ce = r0 + R * sides if fan1 else None

    def idx(ring, j):
        return r0 + ring * sides + (j % sides)

    if c0 is not None and sides == 4:
        geo.polys.append([idx(0, 3), idx(0, 2), idx(0, 1), idx(0, 0)])
        geo.poly_path.append(index)
    elif fan0:
        for k in range(sides // 2):
            geo.polys.append([cs, idx(0, 2 * k + 2), idx(0, 2 * k + 1), idx(0, 2 * k)])
            geo.poly_path.append(index)
    if prof_caps is not None and prof_caps[0] is not None:
        for a, b, c in prof_caps[0]:                 # start: reversed like the fans
            geo.polys.append([idx(0, c), idx(0, b), idx(0, a)])
            geo.poly_path.append(index)
    first_band = len(geo.polys)
    for ring in range(R - 1):
        for j in range(sides):
            geo.polys.append([idx(ring, j), idx(ring, j + 1), idx(ring + 1, j + 1), idx(ring + 1, j)])
            geo.poly_path.append(index)
    last = R - 1
    if c1 is not None and sides == 4:
        geo.polys.append([idx(last, 0), idx(last, 1), idx(last, 2), idx(last, 3)])
        geo.poly_path.append(index)
    elif fan1:
        for k in range(sides // 2):
            geo.polys.append([ce, idx(last, 2 * k), idx(last, 2 * k + 1), idx(last, 2 * k + 2)])
            geo.poly_path.append(index)
    if prof_caps is not None and prof_caps[1] is not None:
        for a, b, c in prof_caps[1]:
            geo.polys.append([idx(last, a), idx(last, b), idx(last, c)])
            geo.poly_path.append(index)
    if geo.probe is None and 0 <= probe_ring < R - 1:
        axis = 0.5 * (all_rings[probe_ring].mean(axis=0) + all_rings[probe_ring + 1].mean(axis=0))
        geo.probe = (first_band + probe_ring * sides, axis)
    geo.poly_elem.extend([geo.elem_now] * (len(geo.polys) - len(geo.poly_elem)))
    geo.rings.append(R)


def tube(geo, index, cl, settings, sides, ends=("cap", "cap"), depth=(0.0, 0.0),
         walls=(None, None)):
    """One tube along the centre line cl with a cap or mouth per end.
    walls: wall share per end instead of s.wall (insulation cut)."""
    if isinstance(sides, profiles.Profile):
        _tube_profile(geo, index, cl, settings, sides, ends, depth, walls)
        return
    comp = sections.radius_factor(settings.kind, sides)
    rings, dirs, u, h = path_rings(geo, index, cl.x, cl.radius, cl.n, sides, comp)
    start, c0 = end_rings(0, cl, rings, dirs, u, h, settings, depth[0], geo, index,
                          ends[0] == "mouth", walls[0])
    stop, c1 = end_rings(1, cl, rings, dirs, u, h, settings, depth[1], geo, index,
                         ends[1] == "mouth", walls[1])
    m = len(cl.x)
    all_rings = start[::-1] + [rings[k] for k in range(1, m - 1)] + stop
    emit(geo, index, all_rings, c0, c1, len(start) - 1 + (m - 1) // 2)


def _tube_profile(geo, index, cl, s, prof, ends, depth, walls):
    """tube() for a profiled cable: the same ring sequence as the round one,
    insets as offsets of the contour, caps triangulated from the contour."""
    rings, _dirs_p, u, h = path_rings(geo, index, cl.x, cl.radius, cl.n, prof, 1.0)
    frame = geo.frames_last
    start, c0, d0 = _end_rings_profile(0, cl, rings, u, h, s, depth[0], geo, index,
                                       ends[0] == "mouth", walls[0], prof, frame)
    stop, c1, d1 = _end_rings_profile(1, cl, rings, u, h, s, depth[1], geo, index,
                                      ends[1] == "mouth", walls[1], prof, frame)
    m = len(cl.x)
    all_rings = start[::-1] + [rings[k] for k in range(1, m - 1)] + stop
    caps = (prof.cap(d0) if c0 is not None else None,
            prof.cap(d1) if c1 is not None else None)
    emit(geo, index, all_rings, None, None, len(start) - 1 + (m - 1) // 2, prof_caps=caps)


def _end_rings_profile(end, cl, rings, u, h, s, depth, geo, index, mouth, wall, prof, frame):
    """end_rings() for a profile. Every radius r of the round version becomes
    the inset (R - r) / R of the contour. Returns (rings, centre or None,
    inset of the ring the cap closes)."""
    m = len(cl.x)
    i = m - 1 if end == 1 else 0
    o = u[-1] if end == 1 else -u[0]
    xe = cl.x[i]
    n_i, b_i = frame[0][i], frame[1][i]
    R = float(cl.radius[i])
    kind = s.kind

    def ring(center, inset, nv=n_i, bv=b_i, rad=R):
        q = prof.ring(inset, kind)
        return center[None, :] + rad * (q[:, :1] * bv[None, :] + q[:, 1:2] * nv[None, :])

    w = s.edge * R
    we = s.edge
    subd = kind != "faces"
    seq = []
    if not s.caps and not mouth:
        return [rings[i]], None, None
    if not mouth:
        cap = 0.0
        if w > 0.0:
            if subd:
                seq.append(ring(xe - 2.0 * w * o, 0.0))
            seq.append(ring(xe - w * o, 0.0))
            seq.append(ring(xe, we))
            cap = we
            if subd:
                seq.append(ring(xe, 2.0 * we))
                cap = 2.0 * we
            if h[-1 if end == 1 else 0] < (3.0 if subd else 1.5) * w:
                geo.notes.append("Path %d: the end segment is shorter than the bevel "
                                 "(reduce Edge Width)" % index)
        else:
            seq.append(rings[i])
        return seq, xe.copy(), cap
    wl = s.wall if wall is None else wall           # inset of the inner wall
    wm = min(w, R * wl / (5.0 if subd else 3.0))
    wn = wm / R
    if wm > 0.0:
        if subd:
            seq.append(ring(xe - 2.0 * wm * o, 0.0))
        seq.append(ring(xe - wm * o, 0.0))
        seq.append(ring(xe, wn))
        if subd:
            seq.append(ring(xe, 2.0 * wn))
            seq.append(ring(xe, wl - 2.0 * wn))
        seq.append(ring(xe, wl - wn))
        seq.append(ring(xe - wm * o, wl))
        if subd:
            seq.append(ring(xe - 2.0 * wm * o, wl))
    else:
        seq.append(rings[i])
        seq.append(ring(xe, wl))
    s_end = cl.length if end == 1 else 0.0
    sign = -1.0 if end == 1 else 1.0
    dk = depth * np.arange(1, K_INNER + 1) / K_INNER
    pos, tan, nrm, rad = cl.at(s_end + sign * dk)
    bk = np.cross(tan, nrm)
    for k in range(K_INNER):
        seq.append(ring(pos[k], s.wall, nrm[k], bk[k], float(rad[k])))
    center = cl.at(s_end + sign * depth)[0][0]
    return seq, center, s.wall


def _prepare(path, s, geo):
    """Offset duplicates, refine (Catmull-Rom), carry radius and normals along."""
    pts = np.asarray(path["points"], dtype=float)
    rad = np.broadcast_to(np.asarray(path["radius"], dtype=float), (len(pts),)).copy()
    pts, moved = sections.separate_duplicates(pts, rad)
    geo.moved += moved
    given = path.get("normals")
    sub = int(path.get("subdivide", s.subdivide))
    attrs = [rad] + ([np.asarray(given, dtype=float)] if given is not None else [])
    fine, fattrs = sections.refine(pts, sub, attrs)
    fine, moved = sections.separate_duplicates(fine, fattrs[0])
    geo.moved += moved
    return {"points": fine, "radius": fattrs[0], "normals": fattrs[1] if given is not None else None}


def _smoothstep_fall(u):
    u = np.clip(u, 0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


# The first segments of every wire are refined by a FIXED factor before the
# fan-out (1.8.0): the exit bend needs rings, and a fixed factor keeps the
# point count independent of the pose (stable topology over time).
FAN_HEAD_SEGMENTS = 3
FAN_HEAD_FACTOR = 6


def _refine_head(x, rad, nrm, segments=FAN_HEAD_SEGMENTS, factor=FAN_HEAD_FACTOR):
    """Split the first `segments` segments of a polyline into `factor` parts
    each (linear). Radius likewise, normals interpolated and normalised."""
    m = min(int(segments), len(x) - 1)
    if m < 1 or factor < 2:
        return x, rad, nrm
    t = np.arange(factor, dtype=float) / factor
    idx = np.concatenate([i + t for i in range(m)])
    lo = np.floor(idx).astype(int)
    fr = (idx - lo)[:, None]
    head_x = x[lo] + fr * (x[lo + 1] - x[lo])
    new_x = np.concatenate([head_x, x[m:]], axis=0)
    new_r = np.concatenate([rad[lo] + fr[:, 0] * (rad[lo + 1] - rad[lo]), rad[m:]])
    new_n = None
    if nrm is not None:
        head_n = nrm[lo] + fr * (nrm[lo + 1] - nrm[lo])
        head_n /= np.maximum(np.linalg.norm(head_n, axis=1), 1e-300)[:, None]
        new_n = np.concatenate([head_n, nrm[m:]], axis=0)
    return new_x, new_r, new_n


def insert_core(core, jacket_cl, mouth_end, rho, theta, depth, fan):
    """Centre line of a wire: a hidden piece inside the sheath on its slot,
    then its own curve plus slot vector x w(s); w falls from 1 to 0 over
    `fan` with a smoothstep. Inside the sheath the slot vector is carried in
    the sheath frame, afterwards in the wire's frame. The wire starts at the
    junction (start of core['points']).
    Returns (points, radius, normals or None, start normal)."""
    s_m = jacket_cl.length if mouth_end == 1 else 0.0
    sign = -1.0 if mouth_end == 1 else 1.0
    dk = depth * (K_INSERT - np.arange(K_INSERT)) / K_INSERT
    pos, tan, nrm, _rad = jacket_cl.at(s_m + sign * dk)
    t_out = tan if mouth_end == 1 else -tan
    b = np.cross(t_out, nrm)
    x_in = pos + rho * (np.cos(theta) * nrm + np.sin(theta) * b)

    x = np.asarray(core["points"], dtype=float)
    rad = np.broadcast_to(np.asarray(core["radius"], dtype=float), (len(x),)).astype(float)
    nrm_c = (np.asarray(core["normals"], dtype=float)
             if core.get("normals") is not None else None)
    x, rad, nrm_c = _refine_head(x, rad, nrm_c)
    tc = frames.tangents(x)
    p_m, t_mj, n_mj, _r = jacket_cl.at(s_m)
    n_m = n_mj[0]
    rc = frames.double_reflection(x, tc, n_m - np.dot(n_m, tc[0]) * tc[0])
    bc = np.cross(tc, rc)
    s_arc = frames.arc_length(x)
    wgt = _smoothstep_fall(s_arc / max(fan, 1e-9))
    x_off = x + (wgt * rho)[:, None] * (np.cos(theta) * rc + np.sin(theta) * bc)
    # Blend the DIRECTION too (1.8.0): from a straight line out of the slot
    # along the sheath axis to the wire's own curve. The smoothstep starts
    # flat, so the wire leaves the mouth parallel to the sheath instead of
    # kinking by its drawn exit angle.
    t_m = t_mj[0] if mouth_end == 1 else -t_mj[0]
    b_m = np.cross(t_m, n_m)
    slot_m = p_m[0] + rho * (np.cos(theta) * n_m + np.sin(theta) * b_m)
    line = slot_m[None, :] + s_arc[:, None] * t_m[None, :]
    x_own = wgt[:, None] * line + (1.0 - wgt)[:, None] * x_off
    full_x = np.concatenate([x_in, x_own], axis=0)
    full_r = np.concatenate([np.full(K_INSERT, rad[min(1, len(rad) - 1)]), rad])
    given = None
    if nrm_c is not None:
        given = np.concatenate([nrm, nrm_c], axis=0)
    return full_x, full_r, given, nrm[0]


def build(paths, settings):
    """All paths into one package. paths: dicts with 'points', 'radius',
    optional 'normals' (cable_normal) and 'subdivide'."""
    s = settings
    geo = Geometry()
    geo.kind = s.kind
    prepared = []
    for k, path in enumerate(paths):
        if len(np.asarray(path["points"])) < 2:
            geo.notes.append("Path %d has fewer than two points and is skipped" % k)
            prepared.append(None)
            continue
        prepared.append(_prepare(path, s, geo))
    valid = [k for k, p in enumerate(prepared) if p is not None]
    plans, report, notes = topology.plan([prepared[k] for k in valid], s.slot_order,
                                         s.open_ends, s.structure)
    for p in plans:                                     # plan sources -> input indices
        p.sources = [valid[k] for k in p.sources]
    geo.report.extend(report)
    geo.notes.extend(notes)

    depth, lines, fallback, done = {}, {}, [], set()
    guard = 0
    while len(done) < len(plans) and guard < 4 * len(plans) + 4:
        guard += 1
        for pi, p in enumerate(plans):
            if pi in done:
                continue
            if any(ins is not None and ins[0] not in done for ins in p.insert):
                continue                                 # sheath first
            x, r, given, r0 = p.points, p.radius, p.normals, None
            for end in (0, 1):
                ins = p.insert[end]
                if ins is None:
                    continue
                jp, jend = ins
                jcl = lines[jp]
                rho, theta = plans[jp].slot_geo[jend][pi]
                cdepth = CORE_DEPTH * depth[(jp, jend)]
                fan = s.fan_length * float(jcl.radius[-1 if jend == 1 else 0])
                core = {"points": x, "radius": r, "normals": given}
                if end == 0:
                    x, r, given, r0 = insert_core(core, jcl, jend, rho, theta, cdepth, fan)
                else:
                    rev = {"points": x[::-1], "radius": r[::-1],
                           "normals": None if given is None else given[::-1]}
                    x2, r2, g2, _r0 = insert_core(rev, jcl, jend, rho, theta, cdepth, fan)
                    x, r = x2[::-1], r2[::-1]
                    given = None if g2 is None else g2[::-1]
            t, n, info = frames.path_frames(x, s.up, given, s.twist, r0=r0)
            if info["fallback"]:
                fallback.append(p.index)
            cl = Centerline(x, r, t, n)
            lines[pi] = cl
            for end in (0, 1):
                if p.ends[end] == "mouth":
                    d = s.insert_depth * float(r[-1 if end == 1 else 0])
                    if d > MAX_DEPTH * cl.length:
                        geo.notes.append("Path %d: insert depth reduced to %.1f mm (sheath too short)"
                                         % (p.index, 1e3 * MAX_DEPTH * cl.length))
                        d = MAX_DEPTH * cl.length
                    depth[(pi, end)] = d
            _assign_slots(geo, plans, pi, cl, s)
            done.add(pi)
    for pi, p in enumerate(plans):
        if pi not in lines:
            geo.notes.append("Path %d: wire without a usable sheath, built as a single tube" % p.index)
            t, n, _i = frames.path_frames(p.points, s.up, p.normals, s.twist)
            lines[pi] = Centerline(p.points, p.radius, t, n)
            p.ends = ["cap", "cap"]

    geo.structure = tuple((p.index, p.role, tuple(p.ends), tuple(p.sources)) for p in plans)
    by_jacket = {}                                       # wires numbered per jacket
    for p in plans:
        if p.role != "core":
            continue
        jp = next((ins[0] for ins in p.insert if ins is not None), None)
        if jp is not None:
            by_jacket.setdefault(plans[jp].index, []).append(p.index)
    geo.cores = {w: (j, k + 1) for j, ws in by_jacket.items()
                 for k, w in enumerate(sorted(ws))}
    for pi, p in enumerate(plans):                       # fixed order: first input path
        sides = s.sides if p.role in ("jacket", "plain") else s.core_sides
        if p.role == "plain" and s.profile is not None:
            sides = s.profile                     # 1.9.0: profiles for single cables
            geo.profiled.append(p.index)
        ends = list(e if e == "mouth" else "cap" for e in p.ends)
        walls = [None, None]
        cl = lines[pi]
        stripped = []
        if s.strip_ends and s.strip_length > 0.0 and p.role != "jacket":
            stripped = strands.strip_ends(ends, p.insert, s.strip_ends)
            # The tip grows along (growth animation): the strip scales
            # smoothly with the FREE length -- the hidden inserted part inside
            # the sheath (CORE_DEPTH x insert depth per inserted end) does not
            # count. Otherwise a freshly grown wire would consist almost only
            # of strands, meeting the other wires' strands at the mouth. No
            # jump: on a short wire the tip is insulated first and the copper
            # grows out.
            if stripped:
                cl = _refine_ends(cl, stripped)          # fixed +12 rings per end
            # ring spacing AT each end (not the average of the whole curve)
            h_at = {0: float(cl.s[1] - cl.s[0]), 1: float(cl.s[-1] - cl.s[-2])}
            hidden = sum(CORE_DEPTH * depth.get(tuple(ins), 0.0)
                         for ins in p.insert if ins is not None)
            avail = max(cl.length - hidden, 0.0)
            strip_of = {e: min(s.strip_length, GROW_STRIP * avail)
                        for e in stripped}
            short = [e for e in stripped if strip_of[e] <= 1.5 * h_at[e]]
            if short and avail > 4.0 * s.strip_length:
                # a long cable whose end is still too coarse: say so instead of
                # silently leaving the insulation on (short growing tips stay quiet)
                geo.notes.append("Path %d: Strip Length (%.1f mm) is shorter than 1.5 rings at "
                                 "the end (%.1f mm): raise Strip Length or Subdivide"
                                 % (p.index, 1e3 * s.strip_length, 1.5e3 * max(h_at[e] for e in short)))
            stripped = [e for e in stripped if e not in short]
        if stripped:
            # The insulation ends strip_of[e] before each end: same ring
            # count, redistributed over the shorter arc (fixed topology).
            s0 = strip_of[0] if 0 in stripped else 0.0
            s1 = cl.length - (strip_of[1] if 1 in stripped else 0.0)
            pos, tan, nrm, rad = strands.resample_like(cl, s0, s1)
            iso = Centerline(pos, rad, tan, nrm)
            for e in stripped:
                ends[e] = "mouth"
                walls[e] = 1.0 - 1.02 * s.conductor_ratio     # inner wall just above the conductor
            dpt = tuple(min(2.0 * h_at[e], 0.4 * strip_of[e]) if e in stripped
                        else depth.get((pi, e), 0.0) for e in (0, 1))
            tube(geo, p.index, iso, s, sides, tuple(ends), dpt, tuple(walls))
            for e in stripped:
                _emit_strip(geo, p.index, cl, s, e, h_at[e], strip_of[e],
                            prof=sides if isinstance(sides, profiles.Profile) else None)
        else:
            tube(geo, p.index, cl, s, sides, tuple(ends),
                 (depth.get((pi, 0), 0.0), depth.get((pi, 1), 0.0)))

    if fallback:
        geo.notes.append("Up Vector is almost parallel to the start of path %s: the "
                         "frame may jump over time there (change Up Vector)"
                         % ", ".join(str(k) for k in fallback[:5]))
    if geo.moved:
        geo.notes.append("%d duplicate point(s) offset slightly (point count stays fixed)" % geo.moved)
    if geo.worst_bend is not None:
        ratio, k, pos = geo.worst_bend
        geo.notes.append("Tight bend in path %d at (%.1f, %.1f, %.1f) mm: neighbouring rings "
                         "overlap (r tan(theta/2) = %.1f x h/2). Increase Subdivide "
                         "or reduce the radius" % (k, 1e3 * pos[0], 1e3 * pos[1], 1e3 * pos[2], ratio))
    limit = TURN_LIMIT[s.kind]
    if geo.worst_turn > limit:
        geo.notes.append("Up to %.0f degrees tangent turn per ring (guideline %.0f): "
                         "increase Subdivide" % (geo.worst_turn, limit))
    geo.report.append("Rings per tube: %s" % ", ".join("%d" % r for r in geo.rings))
    return geo.finish()


def _refine_ends(cl, ends, segments=END_SEGMENTS, factor=END_FACTOR):
    """Centre line with the last `segments` segments at each end in `ends`
    split into `factor` parts (linear, by arc length; every old point kept).
    A segment shared by both ends is split once."""
    m = len(cl.x)
    k = min(int(segments), m - 1)
    split = set()
    for e in ends:
        split.update(range(m - 1 - k, m - 1) if e == 1 else range(0, k))
    t = np.arange(1, int(factor)) / float(factor)
    extra = [cl.s[i] + t * (cl.s[i + 1] - cl.s[i]) for i in sorted(split)
             if cl.s[i + 1] - cl.s[i] > 1e-12]
    if not extra:
        return cl
    s_new = np.sort(np.concatenate([cl.s] + extra))
    pos, tan, nrm, rad = cl.at(s_new)
    return Centerline(pos, rad, tan, nrm)


def _emit_strip(geo, index, cl, s, end, h_end, strip_length=None, prof=None):
    """Conductor or strands at the stripped end `end`: they start HIDE_RINGS
    ring spans before the insulation cut, hidden inside. All point counts
    come from channels -- fixed topology is kept."""
    r_end = float(cl.radius[-1 if end == 1 else 0])
    r_cond = s.conductor_ratio * r_end
    strip = s.strip_length if strip_length is None else strip_length
    hide = strands.HIDE_RINGS * h_end
    if end == 1:
        s0, s1 = cl.length - strip - hide, cl.length
    else:
        s0, s1 = strip + hide, 0.0                     # oriented towards the tip
    count = max(s.strand_rings, 4)
    pos, tan, nrm, _rad = strands.resample(cl, s0, s1, count)
    bvec = np.cross(tan, nrm)                          # the ring frame's binormal
    if end == 0:
        tan = -tan                                     # tangent in running direction
    geo.elem_now = ELEM_CONDUCTOR
    try:
        if prof is None:
            _emit_conductor(geo, index, s, pos, tan, nrm, r_cond, count)
        else:
            # one conductor per profile position (Twin: two, Ribbon: a row)
            for X, Y, r_max in prof.conductors():
                off = r_end * (X * bvec + Y * nrm)
                _emit_conductor(geo, index, s, pos + off, tan, nrm,
                                r_end * min(s.conductor_ratio, r_max), count)
    finally:
        geo.elem_now = ELEM_BODY


def _emit_conductor(geo, index, s, pos, tan, nrm, r_cond, count):
    if s.strand_detail == 0:
        clc = Centerline(pos, np.full(count, r_cond), tan, nrm)
        tube(geo, index, clc, s, s.core_sides)
        return
    if s.strand_detail == 2:
        geo.notes.append("Strand Detail Polylines is not available yet, Tubes is used")
    for pts, rad, e_r in strands.strand_paths(pos, tan, nrm, r_cond, s.strand_count,
                                              s.strand_lay, s.strand_jitter,
                                              s.strand_splay, s.seed, index):
        t_d = frames.tangents(pts)
        n_d = e_r - np.einsum("ij,ij->i", e_r, t_d)[:, None] * t_d
        n_d /= np.maximum(np.linalg.norm(n_d, axis=1), 1e-300)[:, None]
        clc = Centerline(pts, rad, t_d, n_d)
        tube(geo, index, clc, s, 4)


def _assign_slots(geo, plans, pi, cl, s):
    """Packing slots of the wires at the mouths of sheath pi, in the sheath's
    frame at the junction, plus the suggestion for Assign Slots: sorted by
    exit angle, the start rotated so the slots lie closest to the directions."""
    p = plans[pi]
    p.slot_geo = [{}, {}]
    for end in (0, 1):
        cores = p.cores[end]
        if p.ends[end] != "mouth" or not cores:
            continue
        R = float(cl.radius[-1 if end == 1 else 0])
        r_in = R * (1.0 - s.wall)
        radii = [topology.median_radius(plans[ci].radius) for ci in cores]
        rho, theta, fits = topology.slots(radii, r_in, p.slot_start[end])
        if not fits:
            geo.notes.append("The wires of path %d do not fit into the sheath (inner radius %.2f mm, "
                             "wires %s mm): building anyway"
                             % (p.index, 1e3 * r_in, "/".join("%.2f" % (1e3 * r) for r in radii)))
        for k, ci in enumerate(cores):
            p.slot_geo[end][ci] = (float(rho[k]), float(theta[k]))
        s_m = cl.length if end == 1 else 0.0
        pos, tan, nrm, _r = cl.at(s_m)
        t_out = tan[0] if end == 1 else -tan[0]
        b = np.cross(t_out, nrm[0])
        fan = s.fan_length * R
        alpha, radius_of = {}, {}
        for ci in cores:
            c = plans[ci]
            q = c.points
            if np.linalg.norm(q[-1] - pos[0]) < np.linalg.norm(q[0] - pos[0]):
                q = q[::-1]
            sc = frames.arc_length(q)
            j = int(min(np.searchsorted(sc, fan), len(q) - 1))
            v = q[j] - pos[0]
            alpha[c.index] = float(np.arctan2(np.dot(v, b), np.dot(v, nrm[0])))
            radius_of[c.index] = topology.median_radius(c.radius)
        ranked = sorted(alpha, key=lambda i: alpha[i])
        _rho, base, _f = topology.slots([radius_of[i] for i in ranked], r_in, 0.0)
        diff = np.array([alpha[i] for i in ranked]) - base
        start = float(np.degrees(np.arctan2(np.sin(diff).sum(), np.cos(diff).sum())))
        part = "%s@%.0f" % (",".join(str(i) for i in ranked), start)
        geo.slot_suggestion = part if not geo.slot_suggestion else geo.slot_suggestion + "; " + part
