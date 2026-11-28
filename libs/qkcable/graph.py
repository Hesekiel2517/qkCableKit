# -*- coding: utf-8 -*-
"""Rod graph for qkcable. No lx import.

Input are resampled polylines (one per cable or wire) with a radius per
point. Shared end points are merged into ONE particle; junctions follow
from that without further work.

Output is a `RodSystem`: flat numpy arrays that the solver in newton.py
uses directly.
"""

import numpy as np

from . import quat

# Presets: (effective E [Pa], effective density [kg/m^3], Poisson ratio).
# Rough values, calibrated with a cantilever test.
PRESETS = {
    "silicone": (10e6, 2000.0, 0.4),
    "sheath_soft": (40e6, 2400.0, 0.4),
    "strand": (60e6, 2800.0, 0.4),
    "sheath_stiff": (200e6, 2800.0, 0.4),
}


class RodSystem(object):
    """All state and structure arrays of a cable system."""

    def __init__(self):
        self.x = None          # (P,3) positions
        self.x_rest = None     # (P,3) drawn positions
        self.radius = None     # (P,)
        self.mass = None       # (P,)
        self.w = None          # (P,) inverse mass, 0 = pinned
        self.seg = None        # (S,2) particle indices a -> b
        self.l = None          # (S,) rest length
        self.q = None          # (S,4)
        self.q_rest = None     # (S,4)
        self.wq = None         # (S,) inverse inertia weight, 0 = pinned
        self.joint = None      # (J,2) segment indices j -> k
        self.lbar = None       # (J,)
        self.omega0 = None     # (J,3) rest Darboux vector (as Im(conj(qj) qk))
        self.alpha = None      # (J,3) compliance bend/bend/twist
        self.rods = []         # per rod: particle indices in order
        self.rod_segs = []     # per rod: segment indices in order
        self.rod_source = []   # per rod: index of the input polyline

    @property
    def n_particles(self):
        return self.x.shape[0]

    def total_length(self):
        return float(self.l.sum())

    def pin_particle(self, index):
        self.w[index] = 0.0

    def pin_segment(self, index):
        """Lock the direction of a segment (exit from a connector/clamp).

        The joint next to a clamped segment only bends on its free half: the
        other half sits in the clamp. Without this correction the cantilever
        acts half a segment too long -- 7 % too much sag at 30 segments;
        with it the error is O(h^2).
        """
        if self.wq[index] == 0.0:
            return
        self.wq[index] = 0.0
        if len(self.joint):
            touching = (self.joint[:, 0] == index) | (self.joint[:, 1] == index)
            self.alpha[touching] *= 0.5


def _merge_endpoints(polylines, tol):
    """Assign global particle indices; end points closer than tol share a
    particle. Inner points are never merged."""
    positions = []
    end_index = []   # (pos, global index) of the end points so far
    rods = []
    for pts in polylines:
        n = len(pts)
        ids = []
        for i, p in enumerate(pts):
            gid = None
            if i == 0 or i == n - 1:
                for pos, g in end_index:
                    if np.linalg.norm(pos - p) <= tol:
                        gid = g
                        break
            if gid is None:
                gid = len(positions)
                positions.append(np.asarray(p, dtype=float))
                if i == 0 or i == n - 1:
                    end_index.append((positions[gid], gid))
            ids.append(gid)
        rods.append(ids)
    return np.array(positions), rods


def split_at_junctions(polylines, radii, tol):
    """Create junctions (same idea as in Cable Grow, curve_tree.py): a wire
    may attach with ONE of its ends anywhere on another curve, not only at
    its end, and not only exactly but within a tolerance.

    An end closer than tol to an inner point of another polyline snaps onto
    it, and the other polyline is split there. An end closer than tol to
    another END snaps onto that end. Afterwards the pieces share exactly one
    point, and _merge_endpoints turns it into one shared particle.

    Returns (pieces, radii, sources): source is, per piece, the index of the
    input polyline it was cut from."""
    polylines = [np.array(p, dtype=float) for p in polylines]
    n = len(polylines)
    cuts = [set() for _ in range(n)]
    for a in range(n):
        for end in (0, -1):
            e = polylines[a][end]
            best = None
            for b in range(n):
                if b == a:
                    continue
                d = np.linalg.norm(polylines[b] - e, axis=1)
                j = int(np.argmin(d))
                inner = 0 < j < len(d) - 1
                spacing = float(np.linalg.norm(polylines[b][1] - polylines[b][0]))
                reach = tol + (0.5 * spacing if inner else 0.0)
                if d[j] <= reach and (best is None or d[j] < best[0]):
                    best = (d[j], b, j, inner)
            if best is None:
                continue
            _d, b, j, inner = best
            if inner:
                polylines[b][j] = e                  # inner point snaps onto the end
                cuts[b].add(j)
            else:
                polylines[a][end] = polylines[b][j]  # end snaps onto the end
    out_p, out_r, out_s = [], [], []
    for b in range(n):
        marks = [0] + sorted(cuts[b]) + [len(polylines[b]) - 1]
        rad = radii[b]
        for lo, hi in zip(marks[:-1], marks[1:]):
            if hi - lo < 1:
                continue
            out_p.append(polylines[b][lo:hi + 1])
            out_r.append(rad if np.ndim(rad) == 0 else np.asarray(rad)[lo:hi + 1])
            out_s.append(b)
    return out_p, out_r, out_s


def _orient_rods(rods, radii):
    """Orient all rods as a directed flow away from ONE source.

    Then every junction has exactly one incoming segment and only outgoing
    ones otherwise. That keeps the relative rotation at joints small; at 180
    degrees Im(conj(q) u) would be insensitive.
    Source: a free end of the thickest rod.
    """
    n = len(rods)
    if n == 1:
        return rods, radii
    ends = {}
    for r, ids in enumerate(rods):
        for e in (ids[0], ids[-1]):
            ends.setdefault(e, []).append(r)
    thickest = int(np.argmax([np.max(r) for r in radii]))
    ids = rods[thickest]
    # Source = the end of the thickest rod with fewer neighbours.
    start_free = len(ends[ids[0]]) <= len(ends[ids[-1]])
    oriented = [None] * n
    out_radii = [None] * n

    def place(r, entry):
        ids_r, rad_r = rods[r], radii[r]
        if ids_r[0] != entry:
            ids_r, rad_r = ids_r[::-1], rad_r[::-1]
        oriented[r], out_radii[r] = ids_r, rad_r
        return ids_r[-1]

    queue = [(thickest, ids[0] if start_free else ids[-1])]
    seen = {thickest}
    while queue:
        r, entry = queue.pop(0)
        tail = place(r, entry)
        for other in ends[tail]:
            if other not in seen:
                seen.add(other)
                queue.append((other, tail))
    for r in range(n):          # unconnected rods: as drawn
        if oriented[r] is None:
            oriented[r], out_radii[r] = rods[r], radii[r]
    return oriented, out_radii


def build(polylines, radii, preset="sheath_soft", stiffness=1.0,
          rest_shape=1.0, merge_tol=1e-6, junction_tol=0.0, factors=None):
    """Build a RodSystem from resampled polylines.

    polylines: list of (n,3) arrays. radii: list of (n,) arrays or scalars.
    stiffness: multiplier on EI and GJ. rest_shape: 1 = the drawn shape is
    stress-free, 0 = straight cable.
    factors: stiffness factor per input polyline (weight map
    cable_stiffness) or None. Applies to EI and GJ of that polyline's
    segments; at a joint between two pieces the factor of the thinner side,
    which gives way there, applies.
    """
    E, rho, nu = PRESETS[preset] if isinstance(preset, str) else preset
    polylines = [np.asarray(p, dtype=float) for p in polylines]
    # Source per piece. _merge_endpoints and _orient_rods keep the order of
    # the pieces (they only reverse single ones), so the list stays valid
    # for the finished rods.
    sources = list(range(len(polylines)))
    if junction_tol > 0.0 and len(polylines) > 1:
        polylines, radii, sources = split_at_junctions(polylines, list(radii), junction_tol)
    radii = [np.full(len(p), float(r)) if np.ndim(r) == 0
             else np.asarray(r, dtype=float)
             for p, r in zip(polylines, radii)]

    x, rods = _merge_endpoints(polylines, merge_tol)
    rods, radii = _orient_rods(rods, radii)

    sysm = RodSystem()
    P = x.shape[0]
    radius = np.zeros(P)
    for ids, rad in zip(rods, radii):
        # At a shared particle the larger radius (the sheath) wins.
        np.maximum.at(radius, np.array(ids), rad)

    seg, rod_segs = [], []
    for ids in rods:
        first = len(seg)
        seg.extend(zip(ids[:-1], ids[1:]))
        rod_segs.append(list(range(first, len(seg))))
    seg = np.array(seg, dtype=np.intp)
    d = x[seg[:, 1]] - x[seg[:, 0]]
    l = np.linalg.norm(d, axis=1)
    if np.any(l < 1e-12):
        raise ValueError("segment of zero length in the input")
    t = d / l[:, None]

    # Radius per segment: for stiffness and mass the mean of the rod's own
    # values, not of the merged ones at the junction.
    seg_r = np.concatenate([0.5 * (rad[:-1] + rad[1:]) for rad in radii])
    # Stiffness factor per segment, via the source of the piece
    fac = np.ones(len(polylines)) if factors is None else np.asarray(factors, dtype=float)
    seg_f = np.concatenate([np.full(len(ids) - 1, fac[src]) for ids, src in zip(rods, sources)])

    # Mass: mu*l per segment, half on each of its two particles.
    seg_m = rho * np.pi * seg_r ** 2 * l
    mass = np.zeros(P)
    np.add.at(mass, seg[:, 0], 0.5 * seg_m)
    np.add.at(mass, seg[:, 1], 0.5 * seg_m)

    # Joints: consecutive segments of a rod, and at shared particles the
    # incoming segment with every outgoing one.
    joints = []
    incoming = {}
    for segs, ids in zip(rod_segs, rods):
        joints.extend(zip(segs[:-1], segs[1:]))
        incoming.setdefault(ids[-1], []).append(segs[-1])
    for segs, ids in zip(rod_segs, rods):
        for j in incoming.get(ids[0], []):
            if j != segs[0]:
                joints.append((j, segs[0]))
    joints = np.array(joints, dtype=np.intp).reshape(-1, 2)

    # Frames: parallel transport along each rod. A child rod starts with the
    # transported frame of its incoming segment.
    S = seg.shape[0]
    q = np.zeros((S, 4))
    done = np.zeros(S, dtype=bool)
    parent_of_first = {k: j for j, k in joints
                       if any(k == segs[0] for segs in rod_segs)}
    e3 = np.array([[0.0, 0.0, 1.0]])
    pending = list(range(len(rods)))
    guard = 0
    while pending and guard < 4 * len(rods) + 4:
        guard += 1
        r = pending.pop(0)
        segs = rod_segs[r]
        parent = parent_of_first.get(segs[0])
        if parent is not None and not done[parent]:
            pending.append(r)
            continue
        if parent is None:
            q[segs[0]] = quat.from_two_vectors(e3, t[[segs[0]]])[0]
        else:
            step = quat.from_two_vectors(t[[parent]], t[[segs[0]]])
            q[segs[0]] = quat.mul(step, q[[parent]])[0]
        done[segs[0]] = True
        for a, b in zip(segs[:-1], segs[1:]):
            step = quat.from_two_vectors(t[[a]], t[[b]])
            q[b] = quat.normalize(quat.mul(step, q[[a]]))[0]
            done[b] = True

    sysm.x = x.copy()
    sysm.x_rest = x.copy()
    sysm.radius = radius
    sysm.mass = mass
    sysm.w = 1.0 / mass
    sysm.seg = seg
    sysm.l = l
    sysm.q = q.copy()
    sysm.q_rest = q.copy()
    # Balanced: 4*wq*l^2 = wa + wb. Affects convergence only, not the
    # equilibrium.
    sysm.wq = (sysm.w[seg[:, 0]] + sysm.w[seg[:, 1]]) / (4.0 * l * l)
    sysm.rods = [np.array(ids, dtype=np.intp) for ids in rods]
    sysm.rod_segs = [np.array(s, dtype=np.intp) for s in rod_segs]
    sysm.rod_source = [int(i) for i in sources]
    assert len(sysm.rod_source) == len(sysm.rods)

    if joints.shape[0]:
        j, k = joints[:, 0], joints[:, 1]
        lbar = 0.5 * (l[j] + l[k])
        omega0 = quat.mul(quat.conj(q[j]), q[k])[:, 1:] * float(rest_shape)
        rj = np.minimum(seg_r[j], seg_r[k])   # the thinner side gives way
        fj = np.where(seg_r[j] <= seg_r[k], seg_f[j], seg_f[k])
        I = 0.25 * np.pi * rj ** 4
        EI = E * I * stiffness * fj
        GJ = E / (2.0 * (1.0 + nu)) * 2.0 * I * stiffness * fj
        # U = 1/2 C^T A^-1 C with A^-1 = (4/lbar) diag(EI, EI, GJ)
        alpha = np.empty((joints.shape[0], 3))
        alpha[:, 0] = alpha[:, 1] = lbar / (4.0 * np.maximum(EI, 1e-30))
        alpha[:, 2] = lbar / (4.0 * np.maximum(GJ, 1e-30))
        sysm.joint, sysm.lbar, sysm.omega0, sysm.alpha = joints, lbar, omega0, alpha
    else:
        sysm.joint = joints
        sysm.lbar = np.zeros(0)
        sysm.omega0 = np.zeros((0, 3))
        sysm.alpha = np.zeros((0, 3))

    return sysm


def resample_polyline(points, target_len, min_segments=8, max_segments=400):
    """Resample a polyline evenly by arc length. In Modo SetLenFraction does
    this on the real curve; this one is for tests."""
    points = np.asarray(points, dtype=float)
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    n = int(np.clip(round(s[-1] / target_len), min_segments, max_segments))
    u = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(u, s, points[:, c]) for c in range(3)], axis=1)


def break_symmetry(polylines, radii, amount=0.1, flat=1e-3):
    """Bulge exactly planar drawings slightly out of their plane.

    If a curve lies exactly in a plane (CAD, snapping), there are two equally
    good sides to evade to. The quasi-static solver then stays on the
    symmetric branch until rounding tips it over, and the cable snaps across
    in ONE sample. A real cable is never exactly planar, so every planar curve
    gets a fixed bulge amount * r * sin(pi s / L) perpendicular to its plane
    -- zero at the ends, so junctions and pins stay where they are. 0.1 r was
    enough in tests, 0.03 r was not.

    Deterministic: the side is the one where the largest component of the
    plane normal is positive. Returns (polylines, number bulged)."""
    out, bent = [], 0
    for pts, r in zip(polylines, radii):
        pts = np.asarray(pts, dtype=float)
        if len(pts) < 3:
            out.append(pts)
            continue
        c = pts - pts.mean(axis=0)
        _u, sv, vt = np.linalg.svd(c, full_matrices=False)
        if sv[0] <= 0.0 or sv[-1] > flat * sv[0]:
            out.append(pts)                        # not planar: leave alone
            continue
        normal = vt[-1] / np.linalg.norm(vt[-1])
        if normal[int(np.argmax(np.abs(normal)))] < 0.0:
            normal = -normal
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        if s[-1] <= 0.0:
            out.append(pts)
            continue
        rr = float(np.max(r)) if np.ndim(r) else float(r)
        out.append(pts + (amount * rr * np.sin(np.pi * s / s[-1]))[:, None] * normal[None, :])
        bent += 1
    return out, bent
