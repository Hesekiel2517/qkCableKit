# -*- coding: utf-8 -*-
"""Junctions and roles. No lx.

Input: refined paths (points, radius, optional normals) in input order.
Output: tube plans in a fixed order, plus a report for Check Geometry.

At every junction (path ends that coincide):
    one thick path ends, thinner ones start -> sheath end with wires (mouth)
    two equally thick, optionally thinner    -> the same sheath, split by the
                                                sim: weld; thinner ones are
                                                side branches
    more than two equally thick              -> no build-up: one tube each,
                                                warning
A path end lying on the INSIDE of a thicker path is a side branch (drawn
curves; behind the sim the sheath is split there). "Equally thick": median
without junction points, less than 5 % difference (behind the sim the
junction point of a wire carries the sheath radius).

Fixed mode: roles depend only on radii and point identity (constant over
time behind the sim), the order only on input indices and slotOrder.
"""

import numpy as np

EQUAL = 0.05


def median_radius(r):
    r = np.asarray(r, dtype=float).reshape(-1)
    return float(np.median(r[1:-1] if len(r) > 2 else r))


def _tol(a, b):
    return max(1e-6, 0.25 * min(a, b))


class Plan(object):
    """One tube, as it will be built."""

    def __init__(self):
        self.sources = []        # input indices along the tube
        self.points = None
        self.radius = None
        self.normals = None      # cable_normal per point or None
        self.role = "plain"      # plain | jacket | core | branch
        self.ends = ["cap", "cap"]          # cap | mouth | insert
        self.insert = [None, None]          # per end: (sheath plan, junction position, rho, theta)
        self.cores = [[], []]               # per mouth: plan indices of the wires in slot order
        self.node = [None, None]            # junction position per end
        self.slot_start = [0.0, 0.0]        # start angle of the slots per mouth (degrees)
        self.hidden = [False, False]        # end is hidden inside a thicker path

    @property
    def index(self):
        return self.sources[0]

    def reverse(self):
        self.points = self.points[::-1].copy()
        self.radius = self.radius[::-1].copy()
        if self.normals is not None:
            self.normals = self.normals[::-1].copy()
        for name in ("ends", "insert", "cores", "node", "slot_start", "hidden"):
            v = getattr(self, name)
            setattr(self, name, [v[1], v[0]])
        self.sources = self.sources[::-1]


def parse_slot_order(text):
    """'3,1,2@15; 7,6' -> [([3, 1, 2], 15.0), ([7, 6], None)]."""
    groups = []
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        angle = None
        if "@" in part:
            part, a = part.split("@", 1)
            try:
                angle = float(a)
            except ValueError:
                angle = None
        ids = []
        for tok in part.split(","):
            tok = tok.strip()
            if tok.lstrip("-").isdigit():
                ids.append(int(tok))
        if ids:
            groups.append((ids, angle))
    return groups


def _segment_distance(p, pts):
    """Smallest distance from p to the segments of the polyline pts, plus the
    segment index and the parameter on that segment."""
    a, b = pts[:-1], pts[1:]
    ab = b - a
    ll = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)
    u = np.clip(np.einsum("ij,ij->i", p - a, ab) / ll, 0.0, 1.0)
    d = np.linalg.norm(a + u[:, None] * ab - p, axis=1)
    i = int(np.argmin(d))
    return float(d[i]), i, float(u[i])


def plan(paths, slot_order="", open_ends=False, structure=True):
    """Tube plans and report. paths: list of dicts with 'points' (n, 3),
    'radius' (n,), optional 'normals' (n, 3). Returns (plans, report, notes)."""
    n = len(paths)
    pts = [np.asarray(p["points"], dtype=float) for p in paths]
    rad = [np.array(np.broadcast_to(np.asarray(p["radius"], dtype=float), (len(q),)))
           for p, q in zip(paths, pts)]
    med = [median_radius(r) for r in rad]
    report, notes = [], []

    # -- Junctions: coinciding ends (union-find) ------------------------------
    ends = [(k, w) for k in range(n) for w in (0, 1)]
    pos = {(k, w): pts[k][0 if w == 0 else -1] for k, w in ends}
    parent = {e: e for e in ends}

    def find(e):
        while parent[e] != e:
            parent[e] = parent[parent[e]]
            e = parent[e]
        return e

    if structure:
        for i, ei in enumerate(ends):
            for ej in ends[i + 1:]:
                if ei[0] == ej[0] or len(pts[ei[0]]) < 2 or len(pts[ej[0]]) < 2:
                    continue
                if np.linalg.norm(pos[ei] - pos[ej]) <= _tol(med[ei[0]], med[ej[0]]):
                    parent[find(ei)] = find(ej)
    groups = {}
    for e in ends:
        groups.setdefault(find(e), []).append(e)
    nodes = [sorted(g) for g in groups.values() if len(g) >= 2]
    nodes.sort()

    spec = {}        # (k, w) -> ("mouth", node) | ("insert", node) | ("weld", (k2, w2)) | ("hidden", host)
    for node in nodes:
        ks = [k for k, _w in node]
        if len(set(ks)) < len(ks):
            notes.append("Path %d loops back on itself: no cable build-up at this junction" % ks[0])
            continue
        rmax = max(med[k] for k in ks)
        thick = [e for e in node if med[e[0]] >= (1.0 - EQUAL) * rmax]
        thin = [e for e in node if e not in thick]
        where = "(%.1f, %.1f, %.1f)" % tuple(float(c) for c in pos[node[0]] * 1e3)
        if len(thick) == 1:
            spec[thick[0]] = ("mouth", tuple(node))
            for e in thin:
                spec[e] = ("insert", tuple(node))
        elif len(thick) == 2:
            a, b = thick
            spec[a] = ("weld", b)
            spec[b] = ("weld", a)
            for e in thin:
                spec[e] = ("hidden", a[0])
        else:
            notes.append("Junction at %s mm: %d equally thick paths, no cable build-up "
                         "recognizable -- every path becomes its own tube (for a sheath "
                         "with wires set Wire Radius, or give the wires a smaller "
                         "radius in the cable_radius map)" % (where, len(thick)))

    # -- Side branches: an end on the inside of another path ------------------
    if structure:
        for e in ends:
            k, w = e
            if e in spec or len(pts[k]) < 2 or any(e in nd for nd in nodes):
                continue
            p = pos[e]
            for host in range(n):
                if host == k or len(pts[host]) < 3:
                    continue
                tol = _tol(med[k], med[host])
                if min(np.linalg.norm(p - pts[host][0]), np.linalg.norm(p - pts[host][-1])) <= tol:
                    continue
                d, _i, _u = _segment_distance(p, pts[host])
                if d <= tol:
                    if med[k] < (1.0 - EQUAL) * med[host]:
                        spec[e] = ("hidden", host)
                    else:
                        notes.append("Path %d ends on path %d but is not thinner: "
                                     "no branch" % (k, host))
                    break

    # -- Welding: chains of paths whose ends are "weld" -----------------------
    used = set()
    plans = []

    def chain_from(k, w_in):
        """Chain starting at path k, entered through its end w_in."""
        seq = []
        cur, enter = k, w_in
        while True:
            seq.append((cur, enter))
            used.add(cur)
            leave = (cur, 1 - enter)
            nxt = spec.get(leave)
            if not nxt or nxt[0] != "weld" or nxt[1][0] in used:
                break
            cur, enter = nxt[1]
        return seq

    order = list(range(n))
    for k in order:                      # chains with a free start first
        if k in used:
            continue
        for w in (0, 1):
            s = spec.get((k, w))
            if not (s and s[0] == "weld"):
                plans.append(chain_from(k, w))
                break
    for k in order:                      # rings without a free end
        if k not in used:
            notes.append("Path %d belongs to a closed ring of equally thick paths: "
                         "left open at one point" % k)
            plans.append(chain_from(k, 0))

    out = []
    for seq in plans:
        p = Plan()
        parts_p, parts_r, parts_n = [], [], []
        for i, (k, enter) in enumerate(seq):
            q, r = pts[k], rad[k]
            nn = paths[k].get("normals")
            if enter == 1:
                q, r = q[::-1], r[::-1]
                nn = None if nn is None else np.asarray(nn)[::-1]
            if i > 0:
                q, r = q[1:], r[1:]
                nn = None if nn is None else np.asarray(nn)[1:]
            parts_p.append(q)
            parts_r.append(r)
            parts_n.append(nn)
            p.sources.append(k)
        p.points = np.concatenate(parts_p, axis=0)
        p.radius = np.concatenate(parts_r, axis=0)
        p.normals = (None if any(x is None for x in parts_n)
                     else np.concatenate([np.asarray(x, dtype=float) for x in parts_n], axis=0))
        first, last = (seq[0][0], seq[0][1]), (seq[-1][0], 1 - seq[-1][1])
        for slot, e in ((0, first), (1, last)):
            s = spec.get(e)
            p.node[slot] = pos[e]
            if s is None or s[0] == "weld":
                p.ends[slot] = "cap"
            elif s[0] == "mouth":
                p.ends[slot] = "mouth"
            elif s[0] == "insert":
                p.ends[slot] = "insert"
            elif s[0] == "hidden":
                p.ends[slot] = "cap"
                p.hidden[slot] = True
                p.role = "branch"
        if len(seq) > 1:
            report.append("Paths %s welded into one tube" % "+".join(str(k) for k, _ in seq))
        out.append(p)

    # -- Roles and direction: trunk -> leaf -----------------------------------
    for p in out:
        if "mouth" in p.ends:
            p.role = "jacket"
        elif "insert" in p.ends:
            p.role = "core"
    for p in out:
        if p.role == "core" and p.ends[0] != "insert":
            p.reverse()                              # a wire starts at the sheath
        elif p.role == "jacket" and p.ends[0] == "mouth" and p.ends[1] == "cap":
            p.reverse()                              # a sheath starts at its free end
        if p.role == "jacket" and open_ends:
            p.ends = ["mouth" if e == "cap" else e for e in p.ends]
    out.sort(key=lambda p: p.index)

    # Behind Cable Sim the junction point of a wire (or branch) carries the
    # sheath radius. At every end inside a thicker path the radius of the
    # neighbouring point applies -- otherwise the wire would start with a
    # funnel sticking out of the sheath.
    for p in out:
        if len(p.radius) < 2:
            continue
        for slot in (0, 1):
            if p.ends[slot] == "insert" or p.hidden[slot]:
                i, nb = (0, 1) if slot == 0 else (-1, -2)
                p.radius = p.radius.copy()
                p.radius[i] = p.radius[nb]

    # -- Assign wires to mouths, slot order ------------------------------------
    orders = parse_slot_order(slot_order)
    for pi, p in enumerate(out):
        for slot in (0, 1):
            if p.ends[slot] != "mouth":
                continue
            found = []
            for ci, c in enumerate(out):
                for cs in (0, 1):
                    if c.ends[cs] == "insert" and np.linalg.norm(c.node[cs] - p.node[slot]) <= 1e-9:
                        found.append((ci, cs))
            if not found:
                continue                                  # open end without wires
            srcs = {out[ci].index: (ci, cs) for ci, cs in found}
            ranked = sorted(srcs)
            angle = None
            for ids, a in orders:            # the slotOrder group naming these wires
                if set(ids) & set(srcs):
                    ranked = [i for i in ids if i in srcs] + [i for i in sorted(srcs) if i not in ids]
                    angle = a
                    break
            p.cores[slot] = [srcs[i][0] for i in ranked]
            p.slot_start[slot] = 0.0 if angle is None else float(angle)
            for i in ranked:
                ci, cs = srcs[i]
                out[ci].insert[cs] = (pi, slot)
            report.append("Path %d: sheath, mouth at the %s with %d wire(s), slot order %s"
                          % (p.index, "start" if slot == 0 else "end", len(ranked),
                             ",".join(str(i) for i in ranked)))
    for p in out:
        if p.role == "branch":
            report.append("Path %d: side branch (starts hidden inside the sheath)" % p.index)
        elif p.role == "plain":
            report.append("Path %d: single tube" % p.index)
        elif p.role == "core":
            report.append("Path %d: wire" % p.index)
    return out, report, notes


def slots(radii_cores, r_inner, start_deg=0.0):
    """Packing slots for wires with radii radii_cores in a sheath with inner
    radius r_inner: a ring at rho = R_inner - r_max, angular share
    proportional to the radius; from seven wires on the first one sits in the
    centre; a single wire is centred. Returns (rho per wire, theta per wire in
    radians, fits: bool)."""
    r = np.asarray(radii_cores, dtype=float)
    k = len(r)
    rho = np.zeros(k)
    theta = np.zeros(k)
    if k == 0:
        return rho, theta, True
    if k == 1:
        return rho, theta, bool(r[0] <= r_inner)
    ring = list(range(1, k)) if k >= 7 else list(range(k))
    rr = r[ring]
    ring_rho = max(r_inner - rr.max(), 0.0)
    share = rr / rr.sum() * 2.0 * np.pi
    ang = np.radians(start_deg) + np.cumsum(share) - 0.5 * share
    rho[ring] = ring_rho
    theta[ring] = ang
    fits = bool(ring_rho >= 0.0 and rr.max() <= r_inner)
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        if len(ring) > 1:
            gap = abs(ang[j] - ang[i]) if j else 2.0 * np.pi - (ang[i] - ang[0])
            chord = 2.0 * ring_rho * np.sin(0.5 * min(gap, 2.0 * np.pi - gap))
            if chord < rr[i] + rr[j] - 1e-12:
                fits = False
    if k >= 7 and ring_rho < r[0] + rr.max() - 1e-12:
        fits = False
    return rho, theta, fits
