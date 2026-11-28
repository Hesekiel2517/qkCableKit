# -*- coding: utf-8 -*-
"""Growth during playback.

The cache keeps a fixed topology and is never re-simulated; an animatable
`Growth` channel on the sim op trims the played polylines by arc length. The
tree logic needs no curve_tree here: rods share exact particles at junctions
(graph.split_at_junctions), so the tree is already in the cache.

Timing like Cable Grow's "Arc Length": a front travels outward from the root
at constant speed; a branch starts when the front reaches its junction. The
root of each connected component is, deterministically, the free end with
the smallest particle index. No lx, no randomness: same cache -> same growth.
"""

import numpy as np


def _polyline_length(pts):
    return float(np.linalg.norm(np.diff(np.asarray(pts, dtype=float), axis=0),
                                axis=1).sum())


def plan(rods, x0):
    """Growth plan from the cache rods and a reference pose (sample 0).

    rods: list of particle index arrays; x0: (P, 3). Returns a dict:
    'forward' (per rod: does it grow in stored direction?), 'offset' (arc
    length root -> rod start), 'length', 'total'. The cable is practically
    inextensible, so ONE pose is enough for the lengths.
    """
    R = len(rods)
    lengths = [_polyline_length(x0[np.asarray(ids)]) for ids in rods]
    ends = [(int(ids[0]), int(ids[-1])) for ids in rods]
    degree = {}
    for a, b in ends:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    incident = {}
    for r, (a, b) in enumerate(ends):
        incident.setdefault(a, []).append(r)
        incident.setdefault(b, []).append(r)

    forward = [True] * R
    offset = [0.0] * R
    seen = [False] * R
    for r0 in range(R):
        if seen[r0]:
            continue
        # Collect the rod's component (via shared end particles).
        comp, stack, comp_seen = [], [r0], {r0}
        while stack:
            r = stack.pop()
            comp.append(r)
            for node in ends[r]:
                for nb in incident[node]:
                    if nb not in comp_seen:
                        comp_seen.add(nb)
                        stack.append(nb)
        # Root: free end (degree 1) with the smallest particle index;
        # a pure loop without a free end: the smallest end particle.
        nodes = sorted({n for r in comp for n in ends[r]})
        free = [n for n in nodes if degree[n] == 1]
        root = min(free) if free else min(nodes)
        # BFS: every rod gets its direction and arc offset from the root.
        dist = {root: 0.0}
        queue = [root]
        placed = set()
        while queue:
            node = queue.pop(0)
            for r in incident[node]:
                if r in placed:
                    continue
                placed.add(r)
                seen[r] = True
                a, b = ends[r]
                forward[r] = (node == a)
                offset[r] = dist[node]
                other = b if node == a else a
                far = dist[node] + lengths[r]
                if other not in dist or far < dist[other]:
                    dist[other] = far
                    queue.append(other)
        for r in comp:            # rods the BFS did not reach (theoretical)
            if not seen[r]:
                seen[r] = True
                offset[r] = 0.0
    total = max((offset[r] + lengths[r] for r in range(R)), default=1.0)
    return {"forward": forward, "offset": offset, "length": lengths,
            "total": max(total, 1e-12)}


def windows(pl, g, min_tip=0.0):
    """Visible fraction window (f0, f1) per rod at growth g in 0..1, in the
    rod's stored point order. (0, 0) = not visible yet.
    min_tip (metres): no visible rod gets shorter than this -- behind Cable
    Geometry the sheath keeps its junction that way, and the strands sit on
    the wires instead of on the remaining sheath."""
    g = min(max(float(g), 0.0), 1.0)
    d = g * pl["total"]
    floor = max(float(min_tip), 0.0)
    out = []
    for r in range(len(pl["length"])):
        L = max(pl["length"][r], 1e-12)
        v = min(max(d - pl["offset"][r], 0.0), L) / L
        if floor > 0.0:
            v = max(v, min(floor, L) / L)
        if pl["forward"][r]:
            out.append((0.0, v))
        else:
            out.append((1.0 - v, 1.0))
    return out


def trim(points, window, *row_lists):
    """Trim a polyline to the arc length window (f0, f1).

    points (n, 3); row_lists: any number of per-point value lists of equal
    length ((n,) or (n, d)) that are trimmed along and interpolated linearly
    at the cut. Returns (points', rows'...) or None if the window is empty or
    shorter than 2 um -- the viewport would discard such a polygon as
    degenerate (which can freeze the playblast).
    """
    pts = np.asarray(points, dtype=float)
    f0, f1 = float(window[0]), float(window[1])
    if len(pts) < 2 or f1 - f0 <= 1e-9:
        return None
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(arc[-1])
    if L <= 0.0 or (f1 - f0) * L < 2e-6:
        return None
    if f0 <= 1e-9 and f1 >= 1.0 - 1e-9:
        return (pts,) + tuple(np.asarray(rows) for rows in row_lists)
    a, b = f0 * L, f1 * L

    def cut(d):
        i = int(np.searchsorted(arc, d, side="right")) - 1
        i = min(max(i, 0), len(pts) - 2)
        u = 0.0 if seg[i] <= 0.0 else (d - arc[i]) / seg[i]
        return i, min(max(u, 0.0), 1.0)

    ia, ua = cut(a)
    ib, ub = cut(b)
    inner = list(range(ia + 1, ib + 1))          # points strictly inside the window

    def build(vals):
        v = np.asarray(vals, dtype=float)
        head = v[ia] + ua * (v[ia + 1] - v[ia])
        tail = v[ib] + ub * (v[ib + 1] - v[ib])
        return np.concatenate([[head], v[inner], [tail]], axis=0)

    out_pts = build(pts)
    if _polyline_length(out_pts) < 2e-6 or len(out_pts) < 2:
        return None
    return (out_pts,) + tuple(build(rows) for rows in row_lists)
