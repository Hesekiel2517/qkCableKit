# -*- coding: utf-8 -*-
"""Prepare the input for the geometry core. No lx: the op reads the raw
data, everything else happens here and is testable.
"""

import numpy as np

MODE_MM = 0                  # map value in millimetres (kit convention: 150 % = 1.5 mm)
MODE_FACTOR = 1              # map value times the Radius channel (other maps, 0 to 1)


def radii(raw, has, mode, channel_radius):
    """Radius per point in metres. Points without a map value (or with a
    value <= 0) take the Radius channel."""
    raw = np.asarray(raw, dtype=float).reshape(-1)
    has = np.asarray(has, dtype=bool).reshape(-1)
    r = np.full(len(raw), float(channel_radius))
    if mode == MODE_FACTOR:
        ok = has & (raw > 0.0)
        r[ok] = raw[ok] * float(channel_radius)
    else:
        ok = has & (raw > 0.0)
        r[ok] = raw[ok] / 1000.0
    return r


def auto_subdivide(points, max_turn_deg=12.0, cap=8):
    """Subdivision factor so that no ring of the tube turns more than
    max_turn_deg: the largest tangent turn between two segments of the
    path, divided by the guideline, rounded up, 1..cap. Catmull-Rom
    subdivision by k cuts the turn per segment to about 1/k."""
    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return 1
    d = np.diff(p, axis=0)
    n = np.linalg.norm(d, axis=1)
    keep = n > 1e-12
    d = d[keep] / n[keep, None]
    if len(d) < 2:
        return 1
    c = np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1.0, 1.0)
    turn = float(np.degrees(np.arccos(c)).max())
    return int(min(max(int(np.ceil(turn / float(max_turn_deg) - 1e-9)), 1), int(cap)))


def _closest_on_polyline(point, pts):
    """(distance, arc position from the start, arc length) of the closest
    point on the polyline pts."""
    a, b = pts[:-1], pts[1:]
    ab = b - a
    ll = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", point - a, ab) / np.maximum(ll, 1e-300), 0.0, 1.0)
    q = a + t[:, None] * ab
    dist = np.linalg.norm(q - point, axis=1)
    k = int(np.argmin(dist))
    seg = np.sqrt(ll)
    before = float(seg[:k].sum())
    return float(dist[k]), before + float(t[k] * seg[k]), float(seg.sum())


def assign_wire_radius(paths, wire_radius):
    """A sheath with wires WITHOUT a radius map: paths that branch off
    another path get wire_radius, so the topology sees thinner wires.

    Junctions are found like topology.plan (ends within 1/4 of the thinner
    radius). At a junction of three or more ends, the sheath is the one
    path ENDING there while all others START there (the drawing order the
    guide asks for: wires start at the end of the sheath), or the reverse;
    otherwise the longest. Two ends meeting is a continuation, not a
    branch. An end lying on the INSIDE of another path is always a branch.
    Changes paths in place; returns the indices that became wires."""
    n = len(paths)
    wr = float(wire_radius)
    if n < 2 or wr <= 0.0:
        return []
    pts = [np.asarray(p["points"], dtype=float) for p in paths]
    rad = [float(np.median(np.broadcast_to(np.asarray(p["radius"], dtype=float),
                                           (len(q),))))
           for p, q in zip(paths, pts)]
    length = [float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()) for q in pts]

    def tol(i, j):
        return max(1e-6, 0.25 * min(rad[i], rad[j]))

    ends = [(i, k) for i in range(n) for k in (0, 1) if len(pts[i]) >= 2]
    where = {(i, k): pts[i][0 if k == 0 else -1] for i, k in ends}
    parent = {e: e for e in ends}

    def find(e):
        while parent[e] != e:
            parent[e] = parent[parent[e]]
            e = parent[e]
        return e
    for x in range(len(ends)):
        for y in range(x + 1, len(ends)):
            (i, ki), (j, kj) = ends[x], ends[y]
            if i != j and np.linalg.norm(where[ends[x]] - where[ends[y]]) <= tol(i, j):
                parent[find(ends[x])] = find(ends[y])
    groups = {}
    for e in ends:
        groups.setdefault(find(e), []).append(e)
    wires = set()
    for members in groups.values():
        at = sorted(set(i for i, _k in members))
        if len(at) < 3:
            continue
        firsts = [i for i, k in members if k == 0]
        lasts = [i for i, k in members if k == 1]
        if len(lasts) == 1 and len(firsts) == len(at) - 1:
            sheath = lasts[0]
        elif len(firsts) == 1 and len(lasts) == len(at) - 1:
            sheath = firsts[0]
        else:
            sheath = max(at, key=lambda i: length[i])
        wires.update(i for i in at if i != sheath)
    for i in range(n):
        if len(pts[i]) < 2:
            continue
        for e in (pts[i][0], pts[i][-1]):
            for j in range(n):
                if j == i or len(pts[j]) < 2:
                    continue
                d, s, total = _closest_on_polyline(e, pts[j])
                t = tol(i, j)
                if d <= t and t < s < total - t:
                    wires.add(i)
    for i in sorted(wires):
        paths[i]["radius"] = np.full(len(pts[i]), wr)
    return sorted(wires)


def pin_ends(samples, first, last, span):
    """A sampled spline ends EXACTLY on its end control points.

    B-splines stop short of their end control points (about a sixth of a
    control span) -- but junctions (sheath and wires), leads and connectors
    are snapped to exactly those vertices. The offset is blended out over
    the first and last control span (span = samples per control span) with
    a smoothstep, which leaves the end tangent's direction untouched.
    Curves through their ends (Curve, Bezier) come back unchanged."""
    pts = np.array(samples, dtype=float)
    n = len(pts)
    if n < 2:
        return pts
    k = min(max(int(span), 1), n - 1)
    idx = np.arange(n, dtype=float)
    for end, target in ((0, first), (n - 1, last)):
        d = np.asarray(target, dtype=float) - pts[end]
        if not np.all(np.isfinite(d)) or float(np.linalg.norm(d)) < 1e-12:
            continue
        dist = idx if end == 0 else (n - 1) - idx
        t = np.clip(dist / k, 0.0, 1.0)
        pts += (1.0 - t * t * (3.0 - 2.0 * t))[:, None] * d[None, :]
    return pts


def chord_interp(ctrl, values, n):
    """Transfer values at the control points onto n even samples of a spline,
    along the chord length (like scene_reader.curve_extras)."""
    ctrl = np.asarray(ctrl, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(ctrl) < 2:
        return np.repeat(values[:1], n, axis=0)
    chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1))])
    if chord[-1] <= 0.0:
        return np.repeat(values[:1], n, axis=0)
    sigma = chord / chord[-1]
    u = np.linspace(0.0, 1.0, n)
    if values.ndim == 1:
        return np.interp(u, sigma, values)
    return np.stack([np.interp(u, sigma, values[:, c]) for c in range(values.shape[1])], 1)


def junction_radius(paths, tol=1e-6):
    """Behind Cable Sim the junction point of a wire carries the sheath radius
    (graph.build: the larger one wins at a shared particle). If a path end
    lies on a point of ANOTHER path, the radius of the neighbouring point in
    its own path applies there -- otherwise every wire would start with a
    funnel. Changes the radii in place; returns the number of ends."""
    if len(paths) < 2:
        return 0
    all_pts = [np.asarray(p["points"], dtype=float) for p in paths]
    owner = np.concatenate([np.full(len(a), k) for k, a in enumerate(all_pts)])
    stack = np.concatenate(all_pts, axis=0)
    fixed = 0
    for k, p in enumerate(paths):
        pts = all_pts[k]
        if len(pts) < 2:
            continue
        rad = np.array(np.broadcast_to(np.asarray(p["radius"], dtype=float), (len(pts),)))
        for end, nb in ((0, 1), (len(pts) - 1, len(pts) - 2)):
            d = np.linalg.norm(stack - pts[end], axis=1)
            if np.any((d <= tol) & (owner != k)):
                rad[end] = rad[nb]
                fixed += 1
        p["radius"] = rad
    return fixed


def condition(paths, min_arc_diameters=0.75):
    """Catch degenerate paths BEFORE frames and tubes are built.

    Cable Grow deliberately outputs a piece that has not grown yet as a
    sliver -- the full point count squeezed onto 1e-4 of its length, so the
    polygon count of curves stays constant. As a tube that would become a
    clump of ~24 rings within 20 um, and because the squeezed end points lie
    on points of the neighbouring path, junction_radius would apply only
    sometimes and the thickness would flicker. Therefore, in place:

    1. Merge consecutive points lying on top of each other (distance below
       2 um or below 2 % of the smaller point radius; first and last point
       stay exact, the last one wins against its predecessor).
    2. Drop paths whose arc length is shorter than min_arc_diameters
       diameters -- too short for even one clean ring.

    Returns (paths_ok, dropped, merged); radius/normals are trimmed along,
    and so are 'vertices' lists if present.
    """
    kept, dropped, merged = [], 0, 0
    for p in paths:
        pts = np.asarray(p["points"], dtype=float)
        n = len(pts)
        rad = np.array(np.broadcast_to(np.asarray(p["radius"], dtype=float), (n,)))
        if n >= 2:
            keep = [0]
            for i in range(1, n):
                d = float(np.linalg.norm(pts[i] - pts[keep[-1]]))
                eps = max(2e-6, 0.02 * float(min(rad[i], rad[keep[-1]])))
                if d < eps:
                    continue
                keep.append(i)
            # The end point sits in the clamp: keep it exactly. If the last
            # kept point is too close, that one gives way, not the end.
            if keep[-1] != n - 1:
                d = float(np.linalg.norm(pts[n - 1] - pts[keep[-1]]))
                eps = max(2e-6, 0.02 * float(min(rad[n - 1], rad[keep[-1]])))
                if d < eps and len(keep) > 1:
                    keep[-1] = n - 1
                else:
                    keep.append(n - 1)
            if len(keep) != n:
                merged += n - len(keep)
                idx = np.asarray(keep)
                pts, rad = pts[idx], rad[idx]
                p["points"], p["radius"] = pts, rad
                if p.get("normals") is not None:
                    p["normals"] = np.asarray(p["normals"], dtype=float)[idx]
                if p.get("vertices") is not None:
                    p["vertices"] = [p["vertices"][i] for i in keep]
        arc = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
        if len(pts) < 2 or arc < min_arc_diameters * 2.0 * float(rad.mean()):
            dropped += 1
            continue
        p["radius"] = rad
        kept.append(p)
    return kept, dropped, merged
