# -*- coding: utf-8 -*-
"""Ring positions per path. No lx.

Fixed mode: the ring count depends only on the input point count and the
channels, never on positions: (input points - 1) * Subdivide + 1.
"""

import numpy as np

ALPHA = 0.5                 # centripetal (Yuksel, Schaefer, Keyser)


def refine(points, sub, attrs=()):
    """Centripetal Catmull-Rom through all points, `sub` pieces per segment
    (Barry-Goldman pyramid). Of the parametrizations from uniform to chordal
    only the centripetal one forms neither cusps nor loops within a segment.
    The curve passes through every input point.

    attrs: further arrays per point (radius, normals), carried linearly in
    the segment parameter. Returns (points, [attrs...])."""
    P = np.asarray(points, dtype=float)
    n = len(P)
    sub = int(sub)
    if sub <= 1 or n < 2:
        return P.copy(), [np.asarray(a, dtype=float).copy() for a in attrs]
    ext = np.concatenate([[2.0 * P[0] - P[1]], P, [2.0 * P[-1] - P[-2]]])
    u = np.arange(sub) / float(sub)
    out = np.empty(((n - 1) * sub + 1, 3))
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        d01 = max(np.linalg.norm(p1 - p0) ** ALPHA, 1e-12)
        d12 = max(np.linalg.norm(p2 - p1) ** ALPHA, 1e-12)
        d23 = max(np.linalg.norm(p3 - p2) ** ALPHA, 1e-12)
        t0, t1 = 0.0, d01
        t2, t3 = t1 + d12, t1 + d12 + d23
        tt = (t1 + (t2 - t1) * u)[:, None]
        a1 = (t1 - tt) / (t1 - t0) * p0 + (tt - t0) / (t1 - t0) * p1
        a2 = (t2 - tt) / (t2 - t1) * p1 + (tt - t1) / (t2 - t1) * p2
        a3 = (t3 - tt) / (t3 - t2) * p2 + (tt - t2) / (t3 - t2) * p3
        b1 = (t2 - tt) / (t2 - t0) * a1 + (tt - t0) / (t2 - t0) * a2
        b2 = (t3 - tt) / (t3 - t1) * a2 + (tt - t1) / (t3 - t1) * a3
        out[i * sub:(i + 1) * sub] = (t2 - tt) / (t2 - t1) * b1 + (tt - t1) / (t2 - t1) * b2
    out[-1] = P[-1]
    fine = []
    for a in attrs:
        a = np.asarray(a, dtype=float)
        shape = a.shape[1:]
        lo = np.repeat(a[:-1], sub, axis=0)
        hi = np.repeat(a[1:], sub, axis=0)
        w = np.tile(u, n - 1).reshape((-1,) + (1,) * len(shape))
        fine.append(np.concatenate([lo * (1.0 - w) + hi * w, a[-1:]], axis=0))
    return out, fine


def separate_duplicates(x, radius):
    """Fixed mode: do not drop duplicate points (the point count would not
    stay fixed) but offset them along the last direction.

    The offset is 1 % of the radius, at least 2 um: smaller, the ring
    degenerates in the viewport's float32, Modo discards the polygon and the
    points stay loose -- which can freeze the playblast.
    Returns (x, number_offset)."""
    x = np.array(x, dtype=float)
    radius = np.broadcast_to(np.asarray(radius, dtype=float), (len(x),))
    moved = 0
    for i in range(1, len(x)):
        eps = max(0.01 * float(radius[i]), 2e-6)
        d = x[i] - x[i - 1]
        if float(np.dot(d, d)) >= eps * eps:
            continue
        direction = None
        for j in range(i - 1, 0, -1):                       # last real direction
            dj = x[j] - x[j - 1]
            if np.dot(dj, dj) > 0.0:
                direction = dj / np.linalg.norm(dj)
                break
        if direction is None:
            for j in range(i + 1, len(x)):                  # otherwise the next one
                dj = x[j] - x[i - 1]
                if np.dot(dj, dj) > 0.0:
                    direction = dj / np.linalg.norm(dj)
                    break
        if direction is None:
            direction = np.array([1.0, 0.0, 0.0])
        x[i] = x[i - 1] + eps * direction
        moved += 1
    return x, moved


def radius_factor(kind, sides):
    """Factor on the ring radius so the tube hits the target radius.

    faces: area preserving, r' = r sqrt(2 pi / (n sin(2 pi / n))).
    psub:  Catmull-Clark limit surface of a straight, regular cylinder: the
           limit position (16 P + 4 edge neighbours + diagonal neighbours) / 36
           gives radially r (2 + cos(2 pi / n)) / 3, so r' = 3 r / (2 + cos).
    subd:  its own scheme; the Catmull-Clark value is used as approximation."""
    n = int(sides)
    a = 2.0 * np.pi / n
    if kind == "faces":
        return float(np.sqrt(a / np.sin(a)))
    return float(3.0 / (2.0 + np.cos(a)))
