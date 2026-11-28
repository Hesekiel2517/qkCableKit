# -*- coding: utf-8 -*-
"""Frames along a path. No lx.

Rotation minimizing frame by double reflection after Wang, Juettler, Zheng,
Liu: Computation of Rotation Minimizing Frames, ACM TOG 27(1), 2008,
table I. Global error O(h^4), no threshold for almost straight pieces, the
same frames whether computed forward or backward.

Convention: points x (n, 3), unit tangents t (n, 3), normals r (n, 3) with
r . t = 0. The binormal is t x r.
"""

import numpy as np

UP_MIN_ANGLE = 5.0          # degrees: closer to the tangent, Up is useless


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-300)


def is_uniform(x, tol=0.01):
    """Even point spacing (the normal case behind Cable Sim)."""
    h = np.linalg.norm(np.diff(x, axis=0), axis=1)
    return len(h) > 0 and h.min() > 0.0 and h.max() <= (1.0 + tol) * h.min()


def tangents(x):
    """Unit tangents per point.

    Even spacing and at least five points: five-point formula inside (paper:
    t_i = x_{i-2} - 8 x_{i-1} + 8 x_{i+1} - x_{i+2}), at the ends the
    one-sided five-point differences of the same order (standard
    coefficients -25, 48, -36, 16, -3 and -3, -10, 18, -6, 1). Otherwise the
    central difference weighted by segment lengths."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return np.tile([[0.0, 0.0, 1.0]], (n, 1))
    if n >= 5 and is_uniform(x):
        t = np.empty_like(x)
        t[2:-2] = x[:-4] - 8.0 * x[1:-3] + 8.0 * x[3:-1] - x[4:]
        t[0] = -25.0 * x[0] + 48.0 * x[1] - 36.0 * x[2] + 16.0 * x[3] - 3.0 * x[4]
        t[1] = -3.0 * x[0] - 10.0 * x[1] + 18.0 * x[2] - 6.0 * x[3] + x[4]
        t[-1] = 25.0 * x[-1] - 48.0 * x[-2] + 36.0 * x[-3] - 16.0 * x[-4] + 3.0 * x[-5]
        t[-2] = 3.0 * x[-1] + 10.0 * x[-2] - 18.0 * x[-3] + 6.0 * x[-4] - x[-5]
        return _unit(t)
    d = np.diff(x, axis=0)
    h = np.linalg.norm(d, axis=1)
    u = d / np.maximum(h, 1e-300)[:, None]
    t = np.empty_like(x)
    t[0], t[-1] = u[0], u[-1]
    if n > 2:
        hp, hn = h[:-1, None], h[1:, None]
        t[1:-1] = (hn * u[:-1] + hp * u[1:]) / np.maximum(hp + hn, 1e-300)
    return _unit(t)


def start_normal(t0, up):
    """Start normal from the up vector, projected into the normal plane of t0.
    If Up is closer than 5 degrees to t0, the world axis with the smallest
    component in t0 is used. Returns (r0, fallback) -- fallback=True means the
    frame may jump over time here (for the log)."""
    t0 = _unit(t0)
    up = np.asarray(up, dtype=float)
    fallback = False
    if np.linalg.norm(up) < 1e-12:
        fallback = True
    else:
        cos = abs(float(np.dot(_unit(up), t0)))
        fallback = cos > np.cos(np.radians(UP_MIN_ANGLE))
    if fallback:
        up = np.zeros(3)
        up[int(np.argmin(np.abs(t0)))] = 1.0
    r = up - np.dot(up, t0) * t0
    return _unit(r), fallback


def double_reflection(x, t, r0):
    """Normals r_i along x by double reflection (table I of the paper).

        v1 = x_{i+1} - x_i,  c1 = v1.v1
        rL = r_i - (2/c1)(v1.r_i) v1,   tL = t_i - (2/c1)(v1.t_i) v1
        v2 = t_{i+1} - tL,   c2 = v2.v2
        r_{i+1} = rL - (2/c2)(v2.rL) v2

    c1 = 0 (duplicate point): keep the normal. c2 = 0: rL applies."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(x)
    r = np.empty((n, 3))
    r[0] = _unit(np.asarray(r0, dtype=float) - np.dot(r0, t[0]) * t[0])
    for i in range(n - 1):
        v1 = x[i + 1] - x[i]
        c1 = float(np.dot(v1, v1))
        if c1 < 1e-300:
            ri = r[i] - np.dot(r[i], t[i + 1]) * t[i + 1]
            r[i + 1] = _unit(ri)
            continue
        rl = r[i] - (2.0 / c1) * np.dot(v1, r[i]) * v1
        tl = t[i] - (2.0 / c1) * np.dot(v1, t[i]) * v1
        v2 = t[i + 1] - tl
        c2 = float(np.dot(v2, v2))
        ri = rl if c2 < 1e-300 else rl - (2.0 / c2) * np.dot(v2, rl) * v2
        # against rounding: exactly into the normal plane, normalized
        ri = ri - np.dot(ri, t[i + 1]) * t[i + 1]
        r[i + 1] = _unit(ri)
    return r


def orthonormalize(r, t):
    """Orthogonalize given normals (e.g. cable_normal from the sim) against
    the tangents. Returns (r, degenerate): degenerate marks entries that were
    zero or parallel to the tangent; path_frames fills them by double
    reflection from the neighbour."""
    r = np.asarray(r, dtype=float) - np.einsum("ij,ij->i", r, t)[:, None] * t
    ln = np.linalg.norm(r, axis=1)
    bad = ln < 1e-6
    r = r / np.maximum(ln, 1e-300)[:, None]
    return r, bad


def arc_length(x):
    d = np.linalg.norm(np.diff(x, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def rotate_about(r, t, angle):
    """Rotate r about the axis t (Rodrigues; r perpendicular to t)."""
    angle = np.asarray(angle, dtype=float)[:, None]
    return np.cos(angle) * r + np.sin(angle) * np.cross(t, r)


def apply_twist(r, t, x, deg_per_m):
    """Additional twist in degrees per metre, as an angle against the frame
    (like the material frame in Discrete Elastic Rods)."""
    if not deg_per_m:
        return r
    return rotate_about(r, t, np.radians(deg_per_m) * arc_length(x))


def path_frames(x, up=(0.0, 1.0, 0.0), given=None, twist=0.0, r0=None):
    """Tangents and normals for a path.

    given: normals per point (cable_normal) or None. With given NO RMF is
    computed -- that is the sim's real material frame; degenerate single
    values are filled by double reflection from the predecessor.
    r0: start normal instead of the up vector (parent frame: a wire inherits
    it from the sheath).
    Returns (t, r, info) with info = {'source': 'sim'|'up', 'fallback': bool}."""
    x = np.asarray(x, dtype=float)
    t = tangents(x)
    info = {"source": "up", "fallback": False}
    if given is not None:
        r, bad = orthonormalize(given, t)
        if not bad.all():
            info["source"] = "sim"
            if bad.any():
                first = int(np.argmax(~bad))
                for i in range(first - 1, -1, -1):          # backwards before the first good one
                    r[i] = double_reflection(x[i:i + 2][::-1], t[i:i + 2][::-1], r[i + 1])[1]
                for i in range(first + 1, len(x)):
                    if bad[i]:
                        r[i] = double_reflection(x[i - 1:i + 1], t[i - 1:i + 1], r[i - 1])[1]
            return t, apply_twist(r, t, x, twist), info
    start = None
    if r0 is not None:
        r0 = np.asarray(r0, dtype=float)
        cand = r0 - np.dot(r0, t[0]) * t[0]
        if np.linalg.norm(cand) > 1e-6:
            start = _unit(cand)
            info["source"] = "parent"
    if start is None:
        start, fallback = start_normal(t[0], up)
        info["fallback"] = fallback
    r = double_reflection(x, t, start)
    return t, apply_twist(r, t, x, twist), info
