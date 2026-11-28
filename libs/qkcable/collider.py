# -*- coding: utf-8 -*-
"""Colliders. No lx import.

Instead of a distance grid per collider, the surface is sampled densely
(point spacing r/2) and sorted into a cell hash. The nearest surface point
yields distance AND normal in one go. Compared to a grid: no memory that
grows with volume (CAD housings are large, cables thin), no resolution
limit, and the build is fully vectorized -- there is no Python loop over
triangles. Unsigned: open, thin shells are fine.

Sampling error: with point spacing s and distance d to the surface at most
s^2/(8d); with s = r/2 and d = r that is r/32.
"""

import numpy as np


def _inv(M):
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M)

_OFFSETS = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1)
                     for k in (-1, 0, 1)], dtype=np.int64)
_BIAS = 1 << 20          # keeps cell indices positive
_MUL = 1 << 21


def sample_triangles(V, F, spacing, max_points=3000000):
    """Points on all triangles, spacing at most `spacing`.
    Returns (points, actual_spacing)."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.intp).reshape(-1, 3)
    if not len(F):
        return np.zeros((0, 3)), spacing
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    edge = np.maximum(np.maximum(np.linalg.norm(B - A, axis=1),
                                 np.linalg.norm(C - B, axis=1)),
                      np.linalg.norm(A - C, axis=1))
    while True:
        n = np.clip(np.ceil(edge / spacing), 1, 2000).astype(np.int64)
        total = int(((n + 1) * (n + 2) // 2).sum())
        if total <= max_points:
            break
        spacing *= 1.5
    out = []
    for level in np.unique(n):
        sel = np.flatnonzero(n == level)
        i, j = np.meshgrid(np.arange(level + 1), np.arange(level + 1), indexing="ij")
        keep = (i + j) <= level
        u = (i[keep] / float(level))[None, :, None]
        v = (j[keep] / float(level))[None, :, None]
        a, b, c = A[sel][:, None, :], B[sel][:, None, :], C[sel][:, None, :]
        out.append((a + (b - a) * u + (c - a) * v).reshape(-1, 3))
    pts = np.concatenate(out, axis=0)
    # Thin out: at most one point per cube of edge spacing/2. Keeps the point
    # count per hash cell bounded (shared edges, dense CAD meshes).
    q = np.floor(pts / (0.5 * spacing)).astype(np.int64)
    _, first = np.unique(q, axis=0, return_index=True)
    return pts[first], spacing


class PointCollider(object):
    """Rigid collider in its own local space."""

    def __init__(self, name, points, cell, spacing=None):
        self.name = name
        self.cell = float(cell)
        self.spacing = float(spacing) if spacing else float(cell) / 6.0
        pts = np.asarray(points, dtype=float)
        keys = self._key(np.floor(pts / self.cell).astype(np.int64))
        order = np.argsort(keys, kind="stable")
        self.points = pts[order]
        keys = keys[order]
        self.ukeys, self.start, self.count = np.unique(keys, return_index=True,
                                                       return_counts=True)
        self.kmax = int(min(self.count.max(), 256)) if len(pts) else 0

    @staticmethod
    def _key(c):
        c = c + _BIAS
        return (c[:, 0] * _MUL + c[:, 1]) * _MUL + c[:, 2]

    def _candidates(self, X):
        """Per neighbour cell: (rows, candidates (m,K,3), valid (m,K))."""
        base = np.floor(X / self.cell).astype(np.int64)
        ar = np.arange(self.kmax)
        for off in _OFFSETS:
            key = self._key(base + off)
            pos = np.searchsorted(self.ukeys, key)
            pos[pos >= len(self.ukeys)] = 0
            hit = np.flatnonzero(self.ukeys[pos] == key)
            if not len(hit):
                continue
            st, ct = self.start[pos[hit]], np.minimum(self.count[pos[hit]], self.kmax)
            idx = st[:, None] + ar[None, :]
            valid = ar[None, :] < ct[:, None]
            idx = np.where(valid, idx, st[:, None])
            yield hit, self.points[idx], valid

    def query(self, X):
        """Distance and direction to the surface per row of X (local space).
        Returns (d, direction); d = inf if nothing lies within one cell.

        The nearest sample alone is not enough: if it is not exactly below
        the particle, the direction tilts by up to 13 degrees, the cable is
        pushed sideways and the solver jitters at the millimetre level instead
        of converging. Hence two passes: first the smallest distance, then a
        weighted mean over all points that are barely farther away. Above a
        plane the result is exactly perpendicular, and the distance is the one
        along the normal.
        """
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        d_min = np.full(n, np.inf)
        direction = np.zeros((n, 3))
        if not self.kmax:
            return d_min, direction
        found = []
        for hit, cand, valid in self._candidates(X):
            diff = X[hit][:, None, :] - cand
            dist = np.sqrt(np.einsum("mkc,mkc->mk", diff, diff))
            dist[~valid] = np.inf
            d_min[hit] = np.minimum(d_min[hit], dist.min(axis=1))
            found.append((hit, diff, dist))
        if not found:
            return d_min, direction
        # Catchment: everything within two point spacings sideways.
        rho = np.sqrt(d_min ** 2 + (2.0 * self.spacing) ** 2)
        acc = np.zeros((n, 3))
        for hit, diff, dist in found:
            span = np.maximum(rho[hit] - d_min[hit], 1e-30)[:, None]
            w = np.clip(1.0 - (dist - d_min[hit][:, None]) / span, 0.0, None)
            w[~np.isfinite(dist)] = 0.0
            unit = diff / np.maximum(dist, 1e-30)[:, :, None]
            np.add.at(acc, hit, np.einsum("mk,mkc->mc", w, unit))
        norm = np.linalg.norm(acc, axis=1)
        ok = np.isfinite(d_min) & (norm > 1e-12)
        direction[ok] = acc[ok] / norm[ok, None]
        # Distance along the averaged direction, averaged over the same points.
        num = np.zeros(n)
        den = np.zeros(n)
        for hit, diff, dist in found:
            span = np.maximum(rho[hit] - d_min[hit], 1e-30)[:, None]
            w = np.clip(1.0 - (dist - d_min[hit][:, None]) / span, 0.0, None)
            w[~np.isfinite(dist)] = 0.0
            along = np.einsum("mkc,mc->mk", diff, direction[hit])
            np.add.at(num, hit, (w * along).sum(axis=1))
            np.add.at(den, hit, w.sum(axis=1))
        d = np.where(ok & (den > 0), num / np.maximum(den, 1e-30), d_min)
        return d, direction


class Scene(object):
    """All colliders with their poses. `set_pose(k_frac)` sets the current
    pose, `contacts(X, radius, ignore)` returns per row the smallest distance
    over all colliders and the normal in world space."""

    def __init__(self, colliders, poses, skin, rest_index=-1):
        self.colliders = colliders          # list of PointCollider
        self.poses = poses                  # per collider a list of (M3, pos) per sample
        self.skin = float(skin)
        self.current = [p[rest_index] for p in poses]
        self.previous = list(self.current)
        self.inv = [_inv(M) for M, _ in self.current]
        self.which = None

    def set_pose(self, k_frac):
        self.previous = list(self.current)
        self.current, self.inv = [], []
        for plist in self.poses:
            n = len(plist) - 1
            f = min(max(k_frac, 0.0), float(n))
            k = min(int(f), n - 1) if n > 0 else 0
            u = f - k if n > 0 else 0.0
            (Ma, pa), (Mb, pb) = plist[k], plist[min(k + 1, n)]
            M, p = Ma + u * (Mb - Ma), pa + u * (pb - pa)
            self.current.append((M, p))
            self.inv.append(_inv(M))

    def contacts(self, X, radius, ignore=None):
        n = X.shape[0]
        phi = np.full(n, np.inf)
        normal = np.zeros((n, 3))
        dist = np.full(n, np.inf)
        which = np.full(n, -1, dtype=np.intp)
        for c, col in enumerate(self.colliders):
            M, pos = self.current[c]
            loc = (X - pos) @ self.inv[c]
            d, direction = col.query(loc)
            scale = float(np.cbrt(abs(np.linalg.det(M))))
            d = d * scale
            if ignore is not None and ignore[c] is not None:
                d = d.copy()
                d[ignore[c]] = np.inf
            take = d < dist
            rows = np.flatnonzero(take & np.isfinite(d) & (d > 1e-12))
            if len(rows):
                nw = direction[rows] @ M
                nw /= np.maximum(np.linalg.norm(nw, axis=1), 1e-30)[:, None]
                normal[rows] = nw
            which = np.where(take & np.isfinite(d), c, which)
            dist = np.where(take, d, dist)
        phi = dist - (radius + self.skin)
        self.which = which
        return phi, normal, dist

    def carry(self, X, which, mask):
        """Carry touching particles along with the rigid motion of their
        collider from the previous to the current pose. This acts as static
        friction against a moving collider and is also the best protection
        against tunnelling: a closing lid pushes the cable ahead of it."""
        for c in range(len(self.colliders)):
            rows = np.flatnonzero(mask & (which == c))
            if not len(rows):
                continue
            (Ma, pa), (Mb, pb) = self.previous[c], self.current[c]
            X[rows] = ((X[rows] - pa) @ _inv(Ma)) @ Mb + pb

    @property
    def reach(self):
        """Query radius: query() reports nothing farther away than one cell."""
        return min(c.cell for c in self.colliders) if self.colliders else np.inf
