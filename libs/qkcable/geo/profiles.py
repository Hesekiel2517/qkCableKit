"""Cross-section profiles for Cable Geometry (1.9.0).

A profile is a closed contour in the cable's cross-section, in units of the
cable radius R, where R is HALF THE HEIGHT: X runs across the cable (frame
binormal b, the width), Y up (frame normal n, the Up Vector side). Ring point
j of a tube is   centre + R * (X_j * b + Y_j * n).
So every radius source (channel, map, simulated radius, Wire Radius) scales
the profile uniformly.

The contour runs CLOCKWISE seen with X right and Y up, starting at the bottom
-- exactly the order of the round rings (bottom, left, top, right).

Insets (bevels, walls, the inside of a stripped insulation) are true inward
offsets along the contour normals, not scalings: a 0.2 mm bevel stays 0.2 mm
on a wide flat cable. Each point's inset is limited by the local half
thickness, so waists (Twin, Ribbon) do not fold over.

Under subdivision the ring points are control points whose limit curve runs
exactly through the contour (cyclic cubic B-spline limit (P- + 4P + P+)/6);
for a circle this is the existing radius factor 3 / (2 + cos(2 pi / n)).
"""

import math

import numpy as np

ROUND, FLAT_OVAL, RECTANGLE, TWIN, RIBBON, CUSTOM = range(6)
NAMES = {ROUND: "Round", FLAT_OVAL: "Flat Oval", RECTANGLE: "Rectangle",
         TWIN: "Twin", RIBBON: "Ribbon", CUSTOM: "Custom"}

TWIN_CENTRE = 1.1      # lobe centres at +-1.1 (lobe radius 1)
TWIN_WEB = 0.45        # half height of the web between the lobes
RIBBON_PITCH = 1.6     # lobe pitch (lobe radius 1): valleys at y = 0.6
DENSE = 2000           # samples of the analytic outline
CURVE_SHARE = 0.5      # share of the points placed by turning angle
MAX_DENSITY = 4.0      # at most this many times the uniform point density
MIN_POINTS, MAX_POINTS = 8, 256
MIN_CORNER = 0.04     # smallest corner radius an inset keeps (share of the half height)
MIN_WEB = 0.06        # smallest web an inset keeps between lobes (share of the lobe radius)
RIBBON_POINTS_PER_LOBE = 10


class ProfileError(ValueError):
    pass


# ----------------------------------------------------------------- outlines --
# Every preset is a list of PIECES (CCW): ("arc", cx, cy, r, a0, a1) or
# ("line", p0, p1). An inset is the same list with other numbers -- the piece
# structure never changes, so ring point j sits at the same relative place on
# the same piece for every inset (rings stay in register, nothing twists).


def _pieces_lobes(centres, rho, band):
    """Round lobes (radius rho, centres on y = 0) joined by a band |y| <= band
    between the outer centres: Flat Oval (2 lobes, band = rho), Twin (web),
    Ribbon (valleys). Where two lobes overlap above the band, the valley is
    their intersection and the band piece has length 0."""
    c = [float(x) for x in centres]
    n = len(c)
    band = min(max(float(band), 0.0), rho)
    yv = []
    for k in range(n - 1):
        g = c[k + 1] - c[k]
        v = math.sqrt(rho * rho - 0.25 * g * g) if rho > 0.5 * g else -1.0
        yv.append(min(max(v, band), rho))

    def ang(y):
        return math.asin(max(-1.0, min(1.0, y / rho)))

    def half_chord(y):
        return math.sqrt(max(rho * rho - y * y, 0.0))

    pcs = [("arc", c[-1], 0.0, rho, -(math.pi - ang(yv[-1])), math.pi - ang(yv[-1]))]
    for k in range(n - 2, -1, -1):                       # top, leftwards
        y, w = yv[k], half_chord(yv[k])
        pcs.append(("line", (c[k + 1] - w, y), (c[k] + w, y)))
        if k > 0:
            pcs.append(("arc", c[k], 0.0, rho, ang(yv[k]), math.pi - ang(yv[k - 1])))
    pcs.append(("arc", c[0], 0.0, rho, ang(yv[0]), 2.0 * math.pi - ang(yv[0])))
    for k in range(n - 1):                               # bottom, rightwards
        y, w = yv[k], half_chord(yv[k])
        pcs.append(("line", (c[k] + w, -y), (c[k + 1] - w, -y)))
        if k + 1 < n - 1:
            pcs.append(("arc", c[k + 1], 0.0, rho, math.pi + ang(yv[k]),
                        2.0 * math.pi - ang(yv[k + 1])))
    return pcs


def _pieces_rectangle(half_w, half_h, corner):
    A, H = float(half_w), float(half_h)
    c = min(max(float(corner), MIN_CORNER * H), H)
    sx, sy = A - c, H - c
    q = 0.5 * math.pi
    return [("line", (0.0, -H), (sx, -H)), ("arc", sx, -sy, c, -q, 0.0),
            ("line", (A, -sy), (A, sy)), ("arc", sx, sy, c, 0.0, q),
            ("line", (sx, H), (-sx, H)), ("arc", -sx, sy, c, q, 2 * q),
            ("line", (-A, sy), (-A, -sy)), ("arc", -sx, -sy, c, 2 * q, 3 * q),
            ("line", (-sx, -H), (0.0, -H))]


def _piece_length(pc):
    if pc[0] == "arc":
        return abs(pc[5] - pc[4]) * pc[3]
    return float(np.linalg.norm(np.subtract(pc[2], pc[1])))


def _sample_pieces(pcs, counts):
    out = []
    for pc, n in zip(pcs, counts):
        t = np.arange(n) / float(n)
        if pc[0] == "arc":
            _k, cx, cy, r, a0, a1 = pc
            a = a0 + (a1 - a0) * t
            out.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1))
        else:
            p0, p1 = np.asarray(pc[1], float), np.asarray(pc[2], float)
            out.append(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
    return np.concatenate(out, axis=0)


def _counts(pcs):
    lengths = [_piece_length(pc) for pc in pcs]
    total = max(sum(lengths), 1e-12)
    return [max(int(round(DENSE * ln / total)), 2) for ln in lengths]


def _custom_polygon(points):
    """A drawn polygon -> CCW vertices in units of its half height, origin
    kept (the cable runs through the origin)."""
    P = np.asarray(points, dtype=float)[:, :2]
    if len(P) < 3:
        raise ProfileError("the profile polygon needs at least 3 points")
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9])
    P = P[keep]
    if len(P) > 3 and np.linalg.norm(P[0] - P[-1]) < 1e-9:
        P = P[:-1]
    half = 0.5 * (P[:, 1].max() - P[:, 1].min())
    if half <= 1e-9:
        raise ProfileError("the profile polygon has no height (draw it in the XY plane)")
    P = P / half
    if _area(P) < 0.0:
        P = P[::-1]
    if not _simple(P):
        raise ProfileError("the profile polygon crosses itself")
    return P


def _polygon_param(V, count):
    """Ring points on the CLOCKWISE polygon V: every vertex kept (exact
    corners), the remaining points spread over the edges by length.
    Returns (edge index, fraction) per point."""
    n = len(V)
    seg = np.linalg.norm(np.roll(V, -1, axis=0) - V, axis=1)
    extra = count - n
    share = seg / seg.sum() * extra
    k = np.floor(share).astype(int)
    rest = extra - k.sum()
    k[np.argsort(-(share - k))[:rest]] += 1
    edge, frac = [], []
    for i in range(n):
        for j in range(k[i] + 1):
            edge.append(i)
            frac.append(j / float(k[i] + 1))
    return np.array(edge), np.array(frac)


def _polygon_apply(V, param):
    e, f = param
    return V[e] + f[:, None] * (np.roll(V, -1, axis=0)[e] - V[e])


# ------------------------------------------------------------ 2D utilities --

def _area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _seg_cross(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0) and \
        abs(o1) > 1e-14 and abs(o2) > 1e-14 and abs(o3) > 1e-14 and abs(o4) > 1e-14


def _simple(P):
    """True if the closed polygon does not cross itself (O(n^2), n small)."""
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _seg_cross(a, b, P[j], P[(j + 1) % n]):
                return False
    return True


def simple(P):
    return _simple(np.asarray(P, float))


def _resample_param(D, count):
    """Where `count` points sit on the closed dense CCW outline D: placed by a
    blend of arc length and turning angle (more points on bends and corners),
    the density capped at MAX_DENSITY x uniform. Returns (segment index,
    fraction) per point; starts at D[0]."""
    nxt = np.roll(D, -1, axis=0)
    ds = np.linalg.norm(nxt - D, axis=1)
    L = max(ds.sum(), 1e-12)
    t_in = D - np.roll(D, 1, axis=0)
    t_out = nxt - D
    ang = np.abs(np.arctan2(t_in[:, 0] * t_out[:, 1] - t_in[:, 1] * t_out[:, 0],
                            np.einsum("ij,ij->i", t_in, t_out)))
    ang = np.where((np.linalg.norm(t_in, axis=1) > 1e-12) & (ds > 1e-12), ang, 0.0)
    turn = 0.5 * (ang + np.roll(ang, -1))        # turning attributed to segment i
    T = max(turn.sum(), 1e-12)
    w = (1.0 - CURVE_SHARE) * ds / L + CURVE_SHARE * np.minimum(turn / T, MAX_DENSITY * ds / L)
    w = w / w.sum()
    acc = np.concatenate([[0.0], np.cumsum(w)])
    target = np.arange(count) / float(count)
    i = np.clip(np.searchsorted(acc, target, side="right") - 1, 0, len(D) - 1)
    f = (target - acc[i]) / np.maximum(acc[i + 1] - acc[i], 1e-300)
    return i, np.clip(f, 0.0, 1.0)


def _apply_param(D, param):
    i, f = param
    nxt = np.roll(D, -1, axis=0)
    return D[i] + f[:, None] * (nxt[i] - D[i])


def _resample(D, count):
    return _apply_param(D, _resample_param(D, count))


def _to_clockwise(P_ccw):
    """CCW points starting at P[0] -> clockwise, still starting at P[0]."""
    return np.roll(P_ccw[::-1], 1, axis=0)


_INV = {}


def _limit_inverse(n):
    """Inverse of the cyclic (1, 4, 1) / 6 matrix: control points from the
    limit points of a closed cubic B-spline."""
    if n not in _INV:
        M = np.zeros((n, n))
        for j in range(n):
            M[j, j] = 4.0 / 6.0
            M[j, (j - 1) % n] = 1.0 / 6.0
            M[j, (j + 1) % n] = 1.0 / 6.0
        _INV[n] = np.linalg.inv(M)
    return _INV[n]


# ---------------------------------------------------------------- profile --

_PROFILES = {}


def get(kind, points=32, aspect=3.0, corner=0.3, conductors=3, rotation_deg=0.0,
        custom=None):
    """Profile from the channels, cached across evaluations (the cap
    triangulation is computed once per setting, not per frame)."""
    key = (int(kind), int(points), round(float(aspect), 6), round(float(corner), 6),
           int(conductors), round(float(rotation_deg), 6),
           None if custom is None else tuple(np.round(np.asarray(custom, float)[:, :2], 9).ravel()))
    prof = _PROFILES.get(key)
    if prof is None:
        prof = Profile(kind, points, aspect, corner, conductors, rotation_deg, custom)
        if len(_PROFILES) > 16:
            _PROFILES.clear()
        _PROFILES[key] = prof
    return prof


class Profile(object):
    """One cross-section; all derived contours are cached."""

    def __init__(self, kind, points=32, aspect=3.0, corner=0.3, conductors=3,
                 rotation_deg=0.0, custom=None):
        self.kind = int(kind)
        self.aspect = max(float(aspect), 1.0)
        self.corner = min(max(float(corner), 0.0), 1.0)
        self.n_cond = max(int(conductors), 1)
        n = int(points)
        if self.kind == RIBBON:
            n = max(n, RIBBON_POINTS_PER_LOBE * max(self.n_cond, 2))
        n = min(max(n + (n % 2), MIN_POINTS), MAX_POINTS)
        self.count = n
        self.rotation = math.radians(float(rotation_deg))
        self._cache = {}
        self._custom = None
        if self.kind == CUSTOM:
            if custom is None:
                raise ProfileError("no profile polygon (part tag qk_profile)")
            V = _custom_polygon(custom)                   # CCW, units of the half height
            if len(V) >= n:                               # more vertices than ring points
                V = _resample(V if len(V) > 3 else V, n)
            self._custom = V
            Vcw = _to_clockwise(V)
            self._vcw = Vcw
            self._miter = _miter(Vcw)
            self._param = _polygon_param(Vcw, n)
            self._dmax = self._largest_inset()
        elif self.kind in (FLAT_OVAL, RECTANGLE, TWIN, RIBBON):
            pcs = self._pieces(0.0)
            self._counts = _counts(pcs)
            dense = _sample_pieces(pcs, self._counts)
            self._param = _resample_param(dense, n)
        else:
            raise ProfileError("round is not a profile")
        self.points = self.contour(0.0)
        self.reach = float(np.linalg.norm(self.points, axis=1).max())

    def _largest_inset(self):
        """Largest inset of the drawn polygon that keeps every edge pointing
        its way and the polygon free of crossings (bisection)."""
        V, M = self._vcw, self._miter
        e0 = np.roll(V, -1, axis=0) - V

        def valid(d):
            W = V - d * M
            e = np.roll(W, -1, axis=0) - W
            return bool(np.all(np.einsum("ij,ij->i", e, e0) > 1e-12)) and _simple(W) \
                and _area(W) < 0.0
        lo, hi = 0.0, 0.9
        if valid(hi):
            return hi
        for _k in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if valid(mid) else (lo, mid)
        return 0.98 * lo

    def _pieces(self, d):
        d = min(max(float(d), 0.0), 0.9)
        rho = 1.0 - d
        if self.kind == FLAT_OVAL:
            a = self.aspect - 1.0
            return _pieces_lobes([-a, a], rho, rho)
        if self.kind == TWIN:
            return _pieces_lobes([-TWIN_CENTRE, TWIN_CENTRE], rho,
                                 max(TWIN_WEB - d, MIN_WEB * rho))
        if self.kind == RIBBON:
            n = max(self.n_cond, 2)
            cx = [(k - 0.5 * (n - 1)) * RIBBON_PITCH for k in range(n)]
            valley = math.sqrt(1.0 - 0.25 * RIBBON_PITCH ** 2)
            return _pieces_lobes(cx, rho, max(valley - d, MIN_WEB * rho))
        return _pieces_rectangle(self.aspect - d, rho, max(self.corner - d, MIN_CORNER * rho))

    @property
    def name(self):
        return NAMES.get(self.kind, "Profile")

    def _rotate(self, P):
        if not self.rotation:
            return P
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        return P @ np.array([[c, s], [-s, c]])

    def contour(self, inset=0.0):
        """Contour (count, 2), clockwise from the bottom, offset inward by
        `inset` (units of R)."""
        key = ("raw", round(float(inset), 9))
        if key not in self._cache:
            if self._custom is not None:
                d = min(max(float(inset), 0.0), self._dmax)
                P = _polygon_apply(self._vcw - d * self._miter, self._param)
            else:
                dense = _sample_pieces(self._pieces(inset), self._counts)
                P = _to_clockwise(_apply_param(dense, self._param))
            self._cache[key] = self._rotate(P)
        return self._cache[key]

    def ring(self, inset=0.0, kind="faces"):
        """Ring points (count, 2): the contour itself for faces, the control
        points whose limit curve is the contour under subdivision."""
        key = (kind, round(float(inset), 9))
        if key not in self._cache:
            Q = self.contour(inset)
            if kind != "faces":
                Q = _limit_inverse(len(Q)) @ Q
            self._cache[key] = Q
        return self._cache[key]

    def cap(self, inset=0.0):
        """Triangles (index triples into the ring) closing the contour at
        `inset`, in the ring's (clockwise) order -- the same sense as the
        round end-cap fans. Ear clipping, best ear first; no new points."""
        key = ("cap", round(float(inset), 9))
        if key not in self._cache:
            self._cache[key] = ear_clip(self.contour(inset))
        return self._cache[key]

    def conductors(self):
        """[(X, Y, r_max)] of the conductors at a stripped end: position and
        the largest conductor radius that fits (units of R)."""
        if self.kind == TWIN:
            out = [(-TWIN_CENTRE, 0.0, 1.0), (TWIN_CENTRE, 0.0, 1.0)]
        elif self.kind == RIBBON:
            n = max(self.n_cond, 2)
            out = [((k - 0.5 * (n - 1)) * RIBBON_PITCH, 0.0, 0.45 * RIBBON_PITCH)
                   for k in range(n)]
        else:
            if self._custom is not None:
                V = self._custom
                half = max(0.5 * (V[:, 0].max() - V[:, 0].min()) - 1.0, 0.0)
                xc = 0.5 * (V[:, 0].max() + V[:, 0].min())
                y = 0.5 * (V[:, 1].max() + V[:, 1].min())
            else:
                half, xc, y = self.aspect - 1.0, 0.0, 0.0
            n = self.n_cond if half > 1e-6 else 1
            xs = [0.0] if n == 1 else list(np.linspace(-half, half, n))
            gap = (2.0 * half / (n - 1)) if n > 1 else 2.0
            r = min(1.0, 0.45 * gap)
            out = [(float(x) + xc, y, r) for x in xs]
        if self.rotation:
            c, s = math.cos(self.rotation), math.sin(self.rotation)
            out = [(x * c - y * s, x * s + y * c, r) for x, y, r in out]
        return out


def _miter(P):
    """Miter offset vectors of a CLOCKWISE polygon: moving vertex j by
    -d * m_j offsets both adjacent edges inward by exactly d. Miter length
    limited to 4."""
    e_out = np.roll(P, -1, axis=0) - P
    e_in = P - np.roll(P, 1, axis=0)

    def outward(e):
        e = e / np.maximum(np.linalg.norm(e, axis=1), 1e-300)[:, None]
        return np.stack([-e[:, 1], e[:, 0]], axis=1)
    n1, n2 = outward(e_in), outward(e_out)
    m = (n1 + n2) / np.maximum(1.0 + np.einsum("ij,ij->i", n1, n2), 1e-6)[:, None]
    ln = np.linalg.norm(m, axis=1)
    return m * (np.minimum(ln, 4.0) / np.maximum(ln, 1e-300))[:, None]


# ------------------------------------------------------------ ear clipping --

def ear_clip(P):
    """Triangulate the simple CLOCKWISE polygon P (n, 2) into n - 2 triangles
    (index triples in P's order), none of them degenerate: the ears are cut
    from the true corners only, then every triangle edge that runs along a
    straight stretch with in-between points is fanned from the opposite
    corner (which can never lie on that line)."""
    n = len(P)
    scale = max(float(np.abs(P).max()), 1e-12) ** 2

    def turn(j):
        a, b, c = P[j - 1], P[j], P[(j + 1) % n]
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    corner = [j for j in range(n) if abs(turn(j)) > 1e-12 * scale]
    if len(corner) < 3:
        corner = list(range(n))
    nxt = {corner[k]: corner[(k + 1) % len(corner)] for k in range(len(corner))}

    def between(a, b):
        if nxt.get(a) != b:
            return []
        out, j = [], (a + 1) % n
        while j != b:
            out.append(j)
            j = (j + 1) % n
        return out

    result, stack = [], list(_clip(P, corner))
    while stack:
        a, b, c = stack.pop()
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            mid = between(u, v)
            if mid:
                chain = [u] + mid + [v]
                for k in range(len(chain) - 1):
                    stack.append((chain[k], chain[k + 1], w))
                break
        else:
            result.append((a, b, c))
    return result


def _clip(P, subset):
    """Ear clipping of the clockwise polygon P restricted to `subset` (ring
    indices in order); best ear (largest smallest angle) first."""
    n = len(subset)
    idx = list(subset)
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def min_angle(a, b, c):
        out = math.pi
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            u, v = q - p, r - p
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 1e-15 or nv < 1e-15:
                return 0.0
            out = min(out, math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (nu * nv))))))
        return out

    guard = 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1
        m = len(idx)
        # only reflex (concave) vertices can lie inside an ear
        reflex = [idx[k] for k in range(m)
                  if cross(P[idx[k - 1]], P[idx[k]], P[idx[(k + 1) % m]]) > 1e-14]
        best, best_q = None, -1.0
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cross(a, b, c) >= -1e-14:          # not convex in a clockwise polygon
                continue
            inside = False
            for j in reflex:
                if j in (i0, i1, i2):
                    continue
                p = P[j]
                if cross(a, b, p) < 0 and cross(b, c, p) < 0 and cross(c, a, p) < 0:
                    inside = True
                    break
            if inside:
                continue
            q = min_angle(a, b, c)
            if q > best_q:
                best, best_q = k, q
        if best is None:                             # numerical trouble: fall back
            best = 0
        m = len(idx)
        tris.append((idx[best - 1], idx[best], idx[(best + 1) % m]))
        del idx[best]
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris
