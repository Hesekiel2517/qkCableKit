"""Hierarchy, timing and output geometry for qkCable Grow.

This module deliberately imports no ``lx``. It works on plain Python lists
only, which is what makes it testable outside of Modo
(see tools/test_curve_tree.py).

Coordinates are 3-tuples. A curve is described by its samples: positions
spaced evenly along the arc length, index 0 at the start, index -1 at the
end of the curve.
"""

import bisect
import math
import random

# Directions
DIR_FROM_ROOT = 0
DIR_TO_ROOT = 1

# Root modes
ROOT_SELECTION = 0
ROOT_LOWEST = 1
ROOT_LONGEST = 2

# Timing modes
TIMING_ARCLENGTH = 0
TIMING_NORMALIZED = 1
TIMING_SIMULTANEOUS = 2

# Weight maps written per output point, in this order.
WEIGHT_MAPS = (
    ("thickness", "CG_Thickness"),
    ("age", "CG_Age"),
    ("order", "CG_Order"),
    ("tip", "CG_Tip"),
    ("rootDistance", "CG_RootDistance"),
)
WEIGHT_NAMES = tuple(name for _, name in WEIGHT_MAPS)

# Pipe model: a branch carries the cross section of everything above it, so
# radius goes with the subtree length raised to 1/PIPE_EXPONENT. 2.5 is the
# value usually quoted for trees; 2.0 is the strict area-conserving case.
PIPE_EXPONENT = 2.5

# How the polyline is laid out while a piece is growing
GROW_STRETCH = 0    # a fixed number of points spread over the grown section
GROW_FIXED = 1      # points sit at their final places, the front runs through

# A piece that has not started is drawn as this fraction of its length rather
# than as coincident points. It has to survive float32: Modo's viewports work
# in single precision, where a coordinate around 10 m carries about 1e-6 m
# of resolution. A millionth of the length collapsed to a zero-length line,
# the viewport dropped it as degenerate, and its two points were left without
# a polygon -- which is exactly what freezes Modo's Playblast viewport. One
# ten-thousandth is still invisible and a hundred times above that floor.
COLLAPSE_FRACTION = 1e-4

# Easing
EASE_LINEAR = 0
EASE_SMOOTH = 1
EASE_IN = 2
EASE_OUT = 3


def dist2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def lerp3(a, b, t):
    return (a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


IDENTITY3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit3(a):
    n = math.sqrt(_dot3(a, a))
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-300 else None


def mat_vec(m, v):
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def mat_mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def rotation_between(a, b):
    """Smallest rotation taking the unit vector a onto the unit vector b."""
    c = _dot3(a, b)
    v = _cross3(a, b)
    s2 = _dot3(v, v)
    if s2 < 1e-24:
        if c > 0.0:
            return IDENTITY3
        # opposite: half turn about any axis perpendicular to a
        e = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
        ax = _unit3(_cross3(a, e))
        return tuple(tuple(2.0 * ax[i] * ax[j] - (1.0 if i == j else 0.0)
                           for j in range(3)) for i in range(3))
    k = (1.0 - c) / s2
    vx = ((0.0, -v[2], v[1]), (v[2], 0.0, -v[0]), (-v[1], v[0], 0.0))
    vx2 = mat_mul(vx, vx)
    return tuple(tuple((1.0 if i == j else 0.0) + vx[i][j] + k * vx2[i][j]
                       for j in range(3)) for i in range(3))


def tangent_at(curve, frac):
    """Unit tangent (direction of increasing frac) from the samples."""
    n = len(curve.samples)
    if n < 2:
        return None
    h = 1.0 / (n - 1)
    lo, hi = max(frac - h, 0.0), min(frac + h, 1.0)
    return _unit3(_sub3(curve.pos_at(hi), curve.pos_at(lo)))


def ride_transform(parent, frac_junction, frac_front, steps=48):
    """Rigid motion that carries a child stub from its junction on the
    parent (frac_junction) to the parent's growing front (frac_front):
    rotation = parallel transport of the parent's tangent from junction to
    front (minimal rotation per step -- no roll, stable through strong
    bends), translation so the junction lands on the front. The stub thus
    leaves the growing tip at the same angle as at its real junction.
    Returns (R, junction_pos, front_pos): p' = front_pos + R (p - junction_pos).
    Identity when both fractions coincide."""
    goal = parent.pos_at(frac_junction)
    now = parent.pos_at(frac_front)
    rot = IDENTITY3
    prev = tangent_at(parent, frac_junction)
    if prev is not None and abs(frac_front - frac_junction) > 1e-12:
        for k in range(1, steps + 1):
            f = frac_junction + (frac_front - frac_junction) * k / float(steps)
            t = tangent_at(parent, f)
            if t is None:
                continue
            rot = mat_mul(rotation_between(prev, t), rot)
            prev = t
    return rot, goal, now


def ease(t, mode):
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if mode == EASE_SMOOTH:
        return t * t * (3.0 - 2.0 * t)
    if mode == EASE_IN:
        return t * t
    if mode == EASE_OUT:
        return 1.0 - (1.0 - t) * (1.0 - t)
    return t


def is_closed_by_geometry(samples, length):
    """Whether a curve is closed, decided from its sampling alone.

    The return value of ILxCurve::IsClosed cannot be read unambiguously from
    Python: LXe_TRUE is 0, but a Python bool for an open curve is also 0. The
    two cases are indistinguishable, and getting it wrong is expensive --
    closed curves are neither split nor given a parent.

    So only the geometry is asked: on a closed curve the point at arc length
    fraction 0 and the one at 1 coincide.
    """
    if len(samples) < 3 or length <= 0.0:
        return False
    return dist2(samples[0], samples[-1]) ** 0.5 <= max(length * 1e-6, 1e-9)


def closest_on_polyline(pos, samples):
    """Exact distance from pos to the polyline, plus the arc length fraction.

    Projects onto every segment. Testing the sample points alone would be
    imprecise: a point sitting in the middle of a segment can be further from
    both samples than the tolerance even though it touches the curve.
    """
    n = len(samples)
    if n == 0:
        return None
    if n == 1:
        return math.sqrt(dist2(pos, samples[0])), 0.0

    best = None
    for i in range(n - 1):
        a = samples[i]
        b = samples[i + 1]
        abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        denom = abx * abx + aby * aby + abz * abz
        if denom <= 1e-18:
            t = 0.0
        else:
            t = ((pos[0] - a[0]) * abx +
                 (pos[1] - a[1]) * aby +
                 (pos[2] - a[2]) * abz) / denom
            t = min(max(t, 0.0), 1.0)
        proj = (a[0] + abx * t, a[1] + aby * t, a[2] + abz * t)
        d2 = dist2(pos, proj)
        if best is None or d2 < best[0]:
            best = (d2, (i + t) / float(n - 1))
    return math.sqrt(best[0]), best[1]


def closest_on_segments(pos, samples, indices):
    """Like closest_on_polyline, but only over the given segment indices.

    Returns None when indices is empty. Used with the grid so a contact
    search only touches the handful of segments that can actually be close.
    """
    best = None
    n = len(samples)
    for i in indices:
        a = samples[i]
        b = samples[i + 1]
        abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        denom = abx * abx + aby * aby + abz * abz
        if denom <= 1e-18:
            t = 0.0
        else:
            t = ((pos[0] - a[0]) * abx +
                 (pos[1] - a[1]) * aby +
                 (pos[2] - a[2]) * abz) / denom
            t = min(max(t, 0.0), 1.0)
        proj = (a[0] + abx * t, a[1] + aby * t, a[2] + abz * t)
        d2 = dist2(pos, proj)
        if best is None or d2 < best[0]:
            best = (d2, (i + t) / float(n - 1))
    if best is None:
        return None
    return math.sqrt(best[0]), best[1]


def polyline_gap(samples_a, samples_b):
    """Smallest distance between two polylines, anywhere along them."""
    best = None
    for pos in samples_a:
        hit = closest_on_polyline(pos, samples_b)
        if hit is not None and (best is None or hit[0] < best):
            best = hit[0]
    return best


class Curve(object):
    """A curve with everything the meshop needs to know about it."""

    def __init__(self, index, samples, length, closed=False, marked=False):
        self.index = index
        self.samples = samples          # [(x, y, z), ...] evenly spaced by arc length
        self.length = length            # total arc length
        self.closed = closed
        self.marked = marked            # marked by the selection meshop

        # filled in by the caller (meshop side)
        self.poly_id = None
        self.vertices = []              # [(vertex_id, fraction 0..1), ...]
        self.entry = index              # index of the source polygon in the read list
        self.type_name = "CURV"         # polygon type, for diagnostics only
        self.sampling = "polygon"       # origin of the sampling, for diagnostics
        self.tags = {}                  # polygon tags (material, part) of the source
        self.span_lo = 0.0              # start of this piece within the source polygon
        self.span_hi = 1.0              # end of this piece within the source polygon
        self.source = index             # originating curve, if this was split
        self.piece = 0                  # running number of the piece
        self._bounds = None

        # filled in by build_tree
        self.parent = None              # index of the parent curve, or None
        self.parent_frac = 0.0          # position of the junction on the parent curve
        self.reversed = False           # True: junction is at the end (frac 1)
        self.depth = 0
        self.birth = 0.0
        self.duration = 1.0
        self.orphan = False             # root against its will: no parent found

    @property
    def is_root(self):
        return self.parent is None

    def bounds(self):
        """Axis aligned bounding box, cached. Pre-filter for crossing search."""
        if self._bounds is None:
            if not self.samples:
                self._bounds = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            else:
                lo = [self.samples[0][i] for i in range(3)]
                hi = list(lo)
                for pos in self.samples:
                    for i in range(3):
                        if pos[i] < lo[i]:
                            lo[i] = pos[i]
                        elif pos[i] > hi[i]:
                            hi[i] = pos[i]
                self._bounds = (tuple(lo), tuple(hi))
        return self._bounds

    def bounds_overlap(self, other, margin):
        lo_a, hi_a = self.bounds()
        lo_b, hi_b = other.bounds()
        for i in range(3):
            if hi_a[i] + margin < lo_b[i] or hi_b[i] + margin < lo_a[i]:
                return False
        return True

    def pos_at(self, frac):
        """Position at an arc length fraction, linear between samples."""
        n = len(self.samples)
        if n == 0:
            return (0.0, 0.0, 0.0)
        if n == 1:
            return self.samples[0]
        f = min(max(frac, 0.0), 1.0) * (n - 1)
        i = int(f)
        if i >= n - 1:
            return self.samples[-1]
        return lerp3(self.samples[i], self.samples[i + 1], f - i)

    def start_pos(self):
        return self.samples[0] if self.samples else (0.0, 0.0, 0.0)

    def end_pos(self):
        return self.samples[-1] if self.samples else (0.0, 0.0, 0.0)

    def attach_pos(self):
        """The end by which this curve hangs off its parent."""
        return self.end_pos() if self.reversed else self.start_pos()

    def tip_pos(self):
        return self.start_pos() if self.reversed else self.end_pos()


class SampleGrid(object):
    """Coarse hash grid over the samples and the segments of all curves.

    The grid decides nothing, it only narrows things down. The exact distance
    is measured afterwards on the candidate segments. Two lookups:

    - candidates(pos): which curves could be within tolerance of pos
    - closest(pos, curve): nearest point on that curve, searching only the
      segments registered in the neighbouring cells

    The cell size is what makes the second lookup exact. A contact is detected
    up to tolerance + half a sample spacing away, and the nearest point on a
    segment is at most one segment length from the sample the segment is
    registered under. So with cell >= tolerance + 1.5 x spacing, any segment
    that can matter sits within one cell of the query point.
    """

    def __init__(self, curves, tolerance):
        spacing = 0.0
        for c in curves:
            n = len(c.samples)
            if n > 1 and c.length > 0.0:
                spacing = max(spacing, c.length / (n - 1))
        self.cell = max(tolerance + 1.5 * spacing, 1e-9)
        self.buckets = {}       # cell -> set of curve indices
        self.segments = {}      # cell -> {curve index: [segment indices]}
        for c in curves:
            if len(c.samples) < 2:
                continue
            for i, pos in enumerate(c.samples):
                key = self._key(pos)
                self.buckets.setdefault(key, set()).add(c.index)
                if i < len(c.samples) - 1:
                    self.segments.setdefault(key, {}).setdefault(
                        c.index, []).append(i)

    def _key(self, pos):
        c = self.cell
        return (int(math.floor(pos[0] / c)),
                int(math.floor(pos[1] / c)),
                int(math.floor(pos[2] / c)))

    _OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1)
                for dy in (-1, 0, 1) for dz in (-1, 0, 1)]

    def candidates(self, pos, exclude_index):
        """Indices of all curves that could be close enough."""
        kx, ky, kz = self._key(pos)
        found = set()
        buckets = self.buckets
        for dx, dy, dz in self._OFFSETS:
            hit = buckets.get((kx + dx, ky + dy, kz + dz))
            if hit:
                found |= hit
        found.discard(exclude_index)
        return found

    def closest(self, pos, curve):
        """Nearest point on curve, over the segments near pos only.

        Returns (distance, fraction) or None if no segment of that curve is
        registered nearby, which means it is further away than the cell size
        and cannot be a contact.
        """
        kx, ky, kz = self._key(pos)
        index = curve.index
        segments = self.segments
        indices = []
        for dx, dy, dz in self._OFFSETS:
            per_curve = segments.get((kx + dx, ky + dy, kz + dz))
            if per_curve:
                found = per_curve.get(index)
                if found:
                    indices.extend(found)
        if not indices:
            return None
        return closest_on_segments(pos, curve.samples, indices)


def _contacts(curve_a, curve_b, tolerance, grid=None):
    """Contact points between two curves.

    Returns triples (fraction_on_a, fraction_on_b, distance), one per
    connected contact region. Without that grouping, a curve running alongside
    another would report dozens of points.

    With a grid, each sample of a is measured only against the segments of b
    in its neighbourhood. Without one, against all of b. Both give the same
    contacts; the grid just does it in a fraction of the time on big scenes.
    """
    n = len(curve_a.samples)
    if n < 2 or len(curve_b.samples) < 2:
        return []

    # The search threshold has to add half the sample spacing: the point of
    # closest approach almost never sits exactly on a sample. Without that
    # margin a crossing is missed as soon as the curve is sampled coarsely.
    # The exact distance is checked after refinement.
    spacing = curve_a.length / (n - 1) if n > 1 else 0.0
    detect = tolerance + spacing * 0.5

    # A sample of a further than detect from b's bounding box cannot be a
    # contact, and on two arcs that merely cross that is most of them.
    lo, hi = curve_b.bounds()
    x0, y0, z0 = lo[0] - detect, lo[1] - detect, lo[2] - detect
    x1, y1, z1 = hi[0] + detect, hi[1] + detect, hi[2] + detect
    far = (float("inf"), 0.0)

    measured = []
    for pos in curve_a.samples:
        if (pos[0] < x0 or pos[0] > x1 or pos[1] < y0 or pos[1] > y1
                or pos[2] < z0 or pos[2] > z1):
            measured.append(far)
            continue
        if grid is not None:
            hit = grid.closest(pos, curve_b)
        else:
            hit = closest_on_polyline(pos, curve_b.samples)
        measured.append(hit if hit else far)

    runs = []
    current = None
    for i, (dist, _) in enumerate(measured):
        if dist <= detect:
            if current is None:
                current = [i, i]
            else:
                current[1] = i
        elif current is not None:
            runs.append(current)
            current = None
    if current is not None:
        runs.append(current)

    result = []
    for lo, hi in runs:
        best_i = min(range(lo, hi + 1), key=lambda i: measured[i][0])
        contact = _refine_contact(curve_a, curve_b, best_i, n, grid)
        if contact is not None and contact[2] <= tolerance:
            result.append(contact)
    return result


def _refine_contact(curve_a, curve_b, index, count, grid=None):
    """Narrow down the contact point between two samples.

    Without this the cut would land on the nearest sample point, i.e. up to
    half a sample spacing off. The pieces of the two curves would then not end
    in the same place and would never find each other again.
    """
    step = 1.0 / (count - 1)
    lo = max(0.0, (index - 1) * step)
    hi = min(1.0, (index + 1) * step)
    best = None
    for _ in range(3):
        span = (hi - lo) / 8.0
        for k in range(9):
            frac_a = lo + span * k
            pos = curve_a.pos_at(frac_a)
            if grid is not None:
                hit = grid.closest(pos, curve_b)
            else:
                hit = closest_on_polyline(pos, curve_b.samples)
            if hit is None:
                continue
            if best is None or hit[0] < best[2]:
                best = (frac_a, hit[1], hit[0])
        lo = max(0.0, best[0] - span)
        hi = min(1.0, best[0] + span)
    return best


def _split_points(curves, tolerance):
    """Collect, per curve, the fractions at which it has to be split.

    A cut is made only where a curve touches another one with its MIDDLE. If it
    touches with an end only, it is already a clean branch.
    """
    grid = SampleGrid(curves, tolerance)
    points = dict((c.index, []) for c in curves)

    checked = set()
    for a in curves:
        if len(a.samples) < 2:
            continue
        near = set()
        for pos in a.samples:
            near |= grid.candidates(pos, a.index)
        for b_index in near:
            pair = (min(a.index, b_index), max(a.index, b_index))
            if pair in checked:
                continue
            checked.add(pair)
            b = curves[b_index]
            # Cheap pre-filter: if the bounding boxes do not overlap there can
            # be no contact and the expensive segment search is skipped.
            if not a.bounds_overlap(b, tolerance):
                continue
            for frac_a, frac_b, _ in _contacts(a, b, tolerance, grid):
                a_inner = tolerance < frac_a * a.length < a.length - tolerance
                b_inner = tolerance < frac_b * b.length < b.length - tolerance
                # If one curve ends on the other it is simply its child, and
                # the junction is already recorded in parent_frac. A cut would
                # be pointless and would chop up the parent branch.
                if not (a_inner and b_inner):
                    continue
                # A real crossing: only the child needs splitting so that both
                # of its halves grow away from the node. The parent stays in
                # one piece. The longer curve counts as the parent, matching
                # the tiebreak used in the parent search.
                if (a.length, -a.index) >= (b.length, -b.index):
                    points[b.index].append(frac_b)
                else:
                    points[a.index].append(frac_a)
    return points


def _merge_fractions(fractions, curve, tolerance):
    """Merge cut positions that lie close together into one."""
    if not fractions:
        return []
    limit = tolerance / max(curve.length, 1e-9)
    merged = []
    for frac in sorted(fractions):
        if merged and frac - merged[-1] <= limit:
            continue
        merged.append(frac)
    return merged


def split_at_crossings(curves, tolerance):
    """Split curves at crossings so every piece hangs off the tree by an end.

    Each piece becomes its own output polyline and grows away from the
    crossing point. A stroke drawn straight through the trunk therefore turns
    into two branches, both starting at the node.
    """
    if len(curves) < 2:
        return curves, 0

    points = _split_points(curves, tolerance)
    if not any(points.values()):
        return curves, 0
    return _apply_cuts(curves, points, tolerance)


def _apply_cuts(curves, points, tolerance):
    """Cut curves into pieces at the given arc length fractions."""
    result = []
    split_count = 0
    for curve in curves:
        cuts = _merge_fractions(points.get(curve.index, []), curve, tolerance)
        if not cuts or curve.closed:
            clone = _clone_piece(curve, 0.0, 1.0, len(result), curve.source, 0)
            result.append(clone)
            continue

        split_count += 1
        bounds = [0.0] + cuts + [1.0]
        piece_no = 0
        for i in range(len(bounds) - 1):
            lo, hi = bounds[i], bounds[i + 1]
            if (hi - lo) * curve.length <= tolerance:
                continue
            result.append(_clone_piece(curve, lo, hi, len(result),
                                       curve.source, piece_no))
            piece_no += 1

    for i, curve in enumerate(result):
        curve.index = i
    return result, split_count


def _clone_piece(curve, lo, hi, index, source, piece_no):
    """A piece of a curve between two arc length fractions."""
    span = hi - lo
    if span >= 1.0 - 1e-12 and lo <= 1e-12:
        samples = list(curve.samples)
    else:
        # Sample density stays that of the source curve rather than its
        # sample count: a piece covering a tenth of the curve gets a tenth
        # of the samples. Giving every piece the full count packed it ten
        # times denser than its neighbours, and every distance query on it
        # then had to wade through ten times the segments.
        count = max(4, int(math.ceil((len(curve.samples) - 1) * span)) + 1)
        samples = [curve.pos_at(lo + span * (k / float(count - 1)))
                   for k in range(count)]

    piece = Curve(index, samples, curve.length * span,
                  closed=curve.closed, marked=curve.marked)
    piece.poly_id = curve.poly_id
    piece.source = source
    piece.piece = piece_no

    piece.entry = curve.entry
    piece.type_name = curve.type_name
    piece.sampling = curve.sampling
    piece.tags = curve.tags
    base_lo = curve.span_lo
    base_span = curve.span_hi - curve.span_lo
    piece.span_lo = base_lo + base_span * lo
    piece.span_hi = base_lo + base_span * hi
    for vertex_id, frac in curve.vertices:
        if frac < lo - 1e-9 or frac > hi + 1e-9:
            continue
        # A boundary vertex belongs to exactly one piece.
        if frac >= hi - 1e-9 and hi < 1.0 - 1e-12:
            continue
        local = 0.0 if span <= 1e-12 else (frac - lo) / span
        piece.vertices.append((vertex_id, min(max(local, 0.0), 1.0)))
    return piece


def _pick_roots(curves, root_mode, root_axis):
    """Return the set of root indices."""
    if not curves:
        return set()

    if root_mode == ROOT_SELECTION:
        marked = [c for c in curves if c.marked]
        # If everything is marked there is no real selection: without a select
        # meshop in the Selection slot the mark mode reports every polygon as
        # matching. Treating that as a selection would make every curve a root
        # and they would all start at once.
        if marked and len(marked) < len(curves):
            # A marked polygon may have been split into several pieces. Only
            # one piece per source polygon becomes a root, otherwise all of
            # them would start at the same time.
            by_source = {}
            for c in marked:
                current = by_source.get(c.source)
                if current is None or c.length > current.length:
                    by_source[c.source] = c
            return set(c.index for c in by_source.values())
        # Clean fallback instead of an error
        root_mode = ROOT_LOWEST

    if root_mode == ROOT_LONGEST:
        return set([max(curves, key=lambda c: c.length).index])

    axis = min(max(root_axis, 0), 2)
    best = None
    for c in curves:
        for pos in (c.start_pos(), c.end_pos()):
            if best is None or pos[axis] < best[0]:
                best = (pos[axis], c.index)
    return set([best[1]])


def _find_parents(curves, roots, tolerance, grid=None):
    """Build the tree outwards from the roots.

    Every curve looks for its parent among the curves already in the tree. If
    each curve instead picked its nearest neighbour independently, several
    pieces meeting at a node would declare each other parent. The cycle would
    have to be broken and one piece would be left orphaned, i.e. with birth 0.

    Both ends of a curve are tested: the direction a stroke happens to be
    drawn in is arbitrary, so it must not decide whether a branch finds its
    parent.

    The search runs in waves, committing a whole wave before the next one so
    a sibling attaches to the shared parent rather than to another sibling.
    Only curves that watch a newly attached curve are re-examined in the next
    wave: a curve that found nothing among the curves already in the tree
    cannot find anything until one of its candidates joins. Distances are
    measured once per (curve end, candidate) and remembered.
    """
    if grid is None:
        grid = SampleGrid(curves, tolerance)

    pending = set(c.index for c in curves
                  if c.index not in roots and not c.closed)
    ends = {}          # index -> [(position, attach by end, candidate indices)]
    watchers = {}      # candidate index -> curves that could hang off it
    for index in pending:
        c = curves[index]
        entries = []
        for pos, is_end in ((c.start_pos(), False), (c.end_pos(), True)):
            near = grid.candidates(pos, index)
            entries.append((pos, is_end, near))
            for parent_idx in near:
                watchers.setdefault(parent_idx, set()).add(index)
        ends[index] = entries

    assigned = set(roots)
    measured = {}      # (index, attach by end, parent index) -> hit or None

    def best_for(index):
        best = None
        for pos, is_end, near in ends[index]:
            for parent_idx in near:
                if parent_idx not in assigned:
                    continue
                key = (index, is_end, parent_idx)
                if key in measured:
                    hit = measured[key]
                else:
                    hit = grid.closest(pos, curves[parent_idx])
                    measured[key] = hit
                if hit is None or hit[0] > tolerance:
                    continue
                # Distances that differ only by floating point noise have to
                # count as equal, otherwise rounding decides instead of the
                # tiebreak: shortest distance, then the longer parent curve.
                quantized = round(hit[0] / max(tolerance, 1e-12), 6)
                rank = (quantized, -curves[parent_idx].length, parent_idx)
                if best is None or rank < best[0]:
                    best = (rank, parent_idx, hit[1], is_end)
        return best

    def watching(indices):
        found = set()
        for index in indices:
            found |= watchers.get(index, set())
        return found & pending

    check = watching(assigned)
    while pending:
        wave = []
        for index in sorted(check):
            best = best_for(index)
            if best is not None:
                wave.append((index, best))

        if not wave:
            # The remainder no longer touches anything in the tree. Rather
            # than leaving them all flat at birth 0, the longest remaining
            # curve becomes a root of its own and the rest arranges itself
            # around it again.
            seed = max((curves[i] for i in pending),
                       key=lambda c: (c.length, -c.index))
            roots.add(seed.index)
            assigned.add(seed.index)
            pending.discard(seed.index)
            check = watching([seed.index])
            continue

        # Commit only after the full round, otherwise one sibling within a
        # level attaches to another instead of to their common parent.
        joined = []
        for index, best in wave:
            c = curves[index]
            c.parent = best[1]
            c.parent_frac = best[2]
            c.reversed = best[3]
            joined.append(index)
        assigned.update(joined)
        pending.difference_update(joined)
        check = watching(joined)


def _break_cycles(curves, roots):
    """Break cycles: the shortest curve in the cycle becomes a root."""
    for c in curves:
        seen = set([c.index])
        node = c
        while node.parent is not None:
            if node.parent in seen:
                # Cycle found, collect its members
                members = []
                walk = curves[node.parent]
                while True:
                    members.append(walk)
                    if walk.parent is None or walk.parent == node.parent:
                        break
                    walk = curves[walk.parent]
                weakest = min(members, key=lambda m: (m.length, m.index))
                weakest.parent = None
                weakest.reversed = False
                roots.add(weakest.index)
                break
            seen.add(node.parent)
            node = curves[node.parent]


def _assign_depth(curves, roots):
    """Breadth-first from the roots. Unreached curves become roots."""
    children = {}
    for c in curves:
        if c.parent is not None:
            children.setdefault(c.parent, []).append(c.index)

    visited = set()
    queue = []
    for r in sorted(roots):
        curves[r].depth = 0
        curves[r].parent = None
        visited.add(r)
        queue.append(r)

    head = 0
    while head < len(queue):
        idx = queue[head]
        head += 1
        for child in children.get(idx, ()):
            if child in visited:
                continue
            curves[child].depth = curves[idx].depth + 1
            visited.add(child)
            queue.append(child)

    for c in curves:
        if c.index not in visited:
            c.parent = None
            c.reversed = False
            c.depth = 0
            roots.add(c.index)
    return queue + [c.index for c in curves if c.index not in visited]


def _attach_arc(parent, parent_frac):
    """Arc length from where the parent starts growing to the junction."""
    frac = 1.0 - parent_frac if parent.reversed else parent_frac
    return frac, frac * parent.length


def _orient_roots(curves, roots, root_axis):
    """Decide which end of a root starts growing.

    Without this the drawing direction of the stroke decides: a trunk drawn
    top to bottom would grow from the crown to the ground. Worse, its children
    then sit at 0 percent and get the same birth time as the root, so they
    start simultaneously with it.
    """
    axis = min(max(root_axis, 0), 2)
    for idx in sorted(roots):
        curve = curves[idx]
        start = curve.start_pos()[axis]
        end = curve.end_pos()[axis]

        if abs(start - end) > 1e-9:
            # Start at the lower end
            curve.reversed = start > end
            continue

        # If the root lies flat to the axis, grow away from the end with fewer children
        fractions = [c.parent_frac for c in curves if c.parent == idx]
        if fractions:
            curve.reversed = (sum(fractions) / len(fractions)) < 0.5
        else:
            curve.reversed = False


def piece_random(piece, seed):
    """A stable random number in [0, 1) for a piece.

    Keyed on the source polygon and the piece number rather than the index in
    the list, so the same stroke keeps its value when curves are added or
    removed elsewhere in the mesh.
    """
    return random.Random(seed * 1000003 + piece.entry * 7919
                         + piece.piece * 131).random()


def _assign_timing(curves, order, timing, delay, variation=0.0, seed=0):
    """Assign birth times.

    The rule: a child starts exactly when the growth front of its parent
    reaches its junction. delay pushes the start later, never earlier, so the
    rule is never violated. variation adds a further, per-piece random delay
    on top -- for children as a fraction of the parent's duration, for roots
    as a fraction of the longest duration, so a field of unconnected strokes
    starts staggered rather than all at once.
    """
    longest = max([max(c.length, 1e-9) for c in curves] + [1e-9])
    if timing == TIMING_NORMALIZED:
        longest = 1.0

    for idx in order:
        c = curves[idx]
        jitter = variation * piece_random(c, seed) if variation > 0.0 else 0.0

        if timing == TIMING_SIMULTANEOUS:
            c.duration = max(c.length, 1e-9)
            c.birth = jitter * longest
            continue

        if timing == TIMING_NORMALIZED:
            c.duration = 1.0
        else:
            c.duration = max(c.length, 1e-9)

        if c.parent is None:
            c.birth = jitter * longest
            continue

        parent = curves[c.parent]
        frac, arc = _attach_arc(parent, c.parent_frac)
        step = frac if timing == TIMING_NORMALIZED else arc
        c.birth = (parent.birth + step
                   + (max(0.0, delay) + jitter) * parent.duration)

    total = 0.0
    for c in curves:
        total = max(total, c.birth + c.duration)
    return max(total, 1e-9)


def build_tree(curves, tolerance=0.01, root_mode=ROOT_LOWEST, root_axis=1,
               timing=TIMING_ARCLENGTH, delay=0.0, hierarchy=True, grid=None,
               variation=0.0, seed=0):
    """Build the hierarchy and assign birth times. Returns the total duration.

    With hierarchy off every curve is its own root: nothing attaches to
    anything, nothing waits for anything, and all curves start at 0. Timing
    still applies, so Arc Length lets long curves take longer while
    Normalized makes them all finish together.
    """
    if not curves:
        return 1.0
    for c in curves:
        c.parent = None
        c.parent_frac = 0.0
        c.reversed = False
        c.depth = 0
        c.orphan = False

    if hierarchy:
        intended = _pick_roots(curves, root_mode, root_axis)
        roots = set(intended)
        _find_parents(curves, roots, tolerance, grid)
        _break_cycles(curves, roots)
    else:
        intended = set(c.index for c in curves)
        roots = set(intended)
    order = _assign_depth(curves, roots)

    for c in curves:
        c.orphan = c.is_root and c.index not in intended

    # Must happen before timing: the orientation of the root determines how
    # far the front has to travel to reach each child's junction.
    _orient_roots(curves, roots, root_axis)

    return _assign_timing(curves, order, timing, delay, variation, seed)


def grows_from_start(curve, direction):
    """True if the growth front starts at fraction 0 and runs towards 1."""
    return (direction == DIR_TO_ROOT) == curve.reversed


def effective_birth(curve, total, direction=DIR_FROM_ROOT):
    """Birth time on the running clock. Growing towards the root mirrors it."""
    if direction == DIR_TO_ROOT:
        return total - (curve.birth + curve.duration)
    return curve.birth


def progress(curve, growth, total, direction=DIR_FROM_ROOT):
    """Visible fraction of the curve, 0..1.

    growth must already be eased. Applying the easing here, per curve, would
    put every curve on its own distorted time axis and a child would no longer
    start exactly when its parent's front arrives.
    """
    birth = effective_birth(curve, total, direction)
    t = (growth * total - birth) / max(curve.duration, 1e-9)
    return min(max(t, 0.0), 1.0)


def mapped_fraction(vertex_frac, local, from_start):
    """Where a point at arc length fraction vertex_frac ends up when the curve
    has grown to 'local'. The whole sequence is mapped onto the section that
    has grown so far; at local = 1 the mapping is the identity.
    """
    if from_start:
        return vertex_frac * local
    return 1.0 - (1.0 - vertex_frac) * local


def segment_count(piece, segments, segment_length=0.0):
    """How many segments a piece gets.

    By count: its share of the source polygon's segment budget, proportional
    to arc length. By length (segment_length > 0): as many as fit its arc
    length, so a long trunk and a short twig get the same density. At least
    one either way.
    """
    if segment_length > 0.0:
        return max(1, int(round(piece.length / segment_length)))
    span = max(piece.span_hi - piece.span_lo, 0.0)
    return max(1, int(round(segments * span)))


def polyline_fractions(piece, local, direction, segments, mode=GROW_STRETCH,
                       tail=0.0, segment_length=0.0):
    """Curve fractions of the output points at progress local, in curve order.

    This is the core of the stable solution: the meshop no longer moves curve
    vertices around. It builds a separate polyline per piece whose points
    always lie exactly on the sampled curve. The result at any Growth value is
    therefore a true sub-section of the input curve, and there is no spline
    left that could take a different shape between displaced control points.

    The visible window on the piece runs from tail to local, both measured in
    growth progress (0 at the end the piece grows from). tail is the progress
    of a second, trailing front; 0 means nothing is erased behind the head.

    Stretch: a fixed number of points is spread over the window. The point
    count never changes, no segment ever has zero length, but every point
    slides along the curve as the window moves.

    Fixed: the points sit where they will be when the curve is finished and
    the fronts run through them. Points between the fronts never move; only
    the two end points do. The point count changes as fronts pass points.

    A window shorter than COLLAPSE_FRACTION -- a piece that has not started,
    or one the trail has completely erased -- is emitted as a sliver of that
    length at the head, so the polygon exists with a well-defined direction
    and the polygon count of the mesh stays put.
    """
    from_start = grows_from_start(piece, direction)
    count = segment_count(piece, segments, segment_length) + 1

    hi = min(max(local, COLLAPSE_FRACTION), 1.0)
    lo = min(max(tail, 0.0), hi - COLLAPSE_FRACTION)

    def to_curve(u):
        return u if from_start else 1.0 - u

    if mode != GROW_FIXED or (lo <= 0.0 and hi >= 1.0):
        fractions = [to_curve(lo + (hi - lo) * (i / float(count - 1)))
                     for i in range(count)]
    else:
        fixed = [i / float(count - 1) for i in range(count)]
        inside = [u for u in fixed if lo < u < hi]
        fractions = [to_curve(u) for u in [lo] + inside + [hi]]
    if not from_start:
        fractions.reverse()
    return fractions


def polyline_points(piece, fractions):
    """Positions for the fractions polyline_fractions produced."""
    return [piece.pos_at(f) for f in fractions]


# ---------------------------------------------------------------------------
# Weight maps
# ---------------------------------------------------------------------------

def tree_fraction(curve, frac):
    """Arc fraction measured from the junction with the parent.

    Independent of Direction: a point one third out along a branch has
    tree_fraction 1/3 whether the animation runs outwards or inwards. The
    structural maps use this so they look the same either way; only Age
    depends on the running direction.
    """
    return 1.0 - frac if curve.reversed else frac


class WeightContext(object):
    """Static per-tree numbers the weight maps are derived from.

    Depends on the hierarchy only, not on Growth, so it is built once and
    cached alongside the tree.
    """

    def __init__(self):
        self.children = {}       # index -> [(junction fraction on the parent, child index)]
        self.subtree = {}        # index -> arc length of this piece plus everything beyond it
        self.junction_arc = {}   # index -> arc length from the root to this piece's junction
        self.terminal = {}       # index -> True if the piece carries no children
        self.carried = {}        # index -> (sorted junction fractions, suffix sums of subtrees)
        self.max_subtree = 1.0
        self.max_arc = 1.0
        self.max_depth = 0

    def below(self, curve, u):
        """Arc length hanging off the point at tree fraction u: the rest of
        this piece plus every subtree attached beyond it. This is the quantity
        a trunk has to carry, which is what makes it the basis for taper.

        Children are kept sorted by junction with suffix sums, so this is one
        bisect instead of a loop over the children for every output point."""
        fractions, suffix = self.carried[curve.index]
        i = bisect.bisect_left(fractions, u)
        return (1.0 - u) * curve.length + suffix[i]


def weight_context(curves):
    """Collect the static numbers for the weight maps."""
    ctx = WeightContext()
    for c in curves:
        ctx.children[c.index] = []
    for c in curves:
        if c.parent is None:
            continue
        parent = curves[c.parent]
        ctx.children[parent.index].append(
            (tree_fraction(parent, c.parent_frac), c.index))

    # Deepest first, so every child is done before its parent needs it.
    for c in sorted(curves, key=lambda c: -c.depth):
        ctx.subtree[c.index] = c.length + sum(ctx.subtree[i]
                                              for _, i in ctx.children[c.index])
        ctx.terminal[c.index] = not ctx.children[c.index]

    # Shallowest first, so every parent is done before its child needs it.
    for c in sorted(curves, key=lambda c: c.depth):
        if c.parent is None:
            ctx.junction_arc[c.index] = 0.0
        else:
            parent = curves[c.parent]
            ctx.junction_arc[c.index] = (
                ctx.junction_arc[parent.index]
                + tree_fraction(parent, c.parent_frac) * parent.length)

    for c in curves:
        pairs = sorted(ctx.children[c.index])
        fractions = [u for u, _ in pairs]
        suffix = [0.0] * (len(pairs) + 1)
        for i in range(len(pairs) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + ctx.subtree[pairs[i][1]]
        ctx.carried[c.index] = (fractions, suffix)

    ctx.max_subtree = max([ctx.subtree[c.index] for c in curves] + [1e-9])
    ctx.max_arc = max([ctx.junction_arc[c.index] + c.length for c in curves]
                      + [1e-9])
    ctx.max_depth = max([c.depth for c in curves] + [0])
    return ctx


def polyline_weights(piece, fractions, local, direction, ctx, growth, total):
    """One weight value tuple per output point, in WEIGHT_MAPS order.

    fractions is what polyline_fractions produced, so the rows line up with
    the points whatever the grow mode. All five values stay inside 0..1 and
    are monotone where that makes sense, so a gradient downstream can reshape
    them without fighting the data.
    """
    from_start = grows_from_start(piece, direction)
    birth = effective_birth(piece, total, direction)
    duration = max(piece.duration, 1e-9)
    growth_time = growth * total
    order = (piece.depth / float(ctx.max_depth)) if ctx.max_depth else 0.0
    terminal = ctx.terminal[piece.index]
    junction_arc = ctx.junction_arc[piece.index]

    rows = []
    for here in fractions:
        # The structural maps describe the place a point occupies, so they
        # read the finished tree. Only age depends on how far growth has run.
        u = tree_fraction(piece, here)
        u_growth = here if from_start else 1.0 - here

        thickness = (ctx.below(piece, u) / ctx.max_subtree) ** (1.0 / PIPE_EXPONENT)
        age = (growth_time - (birth + u_growth * duration)) / total
        rows.append((
            min(max(thickness, 0.0), 1.0),
            min(max(age, 0.0), 1.0),
            order,
            u if terminal else 0.0,
            min(max((junction_arc + u * piece.length) / ctx.max_arc, 0.0), 1.0),
        ))
    return rows


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def nearest_gap(curves, index):
    """Exact distance from the ends of a curve to the nearest other curve.

    Tells you how large Attach Tolerance would have to be for this curve to
    find a parent. Returns (distance, other_curve).
    """
    curve = curves[index]
    ends = (curve.start_pos(), curve.end_pos())
    best = None
    for other in curves:
        if other.index == index or len(other.samples) < 2:
            continue
        for pos in ends:
            hit = closest_on_polyline(pos, other.samples)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = (hit[0], other.index)
    return best


def crossing_gap(curves, index):
    """Smallest distance between this curve and another one, anywhere.

    If this is clearly below nearest_gap, the curves cross in the middle
    without an end touching the neighbour.
    """
    curve = curves[index]
    if len(curve.samples) < 2:
        return None
    best = None
    for other in curves:
        if other.index == index or len(other.samples) < 2:
            continue
        gap = polyline_gap(curve.samples, other.samples)
        if gap is not None and (best is None or gap < best[0]):
            best = (gap, other.index)
    return best


def diagnose(curves, total, tolerance, timing, root_axis=1, max_lines=24):
    """Human readable report about the hierarchy that was detected."""
    lines = []
    orphans = [c for c in curves if c.orphan]
    roots = [c for c in curves if c.is_root and not c.orphan]
    shut = sum(1 for c in curves if c.closed)
    lines.append("%d curves (%d closed), %d intended root(s), "
                 "%d without a parent, total duration %.4f"
                 % (len(curves), shut, len(roots), len(orphans), total))

    types = {}
    for c in curves:
        types[c.type_name] = types.get(c.type_name, 0) + 1
    lines.append("curve types: %s (vertices per curve: %s)"
                 % (", ".join("%s x%d" % (k, v) for k, v in sorted(types.items())),
                    ", ".join(str(len(c.vertices)) for c in curves[:8])))
    lines.append("Root Axis = %s (value %d; 0 = X, 1 = Y, 2 = Z)"
                 % ("XYZ"[min(max(root_axis, 0), 2)], root_axis))

    marked = sum(1 for c in curves if c.marked)
    if marked == len(curves) and len(curves) > 1:
        lines.append("selection: all %d curves are in the root selection set, "
                     "which is not a choice. Root falls back to 'Lowest "
                     "Point'. Put only the root polygon in the set." % marked)
    elif marked:
        lines.append("selection: %d of %d curves marked" % (marked, len(curves)))
    else:
        lines.append("selection: no curve is in the root selection set (Root "
                     "Set names it; assign it with Select > Assign Selection "
                     "Set). Root falls back to 'Lowest Point'.")

    starts = set(round(c.birth, 6) for c in curves)
    if len(curves) > 1 and len(starts) == 1:
        lines.append("PROBLEM: all curves have the same birth time and "
                     "therefore grow simultaneously.")

    if orphans and len(orphans) == len(curves) - len(roots):
        lines.append("CAUSE: no curve other than the root found a parent. "
                     "They all start at 0.")
    elif orphans:
        lines.append("note: %d curves found no parent and start at 0."
                     % len(orphans))

    if timing == TIMING_SIMULTANEOUS:
        lines.append("note: Timing is set to 'Simultaneous'. All curves start "
                     "together there on purpose.")

    # On large scenes only a sample is measured: nearest_gap is
    # O(curves x samples) per orphan and diagnostics should not block work.
    probe = orphans[:16]
    gaps = sorted(g[0] for g in
                  (nearest_gap(curves, c.index) for c in probe) if g)
    if gaps:
        lines.append("gap from parentless curves to the nearest neighbour: "
                     "min %.4f m, max %.4f m (Attach Tolerance is %.4f m)"
                     % (gaps[0], gaps[-1], tolerance))
        if len(orphans) > len(probe):
            lines.append("(measured the first %d of %d parentless curves)"
                         % (len(probe), len(orphans)))
        above = [g for g in gaps if g > tolerance]
        if above:
            suggestion = above[0] * 1.05
            would_attach = sum(1 for g in gaps if g <= suggestion)
            lines.append("SUGGESTION: raise Attach Tolerance to %.4f m, that "
                         "connects %d of the %d parentless curves."
                         % (suggestion, would_attach, len(gaps)))
        else:
            reasons = []
            shut = [c for c in orphans if c.closed]
            if shut:
                reasons.append("%d of them count as closed curves and so look "
                               "for no parent at all" % len(shut))
            if not reasons:
                reasons.append("they may sit so close to several curves that "
                               "the split at the crossing leaves them no end "
                               "on the tree")
            lines.append("the tolerance is large enough, so the curves do "
                         "touch. " + "; ".join(reasons) + ".")

    # Do the curves cross without touching with an end?
    for c in probe[:8]:
        ends = nearest_gap(curves, c.index)
        cross = crossing_gap(curves, c.index)
        if ends is None or cross is None:
            continue
        if cross[0] < ends[0] * 0.5 and cross[0] <= tolerance * 4.0:
            lines.append("CROSSING: curve #%d comes within %.4f m of curve #%d "
                         "at its middle, but its ends are %.4f m away. Raise "
                         "Attach Tolerance above the crossing distance so the "
                         "split can turn it into a node."
                         % (c.index, cross[0], cross[1], ends[0]))

    for c in curves:
        if not c.is_root:
            continue
        start = c.end_pos() if c.reversed else c.start_pos()
        lines.append("root #%d starts growing at (%.3f, %.3f, %.3f)%s, "
                     "%d children"
                     % (c.index, start[0], start[1], start[2],
                        " (curve flipped)" if c.reversed else "",
                        sum(1 for k in curves if k.parent == c.index)))

    lines.append("curves in detail:")
    for c in curves[:max_lines]:
        if c.is_root:
            label = "NO PARENT" if c.orphan else "ROOT     "
            extra = ""
            gap = nearest_gap(curves, c.index) if c.orphan else None
            if gap is not None:
                extra = ", nearest curve #%d at %.4f m" % (gap[1], gap[0])
            lines.append("  #%d %s length %.4f  birth %.3f  duration %.3f%s"
                         % (c.index, label, c.length, c.birth, c.duration, extra))
        else:
            lines.append("  #%d parent %d at %.1f%%  depth %d  length %.4f  "
                         "birth %.3f  duration %.3f%s"
                         % (c.index, c.parent, c.parent_frac * 100.0,
                            c.depth, c.length, c.birth, c.duration,
                            "  flipped" if c.reversed else ""))
    for c in curves[:max_lines]:
        lines.append("  #%d %s/%s  span %.2f..%.2f of source polygon %d"
                     % (c.index, c.type_name, c.sampling, c.span_lo, c.span_hi,
                        c.entry))
    if len(curves) > max_lines:
        lines.append("  ... %d more" % (len(curves) - max_lines))
    return lines


def _orphan_cuts(curves, tolerance, grid=None):
    """Cuts for orphans that touch a connected curve at its middle.

    When splitting, only the shorter of two curves is cut so a parent branch
    stays intact. But if the root choice works out such that the uncut curve
    becomes the child, it has no end on the tree and stays parentless. Those
    curves are cut after the fact.

    Exactly ONE cut per orphan, at the contact with the curve closest to the
    root. One cut is enough to give it two ends on the tree. Cutting at every
    contact would shatter a trunk that is only an orphan because of an
    unlucky root choice into a pile of short pieces.
    """
    if grid is None:
        grid = SampleGrid(curves, tolerance)
    points = {}
    for orphan in curves:
        if not orphan.orphan or orphan.closed or len(orphan.samples) < 2:
            continue

        near = set()
        for pos in orphan.samples:
            near |= grid.candidates(pos, orphan.index)

        best = None
        for index in near:
            other = curves[index]
            if other.orphan:
                continue
            for frac, _, dist in _contacts(orphan, other, tolerance, grid):
                if not (tolerance < frac * orphan.length
                        < orphan.length - tolerance):
                    continue
                key = (other.depth, dist, other.index)
                if best is None or key < best[0]:
                    best = (key, frac)
        if best is not None:
            points[orphan.index] = [best[1]]
    return points


def prepare(curves, tolerance=0.01, root_mode=ROOT_LOWEST, root_axis=1,
            timing=TIMING_ARCLENGTH, delay=0.0, hierarchy=True,
            variation=0.0, seed=0):
    """Split and build the tree, including the follow-up cut for orphans.

    Splitting always happens: where two curves touch, there is a node.
    Returns (pieces, total_duration, number_of_curves_split).

    With hierarchy off nothing is split and nothing is attached; each curve
    is handed back as one piece that grows on its own.
    """
    def build(pieces, grid=None):
        return build_tree(pieces, tolerance=tolerance, root_mode=root_mode,
                          root_axis=root_axis, timing=timing, delay=delay,
                          hierarchy=hierarchy, grid=grid,
                          variation=variation, seed=seed)

    if not hierarchy:
        pieces = [_clone_piece(c, 0.0, 1.0, i, c.source, 0)
                  for i, c in enumerate(curves)]
        return pieces, build(pieces), 0

    pieces, count = split_at_crossings(curves, tolerance)
    # One grid serves the parent search and the orphan pass; the pieces do
    # not change in between.
    grid = SampleGrid(pieces, tolerance)
    total = build(pieces, grid)

    extra = _orphan_cuts(pieces, tolerance, grid)
    if extra:
        pieces, extra_cuts = _apply_cuts(pieces, extra, tolerance)
        count += extra_cuts
        total = build(pieces)
    return pieces, total, count


# ---------------------------------------------------------------------------
# Map pass-through: values at the control points onto the output points
# ---------------------------------------------------------------------------

def interp_vertex_values(piece, fractions, value_of, has_value):
    """Map values at the control points, linearly onto the piece's output points.

    piece.vertices holds (vertex_id, fraction 0..1 within the piece), already
    converted to the piece by _clone_piece. fractions are the piece fractions
    of the output points (polyline_fractions). value_of / has_value: dicts
    vertex_id -> tuple or bool. Control points without a value are not used as
    support; outside the supports values are clamped. Without a single value:
    None. No lx, no numpy -- testable like the rest of the module.
    """
    nodes = sorted((frac, value_of[vid]) for vid, frac in piece.vertices
                   if has_value.get(vid))
    if not nodes:
        return None
    xs = [n[0] for n in nodes]
    dim = len(nodes[0][1])
    rows = []
    for f in fractions:
        i = bisect.bisect_right(xs, f)
        if i <= 0:
            rows.append(tuple(nodes[0][1]))
        elif i >= len(nodes):
            rows.append(tuple(nodes[-1][1]))
        else:
            (x0, v0), (x1, v1) = nodes[i - 1], nodes[i]
            u = 0.0 if x1 <= x0 else (f - x0) / (x1 - x0)
            rows.append(tuple(v0[c] + u * (v1[c] - v0[c]) for c in range(dim)))
    return rows


def interp_fraction_values(node_fracs, values, has, u_list):
    """Like interp_vertex_values, but with directly given supports:
    node_fracs = fraction per control point ON THE SOURCE CURVE (entry order),
    values/has parallel to it. u_list are source fractions of the output
    points (span_lo + f * (span_hi - span_lo)).

    The map pass-through reads through this function: the supports come
    fresh from entry['vertices'] in every evaluation, never from the
    hierarchy cache -- its pieces carry vertex IDs from the time the cache was
    built, and point IDs are NOT stable between two evaluations of the same
    mesh op (that caused flickering thickness).
    """
    nodes = sorted((f, v) for f, v, ok in zip(node_fracs, values, has) if ok)
    if not nodes:
        return None
    xs = [n[0] for n in nodes]
    dim = len(nodes[0][1])
    rows = []
    for u in u_list:
        i = bisect.bisect_right(xs, u)
        if i <= 0:
            rows.append(tuple(nodes[0][1]))
        elif i >= len(nodes):
            rows.append(tuple(nodes[-1][1]))
        else:
            (x0, v0), (x1, v1) = nodes[i - 1], nodes[i]
            w = 0.0 if x1 <= x0 else (u - x0) / (x1 - x0)
            rows.append(tuple(v0[c] + w * (v1[c] - v0[c]) for c in range(dim)))
    return rows


def chord_fractions(positions):
    """Fraction 0..1 per control point along the chord length (like
    scene_reader.chord_interp): a stable approximation of the curve
    parameters, identical in every evaluation."""
    total, acc, out = 0.0, [0.0], None
    for a, b in zip(positions[:-1], positions[1:]):
        total += dist2(a, b) ** 0.5
        acc.append(total)
    if total <= 0.0:
        return [0.0] * len(positions)
    return [a / total for a in acc]
