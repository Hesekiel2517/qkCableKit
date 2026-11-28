# -*- coding: utf-8 -*-
"""Automatic pins, built for CAD scenes. No lx import.

Transform convention: row vectors, p_world = p_local @ M3 + pos.

Rules:
  1. Small parts first. Candidates are checked by ascending bounding box
     volume. If the box of a SMALL part (diagonal below half the cable
     length) contains the cable end, that part is the pin -- the clamp beats
     the housing even if the end lies in both boxes.
  2. Otherwise the distance to the part's surface decides, with a tolerance
     (sampled surface points near the end, nearest vertex as a fallback).
  3. The whole inserted piece is pinned: all particles from the end on that
     lie inside the part's box, at most ten radii deep, at least two. The
     exit direction then comes out right by itself.
"""

import numpy as np

from . import quat


def safe_inv(M):
    """Inverse of a 3x3 world matrix. CAD scenes contain parts with scale 0 on
    one axis (flattened helper geometry, hidden variants); their matrix is
    singular. Then the pseudo-inverse is used -- callers skip such parts
    beforehand anyway (is_degenerate)."""
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M)


def is_degenerate(M):
    """True if the matrix maps a volume to (almost) zero."""
    M = np.asarray(M, dtype=float)
    if not np.all(np.isfinite(M)):
        return True
    scale = np.linalg.norm(M, axis=1)
    if np.any(scale < 1e-9):
        return True
    return abs(np.linalg.det(M / scale[:, None])) < 1e-6


class Candidate(object):
    """A possible pin partner. load_points() returns the vertices in local
    space as an (n,3) array or None and is only called when needed."""

    def __init__(self, name, bbox_min, bbox_max, M3, pos, load_points=None):
        self.name = name
        self.bbox_min = np.asarray(bbox_min, dtype=float)
        self.bbox_max = np.asarray(bbox_max, dtype=float)
        self.M3 = np.asarray(M3, dtype=float)
        self.pos = np.asarray(pos, dtype=float)
        self.load_points = load_points
        self.inv = safe_inv(self.M3)

    def to_local(self, P):
        return (np.atleast_2d(P) - self.pos) @ self.inv

    def to_world(self, P):
        return np.atleast_2d(P) @ self.M3 + self.pos

    def inside(self, P_world, margin):
        loc = self.to_local(P_world)
        # margin is a world-space measure; convert roughly for scaled items.
        scale = max(np.linalg.norm(self.M3, axis=1).mean(), 1e-12)
        m = margin / scale
        return np.all((loc >= self.bbox_min - m) & (loc <= self.bbox_max + m), axis=1)

    @property
    def diagonal_world(self):
        corners = self.to_world(np.array([self.bbox_min, self.bbox_max]))
        return float(np.linalg.norm(corners[1] - corners[0]))

    @property
    def volume(self):
        return float(np.prod(np.maximum(self.bbox_max - self.bbox_min, 1e-9)))


class Pin(object):
    def __init__(self, candidate, particles, local_points, how):
        self.candidate = candidate
        self.particles = particles          # particle indices, from the end inward
        self.local_points = local_points    # their positions in the part's space
        self.how = how                      # plain text for the log


def find_pin(rod_ids, x_world, radius, cable_length, candidates, tolerance,
             forced=False, system_length=None):
    """Find the pin for the end rod_ids[0] (rod_ids runs from the end inward).

    forced: the candidates are a list chosen by the user. Then there is no
    tolerance -- the end goes to the nearest part of the list.
    """
    end = x_world[rod_ids[0]]
    chosen, how, by_box = None, "", False
    # "Small" is measured against the whole cable system, not the single wire:
    # in a branched cable every wire is short, but the part is not large.
    small_limit = 0.5 * max(cable_length, system_length or 0.0)
    ordered = sorted(candidates, key=lambda c: c.volume)
    if forced:
        best = None
        for c in ordered:
            loc = c.to_local(end)[0]
            gap = np.maximum(np.maximum(c.bbox_min - loc, loc - c.bbox_max), 0.0)
            d = float(np.linalg.norm(gap @ c.M3))
            if best is None or d < best[0] - 1e-9:
                best = (d, c)
        if best is not None:
            chosen, by_box = best[1], True
            how = "from the pin list, %.1f mm from its box" % (1e3 * best[0])
    else:
        for c in ordered:
            if c.diagonal_world < small_limit and c.inside(end, tolerance + radius)[0]:
                chosen, how, by_box = c, "end lies in the box of the small part", True
                break
    if chosen is None:
        # Rule 2: distance to the SURFACE. The nearest vertex alone fails on
        # large faces (an end in the middle of a cube face can be far from
        # every corner). load_surface returns sampled surface points near the
        # end; load_points remains the fallback.
        reach = tolerance + 2.0 * radius
        best = None
        for c in ordered:
            if not c.inside(end, reach)[0]:
                continue
            pts_w, kind = None, ""
            surface = getattr(c, "load_surface", None)
            if surface is not None:
                pts_w, kind = surface(end, reach), "surface"
            if (pts_w is None or not len(pts_w)) and c.load_points is not None:
                raw = c.load_points()
                if raw is not None and len(raw):
                    pts_w, kind = c.to_world(raw), "nearest vertex"
            if pts_w is None or not len(pts_w):
                continue
            d = float(np.min(np.linalg.norm(pts_w - end, axis=1)))
            if d <= reach and (best is None or d < best[0]):
                best = (d, c, kind)
        if best is not None:
            chosen = best[1]
            how = "%s %.1f mm away" % (best[2], 1e3 * best[0])
    if chosen is None:
        return None

    # Inserted piece: contiguous from the end, inside the box, capped at ten
    # radii AND 15 % of the cable length. Only if the part was chosen by its
    # box: the box of a large part (rule 2) easily contains the whole cable,
    # which would pin almost everything.
    ids = np.asarray(rod_ids)
    pts = x_world[ids]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = 2
    if by_box:
        cap = min(10.0 * radius, 0.15 * cable_length)
        inside = chosen.inside(pts, radius)
        n = 0
        while n < len(ids) and inside[n] and arc[n] <= cap:
            n += 1
    n = min(max(n, 2), max(len(ids) // 3, 2), len(ids) - 1)
    picked = ids[:n]
    return Pin(chosen, picked, chosen.to_local(x_world[picked]),
               "%s, %d particle(s) (%.1f mm) pinned" % (how, n, 1e3 * arc[n - 1]))


def apply_pins(s, pins):
    """Fix the particles and the segments BETWEEN pinned particles.
    Returns, per pin, the segment indices and their quaternions."""
    out = []
    for pin in pins:
        members = set(int(i) for i in pin.particles)
        for i in members:
            s.pin_particle(i)
        segs = [j for j, (a, b) in enumerate(s.seg) if a in members and b in members]
        for j in segs:
            s.pin_segment(j)
        out.append((np.array(segs, dtype=np.intp), s.q[segs].copy()))
    return out


def make_pose_fn(pins, pin_segments, poses_by_pin, n_samples, rest_index=-1):
    """pose_fn(s, p) for driver.bake. poses_by_pin[i] is a list of (M3, pos)
    per sample; rest_index is the sample the cable was drawn in."""
    inv_open = [safe_inv(poses_by_pin[i][rest_index][0]) for i in range(len(pins))]

    def pose_fn(s, p):
        # p may lie between two samples (substeps for fast motion): matrix
        # and position are blended linearly. For the small angles between
        # neighbouring samples that is rigid enough; the quaternion is
        # extracted cleanly from the blended matrix by Gram-Schmidt.
        f = min(max(p * n_samples, 0.0), float(n_samples))
        k = min(int(f), n_samples - 1) if n_samples > 0 else 0
        u = f - k
        for i, pin in enumerate(pins):
            (Ma, pa), (Mb, pb) = poses_by_pin[i][k], poses_by_pin[i][min(k + 1, n_samples)]
            M3, pos = Ma + u * (Mb - Ma), pa + u * (pb - pa)
            s.x[pin.particles] = pin.local_points @ M3 + pos
            segs, q_open = pin_segments[i]
            if len(segs):
                q_rel = quat.from_matrix((inv_open[i] @ M3).T)
                rq = np.repeat(q_rel[None, :], len(segs), axis=0)
                s.q[segs] = quat.normalize(quat.mul(rq, q_open))
    return pose_fn


def _graph_distance(s, sources):
    """Arc length distance of every particle to the nearest source (Dijkstra)."""
    import heapq
    nbr = [[] for _ in range(s.n_particles)]
    for (a, b), l in zip(s.seg, s.l):
        nbr[a].append((b, l))
        nbr[b].append((a, l))
    dist = np.full(s.n_particles, np.inf)
    heap = []
    for i in sources:
        dist[i] = 0.0
        heapq.heappush(heap, (0.0, int(i)))
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j, l in nbr[i]:
            if d + l < dist[j]:
                dist[j] = d + l
                heapq.heappush(heap, (dist[j], j))
    return dist


def make_goal_targets(s, pins, poses_by_pin, rest_index, delta, n_samples):
    """target_fn(k) for driver.bake.

    The morph offset `delta` (P,3) is given in the DRAWN pose ("move this
    piece 2 cm to the left") and travels with the cable: every particle is
    carried along with the rigid motions of the pins, weighted by arc length
    distance (closer = stronger), and the offset rotates with it. Nobody has
    to move the cable end in the morph to the closed lid first.
    """
    P = s.n_particles
    if not pins:
        return lambda k: s.x_rest + delta
    w = np.zeros((len(pins), P))
    for b, pin in enumerate(pins):
        d = _graph_distance(s, pin.particles)
        w[b] = 1.0 / (d + 1e-6)
    w[:, ~np.isfinite(w).all(axis=0)] = 0.0
    w /= np.maximum(w.sum(axis=0), 1e-30)[None, :]
    inv_rest = [safe_inv(poses_by_pin[b][rest_index][0]) for b in range(len(pins))]
    p_rest = [poses_by_pin[b][rest_index][1] for b in range(len(pins))]

    def target_fn(kf):
        f = min(max(kf, 0.0), float(n_samples))
        k = min(int(f), n_samples - 1) if n_samples > 0 else 0
        u = f - k
        out = np.zeros((P, 3))
        for b in range(len(pins)):
            (Ma, pa), (Mb, pb) = poses_by_pin[b][k], poses_by_pin[b][min(k + 1, n_samples)]
            M3, pos = Ma + u * (Mb - Ma), pa + u * (pb - pa)
            A = inv_rest[b] @ M3
            moved = (s.x_rest - p_rest[b]) @ A + pos + delta @ A
            out += w[b][:, None] * moved
        return out
    return target_fn
