# -*- coding: utf-8 -*-
"""Cache file .qkcable. No lx import.

One file holds the topology AND every pose. For playback the mesh op needs
neither the drawn curves nor the colliders.

Layout, little endian:

    Header     4s  magic 'QKCB'
               5I  version, particles P, segments S, rods R, samples N
    Parameters 2d  driver value at start, driver value at end
               I   mode (0 = time, 1 = driver)
               32s input hash
    Topology   per rod: I count, then count * I particle indices
    Radii      P * f
    Poses      N * P * 3 f   (local space of the cable item)
    Frames     I flag, then N * S * 4 f if flag = 1
    Notes      I length, then UTF-8 (bake summary)
    Times      I flag, then N d  (seconds per sample; version 2 and up)
    Sources    I flag, then I number of source curves at bake time and R i
               (source index per rod, -1 = unknown; version 3 and up)

The source index counts in the order of meshio.read_polygons (the curve
polygons of the cable mesh), not in the order of the CurveGroup.

Frames: q = (w, x, y, z) per sample and segment. From version 3 on they are in
the LOCAL space of the cable item, like the poses. Versions 1 and 2 stored
world quaternions; the op derives no normals from those (they would only be
right for an unrotated item). Segments are contiguous per rod (graph.build):
rod r owns segments sum(len(rods[j]) - 1 for j < r) ... + len(rods[r]) - 2.
"""

import os
import struct

import numpy as np

from . import quat

MAGIC = b"QKCB"
VERSION = 3      # 3: source per rod, local frames. 2: times per sample.


class Cache(object):
    def __init__(self):
        self.rods = []                 # list of int arrays (particle indices)
        self.radius = None             # (P,)
        self.poses = None              # (N, P, 3) float32
        self.frames = None             # (N, S, 4) float32 or None
        self.driver_min = 0.0
        self.driver_max = 1.0
        self.mode = 0
        self.input_hash = b""
        self.notes = ""
        self.times = None              # (N,) seconds per sample, for Input = Timeline
        self.rod_source = None         # (R,) source curve per rod, -1 = unknown
        self.n_sources = 0             # number of curve polygons at bake time
        self.version = VERSION         # when read: version of the file

    @property
    def n_samples(self):
        return self.poses.shape[0]


def write(path, cache):
    """Write to a temporary file first, then rename: an aborted run leaves
    the last valid cache untouched."""
    poses = np.ascontiguousarray(cache.poses, dtype="<f4")
    N, P, _ = poses.shape
    frames = cache.frames
    S = 0 if frames is None else frames.shape[1]
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<5I", VERSION, P, S, len(cache.rods), N))
        fh.write(struct.pack("<2dI", cache.driver_min, cache.driver_max,
                             int(cache.mode)))
        fh.write((cache.input_hash or b"")[:32].ljust(32, b"\0"))
        for ids in cache.rods:
            ids = np.asarray(ids, dtype="<u4")
            fh.write(struct.pack("<I", ids.shape[0]))
            fh.write(ids.tobytes())
        fh.write(np.ascontiguousarray(cache.radius, dtype="<f4").tobytes())
        fh.write(poses.tobytes())
        if frames is None:
            fh.write(struct.pack("<I", 0))
        else:
            fh.write(struct.pack("<I", 1))
            fh.write(np.ascontiguousarray(frames, dtype="<f4").tobytes())
        text = (cache.notes or "").encode("utf-8")
        fh.write(struct.pack("<I", len(text)))
        fh.write(text)
        if cache.times is None:
            fh.write(struct.pack("<I", 0))
        else:
            fh.write(struct.pack("<I", 1))
            fh.write(np.ascontiguousarray(cache.times, dtype="<f8").tobytes())
        src = cache.rod_source
        if src is None:
            fh.write(struct.pack("<I", 0))
        else:
            src = np.asarray(src, dtype="<i4")
            if src.shape != (len(cache.rods),):
                raise ValueError("rod_source has %d entries, there are %d rods"
                                 % (src.size, len(cache.rods)))
            fh.write(struct.pack("<2I", 1, int(cache.n_sources)))
            fh.write(src.tobytes())
    os.replace(tmp, path)


def read(path):
    """Read a cache file. Raises ValueError for anything that does not fit;
    the caller (the mesh op) catches it and passes the curves through."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != MAGIC:
        raise ValueError("not a .qkcable file")
    off = 4
    version, P, S, R, N = struct.unpack_from("<5I", data, off)
    off += 20
    if version not in (1, 2, VERSION):
        raise ValueError("cache version %d, expected at most %d" % (version, VERSION))
    c = Cache()
    c.version = version
    c.driver_min, c.driver_max, c.mode = struct.unpack_from("<2dI", data, off)
    off += 20
    c.input_hash = data[off:off + 32]
    off += 32
    for _ in range(R):
        (n,) = struct.unpack_from("<I", data, off)
        off += 4
        c.rods.append(np.frombuffer(data, dtype="<u4", count=n,
                                    offset=off).astype(np.intp))
        off += 4 * n
    c.radius = np.frombuffer(data, dtype="<f4", count=P, offset=off).copy()
    off += 4 * P
    c.poses = np.frombuffer(data, dtype="<f4", count=N * P * 3,
                            offset=off).reshape(N, P, 3).copy()
    off += 12 * N * P
    (has_frames,) = struct.unpack_from("<I", data, off)
    off += 4
    if has_frames:
        c.frames = np.frombuffer(data, dtype="<f4", count=N * S * 4,
                                 offset=off).reshape(N, S, 4).copy()
        off += 16 * N * S
    (n_text,) = struct.unpack_from("<I", data, off)
    off += 4
    c.notes = data[off:off + n_text].decode("utf-8", "replace")
    off += n_text
    if version >= 2 and off + 4 <= len(data):
        (has_times,) = struct.unpack_from("<I", data, off)
        off += 4
        if has_times:
            c.times = np.frombuffer(data, dtype="<f8", count=N, offset=off).copy()
            off += 8 * N
    if version >= 3 and off + 4 <= len(data):
        (has_src,) = struct.unpack_from("<I", data, off)
        off += 4
        if has_src:
            (c.n_sources,) = struct.unpack_from("<I", data, off)
            off += 4
            c.rod_source = np.frombuffer(data, dtype="<i4", count=R, offset=off).astype(int)
    return c


# -- Playback -----------------------------------------------------------------

def progress_from_driver(value, driver_min, driver_max):
    """p = clamp((d - d0) / (d1 - d0), 0, 1) with d0/d1 the driver values at
    the start and end frame of the bake."""
    span = driver_max - driver_min
    if abs(span) < 1e-12:
        return 0.0
    return min(max((value - driver_min) / span, 0.0), 1.0)


def progress_from_time(cache, t):
    """Progress at scene time t. The times per sample are monotonic, rising
    or falling (the start frame may lie after the end frame). In driver mode
    they are uneven, hence the table instead of a straight line. Without
    times in the cache (version 1): None."""
    times = cache.times
    if times is None or len(times) < 2:
        return None
    p = np.linspace(0.0, 1.0, len(times))
    if times[-1] < times[0]:
        times, p = times[::-1], p[::-1]
    return float(np.interp(t, times, p))


HOLD, LOOP, PINGPONG = 0, 1, 2


def wrap_time(t, t_start, t_end, before=HOLD, after=HOLD):
    """Map a scene time outside the baked range into the range.

    Hold: hold the first or last sample.
    Loop: repeat the range (jumps at the seam if start and end of the
          animation do not match).
    Ping-Pong: back and forth, without a jump.
    Set separately for before the start and after the end. Start and end may
    be swapped (start frame after end frame)."""
    lo, hi = min(t_start, t_end), max(t_start, t_end)
    span = hi - lo
    if span <= 0.0 or lo <= t <= hi:
        return t
    mode = before if (t < lo) == (t_start <= t_end) else after
    if mode == HOLD:
        return min(max(t, lo), hi)
    u = (t - lo) % (2.0 * span if mode == PINGPONG else span)
    if mode == PINGPONG and u > span:
        u = 2.0 * span - u
    return lo + u


def interpolate(cache, p):
    """Particle positions (P,3) at progress p in [0,1]: Catmull-Rom across
    the samples, linear at the ends."""
    poses = cache.poses
    n = poses.shape[0] - 1
    if n <= 0:
        return poses[0].astype(float)
    p = min(max(float(p), 0.0), 1.0)
    f = p * n
    k = min(int(f), n - 1)
    u = f - k
    x1, x2 = poses[k].astype(float), poses[k + 1].astype(float)
    if k == 0 or k + 2 > n:
        return x1 + u * (x2 - x1)
    x0, x3 = poses[k - 1].astype(float), poses[k + 2].astype(float)
    return 0.5 * (2.0 * x1 + (x2 - x0) * u
                  + (2.0 * x0 - 5.0 * x1 + 4.0 * x2 - x3) * u * u
                  + (3.0 * x1 - x0 - 3.0 * x2 + x3) * u * u * u)


def _refine(points, radii, detail):
    """In-between points by Catmull-Rom. The curve still passes through every
    particle; `detail` pieces per segment. Radii linear."""
    n = len(points)
    if detail <= 1 or n < 3:
        return points, radii
    ext = np.concatenate([[2 * points[0] - points[1]], points, [2 * points[-1] - points[-2]]])
    u = (np.arange(detail) / float(detail))[None, :, None]
    p0, p1, p2, p3 = ext[:-3, None], ext[1:-2, None], ext[2:-1, None], ext[3:, None]
    seg = 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                 + (3 * p1 - p0 - 3 * p2 + p3) * u * u * u)
    out = np.concatenate([seg.reshape(-1, 3), points[-1:]], axis=0)
    ur = (np.arange(detail) / float(detail))[None, :]
    rad = (radii[:-1, None] * (1 - ur) + radii[1:, None] * ur).reshape(-1)
    return out, np.concatenate([rad, radii[-1:]])


def rod_radii(cache):
    """Radius per rod point. At the shared particle of a junction the cache
    stores the largest radius (graph.build: the sheath wins). For the output
    each rod uses the radius of its neighbouring point there; otherwise every
    wire would start with the sheath radius and _refine would stretch that
    into a funnel over the whole first segment when Output Detail > 1."""
    counts = np.bincount(np.concatenate([np.asarray(ids) for ids in cache.rods]),
                         minlength=len(cache.radius))
    out = []
    for ids in cache.rods:
        rad = cache.radius[ids].astype(float).copy()
        if len(ids) > 1:
            if counts[ids[0]] > 1:
                rad[0] = rad[1]
            if counts[ids[-1]] > 1:
                rad[-1] = rad[-2]
        out.append(rad)
    return out


def polylines(cache, p, detail=1, x=None):
    """List of (positions (n,3), radii (n,)) per rod, ready to write.
    x: particles already interpolated (saves a second interpolation)."""
    if x is None:
        x = interpolate(cache, p)
    return [_refine(x[ids], rad, int(detail))
            for ids, rad in zip(cache.rods, rod_radii(cache))]


# -- Material frames -----------------------------------------------------------

def frames_to_local(frames, mats):
    """World quaternions per sample into the local space of the cable item.

    frames (N, S, 4) in world space; mats: per sample the 3x3 of the cable
    item in row convention (p_world = p_local @ M + pos). The rotation in
    column convention is M.T; from_matrix removes any scaling by
    Gram-Schmidt. q_local = conj(q_item) * q_world."""
    out = np.empty(frames.shape, dtype=float)
    for k, M in enumerate(mats):
        qi = quat.from_matrix(np.asarray(M, dtype=float).T)[None, :]
        qc = np.repeat(quat.conj(qi), frames.shape[1], axis=0)
        out[k] = quat.normalize(quat.mul(qc, frames[k].astype(float)))
    return out.astype(np.float32)


def rod_segment_offsets(cache):
    """First segment per rod, or None if rods and frames do not match."""
    if cache.frames is None:
        return None
    counts = [len(ids) - 1 for ids in cache.rods]
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(int)
    if offs[-1] != cache.frames.shape[1]:
        return None
    return offs


def interpolate_frames(cache, p):
    """Quaternions (S, 4) at progress p: nlerp between the two neighbouring
    samples with sign alignment, then normalized."""
    fr = cache.frames
    n = fr.shape[0] - 1
    if n <= 0:
        return quat.normalize(fr[0].astype(float))
    p = min(max(float(p), 0.0), 1.0)
    f = p * n
    k = min(int(f), n - 1)
    u = f - k
    a, b = fr[k].astype(float), fr[k + 1].astype(float)
    sign = np.where(np.einsum("ij,ij->i", a, b) < 0.0, -1.0, 1.0)
    return quat.normalize((1.0 - u) * a + u * sign[:, None] * b)


def _orthonormal(n, t):
    """Orthogonalize n against the tangent t and normalize, row by row.
    Degenerate (n parallel to t): returned normalized but otherwise unchanged."""
    tt = np.einsum("ij,ij->i", t, t)
    ok = tt > 1e-30
    proj = np.zeros(len(n))
    proj[ok] = np.einsum("ij,ij->i", n[ok], t[ok]) / tt[ok]
    m = n - proj[:, None] * t
    ln = np.linalg.norm(m, axis=1)
    bad = ln < 1e-9
    m[bad] = n[bad]
    ln[bad] = np.maximum(np.linalg.norm(n[bad], axis=1), 1e-30)
    return m / ln[:, None]


def _tangents(x):
    """Point tangents of a polyline: central difference, one-sided at the ends."""
    t = np.empty_like(x)
    if len(x) < 2:
        t[:] = 0.0
        return t
    t[1:-1] = x[2:] - x[:-2]
    t[0] = x[1] - x[0]
    t[-1] = x[-1] - x[-2]
    return t


def frame_normals(cache, p, detail=1, x=None):
    """Normal d1 = q * (1, 0, 0) per output point, a list per rod matching
    polylines(cache, p, detail). None if the cache has no matching frames.

    Per particle: mean of the two adjacent segments, orthogonalized against
    the point tangent. With detail > 1: linear between the particles and
    orthogonalized against the tangent of the refined curve."""
    offs = rod_segment_offsets(cache)
    if offs is None:
        return None
    if x is None:
        x = interpolate(cache, p)
    q = interpolate_frames(cache, p)
    d1 = quat.rotate(q, np.tile([[1.0, 0.0, 0.0]], (q.shape[0], 1)))
    detail = int(detail)
    out = []
    for r, ids in enumerate(cache.rods):
        seg = d1[offs[r]:offs[r + 1]]
        pts = x[ids]
        n = np.empty((len(ids), 3))
        n[0], n[-1] = seg[0], seg[-1]
        if len(ids) > 2:
            n[1:-1] = 0.5 * (seg[:-1] + seg[1:])
        n = _orthonormal(n, _tangents(pts))
        if detail > 1 and len(ids) >= 3:
            u = (np.arange(detail) / float(detail))[None, :, None]
            fine = (n[:-1, None] * (1.0 - u) + n[1:, None] * u).reshape(-1, 3)
            fine = np.concatenate([fine, n[-1:]], axis=0)
            fine_pts, _r = _refine(pts, np.zeros(len(ids)), detail)
            n = _orthonormal(fine, _tangents(fine_pts))
        out.append(n)
    return out
