# -*- coding: utf-8 -*-
"""Stripping and stranded conductors. No lx.

A wire ends `Strip Length` before its free end with an insulation cut (an
end ring like at the sheath mouth, inner radius = conductor radius); the
conductor starts two rings before it, hidden inside.

Levels (`Strand Detail`): Coarse = one tube with the conductor radius;
Tubes = one 4-sided tube with cap per strand. (Polylines falls back to Tubes
-- the output writes one polygon type per evaluation.)

Concentric lay 1 + 6 + 12 (+ 18): `Strand Count` snaps to 7, 19 or 37;
strand radius = conductor radius / (2 x layers + 1). All layers share the
same lay direction; strand k in a layer of radius rho lies at
c(s) + rho (cos psi u + sin psi v), psi = phi_k + 2 pi s / lay length.
All randomness comes from np.random.default_rng([seed, rod, strand]) and
depends neither on position nor on time: same seed, same strands, whatever
the pose.
"""

import numpy as np

LAYER_TABLE = {7: (1, 6), 19: (1, 6, 12), 37: (1, 6, 12, 18)}
LENGTH_JITTER = 0.0003          # strand ends differ by up to 0.3 mm
HIDE_RINGS = 2                  # the conductor starts two rings before the cut


def snap_count(n):
    """Strand Count snaps to 7, 19, 37 (nearest value)."""
    return min(LAYER_TABLE, key=lambda k: abs(k - int(n)))


def strip_ends(plan_ends, plan_insert, mode):
    """Which ends get stripped. mode: 0 None, 1 Free Ends, 2 Start, 3 End,
    4 Both. Only a free end can be stripped: capped, not inserted (no
    sheath), no junction behind it."""
    if mode == 0:
        return []
    out = []
    for end in (0, 1):
        if plan_ends[end] != "cap" or plan_insert[end] is not None:
            continue
        if mode == 1 or mode == 4 or (mode == 2 and end == 0) or (mode == 3 and end == 1):
            out.append(end)
    return out


def resample(cl, s0, s1, count):
    """Centre line on `count` points over [s0, s1] of the arc length -- the
    same point count in every pose, so safe for fixed topology."""
    s = np.linspace(float(s0), float(s1), int(count))
    pos, tan, nrm, rad = cl.at(s)
    return pos, tan, nrm, np.asarray(rad, dtype=float)


def resample_like(cl, s0, s1):
    """Like resample with the SAME point count, but keeping the centre
    line's own spacing, mapped linearly onto [s0, s1]: dense rings stay
    where they were (the exit bend at a sheath's mouth, 1.8.0). A plain
    linspace flattened them -- 31 degrees per ring at the mouth in Modo."""
    x = np.asarray(cl.x, dtype=float)
    seg = np.linalg.norm(np.diff(x, axis=0), axis=1)
    acc = np.concatenate([[0.0], np.cumsum(seg)])
    if len(x) < 2 or acc[-1] <= 1e-12:
        return resample(cl, s0, s1, len(x))
    s = float(s0) + (acc / acc[-1]) * (float(s1) - float(s0))
    pos, tan, nrm, rad = cl.at(s)
    return pos, tan, nrm, np.asarray(rad, dtype=float)


def strand_layout(count):
    """(rho_factor, phi) per strand: rho as a multiple of the strand radius
    (centre 0, layer j at 2 j), phi evenly spread per layer."""
    layers = LAYER_TABLE[snap_count(count)]
    out = []
    for j, n_layer in enumerate(layers):
        for k in range(n_layer):
            out.append((2.0 * j, 2.0 * np.pi * k / n_layer, n_layer))
    return out, len(layers)


def strand_paths(pos, tan, nrm, r_cond, count, lay_diameters,
                 jitter, splay, seed, rod_index):
    """Strand paths over the conductor piece (pos/tan/nrm from resample,
    oriented towards the tip). Returns a list of (points, radius, e_r): e_r
    per point for the ring frame -- perpendicular to the helix tangent, no
    separate RMF needed."""
    layout, n_layers = strand_layout(count)
    r_s = float(r_cond) / (2.0 * n_layers + 1.0)
    b = np.cross(tan, nrm)
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    L = max(float(arc[-1]), 1e-12)
    frac = arc / L
    lay_len = max(float(lay_diameters) * 2.0 * float(r_cond), 1e-6)
    out = []
    for si, (rho_f, phi, n_layer) in enumerate(layout):
        rng = np.random.default_rng([int(seed), int(rod_index), si])
        d_phi = float(jitter) * float(rng.uniform(-0.5, 0.5)) * (2.0 * np.pi / max(n_layer, 1))
        f_noise = float(rng.uniform(1.0, 2.0))
        p_noise = float(rng.uniform(0.0, 2.0 * np.pi))
        trim = float(rng.uniform(0.0, LENGTH_JITTER))
        psi = phi + d_phi + 2.0 * np.pi * arc / lay_len
        e_r = np.cos(psi)[:, None] * nrm + np.sin(psi)[:, None] * b
        rho = rho_f * r_s
        rho = rho * (1.0 + float(splay) * frac ** 2)
        rho = rho * (1.0 + 0.5 * float(jitter) * np.sin(2.0 * np.pi * f_noise * frac + p_noise))
        pts = pos + rho[:, None] * e_r
        # Length jitter: the last points move closer together, count stays fixed.
        if trim > 0.0 and L > 2.0 * trim:
            s_new = np.minimum(arc, L - trim)
            pts = np.stack([np.interp(s_new, arc, pts[:, c]) for c in range(3)], 1)
            e_r = np.stack([np.interp(s_new, arc, e_r[:, c]) for c in range(3)], 1)
            e_r /= np.maximum(np.linalg.norm(e_r, axis=1), 1e-300)[:, None]
        out.append((pts, np.full(len(pts), r_s), e_r))
    return out
