# -*- coding: utf-8 -*-
"""Batched quaternions for qkcable. No lx import.

Convention: q = (w, x, y, z), shape (N, 4). All functions work on whole
arrays; nothing here loops over elements in Python.
"""

import numpy as np


def mul(a, b):
    """Hamilton product a*b, row by row."""
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    out = np.empty_like(a)
    out[:, 0] = aw * bw - ax * bx - ay * by - az * bz
    out[:, 1] = aw * bx + ax * bw + ay * bz - az * by
    out[:, 2] = aw * by - ax * bz + ay * bw + az * bx
    out[:, 3] = aw * bz + ax * by - ay * bx + az * bw
    return out


def conj(q):
    out = q.copy()
    out[:, 1:] *= -1.0
    return out


def normalize(q):
    n = np.sqrt(np.einsum("ij,ij->i", q, q))
    n[n < 1e-30] = 1.0
    return q / n[:, None]


def pure(v):
    """3-vectors as pure quaternions (0, v)."""
    out = np.zeros((v.shape[0], 4), dtype=v.dtype)
    out[:, 1:] = v
    return out


def d3(q):
    """Third director R(q) e3: the direction of the cable in the segment."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out = np.empty((q.shape[0], 3), dtype=q.dtype)
    out[:, 0] = 2.0 * (x * z + w * y)
    out[:, 1] = 2.0 * (y * z - w * x)
    out[:, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def times_e3_conj(q):
    """q * conj(e3) with e3 = (0,0,0,1). Written out, saves a product."""
    out = np.empty_like(q)
    out[:, 0] = q[:, 3]
    out[:, 1] = -q[:, 2]
    out[:, 2] = q[:, 1]
    out[:, 3] = -q[:, 0]
    return out


def from_two_vectors(a, b):
    """Smallest rotation that maps unit vector a onto unit vector b."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    dot = np.einsum("ij,ij->i", a, b)
    q = np.empty((a.shape[0], 4))
    q[:, 0] = 1.0 + dot
    q[:, 1:] = np.cross(a, b)
    # Opposite vectors: any axis perpendicular to a.
    flip = q[:, 0] < 1e-12
    if np.any(flip):
        af = a[flip]
        helper = np.where(np.abs(af[:, [0]]) < 0.9,
                          np.array([[1.0, 0.0, 0.0]]),
                          np.array([[0.0, 1.0, 0.0]]))
        axis = np.cross(af, helper)
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        q[flip, 0] = 0.0
        q[flip, 1:] = axis
    return normalize(q)


def rotate(q, v):
    """Rotate v by q, row by row."""
    return mul(mul(q, pure(v)), conj(q))[:, 1:]


def from_matrix(R):
    """Quaternion from a rotation matrix in column convention (v' = R v).
    Rows and columns need not be exactly orthonormal (CAD items with
    scaling): the columns are cleaned up by Gram-Schmidt first."""
    R = np.asarray(R, dtype=float)
    c0 = R[:, 0] / np.linalg.norm(R[:, 0])
    c1 = R[:, 1] - c0 * np.dot(c0, R[:, 1])
    c1 /= np.linalg.norm(c1)
    c2 = np.cross(c0, c1)
    m = np.stack([c0, c1, c2], axis=1)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(m[i, i] - m[j, j] - m[k, k] + 1.0) * 2.0
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    return normalize(np.array([q]))[0]
