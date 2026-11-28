# -*- coding: utf-8 -*-
"""Global quasi-static solver (discrete Cosserat rod). No lx import.

A colour-group Gauss-Seidel solver matches a catenary but fails on a
cantilever -- bending stiffness only travels two segments per iteration, so
a short stiff cable sags like a rope. This solver therefore takes a Newton
step on ALL constraints at once.

Method: proximal point steps on the potential energy. That is implicit Euler
with zero velocity,

    x_new = argmin  |x - x_old|^2_M / (2 dt^2) + U(x)   s.t.  C(x) = 0,

linearized around x_old (not around a predicted position: with a large dt
that would be far away). The Schur complement is the XPBD system

    (J W J^T + alpha/dt^2) dlam = -C - J (dt^2 g)
    dx = dt^2 g + W J^T dlam

Without velocities nothing can oscillate; dt is merely the step size (large =
closer to pure Newton). Unbranched cables are solved block-tridiagonally;
branched systems assemble the reduced matrix from incidence lists and solve
it densely.
"""

import numpy as np

from . import quat

GRAVITY = np.array([0.0, -9.81, 0.0])

_KIND_XA, _KIND_XB, _KIND_SQ, _KIND_BQ, _KIND_BU = range(5)


def _left(a):
    """L(a) with a*p = L(a) p, shape (N,4,4)."""
    w, x, y, z = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    return np.stack([np.stack([w, -x, -y, -z], 1),
                     np.stack([x, w, -z, y], 1),
                     np.stack([y, z, w, -x], 1),
                     np.stack([z, -y, x, w], 1)], 1)


def _right(b):
    """R(b) with p*b = R(b) p, shape (N,4,4)."""
    w, x, y, z = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([np.stack([w, -x, -y, -z], 1),
                     np.stack([x, w, z, -y], 1),
                     np.stack([y, -z, w, x], 1),
                     np.stack([z, y, -x, w], 1)], 1)


_CONJ = np.array([1.0, -1.0, -1.0, -1.0])


def rotate_by(q, theta):
    """q <- exp(theta/2) q, exact instead of linearized."""
    ang = np.linalg.norm(theta, axis=1)
    half = 0.5 * ang
    k = np.where(ang > 1e-12, np.sin(half) / np.maximum(ang, 1e-30), 0.5)
    dq = np.empty((theta.shape[0], 4))
    dq[:, 0] = np.cos(half)
    dq[:, 1:] = k[:, None] * theta
    return quat.normalize(quat.mul(dq, q))


class Aborted(Exception):
    """The user aborted during a sample (Settings.poll)."""


class Settings(object):
    def __init__(self):
        self.dt = 0.5               # proximal step size [s]. 0.1 makes the swing modes of
                                    # long cables converge slowly (37 s instead of 10 s at
                                    # 400 segments); above 3 it gets slower again.
        self.max_steps = 400
        self.poll = None            # callable without arguments; False = abort
                                    # (asked every 25 Newton steps)
        self.tol = 1e-3             # convergence: max. Newton step / radius
        self.step_limit = 0.5       # with colliders: max. displacement per step / radius
        self.free_limit = 2.0       # without colliders: per step / segment length
        self.collide = False
        self.friction = 0.0         # EXPERIMENTAL, off by default. Without friction the
                                    # contact converges to 1e-12 m; the anchoring (kappa)
                                    # currently makes the solver oscillate.
        self.tol_contact = 1e-2     # convergence with colliders / radius. At the edge of a
                                    # contact patch an exchange of about 17 um per step
                                    # remains (r = 3 mm); that is below the sampling
                                    # accuracy of the surface.
        self.substep = 1.0          # substep: pins and colliders move at most
                                    # substep * radius per substep (quality)
        self.axial_factor = 100.0   # EA = factor * E_eff * A (the copper carries tension)
        self.gravity = GRAVITY


# Quality levels. Measured on a 40 cm cable with r = 1 mm on a floor, 6
# samples: Fine 121.6 s, Normal 31.0 s, both without penetration. For thin
# cables the biggest cost are the substeps (one per radius of pin travel, up
# to 50 per sample), then convergence and segment count.
# The collision point spacing stays at 0.5 r: with 1 r the averaging window
# of the query got wider than a 2 mm sheet, the back side counted too, and
# the cable penetrated 0.3 mm. Segments coarser than 4 r converged WORSE
# (6 r: 1958 instead of 703 Newton steps). step_limit stays below 1.25 r:
# only above that could a touching particle skip a thin surface in one step.
QUALITY = {
    "fine":   {"segment": 3.0, "spacing": 0.5, "substep": 1.0, "tol_contact": 1e-2, "step_limit": 0.5},
    "normal": {"segment": 4.0, "spacing": 0.5, "substep": 3.0, "tol_contact": 2e-2, "step_limit": 1.0},
}
QUALITY_NAMES = ("fine", "normal")


def settings_for(quality):
    """Solver settings for a quality level ('fine', 'normal')."""
    q = QUALITY.get(quality, QUALITY["normal"])
    cfg = Settings()
    cfg.substep = q["substep"]
    cfg.tol_contact = q["tol_contact"]
    cfg.step_limit = q["step_limit"]
    return cfg


class Result(object):
    def __init__(self, steps, converged, residual):
        self.steps, self.converged, self.residual = steps, converged, residual

    def __repr__(self):
        return "Result(steps=%d, converged=%s, residual=%.3g)" % (
            self.steps, self.converged, self.residual)


class Newton(object):
    """Holds the incidence structure of a RodSystem; `relax` solves."""

    def __init__(self, s, E_axial):
        self.s = s
        S, J, P = s.seg.shape[0], s.joint.shape[0], s.x.shape[0]
        self.S, self.J, self.P = S, J, P
        seg_ids = np.arange(S)
        jnt_ids = np.arange(J)
        # Entries: (constraint block, degree of freedom).
        # Contacts are fixed slots in the system: one per particle, one per
        # segment midpoint. Inactive slots are dummies (B = 0, I x = 0), so the
        # incidence structure is static and built only once.
        # A contact is scalar; it occupies row 0 of its 3-row block.
        prt_ids = np.arange(P)
        self.c_part = S + J                  # first particle contact
        self.c_mid = S + J + P               # first midpoint contact
        self.NC = S + J + P + S
        con = [seg_ids, seg_ids, seg_ids, S + jnt_ids, S + jnt_ids,
               self.c_part + prt_ids, self.c_mid + seg_ids, self.c_mid + seg_ids]
        dof = [s.seg[:, 0], s.seg[:, 1], P + seg_ids,
               P + s.joint[:, 0] if J else jnt_ids,
               P + s.joint[:, 1] if J else jnt_ids,
               prt_ids, s.seg[:, 0], s.seg[:, 1]]
        self.e_con = np.concatenate(con)
        self.e_dof = np.concatenate(dof)
        self.slices = np.cumsum([0, S, S, S, J, J, P, S, S])
        # Pairs of entries on the same degree of freedom.
        order = np.argsort(self.e_dof, kind="stable")
        sorted_dof = self.e_dof[order]
        bounds = np.flatnonzero(np.diff(sorted_dof)) + 1
        p1, p2 = [], []
        for grp in np.split(order, bounds):
            a, b = np.meshgrid(grp, grp, indexing="ij")
            p1.append(a.ravel()); p2.append(b.ravel())
        self.p1 = np.concatenate(p1)
        self.p2 = np.concatenate(p2)

        # Compliance per constraint row.
        area = np.pi * (0.5 * (s.radius[s.seg[:, 0]] + s.radius[s.seg[:, 1]])) ** 2
        a_s = 1.0 / (s.l * E_axial * area)
        self.alpha = np.concatenate([np.repeat(a_s, 3), s.alpha.ravel(),
                                     np.ones(3 * (P + S))])
        self.lam_s = np.zeros((S, 3))
        self.w_eff = s.w.copy()
        self.act_p = np.zeros(P, dtype=bool)
        self.act_m = np.zeros(S, dtype=bool)
        self.n_p = np.zeros((P, 3))
        self.n_m = np.zeros((S, 3))
        self.phi_p = np.zeros(P)
        self.phi_m = np.zeros(S)
        self.kappa = np.zeros(P)
        self.lam_c = np.zeros(P)
        self.cand_p = None
        self.cand_m = None
        # Goal: a soft spring per particle. From
        #   (M + dt^2 k) dx = dt^2 f + dt^2 k (g - x) + J^T lambda
        # the spring is a modified inverse mass w' = 1/(1/w + kappa) plus a
        # term in the prediction step. kappa = dt^2 k.
        self.goal_k = np.zeros(P)            # spring stiffness k [N/m], 0 = no goal
        self.goal_x = np.zeros((P, 3))       # target position
        self._setup_banded()

    def _setup_banded(self):
        """Block-tridiagonal structure if the system consists of unbranched
        chains only (every joint connects segment j with j+1).

        Constraints are grouped in pairs: pair j = (stretch j, bend j/j+1).
        Stretch j couples only to pairs j-1 and j+1, and so does bending --
        hence tridiagonal in blocks. 400 segments cost about 250 ms per step
        densely and about 15 ms this way. Branched systems use the dense
        solve.
        """
        s, S, J = self.s, self.S, self.J
        self.banded = False
        if J and not np.all(s.joint[:, 1] == s.joint[:, 0] + 1):
            return
        P = self.P
        pair = np.full(self.NC, -1, dtype=np.intp)
        slot = np.zeros(self.NC, dtype=np.intp)
        pair[:S], slot[:S] = np.arange(S), 0
        if J:
            pair[S:S + J], slot[S:S + J] = s.joint[:, 0], 1
        # Particle contact i belongs to the pair of the segment that STARTS at
        # i; the last particle of a rod has none and stays outside the system
        # (it is almost always pinned; otherwise the projection handles it).
        start_seg = np.full(P, -1, dtype=np.intp)
        start_seg[s.seg[:, 0]] = np.arange(S)
        pair[self.c_part:self.c_part + P], slot[self.c_part:self.c_part + P] = start_seg, 2
        pair[self.c_mid:], slot[self.c_mid:] = np.arange(S), 3
        c1, c2 = self.e_con[self.p1], self.e_con[self.p2]
        inside = (pair[c1] >= 0) & (pair[c2] >= 0)
        p1, p2 = pair[c1], pair[c2]
        s1, s2 = slot[c1], slot[c2]
        if np.any(np.abs(p1 - p2)[inside] > 1):
            return
        self.banded = True
        self._pair, self._slot = pair, slot
        self._in = np.flatnonzero(pair >= 0)
        self._diag = np.flatnonzero(inside & (p1 == p2))
        self._up = np.flatnonzero(inside & (p2 == p1 + 1))
        self._d_idx = (p1[self._diag], s1[self._diag], s2[self._diag])
        self._u_idx = (p1[self._up], s1[self._up], s2[self._up])

    def _solve_banded(self, blocks, alpha_t, rhs):
        """Block Thomas algorithm on (D, U) with L = U^T; 12x12 blocks
        (stretch, bend, particle contact, midpoint contact). rhs, result: (NC,3)."""
        S, NS, W = self.S, 4, 12
        D = np.zeros((S, NS, NS, 3, 3))
        U = np.zeros((max(S - 1, 1), NS, NS, 3, 3))
        np.add.at(D, self._d_idx, blocks[self._diag])
        if len(self._up):
            np.add.at(U, self._u_idx, blocks[self._up])
        D = D.transpose(0, 1, 3, 2, 4).reshape(S, W, W)
        U = U.transpose(0, 1, 3, 2, 4).reshape(-1, W, W)
        a = np.ones((S, NS, 3))                       # empty slots: I x = 0
        a[self._pair[self._in], self._slot[self._in]] = alpha_t.reshape(-1, 3)[self._in]
        D[:, np.arange(W), np.arange(W)] += a.reshape(S, W)
        r = np.zeros((S, NS, 3))
        r[self._pair[self._in], self._slot[self._in]] = rhs[self._in]
        r = r.reshape(S, W)

        C = np.empty((S, W, W))
        d = np.empty((S, W))
        M = D[0]
        for i in range(S):
            if i:
                Lt = U[i - 1].T
                M = D[i] - Lt @ C[i - 1]
                ri = r[i] - Lt @ d[i - 1]
            else:
                ri = r[0]
            if i < S - 1:
                sol = np.linalg.solve(M, np.column_stack([U[i], ri]))
                C[i], d[i] = sol[:, :W], sol[:, W]
            else:
                d[i] = np.linalg.solve(M, ri)
        x = np.empty((S, W))
        x[S - 1] = d[S - 1]
        for i in range(S - 2, -1, -1):
            x[i] = d[i] - C[i] @ x[i + 1]
        out = np.zeros((self.NC, 3))
        out[self._in] = x.reshape(S, NS, 3)[self._pair[self._in], self._slot[self._in]]
        return out

    def _blocks(self):
        """Jacobian blocks of all entries, shape (E,3,3).

        Rotations are parametrized by a rotation vector theta in world space,
        dq = 1/2 theta q. With the four quaternion components as degrees of
        freedom the system would have a radial direction in which it seems to
        satisfy axial stretch by scaling q -- normalization throws that away
        again, and the stretch grows from step to step.
        """
        s = self.s
        J = self.J
        B = np.zeros((self.e_con.shape[0], 3, 3))
        sl = self.slices
        inv_l = 1.0 / s.l
        eye = np.eye(3)
        B[sl[0]:sl[1]] = -inv_l[:, None, None] * eye
        B[sl[1]:sl[2]] = inv_l[:, None, None] * eye
        # C_s = ... - d3,  d(d3) = theta x d3 = -[d3]x theta  =>  dC/dtheta = [d3]x
        d = quat.d3(s.q)
        K = np.zeros((self.S, 3, 3))
        K[:, 0, 1], K[:, 0, 2] = -d[:, 2], d[:, 1]
        K[:, 1, 0], K[:, 1, 2] = d[:, 2], -d[:, 0]
        K[:, 2, 0], K[:, 2, 1] = -d[:, 1], d[:, 0]
        B[sl[2]:sl[3]] = K
        if J:
            q, u = s.q[s.joint[:, 0]], s.q[s.joint[:, 1]]
            # C_b = Im(conj(q) u); with du = 1/2 th u:  dC =  1/2 Im(conj(q) th u)
            #                      with dq = 1/2 th q:  dC = -1/2 Im(conj(q) th u)
            M = np.einsum("nij,njk->nik", _left(quat.conj(q)), _right(u))[:, 1:, 1:]
            B[sl[3]:sl[4]] = -0.5 * M
            B[sl[4]:sl[5]] = 0.5 * M
        # Contacts: C = phi + n . dx, row 0 only. Inactive = zero block.
        B[sl[5]:sl[6], 0, :] = self.n_p * self.act_p[:, None]
        half = 0.5 * self.n_m * self.act_m[:, None]
        B[sl[6]:sl[7], 0, :] = half
        B[sl[7]:sl[8], 0, :] = half
        return B

    def _residual(self):
        s = self.s
        a, b = s.seg[:, 0], s.seg[:, 1]
        Cs = (s.x[b] - s.x[a]) / s.l[:, None] - quat.d3(s.q)
        if self.J:
            j, k = s.joint[:, 0], s.joint[:, 1]
            om = quat.mul(quat.conj(s.q[j]), s.q[k])[:, 1:]
            minus, plus = om - s.omega0, om + s.omega0
            flip = (np.einsum("ij,ij->i", plus, plus)
                    < np.einsum("ij,ij->i", minus, minus))
            Cb = np.where(flip[:, None], plus, minus)
        else:
            Cb = np.zeros((0, 3))
        return Cs, Cb

    def _weighted(self, B):
        """B W per entry. Particles: W = w I. Rotations: 3x3 with the
        geometric stiffness of the tension,

            W = w d d^T + w/(1 + w T) (I - d d^T),   T = max(-lam . d3, 0).

        Without this term the Newton step only sees inertia for the sideways
        swing of a cable under tension and overshoots; a hanging cable
        diverges that way. lam comes from the previous step and is already
        scaled by dt^2.
        """
        s = self.s
        BW = B * np.concatenate([self.w_eff, np.zeros(self.S)])[self.e_dof][:, None, None]
        # Friction: touching particles are tangentially "heavy". kappa is the
        # anchor stiffness mu*N/slip from the previous step, scaled by dt^2,
        # W = w n n^T + 1/(1/w + kappa) (I - n n^T). Because this sits INSIDE
        # the system, length and contact stay exactly satisfied; a tangential
        # correction applied afterwards would choke the length corrections.
        heavy = np.flatnonzero(self.kappa > 0.0)
        if len(heavy):
            w = self.w_eff[heavy]
            n = self.n_p[heavy]
            w_t = 1.0 / (1.0 / np.maximum(w, 1e-30) + self.kappa[heavy])
            nn = np.einsum("ni,nj->nij", n, n)
            Wp = w_t[:, None, None] * (np.eye(3)[None] - nn) + w[:, None, None] * nn
            slot = np.full(self.P, -1, dtype=np.intp)
            slot[heavy] = np.arange(len(heavy))
            ent = np.flatnonzero(self.e_dof < self.P)
            ent = ent[slot[self.e_dof[ent]] >= 0]
            BW[ent] = np.einsum("nik,nkj->nij", B[ent], Wp[slot[self.e_dof[ent]]])
        d = quat.d3(s.q)
        w = 4.0 * s.wq
        T = np.maximum(-np.einsum("ij,ij->i", self.lam_s, d), 0.0)
        w_perp = w / (1.0 + w * T)
        dd = np.einsum("ni,nj->nij", d, d)
        W = w_perp[:, None, None] * (np.eye(3)[None] - dd) + w[:, None, None] * dd
        rot = self.e_dof >= self.P
        BW[rot] = np.einsum("nik,nkj->nij", B[rot], W[self.e_dof[rot] - self.P])
        return BW

    def set_contacts(self, phi_p, n_p, phi_m, n_m, margin):
        """Store distances and normals for this step. step() decides which
        contacts become active."""
        s = self.s
        self.cand_p = np.isfinite(phi_p) & (s.w > 0.0)
        self.cand_m = np.isfinite(phi_m) & ((s.w[s.seg[:, 0]] + s.w[s.seg[:, 1]]) > 0.0)
        self.n_p, self.n_m = n_p, n_m
        self.raw_p = np.where(self.cand_p, phi_p, 0.0)
        self.raw_m = np.where(self.cand_m, phi_m, 0.0)
        # Warm start: the active set of the previous step, as far as still in
        # reach. In equilibrium it then stops changing.
        a, b = s.seg[:, 0], s.seg[:, 1]
        self.act_p = self.act_p & self.cand_p
        self.act_m = self.act_m & self.cand_m & ~self.act_p[a] & ~self.act_p[b]
        self.phi_p = np.where(self.act_p, self.raw_p, 0.0)
        self.phi_m = np.where(self.act_m, self.raw_m, 0.0)

    def _solve(self, cfg, pred):
        s = self.s
        S, J, P = self.S, self.J, self.P
        B = self._blocks()
        BW = self._weighted(B)
        blocks = np.einsum("nik,njk->nij", BW[self.p1], B[self.p2])
        dt2 = cfg.dt * cfg.dt

        Cs, Cb = self._residual()
        a, b = s.seg[:, 0], s.seg[:, 1]
        rhs = np.zeros((self.NC, 3))
        rhs[:S] = -Cs - (pred[b] - pred[a]) / s.l[:, None]
        rhs[S:S + J] = -Cb
        rhs[self.c_part:self.c_part + P, 0] = np.where(
            self.act_p, -self.phi_p - np.einsum("ij,ij->i", self.n_p, pred), 0.0)
        rhs[self.c_mid:, 0] = np.where(
            self.act_m, -self.phi_m - 0.5 * np.einsum("ij,ij->i", self.n_m, pred[a] + pred[b]), 0.0)

        alpha_t = (self.alpha / dt2).reshape(self.NC, 3).copy()
        alpha_t[self.c_part:self.c_part + P, 0][self.act_p] = 0.0     # hard contact
        alpha_t[self.c_mid:, 0][self.act_m] = 0.0

        if self.banded:
            dlam = self._solve_banded(blocks, alpha_t.ravel(), rhs)
        else:
            # Solve only the rows that do something: inner constraints and
            # row 0 of the active contacts. The reduced matrix is assembled
            # DIRECTLY; building the full (NC^2, 3, 3) matrix first costs
            # several GB per Newton step for larger branched systems.
            n = self.NC
            keep = np.concatenate([
                np.arange(3 * (S + J)),
                3 * (self.c_part + np.flatnonzero(self.act_p)),
                3 * (self.c_mid + np.flatnonzero(self.act_m))])
            m = len(keep)
            lookup = np.full(3 * n, -1, dtype=np.intp)
            lookup[keep] = np.arange(m)
            A = np.zeros((m, m))
            r_base = 3 * self.e_con[self.p1]
            c_base = 3 * self.e_con[self.p2]
            for i in range(3):
                R = lookup[r_base + i]
                ok_r = R >= 0
                for j in range(3):
                    C = lookup[c_base + j]
                    ok = ok_r & (C >= 0)
                    np.add.at(A, (R[ok], C[ok]), blocks[ok, i, j])
            A[np.arange(m), np.arange(m)] += alpha_t.ravel()[keep]
            sol = np.linalg.solve(A, rhs.ravel()[keep])
            flat = np.zeros(3 * n)
            flat[keep] = sol
            dlam = flat.reshape(n, 3)
        return B, BW, dlam

    def step(self, cfg, extra_dx=None):
        """One proximal Newton step. Returns (dx, theta), unscaled."""
        s = self.s
        P = self.P
        dt2 = cfg.dt * cfg.dt
        free = s.w > 0.0
        kappa = dt2 * self.goal_k
        self.w_eff = np.where(free, 1.0 / (1.0 / np.maximum(s.w, 1e-30) + kappa), 0.0)
        ratio = np.where(free, self.w_eff / np.maximum(s.w, 1e-30), 0.0)
        pred = ratio[:, None] * dt2 * cfg.gravity[None, :]
        pred = pred + (self.w_eff * kappa)[:, None] * (self.goal_x - s.x)
        if extra_dx is not None:
            pred = pred + extra_dx

        # Active set: classic exchange. Added is what would penetrate in the
        # trial step; dropped is what pulls instead of pushes (lambda < 0).
        # Starts from the previous step's set. Stops as soon as nothing
        # changes or a set repeats.
        a, b = s.seg[:, 0], s.seg[:, 1]
        has_contacts = self.cand_p is not None and (
            np.any(self.cand_p) or np.any(self.cand_m))
        seen = set()
        for _round in range(10):
            # In dense mode ONE solve can take seconds; polling every 25
            # relax steps would make the abort button feel dead. The banded
            # solver keeps the coarse rhythm.
            if cfg.poll is not None and not self.banded and cfg.poll() is False:
                raise Aborted()
            B, BW, dlam = self._solve(cfg, pred)
            if not has_contacts:
                break
            contrib = np.einsum("nki,nk->ni", BW, dlam[self.e_con])
            trial = np.zeros((self.P + self.S, 3))
            np.add.at(trial, self.e_dof, contrib)
            dxt = trial[:P] + pred
            gap_p = self.raw_p + np.einsum("ij,ij->i", self.n_p, dxt)
            gap_m = self.raw_m + 0.5 * np.einsum("ij,ij->i", self.n_m, dxt[a] + dxt[b])
            add_p = self.cand_p & ~self.act_p & (gap_p < -1e-9)
            add_m = self.cand_m & ~self.act_m & (gap_m < -1e-9)
            drop_p = self.act_p & (dlam[self.c_part:self.c_part + P, 0] < 0.0)
            drop_m = self.act_m & (dlam[self.c_mid:, 0] < 0.0)
            if not (np.any(add_p) or np.any(add_m) or np.any(drop_p) or np.any(drop_m)):
                break
            self.act_p = (self.act_p | add_p) & ~drop_p
            self.act_m = ((self.act_m | add_m) & ~drop_m
                          & ~self.act_p[a] & ~self.act_p[b])
            self.phi_p = np.where(self.act_p, self.raw_p, 0.0)
            self.phi_m = np.where(self.act_m, self.raw_m, 0.0)
            key = (self.act_p.tobytes(), self.act_m.tobytes())
            if key in seen:
                break
            seen.add(key)
        else:
            B, BW, dlam = self._solve(cfg, pred)
        if has_contacts and _round > 0:
            B, BW, dlam = self._solve(cfg, pred)
        self.lam_s = dlam[:self.S].copy()
        self.lam_c = np.where(self.act_p, dlam[self.c_part:self.c_part + P, 0], 0.0)

        contrib = np.einsum("nki,nk->ni", BW, dlam[self.e_con])
        d_all = np.zeros((self.P + self.S, 3))
        np.add.at(d_all, self.e_dof, contrib)
        # pred also acts on touching particles only through W.
        dx = d_all[:self.P] + pred
        theta = d_all[self.P:]
        # Anchor stiffness for the next step: sticks while the slip is small;
        # slides (kappa drops) when more than mu*N would be needed.
        if cfg.friction > 0.0 and np.any(self.act_p):
            n = self.n_p
            tang = dx - np.einsum("ij,ij->i", dx, n)[:, None] * n
            slip = np.maximum(np.linalg.norm(tang, axis=1), 0.1 * s.radius)
            self.kappa = np.where(self.act_p, cfg.friction * np.maximum(self.lam_c, 0.0) / slip, 0.0)
        else:
            self.kappa = np.zeros(self.P)
        return dx, theta

    def relax(self, settings=None, post=None, contact_fn=None):
        """Step until converged.

        contact_fn(s) -> (phi_p, n_p, d_p, phi_m, n_m) with phi = distance
        minus (radius + skin), inf where nothing is in reach. Without
        contact_fn the solver runs without collision.
        """
        cfg = settings or Settings()
        s = self.s
        r_ref = float(np.min(s.radius))
        free_cap = cfg.free_limit * float(np.mean(s.l))
        residual = np.inf
        # Adaptive step size. Large (0.5 s) converges fastest while nothing
        # touches. With contacts the solver can oscillate between two active
        # sets (e.g. a cable lifted by a plate on ONE particle); a smaller dt
        # weights the proximal term more and damps that. If the residual does
        # not drop by 30 % over six steps, dt is halved.
        dt_start = cfg.dt
        history = []
        for it in range(1, cfg.max_steps + 1):
            # Abort also possible WITHIN a sample (with many collision points
            # one sample can take minutes).
            if cfg.poll is not None and it % 25 == 0 and cfg.poll() is False:
                cfg.dt = dt_start
                raise Aborted()
            clear = None
            if contact_fn is not None:
                phi_p, n_p, d_p, phi_m, n_m = contact_fn(s)
                self.set_contacts(phi_p, n_p, phi_m, n_m, 0.25 * r_ref)
                clear = np.minimum(phi_p, free_cap)          # free path to the surface
            dx, theta = self.step(cfg)
            dist = np.linalg.norm(dx, axis=1)
            residual = float(dist.max())
            if contact_fn is None:
                # Without colliders: scale uniformly (keeps the Newton step
                # consistent), wide limit.
                scale = min(1.0, free_cap / max(residual, 1e-30))
                s.x += scale * dx
                s.q = rotate_by(s.q, scale * theta)
            else:
                # With colliders: limit per particle. A free particle may move
                # as far as its distance to the nearest surface; a touching
                # one at most step_limit * r. That prevents tunnelling through
                # thin walls without slowing the whole cable down.
                limit = np.maximum(cfg.step_limit * s.radius, 0.8 * clear)
                f = np.minimum(1.0, limit / np.maximum(dist, 1e-30))
                s.x += dx * f[:, None]
                fs = 0.5 * (f[s.seg[:, 0]] + f[s.seg[:, 1]])
                s.q = rotate_by(s.q, theta * fs[:, None])
                # Safety net: whatever still penetrates is pushed out.
                phi_p, n_p, d_p, _pm, _nm = contact_fn(s)
                deep = (phi_p < 0.0) & (s.w > 0.0)
                s.x[deep] -= phi_p[deep, None] * n_p[deep]
            if post is not None:
                post(s)
            tol = cfg.tol_contact if contact_fn is not None else cfg.tol
            if residual < tol * r_ref:
                cfg.dt = dt_start
                return Result(it, True, residual)
            history.append(residual)
            if (contact_fn is not None and len(history) >= 6 and cfg.dt > 0.02
                    and residual > 0.7 * history[-6]):
                self.lam_s *= 0.25            # lambda is scaled by dt^2
                cfg.dt *= 0.5
                history = []
        cfg.dt = dt_start
        return Result(cfg.max_steps, False, residual)


def make(s, preset_E, settings=None):
    cfg = settings or Settings()
    return Newton(s, cfg.axial_factor * preset_E)
