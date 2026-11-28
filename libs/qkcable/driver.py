# -*- coding: utf-8 -*-
"""Progress loop of a bake. No lx import."""

import numpy as np

from . import newton


def bake(s, E, pose_fn, n_samples=100, forward=True, progress=None,
         settings=None, scene=None, ignore_p=None, ignore_m=None,
         rest_index=None, goal=None):
    """Bake over the samples 0..N. The cable is drawn at sample rest_index
    (default N); the bake marches from there.

    Without goal: forward=True  -> first to sample 0 (not stored), then 0..N
                                   stored in ONE pass.
                  forward=False -> from the rest sample to both sides, stored
                                   directly (half the time if rest is at an end).
    With goal:    first to the goal end (with spring), release there depending
                  on the mode, then store across the whole range from there.

    goal: None or dict(target_fn(k) -> (P,3), mask (P,), strength, fade,
          end_index, hold).
    pose_fn(s, p) with p = k/N. progress(i, total) may return False.
    Returns (poses, frames, notes) or None when aborted.
    """
    settings = settings or newton.Settings()
    nw = newton.make(s, E, settings)
    N = int(n_samples)
    kr = N if rest_index is None else int(min(max(rest_index, 0), N))
    contact_fn = None
    if scene is not None and scene.colliders:
        settings.collide = True
        seg_r = 0.5 * (s.radius[s.seg[:, 0]] + s.radius[s.seg[:, 1]])

        def contact_fn(sysm):
            phi_p, n_p, d_p = scene.contacts(sysm.x, sysm.radius, ignore_p)
            mid = 0.5 * (sysm.x[sysm.seg[:, 0]] + sysm.x[sysm.seg[:, 1]])
            phi_m, n_m, _d = scene.contacts(mid, seg_r, ignore_m)
            return phi_p, n_p, d_p, phi_m, n_m

    r_min = float(np.min(s.radius))
    state = {"k": float(kr), "goal_scale": 1.0, "goal_on": goal is not None}
    poses = np.zeros((N + 1, s.n_particles, 3), dtype=np.float32)
    frames = np.zeros((N + 1, s.seg.shape[0], 4), dtype=np.float32)
    notes = []

    def set_goal(kf):
        if goal is None or not state["goal_on"]:
            nw.goal_k[:] = 0.0
            return
        far = abs(kf - goal["end_index"]) / float(max(N, 1))
        fade = max(goal["fade"], 1e-6)
        u = min(max((fade - far) / fade, 0.0), 1.0)
        a = goal["strength"] * state["goal_scale"] * u * u * (3.0 - 2.0 * u)
        # At full strength an offset of one radius pulls with ten times the
        # particle weight.
        nw.goal_k = np.where(goal["mask"], a * 10.0 * s.mass * 9.81 / s.radius, 0.0)
        nw.goal_x = goal["target_fn"](kf)

    def move_to(k):
        """Go to pose k, in substeps for fast motion: no pin and no collider
        may move farther than one cable radius per substep, otherwise a wall
        could jump over a particle."""
        k0 = state["k"]
        m = 1
        if contact_fn is not None and k != k0:
            before = s.x.copy()
            pose_fn(s, k / float(N))
            jump = float(np.linalg.norm(s.x - before, axis=1).max())
            s.x[:] = before
            jump = max(jump, _collider_motion(scene, k0, k))
            m = int(min(max(np.ceil(jump / (settings.substep * r_min)), 1), 50))
        res = None
        for i in range(1, m + 1):
            if settings.poll is not None and settings.poll() is False:
                raise newton.Aborted()
            kf = k0 + (k - k0) * i / float(m)
            touching = None
            if contact_fn is not None:
                phi_p, _n, _d = scene.contacts(s.x, s.radius, ignore_p)
                touching = (phi_p < 0.25 * r_min) & (s.w > 0.0)
                which = scene.which.copy()
            pose_fn(s, kf / float(N))
            if scene is not None:
                scene.set_pose(kf)
                if touching is not None and np.any(touching):
                    scene.carry(s.x, which, touching)
            set_goal(kf)
            res = nw.relax(settings, contact_fn=contact_fn)
        state["k"] = float(k)
        return res

    # Plan of the runs: list of (sample sequence, store?, tag)
    if goal is not None:
        ge = int(goal["end_index"])
        other = N if ge == 0 else 0
        step = 1 if ge > kr else -1
        runs = [(list(range(kr, ge + step, step)) if ge != kr else [kr], False, "goal"),
                (list(range(ge, other + (1 if other > ge else -1), 1 if other > ge else -1)), True, "")]
    elif forward:
        runs = []
        if kr > 0:
            runs.append((list(range(kr, -1, -1)), False, ""))
        runs.append((list(range(0, N + 1)), True, ""))
    else:
        runs = [(list(range(kr, -1, -1)), True, "save"), (list(range(kr, N + 1)), True, "restore")]
    total = sum(len(r[0]) for r in runs) + 1
    done = [0]

    def tick():
        done[0] += 1
        return not (progress is not None and progress(done[0], total) is False)

    # Does the drawing cut through a collider? Distances are unsigned: a
    # particle that starts on the wrong side of a wall stays there, and the
    # solver would fight an unsolvable contact forever.
    pose_fn(s, kr / float(N))
    if contact_fn is not None:
        scene.set_pose(float(kr))
        _phi, n_p, d_p = scene.contacts(s.x, s.radius, ignore_p)
        which = scene.which.copy()
        a, b = s.seg[:, 0], s.seg[:, 1]
        both = np.isfinite(d_p[a]) & np.isfinite(d_p[b]) & (which[a] == which[b])
        opposed = np.einsum("ij,ij->i", n_p[a], n_p[b]) < -0.5
        across = np.abs(np.einsum("ij,ij->i", n_p[a], s.x[b] - s.x[a]))
        through = np.abs(d_p[a] + d_p[b] - across) < 0.25 * (d_p[a] + d_p[b]) + 1e-9
        hit = np.flatnonzero(both & opposed & through)
        if len(hit):
            j = int(hit[0])
            mid = 0.5 * (s.x[a[j]] + s.x[b[j]])
            raise ValueError(
                "The drawn curve passes through '%s' at (%.0f, %.0f, %.0f) mm "
                "(%d segment(s)). Draw the curve outside of the geometry -- only "
                "its ends may reach into their pin parts."
                % (scene.colliders[int(which[a[j]])].name, 1e3 * mid[0], 1e3 * mid[1],
                   1e3 * mid[2], len(hit)))

    # Settle in the drawn pose BEFORE anything is recorded.
    set_goal(float(kr))
    keep = settings.max_steps
    settings.max_steps = max(keep, 3000)
    try:
        res = nw.relax(settings, contact_fn=contact_fn)
    except newton.Aborted:
        return None
    finally:
        settings.max_steps = keep
    drift = float(np.linalg.norm(s.x - s.x_rest, axis=1).max())
    if not res.converged:
        notes.append("Settling did not converge (residual %.2e m)" % res.residual)
    if drift > 5.0 * r_min:
        notes.append("In the drawn pose the cable sags up to %.0f mm away from the "
                     "drawing (gravity%s)."
                     % (1e3 * drift, "" if contact_fn else ", no collision"))
    if not tick():
        return None
    settled = (s.x.copy(), s.q.copy(), nw.lam_s.copy())

    try:
        return _run(runs, s, nw, settled, state, kr, move_to, set_goal, poses,
                    frames, notes, tick, settings, contact_fn, goal, N)
    except newton.Aborted:
        return None


def _run(runs, s, nw, settled, state, kr, move_to, set_goal, poses, frames,
         notes, tick, settings, contact_fn, goal, N):
    for seq, store, tag in runs:
        if tag == "restore":
            s.x[:], s.q[:], nw.lam_s = settled[0], settled[1], settled[2].copy()
            state["k"] = float(kr)
        for k in seq:
            res = move_to(k)
            if res is not None and not res.converged:
                notes.append("Sample %d %% did not converge (residual %.2e m)"
                             % (round(100.0 * k / max(N, 1)), res.residual))
            if store:
                poses[k], frames[k] = s.x, s.q
            if not tick():
                return None
        if tag == "goal" and not goal["hold"]:
            # Hint mode: release the spring in ten stages, each until
            # convergence. The cable stays in the chosen fold, held only by
            # the physics.
            for stage in range(9, -1, -1):
                state["goal_scale"] = stage / 10.0
                set_goal(state["k"])
                nw.relax(settings, contact_fn=contact_fn)
            state["goal_on"] = False
    return poses, frames, notes


def _collider_motion(scene, k0, k1):
    """Largest displacement of a collider corner between two poses."""
    worst = 0.0
    for col, plist in zip(scene.colliders, scene.poses):
        if not len(col.points):
            continue
        lo, hi = col.points.min(axis=0), col.points.max(axis=0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])])
        n = len(plist) - 1
        (Ma, pa) = plist[int(round(min(max(k0, 0), n)))]
        (Mb, pb) = plist[int(round(min(max(k1, 0), n)))]
        worst = max(worst, float(np.linalg.norm((corners @ Mb + pb) - (corners @ Ma + pa), axis=1).max()))
    return worst
