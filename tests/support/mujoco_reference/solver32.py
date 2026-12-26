# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c, src/engine/engine_core_constraint.c, src/engine/engine_forward.c,
#   src/engine/engine_util_solve.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, one environment, dense, selectable dtype and summation order.
"""MuJoCo 4.1.0's primal constraint solver replayed in NumPy, in float64 or float32.

Covered: engine_solver.c mj_solPrimal (CG with the Hager-Zhang direction, Newton), the line search PrimalSearch /
primalSearchBracket and the relative line cost PrimalEval.  One environment, the whole problem at once (no islands:
the tests turn them off on both sides), dense.

What it is for:
  * the float32 cost of C's OWN solver loop: every quantity of the loop is held and computed in the chosen dtype,
    in C's order of operations where it matters (Ma and Jaref are updated incrementally, the line cost is the
    shifted cost(alpha) - cost(0) of PrimalEval, the stopping test uses the line search's own improvement);
  * the line-search rule (metrics.check_line_search): the float64 line cost of a step along a direction, C's own
    float64 line search on the same inputs, and the minimiser along the line.

In float64 the replay follows C up to summation order.

Sources: engine_solver.c PrimalSearch, primalSearchBracket, primalSecantAlpha, primalBetterPnt, PrimalEval,
PrimalEvalFriction / Unilateral / EllipticScalar, ellipticCostDif, frictionCostDif, PrimalPrepare, inertiaScale,
primalConeFactor (Hessian), primalHagerZhangBeta, mj_solPrimal; engine_core_constraint.c mj_constraintUpdate_impl,
updateEllipticLane; engine_forward.c warmstart; engine_util_solve.c mju_cholFactor, mju_cholSolve, mju_cholUpdate."""
from __future__ import annotations

import numpy as np
import numpy as _np          # numpy itself: `np` below is swapped for _SumNp while a summation order runs (_summation)
import mujoco

from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference.mjref import mj

MINVAL = 1e-15
SAT, QUAD, LINNEG, LINPOS, CONE = 0, 1, 2, 3, 4          # mjtConstraintState
ELLIPTIC = 7                                              # mjCNSTR_CONTACT_ELLIPTIC

# Deliberate defects selectable with the `bug` argument (they exist so that the checks built on this replay can be
# shown to detect them).  Line search:
#   "ls_flip"     the step comes back with the wrong sign (the kernel returns -alpha)
#   "ls_guard"    the curvature guard tests the slope instead of the curvature: deriv[1] = MINVAL whenever deriv[0] < 0,
#                 so every Newton step from a descending point is a jump of size |slope| / 1e-15
#   "ls_guard1"   the guard floors the curvature at 1 instead of MINVAL (deriv[1] = max(deriv[1], 1)): steps shrink
#                 wherever the line's curvature is below 1
#   "ls_absolute" improvement = cost(0) - cost(alpha) from two absolute costs in the dtype (prev_cost - cost)
# Solver:
#   "stop_abs"    the outer stop uses improvement = scale * (oldcost - cost), absolute costs in the dtype, and stops on
#                 improvement < tolerance (also on zero or negative)
#   "stop_early"  stops after the first iteration whatever the tolerance says
#   "stop_loose"  stops when the improvement falls below 1e4 x tolerance
# CG direction:
#   "beta_zero"   no conjugate term: search = -M^-1 grad every iteration (steepest descent in the M metric)
#   "beta_pr"     Polak-Ribiere+ in the M metric instead of Hager-Zhang: max(0, y.Mg / gold.Mgold)
#   "beta_fr"     Fletcher-Reeves in the M metric: g.Mg / gold.Mgold
#   "no_bound"    Hager-Zhang without the dynamic lower bound eta_k
#   "beta_clip"   Hager-Zhang with its negative values cut to 0 (max(0, beta): the bound eta_k is the only floor)
#   "beta_sign"   Hager-Zhang with the sign of beta flipped (-beta)
def _quiet(fn):
    """The deliberate-defect variants overflow on purpose (a step of 1e15): no warnings from the replay."""
    import functools

    @functools.wraps(fn)
    def run(*a, **k):
        with np.errstate(all="ignore"):
            return fn(*a, **k)

    return run


class Problem:
    """One environment's constraint problem as mj_solPrimal sees it (monolithic, dense), in `dtype`.

    d: an MjData after mj_fwdAcceleration (efc rows, M, qfrc_smooth, qacc_smooth, qacc_warmstart filled in), e.g. a
    test case's input.  Every array is rounded to `dtype` once, here."""

    def __init__(self, mjm, d, dtype=np.float64):
        t = self.t = np.dtype(dtype).type
        self.dtype = np.dtype(dtype)
        self.nv = nv = int(mjm.nv)
        self.M = mjref.dense(mjm, d, "M").astype(t)
        self.qfrc_smooth = np.asarray(d.qfrc_smooth).astype(t)
        self.qacc_smooth = np.asarray(d.qacc_smooth).astype(t)
        self.qacc_warmstart = np.asarray(d.qacc_warmstart).astype(t)
        self.nefc, self.ne, self.nf = int(d.nefc), int(d.ne), int(d.nf)
        self.J = mjref.efc_J_dense(mjm, d).astype(t)
        self.aref = np.asarray(d.efc_aref).astype(t)
        self.D = np.asarray(d.efc_D).astype(t)
        self.R = np.asarray(d.efc_R).astype(t)
        self.floss = np.asarray(d.efc_frictionloss).astype(t)
        self.type = np.asarray(d.efc_type).astype(np.int64)
        self.warmstart = not (int(mjm.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_WARMSTART))
        tr = t(0)
        for i in range(nv):                      # inertiaScale: 1 / trace(M), summed in order
            tr = t(tr + self.M[i, i])
        self.scale = t(1) / max(t(MINVAL), tr)
        self.cones = []                          # (first row, dim, mu, friction[:dim-1])
        uni = np.zeros(self.nefc, bool)
        uni[self.ne + self.nf:] = True
        if int(mjm.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
            i = self.ne + self.nf
            while i < self.nefc:
                if self.type[i] == ELLIPTIC:
                    k = int(d.efc_id[i])
                    dim = int(d.contact.dim[k])
                    self.cones.append((i, dim, t(d.contact.mu[k]), np.asarray(d.contact.friction[k][:dim - 1]).astype(t)))
                    uni[i:i + dim] = False
                    i += dim
                else:
                    i += 1
        self.uni = np.flatnonzero(uni)

    # -- mj_constraintUpdate_impl ----------------------------------------------------------------------
    def update(self, jar):
        """Constraint update at the residual `jar` (mj_constraintUpdate_impl): returns (force, state, cost)."""
        t, ne, nf = self.t, self.ne, self.nf
        D, R, fl = self.D, self.R, self.floss
        force = np.zeros(self.nefc, t)
        state = np.zeros(self.nefc, np.int8)
        cost = t(0)
        h = t(0.5)
        if ne:
            j = jar[:ne]
            force[:ne] = -D[:ne] * j
            state[:ne] = QUAD
            cost = t(cost + np.sum(h * D[:ne] * j * j))
        if nf:
            s = slice(ne, ne + nf)
            j, Rf, f = jar[s], R[s] * fl[s], fl[s]
            neg = j <= -Rf
            pos = ~neg & (j >= Rf)
            force[s] = np.where(neg, f, np.where(pos, -f, -D[s] * j))
            state[s] = np.where(neg, LINNEG, np.where(pos, LINPOS, QUAD))
            c = np.where(neg, -h * R[s] * f * f - f * j, np.where(pos, -h * R[s] * f * f + f * j, h * D[s] * j * j))
            cost = t(cost + np.sum(c))
        u = self.uni
        if len(u):
            j = jar[u]
            act = j < 0
            force[u] = np.where(act, -D[u] * j, t(0))
            state[u] = np.where(act, QUAD, SAT)
            cost = t(cost + np.sum(np.where(act, h * D[u] * j * j, t(0))))
        for r, dim, mu, fr in self.cones:
            j = jar[r:r + dim]
            N = t(j[0] * mu)
            U = j[1:] * fr
            T = t(np.sqrt(np.dot(U, U)))
            top = N >= mu * T or (T <= 0 and N >= 0)
            bot = (not top) and (mu * N + T <= 0 or (T <= 0 and N < 0))
            if top:
                force[r:r + dim] = 0
                state[r:r + dim] = SAT
            elif bot:
                force[r:r + dim] = -D[r:r + dim] * j
                cost = t(cost + np.sum(h * D[r:r + dim] * j * j))
                state[r:r + dim] = QUAD
            else:
                Dm = t(D[r] / (mu * mu * (t(1) + mu * mu)))
                NmT = t(N - mu * T)
                cost = t(cost + h * Dm * NmT * NmT)
                fn = t(-Dm * NmT * mu)
                force[r] = fn
                force[r + 1:r + dim] = -fn * (U / T) * fr
                state[r:r + dim] = CONE
        return force, state, cost

    def gauss(self, Ma, qacc):
        """The Gauss term 0.5 (Ma - qfrc_smooth) . (qacc - qacc_smooth), in the dtype."""
        return self.t(np.sum(self.t(0.5) * (Ma - self.qfrc_smooth) * (qacc - self.qacc_smooth)))

    def cost(self, qacc):
        """Absolute cost at qacc, in the dtype (as a float32 engine that forms it absolutely would)."""
        qacc = np.asarray(qacc).astype(self.t)
        jar = self.J @ qacc - self.aref
        return self.t(self.update(jar)[2] + self.gauss(self.M @ qacc, qacc))

    # -- Newton: H = M + J' D_active J + cone blocks (primalConeFactor: H_cone = V'V, the exact Hessian) ----------
    def hessian(self, state, jar):
        """The Newton Hessian M + J' D_quad J + cone blocks for the active set `state` at the residual `jar`."""
        t = self.t
        Dq = np.where(state == QUAD, self.D, t(0))
        for r, dim, _mu, _fr in self.cones:
            Dq[r:r + dim] = np.where(state[r:r + dim] == QUAD, self.D[r:r + dim], t(0))
        H = self.M + (self.J.T * Dq) @ self.J
        for r, dim, mu, fr in self.cones:
            if state[r] != CONE:
                continue
            j = jar[r:r + dim]
            N = t(j[0] * mu)
            u = j[1:] * fr
            T = t(np.sqrt(np.dot(u, u)))
            Dm = t(self.D[r] / (mu * mu * (t(1) + mu * mu)))
            if T <= 0 or Dm <= 0:
                continue
            uh = u / T
            w = np.concatenate([np.ones(1, t), -uh * fr])
            Hc = (Dm * mu * mu) * np.outer(w, w)
            s = t(mu * mu - mu * (N / T))
            if s > 0:
                P = np.eye(dim - 1, dtype=t) - np.outer(uh, uh)
                Hc[1:, 1:] += (Dm * s) * (fr[:, None] * P * fr[None, :])
            Jc = self.J[r:r + dim]
            H = H + Jc.T @ Hc.astype(t) @ Jc
        return H.astype(t)


class Line:
    """The line search's view of one direction: PrimalPrepare + PrimalEval (shifted cost(alpha) - cost(0))."""

    def __init__(self, prob, qacc, Ma, Jaref, search, bug=None):
        t = self.t = prob.t
        self.p, self.bug = prob, bug
        self.search = search
        self.Mv = prob.M @ search
        self.Jv = prob.J @ search
        self.Jaref = Jaref
        ne = prob.ne
        qg1 = t(np.dot(search, Ma) - np.dot(prob.qfrc_smooth, search))
        qg2 = t(t(0.5) * np.dot(search, self.Mv))
        if ne:
            qg1 = t(qg1 + np.sum(self.Jv[:ne] * (prob.D[:ne] * Jaref[:ne])))
            qg2 = t(qg2 + np.sum(t(0.5) * (self.Jv[:ne] * prob.D[:ne] * self.Jv[:ne])))
        self.qg1, self.qg2 = qg1, qg2
        self.quad = []
        for r, dim, mu, fr in prob.cones:
            D, ja, jv = prob.D[r:r + dim], Jaref[r:r + dim], self.Jv[r:r + dim]
            q0 = t(t(0.5) * np.sum(ja * (D * ja)))
            q1 = t(np.sum(jv * (D * ja)))
            q2 = t(t(0.5) * np.sum(jv * D * jv))
            U = ja[1:] * fr
            self.quad.append((q0, q1, q2, t(ja[0] * mu), t(jv[0] * mu), t(np.sqrt(np.dot(U, U))),
                              t(D[0] / ((mu * mu) * (t(1) + mu * mu)))))
        self.neval = 0
        if bug == "ls_absolute":
            self.qacc0 = qacc
            self.c0 = prob.cost(qacc)

    def eval(self, alpha):
        """(cost(alpha) - cost(0), d/dalpha, d2/dalpha2) in the dtype, as PrimalEval."""
        t, p = self.t, self.p
        a = t(alpha)
        cost, d0, d1 = t(0), t(0), t(0)
        ne, nf = p.ne, p.nf
        h = t(0.5)
        if nf:
            s = slice(ne, ne + nf)
            st, dr, f, D = self.Jaref[s], self.Jv[s], p.floss[s], p.D[s]
            x = st + a * dr
            Rf = p.R[s] * f
            zs = np.where((-Rf < st) & (st < Rf), 0, np.where(st <= -Rf, -1, 1))
            zx = np.where((-Rf < x) & (x < Rf), 0, np.where(x <= -Rf, -1, 1))

            def fcost(v, z):
                return np.where(z == 0, h * D * v * v, np.where(z == -1, f * (-h * Rf - v), f * (-h * Rf + v)))

            same = np.where(zs == 0, h * D * (x - st) * (x + st), np.where(zs == -1, f * (st - x), f * (x - st)))
            c = np.where(zs == zx, same, fcost(x, zx) - fcost(st, zs))
            cost = t(cost + np.sum(c))
            d0 = t(d0 + np.sum(np.where(zx == 0, D * x * dr, np.where(zx == -1, -f * dr, f * dr))))
            d1 = t(d1 + np.sum(np.where(zx == 0, D * dr * dr, t(0))))
        u = p.uni
        if len(u):
            st, jv, D = self.Jaref[u], self.Jv[u], p.D[u]
            step = a * jv
            x = st + step
            act = x < 0
            djv = D * jv
            d0 = t(d0 + np.sum(np.where(act, x * djv, t(0))))
            d1 = t(d1 + np.sum(np.where(act, jv * djv, t(0))))
            c = np.where(act, np.where(st < 0, h * D * step * (st + x), h * D * x * x),
                         np.where(st < 0, -h * D * st * st, t(0)))
            cost = t(cost + np.sum(c))
        for (r, dim, mu, fr), quad in zip(p.cones, self.quad, strict=False):
            c, e0, e1 = self._cone(r, dim, mu, fr, quad, a)
            cost, d0, d1 = t(cost + c), t(d0 + e0), t(d1 + e1)
        cost = t(cost + a * a * self.qg2 + a * self.qg1)
        d0 = t(d0 + t(2) * a * self.qg2 + self.qg1)
        d1 = t(d1 + t(2) * self.qg2)
        if self.bug == "ls_guard":
            if d0 < 0:
                d1 = t(MINVAL)
        elif self.bug == "ls_guard1":
            d1 = max(d1, t(1))
        elif d1 <= 0:                            # PrimalEval's guard: "Linesearch objective is not convex"
            d1 = t(MINVAL)
        if self.bug == "ls_absolute":
            cost = t(p.cost(self.qacc0 + a * self.search) - self.c0)
        self.neval += 1
        return cost, d0, d1

    def _cone(self, r, dim, mu, fr, quad, a):
        t = self.t
        q0, q1, q2, U0, V0, T0, Dm = quad
        ja, jv = self.Jaref[r:r + dim], self.Jv[r:r + dim]
        N = t(U0 + a * V0)
        Uj = ja[1:] * fr
        Vj = jv[1:] * fr
        W = Uj + a * Vj
        Tsqr = t(np.dot(W, W))
        WV = t(np.dot(W, Vj))
        Tsqr_delta = t(np.sum(a * Vj * (Uj + W)))
        T = t(np.sqrt(Tsqr))
        h = t(0.5)

        def zone(n, tt):
            if tt <= 0:
                return 2 if n < 0 else 1
            if n >= mu * tt:
                return 1
            if mu * n + tt <= 0:
                return 2
            return 3

        z0 = 2 if (T0 <= 0 and U0 < 0) else (1 if T0 <= 0 else (1 if U0 >= mu * T0 else (2 if mu * U0 + T0 <= 0 else 3)))
        za = zone(N, T)
        if z0 == 1 and za == 1:
            c = t(0)
        elif z0 == 2 and za == 2:
            c = t(a * a * q2 + a * q1)
        elif z0 == 3 and za == 3:
            Td = t(Tsqr_delta / (T + T0))
            rd = t(a * V0 - mu * Td)
            r0 = t(U0 - mu * T0)
            c = t(h * Dm * rd * (t(2) * r0 + rd))
        elif z0 == 3 and za == 2:
            b0 = t(mu * U0 + T0)
            c = t(a * (a * q2 + q1) + h * Dm * b0 * b0)
        elif z0 == 2 and za == 3:
            b = t(mu * N + T)
            c = t(a * (a * q2 + q1) - h * Dm * b * b)
        elif z0 == 1 and za == 2:
            c = t(a * a * q2 + a * q1 + q0)
        elif z0 == 1 and za == 3:
            rr = t(N - mu * T)
            c = t(h * Dm * rr * rr)
        elif z0 == 3 and za == 1:
            r0 = t(U0 - mu * T0)
            c = t(-h * Dm * r0 * r0)
        elif z0 == 2 and za == 1:
            c = t(-q0)
        else:
            c = t(0)
        e0, e1 = t(0), t(0)
        if Tsqr <= 0:
            if N < 0:
                e0, e1 = t(t(2) * a * q2 + q1), t(t(2) * q2)
        elif N >= mu * T:
            pass
        elif mu * N + T <= 0:
            e0, e1 = t(t(2) * a * q2 + q1), t(t(2) * q2)
        else:
            What = W / T
            det = t(0)
            m = dim - 1
            for j in range(m):
                for k in range(j + 1, m):
                    djk = t(What[j] * Vj[k] - What[k] * Vj[j])
                    det = t(det + djk * djk)
            N1, T1 = V0, t(WV / T)
            e0 = t(Dm * (N - mu * T) * (N1 - mu * T1))
            e1 = t(Dm * ((N1 - mu * T1) * (N1 - mu * T1) + (N / T - mu) * (-mu * det)))
        return c, e0, e1


def _better(a, b):
    """primalBetterPnt: lower cost, ties by smaller |slope|.  Points are (alpha, cost, d0, d1)."""
    if a[1] < b[1] or (a[1] == b[1] and abs(a[2]) <= abs(b[2])):
        return a
    return b


def _pt(line, alpha):
    c, d0, d1 = line.eval(alpha)
    return (line.t(alpha), c, d0, d1)


def line_search(line, tolerance, ls_iterations, scale):
    """PrimalSearch + primalSearchBracket.  Returns (alpha, improvement = -(cost(alpha) - cost(0)), result code)."""
    t = line.t
    snorm = t(np.sqrt(np.dot(line.search, line.search)))
    line.snorm = snorm
    if snorm < MINVAL:
        return t(0), t(0), 1
    gtol = t(t(tolerance) * snorm / scale)
    p0 = _pt(line, 0.0)
    p1 = _pt(line, t(p0[0] - p0[2] / p0[3]))
    if abs(p1[2]) < gtol and (p1[0] == 0 or p1[1] < 0):
        return p1[0], t(-p1[1]), (2 if p1[0] == 0 else 0)
    direction = 1 if p1[2] < 0 else -1
    bracketed = (p0[2] < 0 and p1[2] > 0) or (p0[2] > 0 and p1[2] < 0)
    p2 = p0
    nstep = 0
    while p1[2] * direction <= -gtol and line.neval < ls_iterations:
        nxt = t(p1[0] - p1[2] / p1[3])
        if bracketed:
            inb = (nxt > 0 and nxt < p1[0]) if p1[0] > 0 else (nxt < 0 and nxt > p1[0])
            if not inb or nstep >= 2:
                break
        p2 = p1
        nstep += 1
        p1 = _pt(line, nxt)
        if abs(p1[2]) < gtol and p1[1] < 0:
            return p1[0], t(-p1[1]), 0
    if bracketed and p1[2] * direction < 0:
        p2 = p0
    if not bracketed and p1[2] * direction < 0 and line.neval >= ls_iterations:
        return p1[0], t(-p1[1]), 3
    return _bracket(line, p1, p2, gtol, ls_iterations)


def _bracket(line, p1, p2, gtol, ls_iterations):
    t = line.t
    if not ((p1[2] < 0 and p2[2] > 0) or (p1[2] > 0 and p2[2] < 0)):
        best = _better(p1, p2)
        if best[1] < 0:
            return best[0], t(-best[1]), 4
        return t(0), t(0), 5
    if p1[0] < p2[0]:
        pl, pr, tried_l, tried_r = p1, p2, False, True
    else:
        pl, pr, tried_l, tried_r = p2, p1, True, False
    wl, wr = t(1), t(1)
    tier, streak = 0, 0
    while line.neval < ls_iterations:
        lo, hi = pl[0], pr[0]
        width = t(hi - lo)
        mid = t(t(0.5) * (lo + hi))
        if width <= 0 or mid <= lo or mid >= hi:
            best = _better(pl, pr)
            if best[1] < 0:
                return best[0], t(-best[1]), 0
            return t(0), t(0), 7
        alpha, used_mid, used_newton, from_left, prev_slope = mid, False, False, False, t(0)
        if tier == 0:
            al = ar = t(0)
            vl = vr = False
            if not tried_l:
                al = t(pl[0] - pl[2] / pl[3])
                vl = lo < al < hi
            if not tried_r:
                ar = t(pr[0] - pr[2] / pr[3])
                vr = lo < ar < hi
            if vl and (not vr or -pl[2] <= pr[2]):
                alpha, tried_l, used_newton, from_left, prev_slope = al, True, True, True, t(-pl[2])
            elif vr:
                alpha, tried_r, used_newton, from_left, prev_slope = ar, True, True, False, t(pr[2])
            else:
                tier = 1
        if tier == 1:
            gl, gr = t(wl * pl[2]), t(wr * pr[2])
            denom = t(gr - gl)
            used_mid = True
            alpha = mid
            if denom > MINVAL:
                frac = t(min(max(t(-gl / denom), t(0.1)), t(0.9)))
                cand = t(lo + frac * (hi - lo))
                if lo < cand < hi:
                    alpha, used_mid = cand, False
        elif tier == 2:
            alpha, used_mid = mid, True
        pn = _pt(line, alpha)
        if abs(pn[2]) < gtol or pn[2] == 0:
            if pn[1] < 0:
                return pn[0], t(-pn[1]), 0
            return t(0), t(0), 7
        if pn[2] <= pl[2] or pn[2] >= pr[2]:
            if used_mid or alpha == mid:
                if pn[1] < 0:
                    return pn[0], t(-pn[1]), 0
                return t(0), t(0), 7
            tier = 2
            continue
        if pn[2] < 0:
            pl, tried_l, wl = pn, False, t(1)
            if wr > MINVAL:
                wr = t(wr * t(0.5))
        else:
            pr, tried_r, wr = pn, False, t(1)
            if wl > MINVAL:
                wl = t(wl * t(0.5))
        new_width = t(pr[0] - pl[0])
        if used_mid or new_width <= t(0.5) * width:
            tier, streak = 0, 0
        elif used_newton:
            streak += 1
            flipped = (pn[2] > 0) if from_left else (pn[2] < 0)
            fast = flipped or abs(pn[2]) <= t(0.5) * prev_slope
            if not fast or streak >= 3:
                tier = 1
        else:
            tier = 2
    best = _better(pl, pr)
    if best[1] < 0:
        return best[0], t(-best[1]), 4
    return t(0), t(0), 5


@_quiet
def search_step(prob, qacc, search, tolerance, ls_iterations, bug=None):
    """One line search of C's from the point qacc along `search` (Ma and Jaref formed afresh): (alpha, improvement,
    result code, number of evaluations).  The improvement is unscaled: -(cost(alpha) - cost(0))."""
    t = prob.t
    qacc = np.asarray(qacc).astype(t)
    search = np.asarray(search).astype(t)
    line = Line(prob, qacc, prob.M @ qacc, prob.J @ qacc - prob.aref, search, bug)
    a, imp, code = line_search(line, tolerance, ls_iterations, prob.scale)
    if bug == "ls_flip":
        a = t(-a)
    return a, imp, code, line.neval


def _hz_beta(grad, gradold, Mgrad, Mgradold, search, snorm, grad_norm, t, bug=None, jit=None):
    """primalHagerZhangBeta.  jit(value, scale): cg_update's rounding dither (None: plain arithmetic)."""
    def dot(a, b):
        v = t(np.dot(a, b))
        return v if jit is None else t(jit(v, np.dot(np.abs(a.astype(np.float64)), np.abs(b.astype(np.float64)))))

    if bug == "beta_zero":
        return t(0)
    if bug in ("beta_pr", "beta_fr"):
        den = t(np.dot(gradold, Mgradold))
        num = t(np.dot(grad - gradold, Mgrad)) if bug == "beta_pr" else t(np.dot(grad, Mgrad))
        b = t(num / den) if den > MINVAL else t(0)
        return max(t(0), b) if bug == "beta_pr" else b
    y = grad - gradold
    My = Mgrad - Mgradold
    if jit is not None:
        y = jit(y, np.abs(grad.astype(np.float64)) + np.abs(gradold.astype(np.float64)))
        My = jit(My, np.abs(Mgrad.astype(np.float64)) + np.abs(Mgradold.astype(np.float64)))
    d_dot_y = dot(search, y)
    if d_dot_y < MINVAL:
        return t(0)
    y_My = dot(y, My)
    y_Mg = dot(y, Mgrad)
    d_g = dot(search, grad)
    beta = t((y_Mg - t(2) * (y_My / d_dot_y) * d_g) / d_dot_y)
    if bug == "no_bound":
        return beta
    eta_k = t(t(-1) / max(t(MINVAL), t(snorm * min(t(0.01), grad_norm))))
    beta = max(eta_k, beta)
    if bug == "beta_clip":
        return max(t(0), beta)
    if bug == "beta_sign":
        return t(-beta)
    return beta


@_quiet
def solve(prob, newton, tolerance, iterations, ls_iterations, ls_tolerance, bug=None, record=False, chol=False):
    """mj_solPrimal(island=-1) after warmstart(), in prob's dtype.  Returns a dict: qacc, niter, stats (one tuple per
    iteration: improvement, gradient, alpha, neval, result), and with record=True `searches`: per line search
    (qacc at the start, search direction, alpha, unscaled improvement, result code, neval) and `carry`: per line
    search the Ma and Jaref the loop carries into it (advanced incrementally, as C).
    chol (Newton only): factor the Hessian as C does (mju_cholFactor, then mju_cholUpdate rank-1 updates
    between iterations, _chol_newton) and solve with mju_cholSolve, instead of a dense LAPACK solve of H; with
    record=True also `newton`: per Newton direction formed (qacc, Ma, Jaref, grad, search, state) in the dtype.
    prob.sums (set by _permute with a summation order, e.g. "tree", "lane8"): every float32 sum of the loop (M @ x,
    J @ x, J' f, the dots and sums of the line search, the cost, the Hessian) in that order (_reduce)."""
    if getattr(prob, "sums", None) and np is _np:
        with _summation(prob):
            return solve(prob, newton, tolerance, iterations, ls_iterations, ls_tolerance, bug=bug, record=record,
                         chol=chol)
    t = prob.t
    M, J = prob.M, prob.J
    tol = t(tolerance)
    # warmstart(): the cheaper of qacc_warmstart and qacc_smooth
    if prob.warmstart:
        qacc = prob.qacc_warmstart.copy()
        c_ws = prob.update(J @ qacc - prob.aref)[2]
        da = qacc - prob.qacc_smooth
        c_ws = t(c_ws + t(0.5) * np.dot(da, M @ da))
        c_sm = prob.update(J @ prob.qacc_smooth - prob.aref)[2]
        if c_ws > c_sm:
            qacc = prob.qacc_smooth.copy()
    else:
        qacc = prob.qacc_smooth.copy()
    out = {"stats": [], "searches": [] if record else None, "carry": [] if record else None}
    if prob.nefc == 0:
        out.update(qacc=prob.qacc_smooth.copy(), niter=0)
        return out
    Ma = M @ qacc
    Jaref = J @ qacc - prob.aref
    force, state, ccost = prob.update(Jaref)
    grad = Ma - prob.qfrc_smooth - J.T @ force
    cost = t(ccost + prob.gauss(Ma, qacc))
    scale = prob.scale
    Mgrad = np.linalg.solve(M, grad).astype(t)
    flg_gap = max(t(0), t(t(0.5) * scale * np.dot(grad, Mgrad))) < tol
    flg_grad = t(scale * np.sqrt(np.dot(grad, grad))) < tol
    done = flg_gap and ((not newton) or flg_grad)
    L = None
    if record and chol:
        out["newton"] = []
    if not done and newton:
        if chol:
            L = _chol_newton(prob, state, Jaref)
            Mgrad = chol_solve(L, grad, t)
        else:
            Mgrad = np.linalg.solve(prob.hessian(state, Jaref), grad).astype(t)
        done = flg_grad and max(t(0), t(t(0.5) * scale * np.dot(grad, Mgrad))) < tol
        if record and chol and not done:
            out["newton"].append((qacc.copy(), Ma.copy(), Jaref.copy(), grad.copy(), (-Mgrad).astype(t), state.copy()))
    search = -Mgrad if not done else None
    it = 0
    snorm = t(0)
    while not done and it < iterations:
        line = Line(prob, qacc, Ma, Jaref, search, bug if bug and bug.startswith("ls_") else None)
        alpha, ls_imp, code = line_search(line, t(tol * t(ls_tolerance)), ls_iterations, scale)
        if bug == "ls_flip":
            alpha = t(-alpha)
        snorm = line.snorm
        if record:
            out["searches"].append((qacc.copy(), search.copy(), alpha, ls_imp, code, line.neval))
            out["carry"].append((Ma.copy(), Jaref.copy()))
        if alpha == 0:
            break
        qacc = qacc + alpha * search
        Ma = Ma + alpha * line.Mv
        Jaref = Jaref + alpha * line.Jv
        gradold, Mgradold = grad, Mgrad
        oldcost = cost
        oldstate = state
        force, state, ccost = prob.update(Jaref)
        cost = t(ccost + prob.gauss(Ma, qacc))
        grad = Ma - prob.qfrc_smooth - J.T @ force
        if newton and chol:
            L = _chol_newton(prob, state, Jaref, L, oldstate)
            Mgrad = chol_solve(L, grad, t)
        elif newton:
            Mgrad = np.linalg.solve(prob.hessian(state, Jaref), grad).astype(t)
        else:
            Mgrad = np.linalg.solve(M, grad).astype(t)
        if bug == "stop_abs":
            improvement = t(scale * t(oldcost - cost))
        else:
            improvement = t(scale * ls_imp)
        grad_norm = t(np.sqrt(np.dot(grad, grad)))
        gradient = t(scale * grad_norm)
        decrement = max(t(0), t(t(0.5) * scale * np.dot(grad, Mgrad))) if newton else t(0)
        out["stats"].append((float(improvement), float(gradient), float(alpha), line.neval, code))
        it += 1
        if bug == "stop_abs":
            stop = improvement < tol
        elif bug == "stop_loose":
            stop = (improvement > 0 and improvement < t(1e4) * tol)
        else:
            stop = improvement > 0 and improvement < tol
        if stop or gradient < tol or (newton and decrement < tol) or bug == "stop_early":
            break
        if newton:
            search = -Mgrad
            if record and chol:
                out["newton"].append((qacc.copy(), Ma.copy(), Jaref.copy(), grad.copy(), search.copy(), state.copy()))
        else:
            beta = _hz_beta(grad, gradold, Mgrad, Mgradold, search, snorm, grad_norm, t, bug)
            search = -Mgrad + beta * search
    out.update(qacc=qacc, niter=it)
    return out


# --------------------------------------------------------------------------------------------------
# float64 assessment of one line-search step (metrics.check_line_search)
# --------------------------------------------------------------------------------------------------


@_quiet
def line_minimum(prob64, qacc, search):
    """The minimiser along the line and its shifted cost, float64: C's own line search with tolerance 0 and a budget
    of 200 evaluations (it stops at float64's precision floor), the better of that and alpha = 0."""
    a, imp, code, _ = search_step(prob64, qacc, search, 0.0, 200)
    return (float(a), -float(imp)) if imp > 0 else (0.0, 0.0)


@_quiet
def line_cost(prob64, qacc, search, alpha):
    """cost(qacc + alpha search) - cost(qacc) in float64, PrimalEval's formula (no cancellation of two costs)."""
    qacc = np.asarray(qacc, dtype=np.float64)
    search = np.asarray(search, dtype=np.float64)
    line = Line(prob64, qacc, prob64.M @ qacc, prob64.J @ qacc - prob64.aref, search)
    return float(line.eval(float(alpha))[0])


@_quiet
def cg_update(prob, qacc0, search0, grad0, Mgrad0, alpha, bug=None, perm=None, dither=None, Ma0=None, Jaref0=None):
    """One CG update of mj_solPrimal after the line search returned `alpha`: the step, the constraint
    update at the new point, the gradient, the preconditioned gradient and the Hager-Zhang direction, in prob's dtype
    and in C's order of operations (Ma, Jaref advanced incrementally from M qacc0, J qacc0 - aref; snorm = |search0|,
    the line search's own norm).  Inputs and outputs are in the model's dof order; perm (from _permute(prob, ...))
    puts the arithmetic in another summation order.  bug: one of the CG-direction defects listed at the top.
    dither: a seed.  Other summation orders change nothing where M is diagonal or J sparse, so they alone say nothing
    about the cancellation in grad = Ma - qfrc_smooth - J'f and in the gradient differences of beta.  With a dither
    every input (each component of qacc0, search0, grad0, Mgrad0, and alpha) first moves by -1, 0 or +1 unit in the
    last place, and every sum the update forms (Ma, Jaref, J'f, grad, M^-1 grad, the differences y, My and the four
    dot products of beta) moves by u eps sum|terms|, u uniform in [-1, 1]: one rounding of each sum at the size of
    its terms, what any correct order of the same sums may round to.
    Ma0, Jaref0: the start values the engine carries (MuJoCo advances both incrementally, so over iterations they
    drift from M qacc0, J qacc0 - aref); given, the update starts from them instead (Ma0 in dof order, Jaref0 one
    value per MuJoCo efc row).
    Returns {"qacc", "grad", "Mgrad", "beta", "search", "Jv"}; None when alpha is 0 (C leaves the loop: no new
    direction).  Jv = J search, one value per MuJoCo efc row (what the next line search's PrimalPrepare forms).
    search0 None: the FIRST direction, at the start point qacc0 itself (mj_solPrimal before its loop:
    Ma = M qacc0, Jaref = J qacc0 - aref, the constraint update, grad, Mgrad = M^-1 grad, search = -Mgrad); grad0,
    Mgrad0 and alpha are not used, beta is 0."""
    t = prob.t
    first = search0 is None
    if first:
        search0 = grad0 = Mgrad0 = np.zeros(prob.nv)
        alpha = 0.0
    elif t(alpha) == 0:
        return None
    perm = np.arange(prob.nv) if perm is None else np.asarray(perm)
    q0, s0, g0, mg0 = (np.asarray(v, dtype=np.float64)[perm].astype(t) for v in (qacc0, search0, grad0, Mgrad0))
    a = t(alpha)
    jit = None
    if dither is not None:
        rng = np.random.default_rng([int(dither), 122])
        eps = float(np.finfo(t).eps)

        def ulp(v):
            v = np.asarray(v, dtype=t)
            step = rng.integers(-1, 2, size=v.shape)
            return np.where(step > 0, np.nextafter(v, t(np.inf)), np.where(step < 0, np.nextafter(v, t(-np.inf)), v))

        def jit(v, scale):
            v = np.asarray(v, dtype=t)
            return (v.astype(np.float64) + rng.uniform(-1, 1, size=v.shape) * eps * np.asarray(scale)).astype(t)

        q0, s0, g0, mg0 = ulp(q0), ulp(s0), ulp(g0), ulp(mg0)
        a = t(ulp(np.array([a]))[0])

    def A(m):
        return np.abs(m.astype(np.float64))

    Mv, Jv = prob.M @ s0, prob.J @ s0
    qacc = q0 + a * s0
    m0 = prob.M @ q0 if Ma0 is None else np.asarray(Ma0, dtype=np.float64)[perm].astype(t)
    j0 = (prob.J @ q0 - prob.aref) if Jaref0 is None else np.asarray(Jaref0, dtype=np.float64).astype(t)
    Ma = m0 + a * Mv
    Jaref = j0 + a * Jv
    if jit is not None:
        Ma = jit(Ma, A(prob.M) @ A(q0) + A(m0) + abs(float(a)) * (A(prob.M) @ A(s0)))
        Jaref = jit(Jaref, A(prob.J) @ A(q0) + A(prob.aref) + A(j0) + abs(float(a)) * (A(prob.J) @ A(s0)))
    force = prob.update(Jaref)[0]
    qfrc = prob.J.T @ force
    if jit is not None:
        qfrc = jit(qfrc, A(prob.J).T @ A(force))
    grad = Ma - prob.qfrc_smooth - qfrc
    if jit is not None:
        grad = jit(grad, A(Ma) + A(prob.qfrc_smooth) + A(qfrc))
    Mgrad = np.linalg.solve(prob.M, grad).astype(t)
    if jit is not None:
        # a backward-stable solve: the solution of (M + dM) x = grad with |dM| <= eps |M|
        Mgrad = jit(Mgrad, A(np.linalg.inv(prob.M.astype(np.float64))) @ (A(prob.M) @ A(Mgrad)))
    if first:
        beta = t(0)
        search = -Mgrad
    else:
        snorm = t(np.sqrt(np.dot(s0, s0)))
        grad_norm = t(np.sqrt(np.dot(grad, grad)))
        beta = _hz_beta(grad, g0, Mgrad, mg0, s0, snorm, grad_norm, t, bug, jit)
        search = -Mgrad + beta * s0
    Jv_new = prob.J @ search
    if jit is not None:
        Jv_new = jit(Jv_new, A(prob.J) @ A(search))
    out = {"beta": beta, "Jv": Jv_new.astype(np.float64)}
    for k, v in (("qacc", qacc), ("grad", grad), ("Mgrad", Mgrad), ("search", search)):
        w = np.empty(prob.nv, np.float64)
        w[perm] = v
        out[k] = w
    return out


# --------------------------------------------------------------------------------------------------
# Newton direction: dense mju_cholFactor / mju_cholSolve / mju_cholUpdate in the dtype
# --------------------------------------------------------------------------------------------------

# Deliberate Newton-direction defects selectable with newton_update's `bug` argument
# (metrics.check_newton_direction must detect them):
#   "drop_row"   the curvature D_i J_i' J_i of one active (quadratic) row left out of H (newton_update's drop=row)
#   "sign"       search = +H^-1 grad
#   "mass_only"  H = M (the CG preconditioner instead of the Newton Hessian)
# newton_update's dither of H: every row's curvature counts NEWTON_HISTORY times on top of the active rows'.  C's
# factor carries the rounding of rank-1 updates and downdates of rows that switched, some several times over a solve;
# measured: at 1 C's own float32 loop on quadratic_frictionloss ends 1.5 x over the kernel bound, at 4 0.57 x
NEWTON_HISTORY = 4.0


def _dither_fns(t, seed, tag):
    """cg_update's rounding dither: ulp(v) moves each value by -1, 0 or +1 unit in the last place; jit(v, scale) moves
    a sum by u eps scale, u uniform in [-1, 1] (scale: the sum of the absolute values of its terms)."""
    rng = np.random.default_rng([int(seed), tag])
    eps = float(np.finfo(t).eps)

    def ulp(v):
        v = np.asarray(v, dtype=t)
        step = rng.integers(-1, 2, size=v.shape)
        return np.where(step > 0, np.nextafter(v, t(np.inf)), np.where(step < 0, np.nextafter(v, t(-np.inf)), v))

    def jit(v, scale):
        v = np.asarray(v, dtype=t)
        return (v.astype(np.float64) + rng.uniform(-1, 1, size=v.shape) * eps * np.asarray(scale)).astype(t)

    return ulp, jit


def chol_factor(H, t, mindiag=MINVAL, jit=None):
    """mju_cholFactor (its scalar equivalent: column j's diagonal, then the rows below it), in dtype t, on the lower
    triangle of H.  Returns (L, rank); a pivot below mindiag is set to sqrt(mindiag) and its column cleared."""

    def A(m):
        return np.abs(np.asarray(m, dtype=np.float64))

    L = np.tril(np.asarray(H)).astype(t)
    n = L.shape[0]
    rank = n
    for j in range(n):
        row = L[j, :j]
        tmp = L[j, j]
        if j:
            tmp = t(tmp - t(np.dot(row, row)))
            if jit is not None:
                tmp = t(jit(tmp, abs(float(L[j, j])) + float(np.dot(A(row), A(row)))))
        if not (tmp >= mindiag):
            L[j, j] = t(np.sqrt(t(mindiag)))
            L[j + 1:, j] = 0
            rank -= 1
            continue
        L[j, j] = t(np.sqrt(tmp))
        inv = t(t(1) / L[j, j])
        if j:
            s = (L[j + 1:, j] - (L[j + 1:, :j] @ row).astype(t)).astype(t)
            if jit is not None:
                s = jit(s, A(L[j + 1:, j]) + A(L[j + 1:, :j]) @ A(row))
            L[j + 1:, j] = (s * inv).astype(t)
        else:
            L[1:, 0] = (L[1:, 0] * inv).astype(t)
    return L, rank


def chol_solve(L, b, t, jit=None):
    """mju_cholSolve: L y = b forward, then L' x = y backward (diagonal reciprocals, as the 4-row blocked code)."""

    def A(m):
        return np.abs(np.asarray(m, dtype=np.float64))

    x = np.asarray(b).astype(t).copy()
    n = len(x)
    inv = (t(1) / np.diag(L)).astype(t)
    for i in range(n):
        if i:
            v = t(x[i] - t(np.dot(L[i, :i], x[:i])))
            if jit is not None:
                v = t(jit(v, abs(float(x[i])) + float(np.dot(A(L[i, :i]), A(x[:i])))))
            x[i] = v
        x[i] = t(x[i] * inv[i])
    for i in range(n - 1, -1, -1):
        x[i] = t(x[i] * inv[i])
        if i and x[i]:
            v = (x[:i] - L[i, :i] * x[i]).astype(t)
            if jit is not None:
                v = jit(v, A(x[:i]) + A(L[i, :i]) * abs(float(x[i])))
            x[:i] = v
    return x


def chol_update(L, x, plus, t):
    """mju_cholUpdate: the factor of L L' +/- x x' (plus: True adds), column by column.  Returns (L, rank)."""
    L = np.array(L, dtype=t)
    x = np.asarray(x).astype(t).copy()
    n = L.shape[0]
    rank = n
    for k in range(n):
        xk = x[k]
        if not xk:
            continue
        Lkk = L[k, k]
        tmp = t(Lkk * Lkk + (xk * xk if plus else -(xk * xk)))
        if not (tmp >= MINVAL):
            tmp = t(MINVAL)
            rank -= 1
        r = t(np.sqrt(tmp))
        c0 = t(r / Lkk)
        cinv0 = t(t(1) / c0)
        s0 = t(xk / Lkk)
        ss0 = s0 if plus else t(-s0)
        L[k, k] = r
        if k + 1 >= n:
            break
        m = ((L[k + 1:, k] + ss0 * x[k + 1:]) * cinv0).astype(t)
        L[k + 1:, k] = m
        x[k + 1:] = (c0 * x[k + 1:] - s0 * m).astype(t)
    return L, rank


@_quiet
def newton_update(prob, qacc, Ma=None, Jaref=None, bug=None, drop=None, perm=None, dither=None, state=None):
    """The Newton direction of mj_solPrimal at the point qacc, in prob's dtype: constraint update
    (force, state), grad = Ma - qfrc_smooth - J'f, the Hessian H = M + J' D_quad J + cone blocks (Problem.hessian),
    L = mju_cholFactor(H), Mgrad = mju_cholSolve(L, grad), search = -Mgrad.  A fresh factorization: C rank-1
    updates its factor between iterations (HessianIncremental), which solve(..., chol=True) replays.
    Ma, Jaref: the engine's own values at qacc (MuJoCo advances both incrementally); None: M qacc, J qacc - aref.
    state: per MuJoCo efc row, the active set to build H from (None: the update's own); the forces still come from
    the update.  perm, dither: another summation order (_permute(prob, ...)) and cg_update's rounding dither (each
    input +-1 unit in the last place, each sum -- Ma, Jaref, J'f, grad, H, every dot product of the factorization
    and of the two triangular solves -- moved by u eps sum|terms|; H's sum counts the curvature of every row, active
    or not, for the rank-1 update history of C's factor).  bug: "drop_row", "sign" or "mass_only" (drop: the efc
    row).
    Returns {"grad", "Mgrad", "search", "state", "rank"} in the model's dof order."""
    t = prob.t
    perm = np.arange(prob.nv) if perm is None else np.asarray(perm)

    def A(m):
        return np.abs(np.asarray(m, dtype=np.float64))

    ulp = jit = None
    if dither is not None:
        ulp, jit = _dither_fns(t, dither, 76)
    q = np.asarray(qacc, dtype=np.float64)[perm].astype(t)
    if ulp is not None:
        q = ulp(q)
    if Ma is None:
        Ma = (prob.M @ q).astype(t)
        if jit is not None:
            Ma = jit(Ma, A(prob.M) @ A(q))
    else:
        Ma = np.asarray(Ma, dtype=np.float64)[perm].astype(t)
        Ma = ulp(Ma) if ulp is not None else Ma
    if Jaref is None:
        Jaref = (prob.J @ q - prob.aref).astype(t)
        if jit is not None:
            Jaref = jit(Jaref, A(prob.J) @ A(q) + A(prob.aref))
    else:
        Jaref = np.asarray(Jaref, dtype=np.float64).astype(t)
        Jaref = ulp(Jaref) if ulp is not None else Jaref
    force, st, _ = prob.update(Jaref)
    qfrc = (prob.J.T @ force).astype(t)
    if jit is not None:
        qfrc = jit(qfrc, A(prob.J).T @ A(force))
    grad = (Ma - prob.qfrc_smooth - qfrc).astype(t)
    if jit is not None:
        grad = jit(grad, A(Ma) + A(prob.qfrc_smooth) + A(qfrc))
    hs = st.copy() if state is None else np.asarray(state).astype(np.int8).copy()
    if bug == "drop_row":
        hs[int(drop)] = SAT
    H = prob.M.copy() if bug == "mass_only" else prob.hessian(hs, Jaref)
    if jit is not None:
        # C's factor is not a fresh factorization of H: between iterations it is rank-1 updated and downdated
        # (HessianIncremental), so L L' = H + E with E of the order eps x the curvature of every row that was ever
        # added or removed, not only of the rows active now -- the dither of H takes all rows' |D_i| |J_i|'|J_i|
        Dq = np.where(hs == QUAD, A(prob.D), 0.0)
        H = jit(H, A(prob.M) + (A(prob.J).T * (Dq + NEWTON_HISTORY * A(prob.D))) @ A(prob.J)
                + A(H.astype(np.float64) - prob.M - (prob.J.T.astype(np.float64) * Dq) @ prob.J))
    L, rank = chol_factor(H, t, jit=jit)
    Mgrad = chol_solve(L, grad, t, jit)
    search = Mgrad.copy() if bug == "sign" else (-Mgrad).astype(t)
    out = {"state": st, "rank": rank}
    for k, v in (("grad", grad), ("Mgrad", Mgrad), ("search", search)):
        w = np.empty(prob.nv, np.float64)
        w[perm] = v
        out[k] = w
    return out


def _chol_newton(prob, state, Jaref, L=None, oldstate=None):
    """C's factor of the Newton Hessian after a constraint update: FactorizeHessian at the start, then
    HessianIncremental -- for pyramidal and frictionless problems (dense: H is not kept, L is updated in place)
    rank-1 updates of L by sqrt(D_i) J_i for each row whose quadratic state changed, in row order, and a full
    refactorization from M + J'DJ when an update loses rank.  With elliptic cones the cone-inclusive H is factored
    afresh every iteration (C's cone-fold path).  Returns L."""
    t = prob.t
    if L is None or prob.cones:
        return chol_factor(prob.hessian(state, Jaref), t)[0]
    for i in range(prob.nefc):
        was, now = oldstate[i] == QUAD, state[i] == QUAD
        if was == now:
            continue
        x = (prob.J[i] * t(np.sqrt(prob.D[i]))).astype(t)
        L, rank = chol_update(L, x, now, t)
        if rank < prob.nv:
            return chol_factor(prob.hessian(state, Jaref), t)[0]
    return L


# --------------------------------------------------------------------------------------------------
# a golden adapter whose solver is this replay in the data's dtype
# --------------------------------------------------------------------------------------------------


def adapter(bug=None, permute=False):
    """A GoldenAdapter("arith") whose solve_cg / solve_newton run C's solver loop (this file) in the data's dtype
    (float32: runner.ALLOW "solve32"; float64: "solve64"), then the forces of that qacc in that dtype's arithmetic
    (mjref.constraint_force_arith).  permute: False (C's order),
    True (degrees of freedom reversed), an int seed (a random order of the degrees of freedom) or a summation order
    of a compiled kernel ("tree", "lane8", ...; segments.SOLVE32_SUMS, _reduce): the same algorithm with other
    summation orders, as a kernel against its NumPy reference.  bug: one of the line-search or solver defects listed
    at the top."""
    from tests.support.mujoco_reference import adapters as _ad

    class Solver32Adapter(_ad.GoldenAdapter):
        def __init__(self):
            super().__init__("arith")
            self.name = "solver32" + (f"[{bug}]" if bug else "") + (f"[order {permute}]" if permute is not False else "")

        def run_segment(self, m, d, segment, *, device="reference"):
            if segment not in ("solve_cg", "solve_newton") or d.dtype not in (np.float32, np.float64):
                return super().run_segment(m, d, segment, device=device)
            out = d.clone()
            mjm = self._model(m, d.dtype)
            with mjref.unblocked():
                for di in out.ds:
                    if di.nefc == 0:
                        mj.mj_fwdConstraint(mjm, di)
                        mjref.constraint_force_arith(mjm, di, d.dtype)
                        continue
                    p = Problem(mjm, di, d.dtype.type)
                    perm = _permute(p, permute)
                    o = mjm.opt
                    r = solve(p, int(o.solver) == int(mujoco.mjtSolver.mjSOL_NEWTON), float(o.tolerance),
                              int(o.iterations), int(o.ls_iterations), float(o.ls_tolerance), bug=bug)
                    q = np.empty_like(r["qacc"])
                    q[perm] = r["qacc"]
                    di.qacc[:] = q.astype(np.float64)
                    mjref.constraint_force_arith(mjm, di, d.dtype)
            return out

    return Solver32Adapter()


def _permute(p, how):
    """Put the degrees of freedom of problem p in another order (how: False none, True reversed, int a random order
    from that seed) and the unilateral rows with them.  Returns perm: the replay's dof i is the model's dof perm[i].
    how a string (segments.SOLVE32_SUMS): a summation order of solve()'s float32 sums (p.sums; _reduce), optionally
    with "+rev" or "+<seed>" (the dofs reversed / in a random order, as above) and "+chol" (the dense solves of
    M and H by a fresh Cholesky factorisation, chol_factor / chol_solve, instead of LAPACK): "tree", "lane16+rev",
    "lane4+22", "tree+chol"."""
    nv = p.nv
    if isinstance(how, str):
        sums, *rest = how.split("+")
        _reduce(np.zeros((1, 1), np.float32), sums)     # an unknown order fails here, not in the middle of a solve
        p.sums, p.chol = sums, "chol" in rest
        dof = [r for r in rest if r != "chol"]
        if len(dof) > 1 or (dof and dof[0] != "rev" and not dof[0].isdigit()):
            raise ValueError(f"unknown summation order {how!r}")
        return _permute(p, (True if dof[0] == "rev" else int(dof[0])) if dof else False)
    if how is False or how is None:
        return np.arange(nv)
    rng = None if how is True else np.random.default_rng(int(how))
    perm = np.arange(nv)[::-1] if how is True else rng.permutation(nv)
    p.M = np.ascontiguousarray(p.M[perm][:, perm])
    p.J = np.ascontiguousarray(p.J[:, perm])
    for f in ("qfrc_smooth", "qacc_smooth", "qacc_warmstart"):
        setattr(p, f, np.ascontiguousarray(getattr(p, f)[perm]))
    p.uni = p.uni[::-1].copy() if how is True else p.uni[rng.permutation(len(p.uni))]
    return perm


# --------------------------------------------------------------------------------------------------
# summation orders of a compiled kernel
# --------------------------------------------------------------------------------------------------
# A kernel compiled for the device does not add the terms of a dot product one after another in dof order: it adds
# them pairwise (a reduction tree across partitions) or into B vector-lane accumulators (element k into lane k % B)
# whose lanes are then added pairwise.  The dof permutations of segments.SOLVE32_ORDERS keep C's left-to-right adds
# and only reorder the terms; on the solver test cases a tree or a 32-lane accumulator in C's float32 loop ended up
# to 3.76 x (quadratic_frictionloss, Newton validation) outside 8 x their spread.  solve() of a problem whose
# _permute was given one of these orders runs every float32 sum in it: M @ x, J @ x, J' f, the line search's dots
# and sums, the cost, the Hessian; "+chol" also solves with M and H by a fresh Cholesky factorisation (chol_factor,
# chol_solve) instead of LAPACK, as a kernel would.  The arithmetic of every term is C's; only the order of the
# additions changes.
#   "tree"     pairwise: x0+x1, x2+x3, ... then the same on the partial sums (an odd one out padded with 0)
#   "laneB"    B accumulators (B an integer), then the B lanes as a tree; with n <= B it is "tree"
#   "chunkB"   tiles of B added in order, then the tile sums in order
#   "seq"      left to right (C's own order, element by element); "rev" right to left
#   "...+rev", "...+<seed>", "...+chol"   with the dofs reversed / in a random order, with Cholesky solves (_permute)
# float64 problems are never affected (the float64 rule solve64 uses the dof orders only).


def _reduce(P, how):
    """Sum the last axis of P (an array of float32 terms) in the summation order `how` (see above)."""
    P = _np.asarray(P)
    t = P.dtype.type
    n = P.shape[-1]
    if n == 0:
        return _np.zeros(P.shape[:-1], P.dtype)

    def tree(Q):
        while Q.shape[-1] > 1:
            if Q.shape[-1] % 2:
                Q = _np.concatenate([Q, _np.zeros(Q.shape[:-1] + (1,), Q.dtype)], -1)
            Q = (Q[..., 0::2] + Q[..., 1::2]).astype(t)
        return Q[..., 0]

    if how in ("seq", "rev"):
        Q = P if how == "seq" else P[..., ::-1]
        r = Q[..., 0].copy()
        for k in range(1, n):
            r = (r + Q[..., k]).astype(t)
    elif how == "tree":
        r = tree(P)
    elif how.startswith("lane") or how.startswith("chunk"):
        B = int(how[4:] if how.startswith("lane") else how[5:])
        m = -(-n // B) * B
        Q = _np.concatenate([P, _np.zeros(P.shape[:-1] + (m - n,), P.dtype)], -1).reshape(P.shape[:-1] + (m // B, B))
        if how.startswith("lane"):
            acc = Q[..., 0, :].copy()
            for k in range(1, m // B):
                acc = (acc + Q[..., k, :]).astype(t)
            r = tree(acc)
        else:
            s = Q[..., 0].copy()
            for k in range(1, B):
                s = (s + Q[..., k]).astype(t)
            r = s[..., 0].copy()
            for k in range(1, m // B):
                r = (r + s[..., k]).astype(t)
    else:
        raise ValueError(f"unknown summation order {how!r}")
    return _np.asarray(r, dtype=P.dtype)


_SUMS = {"how": None, "chol": False}


def _sum_dot(a, b, out=None):
    a, b = _np.asarray(a), _np.asarray(b)
    if a.ndim == 1 and b.ndim == 1 and a.dtype == _np.float32 and out is None:
        return _reduce(a * b, _SUMS["how"])[()]
    return _np.dot(a, b, out=out)


def _sum_sum(a, axis=None, **k):
    a = _np.asarray(a)
    if axis is None and not k and a.dtype == _np.float32:
        return _reduce(a.reshape(-1), _SUMS["how"])[()]
    return _np.sum(a, axis=axis, **k)


def _sum_solve(A, b):
    A, b = _np.asarray(A), _np.asarray(b)
    if not _SUMS["chol"] or A.dtype != _np.float32:
        return _np.linalg.solve(A, b)
    t = A.dtype.type
    return chol_solve(chol_factor(A.copy(), t)[0], b, t)


class _SumNp:
    """numpy, but dot and sum of float32 vectors in the current summation order (_summation), and with "+chol" its
    dense solves by Cholesky."""
    dot = staticmethod(_sum_dot)
    sum = staticmethod(_sum_sum)
    linalg = type("linalg", (), {"solve": staticmethod(_sum_solve),
                                 "__getattr__": lambda self, k: getattr(_np.linalg, k)})()

    def __getattr__(self, k):
        return getattr(_np, k)


class _Summed(_np.ndarray):
    """A float32 matrix (M, J of a problem) whose products sum each row's terms in the current summation order."""

    def __matmul__(self, other):
        A, x = _np.asarray(self), _np.asarray(other)
        if A.dtype != _np.float32 or _SUMS["how"] is None:
            return A @ x
        if x.ndim == 1:
            return _reduce(A * x[None, :], _SUMS["how"])
        return _np.stack([_reduce(A * x[:, j][None, :], _SUMS["how"]) for j in range(x.shape[1])],
                         axis=1).view(_Summed)

    def __rmatmul__(self, other):
        o = _np.asarray(other)
        if o.ndim == 1:
            return _np.asarray(self).T.view(_Summed) @ o
        return (_np.asarray(self).T.view(_Summed) @ o.T).T

    def __array_wrap__(self, arr, context=None, return_scalar=False):
        return arr.view(_Summed) if arr.ndim == 2 else _np.asarray(arr)


class _summation:
    """Run solve() of a problem with p.sums in that summation order: the module's `np` is _SumNp and p.M, p.J are
    _Summed while inside (one process, one solve at a time: not safe across threads)."""

    def __init__(self, p):
        self.p = p

    def __enter__(self):
        global np
        self.saved = (_SUMS["how"], _SUMS["chol"], np, self.p.M, self.p.J)
        _SUMS["how"], _SUMS["chol"] = self.p.sums, getattr(self.p, "chol", False)
        np = _SumNp()
        self.p.M, self.p.J = _np.asarray(self.p.M).view(_Summed), _np.asarray(self.p.J).view(_Summed)
        return self

    def __exit__(self, *exc):
        global np
        _SUMS["how"], _SUMS["chol"], np, M, J = self.saved
        self.p.M, self.p.J = _np.asarray(M), _np.asarray(J)
        return False
