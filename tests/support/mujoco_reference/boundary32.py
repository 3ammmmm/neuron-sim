# Copyright 2021 DeepMind Technologies Limited
# Copyright (c)2010,2011 Daniel Fiser <danfis@danfis.cz>
# Copyright (c)2010 Daniel Fiser <danfis@danfis.cz>
# Copyright (c)2010-2013 Daniel Fiser <danfis@danfis.cz>
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Adapted from https://github.com/danfis/libccd; upstream terms apply to the original portions.
# libccd terms (the conditions and the disclaimer): LICENSES/BSD-3-Clause-libccd.txt.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0); src/mpr.c, src/vec3.c, src/ccd/vec3.h
#   (libccd 2.1).
# Changes: C -> Python, written once for any float type (Python float or a float32 scalar type).
"""MuJoCo's libccd convex path (MPR, normal correction, the multiCCD step) replayed in a chosen float type.

MuJoCo keeps a contact when a number crosses a threshold: its distance against the margin (every collision
function: mjc_PlaneBox's `dist + ldist > margin`, mjc_PlaneCylinder's `<= margin`, polygonClip's `<= margin` in
the GJK multi-contact step, `mjc_ccd(...) < 0`, libccd's MPR finding the margin-inflated shapes intersect), or,
on the libccd path (nativeccd off), the multiCCD step's `mjc_isDistinctContact`: a contact found after
perturbing the geoms by 1e-3 rad is added only when it is farther than 1e-3 x min(rbound) from every contact
already found.  When the float64 number sits within float32 rounding of its threshold, a correct float32 engine
keeps a different number of contacts than C.

This module holds the replay of the libccd path, written once for any float type: libccd's ccdMPRPenetration
with the contact position (findPos) and normal, MuJoCo's margin-inflated support, mjc_fixNormal and the
multiCCD loop of mjc_SubConvex.  With `Ar(float)` the arithmetic is that of C; with `Ar(np.float32)` it is the
same code with every operation rounded to float32.  `legacy_cylinder_pair_cases` builds cylinder pairs on which
the two disagree on the number of contacts, or agree on three or more well-separated ones.

Status: not verified by a test run. It follows code that was compared with MuJoCo 4.1.0 in float64,
pose by pose.
"""

import math

import numpy as np

from tests.support.mujoco_reference import gjk32

PLANE, HFIELD, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH = range(8)


class Ar:
    """Float type, libccd's CCD_EPS (DBL_EPSILON in both builds) and MuJoCo's mjMINVAL."""

    def __init__(self, F):
        self.F, self.Z, self.ONE, self.HALF = F, F(0), F(1), F(0.5)
        self.EPS = F(2.220446049250313e-16)
        self.MINVAL = F(1e-15)
        self.sqrt = math.sqrt if F is float else (lambda x: F(math.sqrt(x)))

    def zero(self, x):
        """libccd's ccdIsZero: |x| below CCD_EPS."""
        return abs(x) < self.EPS

    def eq(self, a, b):
        """libccd's ccdEq: a and b equal within CCD_EPS, absolute or relative to the larger magnitude."""
        ab = abs(a - b)
        return ab < self.EPS or ab < self.EPS * max(abs(a), abs(b))


def _sub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def _add(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def _scl(a, s): return [a[0] * s, a[1] * s, a[2] * s]
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def _mv(m, v): return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
                       m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]
def _mtv(m, v): return [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
                        m[2] * v[0] + m[5] * v[1] + m[8] * v[2]]


def _mm(a, b):
    return [a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
            a[0] * b[2] + a[1] * b[5] + a[2] * b[8], a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
            a[3] * b[1] + a[4] * b[4] + a[5] * b[7], a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
            a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
            a[6] * b[2] + a[7] * b[5] + a[8] * b[8]]


def _normalize(A, v):
    """mju_normalize3."""
    n = A.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < A.MINVAL:
        return [A.ONE, A.Z, A.Z], n
    inv = A.ONE / n
    return [v[0] * inv, v[1] * inv, v[2] * inv], n


# ------------------------------------------------------------------------------------------------ libccd path

class Geom:
    """mjCCDObj of a geom for libccd: mjccd_support (margin-inflated) and mjccd_center; pos / mat are rotated in
    place by the multiCCD step."""

    def __init__(self, A, kind, pos, mat, size, margin):
        F = A.F
        self.A, self.kind = A, kind
        self.pos, self.mat = [F(float(x)) for x in pos], [F(float(x)) for x in mat]
        self.size, self.margin = [F(float(x)) for x in size], F(float(margin))
        self.pos0, self.mat0 = list(self.pos), list(self.mat)

    def reset(self):
        """Put the geom back at the pose it was created with."""
        self.pos, self.mat = list(self.pos0), list(self.mat0)

    def center(self):
        """mjccd_center: the geom position."""
        return list(self.pos)

    def support(self, d):
        """mjccd_support: the support point in the global direction d, pushed out by half the margin."""
        A, m, s = self.A, self.mat, self.size

        def sg(x):
            return A.ONE if x > 0 else (-A.ONE if x < 0 else A.Z)

        ld = _mtv(m, d)
        if self.kind == SPHERE:
            r = _scl(ld, s[0])
        elif self.kind == CAPSULE:
            r = _scl(ld, s[0])
            r[2] = r[2] + sg(ld[2]) * s[1]
        elif self.kind == CYLINDER:
            t = A.sqrt(ld[0] * ld[0] + ld[1] * ld[1])
            r = [ld[0] / t * s[0], ld[1] / t * s[0]] if t > A.MINVAL else [A.Z, A.Z]
            r.append(sg(ld[2]) * s[1])
        elif self.kind == BOX:
            r = [sg(ld[0]) * s[0], sg(ld[1]) * s[1], sg(ld[2]) * s[2]]
        elif self.kind == ELLIPSOID:      # mjccd_support: scale by the sizes, mju_normalize3, scale again
            r, _ = _normalize(A, [ld[0] * s[0], ld[1] * s[1], ld[2] * s[2]])
            r = [r[0] * s[0], r[1] * s[1], r[2] * s[2]]
        else:
            raise ValueError(self.kind)
        two = A.F(2)
        r = [r[0] + ld[0] * self.margin / two, r[1] + ld[1] * self.margin / two, r[2] + ld[2] * self.margin / two]
        return _add(_mv(m, r), self.pos)


class Skip(Exception):
    """libccd's touching / segment cases (origin on v1 or on v0-v1): not replayed, the pose is dropped."""


def _supp(g1, g2, d):
    v1 = g1.support(d)
    v2 = g2.support(_scl(d, -g1.A.ONE))
    return (_sub(v1, v2), v1, v2)


def _vnorm(A, d):
    """ccdVec3Normalize: the vector is returned as it is when its norm is below CCD_EPS."""
    n = A.sqrt(_dot(d, d))
    return d if n < A.EPS else _scl(d, A.ONE / n)


def _pdir(A, P):
    return _vnorm(A, _cross(_sub(P[2][0], P[1][0]), _sub(P[3][0], P[1][0])))


def _reach(A, P, v4, d, tol):
    gap = min(_dot(v4, d) - _dot(P[1][0], d), _dot(v4, d) - _dot(P[2][0], d), _dot(v4, d) - _dot(P[3][0], d))
    return A.eq(gap, tol) or gap < tol


def _expand(A, P, s4):
    v4 = s4[0]
    c = _cross(v4, P[0][0])
    if _dot(P[1][0], c) > A.Z:
        P[1 if _dot(P[2][0], c) > A.Z else 3] = s4
    else:
        P[2 if _dot(P[3][0], c) > A.Z else 1] = s4


def _segd2(A, x0, b):
    d = _sub(b, x0)
    t = -A.ONE * _dot(x0, d) / _dot(d, d)
    w = x0 if (t < A.Z or A.zero(t)) else (b if (t > A.ONE or A.eq(t, A.ONE)) else _add(_scl(d, t), x0))
    return _dot(w, w), w


def _trid2(A, x0, B, C):
    """ccdVec3PointTriDist2(origin, x0, B, C, witness)."""
    d1, d2, a = _sub(B, x0), _sub(C, x0), x0
    v, w, p, q, r = _dot(d1, d1), _dot(d2, d2), _dot(a, d1), _dot(a, d2), _dot(d1, d2)
    den = w * v - r * r

    def inside(x):
        return (A.zero(x) or x > A.Z) and (A.eq(x, A.ONE) or x < A.ONE)

    s = t = None
    if not A.zero(den) and w != A.Z:       # libccd: ccdIsZero(d) -> s = t = -1 (the segment branch)
        s = (q * r - w * p) / den
        t = (-s * r - q) / w
    if s is not None and inside(s) and inside(t) and (A.eq(t + s, A.ONE) or t + s < A.ONE):
        wit = _add(_add(x0, _scl(d1, s)), _scl(d2, t))
        return _dot(wit, wit), wit
    best = _segd2(A, x0, B)
    for cand in (_segd2(A, x0, C), _segd2(A, B, C)):
        if cand[0] < best[0]:
            best = cand
    return best


def _findpos(A, P):
    """libccd findPos: barycentric coordinates of the origin in the final portal tetrahedron."""
    d = _pdir(A, P)
    v = [p[0] for p in P]
    b = [_dot(_cross(v[1], v[2]), v[3]), _dot(_cross(v[3], v[2]), v[0]),
         _dot(_cross(v[0], v[1]), v[3]), _dot(_cross(v[2], v[1]), v[0])]
    s = b[0] + b[1] + b[2] + b[3]
    if A.zero(s) or s < A.Z:
        b = [A.Z, _dot(_cross(v[2], v[3]), d), _dot(_cross(v[3], v[1]), d), _dot(_cross(v[1], v[2]), d)]
        s = b[1] + b[2] + b[3]
    inv = A.ONE / s
    p1, p2 = [A.Z] * 3, [A.Z] * 3
    for i in range(4):
        p1 = _add(p1, _scl(P[i][1], b[i]))
        p2 = _add(p2, _scl(P[i][2], b[i]))
    p1, p2 = _scl(p1, inv), _scl(p2, inv)
    return _scl(_add(p1, p2), A.F(0.5))


def mpr_penetration(A, g1, g2, tol, maxit):
    """ccdMPRPenetration: None (no contact) or (depth, dir, pos)."""
    c1, c2 = g1.center(), g2.center()
    P = [(_sub(c1, c2), c1, c2), None, None, None]
    if all(A.eq(x, A.Z) for x in P[0][0]):
        P[0] = (_add(P[0][0], [A.EPS * A.F(10), A.Z, A.Z]), c1, c2)
    d = _vnorm(A, _scl(P[0][0], -A.ONE))
    P[1] = _supp(g1, g2, d)
    if A.zero(_dot(P[1][0], d)) or _dot(P[1][0], d) < A.Z:
        return None
    d = _cross(P[0][0], P[1][0])
    if A.zero(_dot(d, d)):
        # origin on the segment v0-v1 (discoverPortal returns 1 or 2): findPenetrTouch / findPenetrSegment.
        # Reached by parallel cylinders with the centre offset along v1.
        v1 = P[1]
        pos = _scl(_add(v1[1], v1[2]), A.F(0.5))
        if all(A.eq(x, A.Z) for x in v1[0]):
            return A.Z, [A.Z, A.Z, A.Z], pos
        return A.sqrt(_dot(v1[0], v1[0])), _vnorm(A, v1[0]), pos
    d = _vnorm(A, d)
    P[2] = _supp(g1, g2, d)
    if A.zero(_dot(P[2][0], d)) or _dot(P[2][0], d) < A.Z:
        return None
    d = _vnorm(A, _cross(_sub(P[1][0], P[0][0]), _sub(P[2][0], P[0][0])))
    if _dot(d, P[0][0]) > A.Z:
        P[1], P[2], d = P[2], P[1], _scl(d, -A.ONE)
    while True:
        P[3] = _supp(g1, g2, d)
        if A.zero(_dot(P[3][0], d)) or _dot(P[3][0], d) < A.Z:
            return None
        x = _dot(_cross(P[1][0], P[3][0]), P[0][0])
        if x < A.Z and not A.zero(x):
            P[2] = P[3]
        else:
            x = _dot(_cross(P[3][0], P[2][0]), P[0][0])
            if x < A.Z and not A.zero(x):
                P[1] = P[3]
            else:
                break
        d = _vnorm(A, _cross(_sub(P[1][0], P[0][0]), _sub(P[2][0], P[0][0])))
    while True:
        d = _pdir(A, P)
        if A.zero(_dot(d, P[1][0])) or _dot(d, P[1][0]) > A.Z:
            break
        s4 = _supp(g1, g2, d)
        if not (A.zero(_dot(s4[0], d)) or _dot(s4[0], d) > A.Z) or _reach(A, P, s4[0], d, tol):
            return None
        _expand(A, P, s4)
    it = 0
    while True:
        d = _pdir(A, P)
        s4 = _supp(g1, g2, d)
        if _reach(A, P, s4[0], d, tol) or it > maxit:
            d2, wit = _trid2(A, P[1][0], P[2][0], P[3][0])
            depth = A.sqrt(d2)
            ndir = [A.Z, A.Z, A.Z] if A.zero(depth) else _vnorm(A, wit)
            return depth, ndir, _findpos(A, P)
        _expand(A, P, s4)
        it += 1


def _penetration(A, g1, g2, margin, tol, maxit):
    """_libccd_wrapper: [] or [(dist, pos, normal)]."""
    r = mpr_penetration(A, g1, g2, tol, maxit)
    if r is None:
        return []
    depth, ndir, pos = r
    if all(A.eq(x, A.Z) for x in ndir):
        return []
    return [(margin - depth, pos, ndir)]


def _ellipsoid_inside(A, nrm, p, sz):
    """mjc_ellipsoidInside (ray-projection SQP from the current normal): (normal, processed)."""
    s2 = [A.ONE / (sz[0] * sz[0]), A.ONE / (sz[1] * sz[1]), A.ONE / (sz[2] * sz[2])]
    C = p[0] * p[0] * s2[0] + p[1] * p[1] * s2[1] + p[2] * p[2] * s2[2] - A.ONE
    if C > A.Z:
        return nrm, False
    nrm, _ = _normalize(A, nrm)
    for it in range(30):
        a = nrm[0] * nrm[0] * s2[0] + nrm[1] * nrm[1] * s2[1] + nrm[2] * nrm[2] * s2[2]
        b = p[0] * nrm[0] * s2[0] + p[1] * nrm[1] * s2[1] + p[2] * nrm[2] * s2[2]
        det = b * b - a * C
        if det < A.MINVAL or a < A.MINVAL:
            return nrm, it > 0
        x = (-b + A.sqrt(det)) / a
        if x < A.Z:
            return nrm, it > 0
        pnt = [p[0] + nrm[0] * x, p[1] + nrm[1] * x, p[2] + nrm[2] * x]
        new, _ = _normalize(A, [pnt[0] * s2[0], pnt[1] * s2[1], pnt[2] * s2[2]])
        dd = _sub(nrm, new)
        change = A.sqrt(dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2])
        nrm = new
        if change < A.F(1e-6):
            break
    return nrm, True


def _ellipsoid_outside(A, p, sz):
    """mjc_ellipsoidOutside (diagonal QCQP in lambda)."""
    S2 = [sz[0] * sz[0], sz[1] * sz[1], sz[2] * sz[2]]
    PS2 = [p[0] * p[0] * S2[0], p[1] * p[1] * S2[1], p[2] * p[2] * S2[2]]
    la, tol = A.Z, A.F(1e-6)
    for _ in range(30):
        R = [A.ONE / (S2[0] + la), A.ONE / (S2[1] + la), A.ONE / (S2[2] + la)]
        val = PS2[0] * R[0] * R[0] + PS2[1] * R[1] * R[1] + PS2[2] * R[2] * R[2] - A.ONE
        if val < tol:
            break
        deriv = -A.F(2) * (PS2[0] * R[0] * R[0] * R[0] + PS2[1] * R[1] * R[1] * R[1] + PS2[2] * R[2] * R[2] * R[2])
        if deriv > -A.MINVAL:
            break
        delta = -val / deriv
        if delta < tol:
            break
        la = la + delta
    nrm, _ = _normalize(A, [p[0] / (S2[0] + la), p[1] / (S2[1] + la), p[2] / (S2[2] + la)])
    return nrm, True


def fix_normal_parts(A, pos, normal, geoms):
    """mjc_fixNormal: (the two per-geom normals in world, processed flags) before they are combined."""
    nrm_g = [list(normal), [-normal[0], -normal[1], -normal[2]]]
    done = [False, False]
    for i, (t, xp, xm, sz) in enumerate(geoms):
        if t not in (SPHERE, CAPSULE, CYLINDER, ELLIPSOID):
            continue
        p1 = _mtv(xm, _sub(pos, xp))
        nrm = _mtv(xm, nrm_g[i])
        if t == ELLIPSOID:
            if sz[0] < A.MINVAL or sz[1] < A.MINVAL or sz[2] < A.MINVAL:
                continue
            dst1 = p1[0] * p1[0] / (sz[0] * sz[0]) + p1[1] * p1[1] / (sz[1] * sz[1]) + p1[2] * p1[2] / (sz[2] * sz[2])
            nrm, done[i] = _ellipsoid_inside(A, nrm, p1, sz) if dst1 <= A.ONE else _ellipsoid_outside(A, p1, sz)
            if done[i]:
                nrm, _ = _normalize(A, nrm)
                nrm_g[i] = _mv(xm, nrm)
            continue
        if t == SPHERE:
            nrm, done[i] = list(p1), True
        elif t == CAPSULE:
            if p1[2] < -sz[1]:
                nrm[2] = p1[2] + sz[1]
            elif p1[2] > sz[1]:
                nrm[2] = p1[2] - sz[1]
            else:
                nrm[2] = A.Z
            nrm[0], nrm[1], done[i] = p1[0], p1[1], True
        else:
            if abs(p1[2]) > A.F(0.95) * sz[1]:
                continue
            dst1 = abs(sz[1] - abs(p1[2]))
            dst2 = abs(sz[0] - A.sqrt(p1[0] * p1[0] + p1[1] * p1[1]))
            if dst1 < A.F(0.25) * dst2:
                continue
            nrm, done[i] = [p1[0], p1[1], A.Z], True
        if done[i]:
            nrm, _ = _normalize(A, nrm)
            nrm_g[i] = _mv(xm, nrm)
    return nrm_g, done


def _fix_normal(A, pos, normal, geoms):
    """mjc_fixNormal for sphere, capsule, ellipsoid, cylinder (box: nothing); geoms = [(type, xpos, xmat, size)] x 2."""
    nrm_g, done = fix_normal_parts(A, pos, normal, geoms)
    if done[0] and done[1]:
        return _normalize(A, _sub(nrm_g[0], nrm_g[1]))[0]
    if done[0]:
        return nrm_g[0]
    if done[1]:
        return _scl(nrm_g[1], -A.ONE)
    return list(normal)


def _rotmat(A, axis, angle):
    """mji_axisAngle2Quat then mji_quat2Mat."""
    h = A.F(angle) * A.HALF
    s, c = A.F(math.sin(float(h))), A.F(math.cos(float(h)))
    q0, q1, q2, q3 = c, axis[0] * s, axis[1] * s, axis[2] * s
    q00, q11, q22, q33 = q0 * q0, q1 * q1, q2 * q2, q3 * q3
    d02, d13 = q00 - q22, q11 - q33

    def tw(h_):
        return h_ + h_

    return [d02 + d13, tw(q1 * q2 + (-q0) * q3), tw(q1 * q3 + q0 * q2),
            tw(q1 * q2 + q0 * q3), (q00 + q22) - (q11 + q33), tw(q3 * q2 + (-q0) * q1),
            tw(q3 * q1 + (-q0) * q2), tw(q3 * q2 + q0 * q1), d02 - d13]


def _rotate_frame(origin, rot, g):
    """mju_rotateFrame on the geom's (mat, pos)."""
    g.mat = _mm(rot, g.mat)
    rel = _sub(origin, g.pos)
    vec = _sub(_mv(rot, rel), rel)
    g.pos = _sub(g.pos, vec)


def _multiccd_off(m):
    """mjDSBL_MULTICCD: C runs no perturbation queries (segments.multiccd_path)."""
    import mujoco
    return bool(int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD))


def libccd_contacts(A, m, d, g1, g2, margin, raw=None):
    """mjc_SubConvex with nativeccd off and multiCCD on (the default): [(dist, pos, normal)], and per contact
    whether the multiCCD step added it.  raw: a list to which each kept contact's MPR normal before mjc_fixNormal
    is appended."""
    tol, maxit = A.F(float(m.opt.ccd_tolerance)), int(m.opt.ccd_iterations)
    types = [int(m.geom_type[g]) for g in (g1, g2)]
    geoms = [(types[i], [A.F(float(x)) for x in d.geom_xpos[g]], [A.F(float(x)) for x in d.geom_xmat[g]],
              [A.F(float(x)) for x in m.geom_size[g]]) for i, g in enumerate((g1, g2))]
    o1 = Geom(A, types[0], d.geom_xpos[g1], d.geom_xmat[g1], m.geom_size[g1], margin)
    o2 = Geom(A, types[1], d.geom_xpos[g2], d.geom_xmat[g2], m.geom_size[g2], margin)
    mg = A.F(float(margin))
    con = _penetration(A, o1, o2, mg, tol, maxit)
    if con:
        dd, pp, nn = con[0]
        con[0] = (dd, pp, _fix_normal(A, pp, nn, geoms))
        if raw is not None:
            raw.append(list(nn))
    if len(con) != 1 or SPHERE in types or ELLIPSOID in types or _multiccd_off(m):
        return con
    frame = gjk32.make_frame(gjk32.Ar(A.F), con[0][2])
    dtol = A.F(1e-3) * A.F(float(min(m.geom_rbound[g1], m.geom_rbound[g2])))
    for axis in (frame[3:6], frame[6:9]):
        for angle in (-1e-3, 1e-3):
            rot = _rotmat(A, axis, angle)
            inv = [rot[0], rot[3], rot[6], rot[1], rot[4], rot[7], rot[2], rot[5], rot[8]]
            _rotate_frame(con[0][1], rot, o1)
            _rotate_frame(con[0][1], inv, o2)
            new = _penetration(A, o1, o2, mg, tol, maxit)
            if new:
                p = new[0][1]
                if all(A.sqrt(_dot(_sub(c[1], p), _sub(c[1], p))) > dtol for c in con):
                    con.append((con[0][0], p, _fix_normal(A, p, new[0][2], geoms)))
                    if raw is not None:
                        raw.append(list(new[0][2]))
            o1.reset()
            o2.reset()
    return con


# ------------------------------------------------------------------------------------------------ models and rotations

def _model(xml_geoms, nativeccd=True):
    import mujoco
    flag = "" if nativeccd else '<option><flag nativeccd="disable"/></option>'
    return mujoco.MjModel.from_xml_string(f"<mujoco>{flag}<worldbody>{xml_geoms}</worldbody></mujoco>")


def _rand_rot(rng):
    v = rng.normal(size=4)
    v /= np.linalg.norm(v)
    w, x, y, z = v
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _small_rot(rng, angle):
    """A rotation by a random angle up to `angle` about a random axis."""
    a = rng.normal(size=3)
    a /= np.linalg.norm(a)
    t = rng.uniform(0, angle)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


# ------------------------------------------------------------------------------------------------ cases

def legacy_cylinder_pair_cases(nenv=4, seed=0, spread=False):
    """Two cylinders (radius 0.2, half-length 0.3), nativeccd off (C: libccd's MPR and the multiCCD step), random
    overlapping poses until C keeps 3 contacts and the float32 replay keeps 4 (the extra one in slot 3).
    spread=True instead: poses where both keep the same 3 or more contacts, each farther than 5% of the bounding
    radius from the others (a dropped one is a real contact, not a near-duplicate).
    Returns (mjm, [MjData], [float32 contacts per environment]), contacts as libccd_contacts gives them:
    (dist, pos, normal)."""
    import mujoco
    m = _model('<body><freejoint/><geom type="cylinder" size=".2 .3"/></body>'
               '<body><freejoint/><geom type="cylinder" size=".2 .3"/></body>', nativeccd=False)
    m.opt.ccd_tolerance = float(np.float32(m.opt.ccd_tolerance))
    rng = np.random.default_rng(seed)
    A32 = Ar(np.float32)
    ds, c32s = [], []
    while len(ds) < nenv:
        d = mujoco.MjData(m)
        u, off = rng.normal(size=3), rng.normal(size=3)
        d.geom_xpos[0] = off / np.linalg.norm(off) * rng.uniform(0, 3)
        if spread:      # cap on cap, slightly tilted: the perturbed contacts land on the rims, far apart

            def tilt():
                return _small_rot(rng, 0.05)

            d.geom_xmat[0], d.geom_xmat[1] = tilt().ravel(), tilt().ravel()
            d.geom_xpos[1] = d.geom_xpos[0] + [rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0.6 - 0.002]
        else:
            d.geom_xmat[0], d.geom_xmat[1] = _rand_rot(rng).ravel(), _rand_rot(rng).ravel()
            d.geom_xpos[1] = d.geom_xpos[0] + u / np.linalg.norm(u) * rng.uniform(0.2, 1.0) * float(m.geom_rbound.sum())
        d.geom_xpos[:] = d.geom_xpos.astype(np.float32)
        d.geom_xmat[:] = d.geom_xmat.astype(np.float32)
        mujoco.mj_collision(m, d)
        if d.ncon != 3 and not (spread and d.ncon > 3):
            continue
        try:
            c32 = libccd_contacts(A32, m, d, 0, 1, 0.0)
        except (Skip, ZeroDivisionError, FloatingPointError):
            continue
        if spread:
            p = d.contact.pos[:d.ncon]
            gap = min(np.linalg.norm(p[i] - p[j]) for i in range(len(p)) for j in range(i))
            if len(c32) == d.ncon and gap > 0.05 * float(m.geom_rbound[0]):
                ds.append(d)
                c32s.append(c32)
        elif len(c32) == 4:
            ds.append(d)
            c32s.append(c32)
    return m, ds, c32s

