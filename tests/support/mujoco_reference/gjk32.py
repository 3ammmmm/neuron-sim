# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c,
#   src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: C -> Python, written once for any float type (Python float or a float32 scalar type).
"""MuJoCo's native convex collision (GJK, EPA, multi-contact) replayed in a chosen float type.

The replay is mjc_SubConvex -> mjc_penetration -> mjc_ccd (GJK; the sphere / capsule / margin shrink with its
shallow branch and its deep branch that restores the shapes and runs GJK again; polytope2/3/4; EPA; the witness
points; mjc_multicontact with its face / edge recovery and polygon clipping) and mju_makeFrame, as in MuJoCo
4.1.0 with `nativeccd` on (the default), with MuJoCo's support functions (sphere, capsule, ellipsoid, cylinder,
box, mesh by search and by hill climbing, heightfield prism), written once for any float type.

With `Ar(float)` the arithmetic is that of the C double build.  With `Ar(np.float32)` it is the same code with
every operation rounded to float32 and the constants MuJoCo itself uses when built in single precision
(mjUSESINGLE: mjMINEPATOL 1e-7, mjMINDIST 1e-17, FLT_MAX): what a correct float32 implementation of this path
computes.  Tests compare the engine's convex contacts with it.

Status: not verified by a test run. It follows code that was compared with MuJoCo 4.1.0 in float64,
contact by contact.
"""

import math
import sys

import numpy as np

PLANE, HFIELD, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH = range(8)
FLT_MAX = float(np.finfo(np.float32).max)
DBL_MAX = sys.float_info.max
MAXCONPAIR = 50
HILLCLIMB_MIN = 10


class Ar:
    """Float type and the constants of engine_collision_gjk.c for it (double build or mjUSESINGLE build)."""

    def __init__(self, F):
        self.F = F
        single = F is not float
        self.single = single
        f = F
        self.Z, self.ONE, self.HALF = f(0), f(1), f(0.5)
        self.MINVAL = f(1e-15)
        self.MINVAL2 = self.MINVAL * self.MINVAL
        self.MAXLIM = f(FLT_MAX) if single else DBL_MAX
        self.NEG_FLT_MAX = f(-FLT_MAX)
        self.MINDIST = f(1e-17) if single else self.MINVAL2
        self.MINEPATOL = f(1e-7) if single else self.MINVAL
        self.MINEPATOL2 = self.MINEPATOL * self.MINEPATOL
        self.FACE_TOL, self.EDGE_TOL = f(0.996), f(0.0888)
        self.FRAME_EPS2 = f(1e-12) if single else self.MINVAL * self.MINVAL
        self.sqrt = math.sqrt if F is float else (lambda x: F(math.sqrt(x)))


# ------------------------------------------------------------------------------------------------ vectors

def sub3(a, b):
    """Difference a - b of two 3-vectors."""
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def add3(a, b):
    """Sum a + b of two 3-vectors."""
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def dot3(a, b):
    """Dot product of two 3-vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def scl3(a, s):
    """3-vector a scaled by s."""
    return [s * a[0], s * a[1], s * a[2]]


def addScl3(a, b, s):
    """a + s * b for 3-vectors a, b."""
    return [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]


def cross3(a, b):
    """Cross product a x b."""
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def det3(v1, v2, v3):
    """Determinant of the 3x3 matrix with rows v1, v2, v3."""
    return (v1[0] * (v2[1] * v3[2] - v2[2] * v3[1])
            + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2])
            + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0]))


def norm3(A, v):
    """Euclidean norm of a 3-vector in A's arithmetic."""
    return A.sqrt(dot3(v, v))


def normalize3(A, v):
    """mju_normalize3: in place, returns the norm."""
    n = A.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < A.MINVAL:
        v[0], v[1], v[2] = A.ONE, A.Z, A.Z
    else:
        inv = A.ONE / n
        v[0], v[1], v[2] = v[0] * inv, v[1] * inv, v[2] * inv
    return n


def lincomb(c, n, v1, v2=None, v3=None, v4=None):
    """Linear combination of the first n of v1..v4 with coefficients c (None when n is not 1..4)."""
    if n == 1:
        return [c[0] * v1[0], c[0] * v1[1], c[0] * v1[2]]
    if n == 2:
        return [c[0] * v1[k] + c[1] * v2[k] for k in range(3)]
    if n == 3:
        return [c[0] * v1[k] + c[1] * v2[k] + c[2] * v3[k] for k in range(3)]
    if n == 4:
        return [c[0] * v1[k] + c[1] * v2[k] + c[2] * v3[k] + c[3] * v4[k] for k in range(3)]
    return None


def mulMatTVec3(m, d):
    """Transpose of the row-major 3x3 matrix m times d."""
    return [m[0] * d[0] + m[3] * d[1] + m[6] * d[2], m[1] * d[0] + m[4] * d[1] + m[7] * d[2],
            m[2] * d[0] + m[5] * d[1] + m[8] * d[2]]


def mulMatVec3(m, d):
    """Row-major 3x3 matrix m times d."""
    return [m[0] * d[0] + m[1] * d[1] + m[2] * d[2], m[3] * d[0] + m[4] * d[1] + m[5] * d[2],
            m[6] * d[0] + m[7] * d[1] + m[8] * d[2]]


def localToGlobal(m, d, p):
    """Local point d taken to the global frame: m d + p."""
    r = mulMatVec3(m, d)
    return [r[0] + p[0], r[1] + p[1], r[2] + p[2]]


def globalcoord(m, p, l1, l2, l3):
    """Local coordinates (l1, l2, l3) rotated by m and, when p is given, translated by p."""
    r = [m[0] * l1 + m[1] * l2 + m[2] * l3, m[3] * l1 + m[4] * l2 + m[5] * l3, m[6] * l1 + m[7] * l2 + m[8] * l3]
    if p is not None:
        r = [r[0] + p[0], r[1] + p[1], r[2] + p[2]]
    return r


# ------------------------------------------------------------------------------------------------ objects

class Mesh:
    """The arrays of one mesh that the collision code reads (vertices stay float32 in the model)."""

    def __init__(self, m, dataid, A):
        F = A.F
        va, nv = int(m.mesh_vertadr[dataid]), int(m.mesh_vertnum[dataid])
        vert = m.mesh_vert[va:va + nv].astype(np.float32)
        self.vert = [[F(float(x)) for x in row] for row in vert]
        self.nvert = nv
        ga = int(m.mesh_graphadr[dataid])
        self.graph = None
        if ga >= 0 and nv >= HILLCLIMB_MIN:
            numvert, numface = int(m.mesh_graph[ga]), int(m.mesh_graph[ga + 1])
            self.graph = [int(x) for x in m.mesh_graph[ga:ga + 2 + 3 * numvert + 6 * numface]]
            self.extrema = [int(x) for x in m.mesh_extrema.reshape(-1)[27 * dataid:27 * dataid + 27]]
        pa, pn = int(m.mesh_polyadr[dataid]), int(m.mesh_polynum[dataid])
        self.polynum = pn
        self.polymapadr = [int(x) for x in m.mesh_polymapadr[va:va + nv]]
        self.polymapnum = [int(x) for x in m.mesh_polymapnum[va:va + nv]]
        self.polymap = m.mesh_polymap
        self.polynormal = [[F(float(x)) for x in m.mesh_polynormal.reshape(-1)[3 * (pa + i):3 * (pa + i) + 3]] for i in range(pn)]
        self.polyvertadr = [int(x) for x in m.mesh_polyvertadr[pa:pa + pn]]
        self.polyvertnum = [int(x) for x in m.mesh_polyvertnum[pa:pa + pn]]
        self.polyvert = m.mesh_polyvert


class Obj:
    """mjCCDObj of one geom (geom >= 0, so it carries a shape margin)."""

    def __init__(self, A, gtype, pos, mat, size, margin, mesh=None, prism=None):
        F = A.F
        self.A, self.type = A, gtype
        self.pos = [F(float(x)) for x in pos]
        self.mat = [F(float(x)) for x in mat]
        self.size = [F(float(x)) for x in size]
        self.margin = F(float(margin))
        self.mesh, self.prism = mesh, prism
        self.vertindex = -1
        self.meshindex = -1
        self.nsupp = 0
        self.suppvert = [[A.Z, A.Z, A.Z] for _ in range(4)]
        self.suppind = [0, 0, 0, 0]
        if gtype == MESH:
            self.kind = "mesh" if mesh.graph is None else "hill"
        else:
            self.kind = {SPHERE: "sphere", CAPSULE: "capsule", ELLIPSOID: "ellipsoid", CYLINDER: "cylinder",
                         BOX: "box", HFIELD: "prism"}[gtype]

    def center(self):
        """Center of the object in the global frame (for a heightfield prism, the mean of its six vertices)."""
        A = self.A
        if self.type == HFIELD:
            mean = [A.Z, A.Z, A.Z]
            for i in range(6):
                mean = add3(mean, self.prism[3 * i:3 * i + 3])
            mean = scl3(mean, A.F(1.0 / 6.0))
            return add3(mulMatVec3(self.mat, mean), self.pos)
        return list(self.pos)

    def discrete(self):
        """Whether the object is a discrete geometry: no margin and a point, a line, a mesh, a box or a prism."""
        if self.margin != 0:
            return False
        if self.kind in ("point", "line"):
            return True
        return self.type in (MESH, BOX, HFIELD)

    def support(self, d):
        """Support point of the object in the global direction d (MuJoCo's support function of its kind)."""
        A, k, m, p, s = self.A, self.kind, self.mat, self.pos, self.size
        if k == "point":
            return list(p)
        if k == "sphere":
            r = s[0]
            return [r * d[0] + p[0], r * d[1] + p[1], r * d[2] + p[2]]
        if k == "line":
            dt = m[2] * d[0] + m[5] * d[1] + m[8] * d[2]
            sc = s[1] if dt >= 0 else -s[1]
            return [m[2] * sc + p[0], m[5] * sc + p[1], m[8] * sc + p[2]]
        ld = mulMatTVec3(m, d)
        if k == "capsule":
            ls = [ld[0] * s[0], ld[1] * s[0], ld[2] * s[0]]
            ls[2] = ls[2] + (s[1] if ld[2] >= 0 else -s[1])
            return localToGlobal(m, ls, p)
        if k == "ellipsoid":
            ls = [ld[0] * s[0], ld[1] * s[1], ld[2] * s[2]]
            n2 = ls[0] * ls[0] + ls[1] * ls[1] + ls[2] * ls[2]
            if n2 < A.MINVAL2:
                return [m[0] * s[0] + p[0], m[3] * s[0] + p[1], m[6] * s[0] + p[2]]
            inv = A.ONE / A.sqrt(n2)
            ls = [ls[0] * (inv * s[0]), ls[1] * (inv * s[1]), ls[2] * (inv * s[2])]
            return localToGlobal(m, ls, p)
        if k == "cylinder":
            n2 = ld[0] * ld[0] + ld[1] * ld[1]
            sc = s[0] / A.sqrt(n2) if n2 >= A.MINVAL2 else A.Z
            ls = [sc * ld[0], sc * ld[1], s[1] if ld[2] >= 0 else -s[1]]
            self.vertindex = 0 if ld[2] >= 0 else 1
            return localToGlobal(m, ls, p)
        if k == "box":
            ls = [s[0] if ld[0] >= 0 else -s[0], s[1] if ld[1] >= 0 else -s[1], s[2] if ld[2] >= 0 else -s[2]]
            self.vertindex = (1 if ls[0] > 0 else 0) | (2 if ls[1] > 0 else 0) | (4 if ls[2] > 0 else 0)
            return localToGlobal(m, ls, p)
        if k == "mesh":
            vs = self.mesh.vert
            mx, imax = A.NEG_FLT_MAX, 0
            if self.vertindex >= 0:
                imax = self.vertindex
                mx = dot3(ld, vs[imax])
            for i in range(self.mesh.nvert):
                v = vs[i]
                vd = ld[0] * v[0] + ld[1] * v[1] + ld[2] * v[2]
                if vd > mx:
                    mx, imax = vd, i
            self.vertindex = imax
            return localToGlobal(m, list(vs[imax]), p)
        if k == "hill":
            g, vs = self.mesh.graph, self.mesh.vert
            numvert = g[0]
            eadr, gid, loc = 2, 2 + numvert, 2 + 2 * numvert
            cx = int(ld[0] > 0.4) - int(ld[0] < -0.4) + 1
            cy = int(ld[1] > 0.4) - int(ld[1] < -0.4) + 1
            cz = int(ld[2] > 0.4) - int(ld[2] < -0.4) + 1
            grid = self.mesh.extrema[cx * 9 + cy * 3 + cz]
            imax = self.meshindex if self.meshindex >= 0 else grid
            mx = dot3(ld, vs[g[gid + imax]])
            if grid != imax:
                sd = dot3(ld, vs[g[gid + grid]])
                if sd > mx:
                    mx, imax = sd, grid
            prev = -1
            while imax != prev:
                prev = imax
                i = g[eadr + imax]
                while True:
                    sub = g[loc + i]
                    if sub < 0:
                        break
                    vd = dot3(ld, vs[g[gid + sub]])
                    if vd > mx:
                        mx, imax = vd, sub
                    i += 1
            self.meshindex = imax
            imax = g[gid + imax]
            self.vertindex = imax
            return localToGlobal(m, list(vs[imax]), p)
        if k == "prism":
            pr = self.prism
            ist = 0 if ld[2] < 0 else 3
            ib, best = ist, dot3(pr[3 * ist:3 * ist + 3], ld)
            for i in (1, 2):
                t = dot3(pr[3 * (ist + i):3 * (ist + i) + 3], ld)
                if t > best:
                    ib, best = ist + i, t
            self.vertindex = ib
            return localToGlobal(m, pr[3 * ib:3 * ib + 3], p)
        raise ValueError(k)


class Status:
    """mjCCDStatus: the witness points, distances and counters one collision query writes."""

    def __init__(self, A):
        self.x1 = [[A.Z, A.Z, A.Z] for _ in range(MAXCONPAIR)]
        self.x2 = [[A.Z, A.Z, A.Z] for _ in range(MAXCONPAIR)]
        self.dist = [A.Z] * MAXCONPAIR
        self.nx = 0
        self.separated = 0
        self.epa_status = -1


# ------------------------------------------------------------------------------------------------ GJK

def support(A, o1, o2, d, dn):
    """Support point of the Minkowski difference in direction d (dn = -d), each object pushed out by half its margin.

    Returns (difference, point on o1, point on o2, vertex index on o1, vertex index on o2).
    """
    v1 = o1.support(d)
    if o1.margin > 0:
        mg = A.HALF * o1.margin
        v1 = [v1[0] + d[0] * mg, v1[1] + d[1] * mg, v1[2] + d[2] * mg]
    v2 = o2.support(dn)
    if o2.margin > 0:
        mg = A.HALF * o2.margin
        v2 = [v2[0] + dn[0] * mg, v2[1] + dn[1] * mg, v2[2] + dn[2] * mg]
    return sub3(v1, v2), v1, v2, o1.vertindex, o2.vertindex


def gjkSupport(A, o1, o2, x, xn):
    """Support of the Minkowski difference towards the origin from the point x of norm xn."""
    dn = scl3(x, A.ONE / xn)
    d = scl3(dn, -A.ONE)
    return support(A, o1, o2, d, dn)


def projectOriginPlane(A, v1, v2, v3):
    """Projection of the origin onto the plane through v1, v2, v3 (None when the triangle is degenerate)."""
    d21, d31, d32 = sub3(v2, v1), sub3(v3, v1), sub3(v3, v2)
    n = cross3(d32, d21)
    nv, nn = dot3(n, v2), dot3(n, n)
    if nn == 0:
        return None
    if nv != 0 and nn > A.MINVAL:
        return scl3(n, nv / nn)
    n = cross3(d21, d31)
    nv, nn = dot3(n, v1), dot3(n, n)
    if nn == 0:
        return None
    if nv != 0 and nn > A.MINVAL:
        return scl3(n, nv / nn)
    n = cross3(d31, d32)
    nv, nn = dot3(n, v3), dot3(n, n)
    if nn == 0:
        return None
    return scl3(n, nv / nn)


def projectOriginLine(A, v1, v2):
    """Projection of the origin onto the line through v1, v2 (None when the two points coincide)."""
    diff = sub3(v2, v1)
    dd = dot3(diff, diff)
    if dd < A.MINVAL2:
        return None
    sc = -(dot3(v2, diff) / dd)
    return [v2[0] + sc * diff[0], v2[1] + sc * diff[1], v2[2] + sc * diff[2]]


def sameSign2(a, b):
    """1 when a and b are both positive, -1 when both are negative, else 0."""
    if a > 0 and b > 0:
        return 1
    if a < 0 and b < 0:
        return -1
    return 0


def S1D(A, s1, s2):
    """-> (lambda[2], p_out or None)"""
    po = projectOriginLine(A, s1, s2)
    if po is None:
        return [A.Z, A.ONE], None
    mu_max, idx = s1[0] - s2[0], 0
    mu = s1[1] - s2[1]
    if abs(mu) >= abs(mu_max):
        mu_max, idx = mu, 1
    mu = s1[2] - s2[2]
    if abs(mu) >= abs(mu_max):
        mu_max, idx = mu, 2
    C1 = po[idx] - s2[idx]
    C2 = s1[idx] - po[idx]
    c1, c2 = sameSign2(mu_max, C1), sameSign2(mu_max, C2)
    if c1 and c2:
        return [C1 / mu_max, C2 / mu_max], po
    if c1:
        return [A.ONE, A.Z], None
    return [A.Z, A.ONE], None


def subdistance(A, n, sx):
    """subdistance with the exact p_dim C returns (S2D: 3 inside, else the S1D dim; S3D: the chosen S2D's)."""
    if n == 2:
        lam, p = S1D(A, sx[0], sx[1])
        return lam + [A.Z, A.Z], p, (2 if p is not None else 0)
    if n == 3:
        lam, p, dim = S2D(A, sx[0], sx[1], sx[2])
        return lam + [A.Z], p, dim
    if n == 4:
        return S3D(A, sx[0], sx[1], sx[2], sx[3])
    return [A.ONE, A.Z, A.Z, A.Z], None, 0


def S2D(A, s1, s2, s3):
    """Barycentric coordinates of the point of triangle s1 s2 s3 nearest the origin: (lambda[3], p_out, p_dim)."""
    comp1 = comp2 = comp3 = 0
    po = projectOriginPlane(A, s1, s2, s3)
    if po is not None:
        d21, d31 = sub3(s2, s1), sub3(s3, s1)
        M14 = d21[1] * d31[2] - d21[2] * d31[1]
        M24 = d21[0] * d31[2] - d21[2] * d31[0]
        M34 = d21[0] * d31[1] - d21[1] * d31[0]
        mu1, mu2, mu3 = abs(M14), abs(M24), abs(M34)
        if mu1 >= mu2 and mu1 >= mu3:
            Mm, x, y = M14, 1, 2
        elif mu2 >= mu3:
            Mm, x, y = M24, 0, 2
        else:
            Mm, x, y = M34, 0, 1
        d1 = [s1[x] - po[x], s1[y] - po[y]]
        d2 = [s2[x] - po[x], s2[y] - po[y]]
        d3 = [s3[x] - po[x], s3[y] - po[y]]
        C31 = d2[0] * d3[1] - d3[0] * d2[1]
        C32 = d3[0] * d1[1] - d1[0] * d3[1]
        C33 = d1[0] * d2[1] - d2[0] * d1[1]
        comp1, comp2, comp3 = sameSign2(Mm, C31), sameSign2(Mm, C32), sameSign2(Mm, C33)
        if comp1 and comp2 and comp3:
            md = C31 + C32 + C33
            return [C31 / md, C32 / md, C33 / md], po, 3
    lam = [A.Z, A.Z, A.Z]
    dmin, bdim, best = A.MAXLIM, 0, None
    if not comp1:
        l1, p1 = S1D(A, s2, s3)
        x = lincomb(l1, 2, s2, s3)
        lam = [A.Z, l1[0], l1[1]]
        dmin = dot3(x, x)
        bdim, best = (2, p1) if p1 is not None else (0, None)
    if not comp2:
        l1, p1 = S1D(A, s1, s3)
        x = lincomb(l1, 2, s1, s3)
        d = dot3(x, x)
        if d < dmin:
            lam = [l1[0], A.Z, l1[1]]
            dmin = d
            bdim = 2 if p1 is not None else 0
            if p1 is not None:
                best = p1
    if not comp3:
        l1, p1 = S1D(A, s1, s2)
        x = lincomb(l1, 2, s1, s2)
        d = dot3(x, x)
        if d < dmin:
            lam = [l1[0], l1[1], A.Z]
            bdim = 2 if p1 is not None else 0
            if p1 is not None:
                best = p1
    return lam, (best if bdim else None), bdim


def S3D(A, s1, s2, s3, s4):
    """Barycentric coordinates of the point of tetrahedron s1..s4 nearest the origin: (lambda[4], p_out, p_dim)."""
    C41 = -det3(s2, s3, s4)
    C42 = det3(s1, s3, s4)
    C43 = -det3(s1, s2, s4)
    C44 = det3(s1, s2, s3)
    md = C41 + C42 + C43 + C44
    c1, c2, c3, c4 = sameSign2(md, C41), sameSign2(md, C42), sameSign2(md, C43), sameSign2(md, C44)
    if c1 and c2 and c3 and c4:
        return [C41 / md, C42 / md, C43 / md, C44 / md], None, 0
    lam = [A.Z] * 4
    dmin, bdim, best = A.MAXLIM, 0, None
    for comp, a, b, c, place in ((c1, s2, s3, s4, (None, 0, 1, 2)), (c2, s1, s3, s4, (0, None, 1, 2)),
                                 (c3, s1, s2, s4, (0, 1, None, 2)), (c4, s1, s2, s3, (0, 1, 2, None))):
        if comp:
            continue
        l2, p2, dim = S2D(A, a, b, c)
        x = lincomb(l2, 3, a, b, c)
        d = dot3(x, x)
        if place[0] is None or d < dmin:        # the first branch in C assigns without comparing
            lam = [A.Z if q is None else l2[q] for q in place]
            dmin = d
            bdim = dim
            if dim:
                best = p2
    return lam, (best if bdim else None), bdim


def gjk(A, st, o1, o2):
    """GJK on the Minkowski difference of o1 and o2; writes the witness points, distance and counters to st."""
    get_dist = st.dist_cutoff > 0
    sx = [[A.Z, A.Z, A.Z] for _ in range(4)]
    s1, s2 = o1.suppvert, o2.suppvert
    i1, i2 = o1.suppind, o2.suppind
    n = 0
    k = 0
    kmax = st.max_iterations
    lam = [A.Z] * 4
    tol2 = st.tolerance * st.tolerance
    st.separated = 0
    o1.nsupp = o2.nsupp = 0
    discrete = o1.discrete() and o2.discrete()
    eps = A.Z if discrete else A.HALF * tol2
    min_norm = A.MINVAL if (discrete or get_dist) else st.tolerance
    x = sub3(st.x1[0], st.x2[0])
    xn = norm3(A, x)
    if xn < A.MINVAL:
        x, xn = [A.ONE, A.Z, A.Z], A.ONE
    while k < kmax:
        sk, v1, v2, a, b = gjkSupport(A, o1, o2, x, xn)
        sx[n], s1[n], s2[n], i1[n], i2[n] = sk, v1, v2, a, b
        lower = dot3(x, sk)
        if not get_dist:
            if lower > 0:
                st.separated = 1
                st.gjk_iterations = k
                st.nx = 0
                st.dist[0] = A.MAXLIM
                return
        elif lower > 0:
            st.separated = 1
            if st.dist_cutoff < A.MAXLIM and lower >= st.dist_cutoff * xn:
                st.gjk_iterations = k
                st.nx = 0
                st.dist[0] = A.MAXLIM
                return
        if n == 0:
            n = 1
            lam[0] = A.ONE
            xnn = norm3(A, sk)
            x = list(sk)
            xn = xnn
            if xnn < A.MINVAL:
                break
            k += 1
            continue
        diff = sub3(x, sk)
        if dot3(x, diff) < eps:
            break
        m = n + 1
        lam, p_out, p_dim = subdistance(A, m, sx)
        n = 0
        for i in range(m):
            if not lam[i]:
                continue
            if n != i:
                sx[n], s1[n], s2[n] = list(sx[i]), list(s1[i]), list(s2[i])
                i1[n], i2[n] = i1[i], i2[i]
            lam[n] = lam[i]
            n += 1
        if n < 1:
            st.gjk_iterations = k
            st.nx = 0
            st.dist[0] = A.MAXLIM
            st.separated = 1
            return
        if n == 4:
            if not st.separated:
                xn = A.Z
            break
        if p_dim == n:
            xnext = list(p_out)
        else:
            xnext = None
            if n == 3:
                xnext = projectOriginPlane(A, sx[0], sx[1], sx[2])
            elif n == 2:
                xnext = projectOriginLine(A, sx[0], sx[1])
            if xnext is None:
                xnext = lincomb(lam, n, sx[0], sx[1], sx[2], sx[3])
        xnn = norm3(A, xnext)
        tol = min_norm if n > 1 else A.MINVAL
        if xnn < tol or abs(xnn - xn) < A.MINVAL:
            x, xn = xnext, xnn
            break
        x, xn = xnext, xnn
        k += 1
    if n > 0:
        st.x1[0] = lincomb(lam, n, s1[0], s1[1], s1[2], s1[3])
        st.x2[0] = lincomb(lam, n, s2[0], s2[1], s2[2], s2[3])
    if not st.separated and n < 4 and xn >= A.MINVAL:
        tv = gjkSupport(A, o1, o2, x, xn)[0]
        if dot3(x, tv) > 0:
            st.separated = 1
    st.nx = 1
    st.gjk_iterations = k
    o1.nsupp = o2.nsupp = n
    st.dist[0] = xn


# ------------------------------------------------------------------------------------------------ EPA

class Vertex:
    """One polytope vertex: the Minkowski-difference point, its two witness points and their vertex indices."""

    __slots__ = ("vert", "vert1", "vert2", "index1", "index2")

    def __init__(self):
        self.vert = self.vert1 = self.vert2 = None
        self.index1 = self.index2 = 0

    def assign(self, o):
        """Copy the points and indices of vertex o into this vertex."""
        self.vert, self.vert1, self.vert2 = list(o.vert), list(o.vert1), list(o.vert2)
        self.index1, self.index2 = o.index1, o.index2


class Face:
    """One polytope face: vertex indices, adjacent faces, the projection v of the origin and its squared norm."""

    __slots__ = ("verts", "adj", "v", "dist2", "index")

    def __init__(self):
        self.verts, self.adj, self.v, self.dist2, self.index = (0, 0, 0), [0, 0, 0], None, 0.0, -1


class Polytope:
    """The EPA polytope: vertices, faces, the map of faces still to expand and the horizon edge buffers."""

    def __init__(self, A, N):
        self.A = A
        self.verts = [Vertex() for _ in range(5 + N)]
        self.nverts = 0
        self.faces = []
        self.nfaces = 0
        self.maxfaces = 6 * N
        self.center = None
        self.map = []
        self.nmap = 0
        self.hidx, self.hedge = [], []
        self.nedges = 0
        self.maxedges = 24 + (N - 35 if N > 35 else 0)
        self.w = None

    def face(self, i):
        """Face number i, created on first use."""
        while len(self.faces) <= i:
            self.faces.append(Face())
        return self.faces[i]

    def setmap(self, i, f):
        """Store face f at position i of the face map, growing the map as needed."""
        while len(self.map) <= i:
            self.map.append(None)
        self.map[i] = f


def insertVertex(pt, o1, o2, i):
    """Copy support vertex i of the GJK simplex into the polytope; returns its index."""
    n = pt.nverts
    pt.nverts += 1
    v = pt.verts[n]
    v.vert1, v.vert2 = list(o1.suppvert[i]), list(o2.suppvert[i])
    v.vert = sub3(v.vert1, v.vert2)
    v.index1, v.index2 = o1.suppind[i], o2.suppind[i]
    return n


def epaSupport(A, pt, o1, o2, d, dn):
    """Add the support vertex in direction d (of norm dn) to the polytope; returns its index."""
    dr, dneg = [A.ONE, A.Z, A.Z], [-A.ONE, A.Z, A.Z]
    if dn > A.MINVAL:
        dr = [d[0] / dn, d[1] / dn, d[2] / dn]
        dneg = scl3(dr, -A.ONE)
    n = pt.nverts
    pt.nverts += 1
    v = pt.verts[n]
    v.vert, v.vert1, v.vert2, v.index1, v.index2 = support(A, o1, o2, dr, dneg)
    return n


def attachFace(pt, v1, v2, v3, a1, a2, a3):
    """Add the face (v1, v2, v3) with adjacent faces (a1, a2, a3); returns its squared distance to the origin."""
    A = pt.A
    f = pt.face(pt.nfaces)
    pt.nfaces += 1
    f.verts = (v1, v2, v3)
    f.adj = [a1, a2, a3]
    r = projectOriginPlane(A, pt.verts[v3].vert, pt.verts[v2].vert, pt.verts[v1].vert)
    if r is None:
        return A.Z
    out = sub3(pt.verts[v1].vert, pt.center)
    if dot3(r, out) < 0:
        r = scl3(r, -A.ONE)
    f.v = r
    f.dist2 = dot3(r, r)
    f.index = -1
    return f.dist2


def rotmat(A, axis):
    """Rotation by 120 degrees about axis, as a row-major 3x3 matrix."""
    n = norm3(A, axis)
    u1, u2, u3 = axis[0] / n, axis[1] / n, axis[2] / n
    s, c = A.F(0.86602540378), A.F(-0.5)
    oc = A.ONE - c
    return [c + u1 * u1 * oc, u1 * u2 * oc - u3 * s, u1 * u3 * oc + u2 * s,
            u2 * u1 * oc + u3 * s, c + u2 * u2 * oc, u2 * u3 * oc - u1 * s,
            u1 * u3 * oc - u2 * s, u2 * u3 * oc + u1 * s, c + u3 * u3 * oc]


def rayTriangle(v1, v2, v3, v4, v5, tol):
    """Whether the ray v1 -> v2 passes through triangle v3 v4 v5: (1, -1 or 0, the three determinants)."""
    d12, d13, d14, d15 = sub3(v2, v1), sub3(v3, v1), sub3(v4, v1), sub3(v5, v1)
    det = [det3(d13, d14, d12), det3(d14, d15, d12), det3(d15, d13, d12)]
    if det[0] >= tol and det[1] >= tol and det[2] >= tol:
        return 1, det
    if det[0] <= -tol and det[1] <= -tol and det[2] <= -tol:
        return -1, det
    return 0, det


def replaceSimplex3(pt, o1, o2, a, b, c):
    """Make the polytope vertices a, b, c the 3-simplex of both objects and empty the polytope."""
    o1.nsupp = o2.nsupp = 3
    for i, vi in enumerate((a, b, c)):
        o1.suppvert[i] = list(pt.verts[vi].vert1)
        o2.suppvert[i] = list(pt.verts[vi].vert2)
        o1.suppind[i] = pt.verts[vi].index1
        o2.suppind[i] = pt.verts[vi].index2
    pt.nfaces = pt.nverts = pt.nmap = 0


def replaceSimplex2(pt, o1, o2, a, b):
    """Make the polytope vertices a, b the 2-simplex of both objects and empty the polytope."""
    o1.nsupp = o2.nsupp = 2
    for i, vi in enumerate((a, b)):
        o1.suppvert[i] = list(pt.verts[vi].vert1)
        o2.suppvert[i] = list(pt.verts[vi].vert2)
        o1.suppind[i] = pt.verts[vi].index1
        o2.suppind[i] = pt.verts[vi].index2
    pt.nfaces = pt.nverts = pt.nmap = 0


def originOnEdge(A, v1, v2):
    """Whether the origin lies on the segment v1 v2, within the EPA tolerance."""
    if dot3(v1, v2) < 0:
        p = projectOriginLine(A, v1, v2)
        if p is not None:
            return dot3(p, p) < A.MINEPATOL2
    return False


def replaceBestSimplex3(pt, o1, o2, v1i, v2i, vai, vbi):
    """Replace the simplex by whichever of the triangles (v1, va, vb), (v2, vb, va) is nearer the origin."""
    A = pt.A
    v1, v2, va, vb = pt.verts[v1i].vert, pt.verts[v2i].vert, pt.verts[vai].vert, pt.verts[vbi].vert
    n1 = cross3(sub3(va, v1), sub3(vb, v1))
    nn1 = dot3(n1, n1)
    n2 = cross3(sub3(vb, v2), sub3(va, v2))
    nn2 = dot3(n2, n2)
    if nn1 < A.MINVAL and nn2 >= A.MINVAL:
        return replaceSimplex3(pt, o1, o2, v2i, vbi, vai)
    if nn2 < A.MINVAL and nn1 >= A.MINVAL:
        return replaceSimplex3(pt, o1, o2, v1i, vai, vbi)
    l1 = S2D(A, v1, va, vb)[0]
    p1 = lincomb(l1, 3, v1, va, vb)
    d1 = dot3(p1, p1)
    l2 = S2D(A, v2, vb, va)[0]
    p2 = lincomb(l2, 3, v2, vb, va)
    d2 = dot3(p2, p2)
    if d2 < d1:
        replaceSimplex3(pt, o1, o2, v2i, vbi, vai)
    else:
        replaceSimplex3(pt, o1, o2, v1i, vai, vbi)


def sameSide(p0, p1, p2, p3):
    """Whether p3 and the origin are strictly on the same side of the plane through p0, p1, p2."""
    n = cross3(sub3(p1, p0), sub3(p2, p0))
    dot1 = dot3(n, sub3(p3, p0))
    dot2 = dot3(n, [-p0[0], -p0[1], -p0[2]])
    if dot1 > 0 and dot2 > 0:
        return True
    if dot1 < 0 and dot2 < 0:
        return True
    return False


def testTetra(p0, p1, p2, p3):
    """Whether the origin is strictly inside the tetrahedron p0 p1 p2 p3."""
    return sameSide(p0, p1, p2, p3) and sameSide(p1, p2, p3, p0) and sameSide(p2, p3, p0, p1) and sameSide(p3, p0, p1, p2)


def triAffineCoord(A, v1, v2, v3, p):
    """Affine coordinates of p in triangle v1 v2 v3 (None where C divides by zero)."""
    d21, d31 = sub3(v2, v1), sub3(v3, v1)
    M14 = d21[1] * d31[2] - d21[2] * d31[1]
    M24 = d21[0] * d31[2] - d21[2] * d31[0]
    M34 = d21[0] * d31[1] - d21[1] * d31[0]
    mu1, mu2, mu3 = abs(M14), abs(M24), abs(M34)
    if mu1 >= mu2 and mu1 >= mu3:
        x, y = 1, 2
    elif mu2 >= mu3:
        x, y = 0, 2
    else:
        x, y = 0, 1
    d1 = [v1[x] - p[x], v1[y] - p[y]]
    d2 = [v2[x] - p[x], v2[y] - p[y]]
    d3 = [v3[x] - p[x], v3[y] - p[y]]
    C31 = d2[0] * d3[1] - d3[0] * d2[1]
    C32 = d3[0] * d1[1] - d1[0] * d3[1]
    C33 = d1[0] * d2[1] - d2[0] * d1[1]
    md = C31 + C32 + C33
    if md == 0:
        return None      # C divides by zero: inf / nan
    return [C31 / md, C32 / md, C33 / md]


def triPointIntersect(A, v1, v2, v3, p):
    """Whether the point p lies in triangle v1 v2 v3."""
    bary = triAffineCoord(A, v1, v2, v3, p)
    if bary is None:        # C: an infinite or NaN coordinate fails one of the tests below
        return False
    if bary[0] < 0 or bary[1] < 0 or bary[2] < 0:
        return False
    pr = [v1[k] * bary[0] + v2[k] * bary[1] + v3[k] * bary[2] for k in range(3)]
    return norm3(A, sub3(pr, p)) < A.MINVAL


def recoverHexa(A, idx, det):
    """Reorder the five hexahedron vertex indices in idx (in place) after a failed ray test: 1 if recovered, else 0."""
    i1, i2, i3, i4, i5 = idx
    if det[0] > 0 and det[1] < -A.MINVAL and det[2] < -A.MINVAL:
        idx[:] = [i3, i5, i4, i1, i2]
        return 1
    if det[1] > 0 and det[2] < -A.MINVAL and det[0] < -A.MINVAL:
        idx[:] = [i1, i5, i4, i2, i3]
        return 1
    if det[2] > 0 and det[0] < -A.MINVAL and det[1] < -A.MINVAL:
        idx[:] = [i2, i5, i4, i3, i1]
        return 1
    if det[0] <= det[1] and det[0] <= det[2]:
        idx[0], idx[1] = i1, i2
    elif det[1] <= det[0] and det[1] <= det[2]:
        idx[0], idx[1] = i2, i3
    else:
        idx[0], idx[1] = i3, i1
    return 0


def _populate(pt, n):
    for i in range(n):
        f = pt.faces[i]
        pt.setmap(i, f)
        f.index = i
    pt.nmap = n


def polytope2(A, pt, st, o1, o2):
    """Build the starting polytope (a hexahedron) from a 2-simplex; returns 0 or an EPA status code."""
    v1i = insertVertex(pt, o1, o2, 0)
    v2i = insertVertex(pt, o1, o2, 1)
    V = pt.verts
    v1, v2 = V[v1i].vert, V[v2i].vert
    diff = sub3(v2, v1)
    value, index = A.MAXLIM, 0
    for i in range(3):
        if abs(diff[i]) < value:
            value, index = abs(diff[i]), i
    e = [A.Z, A.Z, A.Z]
    e[index] = A.ONE
    d1 = cross3(e, diff)
    R = rotmat(A, diff)
    d2 = mulMatVec3(R, d1)
    d3 = mulMatVec3(R, d2)
    v3i = epaSupport(A, pt, o1, o2, d1, norm3(A, d1))
    v4i = epaSupport(A, pt, o1, o2, d2, norm3(A, d2))
    v5i = epaSupport(A, pt, o1, o2, d3, norm3(A, d3))
    dd = dot3(diff, diff)
    tol = A.MINVAL * dd * A.sqrt(dd)
    ok, det = rayTriangle(v1, v2, V[v3i].vert, V[v4i].vert, V[v5i].vert, tol)
    if not ok:
        vai, vbi, vci = v5i, v3i, v4i
        if det[0] <= det[1] and det[0] <= det[2]:
            vai, vbi, vci = v3i, v4i, v5i
        elif det[1] <= det[0] and det[1] <= det[2]:
            vai, vbi, vci = v4i, v5i, v3i
        va, vb, vc = V[vai].vert, V[vbi].vert, V[vci].vert
        edge = sub3(vb, va)
        d1c = sub3(vc, v1)
        d4 = cross3(edge, diff)
        sign = A.F(1e-3) if dot3(d1c, diff) >= A.HALF * dd else A.F(-1e-3)
        d4 = addScl3(d4, diff, sign * norm3(A, edge))
        v6i = epaSupport(A, pt, o1, o2, d4, norm3(A, d4))
        pt.nverts -= 1
        v6 = Vertex()
        v6.assign(V[v6i])
        if rayTriangle(v1, v2, v6.vert, vb, vc, tol)[0]:
            V[vai].assign(v6)
        elif rayTriangle(v1, v2, va, v6.vert, vc, tol)[0]:
            V[vbi].assign(v6)
        elif rayTriangle(v1, v2, va, vb, v6.vert, tol)[0]:
            V[vci].assign(v6)
    v3, v4, v5 = V[v3i].vert, V[v4i].vert, V[v5i].vert
    pt.center = [A.F(0.2) * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]) for i in range(3)]
    for (a, b, c, adj, sa, sb) in ((v1i, v3i, v4i, (1, 3, 2), v3i, v4i), (v1i, v5i, v3i, (2, 4, 0), v5i, v3i),
                                   (v1i, v4i, v5i, (0, 5, 1), v4i, v5i), (v2i, v4i, v3i, (5, 0, 4), v3i, v4i),
                                   (v2i, v3i, v5i, (3, 1, 5), v5i, v3i), (v2i, v5i, v4i, (4, 2, 3), v4i, v5i)):
        if attachFace(pt, a, b, c, *adj) < A.MINDIST:
            replaceBestSimplex3(pt, o1, o2, v1i, v2i, sa, sb)
            return polytope3(A, pt, st, o1, o2, 0)
    if not rayTriangle(v1, v2, v3, v4, v5, A.Z)[0]:
        for i in range(6):
            if pt.faces[i].dist2 < A.MINEPATOL2:
                vai = v3i if i % 3 == 0 else (v5i if i % 3 == 1 else v4i)
                vbi = v4i if i % 3 == 0 else (v3i if i % 3 == 1 else v5i)
                replaceBestSimplex3(pt, o1, o2, v1i, v2i, vai, vbi)
                return polytope3(A, pt, st, o1, o2, 0)
        return 2   # mjEPA_P2_NONCONVEX
    _populate(pt, 6)
    return 0


def polytope3(A, pt, st, o1, o2, allow_p2):
    """Build the starting polytope from a 3-simplex (hexahedron or tetrahedron); returns 0 or an EPA status code."""
    v1i = insertVertex(pt, o1, o2, 0)
    v2i = insertVertex(pt, o1, o2, 1)
    v3i = insertVertex(pt, o1, o2, 2)
    V = pt.verts
    v1, v2, v3 = V[v1i].vert, V[v2i].vert, V[v3i].vert
    n = cross3(sub3(v2, v1), sub3(v3, v1))
    nn = norm3(A, n)
    if nn < A.MINVAL:
        return 4   # P3_BAD_NORMAL
    nneg = scl3(n, -A.ONE)
    v5i = epaSupport(A, pt, o1, o2, nneg, nn)
    v4i = epaSupport(A, pt, o1, o2, n, nn)
    v4, v5 = V[v4i].vert, V[v5i].vert
    if triPointIntersect(A, v1, v2, v3, v4):
        return 5
    if triPointIntersect(A, v1, v2, v3, v5):
        return 6
    if dot3(n, sub3(v4, v1)) < A.MINEPATOL * nn or dot3(nneg, sub3(v5, v1)) < A.MINEPATOL * nn:
        return 8   # P3_ORIGIN_ON_FACE
    idx = [v1i, v2i, v3i, v4i, v5i]
    is_hexa = 1
    ok, det = rayTriangle(v4, v5, v1, v2, v3, A.Z)
    if not ok:
        is_hexa = recoverHexa(A, idx, det)
        v1, v2, v3, v4, v5 = (V[i].vert for i in idx)
    dist4 = dist5 = A.MAXLIM
    if is_hexa:
        pt.center = [A.F(0.2) * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]) for i in range(3)]
        dist0 = attachFace(pt, idx[3], idx[0], idx[1], 1, 3, 2)
        dist1 = attachFace(pt, idx[3], idx[2], idx[0], 2, 4, 0)
        dist2 = attachFace(pt, idx[3], idx[1], idx[2], 0, 5, 1)
        dist3 = attachFace(pt, idx[4], idx[1], idx[0], 5, 0, 4)
        dist4 = attachFace(pt, idx[4], idx[0], idx[2], 3, 1, 5)
        dist5 = attachFace(pt, idx[4], idx[2], idx[1], 4, 2, 3)
    else:
        c = add3(add3(add3(v1, v2), v4), v5)
        pt.center = scl3(c, A.F(0.25))
        dist0 = attachFace(pt, idx[0], idx[1], idx[3], 1, 3, 2)
        dist1 = attachFace(pt, idx[0], idx[4], idx[1], 2, 3, 0)
        dist2 = attachFace(pt, idx[0], idx[3], idx[4], 0, 3, 1)
        dist3 = attachFace(pt, idx[4], idx[3], idx[1], 2, 0, 1)
    M = A.MINDIST
    if dist0 < M or dist1 < M or dist2 < M or dist3 < M or dist4 < M or dist5 < M:
        if allow_p2:
            for a, b in ((v1i, v2i), (v2i, v3i), (v3i, v1i)):
                if originOnEdge(A, V[a].vert, V[b].vert):
                    replaceSimplex2(pt, o1, o2, a, b)
                    return polytope2(A, pt, st, o1, o2)
        return 8
    tol2 = st.tolerance * st.tolerance
    if is_hexa:
        if ((not sameSide(v4, v1, v2, v3) and dist0 >= tol2) or (not sameSide(v4, v3, v1, v2) and dist1 >= tol2)
                or (not sameSide(v4, v2, v3, v1) and dist2 >= tol2) or (not sameSide(v5, v2, v1, v3) and dist3 >= tol2)
                or (not sameSide(v5, v1, v3, v2) and dist4 >= tol2) or (not sameSide(v5, v3, v2, v1) and dist5 >= tol2)):
            return 7
    else:
        if ((not sameSide(v1, v2, v4, v5) and dist0 >= tol2) or (not sameSide(v1, v5, v2, v4) and dist1 >= tol2)
                or (not sameSide(v1, v4, v5, v2) and dist2 >= tol2) or (not sameSide(v5, v4, v2, v1) and dist3 >= tol2)):
            return 7
    _populate(pt, pt.nfaces)
    return 0


def polytope4(A, pt, st, o1, o2):
    """Build the starting polytope (a tetrahedron) from a 4-simplex; returns 0 or an EPA status code."""
    v1 = insertVertex(pt, o1, o2, 0)
    v2 = insertVertex(pt, o1, o2, 1)
    v3 = insertVertex(pt, o1, o2, 2)
    v4 = insertVertex(pt, o1, o2, 3)
    V = pt.verts
    c = add3(add3(add3(V[v1].vert, V[v2].vert), V[v3].vert), V[v4].vert)
    pt.center = scl3(c, A.F(0.25))
    tris = ((v1, v2, v3, (1, 3, 2)), (v1, v4, v2, (2, 3, 0)), (v1, v3, v4, (0, 3, 1)), (v4, v3, v2, (2, 0, 1)))
    dists = []
    for a, b, cc, adj in tris:
        d = attachFace(pt, a, b, cc, *adj)
        if d < A.MINDIST:
            replaceSimplex3(pt, o1, o2, a, b, cc)
            return polytope3(A, pt, st, o1, o2, 1)
        dists.append(d)
    if not testTetra(V[v1].vert, V[v2].vert, V[v3].vert, V[v4].vert):
        dmin = dists[0]
        t = tris[0][:3]
        for i in (1, 2, 3):
            if dists[i] < dmin:
                dmin, t = dists[i], tris[i][:3]
        if dmin < A.MINEPATOL2:
            replaceSimplex3(pt, o1, o2, *t)
            return polytope3(A, pt, st, o1, o2, 1)
        return 9
    _populate(pt, 4)
    return 0


def deleteFace(pt, f):
    """Take face f out of the face map and mark it deleted."""
    if f.index >= 0:
        pt.nmap -= 1
        pt.map[f.index] = pt.map[pt.nmap]
        pt.map[f.index].index = f.index
    f.index = -2


def addEdge(pt, index, edge):
    """Record a horizon edge (face index, edge number); returns 0 when the edge buffer is full, else 1."""
    i = pt.nedges
    pt.nedges += 1
    if i < pt.maxedges:
        while len(pt.hidx) <= i:
            pt.hidx.append(0)
            pt.hedge.append(0)
        pt.hedge[i] = edge
        pt.hidx[i] = index
        return 1
    return 0


def getEdge(f, vertex):
    """Number (0, 1 or 2) of the edge of face f that starts at the given vertex."""
    if f.verts[0] == vertex:
        return 0
    if f.verts[1] == vertex:
        return 1
    return 2


def horizonRec(pt, f, e):
    """Recursive horizon step: delete face f if the new vertex sees it and continue across its other two edges.

    Returns 1 when f was deleted, 0 when f is not visible (its edge e is on the horizon), -1 on overflow.
    """
    A = pt.A
    diff = dot3(f.v, pt.w) - f.dist2
    if diff > A.MINVAL:
        if A.single or f.dist2 > 1:
            tol = A.MINEPATOL * A.sqrt(f.dist2)
            if diff <= (tol if tol > A.MINVAL else A.MINVAL):
                return 0
        verts = f.verts
        deleteFace(pt, f)
        ret = 1
        for k in (1, 2):
            i = (e + k) % 3
            adj = pt.faces[f.adj[i]]
            if adj.index > -2:
                ae = getEdge(adj, verts[(i + 1) % 3])
                r = horizonRec(pt, adj, ae)
                if r < 0 or (not r and not addEdge(pt, f.adj[i], ae)):
                    ret = -1
        return ret
    return 0


def horizon(pt, f):
    """Delete face f and every face the new vertex pt.w sees; collects the horizon edges (-1 on overflow)."""
    deleteFace(pt, f)
    verts = f.verts
    ret = 0
    for i in range(3):
        adj = pt.faces[f.adj[i]]
        if adj.index > -2:
            ae = getEdge(adj, verts[(i + 1) % 3])
            r = horizonRec(pt, adj, ae)
            if r < 0 or (not r and not addEdge(pt, f.adj[i], ae)):
                ret = -1
    return ret


def epaWitness(A, pt, f):
    """Witness points of face f on the two objects and the (negative) penetration distance."""
    a, b, c = (pt.verts[i] for i in f.verts)
    bary = triAffineCoord(A, a.vert, b.vert, c.vert, f.v)
    x1 = lincomb(bary, 3, a.vert1, b.vert1, c.vert1)
    x2 = lincomb(bary, 3, a.vert2, b.vert2, c.vert2)
    return x1, x2, -A.sqrt(f.dist2)


def epa(A, st, pt, o1, o2):
    """Expanding polytope algorithm; writes the witness points and distance to st and returns the nearest face."""
    upper, upper2 = A.MAXLIM, A.MAXLIM
    face = pface = None
    discrete = o1.discrete() and o2.discrete()
    tolerance = A.MINEPATOL if discrete else st.tolerance
    kmax = min(st.max_iterations, 1000)
    k = 0
    while k < kmax:
        pface = face
        lower2 = A.MAXLIM
        for i in range(pt.nmap):
            if pt.map[i].dist2 < lower2:
                face = pt.map[i]
                lower2 = face.dist2
        if lower2 > upper2 or face is None:
            face = pface
            break
        if lower2 <= 0:
            break
        lower = A.sqrt(lower2)
        wi = epaSupport(A, pt, o1, o2, face.v, lower)
        w = pt.verts[wi]
        upper_k = dot3(face.v, w.vert) / lower
        if upper_k < upper:
            upper = upper_k
            upper2 = upper * upper
        if upper_k - lower < tolerance:
            if k == 0 and upper < lower - tolerance:
                face = None
                st.epa_status = -1
            break
        if discrete:
            nv = pt.nverts - 1
            i = 0
            while i < nv:
                if w.index1 == pt.verts[i].index1 and w.index2 == pt.verts[i].index2:
                    break
                i += 1
            if i != nv:
                break
        pt.w = w.vert
        if horizon(pt, face) < 0:
            face = None
            break
        if pt.nedges < 3:
            face = None
            break
        nfaces, nedges = pt.nfaces, pt.nedges
        if nedges > pt.maxfaces - pt.nfaces:
            break
        hi, he = pt.hidx[0], pt.hedge[0]
        hf = pt.faces[hi]
        hv = hf.verts
        v1, v2 = hv[he], hv[(he + 1) % 3]
        hf.adj[he] = nfaces
        dist2 = attachFace(pt, wi, v2, v1, nfaces + nedges - 1, hi, nfaces + 1)
        if dist2 == 0:
            break
        if dist2 >= lower2 and dist2 <= upper2:
            i = pt.nmap
            pt.nmap += 1
            f = pt.faces[pt.nfaces - 1]
            pt.setmap(i, f)
            f.index = i
        for i in range(1, nedges):
            cur = nfaces + i
            nxt = nfaces + (i + 1) % nedges
            hi, he = pt.hidx[i], pt.hedge[i]
            hf = pt.faces[hi]
            hv = hf.verts
            v1, v2 = hv[he], hv[(he + 1) % 3]
            hf.adj[he] = cur
            dist2 = attachFace(pt, wi, v2, v1, cur - 1, hi, nxt)
            if dist2 == 0:
                pt.nmap = 0
                break
            if dist2 >= lower2 and dist2 <= upper2:
                j = pt.nmap
                pt.nmap += 1
                f = pt.faces[pt.nfaces - 1]
                pt.setmap(j, f)
                f.index = j
        pt.nedges = 0
        if not pt.nmap or face is None:
            break
        k += 1
    st.epa_iterations = k
    if face is not None:
        st.x1[0], st.x2[0], st.dist[0] = epaWitness(A, pt, face)
        st.nx = 1
        o1.nsupp = o2.nsupp = 3
        for i in range(3):
            v = pt.verts[face.verts[i]]
            o1.suppvert[i], o2.suppvert[i] = list(v.vert1), list(v.vert2)
            o1.suppind[i], o2.suppind[i] = v.index1, v.index2
    else:
        st.nx = 0
        st.dist[0] = A.Z
    return face


# ------------------------------------------------------------------------------------------------ multi-contact

def area4(A, h, a, b, c, d):
    """Area of the quadrilateral h[a], h[b], h[c], h[d]: half the norm of the cross product of its diagonals."""
    return A.HALF * norm3(A, cross3(sub3(h[a], h[c]), sub3(h[b], h[d])))


def hull4(A, h, nh):
    """Indices of the four vertices of the convex polygon h (nh vertices) that span the largest quadrilateral."""
    a, b, c, d = 0, 1, 2, 3
    res = [0, 1, 2, 3]
    m = area4(A, h, a, b, c, d)
    while a < nh:
        while True:
            dn = (d + 1) % nh
            mn = area4(A, h, a, b, c, dn)
            if mn <= m:
                break
            d, m = dn, mn
            res = [a, b, c, d]
            while True:
                cn = (c + 1) % nh
                mn = area4(A, h, a, b, cn, d)
                if mn <= m:
                    break
                c, m = cn, mn
                res = [a, b, c, d]
            while True:
                bn = (b + 1) % nh
                mn = area4(A, h, a, bn, c, d)
                if mn <= m:
                    break
                b, m = bn, mn
                res = [a, b, c, d]
        if b == a:
            b = (b + 1) % nh
            if c == b:
                c = (c + 1) % nh
                if d == c:
                    d = (d + 1) % nh
        a += 1
    return res


def planeNormal(A, v1, v2, n):
    """Unit normal and offset of the plane through the edge v1 v2 that contains the direction n."""
    v3 = add3(v1, n)
    r = cross3(sub3(v2, v1), sub3(v3, v1))
    normalize3(A, r)
    return r, dot3(r, v1)


def halfspace(A, a, n, p):
    """Whether the point p is in the half-space through a with normal n (within mjMINVAL)."""
    return dot3(sub3(p, a), n) > -A.MINVAL


def witnessOnFace(v, p, n, dr):
    """Witness pair of the clipped point v: w1 on the plane (p, n) and w2 = w1 moved along dr; (w1, w2, dist)."""
    d = sub3(v, p)
    w1 = addScl3(v, n, -dot3(d, n))
    d = sub3(w1, v)
    dist = dot3(d, dr)
    w2 = addScl3(w1, dr, -dist)
    return w1, w2, dist


def polygonClip(A, nconmax, face1, nface1, face2, nface2, n, dr, margin):
    """-> list of (w1, w2, dist): w1 on face1's side, as polygonClip(x1, x2, ...) writes x1, x2."""
    if nface1 != 0 and nface1 < 3:
        return []
    pn, pd = [], []
    for i in range(nface1):
        r, dd = planeNormal(A, face1[i], face1[(i + 1) % nface1], n)
        pn.append(r)
        pd.append(dd)
    poly = [list(face2[i]) for i in range(nface2)]
    for e in range(nface1):
        clipped = []
        npoly = len(poly)
        for i in range(npoly):
            P = poly[i]
            Q = poly[i + 1] if i < npoly - 1 else poly[0]
            PQ = sub3(Q, P)
            in1 = halfspace(A, face1[e], pn[e], P)
            in2 = halfspace(A, face1[e], pn[e], Q)
            if not in1 and not in2:
                continue
            if in1 and in2:
                clipped.append(list(Q))
                continue
            distP = dot3(sub3(P, face1[e]), pn[e])
            distQ = dot3(sub3(Q, face1[e]), pn[e])
            den = distP - distQ
            if den != 0:
                t = distP / den
                if t >= 0 and t <= 1:
                    clipped.append(addScl3(P, PQ, t))
            if in2:
                clipped.append(list(Q))
        poly = clipped
    poly = [p for p in poly if dot3(sub3(p, face1[0]), n) <= margin]
    if len(poly) < 1:
        return []
    if nconmax < 5 and len(poly) > 4:
        idx = hull4(A, poly, len(poly))
        return [witnessOnFace(poly[i], face1[0], n, dr) for i in idx]
    if nface2 == 2 and len(poly) > 2:
        b1, b2, d = 0, 1, A.Z
        for i in range(len(poly)):
            for j in range(i + 1, len(poly)):
                df = sub3(poly[j], poly[i])
                d2 = dot3(df, df)
                if d2 > d:
                    d, b1, b2 = d2, i, j
        return [witnessOnFace(poly[b1], face1[0], n, dr), witnessOnFace(poly[b2], face1[0], n, dr)]
    return [witnessOnFace(p, face1[0], n, dr) for p in poly[:min(len(poly), nconmax)]]


def _intersect(a, b, cap=2):
    res = []
    for x in a:
        for y in b:
            if x == y:
                res.append(x)
                if len(res) == cap:
                    return res
    return res


def meshNormals(A, o, dim, vi):
    """Global normals and indices of the mesh polygons shared by the dim vertices vi: (normals, polygon indices)."""
    me = o.mesh
    pm = me.polymap

    def lst(v):
        return [int(pm[me.polymapadr[v] + i]) for i in range(me.polymapnum[v])]

    def g(i):
        return globalcoord(o.mat, None, *me.polynormal[i])

    if dim == 3:
        es = _intersect(lst(vi[0]), lst(vi[1]))
        if not es:
            return [], []
        fs = _intersect(es, lst(vi[2]))
        if not fs:
            return [], []
        return [g(fs[0])], [fs[0]]
    if dim == 2:
        es = _intersect(lst(vi[0]), lst(vi[1]))
        return [g(i) for i in es], list(es)
    if dim == 1:
        faces = lst(vi[0])
        return [g(i) for i in faces], faces
    return [], []


def meshEdgeNormals(A, o, dim, v, vi):
    """Unit directions of the mesh edges at the simplex vertices vi and their end points; writes the vertices to v."""
    me = o.mesh
    v[0] = globalcoord(o.mat, o.pos, *me.vert[vi[0]])
    if dim == 2:
        v[1] = globalcoord(o.mat, o.pos, *me.vert[vi[1]])
        r = sub3(v[1], v[0])
        normalize3(A, r)
        return [r], [list(v[1])]
    if dim == 1:
        res, ends = [], []
        num = me.polymapnum[vi[0]]
        for i in range(num):
            idx = int(me.polymap[me.polymapadr[vi[0]] + i])
            adr, nvert = me.polyvertadr[idx], me.polyvertnum[idx]
            r = e = None
            for j in range(nvert):
                if int(me.polyvert[adr + j]) == vi[0]:
                    kk = nvert - 1 if j == 0 else j - 1
                    e = globalcoord(o.mat, o.pos, *me.vert[int(me.polyvert[adr + kk])])
                    r = sub3(e, v[0])
                    normalize3(A, r)
                    break
            res.append(r)
            ends.append(e)
        return res, ends
    return [], []


def boxNormals2(A, mat, n):
    """The box face whose normal is aligned with the global direction n (face tolerance): (normals, indices)."""
    ln = [mat[0] * n[0] + mat[3] * n[1] + mat[6] * n[2], mat[1] * n[0] + mat[4] * n[1] + mat[7] * n[2],
          mat[2] * n[0] + mat[5] * n[1] + mat[8] * n[2]]
    ln = scl3(ln, A.ONE / A.sqrt(dot3(ln, ln)))
    zero, one = A.Z, A.ONE
    normals = ((one, zero, zero), (-one, zero, zero), (zero, one, zero), (zero, -one, zero), (zero, zero, one), (zero, zero, -one))
    for i in range(6):
        if dot3(ln, normals[i]) > A.FACE_TOL:
            return [globalcoord(mat, None, *normals[i])], [i]
    return [], []


def boxNormals(A, o, dim, vi, dr):
    """Global normals and indices of the box faces shared by the dim simplex vertices vi: (normals, face indices)."""
    v1, v2, v3 = vi
    mat = o.mat
    F = A.F
    if dim == 3:
        x = int(bool(v1 & 1) and bool(v2 & 1) and bool(v3 & 1)) - int(not (v1 & 1) and not (v2 & 1) and not (v3 & 1))
        y = int(bool(v1 & 2) and bool(v2 & 2) and bool(v3 & 2)) - int(not (v1 & 2) and not (v2 & 2) and not (v3 & 2))
        z = int(bool(v1 & 4) and bool(v2 & 4) and bool(v3 & 4)) - int(not (v1 & 4) and not (v2 & 4) and not (v3 & 4))
        res = globalcoord(mat, None, F(x), F(y), F(z))
        ind = []
        if x:
            ind.append(0)
        if y:
            ind.append(2)
        if z:
            ind.append(4)
        if x + y + z == -1:
            ind[0] += 1
        if len(ind) == 1:
            return [res], ind
        return boxNormals2(A, mat, dr)
    if dim == 2:
        x = int(bool(v1 & 1) and bool(v2 & 1)) - int(not (v1 & 1) and not (v2 & 1))
        y = int(bool(v1 & 2) and bool(v2 & 2)) - int(not (v1 & 2) and not (v2 & 2))
        z = int(bool(v1 & 4) and bool(v2 & 4)) - int(not (v1 & 4) and not (v2 & 4))
        res, ind = [], []
        if x:
            res.append(globalcoord(mat, None, F(x), A.Z, A.Z))
            ind.append(0 if x > 0 else 1)
        if y:
            res.append(globalcoord(mat, None, A.Z, F(y), A.Z))
            ind.append(2 if y > 0 else 3)
        if z:
            res.append(globalcoord(mat, None, A.Z, A.Z, F(z)))
            ind.append(4 if z > 0 else 5)
        if res:
            return res, ind
        return boxNormals2(A, mat, dr)
    if dim == 1:
        x = A.ONE if v1 & 1 else -A.ONE
        y = A.ONE if v1 & 2 else -A.ONE
        z = A.ONE if v1 & 4 else -A.ONE
        return ([globalcoord(mat, None, x, A.Z, A.Z), globalcoord(mat, None, A.Z, y, A.Z),
                 globalcoord(mat, None, A.Z, A.Z, z)], [0 if x > 0 else 1, 2 if y > 0 else 3, 4 if z > 0 else 5])
    return [], []


def boxEdgeNormals(A, o, dim, v, vi):
    """Unit directions of the box edges at the simplex vertices vi and their end points; writes the vertices to v."""
    s, mat, pos = o.size, o.mat, o.pos
    x = s[0] if vi[0] & 1 else -s[0]
    y = s[1] if vi[0] & 2 else -s[1]
    z = s[2] if vi[0] & 4 else -s[2]
    v[0] = globalcoord(mat, pos, x, y, z)
    if dim == 2:
        x2 = s[0] if vi[1] & 1 else -s[0]
        y2 = s[1] if vi[1] & 2 else -s[1]
        z2 = s[2] if vi[1] & 4 else -s[2]
        v[1] = globalcoord(mat, pos, x2, y2, z2)
        r = sub3(v[1], v[0])
        normalize3(A, r)
        return [r], [list(v[1])]
    if dim == 1:
        res, ends = [], []
        for e in (globalcoord(mat, pos, -x, y, z), globalcoord(mat, pos, x, -y, z), globalcoord(mat, pos, x, y, -z)):
            r = sub3(e, v[0])
            normalize3(A, r)
            res.append(r)
            ends.append(e)
        return res, ends
    return [], []


def cylinderEdge(A, o, normal):
    """The segment of the cylinder side that faces against normal: its two end points (None if normal is axial)."""
    r, h = o.size[0], o.size[1]
    axis = [o.mat[2], o.mat[5], o.mat[8]]
    proj = addScl3(normal, axis, -dot3(normal, axis))
    n = norm3(A, proj)
    if n < A.MINVAL:
        return None
    sc = -r / n
    c = addScl3(o.pos, proj, sc)
    return [addScl3(c, axis, -h), addScl3(c, axis, h)]


COS16 = (1.000000000000000, 0.923879532511287, 0.707106781186548, 0.382683432365090, 0.000000000000000,
         -0.382683432365090, -0.707106781186547, -0.923879532511287, -1.000000000000000, -0.923879532511287,
         -0.707106781186548, -0.382683432365090, 0.000000000000000, 0.382683432365090, 0.707106781186547,
         0.923879532511287)
SIN16 = (0.000000000000000, 0.382683432365090, 0.707106781186547, 0.923879532511287, 1.000000000000000,
         0.923879532511287, 0.707106781186548, 0.382683432365090, 0.000000000000000, -0.382683432365090,
         -0.707106781186547, -0.923879532511287, -1.000000000000000, -0.923879532511287, -0.707106781186548,
         -0.382683432365090)


def cylinderFace(A, o, idx):
    """The cap of the cylinder (idx 0: +z, else -z) as a 16-sided polygon in the global frame."""
    sgn = -A.ONE if idx else A.ONE
    out = []
    for i in range(16):
        x = A.F(COS16[i]) * o.size[0]
        y = -A.F(SIN16[i]) * o.size[0] * sgn
        out.append(globalcoord(o.mat, o.pos, x, y, sgn * o.size[1]))
    return out


_BOXFACE = {0: ((1, 1, 1), (1, 1, -1), (1, -1, -1), (1, -1, 1)), 1: ((-1, 1, -1), (-1, 1, 1), (-1, -1, 1), (-1, -1, -1)),
            2: ((-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)), 3: ((-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)),
            4: ((-1, 1, 1), (1, 1, 1), (1, -1, 1), (-1, -1, 1)), 5: ((1, 1, -1), (-1, 1, -1), (-1, -1, -1), (1, -1, -1))}


def boxFace(A, o, idx):
    """The four vertices of box face idx in the global frame."""
    s = o.size
    return [globalcoord(o.mat, o.pos, *(s[k] if c > 0 else -s[k] for k, c in enumerate(cs))) for cs in _BOXFACE[idx]]


def meshFace(A, o, idx):
    """The vertices of mesh polygon idx in the global frame, in reverse order."""
    me = o.mesh
    adr, nv = me.polyvertadr[idx], me.polyvertnum[idx]
    return [globalcoord(o.mat, o.pos, *me.vert[int(me.polyvert[adr + i])]) for i in range(nv - 1, -1, -1)]


def alignedFaces(A, v, w, dr, face_tol):
    """The most anti-parallel pair of face normals (one from v, one from w) across the direction dr, or None."""
    best = -face_tol
    dir_tol = A.EDGE_TOL * norm3(A, dr)
    res = None
    for i in range(len(v)):
        if dot3(v[i], dr) >= -dir_tol:
            continue
        for j in range(len(w)):
            if dot3(w[j], dr) <= dir_tol:
                continue
            t = dot3(v[i], w[j])
            if t < best:
                best, res = t, (i, j)
    return res


def alignedFaceEdge(A, edge, face, dr):
    """The first (edge index, face index) pair where an edge direction is perpendicular to a face normal, or None."""
    for i in range(len(face)):
        if dot3(face[i], dr) <= A.MINVAL:
            continue
        for j in range(len(edge)):
            if abs(dot3(edge[j], face[i])) < A.EDGE_TOL:
                return (j, i)
    return None


def simplexDim(vi, v):
    """Number of distinct vertices among the three simplex vertex indices vi; compacts vi and v in place."""
    if vi[0] != vi[1]:
        return 2 if (vi[2] == vi[0] or vi[2] == vi[1]) else 3
    if vi[0] != vi[2]:
        vi[1] = vi[2]
        v[1] = list(v[2])
        return 2
    return 1


def inflate(A, nx, x1, x2, dist, m1, m2, normal):
    """Move the witness points back out by the margins m1, m2 that were shrunk off, and reduce the distances."""
    if not m1 and not m2:
        return
    if normal is not None:
        n = list(normal)
    else:
        n = sub3(x2[0], x1[0])
        normalize3(A, n)
    for i in range(nx):
        if m1:
            x1[i] = addScl3(x1[i], n, m1)
        if m2:
            x2[i] = addScl3(x2[i], n, -m2)
        dist[i] = dist[i] - (m1 + m2)


def geomEdgeNormals(A, o, dim, tri, trii, x):
    """Edge directions and end points of object o at its simplex (by geom type): (directions, end points)."""
    if o.type == BOX:
        return boxEdgeNormals(A, o, dim, tri, trii)
    if o.type == MESH:
        return meshEdgeNormals(A, o, dim, tri, trii)
    if o.type == CYLINDER:
        if dim in (1, 2):
            return [[o.mat[2], o.mat[5], o.mat[8]]], [None]
        return [], []
    if o.type == CAPSULE:
        r = [o.mat[2], o.mat[5], o.mat[8]]
        pr = dot3(sub3(x, o.pos), r)
        L = o.size[1]
        tri[0] = addScl3(x, r, -pr - L)
        return [r], [addScl3(x, r, -pr + L)]
    return [], []


def _normals(A, o, nface, trii, dr):
    if o.type == BOX:
        return boxNormals(A, o, nface, trii, dr)
    if o.type == MESH:
        return meshNormals(A, o, nface, trii)
    if o.type == CYLINDER:
        if nface == 1:
            return [globalcoord(o.mat, None, A.Z, A.Z, -A.ONE if trii[0] else A.ONE)], [trii[0]]
        return [], []
    return [], []


def _face(A, o, ind):
    if o.type == BOX:
        return boxFace(A, o, ind)
    if o.type == MESH:
        return meshFace(A, o, ind)
    if o.type == CYLINDER:
        return cylinderFace(A, o, ind)
    return []


def multicontact(A, o1, o2, x1, x2, dist, nconmax):
    """mjc_multicontact (no planes here: plane pairs do not reach mjc_Convex).  Writes x1, x2, dist; returns nx."""
    if o1.nsupp < 1 or o2.nsupp < 1:
        return 1
    if o1.type == MESH and not o1.mesh.polynum:
        return 1
    if o2.type == MESH and not o2.mesh.polynum:
        return 1
    tris = []
    for o in (o1, o2):
        s1 = 1 if o.nsupp > 1 else 0
        s2 = 2 if o.nsupp > 2 else 0
        ti = [o.suppind[0], o.suppind[s1], o.suppind[s2]]
        tv = [list(o.suppvert[0]), list(o.suppvert[s1]), list(o.suppvert[s2])]
        nf = simplexDim(ti, tv)
        tris.append((ti, tv, nf))
    (t1i, t1, nface1), (t2i, t2, nface2) = tris
    dr = sub3(x2[0], x1[0])
    dneg = sub3(x1[0], x2[0])
    n1, idx1 = _normals(A, o1, nface1, t1i, dneg)
    n2, idx2 = _normals(A, o2, nface2, t2i, dr)
    edgecon1 = edgecon2 = 0
    res = alignedFaces(A, n1, n2, dr, A.FACE_TOL)
    if res is None:
        order = (1, 2)
        if (nface2 < nface1 or not n2) and nface2 < 3 and n1:
            order = (2, 1)
        for kk in order:
            if kk == 1 and nface1 < 3 and n2:
                edge, ends = geomEdgeNormals(A, o1, nface1, t1, t1i, x1[0])
                res = alignedFaceEdge(A, edge, n2, dr)
                if res is not None:
                    edgecon1 = 1
                    break
            elif kk == 2 and nface2 < 3 and n1:
                edge, ends = geomEdgeNormals(A, o2, nface2, t2, t2i, x2[0])
                res = alignedFaceEdge(A, edge, n1, dneg)
                if res is not None:
                    edgecon2 = 1
                    break
        if not edgecon1 and not edgecon2:
            return 1
    i, j = res
    if edgecon1:
        if o1.type == CYLINDER:
            face1 = cylinderEdge(A, o1, n2[j])
            if face1 is None:
                return 1
        else:
            face1 = [list(t1[0]), list(ends[i])]
    else:
        face1 = _face(A, o1, idx1[j] if edgecon2 else idx1[i])
    if edgecon2:
        if o2.type == CYLINDER:
            face2 = cylinderEdge(A, o2, n1[j])
            if face2 is None:
                return 1
        else:
            face2 = [list(t2[0]), list(ends[i])]
    else:
        face2 = _face(A, o2, idx2[j])
    m1 = A.HALF * o1.margin if o1.type != CAPSULE else A.Z
    m2 = A.HALF * o2.margin if o2.type != CAPSULE else A.Z
    margin = m1 + m2
    if edgecon1:
        wd = scl3(n2[j], -A.ONE)
        normal = list(wd)
        out = polygonClip(A, nconmax, face2, len(face2), face1, len(face1), n2[j], wd, margin)
        out = [(b, a, d) for a, b, d in out]           # polygonClip(x2, x1, ...)
    elif edgecon2:
        wd = scl3(n1[j], -A.ONE)
        normal = list(n1[j])
        out = polygonClip(A, nconmax, face1, len(face1), face2, len(face2), n1[j], wd, margin)
    else:
        wd = list(n2[j])
        normal = scl3(n2[j], -A.ONE)
        out = polygonClip(A, nconmax, face1, len(face1), face2, len(face2), n1[i], wd, margin)
    if out:
        for k, (a, b, d) in enumerate(out):
            x1[k], x2[k], dist[k] = a, b, d
        inflate(A, len(out), x1, x2, dist, m1, m2, normal)
        return len(out)
    return 1


# ------------------------------------------------------------------------------------------------ mjc_ccd

def ccd(A, st, o1, o2, tolerance, max_iterations, max_contacts):
    """mjc_ccd: distance or penetration of o1 and o2; writes the contacts to st and returns the smallest distance."""
    st.x1[0], st.x2[0] = o1.center(), o2.center()
    st.gjk_iterations = st.epa_iterations = 0
    st.epa_status = -1
    st.tolerance, st.max_iterations = tolerance, max_iterations
    st.max_contacts = min(max_contacts, MAXCONPAIR)
    st.dist_cutoff = A.Z
    if (o1.type in (SPHERE, CAPSULE) or o2.type in (SPHERE, CAPSULE) or o1.margin > 0 or o2.margin > 0):
        k1, k2, mg1, mg2 = o1.kind, o2.kind, o1.margin, o2.margin
        fm1 = A.HALF * mg1
        o1.margin = A.Z
        if o1.type == SPHERE:
            fm1 = fm1 + o1.size[0]
            o1.kind = "point"
        elif o1.type == CAPSULE:
            fm1 = fm1 + o1.size[0]
            o1.kind = "line"
        fm2 = A.HALF * mg2
        o2.margin = A.Z
        if o2.type == SPHERE:
            fm2 = fm2 + o2.size[0]
            o2.kind = "point"
        elif o2.type == CAPSULE:
            fm2 = fm2 + o2.size[0]
            o2.kind = "line"
        st.dist_cutoff = st.dist_cutoff + (fm1 + fm2)
        gjk(A, st, o1, o2)
        st.dist_cutoff = A.Z
        o1.margin, o2.margin, o1.kind, o2.kind = mg1, mg2, k1, k2
        if st.dist[0] > st.tolerance:
            if fm1 or fm2:
                n = sub3(st.x2[0], st.x1[0])
                normalize3(A, n)
                for i in range(st.nx):
                    if fm1:
                        st.x1[i] = addScl3(st.x1[i], n, fm1)
                    if fm2:
                        st.x2[i] = addScl3(st.x2[i], n, -fm2)
                    st.dist[i] = st.dist[i] - (fm1 + fm2)
            if st.dist[0] > st.dist_cutoff:
                st.dist[0] = A.MAXLIM
            elif max_contacts > 1 and st.dist[0] < 0 and o1.nsupp > 0:
                st.nx = multicontact(A, o1, o2, st.x1, st.x2, st.dist, st.max_contacts)
                return min(st.dist[:st.nx])
            return st.dist[0]
        st.gjk_iterations = 0
        st.x1[0], st.x2[0] = o1.center(), o2.center()
    gjk(A, st, o1, o2)
    if st.dist[0] <= tolerance and o1.nsupp > 1 and not st.separated:
        st.dist[0] = A.Z
        pt = Polytope(A, max_iterations)
        if o1.nsupp == 2:
            ret = polytope2(A, pt, st, o1, o2)
        elif o1.nsupp == 3:
            ret = polytope3(A, pt, st, o1, o2, 1)
        else:
            ret = polytope4(A, pt, st, o1, o2)
        st.epa_status = ret
        if not ret:
            face = epa(A, st, pt, o1, o2)
            if max_contacts > 1 and face is not None:
                st.nx = multicontact(A, o1, o2, st.x1, st.x2, st.dist, st.max_contacts)
    m = st.dist[0]
    for i in range(1, st.nx):
        if st.dist[i] < m:
            m = st.dist[i]
    return m


def max_contacts(t1, t2):
    """maxContacts with nativeccd and multiccd on (the defaults); a heightfield prism gets 1 (MuJoCo 4.1.0)."""
    if HFIELD in (t1, t2):
        return 1
    face = (BOX, MESH, CYLINDER)
    if t1 == BOX and t2 == BOX:
        return 8
    if t1 in face and t2 in face:
        return 4
    if (t1 == CAPSULE and t2 in face) or (t1 in face and t2 == CAPSULE) or (t1 == CAPSULE and t2 == CAPSULE):
        return 2
    return 1


def make_frame(A, n):
    """mju_makeFrame on (normal, 0, 0)."""
    f = list(n) + [A.Z] * 6
    x = f[0:3]
    normalize3(A, x)
    f[0:3] = x
    if f[1] < 0.5 and f[1] > -0.5:
        y = [A.Z, A.ONE, A.Z]
    else:
        y = [A.Z, A.Z, A.ONE]
    tmp = cross3(x, y)
    if dot3(tmp, tmp) < A.FRAME_EPS2:
        n2 = x[1] * x[1] + x[2] * x[2]
        if n2 >= A.FRAME_EPS2:
            z = [A.Z, x[2], -x[1]]
        else:
            z = [-x[2], A.Z, x[0]]
            n2 = x[0] * x[0] + x[2] * x[2]
        inv = A.ONE / A.sqrt(n2)
        z = [z[0] * inv, z[1] * inv, z[2] * inv]
        y = cross3(z, x)
    else:
        y = cross3(tmp, x)
        inv = A.ONE / A.sqrt(dot3(y, y))
        y = [y[0] * inv, y[1] * inv, y[2] * inv]
        z = cross3(x, y)
    return x + y + z


def sub_convex(A, o1, o2, margin, tolerance, iterations):
    """mjc_SubConvex with nativeccd: list of (dist, pos, frame)."""
    nmax = max_contacts(o1.type, o2.type)
    st = Status(A)
    out = []
    if ccd(A, st, o1, o2, tolerance, iterations, nmax) < 0:
        for i in range(st.nx):
            d = margin + st.dist[i]
            p = add3(st.x1[i], st.x2[i])
            p = scl3(p, A.HALF)
            n = sub3(st.x1[i], st.x2[i])
            normalize3(A, n)
            out.append((d, p, make_frame(A, n)))
    return out


# ------------------------------------------------------------------------------------- driving it from a model

def geom_obj(A, m, d, g, margin, meshes):
    """The collision object of geom g of model m at the pose in data d; meshes caches the mesh arrays by float type."""
    t = int(m.geom_type[g])
    mesh = None
    if t == MESH:
        did = int(m.geom_dataid[g])
        key = (did, A.F)
        if key not in meshes:
            meshes[key] = Mesh(m, did, A)
        mesh = meshes[key]
    return Obj(A, t, d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], margin, mesh)


def hfield_prisms(A, m, d, g1, g2, margin, meshes):
    """The prisms of heightfield g1 that MuJoCo collides with g2 (mjc_hfieldSubgridGeom, mjc_hfieldCellMask; the
    selection in float64, as C), each in hfield-local coordinates (mjc_initHFieldPrism, in A's arithmetic)."""
    D = Ar(float)
    hid = int(m.geom_dataid[g1])
    nr, nc = int(m.hfield_nrow[hid]) - 1, int(m.hfield_ncol[hid]) - 1
    sz = [float(x) for x in m.hfield_size.reshape(-1)[4 * hid:4 * hid + 4]]
    p1, m1 = [float(x) for x in d.geom_xpos[g1]], [float(x) for x in d.geom_xmat[g1].reshape(-1)]
    p2, m2 = [float(x) for x in d.geom_xpos[g2]], [float(x) for x in d.geom_xmat[g2].reshape(-1)]
    lp = mulMatTVec3(m1, sub3(p2, p1))
    r = float(m.geom_rbound[g2]) + margin
    if (sz[0] < lp[0] - r or -sz[0] > lp[0] + r or sz[1] < lp[1] - r or -sz[1] > lp[1] + r
            or sz[2] < lp[2] - r or -sz[3] > lp[2] + r):
        return []
    o = geom_obj(D, m, d, g2, 0.0, meshes)
    o.mat = [m1[0 + i] * m2[0 + j] + m1[3 + i] * m2[3 + j] + m1[6 + i] * m2[6 + j] for i in range(3) for j in range(3)]
    o.pos = lp
    aamm = [0.0] * 6
    for i in range(3):
        e = [0.0, 0.0, 0.0]
        e[i] = 1.0
        aamm[i + 3] = o.support(e)[i] + margin
        e[i] = -1.0
        aamm[i] = o.support(e)[i] - margin
    if nr < 1 or nc < 1:
        return []
    if aamm[0] > sz[0] or aamm[3] < -sz[0] or aamm[1] > sz[1] or aamm[4] < -sz[1] or aamm[2] > sz[2] or aamm[5] < -sz[3]:
        return []
    cmin = int(max(0, math.floor((aamm[0] + sz[0]) / (2.0 * sz[0]) * nc)))
    cmax = int(min(nc, math.ceil((aamm[3] + sz[0]) / (2.0 * sz[0]) * nc)))
    rmin = int(max(0, math.floor((aamm[1] + sz[1]) / (2.0 * sz[1]) * nr)))
    rmax = int(min(nr, math.ceil((aamm[4] + sz[1]) / (2.0 * sz[1]) * nr)))
    if cmin == cmax:
        cmin, cmax = (cmin - 1 if cmin > 0 else cmin), (cmax + 1 if cmax < nc else cmax)
    if rmin == rmax:
        rmin, rmax = (rmin - 1 if rmin > 0 else rmin), (rmax + 1 if rmax < nr else rmax)
    zmin = aamm[2]
    data = m.hfield_data[int(m.hfield_adr[hid]):]
    ncol = nc + 1

    def h(rr, cc):
        return float(data[rr * ncol + cc]) * sz[2]

    size = [A.F(x) for x in sz]
    dx = (A.F(2.0) * size[0]) / A.F(nc)
    dy = (A.F(2.0) * size[1]) / A.F(nr)
    out = []
    for rr in range(rmin, rmax):
        for cc in range(cmin, cmax):
            h00, h10, h01, h11 = h(rr, cc), h(rr + 1, cc), h(rr, cc + 1), h(rr + 1, cc + 1)
            mask = (0 if (h10 < zmin and h00 < zmin and h11 < zmin) else 1) | \
                   (0 if (h00 < zmin and h01 < zmin and h11 < zmin) else 2)
            for tri in (0, 1):
                if not mask & (1 << tri):
                    continue
                gc = (cc, cc + tri, cc + 1)
                gr = (rr + 1 - tri, rr, rr + 1)
                pr = [A.Z] * 18
                for k in range(3):
                    x = dx * A.F(gc[k]) - size[0]
                    y = dy * A.F(gr[k]) - size[1]
                    z = A.F(float(data[gr[k] * ncol + gc[k]])) * size[2]
                    pr[3 * k], pr[3 * k + 1], pr[3 * k + 2] = x, y, -size[3]
                    pr[9 + 3 * k], pr[9 + 3 * k + 1], pr[9 + 3 * k + 2] = x, y, z
                out.append((pr, size))
    return out


def filter_maxconpair(cons):
    """filterPreContacts (engine_collision_driver.c): more than mjMAXCONPAIR contacts from the prisms of one pair
    are cut down to 50, the deepest first, then greedily the one farthest from those already kept."""
    if len(cons) <= MAXCONPAIR:
        return cons
    n = len(cons)
    sel, mind = [False] * n, [1e10] * n
    best, bd = -1, -1e10
    for i, c in enumerate(cons):
        if -c[0] > bd:
            bd, best = -c[0], i
    k = 0
    while k < MAXCONPAIR and best >= 0:
        sel[best] = True
        bp = cons[best][1]
        nb, nbd = -1, -1
        for i, c in enumerate(cons):
            if sel[i]:
                continue
            p = c[1]
            dx, dy, dz = p[0] - bp[0], p[1] - bp[1], p[2] - bp[2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < mind[i]:
                mind[i] = d2
            if mind[i] > nbd:
                nbd, nb = mind[i], i
        k += 1
        best = nb
    return [c for i, c in enumerate(cons) if sel[i]]


def pair_contacts(A, m, d, g1, g2, margin, meshes):
    """The contacts mjc_Convex (or, for a heightfield, every prism's mjc_SubConvex) makes for g1, g2."""
    tol, it = A.F(float(m.opt.ccd_tolerance)), int(m.opt.ccd_iterations)
    if int(m.geom_type[g1]) == HFIELD:
        out = []
        for pr, size in hfield_prisms(A, m, d, g1, g2, float(margin), meshes):
            o1 = Obj(A, HFIELD, d.geom_xpos[g1], d.geom_xmat[g1], [0, 0, 0], margin, prism=pr)
            o1.size = size
            o2 = geom_obj(A, m, d, g2, margin, meshes)
            out += sub_convex(A, o1, o2, A.F(float(margin)), tol, it)
        return filter_maxconpair(out)
    o1 = geom_obj(A, m, d, g1, margin, meshes)
    o2 = geom_obj(A, m, d, g2, margin, meshes)
    return sub_convex(A, o1, o2, A.F(float(margin)), tol, it)


def patch_contacts(A, m, d, g1, g2, margin, meshes):
    """The whole contact patch mjc_Convex clips for g1, g2: pair_contacts with the contact cap lifted, so that
    polygonClip returns every point of the clipped polygon instead of the four hull4 picks (nconmax < 5).  The face
    patch rule compares float32 / kernel points against this, not only against C's four."""
    global max_contacts
    capped = max_contacts

    def uncapped(t1, t2):
        return MAXCONPAIR if capped(t1, t2) == 4 else capped(t1, t2)

    max_contacts = uncapped
    try:
        return pair_contacts(A, m, d, g1, g2, margin, meshes)
    finally:
        max_contacts = capped


def _key(c):
    return (float(c[0]), tuple(float(x) for x in c[1]), tuple(float(x) for x in c[2]))
