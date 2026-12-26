# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c, src/engine/engine_core_util.c (MuJoCo 4.1.0).
# Changes: C -> NumPy; replayed are the contact frame, the line-search coefficients and the contact-force decoding.
"""Error metric, set matching for contacts, row matching for constraints, tolerance lookup.

The metric: for every element

        scaled error  =  |got - want| / (|want| + floor)

`floor` is a per-field constant measured once (the typical magnitude of the field's non-zero entries over
the measurement corpus; stored in tolerances.json).  The error is NOT divided by the largest entry of the
array, so zeroing a small but real entry is caught.  A field passes when its largest scaled error is at
most the tolerance.  The worst element and its index are reported.

Reference for every comparison: MuJoCo 4.1.0 in float64.  The tolerance tables are read from the test assets
folder (assets_dir()).
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import os
import pathlib

import numpy as np

from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import segments as seglib

EPS32 = float(np.finfo(np.float32).eps)
EPS64 = float(np.finfo(np.float64).eps)


def assets_dir():
    """The folder that holds the tolerance tables (tolerances.json, tolerances_extra.json): `tests/assets`, or the
    folder named by the environment variable NEURON_SIM_TEST_ASSETS when it is set."""
    override = os.environ.get("NEURON_SIM_TEST_ASSETS")
    if override:
        return pathlib.Path(override)
    return pathlib.Path(__file__).resolve().parents[2] / "assets"


@dataclasses.dataclass
class FieldResult:
    """The outcome of comparing one field: pass or fail, the largest scaled error and where it is."""

    field: str
    ok: bool
    err: float = 0.0            # largest scaled error
    tol: float = 0.0
    floor: float = 0.0
    n: int = 0                  # elements compared
    worst: tuple = None         # index of the worst element (environment first)
    got: float = None
    want: float = None
    msg: str = ""
    per_env: list = None        # largest scaled error per environment (measurement uses this)
    budget_envs: list = None    # environments over tolerance that the GJK / EPA outlier budget let pass
    boundary: list = None       # contacts excused by the detection-boundary rule: (env, side, slot or index, why)
    kind: str = "value"         # value | structure

    def line(self):
        """One line of text for a report."""
        flag = "pass" if self.ok else "FAIL"
        if self.kind == "structure" or (self.msg and not self.n):
            return f"  {self.field:26s} {flag}  {self.msg}"
        s = f"  {self.field:26s} {flag}  max error {self.err:.3e}  tolerance {self.tol:.3e}  elements {self.n}"
        if self.worst is not None and self.err > 0:
            s += f"  worst at {tuple(int(i) for i in self.worst)}: got {self.got:.9g} want {self.want:.9g}"
        if self.msg:
            s += f"  [{self.msg}]"
        return s

    def as_json(self):
        """The result as a JSON-serialisable dict."""
        d = {"field": self.field, "ok": bool(self.ok), "err": float(self.err), "tol": float(self.tol),
             "n": int(self.n)}
        if self.worst is not None:
            d["worst"] = [int(i) for i in self.worst]
        if self.msg:
            d["msg"] = self.msg
        if self.budget_envs:
            d["budget_envs"] = [int(e) for e in self.budget_envs]
        if self.boundary:
            d["boundary"] = [{"env": int(e), "side": side, ("slot" if side == "engine" else "index"): int(i), "why": why}
                             for e, side, i, why in self.boundary]
        return d


# --------------------------------------------------------------------------------------------------
# tolerances
# --------------------------------------------------------------------------------------------------


# A narrow-phase segment's candidate slots (cand_*) are looked up under the contact field they become, when the table
# has no line of their own (kernel_vs_reference compares them on a candidate-only segment).  Same numbers, same
# floor.
CAND_ALIAS = {"cand_dist": "contact_dist", "cand_pos": "contact_pos", "cand_frame": "contact_frame"}


class Tolerances:
    """The measured tolerance table (tolerances.json).  A test never carries a tolerance of its own.

    Layout:  segments -> key ('rne', 'solve_cg@validation', 'step@free20') -> model short name or '*'
             -> field -> {floor, float64, float32, kernel}.
    '*' is the loosest measured model; it is used for a model that was not in the measurement."""

    def __init__(self, data, model=None):
        self.data = data
        self.model = model

    @classmethod
    def load(cls, path=None):
        """Read a tolerance table: `path` (a pathlib.Path), or tolerances.json in assets_dir() by default."""
        path = path or (assets_dir() / "tolerances.json")
        if not path.exists():
            raise mjref.MissingPiece(f"tolerance table {path} not found.")
        return cls(json.loads(path.read_text()))

    def for_model(self, model):
        """The same table, looked up for one model (short name)."""
        return type(self)(self.data, model)

    def has_chip(self):
        """The chip tolerances exist and are signed off: tolerances.json has chip.signed_by (next to the same
        segment -> model -> field layout as `segments`, with the float32 column measured on the chip)."""
        return bool((self.data.get("chip") or {}).get("signed_by"))

    def _entry(self, key, field, section="segments"):
        segs = self.data.get(section) or {}
        keys = [key] + ([key.split("@")[0]] if "@" in key else [])
        for k in keys:
            by_model = segs.get(k) or {}
            for mdl in (self.model, "*"):
                e = (by_model.get(mdl) or {}).get(field)
                if e is not None:
                    return e
        if key.startswith("narrowphase_"):
            e = self._family_entry(key, field, segs)
            if e is None and field in CAND_ALIAS:
                return self._entry(key, CAND_ALIAS[field], section)
            return e
        return None

    def _family_entry(self, key, field, segs):
        """A pair family made of several elementary pairs takes the loosest measured member."""
        pairs = seglib.family_pairs(key[len("narrowphase_"):].split("@")[0])
        found = []
        for a, b in sorted(pairs or ()):
            by_model = segs.get(f"narrowphase_{a}_{b}") or {}
            e = (by_model.get(self.model) or {}).get(field) or (by_model.get("*") or {}).get(field)
            if e is not None:
                found.append(e)
        if len(found) < 1 or (pairs and len(pairs) == 1):
            return None
        out = {"floor": max(e["floor"] for e in found)}
        for lvl in ("float64", "float32", "kernel"):
            if all(lvl in e for e in found):
                out[lvl] = max(e[lvl] for e in found)
        return out

    def lookup(self, key, field, level, steps=None):
        """(floor, tolerance) for a segment key, a field and a level ('float64'|'float32'|'kernel'|'chip')."""
        section = "chip" if level == "chip" else "segments"
        lvl = "float32" if level == "chip" else level
        e = self._entry(key, field, section)
        if level == "chip" and e is None:
            # A segment not yet measured on the chip is assessed at its kernel tolerance.  A chip tolerance is never
            # below the kernel one (it is max(kernel, 4 x measured)), so this is the strictest it can be.
            k = self._entry(key, field, "segments")
            if k is not None and "kernel" in k:
                e = {"floor": k["floor"], "float32": k["kernel"]}
        if e is None or lvl not in e:
            what = "chip tolerance" if level == "chip" else "tolerance"
            raise mjref.MissingPiece(
                f"the {what} table has no entry for segment={key} field={field} level={level}. A tolerance has to be "
                "measured first; it cannot be filled in ad hoc."
            )
        tol = float(e[lvl])
        if level == "chip":
            # The rule max(kernel, 4 x measured) is enforced here, not in the table: some chip entries of the table
            # are below the kernel tolerance (sphere_sphere contact_dist 1.91e-6 against kernel 3.6e-5), which would
            # fail a float32 rounding of 1.5e-8 on humanoid scale.
            k = self._entry(key, field, "segments")
            if k is not None and "kernel" in k and float(k["kernel"]) > tol:
                tol = float(k["kernel"])
        base = key.split("@")[0]
        if steps and steps > 1 and base in ("step", "step_smooth"):
            e20 = self._entry(base + "@free20", field, section)
            if e20 is None or lvl not in e20:
                raise mjref.MissingPiece(f"the tolerance table has no {field}/{level} entry for {base}@free20.")
            t20 = max(float(e20[lvl]), tol)
            frac = (min(steps, seglib.MAX_FREE_STEPS) - 1) / (seglib.MAX_FREE_STEPS - 1)
            tol = float(np.exp(np.log(tol) * (1 - frac) + np.log(t20) * frac))
        return float(e["floor"]), tol


class FixedTolerances(Tolerances):
    """Used while measuring: floor from a table (or 1), tolerance infinite, so nothing fails on value."""

    def __init__(self, floors=None, model=None):
        self.floors = floors or {}
        self.data = {}
        self.model = model

    def for_model(self, model):
        """The same floors, looked up for one model."""
        return FixedTolerances(self.floors, model)

    def lookup(self, key, field, level, steps=None):
        """(floor, inf): the floor of (key, model, field), else of (key, field), else 1."""
        f = self.floors.get((key, self.model, field), self.floors.get((key, field), 1.0))
        return float(f), float("inf")


class Unbounded(Tolerances):
    """The table's floors with an infinite tolerance: used to read off an error without assessing it."""

    def __init__(self, base):
        self.base, self.data, self.model = base, base.data, base.model

    def for_model(self, model):
        """The same view over the table narrowed to one model."""
        return Unbounded(self.base.for_model(model))

    def lookup(self, key, field, level, steps=None):
        """(floor of the table, inf)."""
        return self.base.lookup(key, field, level, steps)[0], float("inf")


class CaseTolerances(Tolerances):
    """The table, widened for one case: a field's tolerance is never below `allow[field]`, which is a multiple
    of the error MuJoCo itself makes on this very case under the same handicap (see runner.case_tolerances)."""

    def __init__(self, base, allow):
        self.base, self.allow, self.data, self.model = base, allow, base.data, base.model

    def for_model(self, model):
        """The same widening over the table narrowed to one model."""
        return CaseTolerances(self.base.for_model(model), self.allow)

    def lookup(self, key, field, level, steps=None):
        """(floor, tolerance) of the table, the tolerance raised to the case's allowance for the field."""
        floor, tol = self.base.lookup(key, field, level, steps)
        return floor, max(tol, self.allow.get(field, self.allow.get(CAND_ALIAS.get(field), 0.0)))


# --------------------------------------------------------------------------------------------------
# dense fields
# --------------------------------------------------------------------------------------------------


def _is_int(a):
    return np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_


def scaled(got, want, floor):
    """The scaled error |got - want| / (|want| + floor), element by element, in float64."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.abs(got - want) / (np.abs(want) + floor)


def check_array(field, got, want, floor, tol, dtype, *, exact_int=False, env_ids=None):
    """Compare one batched array.  `want` is float64 (or int) with the same leading axis."""
    if got is None:
        return FieldResult(field, False, tol=tol, kind="structure",
                           msg="the engine's get_data did not return this field")
    got = np.asarray(got)
    want = np.asarray(want)
    if exact_int or _is_int(want):
        if not _is_int(got):
            return FieldResult(field, False, kind="structure", msg=f"expected an integer type, got {got.dtype}")
    else:
        if got.dtype != np.dtype(dtype):
            return FieldResult(field, False, kind="structure",
                               msg=f"wrong dtype: this run is {np.dtype(dtype).name}, the field is {got.dtype.name}")
    if got.shape != want.shape:
        base = field.split("[")[0]
        if base in mjref.MAT33 and got.size == want.size and got.shape[:1] == want.shape[:1]:
            got = got.reshape(want.shape)
        else:
            return FieldResult(field, False, kind="structure",
                               msg=f"wrong shape: expected {want.shape}, got {got.shape}")
    if want.size == 0:
        return FieldResult(field, True, tol=tol, floor=floor, n=0)
    if _is_int(want):
        bad = got.astype(np.int64) != want.astype(np.int64)
        if bad.any():
            w = np.unravel_index(int(np.argmax(bad)), bad.shape)
            return FieldResult(field, False, err=float("inf"), tol=0.0, n=int(want.size), worst=w,
                               got=float(got[w]), want=float(want[w]), msg="integer fields must be identical")
        return FieldResult(field, True, n=int(want.size), per_env=[0.0] * want.shape[0])
    finite = np.isfinite(got)
    if not finite.all():
        w = np.unravel_index(int(np.argmin(finite)), finite.shape)
        return FieldResult(field, False, err=float("inf"), tol=tol, n=int(want.size), worst=w, got=float(got[w]),
                           want=float(want[w]), msg="NaN or Inf present")
    e = scaled(got, want, floor)
    w = np.unravel_index(int(np.argmax(e)), e.shape)
    per_env = e.reshape(e.shape[0], -1).max(axis=1).tolist() if e.ndim >= 1 and e.shape[0] else []
    return FieldResult(field, bool(e[w] <= tol), err=float(e[w]), tol=tol, floor=floor, n=int(want.size), worst=w,
                       got=float(got[w]), want=float(want[w]), per_env=per_env)


def tangent_allow(mjm, d):
    """The conditioning of every tangent point C wrote this call (segments.TANGENT_Q): an array
    (2 nwrap,) of lengths, zero except at the two points of each wrapping geom in a tendon path (the pair with the
    same wrap_obj >= 0).  A tangent point is where a straight piece leaves a circle of radius r towards a point q (the
    point before the pair, or the one after it): sqrt(d^2 - r^2) along the tangent, d the distance of q from the
    center (sphere) or from the axis (cylinder, spool drum).  float32 rounds d^2 by about eps32 x d x L (L = |q| +
    |center|, largest coordinates), so the point moves by up to
        a1(q) = sqrt(|s| + eps32 d L) - sqrt(|s|),   s = d^2 - r^2
    (eps32 x L when q is far, sqrt(eps32 d L) when q is on the surface: a spool's anchor on its drum).  A sphere's
    plane of wrapping is that of the center and the two points around the pair, q0 and q1, whose normal float32 turns
    by eps32 L (|p0| + |p1|) / |p0 x p1| (p = q - center): nearly opposite points tilt the plane, and the tangent
    points move by r times that,
        a2 = eps32 L r (|p0| + |p1|) / |p0 x p1|.
    The first point of a pair (towards q0, the point before it) gets a1(q0), the second a1(q1) (the point after it),
    plus a2 on a sphere; at most 2 r.  C's own data (the reference)."""
    n = 2 * mjm.nwrap
    out = np.zeros(n)
    if not n:
        return out
    obj = np.asarray(d.wrap_obj).reshape(-1)
    pts = np.asarray(d.wrap_xpos, dtype=np.float64).reshape(-1, 3)
    for adr, num in zip(np.asarray(d.ten_wrapadr).ravel(), np.asarray(d.ten_wrapnum).ravel(), strict=False):
        adr, end = int(adr), int(adr) + int(num)
        if num <= 0 or adr < 0 or end > n:
            continue
        k = adr
        while k < end:
            g = int(obj[k])
            if g < 0 or k + 1 >= end or int(obj[k + 1]) != g:
                k += 1
                continue
            c = np.asarray(d.geom_xpos[g], dtype=np.float64)
            R = np.asarray(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
            r = float(mjm.geom_size[g, 0])
            sphere = int(mjm.geom_type[g]) == int(mjref.mujoco.mjtGeom.mjGEOM_SPHERE)
            nb = [pts[j] if adr <= j < end and int(obj[j]) != -2 else None for j in (k - 1, k + 2)]
            a = [0.0, 0.0]
            for i, q in enumerate(nb):
                if q is None:
                    continue
                loc = R.T @ (q - c)
                dq = float(np.linalg.norm(loc if sphere else loc[:2]))
                s = abs(dq * dq - r * r)
                L = float(np.abs(q).max() + np.abs(c).max())
                a[i] = float(np.sqrt(s + EPS32 * dq * L) - np.sqrt(s))
            if sphere and nb[0] is not None and nb[1] is not None:
                p0, p1 = nb[0] - c, nb[1] - c
                cr = float(np.linalg.norm(np.cross(p0, p1)))
                L = float(max(np.abs(nb[0]).max(), np.abs(nb[1]).max()) + np.abs(c).max())
                num2 = EPS32 * L * r * float(np.linalg.norm(p0) + np.linalg.norm(p1))
                tilt = num2 / cr if cr > num2 / (2 * r) else 2 * r
                a = [x + tilt for x in a]
            out[k], out[k + 1] = min(a[0], 2 * r), min(a[1], 2 * r)
            k += 2
    return out


def tangent_excused(got, want, allow, q, floor, tol):
    """got with every component of a tangent point moved towards want by q x its allowance (tangent_allow), so that
    check_array assesses what is left by the table.  got, want: (nenv, 2 nwrap, 3) (or (nenv, nwrap, 6)); allow:
    (nenv, 2 nwrap).  Returns (got', the points the allowance let pass: over the table before, within it after)."""
    g = np.asarray(got)
    if g.shape != np.shape(want) or not np.issubdtype(g.dtype, np.floating) or not g.size:
        return got, 0
    w = np.asarray(want, dtype=np.float64)
    a = q * np.asarray(allow, dtype=np.float64)
    shape = g.shape
    g3, w3 = g.astype(np.float64).reshape(shape[0], -1, 3), w.reshape(shape[0], -1, 3)
    if a.shape != g3.shape[:2]:
        return got, 0
    with np.errstate(invalid="ignore"):
        dif = g3 - w3
        cut = np.maximum(np.abs(dif) - a[..., None], 0.0)
        moved = np.where(np.isfinite(dif), w3 + np.sign(dif) * cut, g3)
        before = (np.abs(dif) / (np.abs(w3) + floor) > tol).any(axis=2)
        after = (np.abs(moved - w3) / (np.abs(w3) + floor) > tol).any(axis=2)
    used = [tuple(int(i) for i in ix) for ix in np.argwhere(before & ~after & np.isfinite(dif).all(axis=2))]
    return moved.reshape(shape).astype(g.dtype), used


def check_pairs(field, got, want, envs, floor, tol, nenv, shape_tail=()):
    """Compare matched items (contacts, rows) gathered over environments.  got/want: (n, ...)."""
    if len(got) == 0:
        return FieldResult(field, True, tol=tol, floor=floor, n=0, per_env=[0.0] * nenv)
    got = np.asarray(got, dtype=np.float64).reshape(len(got), -1)
    want = np.asarray(want, dtype=np.float64).reshape(len(want), -1)
    finite = np.isfinite(got)
    if not finite.all():
        i = int(np.argmin(finite.all(axis=1)))
        return FieldResult(field, False, err=float("inf"), tol=tol, n=int(want.size), worst=(int(envs[i]), i),
                           got=float("nan"), want=float(want[i].ravel()[0]), msg="NaN or Inf present")
    e = scaled(got, want, floor)
    w = np.unravel_index(int(np.argmax(e)), e.shape)
    per_env = [0.0] * nenv
    row_max = e.max(axis=1)
    for i, env in enumerate(envs):
        per_env[int(env)] = max(per_env[int(env)], float(row_max[i]))
    return FieldResult(field, bool(e[w] <= tol), err=float(e[w]), tol=tol, floor=floor, n=int(want.size),
                       worst=(int(envs[w[0]]), int(w[0]), int(w[1])), got=float(got[w]), want=float(want[w]),
                       per_env=per_env)


# --------------------------------------------------------------------------------------------------
# contacts: set matching
# --------------------------------------------------------------------------------------------------

CONTACT_GEOM_FIELDS = ("dist", "pos", "frame")
CONTACT_PARAM_FIELDS = ("includemargin", "friction", "solref", "solreffriction", "solimp")


def _hull_project_many(p, pts, chunk=20000):
    """hull_project past 8 points: the same enumeration of every simplex of up to four points, vectorised (the
    least-squares solve by pseudo-inverse, as lstsq), in chunks."""
    pts = np.unique(pts, axis=0)
    best, best_d = pts[0], np.inf
    for k in range(1, min(4, len(pts)) + 1):
        combos = itertools.combinations(range(len(pts)), k)
        while True:
            idx = np.array(list(itertools.islice(combos, chunk)), dtype=np.int64).reshape(-1, k)
            if not len(idx):
                break
            base = pts[idx[:, 0]]
            if k == 1:
                q = base
            else:
                dirs = (pts[idx[:, 1:]] - base[:, None, :]).transpose(0, 2, 1)       # (c, 3, k - 1)
                lam = np.einsum("cij,cj->ci", np.linalg.pinv(dirs), p - base)
                ok = ~((lam < -1e-12).any(axis=1) | (lam.sum(axis=1) > 1 + 1e-12))
                if not ok.any():
                    continue
                q = base[ok] + np.einsum("cij,cj->ci", dirs[ok], lam[ok])
            dist = np.linalg.norm(p - q, axis=1)
            j = int(np.argmin(dist))
            if dist[j] < best_d:
                best, best_d = q[j], float(dist[j])
    return best


def hull_project(p, pts):
    """Closest point to p in the convex hull of the points (exact, by enumerating faces; past 8 points, a whole
    face patch (face_patch), vectorised)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) > 8:
        return _hull_project_many(np.asarray(p, dtype=np.float64), pts)
    best, best_d = pts[0], np.inf
    n = len(pts)
    for k in range(1, min(4, n) + 1):
        for idx in itertools.combinations(range(n), k):
            a = pts[list(idx)]
            if k == 1:
                q = a[0]
            else:
                base = a[0]
                dirs = (a[1:] - base).T                      # (3, k-1)
                lam, *_ = np.linalg.lstsq(dirs, p - base, rcond=None)
                if (lam < -1e-12).any() or lam.sum() > 1 + 1e-12:
                    continue
                q = base + dirs @ lam
            dist = float(np.linalg.norm(p - q))
            if dist < best_d:
                best, best_d = q, dist
    return best


def _assign(pa, pb):
    """Pair up two small point sets, minimising the summed distance.  Returns list of (i, j)."""
    na, nb = len(pa), len(pb)
    if na == 0 or nb == 0:
        return []
    cost = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
    if max(na, nb) <= 6:
        best, best_c = None, np.inf
        small, big, flip = (range(na), range(nb), False) if na <= nb else (range(nb), range(na), True)
        for perm in itertools.permutations(big, len(small)):
            c = sum(cost[(j, i) if flip else (i, j)] for i, j in zip(small, perm, strict=True))
            if c < best_c:
                best, best_c = perm, c
        return [((j, i) if flip else (i, j)) for i, j in zip(small, best, strict=True)]
    pairs, used_a, used_b = [], set(), set()
    for flat in np.argsort(cost, axis=None):
        i, j = divmod(int(flat), nb)
        if i in used_a or j in used_b:
            continue
        pairs.append((i, j))
        used_a.add(i)
        used_b.add(j)
    return pairs


def _contact_arrays(got, required):
    """Pull the engine's contact arrays out of the get_data dict ('contact_x' or 'contact.x')."""
    out, missing = {}, []
    for f in required:
        a = got.get("contact_" + f, got.get("contact." + f))
        if a is None:
            missing.append("contact_" + f)
        else:
            out[f] = np.asarray(a)
    return out, missing


class ContactMatch:
    """Result of matching one batch: per environment, engine slot -> MuJoCo contact index."""

    def __init__(self, nenv):
        self.slot_to_mj = [dict() for _ in range(nenv)]      # exact pairs only
        self.loose_slots = [set() for _ in range(nenv)]      # engine slots in manifold pairs / optional
        self.loose_mj = [set() for _ in range(nenv)]         # MuJoCo contacts not held to a 1:1 match
        self.results = []
        self.count = 0
        self.dropped = 0                                     # MuJoCo contacts a full engine left out (the shallowest)
        self.boundary = []                                   # (env, 'engine' | 'mujoco', slot | index, why)
        self.shallow = []                                    # (env, MuJoCo index, engine slot): frame not compared
        self.seed = []                                       # (env, MuJoCo index, engine slot, frame): tangent seed rule
        self.cancel = []                                     # (env, MuJoCo index, engine slot): fixNormal cancellation
        self.radial = []                                     # (env, MuJoCo index, engine slot, frame | None): radial rule
        self.replay = []                                     # (env, geom pair): float32 replay in place of C


# --------------------------------------------------------------------------------------------------
# contacts: the detection-boundary rule (float32, kernel)
# --------------------------------------------------------------------------------------------------


@functools.cache
def _pair_floor(a, b):
    """contact_dist floor of narrowphase_<a>_<b> in tolerances.json: the scale of the boundary band's cap (the same
    for a pair in every segment).  A pair without a key takes contact_assemble's."""
    try:
        segs = Tolerances.load().data.get("segments") or {}
    except mjref.MissingPiece:
        return 1e-4
    for k in (f"narrowphase_{a}_{b}", "contact_assemble"):
        e = ((segs.get(k) or {}).get("*") or {}).get("contact_dist")
        if e:
            return float(e["floor"])
    return 1e-4


def boundary_band(mjm, geom, includemargin, pos, ref32=False):
    """Absolute width of the margin band for a contact of this geom pair at this position:
    min(K x eps32 x L, max(BOUNDARY_CAP x (|includemargin| + floor), Q x eps32 x L)) (Q: segments.boundary_cap_q,
    the curved GJK / EPA pairs only), L = |pos| (largest coordinate) + 2 x the larger
    bounding radius (segments.py, the boundary rule).  ref32: the reference is itself float32 (kernel against the
    NumPy reference)."""
    g1, g2 = int(geom[0]), int(geom[1])
    types = mjref.geom_pair_types(mjm, g1, g2)
    a, b = seglib._sorted_pair(types)
    rb = max(float(mjm.geom_rbound[g1]), float(mjm.geom_rbound[g2]))
    L = float(np.abs(np.asarray(pos, dtype=np.float64)).max()) + 2.0 * rb
    r = seglib.BOUNDARY_REF32 if ref32 else 1.0
    k = seglib.boundary_k(mjm, types) * r
    cap = max(seglib.BOUNDARY_CAP * (abs(float(includemargin)) + _pair_floor(a, b)),
              seglib.boundary_cap_q(mjm, types) * r * EPS32 * L)
    return min(k * EPS32 * L, cap)


def boundary_band64(mjm, geom, pos):
    """The float64 detection band (segments.BOUNDARY64_K): BOUNDARY64_K[path] x eps64 x L for a pair compared
    point by point (L as in boundary_band), 0 for the patch pairs (MANIFOLD_PAIRS)."""
    g1, g2 = int(geom[0]), int(geom[1])
    types = mjref.geom_pair_types(mjm, g1, g2)
    if seglib._sorted_pair(types) in seglib.MANIFOLD_PAIRS or types in seglib.MANIFOLD_PAIRS:
        return 0.0
    path = seglib.collision_path(mjm, types)
    if path == "analytic" and seglib._sorted_pair(types) not in seglib.BOUNDARY64_ANALYTIC_MEASURED:
        path = "gjk"
    rb = max(float(mjm.geom_rbound[g1]), float(mjm.geom_rbound[g2]))
    L = float(np.abs(np.asarray(pos, dtype=np.float64)).max()) + 2.0 * rb
    return seglib.BOUNDARY64_K[path] * EPS64 * L


def shallow_frame(mjm, geom, dist, pos, level, ref32=False):
    """The shallow-contact frame rule (segments.SHALLOW_FRAME_Q; float32 and kernel, GJK / EPA path, the curved pairs of
    segments.SHALLOW_FRAME_PAIRS): True when this
    contact -- one both sides have; dist and pos are C's (the reference's) -- is so shallow that its float32 normal is
    rounding noise, so its contact_frame is not compared (dist and pos still are).  For engine tests too."""
    if level not in seglib.BOUNDARY_LEVELS:
        return False
    g1, g2 = int(geom[0]), int(geom[1])
    if g1 < 0 or g2 < 0 or g1 >= mjm.ngeom or g2 >= mjm.ngeom:
        return False
    types = mjref.geom_pair_types(mjm, g1, g2)
    if not seglib.gjk_path(mjm, types) or seglib._sorted_pair(types) not in seglib.SHALLOW_FRAME_PAIRS:
        return False
    dist, pos = float(dist), np.asarray(pos, dtype=np.float64)
    if not (np.isfinite(dist) and np.isfinite(pos).all()):
        return False
    L = float(np.abs(pos).max()) + 2.0 * max(float(mjm.geom_rbound[g1]), float(mjm.geom_rbound[g2]))
    q = seglib.SHALLOW_FRAME_Q * (seglib.BOUNDARY_REF32 if ref32 else 1.0)
    return abs(dist) <= q * EPS32 * L


def frame_seed(normal):
    """The seed axis mju_makeFrame takes for this normal: 'y' when -0.5 < n_y < 0.5 (n normalized), else 'z'."""
    n = np.asarray(normal, dtype=np.float64).ravel()[:3]
    nn = float(np.linalg.norm(n))
    y = n[1] / nn if nn > 0 else 0.0
    return "y" if -seglib.FRAME_SEED_Y < y < seglib.FRAME_SEED_Y else "z"


def make_frame(normal, seed=None):
    """mju_makeFrame (MuJoCo 4.1.0, tangents not given) on `normal`, in float64, as a (9,) array of rows; seed 'y' or
    'z' forces the seed axis (None: the one mju_makeFrame itself takes)."""
    x = np.asarray(normal, dtype=np.float64).ravel()[:3]
    x = x / np.linalg.norm(x)
    seed = seed or frame_seed(x)
    y = np.array([0.0, 1.0, 0.0]) if seed == "y" else np.array([0.0, 0.0, 1.0])
    tmp = np.cross(x, y)
    if float(tmp @ tmp) < 1e-30:            # mjMINVAL^2: the normal lies on the seed axis
        n2 = x[1] * x[1] + x[2] * x[2]
        if n2 >= 1e-30:
            z = np.array([0.0, x[2], -x[1]])
        else:
            z = np.array([-x[2], 0.0, x[0]])
            n2 = x[0] * x[0] + x[2] * x[2]
        z = z / np.sqrt(n2)
        y = np.cross(z, x)
    else:
        y = np.cross(tmp, x)
        y = y / np.linalg.norm(y)
        z = np.cross(x, y)
    return np.concatenate([x, y, z])


def seed_frame(want, got, level, ref32=False):
    """The tangent-seed rule (segments.FRAME_SEED_Y; float32 and kernel) for ONE contact both sides have.
    want: the reference's frame (C's; the NumPy reference's for kernel against reference), got: the engine's, each 9
    numbers (rows: normal, tangent 1, tangent 2).  Returns None (compare got with want as usual) or the frame to
    compare got with instead: mju_makeFrame of want's normal with got's seed, when the two normals take different
    seeds, want's own tangents are mju_makeFrame's (a collision function that sets its own tangents is not touched),
    and that frame is closer to got than want is.  The whole frame is compared against it, normal row included.
    float64: None."""
    if level not in seglib.BOUNDARY_LEVELS:
        return None
    w = np.asarray(want, dtype=np.float64).ravel()
    g = np.asarray(got, dtype=np.float64).ravel()
    if w.size != 9 or g.size != 9 or not (np.isfinite(w).all() and np.isfinite(g).all()):
        return None
    if not (np.linalg.norm(w[:3]) > 0 and np.linalg.norm(g[:3]) > 0):
        return None
    s_w, s_g = frame_seed(w[:3]), frame_seed(g[:3])
    if s_w == s_g:
        return None
    if np.abs(make_frame(w[:3], s_w) - w).max() > (1e-5 if ref32 else 1e-9):
        return None
    alt = make_frame(w[:3], s_g)
    return alt if np.abs(alt - g).max() < np.abs(w - g).max() else None


def boundary_reason(mjm, geom, dist, includemargin, pos, level, others=(), ref32=False):
    """The detection-boundary rule for ONE contact that one side has and the other lacks (float32 and kernel; at level
    'float64' only the float64 band, boundary_band64, which returns 'margin64').

    geom: its two geom ids;  dist: C's float64 distance for a contact only C has, the engine's own for a contact
    only the engine has;  includemargin, pos: that contact's;  others: positions of the OTHER contacts of the same
    geom pair on the same side (the multiCCD distinctness test needs them).  Returns 'margin' (dist within the band
    of includemargin), 'distinct' (libccd multiCCD path: within (1 + DISTINCT_BAND) x tol of another contact of the
    pair) or None (not excused: the contact sets differ)."""
    if level not in seglib.BOUNDARY_LEVELS and level != "float64":
        return None
    g1, g2 = int(geom[0]), int(geom[1])
    if g1 < 0 or g2 < 0 or g1 >= mjm.ngeom or g2 >= mjm.ngeom:
        return None
    dist, inc, pos = float(dist), float(includemargin), np.asarray(pos, dtype=np.float64)
    if not (np.isfinite(dist) and np.isfinite(inc) and np.isfinite(pos).all()):
        return None
    if level == "float64":
        return "margin64" if abs(dist - inc) <= boundary_band64(mjm, (g1, g2), pos) else None
    if abs(dist - inc) <= boundary_band(mjm, (g1, g2), inc, pos, ref32):
        return "margin"
    others = [np.asarray(o, dtype=np.float64) for o in others]
    if others and seglib.multiccd_path(mjm, mjref.geom_pair_types(mjm, g1, g2)):
        tol = seglib.DISTINCT_REL * min(float(mjm.geom_rbound[g1]), float(mjm.geom_rbound[g2]))
        band = min(seglib.DISTINCT_BAND * (seglib.BOUNDARY_REF32 if ref32 else 1.0), seglib.DISTINCT_CAP)
        r = min(float(np.linalg.norm(pos - o)) for o in others)
        if abs(r - tol) <= band * tol:
            return "distinct"
    return None


def boundary_align(mjm, want, got, level, ref32=False):
    """For engine tests that compare contacts themselves: ONE environment's contacts, C's (`want`, e.g.
    mjref.contacts(m, d)) against the engine's (`got`), both dicts with dist (n,), pos (n, 3), geom (n, 2) and
    includemargin (n,); only active contacts (dist < includemargin) count.  Contacts are paired per geom pair by
    position; a contact left over on either side must be excused by boundary_reason.

    Returns (pairs, excused, problems): pairs [(index in want, index in got)] to compare with the table's tolerances
    as usual; excused [('mujoco' | 'engine', index, 'margin' | 'distinct')]; problems [str] -- non-empty means the
    contact sets differ (fail).  float64 excuses only the float64 detection band ('margin64': |dist - includemargin| <=
    segments.BOUNDARY64_K x eps64 x L on a pair compared point by point); every other leftover is a problem."""
    def arrays(c):
        d = np.asarray(c["dist"], dtype=np.float64).ravel()
        n = len(d)
        return (d, np.asarray(c["pos"], dtype=np.float64).reshape(n, 3),
                np.asarray(c["geom"]).astype(np.int64).reshape(n, 2),
                np.asarray(c["includemargin"], dtype=np.float64).ravel())
    wd, wp, wg, wi = arrays(want)
    gd, gp, gg, gi = arrays(got)
    groups = {}
    for i in np.flatnonzero(wd < wi):
        groups.setdefault(tuple(wg[i]), ([], []))[0].append(int(i))
    for j in np.flatnonzero(gd < gi):
        groups.setdefault(tuple(gg[j]), ([], []))[1].append(int(j))
    pairs, excused, problems = [], [], []
    for gkey, (ia, jb) in groups.items():
        pr = _assign(wp[ia], gp[jb]) if ia and jb else []
        pairs += [(ia[a], jb[b]) for a, b in pr]
        for side, idx, used, d, p, inc in (("mujoco", ia, {a for a, _ in pr}, wd, wp, wi),
                                           ("engine", jb, {b for _, b in pr}, gd, gp, gi)):
            for k in range(len(idx)):
                if k in used:
                    continue
                i = idx[k]
                why = boundary_reason(mjm, gkey, d[i], inc[i], p[i], level,
                                      others=[p[x] for x in idx if x != i], ref32=ref32)
                if why:
                    excused.append((side, i, why))
                else:
                    problems.append(f"geom pair {gkey}: contact #{i} of {'MuJoCo' if side == 'mujoco' else 'the engine'} "
                                    f"(dist {d[i]:.6g}) has no counterpart and is not within the detection-boundary band")
    return pairs, excused, problems


def boundary_counts(mjm, want, got, level, *, capacity=None, ncon=None, overflow=None, kept=None, ref32=False):
    """The count rule for engine tests that check a contact count, a
    capacity cut or the overflow counter themselves.  ONE environment at a time (never one count for a batch).

    want: the reference's contacts (C's, mjref.contacts; the NumPy reference's raw records for kernel against
    reference, with ref32=True); got: the engine's RAW records -- every valid one, before any capacity cut -- both as
    boundary_align takes them.  The raw count is not compared as a number: the two sets are aligned (boundary_align),
    and the raw counts may differ by exactly the contacts that rule excused (float32 and kernel; float64 excuses
    nothing, so there the counts are equal).  The derived counts come from the engine's OWN raw set, exactly:
        ncon     = min(raw, capacity)         (raw when capacity is None)
        overflow = raw - ncon
    never from the reference's count.  kept: indices into got of the records the engine kept under the cut; they
    must be ncon valid records, and none may be shallower than a record it dropped, by the engine's own distances
    (equal distances: either may be kept).

    Returns (counts, problems): counts = dict(raw, ref, aligned, excused, ncon, overflow) -- the values an engine
    must report; problems [str], non-empty means fail."""
    pairs, excused, problems = boundary_align(mjm, want, got, level, ref32=ref32)
    problems = list(problems)
    gd = np.asarray(got["dist"], dtype=np.float64).ravel()
    gi = np.asarray(got["includemargin"], dtype=np.float64).ravel()
    wd = np.asarray(want["dist"], dtype=np.float64).ravel()
    wi = np.asarray(want["includemargin"], dtype=np.float64).ravel()
    raw, ref = int((gd < gi).sum()), int((wd < wi).sum())
    n_eng = sum(1 for side, _, _ in excused if side == "engine")
    n_ref = sum(1 for side, _, _ in excused if side == "mujoco")
    if not problems and raw - n_eng != ref - n_ref:      # cannot happen when the sets align; kept as a guard
        problems.append(f"the raw count {raw} and the reference's {ref} do not differ by the excused contacts (engine {n_eng}, reference {n_ref})")
    want_ncon = raw if capacity is None else min(raw, int(capacity))
    counts = dict(raw=raw, ref=ref, aligned=len(pairs), excused=list(excused), ncon=want_ncon,
                  overflow=raw - want_ncon)
    if ncon is not None and int(ncon) != want_ncon:
        problems.append(f"ncon {int(ncon)} should be {want_ncon} (the engine's own {raw} valid records"
                        + (f", capacity {int(capacity)}" if capacity is not None else "") + ")")
    if overflow is not None and int(overflow) != raw - want_ncon:
        problems.append(f"contact_overflow {int(overflow)} should be {raw - want_ncon} (the engine's own {raw} valid records minus the {want_ncon} kept)")
    if kept is not None:
        kept = [int(k) for k in np.asarray(kept).ravel() if int(k) >= 0]
        valid = set(np.flatnonzero(gd < gi).tolist())
        if len(kept) != want_ncon or len(set(kept)) != len(kept) or not set(kept) <= valid:
            problems.append(f"the kept records {kept} should be {want_ncon} distinct valid records")
        else:
            dropped = sorted(valid - set(kept))
            if dropped:
                worst, best = max(gd[kept]), min(gd[dropped])
                if worst > best:
                    problems.append(f"the shallowest kept record, dist {worst:.9g}, is shallower than a dropped one, {best:.9g}: the cut has to keep the deepest")
    return counts, problems


# The face patch rule, float32 and kernel only, the
# manifold pairs on MuJoCo's GJK / EPA path (segments.FACE_PATCH_PAIRS: a face clipped against a face by
# polygonClip, at most four points kept, MAXCONTACTS 4).  C clips one face against the other and, when the clipped
# polygon has more than four points, keeps the four hull4 picks.  Where an edge of one face lies on an edge of the
# other (faces that coincide: stacked identical blocks, dodecahedra), whether a vertex lies inside the
# clipping edge is decided by a distance of order eps x L, so an honest float32 run of C's own algorithm
# (gjk32) cuts the coincident edge at an arbitrary place, and hull4's greedy climb then keeps another
# four points of the same patch: on one measured pose a point 0.48 from every vertex, cand_pos 0.156 > 0.005.  Rule: a
# manifold pair's engine points are compared with the closest point of C's whole clipped patch (every point
# polygonClip kept, through the same witness and margin steps), not only of the four C reported; the deepest
# distance, the normals and the contact count are compared as before.  C's patch comes from the float64 replay with
# the contact cap lifted (gjk32.patch_contacts), used only when the same replay with the cap reproduces C's contacts
# of the pair bit for bit; otherwise the pair keeps C's own points.
def face_patch(mjm, d, g1, g2):
    """C's whole contact patch (k, 3) for geoms g1, g2 of this state (contact positions, as MuJoCo would report them
    with no cap on the number of contacts), or None when the pair is not under the face patch rule, C made fewer
    than four contacts for it (no hull4: C's contacts are the patch) or the float64 replay does not reproduce
    C's contacts bit for bit.  A test passes a float32 point when the distance from it to
    hull_project(point, face_patch(...)) is within contact_pos's tolerance (as a scaled error, see `scaled`)."""
    from tests.support.mujoco_reference import gjk32

    types = mjref.geom_pair_types(mjm, g1, g2)
    if types in seglib.HFIELD_TIE_PAIRS and seglib.gjk_path(mjm, types):
        return hfield_tie_patch(mjm, d, g1, g2)
    if not (types in seglib.FACE_PATCH_PAIRS or types[::-1] in seglib.FACE_PATCH_PAIRS) or not seglib.gjk_path(mjm, types):
        return None
    geom = np.asarray(d.contact.geom).reshape(-1, 2)
    idx = [i for i in range(len(geom)) if int(geom[i, 0]) == g1 and int(geom[i, 1]) == g2]
    t1, t2 = (int(mjm.geom_type[g]) for g in (g1, g2))
    cap = gjk32.max_contacts(t1, t2)
    if len(idx) < cap:
        return None
    margin = float(mjm.geom_margin[g1] + mjm.geom_margin[g2])
    A = gjk32.Ar(float)
    try:
        own = gjk32.pair_contacts(A, mjm, d, g1, g2, margin, {})
        want = [(d.contact.dist[i], d.contact.pos[i], d.contact.frame[i]) for i in idx]
        if [gjk32._key(c) for c in own] != [gjk32._key(c) for c in want]:
            return None
        whole = gjk32.patch_contacts(A, mjm, d, g1, g2, margin, {})
    except Exception:       # noqa: BLE001  -- a shape the replay cannot run: C's own four points, the stricter check
        return None
    return np.array([[float(x) for x in c[1]] for c in whole])


def _hull2(p):
    """Convex hull (counter-clockwise) of 2-D points, collinear points dropped (monotone chain)."""
    pts = sorted({(float(a), float(b)) for a, b in p})
    if len(pts) < 3:
        return pts

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return half(pts) + half(pts[::-1])


def _clip2(subject, clip):
    """Sutherland-Hodgman: the part of the convex polygon / segment / point `subject` inside the convex
    counter-clockwise polygon `clip` (at least three vertices)."""
    out = list(subject)
    for i in range(len(clip)):
        a, b = np.asarray(clip[i]), np.asarray(clip[(i + 1) % len(clip)])
        e = b - a

        def side(q, e=e, a=a):
            return e[0] * (q[1] - a[1]) - e[1] * (q[0] - a[0])

        inp, out = out, []
        for k in range(len(inp)):
            p, q = np.asarray(inp[k]), np.asarray(inp[(k + 1) % len(inp)])
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0) and len(inp) > 1:
                out.append(p + (q - p) * (sp / (sp - sq)))
        if not out:
            return []
    return out


def hfield_tie_patch(mjm, d, g1, g2):
    """C's tie set (k, 3) for heightfield g1 against box / mesh g2 of this state (the heightfield tie rule,
    segments.TIE_Q): per C contact (one per prism), the overlap -- across C's normal n -- of the prism's
    vertices within TIE_Q x eps32 x L of its deepest along n and the solid's within as much of its deepest along -n,
    placed at C's contact depth along n (the point EPA's witness pair averages to), together with C's own points.
    None when the float64 replay (gjk32.pair_contacts, per prism) does not reproduce C's contacts of the pair bit
    for bit or the pair has more than MAXCONPAIR candidates (filterPreContacts).  A test passes a float32
    point of the pair when its distance to hull_project(point, hfield_tie_patch(...)) is within contact_pos's
    tolerance (as a scaled error, see `scaled`); the deepest distance, the normals and the count are compared as
    before."""
    from tests.support.mujoco_reference import gjk32

    geom = np.asarray(d.contact.geom).reshape(-1, 2)
    idx = [i for i in range(len(geom)) if int(geom[i, 0]) == g1 and int(geom[i, 1]) == g2]
    if not idx:
        return None
    margin = float(mjm.geom_margin[g1] + mjm.geom_margin[g2])
    A = gjk32.Ar(float)
    tol, it = A.F(float(mjm.opt.ccd_tolerance)), int(mjm.opt.ccd_iterations)
    meshes, out, src = {}, [], []
    try:
        for pr, size in gjk32.hfield_prisms(A, mjm, d, g1, g2, margin, meshes):
            o1 = gjk32.Obj(A, gjk32.HFIELD, d.geom_xpos[g1], d.geom_xmat[g1], [0, 0, 0], margin, prism=pr)
            o1.size = size
            o2 = gjk32.geom_obj(A, mjm, d, g2, margin, meshes)
            cs = gjk32.sub_convex(A, o1, o2, A.F(margin), tol, it)
            out += cs
            src += [pr] * len(cs)
    except Exception:       # noqa: BLE001  -- a shape the replay cannot run: C's own points, the stricter check
        return None
    want = [(d.contact.dist[i], d.contact.pos[i], d.contact.frame[i]) for i in idx]
    if len(out) > gjk32.MAXCONPAIR or [gjk32._key(c) for c in out] != [gjk32._key(c) for c in want]:
        return None
    X1, R1 = np.asarray(d.geom_xpos[g1], dtype=np.float64), np.asarray(d.geom_xmat[g1], dtype=np.float64).reshape(3, 3)
    X2, R2 = np.asarray(d.geom_xpos[g2], dtype=np.float64), np.asarray(d.geom_xmat[g2], dtype=np.float64).reshape(3, 3)
    if int(mjm.geom_type[g2]) == gjk32.BOX:
        loc = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=np.float64) * mjm.geom_size[g2]
    else:
        did = int(mjm.geom_dataid[g2])
        va, nv = int(mjm.mesh_vertadr[did]), int(mjm.mesh_vertnum[did])
        loc = mjm.mesh_vert[va:va + nv].astype(np.float64)
    v2 = loc @ R2.T + X2
    cpos = np.array([[float(x) for x in d.contact.pos[i]] for i in idx])
    L = float(np.abs(cpos).max()) + 2 * float(max(mjm.geom_rbound[g1], mjm.geom_rbound[g2]))
    band = seglib.TIE_Q * EPS32 * L
    pts = [cpos]
    for (_dist, pos, frame), pr in zip(want, src, strict=True):
        n = np.asarray(frame[:3], dtype=np.float64)
        v1 = np.asarray([float(x) for x in pr], dtype=np.float64).reshape(6, 3) @ R1.T + X1
        f1 = v1[n @ v1.T >= (n @ v1.T).max() - band]
        f2 = v2[n @ v2.T <= (n @ v2.T).min() + band]
        t1 = np.cross(n, (1.0, 0, 0) if abs(n[0]) < 0.9 else (0, 1.0, 0))
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        h1, h2 = _hull2(f1 @ np.c_[t1, t2]), _hull2(f2 @ np.c_[t1, t2])
        if len(h1) >= 3:
            poly = _clip2(h2, h1)
        elif len(h2) >= 3:
            poly = _clip2(h1, h2)
        else:
            poly = []
        h = float(n @ np.asarray(pos, dtype=np.float64))
        if poly:
            pts.append(np.array([u * t1 + v * t2 + h * n for u, v in poly]))
    return _hull_vertices(np.concatenate(pts))


def _hull_vertices(pts):
    """The vertices of the convex hull of pts (hull_project enumerates every simplex: keep it to the hull's corners);
    a planar set through _hull2 in its plane, else scipy's ConvexHull; pts unchanged when that fails."""
    pts = np.unique(np.asarray(pts, dtype=np.float64), axis=0)
    if len(pts) <= 4:
        return pts
    c = pts.mean(axis=0)
    _, sv, vt = np.linalg.svd(pts - c)
    if sv[2] <= 1e-9 * max(sv[0], 1e-300):
        uv = (pts - c) @ vt[:2].T
        h = _hull2(uv) if np.linalg.matrix_rank(uv, tol=1e-12 * max(sv[0], 1e-300)) == 2 else None
        if h:
            keep = [int(np.argmin(np.linalg.norm(uv - np.asarray(q), axis=1))) for q in h]
            return pts[sorted(set(keep))]
        return pts
    try:
        from scipy.spatial import ConvexHull
        return pts[ConvexHull(pts).vertices]
    except Exception:       # noqa: BLE001
        return pts


def face_patches(mjm, d):
    """{(g1, g2): face_patch} for every geom pair of MuJoCo's contacts in this state that has one."""
    out = {}
    for g in {tuple(int(x) for x in g) for g in np.asarray(d.contact.geom).reshape(-1, 2)}:
        p = face_patch(mjm, d, *g)
        if p is not None:
            out[g] = p
    return out


# The float32 replay as a second reference (segments.REPLAY_LEVELS).  Where a branch of C's collision code turns on
# a comparison of nearly equal numbers -- which
# coplanar vertex EPA's support returns and so which multicontact branch runs (one point instead of four on a
# dodecahedron face split into two polygons; box-face against mesh-face, normals 0.28 rad apart), which of two
# mirror witnesses EPA ends on (z +0.00407 against C's -0.00407 on a tilted, nearly symmetric pair), a
# cancellation in mjc_fixNormal -- an honest float32 run of C's own algorithm on the same rounded input
# lands elsewhere than C, and that run is available here: gjk32 / boundary32 in float32, equal to C bit for bit in
# float64.  So the engine's contacts of one geom pair in one environment pass when they match C by the class rules
# OR match that replay, as a whole, by the same rules.


class _XState:
    """What the replays read of an MjData: geom_xpos, geom_xmat (and, for the checks, contact)."""

    def __init__(self, geom_xpos, geom_xmat):
        self.geom_xpos = np.asarray(geom_xpos, dtype=np.float64).reshape(-1, 3)
        self.geom_xmat = np.asarray(geom_xmat, dtype=np.float64).reshape(-1, 9)


def _replay_pair(mjm, d, g1, g2, margin, F, raw=None):
    """[(dist, pos(3), frame(9))] of C's collision function for g1, g2 replayed with float type F, or None when
    there is no replay for this pair's path.  raw: a list for the libccd path's MPR normals before mjc_fixNormal."""
    from tests.support.mujoco_reference import boundary32
    from tests.support.mujoco_reference import gjk32

    types = mjref.geom_pair_types(mjm, g1, g2)
    path = seglib.collision_path(mjm, types)
    if path == "gjk":
        cons = gjk32.pair_contacts(gjk32.Ar(F), mjm, d, g1, g2, margin, {})
        return [(float(c[0]), [float(x) for x in c[1]], [float(x) for x in c[2]]) for c in cons]
    if path == "mpr" and not ({"mesh", "hfield", "plane"} & set(types)):
        cons = boundary32.libccd_contacts(boundary32.Ar(F), mjm, d, g1, g2, margin, raw)
        A = gjk32.Ar(F)
        return [(float(c[0]), [float(x) for x in c[1]], [float(x) for x in gjk32.make_frame(A, [F(x) for x in c[2]])])
                for c in cons]
    return None


def replay32_contacts(mjm, d, g1, g2):
    """The float32 replay's contacts of geoms g1, g2 in this state, in mjref.contacts' format (dist, pos, frame,
    geom, includemargin, active and the parameter fields), or None when there is no replay for the pair's path or
    the float64 replay does not reproduce C's contacts of the pair (d.contact) bit for bit.  The inputs are the
    state's geom_xpos / geom_xmat, rounded to float32 by the replay (as an engine's float32 input).  A test whose
    comparison with C fails for a pair may run the same comparison (same functions, same
    tolerances) against this instead; passing either passes, mixing fields of the two does not."""
    g1, g2 = int(g1), int(g2)
    geom = np.asarray(d.contact.geom).reshape(-1, 2)
    idx = [i for i in range(len(geom)) if int(geom[i, 0]) == g1 and int(geom[i, 1]) == g2]
    gap = float(mjm.geom_gap[g1] + mjm.geom_gap[g2])
    if idx:
        inc = float(d.contact.includemargin[idx[0]])
        margin = inc + gap
    else:
        margin = float(mjm.geom_margin[g1] + mjm.geom_margin[g2])
        inc = margin - gap
    try:
        own = _replay_pair(mjm, d, g1, g2, margin, float)
        if own is None:
            return None
        want = [(float(d.contact.dist[i]), [float(x) for x in d.contact.pos[i]], [float(x) for x in d.contact.frame[i]])
                for i in idx]
        if own != want:
            return None
        raw = []
        cons = _replay_pair(mjm, d, g1, g2, margin, np.float32, raw)
    except Exception:       # noqa: BLE001  -- a shape the replay cannot run (libccd's touching cases, ...)
        return None
    n = len(cons)
    out = {"dist": np.array([c[0] for c in cons], dtype=np.float64).reshape(n),
           "pos": np.array([c[1] for c in cons], dtype=np.float64).reshape(n, 3),
           "frame": np.array([c[2] for c in cons], dtype=np.float64).reshape(n, 9),
           "geom": np.tile(np.array([g1, g2], dtype=np.int64), (n, 1)),
           "includemargin": np.full(n, inc)}
    out["active"] = out["dist"] < out["includemargin"]
    for f in ("friction", "solref", "solreffriction", "solimp", "dim", "efc_address"):
        src = getattr(d.contact, f, None)
        if src is not None and idx:
            row = np.asarray(src)[idx[0]]
            out[f] = np.repeat(np.asarray(row)[None], n, axis=0).reshape((n,) + np.shape(row))
        elif f == "dim":
            out[f] = np.full(n, int(max(mjm.geom_condim[g1], mjm.geom_condim[g2])), dtype=np.int64)
        elif f == "efc_address":
            out[f] = np.full(n, -1, dtype=np.int64)
        else:
            width = {"friction": 5, "solref": 2, "solreffriction": 2, "solimp": 5}[f]
            out[f] = np.zeros((n, width))
    out["fix_r"] = np.full(n, np.nan)
    # the radial-normal rule (radial_frame) against the replay: its own MPR normals, the same geoms
    out["fix_raw"], out["fix_pose"] = np.full((n, 3), np.nan), np.full((n, 24), np.nan)
    types = mjref.geom_pair_types(mjm, g1, g2)
    if len(raw) == n and set(types) & set(_RADIAL) and not set(types) & {"mesh", "hfield", "plane"}:
        pose = np.concatenate([np.ravel(d.geom_xpos[g1]), np.ravel(d.geom_xmat[g1]), np.ravel(d.geom_xpos[g2]),
                               np.ravel(d.geom_xmat[g2])]).astype(np.float64)
        out["fix_raw"][:] = np.array([[float(x) for x in v] for v in raw], dtype=np.float64).reshape(n, 3)
        out["fix_pose"][:] = pose
    return out


def replay32_source(mjm, geom_xpos, geom_xmat, contact):
    """A per-environment callable (g1, g2) -> replay32_contacts, from a snapshot's geom poses and C's contacts
    (mjref.contacts dict); memoised."""
    d = _XState(geom_xpos, geom_xmat)

    class _C:
        pass
    d.contact = _C()
    for f in ("dist", "pos", "frame", "geom", "includemargin", "friction", "solref", "solreffriction", "solimp", "dim",
              "efc_address"):
        if f in contact:
            setattr(d.contact, f, np.asarray(contact[f]))
    memo = {}

    def get(g1, g2):
        k = (int(g1), int(g2))
        if k not in memo:
            memo[k] = replay32_contacts(mjm, d, *k)
        return memo[k]
    # C's fixnormal_inputs for this state (match_contacts adds them to C's contacts when they are missing)
    get.fixnormal = lambda: fixnormal_inputs(mjm, d)
    # C's face_patches for this state (match_contacts uses them when it is given no patches)
    get.patches = lambda: face_patches(mjm, d)
    return get


def fixnormal_residuals(mjm, d):
    """Per C contact of this state: the residual r = |n1 - n2| mjc_fixNormal normalised (libccd path, both geoms'
    normals rebuilt), from boundary32's libccd replay -- or NaN (another path, one normal only, or the float64
    replay not equal to C for that pair).  See cancel_frame."""
    from tests.support.mujoco_reference import boundary32
    from tests.support.mujoco_reference import gjk32

    n = int(d.ncon) if hasattr(d, "ncon") else len(np.asarray(d.contact.dist))
    out = np.full(n, np.nan)
    if n == 0:
        return out
    geom = np.asarray(d.contact.geom).reshape(-1, 2)
    curved = {"sphere", "capsule", "ellipsoid", "cylinder"}
    for g1, g2 in {(int(a), int(b)) for a, b in geom}:
        types = mjref.geom_pair_types(mjm, g1, g2)
        if seglib.collision_path(mjm, types) != "mpr" or not set(types) <= curved:
            continue
        idx = [i for i in range(n) if int(geom[i, 0]) == g1 and int(geom[i, 1]) == g2]
        margin = float(d.contact.includemargin[idx[0]]) + float(mjm.geom_gap[g1] + mjm.geom_gap[g2])
        A = boundary32.Ar(float)
        try:
            cons = boundary32.libccd_contacts(A, mjm, d, g1, g2, margin)
            mine = [(float(c[0]), [float(x) for x in c[1]], [float(x) for x in gjk32.make_frame(gjk32.Ar(float), c[2])])
                    for c in cons]
            want = [(float(d.contact.dist[i]), [float(x) for x in d.contact.pos[i]],
                     [float(x) for x in d.contact.frame[i]]) for i in idx]
            if mine != want:
                continue
            ts = [int(mjm.geom_type[g]) for g in (g1, g2)]
            geoms = [(ts[k], [float(x) for x in d.geom_xpos[g]], [float(x) for x in d.geom_xmat[g]],
                      [float(x) for x in mjm.geom_size[g]]) for k, g in enumerate((g1, g2))]
            o1 = boundary32.Geom(A, ts[0], d.geom_xpos[g1], d.geom_xmat[g1], mjm.geom_size[g1], margin)
            o2 = boundary32.Geom(A, ts[1], d.geom_xpos[g2], d.geom_xmat[g2], mjm.geom_size[g2], margin)
            first = boundary32._penetration(A, o1, o2, margin, float(mjm.opt.ccd_tolerance), int(mjm.opt.ccd_iterations))
        except Exception:   # noqa: BLE001
            continue
        if not first:
            continue
        # the first contact's residual; multiCCD's extra contacts (capsule / cylinder pairs) are rebuilt from
        # rotated geoms and keep NaN (their frames are compared)
        parts, done = boundary32.fix_normal_parts(A, first[0][1], first[0][2], geoms)
        if done[0] and done[1]:
            out[idx[0]] = float(np.linalg.norm(np.subtract(parts[0], parts[1])))
    return out


_RADIAL = ("sphere", "capsule", "cylinder")    # geoms whose fixNormal normal is a point-to-centre / -segment / -axis vector


def _pose_rho(types, sizes, pose, pos):
    """rho of ONE libccd contact: the length of the vector mjc_fixNormal normalises into a sphere's, a capsule's or a
    cylinder's own normal at the contact point pos -- sphere: the point minus its centre; capsule: the point minus its
    nearest point on the segment; cylinder, side branch (|z| <= 0.95 half-height and the cap no nearer than a quarter
    of the side): the point's distance from the axis -- the smaller of the two when both geoms are such; NaN when
    neither geom's normal is rebuilt that way.
    types (2 names), sizes (2 x 3), pose (24: xpos, xmat of geom 1, then of geom 2)."""
    pos = np.asarray(pos, dtype=np.float64).ravel()[:3]
    pose = np.asarray(pose, dtype=np.float64).ravel()
    best = np.inf
    for k, t in enumerate(types):
        if t not in _RADIAL:
            continue
        R = pose[12 * k + 3:12 * k + 12].reshape(3, 3)
        p = R.T @ (pos - pose[12 * k:12 * k + 3])
        if t == "sphere":
            best = min(best, float(np.linalg.norm(p)))
            continue
        rad, hh = float(np.hypot(p[0], p[1])), float(sizes[k][1])
        if t == "capsule":
            z = p[2] + hh if p[2] < -hh else (p[2] - hh if p[2] > hh else 0.0)
            best = min(best, float(np.hypot(rad, z)))
        elif abs(p[2]) <= 0.95 * hh and abs(hh - abs(p[2])) >= 0.25 * abs(float(sizes[k][0]) - rad):
            best = min(best, rad)
    return best if np.isfinite(best) else np.nan


def fixnormal_inputs(mjm, d):
    """What the radial-normal rule (segments.RADIAL_Q; radial_frame) needs of C's contacts, per C contact of this
    state: {"fix_raw": (n, 3) the MPR normal before mjc_fixNormal, "fix_pose": (n, 24) the two geoms' xpos and xmat
    (contact's geom order)}, from boundary32's libccd replay -- NaN rows where the rule does not apply (not the
    libccd path, no sphere, capsule or cylinder in the pair, a mesh / plane / heightfield, or the float64 replay not equal
    to C's contacts of the pair bit for bit).  runner.snapshot puts them into C's contacts; in a test:
    ref = mjref.contacts(m, d); ref.update(metrics.fixnormal_inputs(m, d))."""
    from tests.support.mujoco_reference import boundary32
    from tests.support.mujoco_reference import gjk32

    geom = np.asarray(d.contact.geom).reshape(-1, 2)
    n = int(d.ncon) if hasattr(d, "ncon") else len(geom)
    raw_out, pose_out = np.full((n, 3), np.nan), np.full((n, 24), np.nan)
    for g1, g2 in {(int(a), int(b)) for a, b in geom[:n]}:
        types = mjref.geom_pair_types(mjm, g1, g2)
        if seglib.collision_path(mjm, types) != "mpr" or not set(types) & set(_RADIAL) \
                or set(types) & {"mesh", "hfield", "plane"}:
            continue
        idx = [i for i in range(n) if int(geom[i, 0]) == g1 and int(geom[i, 1]) == g2]
        margin = float(d.contact.includemargin[idx[0]]) + float(mjm.geom_gap[g1] + mjm.geom_gap[g2])
        raw = []
        try:
            cons = boundary32.libccd_contacts(boundary32.Ar(float), mjm, d, g1, g2, margin, raw)
        except Exception:   # noqa: BLE001  -- a shape the replay cannot run
            continue
        mine = [(float(c[0]), [float(x) for x in c[1]], [float(x) for x in gjk32.make_frame(gjk32.Ar(float), c[2])])
                for c in cons]
        want = [(float(d.contact.dist[i]), [float(x) for x in d.contact.pos[i]], [float(x) for x in d.contact.frame[i]])
                for i in idx]
        if mine != want or len(raw) != len(idx):
            continue
        pose = np.concatenate([np.ravel(d.geom_xpos[g1]), np.ravel(d.geom_xmat[g1]), np.ravel(d.geom_xpos[g2]),
                               np.ravel(d.geom_xmat[g2])]).astype(np.float64)
        for k, i in enumerate(idx):
            raw_out[i] = [float(x) for x in raw[k]]
            pose_out[i] = pose
    return {"fix_raw": raw_out, "fix_pose": pose_out}


def fixnormal_frame(mjm, geom, raw, pose, pos):
    """C's mjc_fixNormal (float64, boundary32's replay: equal to C) at the point pos, from the reference's MPR
    normal raw and the two geoms' pose (fixnormal_inputs' rows): (frame (9,) by mju_makeFrame, r = |n1 - n2| or
    NaN when fixNormal did not combine two normals, rho = the radial offset at pos, _pose_rho)."""
    from tests.support.mujoco_reference import boundary32

    A = boundary32.Ar(float)
    g1, g2 = int(geom[0]), int(geom[1])
    pose = [float(x) for x in np.asarray(pose, dtype=np.float64).ravel()]
    pos = [float(x) for x in np.asarray(pos, dtype=np.float64).ravel()[:3]]
    geoms = [(int(mjm.geom_type[g]), pose[12 * k:12 * k + 3], pose[12 * k + 3:12 * k + 12],
              [float(x) for x in mjm.geom_size[g]]) for k, g in enumerate((g1, g2))]
    raw = [float(x) for x in np.asarray(raw, dtype=np.float64).ravel()[:3]]
    parts, done = boundary32.fix_normal_parts(A, pos, raw, geoms)
    normal = boundary32._fix_normal(A, pos, raw, geoms)
    r = float(np.linalg.norm(np.subtract(parts[0], parts[1]))) if done[0] and done[1] else np.nan
    rho = _pose_rho(mjref.geom_pair_types(mjm, g1, g2), (mjm.geom_size[g1], mjm.geom_size[g2]), pose, pos)
    return make_frame(normal), r, rho


def _circle_frame(mjm, geom, raw, pose, pos, got, thr):
    """radial_frame's case rho <= thr at the engine's point: the one sphere / capsule / cylinder whose own normal
    there is the direction of a vector no longer than thr may point anywhere that vector can: across the axis for a
    cylinder's side branch or a capsule's point beside its segment (a circle), anywhere for a sphere's centre or a
    capsule's point past its segment end (a sphere).  Returns the frame (mju_makeFrame) of the fixNormal normal over
    that set, the other geom's normal as C's fixNormal at the point, nearest to the engine's normal; None when two
    geoms are such (not compared)."""
    from tests.support.mujoco_reference import boundary32

    A = boundary32.Ar(float)
    g1, g2 = int(geom[0]), int(geom[1])
    pose = [float(x) for x in pose]
    geoms = [(int(mjm.geom_type[gg]), pose[12 * k:12 * k + 3], pose[12 * k + 3:12 * k + 12],
              [float(x) for x in mjm.geom_size[gg]]) for k, gg in enumerate((g1, g2))]
    parts, done = boundary32.fix_normal_parts(A, [float(x) for x in pos], [float(x) for x in raw], geoms)
    types = mjref.geom_pair_types(mjm, g1, g2)
    deg = []
    for k in (0, 1):
        if not done[k] or types[k] not in _RADIAL:
            continue
        R = np.asarray(geoms[k][2]).reshape(3, 3)
        p1 = R.T @ (np.asarray(pos, dtype=np.float64) - np.asarray(geoms[k][1]))
        if types[k] == "sphere":
            if float(np.linalg.norm(p1)) <= thr:
                deg.append((k, R, "sphere"))
            continue
        hh = float(geoms[k][3][1])
        if types[k] == "capsule" and abs(p1[2]) > hh:
            if float(np.linalg.norm([p1[0], p1[1], abs(p1[2]) - hh])) <= thr:
                deg.append((k, R, "sphere"))
            continue
        if float(np.hypot(p1[0], p1[1])) <= thr:
            deg.append((k, R, "circle"))
    if len(deg) != 1:
        return None
    k, R, kind = deg[0]
    n_got = np.asarray(got, dtype=np.float64)[:3]
    n_got = n_got / max(float(np.linalg.norm(n_got)), 1e-300)
    if kind == "sphere":
        # n = normalize(u - n2) (k = 0) or normalize(n1 - u) (k = 1) over every unit u: exactly the normals with
        # n . n2 < 0 (k = 0), n . n1 > 0 (k = 1); with one geom's normal only, every normal
        if not (done[0] and done[1]):
            return make_frame(n_got)
        o = np.asarray(parts[1 - k], dtype=np.float64)
        sgn = -1.0 if k == 0 else 1.0
        if sgn * float(n_got @ o) > 0:
            return make_frame(n_got)
        v = n_got - float(n_got @ o) * o            # the nearest of the set: its rim
        nv = float(np.linalg.norm(v))
        return make_frame(v / nv) if nv > 0 else make_frame(sgn * o)

    def normals(theta):
        u = (R[:, 0][None] * np.cos(theta)[:, None] + R[:, 1][None] * np.sin(theta)[:, None])
        if done[0] and done[1]:
            v = u - np.asarray(parts[1]) if k == 0 else np.asarray(parts[0]) - u
        else:
            v = u if k == 0 else -u
        nv = np.linalg.norm(v, axis=1)
        return v / np.where(nv > 0, nv, 1.0)[:, None]
    th = np.linspace(-np.pi, np.pi, 3601)
    for width in (2 * np.pi / 3600, 2 * np.pi / 3600 / 100):
        best = th[int(np.argmin(np.linalg.norm(normals(th) - n_got[None], axis=1)))]
        th = np.linspace(best - width, best + width, 201)
    best = th[int(np.argmin(np.linalg.norm(normals(th) - n_got[None], axis=1)))]
    return make_frame(normals(np.array([best]))[0])


def radial_frame(mjm, geom, raw, pose, want, got, pos, level, ref32=False):
    """The radial-normal rule (segments.RADIAL_Q; float32 and kernel; libccd path, a sphere, capsule or cylinder in
    the pair) for ONE contact both sides have.  raw, pose: the reference's fixnormal_inputs row (NaN: rule off);
    want: the reference's frame; got, pos: the engine's frame and position.  mjc_fixNormal rebuilds the normal from
    the geoms' own normals AT THE CONTACT POINT, and on a deep near-coaxial contact MPR's point is ill-conditioned
    (C itself, input moved 3e-8 relative, turns its normal by 90 degrees): the normal is compared as C's own
    fixNormal at the engine's own point (pos is compared with C's as usual).  Returns None (compare got with want,
    tangent-seed rule as usual), "skip" (contact_frame not compared: the two normals cancel at the engine's point,
    r <= FIXNORMAL_Q x eps32, or the rho case below has no circle), or the (9,) frame to compare got with instead of
    want, when it is closer to got than want is (whole frame, never mixed with want's rows): fixNormal at the
    engine's point by mju_makeFrame (tangent-seed rule applied); where the cylinder's / capsule's own normal there
    comes from a vector rho <= RADIAL_Q x eps32 x L, that geom's normal may point anywhere across its axis, and a
    sphere's (its centre) or a capsule's past its segment end anywhere at all (_circle_frame: the nearest
    such frame; with the other geom's normal n2 the latter is every normal with n . n2 < 0).  Thresholds x
    BOUNDARY_REF32 for kernel against the NumPy reference.  float64: None."""
    if level not in seglib.BOUNDARY_LEVELS or raw is None or pose is None:
        return None
    raw, pose = np.asarray(raw, dtype=np.float64).ravel(), np.asarray(pose, dtype=np.float64).ravel()
    g = np.asarray(got, dtype=np.float64).ravel()
    w = np.asarray(want, dtype=np.float64).ravel()
    p = np.asarray(pos, dtype=np.float64).ravel()
    if raw.size != 3 or pose.size != 24 or not (np.isfinite(raw).all() and np.isfinite(pose).all()) \
            or g.size != 9 or w.size != 9 or not (np.isfinite(g).all() and np.isfinite(p).all()):
        return None
    try:
        alt, r, rho = fixnormal_frame(mjm, geom, raw, pose, p)
    except (ZeroDivisionError, ValueError, FloatingPointError):
        return None
    q = seglib.BOUNDARY_REF32 if ref32 else 1.0
    L = float(np.abs(p).max()) + 2.0 * max(float(mjm.geom_rbound[int(geom[0])]), float(mjm.geom_rbound[int(geom[1])]))
    if np.isfinite(r) and r <= seglib.FIXNORMAL_Q * EPS32 * q:
        return "skip"
    if np.isfinite(rho) and rho <= seglib.RADIAL_Q * EPS32 * L * q:
        circ = _circle_frame(mjm, geom, raw, pose, p, g, seglib.RADIAL_Q * EPS32 * L * q)
        if circ is None:
            return "skip"
        alt = circ
    if not np.isfinite(alt).all():
        return None
    s = seed_frame(alt, g, level, ref32)
    alt = alt if s is None else s
    base = seed_frame(w, g, level, ref32)
    base = w if base is None else base
    return alt if np.abs(alt - g).max() < np.abs(base - g).max() else None


def cancel_frame(r, level, ref32=False):
    """The normal-cancellation frame rule (segments.FIXNORMAL_Q): True when a contact's contact_frame is not
    compared because C's mjc_fixNormal residual r (fixnormal_residuals) is at most FIXNORMAL_Q x eps32 (x
    BOUNDARY_REF32 for kernel against the NumPy reference).  float32 and kernel only; dist and pos are compared as
    usual."""
    if level not in seglib.BOUNDARY_LEVELS or r is None or not np.isfinite(r):
        return False
    return float(r) <= seglib.FIXNORMAL_Q * EPS32 * (seglib.BOUNDARY_REF32 if ref32 else 1.0)


def match_contacts(mjm, exp, got, key, tols, level, dtype, family="all", params=False, pointwise=False, ref32=False,
                   patches=None, replay=None):
    """Match the engine's contacts with MuJoCo's as sets (_match_contacts), plus the float32 replay as a second
    reference (replay32_contacts): replay is per environment a
    callable (g1, g2) -> replay32_contacts(...) or None (replay32_source builds one from a snapshot).  Only at
    segments.REPLAY_LEVELS, only when the comparison with C fails: then every geom pair of every environment that
    does not match C on its own is compared, on its own, with the replay; where that passes, the replay's contacts
    replace C's for that pair (whole records; the pair's face patch is dropped) and the batch is compared again.
    The substituted pairs are listed in the contact_set line and in ContactMatch.replay.  C's contacts without
    fixnormal_inputs' fields get them from the replay's state (the radial-normal rule, radial_frame)."""
    if replay is not None and level in seglib.REPLAY_LEVELS and len(replay) == len(exp):
        exp = [dict(c) | replay[e].fixnormal() if replay[e] is not None and "fix_raw" not in c
               and hasattr(replay[e], "fixnormal") else c for e, c in enumerate(exp)]
    if patches is None and replay is not None and level in seglib.REPLAY_LEVELS and len(replay) == len(exp):
        patches = [replay[e].patches() if replay[e] is not None and hasattr(replay[e], "patches") else None
                   for e in range(len(exp))]
    cm = _match_contacts(mjm, exp, got, key, tols, level, dtype, family, params, pointwise, ref32, patches)
    if replay is None or level not in seglib.REPLAY_LEVELS or all(r.ok for r in cm.results):
        return cm
    nenv = len(exp)
    arr, missing = _contact_arrays(got, ("dist", "pos", "frame", "geom", "includemargin"))
    if missing or np.asarray(arr["dist"]).ndim != 2 or np.asarray(arr["dist"]).shape[0] != nenv:
        return cm
    nslot = arr["dist"].shape[1]
    try:
        g_geom = arr["geom"].reshape(nenv, nslot, 2).astype(np.int64)
    except ValueError:
        return cm
    g_dist, g_inc = arr["dist"].astype(np.float64), arr["includemargin"].astype(np.float64)
    exp2, patches2, used = list(exp), list(patches) if patches is not None else None, []

    def env_got(e, keep):
        sub = {}
        for f, v in got.items():
            a = np.asarray(v) if v is not None else None
            sub[f] = a[e:e + 1].copy() if a is not None and a.ndim >= 1 and a.shape[0] == nenv else v
        dd = sub["contact_dist"].reshape(1, nslot)
        dd[0, ~keep] = (g_inc[e, ~keep] + 1.0).astype(dd.dtype)
        sub["contact_dist"] = dd.reshape(np.asarray(got["contact_dist"])[e:e + 1].shape)
        return sub

    def take(c, idx):
        return {f: np.asarray(v)[idx] for f, v in c.items()}

    for e in range(nenv):
        if replay[e] is None:
            continue
        c = exp[e]
        cg = np.asarray(c["geom"]).reshape(-1, 2)
        keys = {tuple(int(x) for x in g) for g in cg}
        keys |= {tuple(int(x) for x in g_geom[e, s]) for s in range(nslot) if g_dist[e, s] < g_inc[e, s]}
        for gkey in sorted(keys):
            if min(gkey) < 0 or max(gkey) >= mjm.ngeom:
                continue
            ia = [i for i in range(len(cg)) if tuple(int(x) for x in cg[i]) == gkey]
            keep = np.array([tuple(int(x) for x in g_geom[e, s]) == gkey for s in range(nslot)])
            sub = env_got(e, keep)
            pt = None
            if patches is not None and patches[e] and gkey in patches[e]:
                pt = [{gkey: patches[e][gkey]}]
            own = _match_contacts(mjm, [take(c, ia)], sub, key, tols, level, dtype, family, params, pointwise, ref32, pt)
            if all(r.ok for r in own.results):
                continue
            alt = replay[e](*gkey)
            if alt is None or not set(c) <= set(alt) | {"fix_r", "fix_raw", "fix_pose"}:
                continue
            alt = {f: alt[f] for f in c if f in alt} | ({"fix_r": alt["fix_r"]} if "fix_r" in c else {})
            other = _match_contacts(mjm, [alt], sub, key, tols, level, dtype, family, params, pointwise, ref32, None)
            if not all(r.ok for r in other.results):
                continue
            base = take(exp2[e], [i for i in range(len(np.asarray(exp2[e]["dist"])))
                                  if tuple(int(x) for x in np.asarray(exp2[e]["geom"]).reshape(-1, 2)[i]) != gkey])
            exp2[e] = {f: np.concatenate([np.asarray(base[f]), np.asarray(alt[f]).astype(np.asarray(base[f]).dtype)
                                          if np.asarray(base[f]).size else np.asarray(alt[f])])
                       for f in base}
            if patches2 is not None and patches2[e] and gkey in patches2[e]:
                patches2[e] = {k: v for k, v in patches2[e].items() if k != gkey}
            used.append((e, gkey))
    if not used:
        return cm
    cm2 = _match_contacts(mjm, exp2, got, key, tols, level, dtype, family, params, pointwise, ref32, patches2)
    cm2.replay = used
    note = ("; float32 replay in place of C (C's algorithm run in float32 on the same rounded input takes another branch): " + ", ".join(
        f"env {e} geom pair {g}" for e, g in used[:4]) + (f" ... {len(used)} in all" if len(used) > 4 else ""))
    for r in cm2.results:
        if r.field == "contact_set":
            r.msg = (r.msg or "") + note
    return cm2


def _match_contacts(mjm, exp, got, key, tols, level, dtype, family="all", params=False, pointwise=False, ref32=False,
                    patches=None):
    """Compare the engine's contact slots with MuJoCo's contact lists as sets.

    exp: list (per environment) of mjref.contacts() dicts.   got: the engine's get_data dict.
    pointwise: every pair 1:1 (no manifold comparison) -- a kernel against its NumPy reference.  ref32: the reference
    is itself float32 (the NumPy reference), which widens the detection-boundary band (boundary_band).  patches: per
    environment face_patches() of MuJoCo's state, or None; float32 and kernel compare a manifold pair's points against
    C's whole patch when it has one (the face patch rule, face_patch)."""
    nenv = len(exp)
    cm = ContactMatch(nenv)
    need = ("dist", "pos", "frame", "geom", "includemargin") + ((("dim",) + CONTACT_PARAM_FIELDS[1:]) if params else ())
    arr, missing = _contact_arrays(got, need)
    if missing:
        cm.results.append(FieldResult("contact_set", False, kind="structure",
                                      msg="get_data lacks fields: " + ", ".join(missing)))
        return cm
    for f in ("dist", "pos", "frame", "includemargin") + (CONTACT_PARAM_FIELDS[1:] if params else ()):
        if arr[f].dtype != np.dtype(dtype):
            cm.results.append(FieldResult("contact_" + f, False, kind="structure",
                                          msg=f"wrong dtype: this run is {np.dtype(dtype).name}, the field is {arr[f].dtype.name}"))
            return cm
    if arr["dist"].ndim != 2 or arr["dist"].shape[0] != nenv:
        cm.results.append(FieldResult("contact_set", False, kind="structure",
                                      msg=f"contact_dist should have shape (nenv={nenv}, slots), got {arr['dist'].shape}"))
        return cm
    nslot = arr["dist"].shape[1]
    try:
        pos = arr["pos"].reshape(nenv, nslot, 3).astype(np.float64)
        frame = arr["frame"].reshape(nenv, nslot, 9).astype(np.float64)
        geom = arr["geom"].reshape(nenv, nslot, 2).astype(np.int64)
    except ValueError:
        cm.results.append(FieldResult("contact_set", False, kind="structure",
                                      msg=f"the contact fields' shapes do not fit {nslot} slots: pos {arr['pos'].shape} frame {arr['frame'].shape} geom {arr['geom'].shape}"))
        return cm
    dist = arr["dist"].astype(np.float64)
    inc = arr["includemargin"].astype(np.float64)
    if not (np.isfinite(dist).all() and np.isfinite(inc).all()):
        cm.results.append(FieldResult("contact_dist", False, err=float("inf"), msg="NaN or Inf present", n=dist.size))
        return cm
    slot_dim = None
    if got.get("contact_dim") is not None and np.asarray(got["contact_dim"]).size == nenv * nslot:
        slot_dim = np.asarray(got["contact_dim"]).reshape(nenv, nslot)
    pairs_ok = seglib.family_pairs(family)
    floor_d, tol_d = tols.lookup(key, "contact_dist", level)
    band = (tol_d if np.isfinite(tol_d) else 1e-6) * 4.0      # float64's optional band (and the capacity tie)
    boundary = level in seglib.BOUNDARY_LEVELS                  # float32 / kernel: the detection-boundary rule
    floor_p, tol_p = tols.lookup(key, "contact_pos", level) if boundary else (1.0, np.inf)

    def in_family(g):
        if g[0] < 0 or g[1] < 0 or g[0] >= mjm.ngeom or g[1] >= mjm.ngeom:
            return False
        return pairs_ok is None or mjref.geom_pair_types(mjm, g[0], g[1]) in pairs_ok

    acc = {f: ([], [], []) for f in CONTACT_GEOM_FIELDS + (CONTACT_PARAM_FIELDS if params else ())}
    on_gjk = {f: [] for f in CONTACT_GEOM_FIELDS}     # per accumulated entry: is that contact on the GJK / EPA path
    dims_bad, problems = [], []
    for e in range(nenv):
        c = exp[e]
        mj_idx = [i for i in range(len(c["dist"])) if c["active"][i] and in_family(c["geom"][i])]
        en_idx = [s for s in range(nslot) if dist[e, s] < inc[e, s] and in_family(geom[e, s])]
        groups = {}
        for i in mj_idx:
            groups.setdefault(tuple(c["geom"][i]), ([], []))[0].append(i)
        for s in en_idx:
            groups.setdefault(tuple(geom[e, s]), ([], []))[1].append(s)

        def optional_mj(i, peers=(), *, c=c, e=e):
            """None, or why MuJoCo's contact i may be missing from the engine."""
            if not boundary:     # float64: unchanged
                ok = abs(c["dist"][i] - c["includemargin"][i]) <= band * (abs(c["includemargin"][i]) + floor_d)
                return "margin" if ok else None
            why = boundary_reason(mjm, c["geom"][i], c["dist"][i], c["includemargin"][i], c["pos"][i], level,
                                  others=[c["pos"][k] for k in peers if k != i], ref32=ref32)
            if why:
                cm.boundary.append((e, "mujoco", int(i), why))
            return why

        def optional_en(s, peers=(), *, e=e):
            """None, or why the engine's slot s may be missing from MuJoCo."""
            if not boundary:
                return "margin" if abs(dist[e, s] - inc[e, s]) <= band * (abs(inc[e, s]) + floor_d) else None
            why = boundary_reason(mjm, geom[e, s], dist[e, s], inc[e, s], pos[e, s], level,
                                  others=[pos[e, k] for k in peers if k != s], ref32=ref32)
            if why:
                cm.boundary.append((e, "engine", int(s), why))
            return why

        absent = []        # MuJoCo contacts of this environment the engine does not have: assessed after the groups
        for gkey, (ia, sb) in groups.items():
            manifold = mjref.geom_pair_types(mjm, *gkey) in seglib.MANIFOLD_PAIRS and not pointwise
            gjk = seglib.gjk_path(mjm, mjref.geom_pair_types(mjm, *gkey))
            if manifold:
                cm.loose_slots[e].update(sb)
                cm.loose_mj[e].update(ia)
                if not ia or not sb:
                    if not all([optional_mj(i) for i in ia]) or not all([optional_en(s) for s in sb]):
                        problems.append(f"env {e} geom pair {gkey}: MuJoCo has {len(ia)} contacts, the engine has {len(sb)}")
                    continue
                if boundary and len(sb) > 1:
                    # an engine point at the margin that MuJoCo dropped lies outside MuJoCo's (smaller) patch:
                    # align it out of the patch comparison instead of reading it as a position error
                    drop = [s for s in sb
                            if boundary_reason(mjm, geom[e, s], dist[e, s], inc[e, s], pos[e, s], level,
                                               ref32=ref32) == "margin"
                            and scaled(pos[e, s], hull_project(pos[e, s], c["pos"][ia]), floor_p).max() > tol_p]
                    if len(drop) < len(sb):
                        cm.boundary += [(e, "engine", int(s), "margin") for s in drop]
                        sb = [s for s in sb if s not in drop]
                if boundary and seglib._sorted_pair(mjref.geom_pair_types(mjm, *gkey)) in seglib.FACE_PATCH_PAIRS and gjk:
                    # the face pairs' point count: C's clip keeps up to four points; the engine
                    # must keep as many, short only of C's points in the margin band (a dropped face point fails;
                    # a float32 run of C's algorithm that took another branch is the replay's business)
                    short = len(ia) - len(sb)
                    if short > 0 and sum(1 for i in ia if boundary_reason(
                            mjm, c["geom"][i], c["dist"][i], c["includemargin"][i], c["pos"][i], level, ref32=ref32)) < short:
                        problems.append(f"env {e} geom pair {gkey}: MuJoCo's contact patch has {len(ia)} points, the engine's {len(sb)}")
                    elif short < 0:
                        problems.append(f"env {e} geom pair {gkey}: the engine's contact patch has {len(sb)} points, MuJoCo's only {len(ia)}")
                cm.count += len(sb)
                # deepest penetration
                acc["dist"][0].append([dist[e, sb].min()])
                acc["dist"][1].append([c["dist"][ia].min()])
                acc["dist"][2].append(e)
                on_gjk["dist"].append(gjk)
                mj_pts, mj_n = c["pos"][ia], c["frame"][ia][:, :3]
                patch = (patches[e] or {}).get(gkey) if boundary and patches is not None else None
                for s in sb:
                    n_e = frame[e, s, :3]
                    j = int(np.argmin(np.linalg.norm(mj_n - n_e, axis=1)))
                    if boundary and shallow_frame(mjm, gkey, c["dist"][ia[j]], c["pos"][ia[j]], level, ref32):
                        cm.shallow.append((e, int(ia[j]), int(s)))
                    else:
                        acc["frame"][0].append(n_e)
                        acc["frame"][1].append(mj_n[j])
                        acc["frame"][2].append(e)
                        on_gjk["frame"].append(gjk)
                    acc["pos"][0].append(pos[e, s])
                    acc["pos"][1].append(hull_project(pos[e, s], patch if patch is not None else mj_pts))
                    acc["pos"][2].append(e)
                    on_gjk["pos"].append(gjk)
                continue
            pairs = _assign(c["pos"][ia], pos[e, sb]) if ia and sb else []
            used_a = {i for i, _ in pairs}
            used_b = {j for _, j in pairs}
            for i, j in pairs:
                mi, s = ia[i], sb[j]
                cm.slot_to_mj[e][s] = mi
                cm.count += 1
                fields = (("dist", dist[e, s]), ("pos", pos[e, s]), ("frame", frame[e, s]))
                ref = {f: c[f][mi] for f in CONTACT_GEOM_FIELDS}
                if boundary and shallow_frame(mjm, gkey, c["dist"][mi], c["pos"][mi], level, ref32):
                    cm.shallow.append((e, int(mi), int(s)))
                    fields = fields[:2]
                elif boundary and "fix_r" in c and cancel_frame(c["fix_r"][mi], level, ref32):
                    cm.cancel.append((e, int(mi), int(s)))
                    fields = fields[:2]
                elif boundary:
                    rad = (radial_frame(mjm, gkey, c["fix_raw"][mi], c["fix_pose"][mi], c["frame"][mi], frame[e, s],
                                        pos[e, s], level, ref32) if "fix_raw" in c and "fix_pose" in c else None)
                    if isinstance(rad, str):    # the radial-normal rule: noise at the engine's own point
                        cm.radial.append((e, int(mi), int(s), None))
                        fields = fields[:2]
                    elif rad is not None:       # C's own fixNormal at the engine's own point
                        cm.radial.append((e, int(mi), int(s), rad))
                        ref["frame"] = rad
                    else:
                        alt = seed_frame(c["frame"][mi], frame[e, s], level, ref32)
                        if alt is not None:     # the tangent-seed rule: normals on two sides of mju_makeFrame's test
                            cm.seed.append((e, int(mi), int(s), alt))
                            ref["frame"] = alt
                for f, g_arr in fields:
                    acc[f][0].append(np.atleast_1d(g_arr))
                    acc[f][1].append(np.atleast_1d(ref[f]))
                    acc[f][2].append(e)
                    on_gjk[f].append(gjk)
                if params:
                    for f in CONTACT_PARAM_FIELDS:
                        acc[f][0].append(np.atleast_1d(np.asarray(arr[f][e, s], dtype=np.float64)))
                        acc[f][1].append(np.atleast_1d(c[f][mi]))
                        acc[f][2].append(e)
                    if int(arr["dim"][e, s]) != int(c["dim"][mi]):
                        dims_bad.append(f"env {e} slot {s}: dim {int(arr['dim'][e, s])} should be {int(c['dim'][mi])}")
            for i in range(len(ia)):
                if i not in used_a:
                    if optional_mj(ia[i], ia):
                        cm.loose_mj[e].add(ia[i])
                    else:
                        absent.append((gkey, ia[i]))
            for j in range(len(sb)):
                if j not in used_b:
                    cm.loose_slots[e].add(sb[j])
                    if not optional_en(sb[j], sb):
                        problems.append(f"env {e} geom pair {gkey}: engine slot {sb[j]} holds an extra contact (dist {dist[e, sb[j]]:.6g})")
        for gkey, mi in absent:
            # A fixed-capacity engine keeps the deepest contacts and counts the rest (overflow).  A
            # MuJoCo contact the engine lacks is accepted only when every engine slot that could hold it (same
            # condim when the engine reports contact_dim, else every slot) is in use by a contact at least as deep.
            room = [k for k in range(nslot) if slot_dim is None or int(slot_dim[e, k]) == int(c["dim"][mi])]
            full = bool(room) and all(dist[e, k] < inc[e, k] for k in room)
            shallowest = max(dist[e, k] for k in room) if full else None
            if full and c["dist"][mi] >= shallowest - band * (abs(shallowest) + floor_d):
                cm.loose_mj[e].add(mi)
                cm.dropped += 1
            else:
                problems.append(f"env {e} geom pair {gkey}: the engine lacks MuJoCo's contact #{mi} (dist {c['dist'][mi]:.6g})"
                                + ("; the slots are full, but the ones kept are not the deepest" if full else ""))
    excused = ""
    if cm.boundary:
        excused = "; detection boundary (float32 rounding may decide either way; aligned out, not compared): " + ", ".join(
            f"env {e} {'engine slot ' if side == 'engine' else 'MuJoCo contact #'}{i}"
            f" ({'extra in the engine' if side == 'engine' else 'absent from the engine'}, {'margin band' if why == 'margin' else 'multiCCD distinctness band'})"
            for e, side, i, why in cm.boundary[:6]) + (f" ... {len(cm.boundary)} in all" if len(cm.boundary) > 6 else "")
    if problems:
        cm.results.append(FieldResult("contact_set", False, kind="structure", boundary=list(cm.boundary) or None,
                                      msg=f"{len(problems)} contact-set mismatches; e.g.: " + "; ".join(problems[:3]) + excused))
    else:
        cm.results.append(FieldResult("contact_set", True, kind="structure", n=cm.count, boundary=list(cm.boundary) or None,
                                      msg=f"matched {cm.count} contacts" + (f"; the slots are full, the {cm.dropped} shallowest were not kept" if cm.dropped else "")
                                      + excused))
    if dims_bad:
        cm.results.append(FieldResult("contact_dim", False, kind="structure", msg="; ".join(dims_bad[:3])))
    over = {}            # field -> (result, environments over tolerance, all of them on the GJK / EPA path)
    for f, (g, w, envs) in acc.items():
        floor, tol = tols.lookup(key, "contact_" + f, level)
        flags = on_gjk.get(f)
        if g:
            width = max(len(x) for x in g)
            if any(len(x) != width for x in g):  # manifold entries have 3 numbers, exact frames have 9
                g2, w2, e2, f2 = [], [], [], []
                for k, (x, y, en) in enumerate(zip(g, w, envs, strict=False)):
                    g2.extend(np.asarray(x).ravel())
                    w2.extend(np.asarray(y).ravel())
                    e2.extend([en] * np.size(x))
                    if flags is not None:
                        f2.extend([flags[k]] * np.size(x))
                g, w, envs = [[v] for v in g2], [[v] for v in w2], e2
                flags = f2 if flags is not None else None
        r = check_pairs("contact_" + f, g, w, envs, floor, tol, nenv)
        if f == "frame" and cm.shallow:
            r.msg = (r.msg + "; " if r.msg else "") + (
                f"the normals of {len(cm.shallow)} shallow contacts are not compared (|dist| <= {seglib.SHALLOW_FRAME_Q:g} x eps32 x L, "
                "the float32 normal is rounding noise): " + ", ".join(f"env {e} MuJoCo contact #{i}" for e, i, _ in cm.shallow[:4])
                + (" ..." if len(cm.shallow) > 4 else ""))
        if f == "frame" and cm.cancel:
            r.msg = (r.msg + "; " if r.msg else "") + (
                f"the normals of {len(cm.cancel)} contacts with cancelling normals are not compared (difference of mjc_fixNormal's two unit normals <= {seglib.FIXNORMAL_Q:g} x eps32, "
                "the float32 direction is rounding noise): " + ", ".join(f"env {e} MuJoCo contact #{i}" for e, i, _ in cm.cancel[:4])
                + (" ..." if len(cm.cancel) > 4 else ""))
        if f == "frame" and cm.radial:
            skip = [x for x in cm.radial if x[3] is None]
            r.msg = (r.msg + "; " if r.msg else "") + (
                f"radial normals: {len(cm.radial)} (libccd path, mjc_fixNormal recomputed at the engine's own contact point; {len(skip)} of them "
                f"have a radial length <= {seglib.RADIAL_Q:g} x eps32 x L there or cancelling normals and are not compared): "
                + ", ".join(f"env {e} MuJoCo contact #{i}{' (not compared)' if a is None else ''}" for e, i, _, a in cm.radial[:4])
                + (" ..." if len(cm.radial) > 4 else ""))
        if f == "frame" and cm.seed:
            r.msg = (r.msg + "; " if r.msg else "") + (
                f"tangent seed: {len(cm.seed)} (the two normals fall on either side of mju_makeFrame's |n_y| < 0.5 test; tangents compared for the reference normal with the engine's seed): "
                + ", ".join(f"env {e} MuJoCo contact #{i}" for e, i, _, _ in cm.seed[:4]) + (" ..." if len(cm.seed) > 4 else ""))
        cm.results.append(r)
        if flags is not None and not r.ok and np.isfinite(r.err):
            e_ = scaled(np.asarray(g, dtype=np.float64).reshape(len(g), -1),
                        np.asarray(w, dtype=np.float64).reshape(len(w), -1), floor).max(axis=1)
            bad = e_ > tol
            over[f] = (r, sorted({int(x) for x in np.asarray(envs)[bad]}), all(np.asarray(flags)[bad]))
    if over and level in seglib.GJK_BUDGET_LEVELS and not problems and not dims_bad:
        _gjk_budget(over, nenv)
    return cm


def gjk_budget_size(nenv):
    """Environments one case may spend: seglib.GJK_BUDGET, but at most one per GJK_BUDGET_PER environments -- none
    below 32, so a small case (1, 4, 7 environments) cannot pass an error that shows in only a few of them."""
    return min(seglib.GJK_BUDGET, int(nenv) // seglib.GJK_BUDGET_PER)


def _gjk_budget(over, nenv):
    """The GJK / EPA outlier budget: contact_dist / contact_pos / contact_frame may be over
    tolerance in at most seglib.GJK_BUDGET environments of the case, counted together over the three fields, when
    every contact over tolerance is on the GJK / EPA path and the contact sets matched.  The results that use it
    pass and name the environments."""
    if not all(on for _, _, on in over.values()):
        return
    envs = sorted({e for _, es, _ in over.values() for e in es})
    k = gjk_budget_size(nenv)
    if len(envs) > k:
        for r, _es, _ in over.values():
            r.msg = (r.msg + "; " if r.msg else "") + \
                f"{len(envs)} environments over tolerance, more than the GJK/EPA budget of {k} ({nenv} environments)"
        return
    for r, es, _ in over.values():
        r.ok = True
        r.budget_envs = es
        r.msg = (r.msg + "; " if r.msg else "") + \
            f"GJK/EPA budget: environments {', '.join(map(str, es))} are over tolerance and pass (at most {k} environments for this case)"


def gjk_budget(per_env, tol, k=None):
    """For engine tests that compare contacts themselves (assert_fields style), the same rule as match_contacts.

    per_env: {field: per-environment largest scaled error |got - want| / (|want| + floor)} for contact_dist,
    contact_pos, contact_frame, over the contacts of GJK / EPA-path pairs only (seglib.gjk_path), computed AFTER the
    test has checked that the contact sets match (same count, same geom pairs); tol: {field: tolerance} (float32 or
    kernel level; float64 has no budget).  Returns (ok, environments that used the budget).  The budget is
    gjk_budget_size(number of environments): 2, none below 32 environments.
    Contacts of other pairs get no budget: check them against tol directly."""
    if k is None:
        k = gjk_budget_size(max(len(np.atleast_1d(a)) for a in per_env.values()))
    envs = sorted({int(e) for f, a in per_env.items() for e in np.flatnonzero(~(np.asarray(a, dtype=np.float64) <= tol[f]))})
    if any(not np.isfinite(np.asarray(a, dtype=np.float64)).all() for a in per_env.values()):
        return False, envs
    return len(envs) <= k, envs


# --------------------------------------------------------------------------------------------------
# constraint rows: matched by (type, id, k)
# --------------------------------------------------------------------------------------------------


def _row_keys(types, ids):
    keys, seen = [], {}
    for t, i in zip(types, ids, strict=False):
        k = seen.get((int(t), int(i)), 0)
        seen[(int(t), int(i))] = k + 1
        keys.append((int(t), int(i), k))
    return keys


def row_in_family(mjm, family, t, i):
    """Does a constraint row of type t and id i (equality number for equality rows) belong to a row family?"""
    fam = seglib.ROW_FAMILIES.get(family) if family != "all" else None
    if fam is None:
        return True
    if t not in fam["types"]:
        return False
    if "eq" in fam and (i < 0 or i >= mjm.neq or int(mjm.eq_type[i]) not in fam["eq"]):
        return False
    return True


def match_rows(mjm, exp_efc, exp_contact, got, cm, key, tols, level, dtype, family="all", fields=()):
    """Match the engine's active constraint rows with MuJoCo's by (type, id, occurrence) and compare `fields`.

    exp_efc: per environment MuJoCo's rows (mjref.efc dicts: type, id, pos, margin and the fields); exp_contact: per
    environment MuJoCo's contacts; got: the engine's get_data dict; cm: the ContactMatch of the same case (it turns
    a contact row's engine slot into MuJoCo's contact index).  A row one side lacks is accepted when it is a
    unilateral row within a band of its margin, or belongs to a contact that is not held to a 1:1 match.
    Returns a list of FieldResult: 'efc_rows', then 'efc_<field>' per field."""
    nenv = len(exp_efc)
    results = []
    need = ["efc_type", "efc_id", "efc_active"] + ["efc_" + f for f in fields] + ["efc_pos", "efc_margin"]
    missing = [n for n in dict.fromkeys(need) if got.get(n) is None]
    if missing:
        return [FieldResult("efc_rows", False, kind="structure", msg="get_data lacks fields: " + ", ".join(missing))]
    for f in fields:
        if np.asarray(got["efc_" + f]).dtype != np.dtype(dtype):
            return [FieldResult("efc_" + f, False, kind="structure",
                                msg=f"wrong dtype: this run is {np.dtype(dtype).name}, the field is {np.asarray(got['efc_' + f]).dtype.name}")]
    etype = np.asarray(got["efc_type"]).astype(np.int64)
    eid = np.asarray(got["efc_id"]).astype(np.int64)
    eact = np.asarray(got["efc_active"]).astype(bool)
    if etype.ndim != 2 or etype.shape[0] != nenv or eid.shape != etype.shape or eact.shape != etype.shape:
        return [FieldResult("efc_rows", False, kind="structure",
                            msg=f"efc_type/efc_id/efc_active should have shape (nenv={nenv}, rows), got {etype.shape} {eid.shape} {eact.shape}")]
    nrow = etype.shape[1]
    garr = {}
    for f in dict.fromkeys(tuple(fields) + ("pos", "margin")):
        a = np.asarray(got["efc_" + f], dtype=np.float64)
        want_shape = (nenv, nrow, mjm.nv) if f == "J" else (nenv, nrow)
        if a.shape != want_shape:
            return [FieldResult("efc_" + f, False, kind="structure", msg=f"wrong shape: expected {want_shape}, got {a.shape}")]
        garr[f] = a
    floor_p, tol_p = tols.lookup(key, "efc_pos", level) if "pos" in fields else (1.0, 1e-6)
    band = (tol_p if np.isfinite(tol_p) else 1e-6) * 4.0

    def in_fam(t, i):
        return row_in_family(mjm, family, t, i)

    acc = {f: ([], [], []) for f in fields}
    problems, count = [], 0
    for e in range(nenv):
        ex = exp_efc[e]
        want = {}
        for r, k in enumerate(_row_keys(ex["type"], ex["id"])):
            if in_fam(k[0], k[1]):
                want[k] = r
        have, loose_rows = {}, []
        act = [r for r in range(nrow) if eact[e, r]]
        ids_mapped = []
        for r in act:
            t, i = int(etype[e, r]), int(eid[e, r])
            if t in mjref.CONTACT_TYPES:
                if i in cm.slot_to_mj[e]:
                    i = cm.slot_to_mj[e][i]
                else:
                    i = None
            ids_mapped.append((t, i))
        seen = {}
        for r, (t, i) in zip(act, ids_mapped, strict=True):
            if i is None:
                loose_rows.append(r)
                continue
            k = seen.get((t, i), 0)
            seen[(t, i)] = k + 1
            if in_fam(t, i):
                have[(t, i, k)] = r

        def near(p, m):
            return abs(p - m) <= band * (abs(m) + floor_p)

        for k, r in want.items():
            if k in have:
                count += 1
                for f in fields:
                    acc[f][0].append(np.atleast_1d(garr[f][e, have[k]]))
                    acc[f][1].append(np.atleast_1d(ex[f][r]))
                    acc[f][2].append(e)
            else:
                t, i, _ = k
                if t in mjref.CONTACT_TYPES and i in cm.loose_mj[e]:
                    continue
                if t >= 3 and near(ex["pos"][r], ex["margin"][r]):
                    continue
                problems.append(f"env {e}: the engine lacks a row type={mjref.CNSTR.get(t, t)} id={i} occurrence {k[2]}")
        for k, r in have.items():
            if k not in want:
                t = k[0]
                if t >= 3 and near(garr["pos"][e, r], garr["margin"][e, r]):
                    continue
                problems.append(f"env {e}: the engine has an extra row {r} type={mjref.CNSTR.get(t, t)} id={k[1]} occurrence {k[2]}")
        for r in loose_rows:
            t = int(etype[e, r])
            if t not in mjref.CONTACT_TYPES:
                problems.append(f"env {e}: row {r} has an unknown efc_type={t}")
            elif int(eid[e, r]) not in cm.loose_slots[e]:
                problems.append(f"env {e}: contact row {r} points at slot {int(eid[e, r])}, which holds no valid contact")
    if problems:
        results.append(FieldResult("efc_rows", False, kind="structure",
                                   msg=f"{len(problems)} constraint-row mismatches; e.g.: " + "; ".join(problems[:3])))
    else:
        results.append(FieldResult("efc_rows", True, kind="structure", n=count, msg=f"matched {count} rows"))
    for f in fields:
        floor, tol = tols.lookup(key, "efc_" + f, level)
        g, w, envs = acc[f]
        results.append(check_pairs("efc_" + f, g, w, envs, floor, tol, nenv))
    return results


# --------------------------------------------------------------------------------------------------
# special comparisons
# --------------------------------------------------------------------------------------------------


def check_broadphase(mjm, exp_pairs, got):
    """Every geom pair MuJoCo has a contact for must be among the engine's broadphase pairs.

    exp_pairs: per environment the geom pairs of MuJoCo's contacts; got: the engine's get_data dict, whose
    broadphase_geom is an integer array (nenv, K, 2) (unused entries negative).  Returns [FieldResult]."""
    a = got.get("broadphase_geom")
    if a is None:
        return [FieldResult("broadphase_geom", False, kind="structure", msg="the engine's get_data did not return this field")]
    a = np.asarray(a)
    nenv = len(exp_pairs)
    if a.ndim != 3 or a.shape[0] != nenv or a.shape[2] != 2 or not _is_int(a):
        return [FieldResult("broadphase_geom", False, kind="structure",
                            msg=f"expected integers of shape (nenv={nenv}, K, 2), got {a.dtype} {a.shape}")]
    missing, total = [], 0
    for e in range(nenv):
        have = {tuple(sorted(map(int, p))) for p in a[e] if p[0] >= 0 and p[1] >= 0}
        if any(max(p) >= mjm.ngeom for p in have):
            return [FieldResult("broadphase_geom", False, kind="structure", msg=f"env {e}: geom id out of range")]
        for p in {tuple(sorted(map(int, p))) for p in exp_pairs[e]}:
            total += 1
            if p not in have:
                missing.append(f"env {e} misses {p}")
    if missing:
        return [FieldResult("broadphase_geom", False, kind="structure", n=total,
                            msg=f"{len(missing)} geom pairs in contact are missing; e.g.: " + "; ".join(missing[:3]))]
    return [FieldResult("broadphase_geom", True, kind="structure", n=total, msg=f"all {total} geom pairs in contact are present")]


def raster_mask(geomid):
    """True where a pixel's 8 neighbours all carry the same geom id (interior pixels)."""
    g = np.asarray(geomid)
    ok = np.ones(g.shape, dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            sh = np.roll(np.roll(g, dr, axis=-2), dc, axis=-1)
            ok &= sh == g
    ok[..., 0, :] = ok[..., -1, :] = False
    ok[..., :, 0] = ok[..., :, -1] = False
    return ok


def backward_error(M, x, b):
    """Backward error of M x = b in float64, per row, scaled by the largest row scale of the environment
    (a row whose right-hand side is zero up to rounding must not be measured against its own tiny scale).

    M is symmetric positive definite and is solved by an LDL' or Cholesky factorisation. What such a
    factorisation guarantees entry by entry is an error of order n u sqrt(M_ii M_jj), not n u |M_ij|
    (Higham, Accuracy and Stability of Numerical Algorithms, theorem 10.5), so a row is scaled by
    sum_j sqrt(M_ii M_jj) |x_j| + |b_i|. With |M_ij| in its place an exact-to-rounding plain float32 solve
    fails on a body whose centre of mass is far from its frame."""
    M, x, b = (np.asarray(v, dtype=np.float64) for v in (M, x, b))
    r = np.abs(np.einsum("eij,ej->ei", M, x) - b)
    d = np.sqrt(np.abs(np.einsum("eii->ei", M)))
    s = d * np.einsum("ej,ej->e", d, np.abs(x))[:, None] + np.abs(b)
    s = np.maximum(s, 1e-3 * s.max(axis=1, keepdims=True))
    return r / np.where(s > 0, s, 1.0)


# --------------------------------------------------------------------------------------------------
# solver: the line-search step rule (segments.LINE_SEARCH_FIELDS)
# --------------------------------------------------------------------------------------------------

LS_ALLOW = {"float64": 8.0, "float32": 8.0, "kernel": 4.0}   # per-search widening, as runner.ALLOW


def line_search_errors(mjm, d, qacc, search, alpha, improvement, level="float32"):
    """Scaled errors of one line-search step, assessed in float64 with MuJoCo's own line cost (engine_solver.c
    PrimalEval: c(a) = cost(qacc + a search) - cost(qacc), no two absolute costs subtracted).

    mjm, d   the model (its opt: tolerance, ls_tolerance, ls_iterations -- the operating point's) and an MjData after
             mj_fwdAcceleration that carries the problem (M, qfrc_smooth, qacc_smooth, efc_* rows, contacts);
    qacc     where the engine's search starts; search: its direction; alpha: the step it returned;
    improvement  the cost change it reports for that step, c(0) - c(alpha), unscaled (multiply by
             1/trace(M) for C's `improvement`).
    Returns {"ls_step", "ls_improvement": scaled errors, "alpha_C", "c_C", "c_E", "c_min", "floor", "self32": the same
    two errors for MuJoCo's own loop in float32 on these inputs (in C's order and with the dofs reversed: the
    per-search widening)}.

      ls_step         max(c(alpha) - c(alpha_C) - LS_CARRY_Q x carry, 0) / (c(0) - c_min + floor): how much of the
                      decrease along the line the step leaves above C's own float64 search on the same inputs (same
                      tolerance and ls_iterations); 0 for any step at least as good as C's.
      ls_improvement  max(|improvement - (c(0) - c(alpha))| - LS_CARRY_Q x carry, 0) / (|c(0) - c(alpha)| + floor)
      floor           eps(dtype) x (|cost(qacc)| + max(|alpha_C|, |alpha_min|) x (sum|s M qacc| + sum|s qfrc_smooth| +
                      sum|Jv D Jaref|)): what the dtype resolves of the cost and of the slope term alpha c'(0) --
                      below it no float32 search can tell a better step from a worse one (eps64 at float64).
      carry           eps(dtype) x max(|alpha_C|, |alpha_min|) x (sum|s| (|M||qacc|) + sum|s qfrc_smooth| +
                      sum|Jv| D (|J||qacc| + |aref|)): the slope term's grain with Ma and Jaref at the size of their
                      operands.  A loop that carries Ma and Jaref from round to round (C's: Ma += alpha M search,
                      Jaref += alpha J search) is some roundings of these off M qacc, J qacc - aref after many rounds,
                      and so are its cost change and the line it searches; segments.LS_CARRY_Q of it is taken off
                      both errors before the relative test (late rounds of a validation solve, where the
                      cost change itself is tiny)."""
    from tests.support.mujoco_reference import solver32

    o = mjm.opt
    gtol = float(o.tolerance) * float(o.ls_tolerance)
    ls_it = int(o.ls_iterations)
    p = solver32.Problem(mjm, d, np.float64)
    q = np.asarray(qacc, dtype=np.float64)
    s = np.asarray(search, dtype=np.float64)
    a_c, imp_c, _, _ = solver32.search_step(p, q, s, gtol, ls_it)
    a_min, c_min = solver32.line_minimum(p, q, s)
    jaref = p.J @ q - p.aref
    grain = float(np.sum(np.abs(s * (p.M @ q))) + np.sum(np.abs(s * p.qfrc_smooth))
                  + np.sum(np.abs((p.J @ s) * p.D * jaref)))
    eps = float(np.finfo(np.float64 if level == "float64" else np.float32).eps)
    a_ref = max(abs(float(a_c)), abs(a_min))
    floor = eps * (abs(float(p.cost(q))) + a_ref * grain)
    carry = eps * a_ref * float(np.abs(s) @ (np.abs(p.M) @ np.abs(q)) + np.sum(np.abs(s * p.qfrc_smooth))
                                + (np.abs(p.J @ s) * p.D) @ (np.abs(p.J) @ np.abs(q) + np.abs(p.aref)))
    c_c = min(-float(imp_c), 0.0)
    gap = max(-c_min, 0.0) + floor

    def errs(a, imp):
        c = solver32.line_cost(p, q, s, float(a))
        if not (np.isfinite(c) and np.isfinite(float(imp))):
            return float("inf"), float("inf"), c
        return max(c - c_c - seglib.LS_CARRY_Q * carry, 0.0) / gap, ls_improvement_error(imp, c, floor, carry), c

    e_step, e_imp, c_e = errs(alpha, improvement)
    self32 = [0.0, 0.0]
    if level != "float64":
        for order in (False, True):
            p32 = solver32.Problem(mjm, d, np.float32)
            perm = solver32._permute(p32, order)
            a32, i32, _, _ = solver32.search_step(p32, q[perm].astype(np.float32), s[perm].astype(np.float32), gtol, ls_it)
            st, im, _ = errs(a32, i32)
            self32 = [max(self32[0], st), max(self32[1], im)]
    return {"ls_step": e_step, "ls_improvement": e_imp, "alpha_C": float(a_c), "c_C": c_c, "c_E": c_e,
            "c_min": c_min, "floor": floor, "carry": carry,
            "self32": {"ls_step": self32[0], "ls_improvement": self32[1]}}


def ls_improvement_error(improvement, c, floor, carry, q=None):
    """ls_improvement of a reported cost change `improvement` where the float64 line cost is c = c(alpha) - c(0):
    the part of |improvement + c| beyond q x carry (q: segments.LS_CARRY_Q), relative to |c| + floor."""
    q = seglib.LS_CARRY_Q if q is None else q
    if not (np.isfinite(c) and np.isfinite(float(improvement))):
        return float("inf")
    return max(abs(float(improvement) + c) - q * carry, 0.0) / (abs(c) + floor)


def check_line_search(mjm, d, qacc, search, alpha, improvement, key, tols, level="float32", model=None):
    """For engine tests of a line-search kernel or reference: one step assessed by the line-search rule
    (line_search_errors).  key: the solver key whose operating point mjm carries
    ('solve_cg@training', ...); tols: metrics.Tolerances (model: the short name, or tols already for_model).
    The tolerance is the table's, widened to LS_ALLOW[level] x what MuJoCo's own loop in float32 gets on the same
    inputs.  Returns [FieldResult ls_step, FieldResult ls_improvement]; both must be ok.

        res = metrics.check_line_search(mjm, d, qacc, search, alpha, imp, "solve_cg@training",
                                        metrics.Tolerances.load(), "float32", model="humanoid")
        assert all(r.ok for r in res), [r.line() for r in res]"""
    if model is not None:
        tols = tols.for_model(model)
    e = line_search_errors(mjm, d, qacc, search, alpha, improvement, level)
    out = []
    for f in seglib.LINE_SEARCH_FIELDS:
        _, tol = tols.lookup(key, f, level)
        tol = max(tol, LS_ALLOW.get(level, 8.0) * e["self32"][f])
        err = e[f]
        ok = bool(np.isfinite(err) and err <= tol)
        msg = (f"step {float(alpha):.6g} (C's own float64 line search {e['alpha_C']:.6g}), "
               f"cost change along the line {e['c_E']:.6g} (C {e['c_C']:.6g}, minimum on the line {e['c_min']:.6g}, floor {e['floor']:.3g})")
        out.append(FieldResult(f, ok, err=float(err), tol=float(tol), floor=e["floor"], n=1, msg=msg))
    return out


def line_update_errors(mjm, d, qacc0, search, alpha, qacc=None, Ma=None, Jaref=None, rows=None, level="kernel",
                       Ma0=None, Jaref0=None):
    """Scaled errors of the update after one accepted line-search step, at the engine's OWN step alpha.

    Two correct searches may accept steps a few units in the last place apart (both pass check_line_search); where
    qacc0 and alpha search nearly cancel, that moves qacc by eps x |qacc0|, far above any tolerance scaled by |qacc|.
    So the update is not compared between two engines that each chose their own step: it is assessed against float64
    arithmetic at the step the engine itself returned, scaled by the size of the operands it adds:

      qacc   = qacc0 + alpha search                 scale |qacc0| + |alpha search|
      Ma     = M qacc                               scale |M| |qacc0| + |alpha| |M| |search|
      Jaref  = J qacc - aref   (MuJoCo's efc rows)  scale |J| |qacc0| + |aref| + |alpha| |J| |search|

    (|M|, |J|: elementwise absolute values; M, J, aref are MuJoCo's at d, solver32.Problem.)  rows: for an engine
    whose Jaref is in its own row layout, the MuJoCo efc row of each of its rows (padding rows left out by the
    caller).  Ma0, Jaref0: the start values the engine was given, when it updates them incrementally (MuJoCo does:
    Ma += alpha Mv, Jaref += alpha Jv, so over many iterations they drift from M qacc, J qacc - aref); then the
    reference is Ma0 + alpha M search (Jaref0 + alpha J search), scaled by |Ma0| + |alpha| |M| |search|.
    Returns {field: (max scaled error, tolerance)} for the fields given.  The tolerance is the textbook
    bound for a sum of k + 2 products in the level's precision, k the most nonzeros in a row of M or J, doubled for
    the rounding of the start values Ma0, Jaref0 an engine carries from the previous iteration: 2 (k + 2) eps
    (eps32 at float32 and kernel, eps64 at float64).  Any summation order of a correct update stays below it."""
    from tests.support.mujoco_reference import solver32

    p = solver32.Problem(mjm, d, np.float64)
    q0 = np.asarray(qacc0, dtype=np.float64)
    s = np.asarray(search, dtype=np.float64)
    a = float(alpha)
    eps = float(np.finfo(np.float64 if level == "float64" else np.float32).eps)
    q = q0 + a * s
    out = {}

    def one(name, got, ref, scale, k):
        got = np.asarray(got, dtype=np.float64).reshape(-1)
        if got.shape != ref.shape:
            out[name] = (float("inf"), 0.0)
            return
        err = np.abs(got - ref) / np.maximum(scale, np.finfo(np.float64).tiny)
        err = np.where(np.isfinite(got), err, np.inf)
        out[name] = (float(err.max()) if err.size else 0.0, 2.0 * (k + 2) * eps)

    if qacc is not None:
        one("qacc", qacc, q, np.abs(q0) + np.abs(a * s), 0)
    if Ma is not None:
        aM = np.abs(p.M)
        k = int((p.M != 0).sum(1).max(initial=0))
        if Ma0 is None:
            one("Ma", Ma, p.M @ q, aM @ np.abs(q0) + abs(a) * (aM @ np.abs(s)), k)
        else:
            m0 = np.asarray(Ma0, dtype=np.float64).reshape(-1)
            one("Ma", Ma, m0 + a * (p.M @ s), np.abs(m0) + abs(a) * (aM @ np.abs(s)), k)
    if Jaref is not None:
        r = np.arange(p.J.shape[0]) if rows is None else np.asarray(rows, dtype=int)
        J, aref = p.J[r], p.aref[r]
        aJ = np.abs(J)
        k = int((J != 0).sum(1).max(initial=0))
        if Jaref0 is None:
            one("Jaref", Jaref, J @ q - aref, aJ @ np.abs(q0) + np.abs(aref) + abs(a) * (aJ @ np.abs(s)), k)
        else:
            j0 = np.asarray(Jaref0, dtype=np.float64).reshape(-1)
            one("Jaref", Jaref, j0 + a * (J @ s), np.abs(j0) + abs(a) * (aJ @ np.abs(s)), k)
    return out


def check_line_update(mjm, d, qacc0, search, alpha, qacc=None, Ma=None, Jaref=None, rows=None, level="kernel",
                      Ma0=None, Jaref0=None):
    """For engine tests of a line-search kernel or reference: the update after one step, at the step the
    engine returned (line_update_errors).  Assess the step itself with check_line_search and the update with this,
    one environment at a time.  Returns a FieldResult per field given (prefix 'ls_update:'); all must be ok.

        res = metrics.check_line_search(mjm, d, q0, s, alpha_k, imp_k, key, tols, "kernel", model="quadruped")
        res += metrics.check_line_update(mjm, d, q0, s, alpha_k, qacc=qacc_k, Ma=Ma_k, Jaref=Jaref_k, level="kernel")
        assert all(r.ok for r in res), [r.line() for r in res]

    Do not compare the kernel's updated qacc with a reference's that accepted its own step: two valid steps differ."""
    out = []
    for f, (err, tol) in line_update_errors(mjm, d, qacc0, search, alpha, qacc, Ma, Jaref, rows, level,
                                                   Ma0, Jaref0).items():
        ok = bool(np.isfinite(err) and err <= tol)
        out.append(FieldResult(f"ls_update:{f}", ok, err=err, tol=tol, floor=0.0, n=1,
                               msg=f"recomputed in float64 at the engine's own step {float(alpha):.9g}, scaled by the size of the two terms added"))
    return out


# --------------------------------------------------------------------------------------------------
# solver: line-search derivatives of one piece at a trial step
# --------------------------------------------------------------------------------------------------

LINE_DERIV_FIELDS = ("slope", "curvature")
LINE_DERIV_DITHERS = (1, 2, 3, 4)
LINE_DERIV_ZONE_K = 64.0     # the cone's zone band, eps32 units (line_derivative_errors)


def _deriv_dither(t, seed):
    """(ulp(v): every component moved by -1, 0 or +1 unit in the last place; jit(v, scale): a sum moved by u eps scale,
    u uniform in [-1, 1]) -- the rounding of any correct evaluation order, as solver32.cg_update's dither."""
    rng = np.random.default_rng([int(seed), 181])
    eps = float(np.finfo(t).eps)

    def ulp(v):
        v = np.asarray(v, dtype=t)
        step = rng.integers(-1, 2, size=v.shape)
        return np.where(step > 0, np.nextafter(v, t(np.inf)), np.where(step < 0, np.nextafter(v, t(-np.inf)), v))

    def jit(v, scale):
        v = np.asarray(v, dtype=t)
        return (v.astype(np.float64) + rng.uniform(-1, 1, size=v.shape) * eps * np.asarray(scale)).astype(t)

    return ulp, jit


def mass_derivatives(M, search, alpha, Ma=None, qfrc_smooth=None, offset=None, dtype=np.float64, perm=None,
                     dither=None):
    """The mass (Gauss) part of PrimalEval's slope and curvature at step alpha (engine_solver.c PrimalPrepare:
    qg1 = search.Ma - qfrc_smooth.search, qg2 = 0.5 search.M search; slope = qg1 + 2 alpha qg2, curvature = 2 qg2),
    in `dtype`, in C's order (perm: another dof order; dither: a seed, see _deriv_dither).  With `offset`
    (qacc - qacc_smooth) instead of Ma, qfrc_smooth: the alternative form qg1 = offset.(M search).
    Returns (slope, curvature, grain_slope, grain_curvature); the grains (float64, sums of absolute terms) are what
    the rule scales by."""
    t = np.dtype(dtype).type
    nv = len(np.asarray(search).reshape(-1))
    perm = np.arange(nv) if perm is None else np.asarray(perm)
    M = np.asarray(M, dtype=np.float64)[np.ix_(perm, perm)].astype(t)
    s = np.asarray(search, dtype=np.float64).reshape(-1)[perm].astype(t)
    a = t(alpha)
    ulp = jit = None
    if dither is not None:
        ulp, jit = _deriv_dither(t, dither)
        s, M, a = ulp(s), ulp(M), t(ulp(np.array([a]))[0])

    def A(v):
        return np.abs(np.asarray(v, dtype=np.float64))

    Mv = M @ s
    if jit is not None:
        Mv = jit(Mv, A(M) @ A(s))
    if offset is not None and Ma is None:
        o = np.asarray(offset, dtype=np.float64).reshape(-1)[perm].astype(t)
        if ulp is not None:
            o = ulp(o)
        qg1 = t(np.dot(o, Mv))
        g1 = float(A(o) @ (A(M) @ A(s)))
    else:
        m = np.asarray(Ma, dtype=np.float64).reshape(-1)[perm].astype(t)
        f = np.asarray(qfrc_smooth, dtype=np.float64).reshape(-1)[perm].astype(t)
        if ulp is not None:
            m, f = ulp(m), ulp(f)
        qg1 = t(np.dot(s, m) - np.dot(f, s))
        g1 = float(A(s) @ A(m) + A(f) @ A(s))
        if offset is not None:     # a value formed as offset.(M search) is assessed against this reference
            g1 += float(A(np.asarray(offset, dtype=np.float64).reshape(-1)[perm]) @ (A(M) @ A(s)))
    if jit is not None:
        qg1 = t(jit(qg1, g1))
    g2 = float(A(s) @ (A(M) @ A(s)))
    qg2 = t(t(0.5) * np.dot(s, Mv))
    if jit is not None:
        qg2 = t(jit(qg2, 0.5 * g2))
    slope = t(qg1 + t(2) * a * qg2)
    curv = t(t(2) * qg2)
    return float(slope), float(curv), g1 + abs(float(alpha)) * g2, g2


def cone_derivatives(jaref, jv, D, mu, friction, alpha, dtype=np.float64, dither=None, reverse=False):
    """One elliptic cone's part of PrimalEval's slope and curvature at step alpha (engine_solver.c: PrimalPrepare's
    quad for the cone, then the zone of jaref + alpha jv; solver32.Line._cone, MuJoCo 4.1.0), in `dtype`;
    jaref, jv, D: the cone's dim rows (normal first), friction: its dim - 1 coefficients.  reverse: the tangent
    directions in the other order; dither: a seed (_deriv_dither).
    Returns (slope, curvature, grain_slope, grain_curvature): with r = jaref + alpha jv, R = |r0| + |fr r_t|,
    V = |jv0| + |fr jv_t| (fr r_t: friction times the tangent rows), the grains are
        slope      D0 R V + sum_i D_i |jv_i| |r_i|
        curvature  D0 V^2 (1 + |r0| / |fr r_t|) + sum_i D_i jv_i^2
    the size of the terms of the middle zone (D_m (N - mu T)(N1 - mu T1), D_m ((N1 - mu T1)^2 + (N/T - mu)(-mu det)))
    and of the bottom zone (the quadratic rows)."""
    import types

    from tests.support.mujoco_reference import solver32

    t = np.dtype(dtype).type
    ja = np.asarray(jaref, dtype=np.float64).reshape(-1)
    v = np.asarray(jv, dtype=np.float64).reshape(-1)
    Dd = np.asarray(D, dtype=np.float64).reshape(-1)
    dim = len(ja)
    fr = np.asarray(friction, dtype=np.float64).reshape(-1)[:dim - 1]
    if reverse:
        order = np.r_[0, np.arange(dim - 1, 0, -1)]
        ja, v, Dd, fr = ja[order], v[order], Dd[order], fr[order[1:] - 1]
    # grains in float64 from the inputs as given
    r = ja + float(alpha) * v
    Tn = float(np.linalg.norm(fr * r[1:]))
    R = abs(r[0]) + Tn
    V = abs(v[0]) + float(np.linalg.norm(fr * v[1:]))
    g_s = float(Dd[0] * R * V + np.sum(np.abs(Dd * v * r)))
    g_c = float(Dd[0] * V * V * (1.0 + (abs(r[0]) / Tn if Tn > 0 else 0.0)) + np.sum(np.abs(Dd) * v * v))
    ja, v, Dd, fr = ja.astype(t), v.astype(t), Dd.astype(t), fr.astype(t)
    m, a = t(mu), t(alpha)
    if dither is not None:
        ulp, _ = _deriv_dither(t, dither)
        ja, v, Dd, fr = ulp(ja), ulp(v), ulp(Dd), ulp(fr)
        m, a = t(ulp(np.array([m]))[0]), t(ulp(np.array([a]))[0])
    q0 = t(t(0.5) * np.sum(ja * (Dd * ja)))
    q1 = t(np.sum(v * (Dd * ja)))
    q2 = t(t(0.5) * np.sum(v * Dd * v))
    U = ja[1:] * fr
    quad = (q0, q1, q2, t(ja[0] * m), t(v[0] * m), t(np.sqrt(np.dot(U, U))), t(Dd[0] / ((m * m) * (t(1) + m * m))))
    me = types.SimpleNamespace(t=t, Jaref=ja, Jv=v)
    with np.errstate(all="ignore"):
        _, e0, e1 = solver32.Line._cone(me, 0, dim, m, fr, quad, a)
    return float(e0), float(e1), g_s, g_c


def cone_zone(jaref, jv, mu, friction, alpha):
    """The zone of an elliptic cone at jaref + alpha jv, in float64: 1 top (no force), 2 bottom (quadratic), 3 middle
    (PrimalEval's tests on N = mu r0, T = |fr r_t|)."""
    r = np.asarray(jaref, dtype=np.float64) + float(alpha) * np.asarray(jv, dtype=np.float64)
    fr = np.asarray(friction, dtype=np.float64).reshape(-1)[:len(r) - 1]
    m = float(mu)
    N, T = r[0] * m, float(np.linalg.norm(r[1:] * fr))
    if T <= 0:
        return 2 if N < 0 else 1
    if N >= m * T:
        return 1
    if m * N + T <= 0:
        return 2
    return 3


def line_derivative_errors(alpha, slope=None, curvature=None, level="float32", mass=None, cone=None):
    """Scaled errors of ONE piece's line-search slope and curvature at the trial step alpha, and
    what C's own formula gets on the same inputs in the level's dtype.

    mass: dict(M=, search=, Ma=, qfrc_smooth=) -- the Gauss part (mass_derivatives); offset= (qacc - qacc_smooth)
          in place of Ma, qfrc_smooth for the alternative form, or next to them to assess a value formed that way
          against the line search's own coefficients.
    cone: dict(jaref=, jv=, D=, mu=, friction=) -- one elliptic cone (cone_derivatives), not the curvature guard,
          not the mass, not other rows.
    Exactly one of mass / cone.  The reference is C's formula in float64 on the engine's own inputs; the error is
    |got - ref| / (|ref| + grain) (grains: mass_derivatives, cone_derivatives).  self: the same formula in the
    level's dtype (float32 for float32 and kernel, float64 for float64) in C's order, in another order (dofs
    reversed; for a cone, the tangents reversed) and with the dither of LINE_DERIV_DITHERS (every input moved by
    up to one unit in the last place, every sum by one rounding at the size of its terms).
    Returns {field: (error, self)} for the fields given."""
    if (mass is None) == (cone is None):
        raise ValueError("line_derivative_errors: give exactly one of mass= or cone=")
    dt = np.float64 if level == "float64" else np.float32
    if mass is not None:
        nv = len(np.asarray(mass["search"]).reshape(-1))

        def run(dtype=np.float64, variant=None):
            perm = np.arange(nv)[::-1] if variant == "reverse" else None
            dither = variant if isinstance(variant, int) else None
            return mass_derivatives(mass["M"], mass["search"], alpha, mass.get("Ma"), mass.get("qfrc_smooth"),
                                    mass.get("offset"), dtype, perm, dither)
    else:
        def run(dtype=np.float64, variant=None):
            dither = variant if isinstance(variant, int) else None
            return cone_derivatives(cone["jaref"], cone["jv"], cone["D"], cone["mu"], cone["friction"], alpha, dtype,
                                    dither, reverse=variant == "reverse")
    rs, rc, gs, gc = run()
    ref = {"slope": (rs, gs), "curvature": (rc, gc)}
    alts = []
    if cone is not None:
        # The zone band: the curvature jumps where the cone changes zone (N = mu r0 against T = |fr r_t|, with
        # r = jaref + alpha jv: top / middle at r0 = T, middle / bottom at r0 = -T / mu^2), and a correct float32
        # evaluation may land on either side.  Where r0 is within LINE_DERIV_ZONE_K eps32 (|r0| + T + T / mu^2) of
        # a boundary, the float64 values just across it (jaref0 moved to the boundary and a hair beyond, either
        # side) are a second reference.  Whole pairs: slope and curvature from the same side.
        ja = np.asarray(cone["jaref"], dtype=np.float64).reshape(-1)
        jv = np.asarray(cone["jv"], dtype=np.float64).reshape(-1)
        fr = np.asarray(cone["friction"], dtype=np.float64).reshape(-1)[:len(ja) - 1]
        m = float(cone["mu"])
        r = ja + float(alpha) * jv
        T = float(np.linalg.norm(fr * r[1:]))
        band = LINE_DERIV_ZONE_K * EPS32 * (abs(r[0]) + T + T / max(m * m, 1e-300))
        for edge in (T, -T / max(m * m, 1e-300)):
            gap = edge - r[0]
            if abs(gap) <= band:
                for hair in (1e-9, -1e-9):
                    j2 = ja.copy()
                    j2[0] += gap + hair * max(abs(edge), band)
                    s2, c2, _, _ = cone_derivatives(j2, jv, cone["D"], m, fr, alpha)
                    alts.append({"slope": (s2, gs), "curvature": (c2, gc)})

    def err(f, v, refs=None):
        if v is None:
            return float("nan")
        v = float(np.asarray(v, dtype=np.float64).reshape(-1)[0]) if np.ndim(v) else float(v)
        if not np.isfinite(v):
            return float("inf")
        best = float("inf")
        for rr in [ref] + (alts if refs is None else refs):
            r, g = rr[f]
            den = abs(r) + g
            best = min(best, abs(v - r) / den if den > 0 else (0.0 if v == r else float("inf")))
        return best

    self32 = {f: 0.0 for f in LINE_DERIV_FIELDS}
    for variant in [None, "reverse"] + list(LINE_DERIV_DITHERS):
        s, c, _, _ = run(dt, variant)
        self32["slope"] = max(self32["slope"], err("slope", s))
        self32["curvature"] = max(self32["curvature"], err("curvature", c))
    got = {"slope": slope, "curvature": curvature}
    return {f: (err(f, got[f]), self32[f]) for f in LINE_DERIV_FIELDS if got[f] is not None}


def check_line_derivatives(alpha, level="float32", slope=None, curvature=None, mass=None, cone=None):
    """For tests of a line-search piece (the mass part, or one elliptic cone): the slope and the
    curvature at the trial step alpha, assessed against C's formula in float64 on the engine's own inputs
    (line_derivative_errors).  Not compared bit for bit with another implementation: two correct float32
    evaluations of the same polynomial in other orders differ by a few units in the last place (the line
    search's search.(Ma - qfrc_smooth) and the form (qacc - qacc_smooth).(M search) differ by 1 ulp of -22205).
    Tolerance per field: max(16 eps of the level, LS_ALLOW[level] x self) on |got - ref| / (|ref| + grain).
    Batched: alpha, slope, curvature of shape (nenv,) with every array of mass / cone carrying the environment axis
    first (scalars mu broadcast); one FieldResult per field ('ls_deriv:slope', 'ls_deriv:curvature') over all
    environments.

        res = metrics.check_line_derivatives(alpha, "kernel", slope=s, curvature=c,
                                             cone=dict(jaref=r, jv=v, D=D, mu=mu, friction=fr))
        assert all(r.ok for r in res), [r.line() for r in res]"""
    a = np.asarray(alpha, dtype=np.float64)
    batched = a.ndim == 1
    nenv = a.shape[0] if batched else 1
    parts = mass if mass is not None else cone
    eps = float(np.finfo(np.float64 if level == "float64" else np.float32).eps)
    worst = {f: (-1.0, 0.0, 0.0, 0) for f in LINE_DERIV_FIELDS}
    given = {"slope": slope, "curvature": curvature}
    for e in range(nenv):
        def pick(v, e=e):
            v = np.asarray(v) if v is not None else None
            return v[e] if (batched and v is not None and v.ndim >= 1 and v.shape[0] == nenv) else v
        sub = {k: pick(v) for k, v in parts.items()}
        r = line_derivative_errors(float(pick(a)), pick(slope), pick(curvature), level,
                                   mass=sub if mass is not None else None, cone=sub if cone is not None else None)
        for f, (er, s32) in r.items():
            tol = max(16.0 * eps, LS_ALLOW.get(level, 8.0) * s32)
            ratio = er / tol if np.isfinite(er) else float("inf")
            if ratio > worst[f][0]:
                worst[f] = (ratio, er, tol, e)
    out = []
    what = "mass term" if mass is not None else "elliptic-cone contact"
    for f in LINE_DERIV_FIELDS:
        if given[f] is None:
            continue
        ratio, er, tol, e = worst[f]
        ok = bool(np.isfinite(er) and er <= tol)
        out.append(FieldResult(f"ls_deriv:{f}", ok, err=float(er), tol=float(tol), floor=0.0, n=nenv,
                               msg=(f"worst in env {e}; " if batched else "") + f"directional derivatives of the {what}: recomputed in float64 with C's formula on the engine's own inputs, scaled by the sum of the absolute terms; "
                                   f"widened by C's formula in {'float64' if level == 'float64' else 'float32'} in other orders and with rounding dither"))
    return out


# --------------------------------------------------------------------------------------------------
# rows: the distance where it inherits upstream rounding (segments.BALL_POS_Q)
# --------------------------------------------------------------------------------------------------

_CONTACT_ROWS = (5, 6, 7)          # mjCNSTR_CONTACT_FRICTIONLESS, _PYRAMIDAL, _ELLIPTIC
_LIMIT_JOINT_ROW = 3


def _contact_dist_rule(mjm, g1, g2, tols, level):
    """(floor, tol) of contact_dist for this geom pair (narrowphase_<pair>, '@mpr' on the libccd path), or None."""
    a, b = seglib._sorted_pair(mjref.geom_pair_types(mjm, int(g1), int(g2)))
    name = f"narrowphase_{a}_{b}"
    keys = [name + "@" + seglib.MPR] if seglib.legacy_ccd(name, mjm) else []
    for k in keys + [name]:
        try:
            return tols.lookup(k, "contact_dist", level)
        except mjref.MissingPiece:
            continue
    return None


def efc_pos_allow(mjm, d, level="float32", tols=None, model=None, ref32=False):
    """Per MuJoCo efc row of d, the absolute allowance on efc_pos / efc_pos_imp on top of the table (0 where there is
    none), and why (segments.BALL_POS_Q):
      contact rows      the pair's contact_dist rule: tol x (|dist| + floor) of narrowphase_<pair> at the level
                        (the row's distance IS its contact's dist)
      ball-joint limit  BALL_POS_Q x eps32 x (1 + angle), angle = C's rotation angle of the joint's quaternion
    float64: none (zeros).  ref32 (kernel against its NumPy reference, both float32): x 2.
    Returns (allow (nefc,), why: list of str per row, '' where none)."""
    n = int(d.nefc)
    allow = np.zeros(n)
    why = [""] * n
    if level == "float64":
        return allow, why
    tols = (tols or Tolerances.load())
    tols = tols.for_model(model) if model is not None else tols
    r = 2.0 if ref32 else 1.0
    for i in range(n):
        tp, k = int(d.efc_type[i]), int(d.efc_id[i])
        if tp in _CONTACT_ROWS and 0 <= k < int(d.ncon):
            g = d.contact.geom[k]
            rule = _contact_dist_rule(mjm, g[0], g[1], tols, level)
            if rule is not None:
                allow[i] = r * rule[1] * (abs(float(d.contact.dist[k])) + rule[0])
                why[i] = f"contact_dist rule of contact {k}"
        elif tp == _LIMIT_JOINT_ROW and int(mjm.jnt_type[k]) == int(mjref.mujoco.mjtJoint.mjJNT_BALL):
            adr = int(mjm.jnt_qposadr[k])
            ang = float(mjref._ball_angle(np.asarray(d.qpos[adr:adr + 4]), np.float64))
            allow[i] = r * seglib.BALL_POS_Q * EPS32 * (1.0 + ang)
            why[i] = f"rotation angle of ball joint {k} ({ang:.4g})"
    return allow, why


def check_efc_pos(mjm, d, got, key, tols, level="float32", model=None, rows=None, want=None, field="efc_pos",
                  ref32=False):
    """For tests of rows whose distance comes out of upstream arithmetic (collision and assembly fused:
    a contact row inherits its contact's dist; a ball joint's limit row: range minus an angle): efc_pos or
    efc_pos_imp of ONE environment, each value within max(table, efc_pos_allow) of the reference.
    mjm, d: MuJoCo's model and MjData of this environment after mj_makeConstraint (the input rounded to float32 for a
    float32 / kernel run: C on the rounded input).  got: the engine's values; rows: the MuJoCo efc row of each value
    (None: d's row order, all nefc).  want: the reference values (None: d's own efc_pos, or efc_pos - efc_margin for
    efc_pos_imp); for a kernel against its NumPy reference pass the reference's values and ref32=True.  key, tols,
    model: the segment's table row (constraint_assemble, constraint_limit_joint, ...).  Returns one FieldResult
    ('rows:efc_pos'); err is the largest |got - want| over the allowed absolute error, tol 1.

        res = metrics.check_efc_pos(mjm, d32, pos[rows_e], "constraint_assemble", metrics.Tolerances.load(), "kernel",
                                    model="boxstack", rows=c_rows)
        assert res.ok, res.line()"""
    if model is not None:
        tols = tols.for_model(model)
    r = np.arange(int(d.nefc)) if rows is None else np.asarray(rows, dtype=int)
    if want is None:
        base = np.asarray(d.efc_pos, dtype=np.float64)
        if field == "efc_pos_imp":
            base = base - np.asarray(d.efc_margin, dtype=np.float64)
        want = base[r]
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    if g.shape != want.shape:
        return FieldResult(f"rows:{field}", False, kind="structure", msg=f"wrong shape: expected {want.shape}, got {g.shape}")
    floor, tol = tols.lookup(key, field, level)
    allow, why = efc_pos_allow(mjm, d, level, tols, None, ref32)
    lim = np.maximum(tol * (np.abs(want) + floor), allow[r])
    err = np.abs(g - want) / np.maximum(lim, np.finfo(np.float64).tiny)
    err = np.where(np.isfinite(g), err, np.inf)
    w = int(np.argmax(err)) if err.size else 0
    used = sorted({why[int(r[i])] for i in range(len(r)) if allow[int(r[i])] > tol * (abs(want[i]) + floor)} - {""})
    msg = "table " + f"{tol:.3g} (floor {floor:.3g})" + ("; widened: " + ", ".join(used[:4]) if used else "")
    ok = bool(err.size == 0 or np.max(err) <= 1.0)
    return FieldResult(f"rows:{field}", ok, err=float(err.max()) if err.size else 0.0, tol=1.0, floor=floor,
                       n=int(err.size), worst=(w,) if err.size else None, got=float(g[w]) if err.size else None,
                       want=float(want[w]) if err.size else None, msg=msg)


SOLVE_FIELDS = ("qacc", "efc_force", "qfrc_constraint")


def solve_errors(mjm, d, qacc=None, efc_force=None, qfrc_constraint=None, rows=None, level="float32", floors=None,
                 newton=None):
    """Scaled errors of a whole solver segment's output on ONE environment against MuJoCo C on the same input, and
    the runner's own per-case widening of it (runner.ALLOW "solve32" / "solve64") computed for this one input --
    for tests of a multi-round solve that is not a runner case.

    mjm: the model with the operating point (iterations, tolerance, ls_iterations, solver); d: the MjData the solver
    starts from (after mj_fwdAcceleration, as the engine got it: rounded to float32 for a float32 run).  The reference
    is mj_fwdConstraint on a copy of d.  Errors: |got - ref| / (|ref| + floor), floors {field: floor}; efc_force in
    the engine's row order with rows = the MuJoCo efc row of each value (None: MuJoCo's order).
    Allowance: MuJoCo's own solver loop (solver32.solve) in the level's dtype in the four orders of
    segments.SOLVE32_ORDERS, and at float32 also in four orders of a compiled kernel (segments.SOLVE32_SUMS: trees,
    lane accumulators, Cholesky solves), its forces from its own qacc in that dtype
    (mjref.constraint_force_arith), against the same reference.  At float64 only a budget-bound solve (tolerance 0)
    gets one, as in the runner.
    Returns {field: (error, allowance)} for the fields given."""
    import copy

    import mujoco

    from tests.support.mujoco_reference import solver32

    floors = floors or {}
    o = mjm.opt
    if newton is None:
        newton = int(o.solver) == int(mujoco.mjtSolver.mjSOL_NEWTON)
    with mjref.unblocked():
        ref = copy.copy(d)
        mujoco.mj_fwdConstraint(mjm, ref)
        r_rows = np.arange(int(ref.nefc)) if rows is None else np.asarray(rows, dtype=int)
        want = {"qacc": np.array(ref.qacc), "efc_force": np.array(ref.efc_force)[r_rows],
                "qfrc_constraint": np.array(ref.qfrc_constraint)}
        got = {"qacc": qacc, "efc_force": efc_force, "qfrc_constraint": qfrc_constraint}

        def err(f, v):
            v = np.asarray(v, dtype=np.float64).reshape(-1)
            if v.shape != want[f].shape:
                return float("inf")
            e = np.abs(v - want[f]) / (np.abs(want[f]) + floors.get(f, 1.0))
            return float(np.max(np.where(np.isfinite(v), e, np.inf))) if e.size else 0.0

        allow = {f: 0.0 for f in SOLVE_FIELDS}
        dt = np.float64 if level == "float64" else np.float32
        if int(d.nefc) and (dt is np.float32 or float(o.tolerance) == 0):
            for order in (seglib.SOLVE32_FLOAT32 if dt is np.float32 else seglib.SOLVE32_ORDERS):
                p = solver32.Problem(mjm, d, dt)
                perm = solver32._permute(p, order)
                r = solver32.solve(p, newton, float(o.tolerance), int(o.iterations), int(o.ls_iterations),
                                   float(o.ls_tolerance))
                di = copy.copy(d)
                q = np.empty(p.nv)
                q[perm] = r["qacc"]
                di.qacc[:] = q
                mjref.constraint_force_arith(mjm, di, dt)
                mine = {"qacc": np.array(di.qacc), "efc_force": np.array(di.efc_force)[r_rows],
                        "qfrc_constraint": np.array(di.qfrc_constraint)}
                for f in SOLVE_FIELDS:
                    allow[f] = max(allow[f], err(f, mine[f]))
    return {f: (err(f, got[f]), allow[f]) for f in SOLVE_FIELDS if got[f] is not None}


def check_solve(mjm, d, key, tols, level="float32", model=None, qacc=None, efc_force=None, qfrc_constraint=None,
                rows=None, newton=None):
    """For tests of a whole solver segment (several rounds) on an input that is not a runner case:
    the output of ONE environment against MuJoCo C on the same input, by the runner's own rule for solve_cg /
    solve_newton -- the table's tolerance widened to 8 x what MuJoCo's own loop in the level's dtype gets on this
    input in four summation orders (solve_errors; at float32 and kernel also four orders of a compiled kernel,
    segments.SOLVE32_SUMS: trees, lane accumulators, Cholesky solves).  level "kernel" is assessed exactly as
    "float32" (table and 8 x): against MuJoCo a kernel is one more float32 implementation; the kernel level's 4 x
    is for a kernel against its NumPy reference and for two runs of one implementation (runner.ALLOW), never
    against C (measured: a reference and its kernel both 6.3 x C's own spread on boxstack, two rounds, from where
    the second line search stops).  A float32
    solve of a few rounds drifts from C far beyond the table's 16 eps (boxstack, 2 rounds: C's own float32 loop
    3.6e-4 on qacc) because every round's direction carries the cancellation of grad and the conjugate term
    (cg_direction_errors); the rounds themselves are assessed by check_line_search, check_line_update and
    check_cg_direction / check_newton_direction.  key: 'solve_cg@training', ...  Returns a FieldResult per field given
    ('solve:qacc', ...); all must be ok.

        res = metrics.check_solve(mjm, d32, "solve_cg@training", metrics.Tolerances.load(), "float32",
                                  model="boxstack", qacc=q, efc_force=f, qfrc_constraint=qc, rows=rows)
        assert all(r.ok for r in res), [r.line() for r in res]

    This follows C's trajectory: it holds only an engine whose line search stops where C's PrimalSearch stops.  An
    engine with another correct line search (for one, the runner's lsexact) is assessed by check_solve_outcome, the
    runner's outcome rule on the same arguments (measured: a reference 0.169 off C's 8-round exit on humanoid, 4.1e-5
    of the reducible cost short of it)."""
    if model is not None:
        tols = tols.for_model(model)
    if level == "kernel":
        level = "float32"   # against MuJoCo: the float32 rule; 4 x is for a kernel against its reference only
    floors, table = {}, {}
    for f in SOLVE_FIELDS:
        floors[f], table[f] = tols.lookup(key, f, level)
    out = []
    for f, (err, allow) in solve_errors(mjm, d, qacc, efc_force, qfrc_constraint, rows, level, floors,
                                        newton).items():
        tol = max(table[f], LS_ALLOW.get(level, 8.0) * allow)
        ok = bool(np.isfinite(err) and err <= tol)
        msg = (f"against MuJoCo C on the same input; C's own solver loop in {'float64' if level == 'float64' else 'float32'} "
               f"differs by at most {allow:.3g} over {'four' if level == 'float64' else 'eight'} summation orders (table {table[f]:.3g})")
        out.append(FieldResult(f"solve:{f}", ok, err=float(err), tol=float(tol), floor=floors[f], n=1, msg=msg))
    return out


def solver_case(mjm, d, key, model="custom"):
    """A one-environment runner case of solve_cg / solve_newton (runner.build_case's solver part) on a test's own
    input: mjm with the test's operating point, d an MjData after mj_fwdAcceleration (rounded to float32 for a
    float32 run).  The reference answer is MuJoCo's converged Newton (segments.REFERENCE_SOLVER); MuJoCo's own
    solver with the same options and budget fixes converged / budget / gap as in the runner."""
    import copy

    import mujoco

    from tests.support.mujoco_reference import runner

    name, _, variant = key.partition("@")
    seg = seglib.get(name)
    opts = dict(seg.opt)
    if variant:
        opts.update(seg.variants[variant])
    mjm_e = mjref.with_options(mjm, opts)
    mjm_r = mjref.with_options(mjm_e, seg.ref_opt)
    with mjref.unblocked():
        t = copy.copy(d)
        mujoco.mj_fwdConstraint(mjm_e, t)
        r = copy.copy(d)
        aux = seg.compute(mjm_r, r, {"nstep": 1})
        snap = runner.snapshot(seg, mjm_r, r, aux)
        ref_d = mjref.solver_diagnostics(mjm_r, r, r.qacc)
        own_d = mjref.solver_diagnostics(mjm_r, r, t.qacc)
        snap["ref_cost"] = ref_d["cost"]
        snap["base_cost"] = max(own_d["cost"], ref_d["cost"])
        snap["base_grad"] = max(own_d["grad"], ref_d["grad"])
        snap["converged"] = bool(mjm_e.opt.tolerance > 0 and (t.nefc == 0 or int(t.solver_niter[0]) < int(mjm_e.opt.iterations)))
        snap["fixed"] = runner.fixed_budget(mjm_e)
        snap["budget"] = snap["fixed"] or not snap["converged"]
        if snap["budget"]:
            start = mjref.solver_diagnostics(mjm_r, r, r.qacc_smooth)["cost"]
            if not mjm_e.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_WARMSTART):
                start = min(start, mjref.solver_diagnostics(mjm_r, r, r.qacc_warmstart)["cost"])
            snap["gap"] = max(start - ref_d["cost"], 0.0)
        snap["reset"] = False
        i = copy.copy(d)
        mjref.scrub(i, seg.scrub)
    return runner.Case(seg, key, model, "", variant or None, 1, 0, 0, 1, mjm_e, mjm_r, [i], [snap], {})


def check_solve_outcome(mjm, d, key, tols, level="float32", model=None, qacc=None, efc_force=None,
                        qfrc_constraint=None, rows=None):
    """For tests of a whole solver segment on an input that is not a runner case: the runner's OWN rule for
    solve_cg / solve_newton (runner.compare, segments._solver's note), on one
    environment.  check_solve compares with MuJoCo's exit in the same mode and budget; the runner does
    not, and neither does this:
      qacc             against MuJoCo's converged Newton (segments.REFERENCE_SOLVER), only where MuJoCo's own solver
                       with the same options converges within its iterations; a budget-bound solve (training:
                       tolerance 0; or MuJoCo itself runs out of iterations) is not compared elementwise
      efc_force, qfrc_constraint   the forces that belong to the engine's OWN qacc (mjref.solver_diagnostics)
      solver_cost      MuJoCo's cost of the engine's qacc: converged -- not above MuJoCo's own; budget-bound -- the
                       decrease from the start (the cheaper of qacc_warmstart, qacc_smooth) that the engine falls
                       short of MuJoCo's in the same budget, over the decrease there is to get
      solver_grad      float64 converged solves only
    every tolerance with the runner's per-case widening (runner.case_tolerances: exact, perturb, lsexact, round,
    arith, solve32, solve64 as runner.ALLOW gives them for the level).  level "kernel" is assessed as "float32"
    (against MuJoCo a kernel is one more float32 implementation).  mjm: the model with the operating point; d: the
    MjData the solver starts from (after mj_fwdAcceleration; for a float32 run rounded to float32).  efc_force in the
    engine's row order with rows = the MuJoCo efc row of each value (None: MuJoCo's order).  key: 'solve_cg@training',
    ...  Returns a FieldResult per check ('outcome:qacc', ...); all must be ok.

        res = metrics.check_solve_outcome(mjm, d, "solve_cg@training", metrics.Tolerances.load(), "float32",
                                          model="humanoid", qacc=q, efc_force=f, qfrc_constraint=qc, rows=rows)
        assert all(r.ok for r in res), [r.line() for r in res]"""
    from tests.support.mujoco_reference import runner

    if level == "kernel":
        level = "float32"
    case = solver_case(mjm, d, key, model or "custom")
    ct = runner.case_tolerances(case, tols, level).for_model(case.model)
    snap = case.expected[0]
    out = []
    q = None if qacc is None else np.asarray(qacc, dtype=np.float64).reshape(-1)
    if q is None or q.shape != (case.mjm_r.nv,) or not np.isfinite(q).all():
        return [FieldResult("outcome:qacc", False, kind="structure", msg="qacc is missing, has the wrong shape or is not finite")]
    with mjref.unblocked():
        diag = mjref.solver_diagnostics(case.mjm_r, snap["d"], q)
    if snap["converged"]:
        floor, tol = ct.lookup(key, "qacc", level)
        r = check_array("qacc", q[None], snap["dense"]["qacc"][None], floor, tol, np.float64)
        r.field, r.msg = "outcome:qacc", "MuJoCo with the same settings converges within its iterations: compared elementwise with the converged Newton"
        out.append(r)
    else:
        out.append(FieldResult("outcome:qacc", True, n=0, msg="budget-bound (training, or MuJoCo itself does not converge): qacc is not compared elementwise, see the cost"))
    if qfrc_constraint is not None:
        floor, tol = ct.lookup(key, "qfrc_constraint", level)
        r = check_array("qfrc_constraint", np.asarray(qfrc_constraint, dtype=np.float64).reshape(1, -1),
                        diag["qfrc_constraint"][None], floor, tol, np.float64)
        r.field, r.msg = "outcome:qfrc_constraint", "against the forces that belong to the engine's own qacc"
        out.append(r)
    if efc_force is not None:
        want = diag["efc_force"] if rows is None else diag["efc_force"][np.asarray(rows, dtype=int)]
        floor, tol = ct.lookup(key, "efc_force", level)
        r = check_array("efc_force", np.asarray(efc_force, dtype=np.float64).reshape(1, -1), want[None], floor, tol,
                        np.float64)
        r.field, r.msg = "outcome:efc_force", "against the row forces that belong to the engine's own qacc"
        out.append(r)
    base_c = snap["gap"] if snap.get("budget") else snap["ref_cost"]
    exc_c = max(diag["cost"] - snap["base_cost"], 0.0)
    floor, tol = ct.lookup(key, "solver_cost", level)
    r = check_array("solver_cost", np.array([base_c + exc_c]), np.array([base_c]), floor, tol, np.float64)
    r.field = "outcome:solver_cost"
    r.msg = (f"{'cost decrease short of MuJoCo in the same number of iterations / decrease available' if snap.get('budget') else 'cost not above MuJoCo'}: "
             f"engine {diag['cost']:.9g}, MuJoCo with the same settings {snap['base_cost']:.9g}, converged {snap['ref_cost']:.9g}")
    out.append(r)
    if level == "float64" and not snap.get("budget"):
        floor, tol = ct.lookup(key, "solver_grad", level)
        r = check_array("solver_grad", np.array([snap["base_grad"] + max(diag["grad"] - snap["base_grad"], 0.0)]),
                        np.array([snap["base_grad"]]), floor, tol, np.float64)
        r.field = "outcome:solver_grad"
        out.append(r)
    return out


NEWTON_DIRECTION_FIELDS = (("search", "qacc"), ("Mgrad", "qacc"), ("grad", "qfrc_constraint"))   # field, table row
NEWTON_DITHERS = (1, 2, 3, 4)


def newton_direction_errors(mjm, d, qacc, search=None, grad=None, Mgrad=None, level="float32", floors=None,
                            Ma=None, Jaref=None, rows=None, state=None):
    """Scaled errors of one Newton direction at the engine's OWN point qacc.

    MuJoCo 4.1.0's Newton direction (engine_solver.c mj_solPrimal: the constraint update, grad = Ma - qfrc_smooth -
    J'f, H = M + J' D_quad J + cone blocks, mju_cholFactor, mju_cholSolve, search = -Mgrad) is recomputed in float64
    (solver32.newton_update) at the engine's qacc, one environment, model dof order; the engine's search / grad /
    Mgrad (= H^-1 grad = -search) are compared with it elementwise, |got - ref| / (|ref| + floor), floors:
    {field: floor} (the table's qacc / qfrc_constraint floors).
    Ma, Jaref: the engine's own values at qacc when it carries them incrementally (MuJoCo does); rows: for a Jaref in
    the engine's own row layout, the MuJoCo efc row of each value (padding left out; rows not listed start from
    J qacc - aref).  state: the engine's active set per MuJoCo efc row (solver32 constants; QUAD = 1 is quadratic) --
    given, H is built from it where the float64 update is not sure of the row: |Jaref| within 8 eps32 (|J| |qacc| +
    |aref|) of a kink (0 for unilateral rows, +-R f for friction loss); elsewhere the reference keeps its own state.
    Allowance ("self32"): the same direction in the level's dtype (float32 for float32 and kernel, float64 for
    float64) at the same inputs, against the same reference, in the four summation orders of segments.SOLVE32_ORDERS
    and in C's order with the rounding dither of solver32.newton_update (seeds NEWTON_DITHERS; its dither of H also
    covers the rank-1 update history of C's factor, solver32.NEWTON_HISTORY): what C's own arithmetic gets on these
    inputs.  Returns {field: (error, self32)} for the fields given."""
    from tests.support.mujoco_reference import solver32

    floors = floors or {}
    got = {"search": search, "grad": grad, "Mgrad": Mgrad}
    p64 = solver32.Problem(mjm, d, np.float64)
    q = np.asarray(qacc, dtype=np.float64).reshape(-1)
    if Jaref is not None:
        j = p64.J @ q - p64.aref
        r = np.arange(len(j)) if rows is None else np.asarray(rows, dtype=int)
        j[r] = np.asarray(Jaref, dtype=np.float64).reshape(-1)[:len(r)]
        Jaref = j
    start = {"Ma": Ma, "Jaref": Jaref}
    hs = None
    if state is not None:
        jar = p64.J @ q - p64.aref if Jaref is None else Jaref
        own = p64.update(jar)[1]
        band = 8.0 * float(np.finfo(np.float32).eps) * (np.abs(p64.J) @ np.abs(q) + np.abs(p64.aref))
        kink = np.zeros(p64.nefc)
        f = slice(p64.ne, p64.ne + p64.nf)
        kink[f] = (p64.R * p64.floss)[f]
        rule = np.zeros(p64.nefc, bool)
        rule[f] = True
        rule[p64.uni] = True
        unsure = rule & (np.abs(np.abs(jar) - kink) <= band)
        hs = np.where(unsure, np.asarray(state).reshape(-1)[:p64.nefc], own).astype(np.int8)
    ref = solver32.newton_update(p64, q, state=hs, **start)

    def err(f, v):
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        if v.shape != ref[f].shape:
            return float("inf")
        e = np.abs(v - ref[f]) / (np.abs(ref[f]) + floors.get(f, 1.0))
        return float(np.max(np.where(np.isfinite(v), e, np.inf))) if e.size else 0.0

    dt = np.float64 if level == "float64" else np.float32
    self32 = {f: 0.0 for f in got}
    for order, dither in [(o, None) for o in seglib.SOLVE32_ORDERS] + [(False, k) for k in NEWTON_DITHERS]:
        p = solver32.Problem(mjm, d, dt)
        perm = solver32._permute(p, order)
        r = solver32.newton_update(p, q, perm=perm, dither=dither, state=hs, **start)
        for f in got:
            self32[f] = max(self32[f], err(f, r[f]))
    return {f: (err(f, got[f]), self32[f]) for f, _ in NEWTON_DIRECTION_FIELDS if got[f] is not None}


def check_newton_direction(mjm, d, qacc, key, tols, level="float32", model=None, search=None, grad=None, Mgrad=None,
                           Ma=None, Jaref=None, rows=None, state=None):
    """For engine tests of a Newton iteration: the Newton
    direction, gradient and H^-1 grad of ONE environment, assessed at the engine's own point qacc
    (newton_direction_errors).  Not compared with a dense float64 solve at 16 eps: the Newton Hessian of a real model
    is ill conditioned (humanoid: cond(H) up to 4e4; arm 4e6), and C's own float32 mju_cholFactor / mju_cholSolve /
    mju_cholUpdate on the same inputs is already 9e-6 to 3e-3 away from float64 on humanoid's qacc scale.
    key: the solver key
    ('solve_newton@validation', ...); tols: metrics.Tolerances (only the floors of the table's rows are used: search,
    Mgrad on qacc's, grad on qfrc_constraint's).  Tolerance per field: max(16 eps of the level, LS_ALLOW[level] x the
    field's self32; at float64 never above the table's float64 tolerance of the row).  Returns a FieldResult per field
    given ('newton:search', ...); all must be ok.  The equation
    itself (backward error of H p = -g on the engine's own H, g) stays the engine's own check; the step after it is
    check_line_search, qacc / Ma / Jaref check_line_update.

        res = metrics.check_newton_direction(mjm, d, qacc_k, "solve_newton@validation", tols, "float32",
                                             model="humanoid", search=p_k, grad=g_k)
        assert all(r.ok for r in res), [r.line() for r in res]"""
    if model is not None:
        tols = tols.for_model(model)
    table = dict(NEWTON_DIRECTION_FIELDS)
    floors = {f: tols.lookup(key, table[f], level)[0] for f in table}
    eps = float(np.finfo(np.float64 if level == "float64" else np.float32).eps)
    out = []
    for f, (err, s32) in newton_direction_errors(mjm, d, qacc, search, grad, Mgrad, level, floors, Ma, Jaref, rows,
                                                 state).items():
        tol = max(16.0 * eps, LS_ALLOW.get(level, 8.0) * s32)
        if level == "float64":
            # float64 is never widened past the table's row (qacc 1e-9): C's own float64 loop stays 25 x under it
            tol = max(16.0 * eps, min(tol, tols.lookup(key, table[f], level)[1]))
        ok = bool(np.isfinite(err) and err <= tol)
        msg = (f"Newton direction recomputed in float64 (Cholesky) at the engine's own point; C's own step in "
               f"{'float64' if level == 'float64' else 'float32'} differs by at most {s32:.3g} over summation orders and rounding dither")
        out.append(FieldResult(f"newton:{f}", ok, err=float(err), tol=float(tol), floor=floors[f], n=1, msg=msg))
    return out


CG_DIRECTION_FIELDS = (("search", "qacc"), ("Mgrad", "qacc"), ("grad", "qfrc_constraint"),
                       ("Jv", "Jaref"))   # field, table row (the floor)
CG_DITHERS = (1, 2, 3, 4)


def cg_direction_errors(mjm, d, qacc0, search0, grad0, Mgrad0, alpha, search=None, grad=None, Mgrad=None,
                        level="float32", floors=None, Ma0=None, Jaref0=None, rows=None, Jv=None):
    """Scaled errors of one CG update at the engine's OWN step alpha.

    The new direction -M^-1 grad + beta search0 (Hager-Zhang, MuJoCo 4.1.0 engine_solver.c) is recomputed in float64
    (solver32.cg_update) from the engine's inputs qacc0, search0, grad0, Mgrad0 (one environment, model dof order)
    and the step alpha the engine accepted; the engine's search / grad / Mgrad are compared with it elementwise,
    |got - ref| / (|ref| + floor), floors: {field: floor} (the table's qacc / qfrc_constraint floors).
    Ma0, Jaref0: the engine's own start values of Ma and Jaref (it advances them incrementally, as MuJoCo does, and
    over iterations they drift from M qacc0, J qacc0 - aref); given, the reference and the allowance start from them.
    rows: for a Jaref0 in the engine's own row layout, the MuJoCo efc row of each value (padding left out by the
    caller; rows not listed start from J qacc0 - aref).
    Allowance ("self32"): the same update in the level's dtype (float32 for float32 and kernel, float64 for float64)
    at the same alpha, against the same reference, in the four summation orders of segments.SOLVE32_ORDERS and in C's
    order with the rounding dither of solver32.cg_update (seeds CG_DITHERS): what C's own arithmetic gets on these
    inputs.  alpha == 0: MuJoCo leaves the loop there (no new direction); nothing is assessed.
    search0 None: the FIRST direction, at the start point qacc0 the engine selected (mj_solPrimal before
    its loop: grad at qacc0, search = -M^-1 grad); grad0, Mgrad0, alpha are not used.
    Jv: the row rate J search of the new direction (what the next line search reads), in MuJoCo's efc row order or,
    with rows, one value per entry of rows; compared with J search of the float64 reference, floors["Jv"].
    Returns {field: (error, self32)} for the fields given."""
    from tests.support.mujoco_reference import solver32

    floors = floors or {}
    got = {"search": search, "grad": grad, "Mgrad": Mgrad, "Jv": Jv}
    p64 = solver32.Problem(mjm, d, np.float64)
    if Jaref0 is not None:
        j = p64.J @ np.asarray(qacc0, dtype=np.float64) - p64.aref
        r = np.arange(len(j)) if rows is None else np.asarray(rows, dtype=int)
        j[r] = np.asarray(Jaref0, dtype=np.float64).reshape(-1)[:len(r)]
        Jaref0 = j
    start = {"Ma0": Ma0, "Jaref0": Jaref0}
    ref = solver32.cg_update(p64, qacc0, search0, grad0, Mgrad0, alpha, **start)
    if ref is None:
        return {f: (0.0, 0.0) for f, _ in CG_DIRECTION_FIELDS if got[f] is not None}
    jrows = np.arange(p64.nefc) if rows is None else np.asarray(rows, dtype=int)
    if got["Jv"] is not None:
        got["Jv"] = np.asarray(got["Jv"], dtype=np.float64).reshape(-1)[:len(jrows)]

    def pick(f, r):
        return np.asarray(r[f], dtype=np.float64)[jrows] if f == "Jv" else r[f]

    ref = dict(ref, Jv=pick("Jv", ref))

    def err(f, v):
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        if v.shape != ref[f].shape:
            return float("inf")
        e = np.abs(v - ref[f]) / (np.abs(ref[f]) + floors.get(f, 1.0))
        return float(np.max(np.where(np.isfinite(v), e, np.inf))) if e.size else 0.0

    dt = np.float64 if level == "float64" else np.float32
    self32 = {f: 0.0 for f in got}
    for order, dither in [(o, None) for o in seglib.SOLVE32_ORDERS] + [(False, k) for k in CG_DITHERS]:
        p = solver32.Problem(mjm, d, dt)
        perm = solver32._permute(p, order)
        r = solver32.cg_update(p, qacc0, search0, grad0, Mgrad0, alpha, perm=perm, dither=dither, **start)
        if r is None:
            continue
        for f in got:
            self32[f] = max(self32[f], err(f, pick(f, r)))
    return {f: (err(f, got[f]), self32[f]) for f, _ in CG_DIRECTION_FIELDS if got[f] is not None}


def check_cg_direction(mjm, d, qacc0, search0, grad0, Mgrad0, alpha, key, tols, level="float32", model=None,
                       search=None, grad=None, Mgrad=None, Ma0=None, Jaref0=None, rows=None, Jv=None):
    """For engine tests of a CG iteration: the new direction, gradient and
    preconditioned gradient of ONE environment, assessed at the step the engine itself accepted (cg_direction_errors).
    Not compared with a reference that took its own step or rounded otherwise: grad = Ma - qfrc_smooth - J'f cancels,
    M^-1 amplifies it, and C's own float32 update from the same inputs is already 1e-6 to 1e-3 away from float64 on
    the qacc scale.  key: the solver key ('solve_cg@training', ...); tols: metrics.Tolerances
    (only the floors of the table's rows are used: search, Mgrad on qacc's, grad on qfrc_constraint's; the rows'
    tolerances are for whole solves).  Tolerance per field: max(16 eps of the level, LS_ALLOW[level] x the field's
    self32).  Returns a FieldResult per field given ('cg:search', ...); all must be ok.  Assess the step itself with
    check_line_search, qacc / Ma / Jaref with check_line_update.

        res = metrics.check_cg_direction(mjm, d, q0, s0, g0, mg0, alpha_k, "solve_cg@training", tols, "kernel",
                                         model="boxstack", search=s_k, grad=g_k, Mgrad=mg_k, Ma0=Ma0, Jaref0=Jaref0)
        assert all(r.ok for r in res), [r.line() for r in res]

    The FIRST direction (the CG entry, before the first line search): search0 = None, at the start
    point qacc0 the engine selected (check the selection itself exactly: it is the cheaper of qacc_warmstart and
    qacc_smooth); grad0, Mgrad0, alpha are ignored (pass None, None, 0).  Jv (J search, the first line search's row
    rate) is assessed the same way, on Jaref's floor:

        res = metrics.check_cg_direction(mjm, d, q_start, None, None, None, 0.0, "solve_cg@training", tols, "kernel",
                                         model="boxstack", search=s, Jv=jv_rows, rows=rows)"""
    if model is not None:
        tols = tols.for_model(model)
    table = dict(CG_DIRECTION_FIELDS)
    floors = {f: tols.lookup(key, table[f], level)[0] for f in table}
    eps = float(np.finfo(np.float64 if level == "float64" else np.float32).eps)
    out = []
    for f, (err, s32) in cg_direction_errors(mjm, d, qacc0, search0, grad0, Mgrad0, alpha, search, grad, Mgrad,
                                             level, floors, Ma0, Jaref0, rows, Jv).items():
        tol = max(16.0 * eps, LS_ALLOW.get(level, 8.0) * s32)
        ok = bool(np.isfinite(err) and err <= tol)
        how = ("first direction -M^-1 grad recomputed in float64 at the start point the engine selected" if search0 is None else
               f"Hager-Zhang direction recomputed in float64 at the engine's own step {float(alpha):.9g}")
        msg = (f"{how}; C's own step in "
               f"{'float64' if level == 'float64' else 'float32'} differs by at most {s32:.3g} over summation orders and rounding dither")
        out.append(FieldResult(f"cg:{f}", ok, err=float(err), tol=float(tol), floor=floors[f], n=1, msg=msg))
    return out


# --------------------------------------------------------------------------------------------------
# the per-contact 6-D contact force (mj_contactForce)
# --------------------------------------------------------------------------------------------------


def contact_force_terms(mjm, d, i, efc_force=None):
    """mj_contactForce of C's contact i in float64, from C's rows (d.efc_force) or from `efc_force` (rows in C's
    efc order, e.g. the engine's own solver output put back into C's rows), and S (6,): per component, the sum of the
    magnitudes that component adds (pyramidal: normal sum |r_j| + |adhesion|, tangent k (|r[2k-2]| + |r[2k-1]|) |mu|;
    elliptic and frictionless: |r_k|, plus |adhesion| on the normal; 0 for components the contact does not have).
    Returns (force (6,), S (6,)); zeros for a contact without rows (efc_address < 0)."""
    import mujoco
    force, S = np.zeros(6), np.zeros(6)
    if i < 0 or i >= d.ncon or d.contact[i].efc_address < 0:
        return force, S
    con = d.contact[i]
    rows_all = np.asarray(d.efc_force if efc_force is None else efc_force, dtype=np.float64).ravel()
    dim = int(con.dim)
    pyr = int(mjm.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL) and dim > 1
    width = 2 * (dim - 1) if pyr else dim
    r = rows_all[con.efc_address:con.efc_address + width]
    mu = np.asarray(con.friction, dtype=np.float64)
    adh = float(getattr(con, "adhesion", 0.0))
    if pyr:
        force[0] = 0.0
        for v in r:
            force[0] += v
        S[0] = float(np.abs(r).sum())
        for k in range(dim - 1):
            force[k + 1] = (r[2 * k] - r[2 * k + 1]) * mu[k]
            S[k + 1] = (abs(r[2 * k]) + abs(r[2 * k + 1])) * abs(mu[k])
    else:
        force[:dim] = r
        S[:dim] = np.abs(r)
    force[0] -= adh
    S[0] += abs(adh)
    return force, S


def contact_force_error(got, want, S):
    """Largest |got - want| / S over the six components (0 where both are exactly equal; S = 0 and a difference:
    inf).  In absolute numbers; divide by eps to compare with segments.CFORCE_Q."""
    got, want, S = (np.asarray(x, dtype=np.float64).ravel() for x in (got, want, S))
    diff = np.abs(got - want)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(diff == 0, 0.0, diff / S)
    return float(np.max(e, initial=0.0))


def contact_force_tol(level, ref32=False):
    """segments.CFORCE_Q[level] x eps of the level (x BOUNDARY_REF32 when the reference is itself float32)."""
    eps = EPS64 if level == "float64" else EPS32
    return seglib.CFORCE_Q[level] * eps * (seglib.BOUNDARY_REF32 if ref32 else 1.0)


def check_contact_force(mjm, d, got, level, ids=None, efc_force=None, ref32=False):
    """For engine tests of the per-contact 6-D contact force decoded from solver rows
    (MuJoCo 4.1.0 mj_contactForce).  d: C's MjData after the solve (contacts and efc rows are C's).  got: (n, 6), the
    engine's force for C's contacts `ids` (default: every contact with rows, efc_address >= 0, in C's order), any
    float dtype.  efc_force: optional rows in C's efc order to decode instead of d.efc_force (to check the decoder
    alone on the rows the engine actually had).  The reference is mj_contactForce in float64 on those rows
    (contact_force_terms); the error of each component is |got - want| / S, S the sum of the magnitudes that
    component adds, and must be <= segments.CFORCE_Q[level] x eps of the level (contact_force_tol).  float32 and
    kernel are the same number; float64 has its own (C itself under another order).  A component the contact does not
    have must be exactly 0.  Returns one FieldResult ('contact_force').

        res = metrics.check_contact_force(mjm, d, got, "float32")
        assert res.ok, res.line()"""
    if ids is None:
        ids = [i for i in range(d.ncon) if d.contact[i].efc_address >= 0]
    got = np.asarray(got)
    if got.shape != (len(ids), 6):
        return FieldResult("contact_force", False, kind="structure",
                           msg=f"wrong shape: expected {(len(ids), 6)}, got {got.shape}")
    if not np.isfinite(got).all():
        return FieldResult("contact_force", False, err=float("inf"), msg="NaN or Inf present")
    tol = contact_force_tol(level, ref32)
    worst, wi, wg, ww = 0.0, None, None, None
    for k, i in enumerate(ids):
        want, S = contact_force_terms(mjm, d, int(i), efc_force)
        e = contact_force_error(got[k], want, S)
        if e > worst or wi is None:
            c = int(np.argmax(np.abs(np.asarray(got[k], dtype=np.float64) - want)))
            worst, wi, wg, ww = e, (k, c), float(got[k][c]), float(want[c])
    return FieldResult("contact_force", bool(worst <= tol), err=float(worst), tol=float(tol), n=6 * len(ids),
                       worst=wi, got=wg, want=ww,
                       msg="error scaled by S, the sum of the absolute terms the component adds (reference: mj_contactForce in float64)")


def boundary_bit(mjm, geom, want, got, includemargin, level, ref32=False):
    """The detection-boundary rule for ONE local validity bit (a per-prism or per-slot record before any filtering or
    capacity cut).  want, got: (valid, dist, pos) of the reference
    (C's contact from that prism or slot, or its absence) and of the engine's record.  Equal bits: (True, None).
    Different bits: the side that has the contact gives its own dist and pos (C's for a contact only C has, the
    engine's for one only the engine has), and boundary_reason decides: (True, 'margin' | 'margin64') when it is
    within the band of includemargin, else (False, None).  A side without the contact may pass dist / pos as None.

        ok, why = metrics.boundary_bit(mjm, (g_hfield, g_capsule), (c_valid, c_dist, c_pos),
                                       (bool(rec.valid[e]), float(rec.dist[e]), rec.pos[e]), 0.0, "float32")
        assert ok, ...

    Keep cases beyond the band in the same test (separated and penetrating by more than the band) so that a bit that
    is always True or always False still fails."""
    wv, gv = bool(want[0]), bool(got[0])
    if wv == gv:
        return True, None
    dist, pos = (want[1], want[2]) if wv else (got[1], got[2])
    why = boundary_reason(mjm, geom, dist, includemargin, pos, level, ref32=ref32)
    return (True, why) if why in ("margin", "margin64") else (False, None)
