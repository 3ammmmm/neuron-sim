"""MuJoCo side of the comparison: the reference answer.

What lives here
  * `mj`        -- the real MuJoCo functions, for the comparison code only.
  * the guard   -- every public `mujoco.mj_*` / `mju_*` entry point is replaced by a wrapper.  While an
                   engine segment runs (`with blocked(): ...`) the wrappers refuse to work and log the call.
                   Outside that window they pass through, so the engine's loader keeps working.
  * models      -- short name -> XML files (`index.json` in the model folder of `neuron_sim.assets`).
  * states      -- seeded random states reached by stepping MuJoCo with random controls.
  * exchange    -- MjData -> the "exchange form": plain NumPy arrays under MuJoCo's field names.  This is
                   the form the engine loader's `get_data` must return (described in segments.py).

Reference answer: MuJoCo 4.1.0, float64.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import types
import zlib
from pathlib import Path

import mujoco
import numpy as np

# Folder of the tolerance tables: tests/assets, or the folder named by NEURON_SIM_TEST_ASSETS.
ASSETS_DIR = Path(os.environ.get("NEURON_SIM_TEST_ASSETS") or Path(__file__).resolve().parents[2] / "assets")
HIDDEN_DIR = ASSETS_DIR / "hidden"
MUJOCO_VERSION = "4.1.0"


class MissingPiece(Exception):
    """Something the comparison needs is absent (engine, segment, tool, model, tolerance).  Exit code 2."""


class MujocoBlocked(RuntimeError):
    """Raised when engine code calls MuJoCo while a segment is running."""


# --------------------------------------------------------------------------------------------------
# guard
# --------------------------------------------------------------------------------------------------

mj = types.SimpleNamespace()  # real functions, for the comparison code only
_GUARD = {"blocked": 0, "loader": 0, "violations": [], "installed": False}
_PREFIXES = ("mj_", "mju_", "mjv_", "mjr_", "mjd_")


# What the loader may still call while it converts (put_model, put_data, get_data): format helpers only.
# Without this rule a loader could run mj_forward on the inputs and hand the answers to every segment.
LOADER_ALLOWED = {"mj_fullM", "mj_isSparse", "mj_isPyramidal", "mj_isDual", "mj_id2name", "mj_name2id",
                  "mj_stateSize", "mj_getState", "mj_version", "mj_versionString", "mj_sizeModel"}


def _wrap(name, fn):
    def guarded(*args, **kwargs):
        if _GUARD["blocked"]:
            _GUARD["violations"].append(name)
            raise MujocoBlocked(
                f"mujoco.{name} was called while a segment was running. Engine segments must not call MuJoCo; "
                "only the loader may use it, outside a segment."
            )
        if _GUARD["loader"] and not (name in LOADER_ALLOWED or name.startswith(("mju_", "MjModel."))):
            _GUARD["violations"].append("loader:" + name)
            raise MujocoBlocked(
                f"The loader called mujoco.{name} while converting data. put_model / put_data / get_data may only "
                f"read fields and convert formats ({', '.join(sorted(LOADER_ALLOWED))}, mju_*); MuJoCo must not "
                "compute for the engine."
            )
        return fn(*args, **kwargs)

    guarded.__name__ = name
    guarded.__qualname__ = name
    guarded.__doc__ = getattr(fn, "__doc__", None)
    guarded.__mujoco_guard__ = True
    return guarded


def install_guard():
    """Wrap MuJoCo's computational entry points.  Idempotent.  Must run before `neuron_sim` is imported,
    so that references the engine captures at import time are the wrappers, not the originals."""
    if _GUARD["installed"]:
        return
    import mujoco._functions as _f

    mods = [mujoco, _f]
    try:
        import mujoco.rollout as _r

        mods.append(_r)
    except Exception:  # rollout is optional at run time
        _r = None
    wrappers = {}
    for mod in mods:
        for name, obj in list(vars(mod).items()):
            if name.startswith(_PREFIXES) and callable(obj) and not isinstance(obj, type):
                if getattr(obj, "__mujoco_guard__", False):
                    continue
                if name not in wrappers:
                    setattr(mj, name, obj)
                    wrappers[name] = _wrap(name, obj)
                setattr(mod, name, wrappers[name])
    # model constructors and the rollout entry points
    for cname in ("from_xml_path", "from_xml_string", "from_binary_path"):
        orig = getattr(mujoco.MjModel, cname)
        setattr(mj, "MjModel_" + cname, orig)
        setattr(mujoco.MjModel, cname, staticmethod(_wrap("MjModel." + cname, orig)))
    if _r is not None:
        mj.rollout = _r.rollout
        _r.rollout = _wrap("rollout.rollout", _r.rollout)
        if hasattr(_r, "Rollout"):
            mj.Rollout = _r.Rollout
            _orig_m = _r.Rollout.rollout
            _guarded_m = _wrap("rollout.Rollout.rollout", _orig_m)
            _r.Rollout.rollout = lambda self, *a, **k: _guarded_m(self, *a, **k)
    _GUARD["installed"] = True


@contextlib.contextmanager
def blocked():
    """`with blocked() as log:` -- MuJoCo is unusable inside; `log` lists the calls that were attempted."""
    install_guard()
    start = len(_GUARD["violations"])
    log = []
    _GUARD["blocked"] += 1
    try:
        yield log
    finally:
        _GUARD["blocked"] -= 1
        log.extend(_GUARD["violations"][start:])


@contextlib.contextmanager
def loader_mode():
    """While the engine's loader converts data: only format helpers of MuJoCo are usable."""
    install_guard()
    start = len(_GUARD["violations"])
    log = []
    _GUARD["loader"] += 1
    try:
        yield log
    finally:
        _GUARD["loader"] -= 1
        log.extend(_GUARD["violations"][start:])


@contextlib.contextmanager
def unblocked():
    """For the golden adapters of this package, which compute with MuJoCo by design."""
    saved = _GUARD["blocked"], _GUARD["loader"]
    _GUARD["blocked"] = _GUARD["loader"] = 0
    try:
        yield
    finally:
        _GUARD["blocked"], _GUARD["loader"] = saved


install_guard()

# The package is imported only here, after the guard is installed (see install_guard).
from neuron_sim import assets  # noqa: E402  the guard is installed before the package is imported

# Folder of the model files shipped with the package; same relative layout as index.json names them.
MODELS_DIR = Path(assets.MODELS_DIR)

# MuJoCo's warnings are collected here instead of going to stderr and MUJOCO_LOG.TXT (a warning during state
# generation means "throw this state away").
WARNINGS = []
mujoco.set_mju_user_warning(lambda msg: WARNINGS.append(str(msg)))

# enums used all over
CNSTR = {int(v): k.replace("mjCNSTR_", "").lower() for k, v in mujoco.mjtConstraint.__members__.items()}
GEOM = {int(v): k.replace("mjGEOM_", "").lower() for k, v in mujoco.mjtGeom.__members__.items() if "NGEOM" not in k}
CONTACT_TYPES = (5, 6, 7)  # frictionless, pyramidal, elliptic

# --------------------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------------------


def model_index(hidden=False):
    """Short model name -> list of XML paths, from index.json (plus the held-out models when `hidden`)."""
    idx = json.loads((MODELS_DIR / "index.json").read_text())["models"]
    out = {k: [str(MODELS_DIR / p) for p in v] for k, v in idx.items()}
    if hidden:
        cases = load_hidden_cases()
        for k, v in cases.get("extra_models", {}).items():
            out[k] = [str(HIDDEN_DIR / p) for p in v]
    return out


def load_hidden_cases():
    """The held-out case list (`hidden/cases.json` in the tolerance folder); MissingPiece when it is not there."""
    path = HIDDEN_DIR / "cases.json"
    if not path.exists():
        raise MissingPiece(f"--hidden was given but {path} does not exist. The held-out cases are not shipped.")
    return json.loads(path.read_text())


def model_files(short, hidden=False):
    """XML paths of the model set called `short`."""
    idx = model_index(hidden=hidden)
    if short not in idx:
        raise MissingPiece(f"There is no model called {short!r}. Available names: {', '.join(sorted(idx))}")
    return idx[short]


_MODEL_CACHE = {}


def load_model(xml_path):
    """Compile an XML with MuJoCo.  Returns a fresh copy each call (callers change options)."""
    key = str(xml_path)
    if key not in _MODEL_CACHE:
        if not os.path.exists(key):
            raise MissingPiece(f"The model file does not exist: {key}")
        _MODEL_CACHE[key] = mj.MjModel_from_xml_path(key)
    return copy.copy(_MODEL_CACHE[key])


# MuJoCo's iterative convex collision (GJK / EPA, engine_collision_gjk.c) stops at opt.ccd_tolerance (1e-6)
# or after opt.ccd_iterations (35).  With these settings it runs until it cannot improve.  Polytopes are
# already exact at the defaults; a curved surface (cylinder cap rim, ellipsoid, sphere on a height-field
# prism) is not: the default answer is up to 4e-3 away in the normal.  Used by GoldenAdapter("converged").
CCD_CONVERGED = {"ccd_tolerance": 1e-14, "ccd_iterations": 5000}


def with_options(mjm, opt=None):
    """Copy of the model with `mjm.opt` fields overridden (solver, tolerance, integrator, cone, ...)."""
    m2 = copy.copy(mjm)
    for k, v in (opt or {}).items():
        if not hasattr(m2.opt, k):
            raise MissingPiece(f"mjOption has no field {k!r}")
        if k == "disableflags" and isinstance(v, str):   # "+CONSTRAINT": add one disable bit to the model's own
            v = int(m2.opt.disableflags) | int(getattr(mujoco.mjtDisableBit, "mjDSBL_" + v.lstrip("+")))
        setattr(m2.opt, k, v)
    return m2


def model_float_fields(mjm):
    """Names of the writable float64 array fields of an MjModel."""
    return [
        n
        for n in dir(mjm)
        if not n.startswith("_")
        and isinstance(getattr(mjm, n, None), np.ndarray)
        and getattr(mjm, n).dtype == np.float64
        and getattr(mjm, n).flags.writeable
    ]


_OPT_FLOATS = ("timestep", "impratio", "density", "viscosity", "o_margin")
_OPT_FLOAT_ARRAYS = ("gravity", "wind", "magnetic", "o_solref", "o_solimp", "o_friction")


def round_model_f32(mjm):
    """Model as a float32 engine sees it: every real constant rounded to float32."""
    m2 = copy.copy(mjm)
    for n in model_float_fields(m2):
        a = getattr(m2, n)
        a[...] = a.astype(np.float32)
    for n in _OPT_FLOATS:
        setattr(m2.opt, n, float(np.float32(getattr(m2.opt, n))))
    for n in _OPT_FLOAT_ARRAYS:
        a = getattr(m2.opt, n)
        a[...] = a.astype(np.float32)
    return m2


# --------------------------------------------------------------------------------------------------
# MjData helpers
# --------------------------------------------------------------------------------------------------

_CONTACT_FLOATS = ("dist", "pos", "frame", "includemargin", "friction", "solref", "solreffriction", "solimp", "mu")


def data_float_fields(d):
    """Names of the writable float64 array fields of an MjData."""
    return [
        n
        for n in dir(d)
        if not n.startswith("_")
        and isinstance(getattr(d, n, None), np.ndarray)
        and getattr(d, n).dtype == np.float64
        and getattr(d, n).flags.writeable
    ]


def map_floats(d, fn, skip=()):
    """Apply `fn(array) -> array` in place to every real array of an MjData (state, derived, contacts)."""
    for n in data_float_fields(d):
        a = getattr(d, n)
        if a.size and n not in skip:
            a[...] = fn(a)
    if d.ncon:
        for n in _CONTACT_FLOATS:
            a = getattr(d.contact, n)
            a[...] = fn(a)
    d.time = float(fn(np.array(d.time)))


def round_data_f32(d):
    """Round every real array of an MjData to float32, in place (the values stay stored as float64)."""
    map_floats(d, lambda a: a.astype(np.float32).astype(np.float64))


# --------------------------------------------------------------------------------------------------
# mj_forward and mj_step one stage at a time
# --------------------------------------------------------------------------------------------------
# A float32 engine rounds every field it stores, not only its inputs.  To see what that costs through a
# whole forward pass, MuJoCo is run one stage at a time and `between(d)` is called after each stage (the
# "chain" golden adapter rounds the whole MjData to float32 there).  Called without `between`, the stages
# are meant to reproduce mj_forward and mj_step bit for bit.


def _solve_smooth(mjm, d):
    x = np.zeros((1, mjm.nv))
    mj.mj_solveM(mjm, d, x, np.ascontiguousarray(d.qfrc_smooth.reshape(1, -1)))
    d.qacc_smooth[:] = x[0]


# The mass-matrix factorisation and the two substitutions with every operation in float32.
# MuJoCo rounded to float32 ("round") factors and solves in float64 from rounded inputs: it shows how
# sensitive the solution is to its inputs, not what a float32 factorisation loses on the way, which is of
# order nv x eps32 x cond(M) in the solution.  A plain float32 L'DL was measured outside the input-rounding
# tolerance of solve_m on one held-out arm case by 1.36x for this reason.
# Same algorithm and order as mj_factorM / mj_solveM (L'DL, last dof first); in float64 the factor below is
# meant to equal MuJoCo's qLD bit for bit.


def _factor_dense(M, one):
    A = M.copy()
    for k in range(A.shape[0] - 1, -1, -1):
        inv = one / A[k, k]
        for i in range(k - 1, -1, -1):
            if A[k, i] != 0:
                t = A[k, i] * inv
                A[i, :i + 1] -= t * A[k, :i + 1]
                A[k, i] = t
    return A


def factor_arith(mjm, d, dtype=np.float32):
    """mj_factorM computed in `dtype`: d.qLD and d.qLDiagInv, in MuJoCo's own layout."""
    dtype = np.dtype(dtype).type
    A = _factor_dense(dense(mjm, d, "M").astype(dtype), dtype(1.0))
    for i in range(mjm.nv):
        adr = int(mjm.M_rowadr[i])
        cols = mjm.M_colind[adr:adr + int(mjm.M_rownnz[i])]
        d.qLD[adr:adr + len(cols)] = A[i, cols]
    d.qLDiagInv[:] = dtype(1.0) / np.diag(A)


def solve_arith(mjm, d, dtype=np.float32):
    """qacc_smooth = mj_solveM(qfrc_smooth) from d.qLD and d.qLDiagInv as they stand, computed in `dtype`."""
    nv = mjm.nv
    L = np.zeros((nv, nv), dtype=dtype)
    for i in range(nv):
        adr = int(mjm.M_rowadr[i])
        cols = mjm.M_colind[adr:adr + int(mjm.M_rownnz[i])]
        L[i, cols] = d.qLD[adr:adr + len(cols)]
    x = np.asarray(d.qfrc_smooth).astype(dtype)
    for k in range(nv - 1, -1, -1):          # x <- inv(L') x
        x[:k] -= L[k, :k] * x[k]
    x *= np.asarray(d.qLDiagInv).astype(dtype)
    for k in range(1, nv):                   # x <- inv(L) x
        x[k] -= L[k, :k] @ x[:k]
    d.qacc_smooth[:] = x


def _velocity_again(mjm, d):
    """The parts of mj_fwdVelocity that read cvel, cdof_dot and the two velocity products, run again so
    that they see those fields as the engine stores them.  mj_fwdVelocity adds the tendon-armature bias to
    qfrc_bias through a function the bindings do not expose, so on a model with tendon armature the bias
    force is left as mj_fwdVelocity computed it."""
    mj.mj_passive(mjm, d)
    mj.mj_referenceConstraint(mjm, d)
    if not np.any(mjm.tendon_armature):
        mj.mj_rne(mjm, d, 0, d.qfrc_bias)


def _energy(fn):
    def run(mjm, d):
        if mjm.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_ENERGY):
            getattr(mj, fn)(mjm, d)
    return run


def _stage(*names):
    def run(mjm, d):
        for n in names:
            getattr(mj, n)(mjm, d)
    return run


_FACTOR, _FWD_CONSTRAINT = _stage("mj_factorM"), _stage("mj_fwdConstraint")
_MAKE_CONSTRAINT = _stage("mj_makeConstraint")   # its "arith" form: _make_constraint_arith, below
FORWARD_STAGES = (
    _stage("mj_kinematics"), _stage("mj_comPos"), _stage("mj_camlight"), _stage("mj_flex", "mj_tendon"),
    _stage("mj_makeM"), _FACTOR, _stage("mj_collision"), _MAKE_CONSTRAINT,
    _stage("mj_island"), _stage("mj_transmission"), _stage("mj_projectConstraint"),
    _stage("mj_sensorPos"), _energy("mj_energyPos"),
    _stage("mj_fwdVelocity"), _velocity_again, _stage("mj_sensorVel"), _energy("mj_energyVel"),
    _stage("mj_fwdActuation"), _stage("mj_fwdAcceleration"), _solve_smooth, _FWD_CONSTRAINT,
    _stage("mj_sensorAcc"),
)


def acceleration_arith(mjm, d, dtype=np.float32):
    """mj_fwdAcceleration computed in `dtype`, from M: the sum of the generalised forces in MuJoCo's order,
    then factor_arith and solve_arith.  Cartesian forces (xfrc_applied) are projected by MuJoCo itself
    (the bindings have no separate entry) and added as one more term."""
    t = np.dtype(dtype).type
    s = d.qfrc_passive.astype(t) - d.qfrc_bias.astype(t)
    s += d.qfrc_applied.astype(t)
    s += d.qfrc_actuator.astype(t)
    if np.any(d.xfrc_applied):
        mj.mj_fwdAcceleration(mjm, d)
        s += (d.qfrc_smooth - (d.qfrc_passive - d.qfrc_bias + d.qfrc_applied + d.qfrc_actuator)).astype(t)
    d.qfrc_smooth[:] = s
    factor_arith(mjm, d, dtype)
    solve_arith(mjm, d, dtype)


def constraint_force_arith(mjm, d, dtype=np.float32):
    """efc_force and qfrc_constraint recomputed from d.qacc (rounded to `dtype`) in `dtype` arithmetic, after
    MuJoCo's own solve; d.qacc is left rounded.  The solver iteration is not ported.

    The residual J qacc - aref is formed in `dtype`: near the solution the two terms cancel, so a float32
    residual carries the rounding of two numbers much larger than itself (measured on the box-stack model:
    qfrc_constraint up to 3.7e-05 and 5.0e-05 against a tolerance of 3.4e-05 that came from rounding the
    inputs alone; measured there against the forces at the unrounded qacc).  MuJoCo's force law
    (mj_constraintUpdate) is then applied to that residual as it stands, the forces are rounded, and J' f is
    summed in `dtype`.  The force law's own arithmetic is not redone in `dtype`: it is products of the
    residual, a few units in the last place."""
    if not d.nefc:
        return
    t = np.dtype(dtype).type
    q = np.asarray(d.qacc).astype(t)
    J = efc_J_dense(mjm, d).astype(t)
    jar = J @ q - np.asarray(d.efc_aref).astype(t)
    mj.mj_constraintUpdate(mjm, d, jar.astype(np.float64), np.zeros((1, 1)))
    f = np.asarray(d.efc_force).astype(t)
    d.qacc[:] = q
    d.efc_force[:] = f
    d.qfrc_constraint[:] = J.T @ f


def _fwd_constraint_arith(mjm, d):
    mj.mj_fwdConstraint(mjm, d)
    constraint_force_arith(mjm, d)


ARITH32 = {_FACTOR: factor_arith, _solve_smooth: solve_arith, _FWD_CONSTRAINT: _fwd_constraint_arith}


def staged_forward(mjm, d, between=None, arith32=False):
    """mj_forward as its stages; `between(d)` after every stage.  arith32: the factorisation of M and the
    solve for qacc_smooth are computed in float32 arithmetic (factor_arith, solve_arith); every later user
    of the factor (constraint projection, the solver) then works from that float32 factor; and after the
    constraint solve the constraint forces are recomputed in float32 arithmetic (constraint_force_arith)."""
    d.flg_energypos = d.flg_energyvel = d.flg_subtreevel = d.flg_rnepost = 0
    for stage in FORWARD_STAGES:
        if arith32:
            stage = ARITH32.get(stage, stage)
        stage(mjm, d)
        if between:
            between(d)


def staged_step(mjm, d, between=None, arith32=False):
    """mj_step with the forward pass as its stages; `between(d)` after every stage and after the integrator.
    The Runge-Kutta and implicit integrators run whole (their inner forward passes are not split)."""
    mj.mj_checkPos(mjm, d)
    mj.mj_checkVel(mjm, d)
    staged_forward(mjm, d, between, arith32)
    mj.mj_checkAcc(mjm, d)
    integrator = int(mjm.opt.integrator)
    if integrator == int(mujoco.mjtIntegrator.mjINT_EULER):
        mj.mj_Euler(mjm, d)
    elif integrator == int(mujoco.mjtIntegrator.mjINT_RK4):
        mj.mj_RungeKutta(mjm, d, 4)
    else:
        mj.mj_implicit(mjm, d)
    if between:
        between(d)


# The distance of a joint or tendon limit row (efc_pos) with the arithmetic of mj_instantiateLimit in float32.
# A ball joint's angle comes out of a normalisation and an atan2, a few float32 units of the angle, and the
# distance is the range minus that angle: when the violation is small the distance cancels and keeps the
# angle's rounding, which "round" (MuJoCo in float64 on rounded inputs, output rounded) does not see.
# Measured on the constraints model, seed 316, ball joint 2: efc_pos 8.4e-05 against a case tolerance of
# 2.9e-05 that came from rounding alone.  Hinge, slide and tendon rows are one subtraction of two float32
# numbers, so there "arith" is "round".  The impedance of a changed row (efc_KBIP, efc_R, efc_D, efc_diagA,
# which mj_makeConstraint computes from efc_pos when the integrator is not the discrete one) is recomputed
# in float64 from the new distance, the formula of mj_makeImpedance; efc_aref follows in
# mj_referenceConstraint, and under the discrete integrator mj_regularizeConstraint reads efc_pos itself.

_MINVAL, _MINIMP, _MAXIMP = 1e-15, 0.0001, 0.9999
_LIMIT_JOINT, _LIMIT_TENDON = 3, 4


def _normalize3(v):
    n = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < _MINVAL:
        return np.array([1, 0, 0], dtype=v.dtype), n
    return v * (v.dtype.type(1) / n), n


def _ball_angle(q, t):
    """mju_normalize4, mju_quat2Vel(dt = 1), mju_normalize3, every operation in `t`: the rotation angle."""
    q = np.asarray(q).astype(t)
    norm2 = (q[0] * q[0] + q[1] * q[1]) + (q[2] * q[2] + q[3] * q[3])
    if not abs(norm2 - t(1)) <= t(1.5 * _MINVAL):
        norm = np.sqrt(norm2)
        if norm < _MINVAL:
            q = np.array([1, 0, 0, 0], dtype=t)
        elif abs(norm - t(1)) > _MINVAL:
            q = q * (t(1) / norm)
    axis, sin_a_2 = _normalize3(q[1:4])
    speed = t(2) * np.arctan2(sin_a_2, q[0])
    if speed > t(np.pi):
        speed -= t(2 * np.pi)
    return _normalize3(axis * speed)[1]


def _impedance(si, pos, margin):
    """Reference: MuJoCo engine_core_constraint.c, getimpedance, on clamped solimp `si`: (imp, impP)."""
    flat = si[0] == si[1] or si[2] <= _MINVAL
    if flat:
        return 0.5 * (si[0] + si[1]), 0.0
    dif = pos - margin
    if dif == 0:
        return si[0], 0.0
    if abs(dif) >= si[2]:
        return si[1], 0.0
    x, sgn = abs(dif) / si[2], (-1.0 if dif < 0 else 1.0)
    if x >= 1 or x <= 0:
        return (si[1] if x >= 1 else si[0]), 0.0
    p = si[4]

    def pw(a, b):  # C's power()
        return a if b == 1 else (a * a if b == 2 else a ** b)

    if p == 2:
        a = 2.0 if si[3] == 0.5 else 1 / si[3]
        b = 2.0 if si[3] == 0.5 else 1 / (1 - si[3])
    elif p != 1:
        a, b = 1 / pw(si[3], p - 1), 1 / pw(1 - si[3], p - 1)
    if p == 2:
        y, yP = (a * (x * x), 2 * a * x) if x <= si[3] else (1 - b * ((1 - x) * (1 - x)), 2 * b * (1 - x))
    elif p == 1:
        y, yP = x, 1.0
    elif x <= si[3]:
        y, yP = a * pw(x, p), p * a * pw(x, p - 1)
    else:
        y, yP = 1 - b * pw(1 - x, p), p * b * pw(1 - x, p - 1)
    return si[0] + y * (si[1] - si[0]), yP * sgn * (si[1] - si[0]) / si[2]


def limit_pos_arith(mjm, d, dtype=np.float32):
    """efc_pos of every joint and tendon limit row recomputed in `dtype` arithmetic from qpos / ten_length as
    they stand (mj_instantiateLimit), and the impedance of the rows that changed (see the note above)."""
    t = np.dtype(dtype).type
    metric = int(mjm.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    for r in range(d.nefc):
        tp, i = int(d.efc_type[r]), int(d.efc_id[r])
        if tp == _LIMIT_JOINT:
            rng, adr, si_raw = mjm.jnt_range[i], int(mjm.jnt_qposadr[i]), mjm.jnt_solimp[i]
            ball = int(mjm.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_BALL)
            value = None if ball else d.qpos[adr]
        elif tp == _LIMIT_TENDON:
            rng, value, si_raw = mjm.tendon_range[i], d.ten_length[i], mjm.tendon_solimp_lim[i]
            ball = False
        else:
            continue
        if ball:
            new = t(max(rng[0], rng[1])) - _ball_angle(d.qpos[adr:adr + 4], t)
        else:
            # the side is the one whose float64 distance is the row's: -1 lower (value - lo), +1 upper (hi - value)
            lo, hi = value - rng[0], rng[1] - value
            side_lo = abs(lo - d.efc_pos[r]) <= abs(hi - d.efc_pos[r])
            new = (t(value) - t(rng[0])) if side_lo else (t(rng[1]) - t(value))
        new = float(new)
        if new == d.efc_pos[r]:
            continue
        d.efc_pos[r] = new
        if metric:
            continue
        si = [min(_MAXIMP, max(_MINIMP, si_raw[0])), min(_MAXIMP, max(_MINIMP, si_raw[1])), max(0.0, si_raw[2]),
              min(_MAXIMP, max(_MINIMP, si_raw[3])), max(1.0, si_raw[4])]
        imp, impP = _impedance(si, new, d.efc_margin[r])
        kbip = d.efc_KBIP[r] if d.efc_KBIP.ndim == 2 else d.efc_KBIP[4 * r:4 * r + 4]
        dA = d.efc_diagA[r]   # mj_makeImpedance left it at R imp / (1 - imp): the row's diagApprox
        R = max(_MINVAL, (1 - imp) * dA / imp)
        kbip[2], kbip[3] = imp, impP
        d.efc_R[r], d.efc_D[r], d.efc_diagA[r] = R, 1 / R, R * imp / (1 - imp)


def _make_constraint_arith(mjm, d):
    mj.mj_makeConstraint(mjm, d)
    limit_pos_arith(mjm, d)


def _constraint_rows_arith(mjm, d, ctx=None):
    """segments._constraint with the limit rows' distance in float32 arithmetic."""
    _make_constraint_arith(mjm, d)
    mj.mj_projectConstraint(mjm, d)
    mj.mj_referenceConstraint(mjm, d)


ARITH32[_MAKE_CONSTRAINT] = _make_constraint_arith


STAGE_ULPS = 2.0   # one eighth of the per-stage float32 floor (16 eps32): the margin of 8 then reaches it


class Float32Stages:
    """`between(d)` for staged_forward / staged_step: what a float32 engine holds after a stage.

    Every value the stage has just written is moved by up to STAGE_ULPS float32 units in the last place
    (uniform, relative), then the whole MjData is rounded to float32.  Rounding alone would say that a
    stage's own float32 arithmetic costs half a unit; the per-stage tolerances allow an engine 16 (their
    floor), and the engine's float32 kinematics was measured at 2.5 (xipos, constraints model).
    With rounding alone that engine passed kinematics and com_pos alone and failed cinert in forward_smooth.
    Values on a clamp (ctrl, act, actuator_force) and the time are only rounded, as in perturb_data.
    ulps=0 gives rounding alone.

    One random number is drawn for every element of every field, written or not, so the random moves
    depend on the shapes alone.  Drawing only for the changed elements made two runs of one case differ:
    a constraint field (efc_vel, iefc_force) holds uninitialised arena memory until its stage fills it,
    the number of "changed" elements followed that memory, and every later draw shifted with it
    (p99 of forward on the same cases up to 91x apart between two runs)."""

    ONLY_ROUNDED = ("ctrl", "act", "actuator_force")

    def __init__(self, d, rng, ulps=STAGE_ULPS):
        self.rng, self.step = rng, float(np.finfo(np.float32).eps) * ulps
        self.names = data_float_fields(d)
        self.before = {}
        self(d, written=False)

    def _store(self, key, a, written):
        old = self.before.get(key)
        if written and key not in self.ONLY_ROUNDED:
            new = np.ones(a.shape, dtype=bool) if old is None or old.shape != a.shape else a != old
            move = self.rng.uniform(-1.0, 1.0, size=a.shape)
            if new.any():
                a[new] *= 1.0 + self.step * move[new]
        a[...] = a.astype(np.float32)
        self.before[key] = a.copy()

    def __call__(self, d, written=True):
        for n in self.names:
            a = getattr(d, n)
            if a.size:
                self._store(n, a, written)
            else:
                self.before.pop(n, None)
        for n in _CONTACT_FLOATS:
            if d.ncon:
                self._store("contact." + n, getattr(d.contact, n), written)
            else:
                self.before.pop("contact." + n, None)
        d.time = float(np.float32(d.time))


BAD_STATE_WARNINGS = (int(mujoco.mjtWarning.mjWARN_BADQPOS), int(mujoco.mjtWarning.mjWARN_BADQVEL),
                      int(mujoco.mjtWarning.mjWARN_BADQACC))


def was_reset(d):
    """True when MuJoCo found a bad state in this MjData (and, with auto-reset on, started it over)."""
    return any(int(d.warning[w].number) > 0 for w in BAD_STATE_WARNINGS)


def perturb_data(d, rng, ulps=1.0):
    """Move every real value of an MjData by up to `ulps` float64 units in the last place (uniform, relative)."""
    eps = np.finfo(np.float64).eps * ulps
    # values that may sit exactly on a clamp (control and force ranges) are left alone: moving them by one
    # unit in the last place switches the clamp on or off, which no real implementation does
    map_floats(d, lambda a: a * (1.0 + eps * rng.uniform(-1.0, 1.0, size=np.shape(a))),
               skip=("ctrl", "act", "actuator_force"))


def garbage(a, salt=0.0):
    """Finite, deterministic junk used to scrub the fields a segment is supposed to compute."""
    n = int(np.size(a))
    return (997.0 * np.sin(1.0 + salt + 1.618 * np.arange(n))).reshape(np.shape(a))


def scrub(d, names):
    """Overwrite outputs in an MjData so that an engine returning its inputs unchanged cannot pass."""
    for i, n in enumerate(names):
        if n == "contact":
            if d.ncon:
                d.contact.dist[...] = 1.0e3
                d.contact.pos[...] = garbage(d.contact.pos, i)
                d.contact.frame[...] = garbage(d.contact.frame, i)
        elif n == "contact_params":
            if d.ncon:
                for f in ("friction", "solref", "solreffriction", "solimp"):
                    getattr(d.contact, f)[...] = garbage(getattr(d.contact, f), i)
        elif n == "sensordata_pos" or n == "sensordata_vel" or n == "sensordata_acc":
            pass  # handled by the segment (index subset)
        else:
            a = getattr(d, n)
            if isinstance(a, np.ndarray) and a.dtype == np.float64 and a.size:
                a[...] = garbage(a, i)
            elif isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.integer) and a.size:
                a[...] = int_garbage(a, i)


def int_garbage(a, salt=0):
    """Integer junk for scrubbed index fields (the tendon path): -7 and below, a value no valid address, count
    or object id (-2 pulley, -1 site, >= 0 geom) takes."""
    n = int(np.size(a))
    return (-7 - int(salt) - 7 * np.arange(n)).reshape(np.shape(a)).astype(a.dtype)


def finish_forward(mjm, d):
    """mj_forward, then the two lazily evaluated stages, so every field of the reference data is valid."""
    mj.mj_forward(mjm, d)
    mj.mj_rnePostConstraint(mjm, d)
    mj.mj_subtreeVel(mjm, d)
    return d


_CONTACT_COPY = ("adhesion", "dim", "dist", "efc_address", "elem", "exclude", "flex", "frame", "friction", "geom",
                 "geom1", "geom2", "includemargin", "mu", "pos", "solimp", "solref", "solreffriction", "surfacevel",
                 "vert")


def contact_capacity(mjm):
    """The model's declared contact capacity: <numeric name="max_contact_points"> (the MJX convention), or None."""
    names = bytes(mjm.names)
    for i in range(mjm.nnumeric):
        a = int(mjm.name_numericadr[i])
        if names[a:names.index(b"\0", a)].decode() == "max_contact_points":
            return int(mjm.numeric_data[mjm.numeric_adr[i]])
    return None


def cap_contacts(mjm, d):
    """Keep only what a fixed-capacity engine may keep: when the model declares max_contact_points = K, at most
    the K deepest contacts of each condim (ties in MuJoCo's order), the rest dropped, MuJoCo's order kept; then
    MuJoCo's own stages after collision run again (mj_makeConstraint, mj_projectConstraint, velocity, actuation,
    acceleration, constraint, rnePostConstraint, subtreeVel -- the same numbers as finish_forward to the last
    bit when nothing is dropped).  The engine's rule: a fixed capacity K keeps the deepest K and counts the
    rest.  Returns the number of contacts dropped."""
    cap = contact_capacity(mjm)
    n = int(d.ncon)
    if cap is None or n == 0:
        return 0
    dim = np.array(d.contact.dim[:n])
    dist = np.array(d.contact.dist[:n])
    keep = []
    for k in np.unique(dim):
        idx = np.flatnonzero(dim == k)
        keep.extend(idx[np.argsort(dist[idx], kind="stable")][:cap].tolist())
    if len(keep) == n:
        return 0
    keep = np.sort(np.asarray(keep, dtype=int))
    for f in _CONTACT_COPY:
        a = getattr(d.contact, f, None)
        if a is not None:
            a[:len(keep)] = np.array(a[:n])[keep]
    d.ncon = len(keep)
    mj.mj_makeConstraint(mjm, d)
    mj.mj_projectConstraint(mjm, d)
    mj.mj_fwdVelocity(mjm, d)
    mj.mj_fwdActuation(mjm, d)
    mj.mj_fwdAcceleration(mjm, d)
    mj.mj_fwdConstraint(mjm, d)
    mj.mj_rnePostConstraint(mjm, d)
    mj.mj_subtreeVel(mjm, d)
    return n - len(keep)


# --------------------------------------------------------------------------------------------------
# states
# --------------------------------------------------------------------------------------------------


def _model_key(mjm):
    return zlib.crc32(np.concatenate([mjm.body_pos.ravel(), mjm.geom_size.ravel(), [mjm.nq, mjm.nv, mjm.nu]]).tobytes())


def _random_ctrl(mjm, rng):
    if mjm.nu == 0:
        return np.zeros(0)
    lo = np.where(mjm.actuator_ctrllimited, mjm.actuator_ctrlrange[:, 0], -1.0)
    hi = np.where(mjm.actuator_ctrllimited, mjm.actuator_ctrlrange[:, 1], 1.0)
    return rng.uniform(lo, hi)


def _has_colliders(mjm):
    return bool(((mjm.geom_contype != 0) | (mjm.geom_conaffinity != 0)).sum() >= 2 or mjm.npair)


def make_state(mjm, seed, index, *, min_steps=20, max_steps=260):
    """One random, finite, forwarded MjData.  Reached by stepping MuJoCo under random controls, so that
    contacts, joint limits, friction loss and actuator states are in play.  Three states out of four are
    required to have at least one contact when the model can collide at all."""
    key = _model_key(mjm)
    want_contact = _has_colliders(mjm) and index % 4 != 3
    fallback = None
    for attempt in range(24):
        rng = np.random.default_rng([int(seed), int(index), int(key), attempt])
        d = mujoco.MjData(mjm)
        if mjm.nkey and rng.random() < 0.7:
            mj.mj_resetDataKeyframe(mjm, d, int(rng.integers(mjm.nkey)))
        d.qvel[:] += 0.2 * rng.standard_normal(mjm.nv)
        nstep = int(rng.integers(min_steps, max_steps * (1 + attempt // 3)))
        del WARNINGS[:]
        for i in range(nstep):
            if i % 10 == 0:
                d.ctrl[:] = _random_ctrl(mjm, rng)
            mj.mj_step(mjm, d)
        bad = not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or np.abs(d.qvel).max(initial=0) > 1e3
        if bad or WARNINGS:
            continue
        d.ctrl[:] = _random_ctrl(mjm, rng)
        if rng.random() < 0.5 and mjm.nv:
            d.qfrc_applied[:] = 0.3 * rng.standard_normal(mjm.nv)
        if rng.random() < 0.5 and mjm.nbody > 1:
            d.xfrc_applied[int(rng.integers(1, mjm.nbody))] = rng.standard_normal(6)
        if mjm.nmocap:
            d.mocap_pos[:] += 0.05 * rng.standard_normal(d.mocap_pos.shape)
            q = d.mocap_quat + 0.1 * rng.standard_normal(d.mocap_quat.shape)
            d.mocap_quat[:] = q / np.linalg.norm(q, axis=-1, keepdims=True)
        finish_forward(mjm, d)
        if WARNINGS or not np.isfinite(d.qacc).all():
            continue
        if want_contact and d.ncon == 0 and attempt < 12:
            fallback = fallback or d
            continue
        return d
    if fallback is not None:
        return fallback
    raise MissingPiece("No finite random state could be made for this model (24 tries all diverged).")


def family_contacts(mjm, d, pairs):
    """(geom1, geom2, dist) of the contacts whose two geom types form one of `pairs` (either order)."""
    out = []
    for i in range(d.ncon):
        g1, g2 = (int(x) for x in d.contact.geom[i])
        t = geom_pair_types(mjm, g1, g2)
        if t in pairs or t[::-1] in pairs:
            out.append((g1, g2, float(d.contact.dist[i])))
    return out


def stage_contact(mjm, d0, pairs, seed, index, *, max_depth=0.02, tries=12):
    """A copy of state d0 in which one geom pair of the wanted types touches, or None when the model cannot
    be arranged that way.

    Random rollouts rarely bring a given pair of shapes together (a sphere on an ellipsoid: one state in two
    hundred), so the narrow-phase comparisons would have nothing to compare.  Here one free-floating body is
    given a random orientation and is moved along a random direction until the two geoms overlap by 0.1 to
    3 mm (bisection on mj_geomDistance).  Only qpos of that body's free joint changes; everything else in the
    state is derived by MuJoCo as usual.  A draw is rejected when MuJoCo reports no contact for the pair, or
    when a contact of the wanted types is deeper than `max_depth` (the body landed inside something)."""
    FREE = int(mujoco.mjtJoint.mjJNT_FREE)

    def free_root(g):
        root = int(mjm.body_rootid[mjm.geom_bodyid[g]])
        if root == 0 or mjm.body_jntnum[root] == 0:
            return None
        j = int(mjm.body_jntadr[root])
        return (root, int(mjm.jnt_qposadr[j])) if int(mjm.jnt_type[j]) == FREE else None

    by_pair = {}
    for g1 in range(mjm.ngeom):
        for g2 in range(mjm.ngeom):
            if g1 == g2 or mjm.body_rootid[mjm.geom_bodyid[g1]] == mjm.body_rootid[mjm.geom_bodyid[g2]]:
                continue
            if not ((mjm.geom_contype[g1] & mjm.geom_conaffinity[g2]) or (mjm.geom_contype[g2] & mjm.geom_conaffinity[g1])):
                continue
            t = geom_pair_types(mjm, g1, g2)
            key = t if t in pairs else (t[::-1] if t[::-1] in pairs else None)
            if key is not None and free_root(g1) is not None:
                by_pair.setdefault(key, []).append((g1, g2))      # g1 moves
    if not by_pair:
        return None
    kinds = sorted(by_pair)
    for attempt in range(tries):
        rng = np.random.default_rng([int(seed), int(index), int(_model_key(mjm)), 7919, attempt])
        cands = by_pair[kinds[(int(index) + attempt) % len(kinds)]]   # walk through the family's elementary pairs
        g_move, g_other = cands[int(rng.integers(len(cands)))]
        _, qa = free_root(g_move)
        d = copy.copy(d0)
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        R = R.reshape(3, 3)
        c, p0, q0 = d.geom_xpos[g_move].copy(), d.qpos[qa:qa + 3].copy(), d.qpos[qa + 3:qa + 7].copy()
        qn = np.zeros(4)
        mujoco.mju_mulQuat(qn, q, q0)
        other_type = GEOM[int(mjm.geom_type[g_other])]
        if other_type == "plane":      # only the height above the plane matters: slide along its normal
            u = d.geom_xmat[g_other].reshape(3, 3)[:, 2].copy()
            base = c - u * float(np.dot(c - d.geom_xpos[g_other], u))
        elif other_type == "hfield":
            u = d.geom_xmat[g_other].reshape(3, 3)[:, 2].copy()
            base = d.geom_xpos[g_other] + 0.5 * rng.uniform(-1, 1, 3) * np.array([*mjm.geom_size[g_other][:2], 0.0])
        else:
            u = rng.standard_normal(3)
            u /= np.linalg.norm(u)
            base = d.geom_xpos[g_other].copy()
        depth = float(10.0 ** rng.uniform(-4.0, -2.5))

        def put(s_, *, d=d, qa=qa, R=R, p0=p0, c=c, base=base, u=u, qn=qn, g_move=g_move, g_other=g_other):
            d.qpos[qa:qa + 3] = R @ (p0 - c) + base + u * s_
            d.qpos[qa + 3:qa + 7] = qn
            mj.mj_kinematics(mjm, d)
            return mj.mj_geomDistance(mjm, d, g_move, g_other, 10.0, None)

        lo, hi = 0.0, 2.0 * float(mjm.geom_rbound[g_move] + mjm.geom_rbound[g_other]) + 1.0
        if not (put(lo) < -depth < put(hi)):
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if put(mid) > -depth:
                hi = mid
            else:
                lo = mid
        put(hi)
        del WARNINGS[:]
        finish_forward(mjm, d)
        if WARNINGS or not (np.isfinite(d.qacc).all() and np.isfinite(d.qpos).all()):
            continue
        hits = family_contacts(mjm, d, pairs)
        if not any({a, b} == {g_move, g_other} for a, b, _ in hits):
            continue
        if min(x for _, _, x in hits) < -max_depth:
            continue
        return d
    return None


# --------------------------------------------------------------------------------------------------
# exchange form
# --------------------------------------------------------------------------------------------------

# Fields that MjData stores sparse or packed and the fixed-shape form stores dense.
#   M               (nv, nv)       full symmetric mass matrix            <- mj_fullM
#   ten_J           (ntendon, nv)                                         <- mju_sparse2dense(ten_J, ...)
#   actuator_moment (nu, nv)                                              <- mju_sparse2dense(actuator_moment, ...)
#   efc_J           (nefc, nv)                                            <- dense, or mju_sparse2dense when sparse
# 3x3 matrices keep MuJoCo's row-major (..., 9); (..., 3, 3) is accepted and treated as the same thing.
MAT33 = ("xmat", "ximat", "geom_xmat", "site_xmat", "cam_xmat", "contact_frame")
INT_FIELDS = ("contact_geom", "contact_dim", "efc_type", "efc_id", "efc_active", "ray_geomid", "raster_geomid",
              "broadphase_geom", "ten_wrapadr", "ten_wrapnum", "wrap_obj")


def dense(mjm, d, name):
    """One dense exchange field of one environment, float64 (or int)."""
    nv = mjm.nv
    if name == "M":
        out = np.zeros((nv, nv))
        if nv:
            mj.mj_fullM(mjm, d, out)
        return out
    if name == "ten_J":
        out = np.zeros((mjm.ntendon, nv))
        if mjm.ntendon and nv:
            mj.mju_sparse2dense(out, d.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
        return out
    if name == "actuator_moment":
        out = np.zeros((mjm.nu, nv))
        if mjm.nu and nv:
            mj.mju_sparse2dense(out, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        return out
    if name == "time":
        return np.array(d.time, dtype=np.float64)
    return np.array(getattr(d, name))


def efc_J_dense(mjm, d):
    """The constraint Jacobian of one environment as a dense (nefc, nv) array."""
    nv, nefc = mjm.nv, d.nefc
    out = np.zeros((nefc, nv))
    if nefc == 0:
        return out
    if mj.mj_isSparse(mjm):
        mj.mju_sparse2dense(out, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
    else:
        out[:] = d.efc_J.reshape(nefc, nv)
    return out


CONTACT_FIELDS = ("dist", "pos", "frame", "includemargin", "friction", "solref", "solreffriction", "solimp", "dim",
                  "geom")
EFC_FIELDS = ("J", "pos", "margin", "frictionloss", "D", "aref", "force")
# efc_vel (= efc_J qvel, mj_referenceConstraint) rides along in references and golden outputs so that it can be
# measured; no segment lists it in row_fields, single-feature tests compare it (tolerances_extra.json).
# Kept out of EFC_FIELDS: engine tests iterate EFC_FIELDS over the engine's own exchange.
EFC_FIELDS_CARRIED = EFC_FIELDS + ("vel",)


def contacts(mjm, d):
    """Contacts of one environment as MuJoCo lists them, plus `active` = dist < includemargin."""
    c = {f: np.array(getattr(d.contact, f)) for f in CONTACT_FIELDS}
    c["geom"] = c["geom"].astype(np.int64).reshape(-1, 2)
    c["dim"] = c["dim"].astype(np.int64)
    c["active"] = c["dist"] < c["includemargin"]
    c["efc_address"] = np.array(d.contact.efc_address).astype(np.int64)
    return c


def efc(mjm, d, carried=False):
    """Constraint rows of one environment in MuJoCo's order, Jacobian dense. carried=True adds efc_vel (the
    references and golden outputs of this package); the default keeps exactly EFC_FIELDS, which engine tests
    iterate."""
    e = {
        "type": np.array(d.efc_type).astype(np.int64),
        "id": np.array(d.efc_id).astype(np.int64),
        "J": efc_J_dense(mjm, d),
    }
    for f in (EFC_FIELDS_CARRIED if carried else EFC_FIELDS)[1:]:
        e[f] = np.array(getattr(d, "efc_" + f))
    return e


def sensor_index(mjm, stage=None, types=None):
    """Indices into sensordata of the sensors of a stage (1 pos, 2 vel, 3 acc) and/or of the named types
    ('JOINTPOS', ...: mjtSensor names without the mjSENS_ prefix)."""
    want = None if types is None else {int(getattr(mujoco.mjtSensor, "mjSENS_" + t)) for t in types}
    idx = []
    for i in range(mjm.nsensor):
        if stage is not None and int(mjm.sensor_needstage[i]) != stage:
            continue
        if want is not None and int(mjm.sensor_type[i]) not in want:
            continue
        idx.extend(range(int(mjm.sensor_adr[i]), int(mjm.sensor_adr[i]) + int(mjm.sensor_dim[i])))
    return np.array(idx, dtype=np.int64)


def geom_pair_types(mjm, g1, g2):
    """The type names of two geoms, in the order given."""
    return GEOM[int(mjm.geom_type[g1])], GEOM[int(mjm.geom_type[g2])]


# --------------------------------------------------------------------------------------------------
# solver diagnostics (float64, MuJoCo's own cost function)
# --------------------------------------------------------------------------------------------------


def solver_diagnostics(mjm, d_ref, qacc):
    """What MuJoCo's own formulas say about an acceleration `qacc` for the constraint problem in d_ref.

    cost(a)  = 1/2 (M a - qfrc_smooth)^T (a - qacc_smooth) + s(J a - aref)      (MuJoCo's primal objective)
    grad(a)  = M a - qfrc_smooth - J^T f(a)
    grad is scaled as MuJoCo scales its own convergence test: ||grad|| / (meaninertia * max(1, nv)).
    Also returned: the constraint forces that belong to this `qacc` (efc_force, qfrc_constraint).
    """
    d = copy.copy(d_ref)
    nv = mjm.nv
    qacc = np.asarray(qacc, dtype=np.float64)
    ma = np.zeros(nv)
    mj.mj_mulM(mjm, d, ma, qacc)
    gauss = 0.5 * float((ma - d.qfrc_smooth) @ (qacc - d.qacc_smooth))
    cost = np.zeros((1, 1))
    grad = ma - d.qfrc_smooth
    force, qfrc = np.zeros(0), np.zeros(nv)
    if d.nefc:
        jar = np.zeros(d.nefc)
        mj.mj_mulJacVec(mjm, d, jar, qacc)
        jar -= d.efc_aref
        mj.mj_constraintUpdate(mjm, d, jar, cost)
        grad = grad - d.qfrc_constraint
        force, qfrc = np.array(d.efc_force), np.array(d.qfrc_constraint)
    scale = 1.0 / (float(mjm.stat.meaninertia) * max(1, nv))
    return {"cost": gauss + float(cost[0, 0]), "grad": scale * float(np.linalg.norm(grad)), "efc_force": force,
            "qfrc_constraint": qfrc}
