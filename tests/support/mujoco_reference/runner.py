"""One comparison case from start to finish, in three functions:

    build_case(...)                 MuJoCo: states, reference data, expected outputs, scrubbed inputs
    execute(adapter, case, ...)     the implementation: put_model, put_data, run, get_data (MuJoCo blocked)
    compare(case, got, ...)         field by field, contacts as a set, rows by (type, id)
"""

from __future__ import annotations

import copy
import dataclasses
import json
import traceback

import numpy as np

from tests.support.mujoco_reference import adapters
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import segments as seglib
from tests.support.mujoco_reference.metrics import FieldResult
from tests.support.mujoco_reference.mjref import MissingPiece, mj

EXIT_OK, EXIT_FAIL, EXIT_MISSING = 0, 1, 2
DEFAULT_GROUPS = 2  # batches of nenv states per (model file, variant)


@dataclasses.dataclass
class Case:
    """One segment on one model file: options, nenv scrubbed inputs and the expected outputs from MuJoCo."""

    seg: seglib.Segment
    key: str
    model: str
    xml: str
    variant: str
    nenv: int
    seed: int
    group: int
    nstep: int
    mjm_e: object
    mjm_r: object
    inputs: list
    expected: list
    extras: dict
    cand_only: bool = False      # set by execute(): the segment writes candidate slots only (decode_candidates)
    undeclared: tuple = ()       # set by execute(): fields of seg.declared_only the engine's BINDING does not write

    def label(self):
        v = f" @{self.variant}" if self.variant else ""
        s = f" steps={self.nstep}" if self.seg.composite == "step" and self.nstep != 1 else ""
        return f"{self.model}/{self.xml.split('/')[-1]}{v}{s} nenv={self.nenv} seed={self.seed} group={self.group}"


_STATES = {}


def base_state(xml, mjm0, seed, index):
    """The seeded random state `index` of a model file (mjref.make_state), cached."""
    k = (xml, seed, index)
    if k not in _STATES:
        _STATES[k] = mjref.make_state(mjm0, seed, index)
    return _STATES[k]


def contact_state(xml, mjm0, seed, index, family):
    """The state for one environment of a narrow-phase case: the ordinary random state when it already has a
    contact of this family, otherwise that state with one free body moved until a pair of the family touches
    (mjref.stage_contact).  Falls back to the ordinary state when the model cannot be arranged that way."""
    k = (xml, seed, index, family)
    if k not in _STATES:
        d = base_state(xml, mjm0, seed, index)
        pairs = seglib.family_pairs(family)
        if pairs and not mjref.family_contacts(mjm0, d, pairs):
            with mjref.unblocked():
                d = mjref.stage_contact(mjm0, d, pairs, seed, index) or d
        _STATES[k] = d
    return _STATES[k]


def state_only(mjm, d):
    """A fresh MjData carrying only the integration state of d (every derived field is zero)."""
    import mujoco

    sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    vec = np.zeros(mj.mj_stateSize(mjm, sig))
    mj.mj_getState(mjm, d, vec, sig)
    out = mujoco.MjData(mjm)
    mj.mj_setState(mjm, out, vec, sig)
    return out


def snapshot(seg, mjm, d, aux):
    """The expected outputs of one environment, read from an MjData on which the segment's calls have run."""
    snap = {"dense": {f: mjref.dense(mjm, d, f) for f in seg.writes if f not in (aux or {})}, "aux": aux or {}}
    for f in seglib.PATH_POINT_FIELDS:
        if f in snap["dense"] and mjm.nwrap:   # memory C did not write this call is not part of the answer (PATH_FIELDS)
            a = snap["dense"][f]
            keep = path_points(d.ten_wrapadr, d.ten_wrapnum, 2 * mjm.nwrap)
            a.reshape(2 * mjm.nwrap, -1)[~keep] = 0
    if "wrap_xpos" in snap["dense"]:
        snap["wrap_allow"] = metrics.tangent_allow(mjm, d)   # tangent points next to a near-surface point (TANGENT_Q)
    for f, v in (aux or {}).items():
        snap["dense"][f] = np.asarray(v)
    if seg.contact or seg.rows:
        snap["contact"] = mjref.contacts(mjm, d)
    if seg.contact:
        snap["patch"] = metrics.face_patches(mjm, d)      # the face patch rule (float32 / kernel; metrics.face_patch)
        snap["contact"]["fix_r"] = metrics.fixnormal_residuals(mjm, d)   # the cancellation rule (metrics.cancel_frame)
        snap["contact"].update(metrics.fixnormal_inputs(mjm, d))        # the radial-normal rule (metrics.radial_frame)
        snap["xstate"] = (np.array(d.geom_xpos), np.array(d.geom_xmat))  # for the float32 replay (replay32_contacts)
    if seg.rows:
        snap["efc"] = mjref.efc(mjm, d, carried=True)
    if seg.special == "factor":
        snap["M"] = mjref.dense(mjm, d, "M")
        snap["b"] = np.array(d.qfrc_smooth)
    if seg.special == "solver":
        snap["d"] = d
    return snap


def path_points(adr, num, npoint):
    """Which of the npoint path points one environment's ten_wrapadr / ten_wrapnum cover (segments.PATH_FIELDS)."""
    keep = np.zeros(npoint, dtype=bool)
    for a, n in zip(np.asarray(adr).ravel(), np.asarray(num).ravel(), strict=False):
        if n > 0 and 0 <= a and a + n <= npoint:
            keep[int(a):int(a) + int(n)] = True
    return keep


def path_view(case, field, g):
    """wrap_obj / wrap_xpos as they are compared: MjData's shape ((nenv, 2 nwrap) and (nenv, 2 nwrap, 3) are
    reshaped), and every point outside C's [ten_wrapadr, ten_wrapadr + ten_wrapnum) of each tendon set to the
    expected value, so memory C did not write this call is never compared (segments.PATH_FIELDS)."""
    if g is None:
        return None
    want = _stack(case, field)
    g = np.asarray(g)
    if g.shape != want.shape and g.size == want.size and g.shape[:1] == want.shape[:1]:
        g = g.reshape(want.shape)
    if g.shape != want.shape:
        return g                     # check_array reports the shape
    npoint = 2 * case.mjm_r.nwrap
    adr, num = _stack(case, "ten_wrapadr"), _stack(case, "ten_wrapnum")
    keep = np.stack([path_points(adr[e], num[e], npoint) for e in range(case.nenv)])
    keep = np.repeat(keep, g[0].size // max(npoint, 1), axis=1).reshape(g.shape)
    return np.where(keep, g, want.astype(g.dtype))


def tangent_excuse(case, g, want, q, floor, tol):
    """wrap_xpos at float32 / kernel: every tangent point C wrote may be off by q x its allowance on top of the table
    (segments.TANGENT_Q, metrics.tangent_allow, computed from C's data in snapshot).  Returns (g', excused points)."""
    allow = [s.get("wrap_allow") for s in case.expected]
    if any(a is None for a in allow):
        return g, []
    return metrics.tangent_excused(g, want, np.stack(allow), q, floor, tol)


def tangent_note(excused):
    """The message attached to wrap_xpos when tangent points were excused."""
    return (f"{len(excused)} tangent points next to the wrapping surface (conditioning of a tangent point in "
            "float32, segments.TANGENT_Q) are over the table and inside the allowance: "
            + ", ".join(f"environment {e} point {k}" for e, k in excused[:4]) + (" and more" if len(excused) > 4 else ""))


def undeclared_writes(adapter, seg, device="reference"):
    """Fields of seg.declared_only that the engine's BINDING.writes (over the segment's engine chain) does not name.
    Empty for the golden adapters (no BINDING: everything is compared).  On a kernel device (not "reference") a segment
    whose static role also declares KERNEL_WRITES (the kernel returns fewer fields than the NumPy reference) is
    compared on those: a declared_only field the BINDING names but KERNEL_WRITES does not is not compared on that
    device.  Only declared_only fields can be left out this way; every other field of writes is compared."""
    if not seg.declared_only or seg.composite or not hasattr(adapter, "binding_writes"):
        return ()
    declared = set()
    for s in seg.engine_chain():
        w = set(adapter.binding_writes(s) or ())
        if device != "reference" and hasattr(adapter, "kernel_writes"):
            k = adapter.kernel_writes(s)
            if k is not None:
                w &= set(k)
        declared |= w
    return tuple(f for f in seg.declared_only if f not in declared)


def case_writes(case):
    """The dense fields compared in this case: seg.writes without what the engine has not declared (undeclared)."""
    return [f for f in case.seg.writes if f not in case.undeclared]


def fixed_budget(mjm):
    """True when the solver runs its whole iteration budget (tolerance 0: the training operating point)."""
    return not mjm.opt.tolerance > 0


def budget_bound(case):
    """True when some environment of a solver case is assessed by what its iteration budget gets (see build_case)."""
    return any(s.get("budget") for s in case.expected)


def build_case(seg, model, xml, *, variant=None, nenv=4, seed=0, group=0, nstep=1, opt=None, first=None):
    """Build one Case: nenv seeded states of the model file, MuJoCo's expected outputs for the segment and the
    scrubbed inputs.  Returns None when the segment does not apply to the model."""
    mjm0 = mjref.load_model(xml)
    if not seg.applies(mjm0):
        return None
    opts = dict(seg.opt)
    if variant:
        opts.update(seg.variants[variant])
    opts.update(opt or {})
    mjm_e = mjref.with_options(mjm0, opts)
    if seg.special == "raster":
        mjm_e.cam_resolution[:] = (seglib.RASTER_HW[1], seglib.RASTER_HW[0])
    mjm_r = mjref.with_options(mjm_e, seg.ref_opt)
    first = group * 1000 if first is None else first
    forwarded, inputs, expected = [], [], []
    for env in range(nenv):
        if seg.name.startswith("narrowphase_"):
            t = copy.copy(contact_state(xml, mjm0, seed, first + env, seg.contact))
        else:
            t = copy.copy(base_state(xml, mjm0, seed, first + env))
        mjref.finish_forward(mjm_e, t)
        if seg.special == "solver":
            # A model that declares max_contact_points gives a fixed-capacity engine the right to keep only the
            # deepest K contacts (two_humanoids, K = 8: 10 to 12 contacts in 3 of 129 environments).  The solver
            # solves the rows it is given, so both sides get the capped problem.
            mjref.cap_contacts(mjm_e, t)
        forwarded.append(t)
    rng = np.random.default_rng([seed, group, 99])
    extras = seg.extra_inputs(mjm_e, forwarded, rng) if seg.extra_inputs else {}
    for env, t in enumerate(forwarded):
        r = state_only(mjm_r, t) if seg.state_only else copy.copy(t)
        ctx = {"nstep": nstep, **{k: v[env] for k, v in extras.items()}}
        aux = seg.compute(mjm_r, r, ctx)
        expected.append(snapshot(seg, mjm_r, r, aux))
        # mj_step starts an environment over when it finds a bad state; the engine only raises its flag.
        # What follows a reset is not a trajectory to compare.
        expected[-1]["reset"] = seg.composite == "step" and mjref.was_reset(r)
        if seg.special == "solver":
            ref_d = mjref.solver_diagnostics(mjm_r, r, r.qacc)
            own_d = mjref.solver_diagnostics(mjm_r, r, t.qacc)       # MuJoCo's own solver, same budget
            expected[-1]["ref_cost"] = ref_d["cost"]
            expected[-1]["base_cost"] = max(own_d["cost"], ref_d["cost"])
            expected[-1]["base_grad"] = max(own_d["grad"], ref_d["grad"])
            # Islands are off on both sides (segments.NO_ISLANDS), so solver_niter[0] is the iteration count of
            # the whole problem, not of the first island.
            expected[-1]["converged"] = bool(mjm_e.opt.tolerance > 0 and (t.nefc == 0 or int(t.solver_niter[0]) < int(mjm_e.opt.iterations)))
            # A budget-bound environment -- a fixed budget (training: tolerance 0, the solver never stops early),
            # or a validation solve that MuJoCo's own solver does not finish within its iteration cap -- is
            # assessed by the decrease of the cost from where the solver starts (the cheaper of qacc_warmstart and
            # qacc_smooth, as MuJoCo's warmstart() picks it) against what MuJoCo's own solver gets in the same
            # budget.  `gap` is the decrease there is to get: start minus the converged answer.  An environment
            # MuJoCo does finish keeps the converged comparison.
            expected[-1]["fixed"] = fixed_budget(mjm_e)
            expected[-1]["budget"] = expected[-1]["fixed"] or not expected[-1]["converged"]
            if expected[-1]["budget"]:
                start = mjref.solver_diagnostics(mjm_r, r, r.qacc_smooth)["cost"]
                if not mjm_e.opt.disableflags & int(mjref.mujoco.mjtDisableBit.mjDSBL_WARMSTART):
                    start = min(start, mjref.solver_diagnostics(mjm_r, r, r.qacc_warmstart)["cost"])
                expected[-1]["gap"] = max(start - ref_d["cost"], 0.0)
        i = state_only(mjm_e, t) if seg.state_only else copy.copy(t)
        mjref.scrub(i, seg.scrub)
        if seg.scrub_fn:
            seg.scrub_fn(mjm_e, i)
        inputs.append(i)
    return Case(seg, seglib.tolerance_key(seg, variant, mjm=mjm_e), model, xml, variant, nenv, seed, group, nstep, mjm_e,
                mjm_r, inputs, expected, extras)


# Candidate-only segments.  A narrow-phase segment whose BINDING (BINDING.writes of the segment's static role
# decides the returned fields; undeclared fields stay untouched) writes the family's candidate slots cand_dist /
# cand_pos / cand_frame and no contact_* field leaves the compaction into contact slots to the shared step.  Its
# contact_* fields are then the untouched input, and comparing them would fail every honest implementation.  The
# candidates are decoded here instead, with the rule the shared compaction uses -- candidate slot s is a contact
# when cand_dist[s] < includemargin[s], between the geoms and with the condim of slot s -- and the per-slot table
# that compaction reads (EngineAdapter.candidate_table: the engine's contact_params table).  No cap (deepest K per
# condim group): that is the compaction's job and has its own comparison; here every candidate is compared.
# pair_hit is not used: the broadphase's answer must not hide a contact the narrow phase made up.  The decoded
# contacts keep the candidate slot numbers, so the contact-set comparison with MuJoCo, the detection-boundary rule
# and the GJK budget apply unchanged, and a kernel is compared with its NumPy reference on the candidate slots
# field by field.  A segment whose binding writes contact_* (capsule_cylinder, plane_sphere, box_box, ...) is
# compared on its contact_* as before.
CAND_FIELDS = ("cand_dist", "cand_pos", "cand_frame")


def candidate_only(adapter, seg):
    """True when every engine segment run for `seg` declares candidate slots and no contact field."""
    if not seg.contact or seg.composite or not hasattr(adapter, "binding_writes"):
        return False
    writes = set()
    for s in seg.engine_chain():
        w = adapter.binding_writes(s)
        if w is None:
            return False
        writes |= set(w)
    return "cand_dist" in writes and not any(f.startswith("contact_") or f == "ncon" for f in writes)


def decode_candidates(got, table, nenv):
    """get_data of a candidate-only segment -> the same dict with contact_* made from the candidate slots (one
    contact slot per candidate slot, same number).  Every contact_* field the engine returned is dropped first:
    those are its untouched input."""
    arrs = {f: got.get(f) for f in CAND_FIELDS}
    missing = [f for f, a in arrs.items() if a is None]
    if missing:
        raise adapters.EngineCrash("The BINDING of this segment writes candidate slots only (no contact_*), but "
                                   "get_data did not return " + ", ".join(missing))
    dist = np.asarray(arrs["cand_dist"])
    geom = np.asarray(table["geom"]).astype(np.int64).reshape(-1, 2)
    n = len(geom)
    if dist.shape != (nenv, n):
        raise adapters.EngineCrash(f"cand_dist must have shape (nenv={nenv}, candidate slots={n}) (the candidate "
                                   f"table of contact_params has {n} slots), got {dist.shape}")
    dim = np.asarray(table["dim"]).astype(np.int64).reshape(n)
    inc = np.asarray(table["includemargin"], dtype=np.float64).reshape(n)
    out = {k: v for k, v in got.items() if not k.startswith("contact_")}
    out["contact_dist"] = dist
    out["contact_pos"] = np.asarray(arrs["cand_pos"])
    out["contact_frame"] = np.asarray(arrs["cand_frame"])
    out["contact_geom"] = np.repeat(geom[None].astype(np.int32), nenv, axis=0)
    out["contact_dim"] = np.repeat(dim[None].astype(np.int32), nenv, axis=0)
    real = dist.dtype if np.issubdtype(dist.dtype, np.floating) else np.float64
    out["contact_includemargin"] = np.repeat(inc[None].astype(real), nenv, axis=0)
    return out


def execute(adapter, case, dtype, device="reference", env_order=None):
    """Run the implementation on a case.  Returns (get_data dict, list of blocked MuJoCo calls).

    A candidate-only segment (candidate_only) comes back with its candidate slots decoded into contact_*
    (decode_candidates), and case.cand_only is set."""
    seg = case.seg
    inputs = case.inputs if env_order is None else [case.inputs[i] for i in env_order]
    extras = case.extras if env_order is None else {k: v[list(env_order)] for k, v in case.extras.items()}
    cand = candidate_only(adapter, seg)
    if hasattr(adapter, "binding_writes"):
        case.undeclared = undeclared_writes(adapter, seg, device)
    try:
        with mjref.loader_mode() as l1:
            m = adapter.put_model(case.mjm_e)
            d = adapter.put_data(case.mjm_e, inputs, m, np.dtype(dtype))
            if extras:
                d = adapter.set_inputs(m, d, **extras)
        with mjref.blocked() as l2:
            if seg.composite:
                d = adapter.run_plan(m, d, device=device, nstep=0 if seg.composite == "forward" else case.nstep)
            else:
                for s in seg.engine_chain():
                    d = adapter.run_segment(m, d, s, device=device)
        with mjref.loader_mode() as l3:
            got = adapter.get_data(m, d)
            if cand:
                got = decode_candidates(got, adapter.candidate_table(m), len(inputs))
                case.cand_only = True
            over = capacity_overflow(seg, d, len(inputs))
            if over is not None:
                got[OVERFLOW_KEY] = over
    except (MissingPiece, mjref.MujocoBlocked, adapters.EngineCrash, adapters.CapacityNA):
        raise
    except Exception as e:  # an engine crash is a failed case, with its traceback
        tb = traceback.format_exc(limit=6)
        raise adapters.EngineCrash(f"{type(e).__name__}: {e}\n{tb}") from e
    return got, l1 + l2 + l3


# A segment that runs whole forwards inside it (forward, step, integrate_rk4) meets contacts the reference does
# not cap: MuJoCo keeps every contact, a fixed-capacity engine keeps the deepest K of a group and counts the rest in
# overflow_count.  The solver segments give both sides the capped problem (cap_contacts); a composite cannot,
# since the contacts of its later stages appear inside it.  So an environment whose overflow_count rose is left
# out of the comparison, like an environment MuJoCo reset (integrate_rk4 on two_humanoids: 1 of 129 environments
# over K = 8 in its middle stages).
OVERFLOW_KEY = "_capacity_overflow"


def capacity_overflow(seg, d, nenv):
    """Per environment: did the engine count an overflow during this run?  None when not applicable."""
    if not (seg.composite or seg.name == "integrate_rk4"):
        return None
    try:
        ov = np.asarray(d.overflow_count)
    except Exception:  # an engine without the field, or one that keeps it on the device
        return None
    if ov.ndim != 2 or ov.shape[0] != nenv or not np.issubdtype(ov.dtype, np.number):
        return None
    return ov.sum(axis=1) > 0


def _stack(case, field):
    return np.stack([np.asarray(s["dense"][field]) for s in case.expected])


# The tolerance of a case is the table's value, but never less than a multiple of what MuJoCo itself does on
# that case under the same handicap.  Rounding sensitivity has a long tail (a body far from the origin, a nearly
# singular mass matrix, a solver that stops early): a table measured on a few hundred states cannot bound a
# state it has not seen, and a comparison that a perfect implementation fails is not a comparison.
#   float64  8 x max(MuJoCo's own solver at this budget against the converged answer,
#                    MuJoCo with every input moved by one unit in the last place)
#   float32  8 x max(the first of those, MuJoCo with model, inputs and outputs rounded to float32)
#   kernel   4 x the float32-rounded one            (kernel against its NumPy reference, and two runs of one
#                                                    implementation)
# factor_m / solve_m / acceleration and the composite segments also take the "arith" form at float32 and kernel: the
# rounded MuJoCo (in a composite segment: the chained one) with the factorisation of M and the two
# substitutions carried out in float32 arithmetic (mjref.factor_arith).  The rounded one solves in float64
# and shows only the sensitivity to the inputs; what a float32 factorisation loses grows with nv and the
# conditioning of M, state by state.  solve_cg / solve_newton take it too: there MuJoCo's own solve is kept
# and the forces that belong to its rounded qacc are recomputed in float32 arithmetic
# (mjref.constraint_force_arith: the residual J qacc - aref cancels near the solution).
# A composite segment (forward, step and their smooth forms) also takes the "chain" form of the rounded
# MuJoCo at float32 and kernel: after each stage of the forward pass, what the stage wrote is moved by up to
# mjref.STAGE_ULPS float32 units in the last place and every field is rounded to float32 again.
# Rounding the inputs alone shows only how sensitive the whole chain is to qpos and qvel; an engine that
# computes and stores every intermediate field in float32 feeds each stage inexact inputs, and an
# ill-conditioned stage (a bias force that cancels to zero) amplifies that by orders of magnitude.
# solve_cg at a fixed budget (training) also takes the "lsexact" form at float64 and float32: MuJoCo's own
# solver whose line search runs to the minimiser (GoldenAdapter("lsexact")).  After a few iterations the path
# depends on where each line search stops, and a model may cap it (humanoid: ls_iterations 4) before MuJoCo's
# own search (PrimalSearch) gets there; a search that does get there is a correct search.
# solve_cg / solve_newton at float32 and kernel also take the "solve32" forms (segments.SOLVE32_*): MuJoCo's own solver
# loop run in float32 (solver32.py), in C's order and in three other summation orders.  Where cost differences fall
# below float32 resolution, C's loop in float32 stops at another iteration -- its line search finds no float32
# decrease -- and its qacc, gradient and cost are what float32 can get; the engine is compared against that.
# The same solvers at float64 on a budget-bound case (training: tolerance 0, a fixed 8 iterations) take the "solve64"
# forms: MuJoCo's loop in float64 in the same four orders.  With tolerance 0 every line
# search runs to float64's precision floor, so a last-place difference picks another active set a few iterations
# on: on the constraints model (solve_cg@training, seed 2, 129 environments) the replay in C's order, dofs reversed
# and one random order ends 5.0 to 5.1 x over the case's old solver_cost tolerance in environment 81 (the engine's
# NumPy reference 1.3 x, in environment 126) while every step's improvement matches C's to six digits.
ALLOW = {"float64": (8.0, ("exact", "perturb", "lsexact", "solve64")),
         "float32": (8.0, ("exact", "lsexact", "round", "chain", "arith", "solve32")),
         "kernel": (4.0, ("round", "chain", "arith", "solve32"))}


def _allow_adapters(case, mode):
    """The golden adapters of one widening mode (several for 'solve32': segments.SOLVE32_FLOAT32, the dof orders and
    a compiled kernel's summation orders; 'solve64': segments.SOLVE32_ORDERS)."""
    if mode in ("solve32", "solve64"):
        from tests.support.mujoco_reference import solver32

        orders = seglib.SOLVE32_FLOAT32 if mode == "solve32" else seglib.SOLVE32_ORDERS
        return [solver32.adapter(permute=p) for p in orders]
    return [adapters.GoldenAdapter(mode)]


def _cost_spread(case, got, tols):
    """solver_cost of an honest replay measured both ways: |cost - base_cost| over the same base as compare(),
    largest over the environments.  compare() counts only a cost above MuJoCo's; a replay that lands below it on
    a chaotic environment shows the same spread, and an honest order lands above it as often (constraints
    solve_cg@training seed 2 environment 126: 42 orders from -3.0e-4 to +8.5e-4, C's four orders all below or
    under the tolerance)."""
    q = got.get("qacc")
    if q is None:
        return float("nan")
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (case.nenv, case.mjm_r.nv) or not np.isfinite(q).all():
        return float("nan")
    floor, _ = tols.for_model(case.model).lookup(case.key, "solver_cost", "float64")
    out = 0.0
    for e, s in enumerate(case.expected):
        cost = mjref.solver_diagnostics(case.mjm_r, s["d"], q[e])["cost"]
        base = s["gap"] if s.get("budget") else s["ref_cost"]
        out = max(out, abs(cost - s["base_cost"]) / (abs(base) + floor))
    return out


def case_tolerances(case, tols, level):
    """`tols` widened for this case (see ALLOW).  Measurement and probing tolerances pass through unchanged."""
    if level not in ALLOW or isinstance(tols, (metrics.FixedTolerances, metrics.Unbounded, metrics.CaseTolerances)):
        return tols
    cache = case.__dict__.setdefault("_allow", {})
    if level not in cache:
        factor, modes = ALLOW[level]
        allow, probe = {}, metrics.Unbounded(tols)
        for mode in modes:
            if mode == "exact" and not case.seg.ref_opt:
                continue    # the reference answer IS this computation: the error is exactly zero
            if mode == "chain" and not case.seg.composite:
                continue    # one stage: "chain" is "round"
            if mode == "arith" and not (case.seg.name in adapters.ARITH_SEGMENTS or case.seg.composite):
                continue    # no factorisation in this segment: "arith" is "round"
            if mode == "lsexact" and not (case.seg.name in adapters.LS_EXACT_SEGMENTS and budget_bound(case)):
                continue    # a converged solve does not depend on where each line search stops
            if mode == "solve32" and case.seg.name not in seglib.SOLVE32_SEGMENTS:
                continue    # only the solver segments iterate
            if mode == "solve64" and not (case.seg.name in seglib.SOLVE32_SEGMENTS and budget_bound(case)):
                continue    # a solve converged to tolerance 1e-8 does not depend on the summation order
            dt = "float32" if mode in ("round", "chain", "arith", "solve32") else "float64"
            with mjref.unblocked():
                for ad in _allow_adapters(case, mode):
                    got, _ = execute(ad, case, dt)
                    for r in compare(case, got, probe, dt, dt):
                        if r.kind == "value" and r.n and np.isfinite(r.err):
                            allow[r.field] = max(allow.get(r.field, 0.0), factor * float(r.err))
                    if mode == "solve64":
                        spread = _cost_spread(case, got, tols)
                        if np.isfinite(spread):
                            allow["solver_cost"] = max(allow.get("solver_cost", 0.0), factor * spread)
        cache[level] = allow
    return metrics.CaseTolerances(tols, cache[level])


def compare(case, got, tols, level, dtype, blocked_calls=()):
    """All checks of one case.  Returns a list of FieldResult."""
    seg, key, mjm = case.seg, case.key, case.mjm_r
    steps = case.nstep if seg.composite == "step" else None
    tols = case_tolerances(case, tols, level).for_model(case.model)
    res = []
    if blocked_calls:
        res.append(FieldResult("mujoco", False, kind="structure",
                               msg=f"MuJoCo was called while the segment was running: {', '.join(sorted(set(blocked_calls)))[:200]}"))
    index = seg.index(mjm) if seg.index else {}
    mask = None
    if seg.special == "raster":
        mask = metrics.raster_mask(_stack(case, "raster_geomid")) & _stack(case, "raster_stable")
    same_dist = None    # ray / raster: where the distance agrees, a different geom id is two surfaces at one depth
    if seg.special in ("ray", "raster"):
        fd = "ray_dist" if seg.special == "ray" else "raster_depth"
        gd, wd = got.get(fd), _stack(case, fd)
        if gd is not None and np.asarray(gd).shape == wd.shape:
            floor, tol = tols.lookup(key, fd, level, steps)
            with np.errstate(invalid="ignore"):
                same_dist = (metrics.scaled(gd, wd, floor) <= tol) & (wd >= 0)
    solver_ok, diag, conv = False, None, None
    if seg.special == "solver" and got.get("qacc") is not None:
        q = np.asarray(got["qacc"])
        if q.shape == (case.nenv, mjm.nv) and np.isfinite(q).all():
            solver_ok = True
            diag = [mjref.solver_diagnostics(mjm, s["d"], q[e].astype(np.float64))
                    for e, s in enumerate(case.expected)]
            conv = np.array([s["converged"] for s in case.expected])
    reset = np.array([bool(s.get("reset")) for s in case.expected])
    if reset.any():
        res.append(FieldResult("reference_reset", True, kind="structure", n=0,
                               msg=f"MuJoCo found a bad state and reset environments {np.flatnonzero(reset).tolist()}; "
                                   "these environments are not compared"))
    over = got.get(OVERFLOW_KEY)
    if over is not None and np.asarray(over).shape == reset.shape and np.asarray(over).any():
        over = np.asarray(over, dtype=bool)
        if over.all():
            res.append(FieldResult("capacity_overflow", False, kind="structure", n=0,
                                   msg="Every environment reported a capacity overflow (overflow_count): no "
                                       "environment is left to compare with MuJoCo, which does not truncate"))
            return res
        res.append(FieldResult("capacity_overflow", True, kind="structure", n=0,
                               msg=f"The engine reported a capacity overflow in environments {np.flatnonzero(over).tolist()} "
                                   "(only the deepest K contacts are kept); MuJoCo does not truncate, so these "
                                   "environments are not compared"))
        reset = reset | over
    if case.undeclared:
        res.append(FieldResult("declared_only", True, kind="structure", n=0,
                               msg="The engine's BINDING.writes does not declare " + ", ".join(case.undeclared)
                                   + ": these fields are not compared this time"))
    for f in case_writes(case):
        want = _stack(case, f)
        g = got.get(f)
        if f in seglib.PATH_POINT_FIELDS:
            g = path_view(case, f, g)
        if reset.any() and g is not None and np.asarray(g).shape == want.shape:
            ga = np.asarray(g)
            g = np.where(reset.reshape((-1,) + (1,) * (want.ndim - 1)), want.astype(ga.dtype), ga)
        if solver_ok and f == "qfrc_constraint":
            want = np.stack([x["qfrc_constraint"] for x in diag])   # the force that belongs to the engine's qacc
        if solver_ok and f == "qacc" and g is not None and not conv.all():
            # where MuJoCo's own solver does not converge within this budget, qacc is assessed by cost only
            want = np.where(conv[:, None], want, np.asarray(g, dtype=np.float64))
        is_int = f in mjref.INT_FIELDS
        floor, tol = (0.0, 0.0) if is_int else tols.lookup(key, f, level, steps)
        if f in index and g is not None:
            g = np.asarray(g)
            if g.ndim >= 2 and g.shape[1] == want.shape[1]:
                g, want = g[:, index[f]], want[:, index[f]]
            else:
                want = want[:, index[f]]  # shape error is reported by check_array
        if mask is not None and g is not None and np.asarray(g).shape == want.shape:
            ga = np.asarray(g)
            keep = mask | (~np.isfinite(ga) if np.issubdtype(ga.dtype, np.floating) else False)
            g = np.where(keep, ga, want.astype(ga.dtype))   # a NaN is a NaN, also in a pixel that is not compared
        if is_int and same_dist is not None and g is not None and np.asarray(g).shape == want.shape:
            g = np.where(same_dist & (np.asarray(g) >= 0), want.astype(np.asarray(g).dtype), np.asarray(g))
        excused = []
        if f == "wrap_xpos" and level != "float64" and g is not None:
            g, excused = tangent_excuse(case, g, want, seglib.TANGENT_Q, floor, tol)
        res.append(metrics.check_array(f, g, want, floor, tol, dtype, exact_int=is_int))
        if excused:
            res[-1].msg = tangent_note(excused)
    cm = None
    if seg.contact or seg.rows:
        exp_c = [s["contact"] for s in case.expected]
        if seg.contact:
            replay = [metrics.replay32_source(mjm, *s["xstate"], s["contact"]) if s.get("xstate") is not None else None
                      for s in case.expected]
            cm = metrics.match_contacts(mjm, exp_c, got, key, tols, level, dtype, family=seg.contact,
                                        params=seg.contact_params, patches=[s.get("patch") for s in case.expected],
                                        replay=replay)
            res += cm.results
        else:  # rows only: the contact matching is needed just to translate slot numbers
            cm = metrics.match_contacts(mjm, exp_c, got, key, metrics.FixedTolerances({(key, "contact_dist"): 1e-2}),
                                        level, dtype)
            bad = [r for r in cm.results if not r.ok]
            if bad:
                res.append(FieldResult("contact_slots", False, kind="structure",
                                       msg="The input contacts do not match after the put_data / get_data round "
                                           "trip: " + bad[0].msg))
    if seg.rows:
        exp_efc = [s["efc"] for s in case.expected]
        if solver_ok:
            exp_efc = [{**x, "force": diag[e]["efc_force"]} for e, x in enumerate(exp_efc)]
        res += metrics.match_rows(mjm, exp_efc, [s["contact"] for s in case.expected],
                                  got, cm, key, tols, level, dtype, family=seg.rows, fields=seg.row_fields)
    if seg.special == "broadphase":
        res += metrics.check_broadphase(mjm, [s["dense"]["broadphase_geom"] for s in case.expected], got)
    if seg.special == "factor" and got.get("qacc_smooth") is not None:
        x = np.asarray(got["qacc_smooth"])
        want_shape = (case.nenv, mjm.nv)
        if x.shape == want_shape and np.isfinite(x).all():
            be = metrics.backward_error(np.stack([s["M"] for s in case.expected]), x,
                                        np.stack([s["b"] for s in case.expected]))
            floor, tol = tols.lookup(key, "solve_m_residual", level)
            if level != "float64":
                # A float32 factorisation and two substitutions of order nv: the backward error grows with nv
                # (textbook bound about 3 nv u). The table's number comes from an adapter that does no float32
                # arithmetic, so it cannot show this. 8 nv u = 4 nv eps32.
                tol = max(tol, 4.0 * mjm.nv * metrics.EPS32)
            res.append(metrics.check_array("solve_m_residual", be, np.zeros_like(be), floor, tol, np.float64))
    if seg.special == "solver" and solver_ok:
        q = np.asarray(got["qacc"], dtype=np.float64)
        base_c, exc_c, base_g, exc_g = (np.zeros(case.nenv) for _ in range(4))
        for e, s in enumerate(case.expected):
            # converged: the cost above MuJoCo's own, scaled by the cost itself;  budget-bound: the decrease
            # the engine falls short of MuJoCo's in the same budget, scaled by the decrease there is to get
            base_c[e] = s["gap"] if s.get("budget") else s["ref_cost"]
            exc_c[e] = max(diag[e]["cost"] - s["base_cost"], 0.0)
            base_g[e] = s["base_grad"]
            exc_g[e] = max(diag[e]["grad"] - s["base_grad"], 0.0)
        floor, tol = tols.lookup(key, "solver_cost", level)
        res.append(metrics.check_array("solver_cost", base_c + exc_c, base_c, floor, tol, np.float64))
        # The gradient of a budget-bound environment is compared only in float64.  In float32 it is the rounding of
        # the iterate times the stiffness of the constraints, and nothing MuJoCo can be made to do measures that:
        # a float32 CG / Newton built from the engine's own solver parts shows 14 to 3e6 times the excess the
        # rounded stand-ins allow.  There the cost decides.
        # The same holds at float32 and kernel for an environment MuJoCo converges: MuJoCo's own CG loop run in
        # float32 in another summation order lands on the arm model 27 x over the widened solver_grad with
        # qacc, forces and cost in tolerance (solver32.py).
        # So float32 and kernel assess the solve by qacc, forces and cost only.
        budget = np.array([bool(s.get("budget")) for s in case.expected])
        if level != "float64" and case.seg.name in seglib.SOLVE32_SEGMENTS:
            budget[:] = True
        if level != "float64":
            exc_g[budget] = 0.0
        if not (budget.all() and level != "float64"):
            floor, tol = tols.lookup(key, "solver_grad", level)
            res.append(metrics.check_array("solver_grad", base_g + exc_g, base_g, floor, tol, np.float64))
    return res


def compared_count(case, results):
    """How much was really compared (to refuse vacuous passes)."""
    return sum(r.n for r in results if r.ok or r.n)


# --------------------------------------------------------------------------------------------------
# a whole run: segment x models x groups, printed and summarised
# --------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class CaseReport:
    """The results of one case, or the error that stopped it."""

    label: str
    results: list
    error: str = None

    @property
    def ok(self):
        return self.error is None and all(r.ok for r in self.results)


@dataclasses.dataclass
class Report:
    """The results of one run over models and groups, with its exit code, summary and printed form."""

    tool: str
    segment: str
    level: str
    dtype: str
    device: str
    cases: list = dataclasses.field(default_factory=list)
    missing: str = None
    notes: list = dataclasses.field(default_factory=list)

    @property
    def exit_code(self):
        if self.missing:
            return EXIT_MISSING
        return EXIT_OK if self.cases and all(c.ok for c in self.cases) else EXIT_FAIL

    def worst(self):
        worst = None
        for c in self.cases:
            for r in c.results:
                if r.kind == "value" and r.tol and np.isfinite(r.tol) and r.tol > 0:
                    ratio = r.err / r.tol
                    if worst is None or ratio > worst[0]:
                        worst = (ratio, c.label, r)
        return worst

    def summary(self):
        d = {"tool": self.tool, "segment": self.segment, "level": self.level, "dtype": self.dtype,
             "device": self.device, "exit": self.exit_code, "ok": self.exit_code == 0,
             "cases": len(self.cases), "failed_cases": sum(not c.ok for c in self.cases)}
        if self.missing:
            d["missing"] = self.missing
        w = self.worst()
        if w:
            d["worst"] = {"case": w[1], "field": w[2].field, "err": w[2].err, "tol": w[2].tol,
                          "ratio": w[0]}
        fails = []
        for c in self.cases:
            if c.error:
                fails.append({"case": c.label, "error": c.error.splitlines()[0][:300]})
            for r in c.results:
                if not r.ok:
                    fails.append({"case": c.label, **r.as_json()})
        if fails:
            d["failures"] = fails[:20]
        if self.notes:
            d["notes"] = self.notes
        return d

    def print(self, as_json=False, verbose=False, out=None):
        import sys

        out = out or sys.stdout
        if as_json:
            out.write(json.dumps(self.summary(), ensure_ascii=False) + "\n")
            return
        for c in self.cases:
            out.write(f"[{'pass' if c.ok else 'fail'}] {c.label}\n")
            if c.error:
                out.write("  engine error: " + c.error.rstrip().replace("\n", "\n  ") + "\n")
            for r in c.results:
                if verbose or not r.ok:
                    out.write(r.line() + "\n")
        for n in self.notes:
            out.write("note: " + n + "\n")
        w = self.worst()
        if w and self.exit_code != EXIT_MISSING:
            out.write(f"closest to its tolerance: {w[2].field} error/tolerance = {w[0]:.3g}  ({w[1]})\n")
        if self.missing:
            out.write(f"missing (exit code 2): {self.missing}\n")
        else:
            outcome = "pass" if self.exit_code == 0 else "fail"
            out.write(f"{self.tool} segment={self.segment} level={self.level} dtype={self.dtype} device={self.device}: "
                      f"{outcome} ({sum(c.ok for c in self.cases)}/{len(self.cases)} cases)\n")


def plan_cases(seg, models, *, nenv, seed, hidden=False, steps=1, groups=DEFAULT_GROUPS, opt=None):
    """The list of (model, xml, variant, nenv, seed, group, nstep, opt, checks) this run will compare."""
    variants = list(seg.variants) or [None]
    plan = []
    if not hidden:
        for model in models:
            for xml in mjref.model_files(model):
                for v in variants:
                    for g in range(groups):
                        plan.append(dict(model=model, xml=xml, variant=v, nenv=nenv, seed=seed, group=g, nstep=steps,
                                         opt=opt, checks=()))
        return plan
    hc = mjref.load_hidden_cases()
    names = list(models) + [m for m in hc.get("extra_models", {}) if m not in models]
    sizes = hc.get("nenv", [1, 7, 129])
    for mi, model in enumerate(names):
        for xi, xml in enumerate(mjref.model_files(model, hidden=True)):
            for v in variants:
                for si, hseed in enumerate(hc.get("seeds", [1001])):
                    # the largest size once per model (first file, first seed); the others take turns
                    small = [x for x in sizes if x != max(sizes)] or sizes
                    n = max(sizes) if (xi == 0 and si == 0) else small[(mi + xi + si) % len(small)]
                    checks = tuple(hc.get("checks", ())) if n == 7 or len(sizes) == 1 else ()
                    plan.append(dict(model=model, xml=xml, variant=v, nenv=n, seed=hseed, group=si, nstep=steps,
                                     opt=opt, checks=checks, optional=model not in models))
    for extra in hc.get("option_variants", []):
        if extra.get("segments") and seg.name.split("_")[0] not in extra["segments"] and seg.name not in extra["segments"]:
            continue
        for model in models:
            for xml in mjref.model_files(model, hidden=True):
                for v in variants:
                    plan.append(dict(model=model, xml=xml, variant=v, nenv=7, seed=hc.get("seeds", [1001])[0],
                                     group=7, nstep=steps, opt={**(opt or {}), **extra["opt"]}, checks=(),
                                     label=extra.get("name", "")))
    return plan


def consistency(case, got_a, got_b, tols, level, dtype, name):
    """Two runs of the same implementation must agree (permutation, batching): dense outputs only."""
    lvl = "kernel" if np.dtype(dtype) == np.float32 else "float64"
    tols = case_tolerances(case, tols, lvl).for_model(case.model)
    res = []
    for f in case_writes(case):
        a, b = got_a.get(f), got_b.get(f)
        if a is None or b is None or f in mjref.INT_FIELDS:
            continue
        if f in seglib.PATH_POINT_FIELDS:
            a, b = path_view(case, f, a), path_view(case, f, b)
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            res.append(FieldResult(f"{name}:{f}", False, kind="structure", msg=f"shapes differ {a.shape} / {b.shape}"))
            continue
        reset = np.array([bool(s.get("reset")) for s in case.expected])
        if reset.any() and a.shape[:1] == reset.shape:      # see compare(): not a trajectory to compare
            a = np.where(reset.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
        floor, tol = tols.lookup(case.key, f, lvl, case.nstep if case.seg.composite == "step" else None)
        excused = []
        if f == "wrap_xpos" and lvl != "float64":     # two float32 runs: twice the tangent-point allowance
            a, excused = tangent_excuse(case, a, b.astype(np.float64), 2 * seglib.TANGENT_Q, floor, tol)
        r = metrics.check_array(f"{name}:{f}", a, b.astype(np.float64), floor, tol, dtype)
        if excused:
            r.msg = tangent_note(excused)
        res.append(r)
    return res


def _by_outcome(case, dtype):
    """The permute / unbatched checks on a float32 solver (solve_cg, solve_newton): the other run is two float32 solves
    in another arrangement; it may stop at another iteration and land on another qacc, like a kernel against its
    NumPy reference (boxstack_elliptic, training, 7 environments, one at a time against the batch: qacc 1.16 x,
    qfrc_constraint 1.72 x the kernel tolerance).  So the other run is assessed by its outcome against MuJoCo (the
    float32 rule, segments.SOLVE32_*), which still catches one environment leaking into another."""
    return np.dtype(dtype) == np.float32 and case.seg.name in seglib.SOLVE32_SEGMENTS


def _agree_or_outcome(case, got_a, got_b, tols, level, dtype, name):
    """permute: the reordered run (put back in order) against the first run, or by its outcome (_by_outcome)."""
    if _by_outcome(case, dtype):
        res = compare(case, got_a, tols, level, dtype)
        for r in res:
            r.field = f"{name}:{r.field}"
        return res
    return consistency(case, got_a, got_b, tols, level, dtype, name)


def _singles_outcome(case, singles, tols, level, dtype, name):
    """unbatched under _by_outcome: each one-environment run against MuJoCo's answer for that environment, with the
    whole case's tolerances (its widening is a maximum over the environments); the worst result per field."""
    ct = case_tolerances(case, tols, level)
    worst = {}
    for e, got in enumerate(singles):
        sub = dataclasses.replace(case, nenv=1, inputs=[case.inputs[e]], expected=[case.expected[e]],
                                  extras={k: v[e:e + 1] for k, v in case.extras.items()})
        for r in compare(sub, got, ct, level, dtype):
            r.field = f"{name}:{r.field}"
            if r.field not in worst or (not r.ok and worst[r.field].ok) or (
                    r.ok == worst[r.field].ok and r.tol and worst[r.field].tol
                    and r.err / r.tol > worst[r.field].err / worst[r.field].tol):
                worst[r.field] = r
    return list(worst.values())


def is_optional_gap(planned, error):
    """True when a held-out EXTRA model (one the run did not name) meets a feature the engine declines with
    NotImplementedError.  A segment that is built in several stages (tendon: fixed and spatial first, wrapping
    later) is compared on the extra models only as far as it has got; the models the run names never get this
    pass."""
    return bool(planned.get("optional")) and isinstance(error.__cause__, NotImplementedError)


def run_comparison(adapter, segment, models, dtype, *, tols, nenv=4, seed=0, device="reference", level=None,
             hidden=False, steps=1, groups=DEFAULT_GROUPS, opt=None, tool="compare", on_case=None):
    """Compare one segment of an implementation with MuJoCo over models and groups.  Returns a Report."""
    dtype = np.dtype(dtype).name
    level = level or dtype
    rep = Report(tool, segment, level, dtype, device)
    try:
        seg = seglib.get(segment)
        if steps != 1 and seg.composite != "step":
            raise MissingPiece("--steps is meaningful only with --segment step and step_smooth.")
        if not 1 <= steps <= seglib.MAX_FREE_STEPS:
            raise MissingPiece(f"--steps must be between 1 and {seglib.MAX_FREE_STEPS} (longer trajectories are not "
                               "compared step by step).")
        if hasattr(adapter, "require_segment") and not seg.composite:
            for s in seg.engine_chain():
                adapter.require_segment(s, device)
        plan = plan_cases(seg, models, nenv=nenv, seed=seed, hidden=hidden, steps=steps, groups=groups, opt=opt)
        applied, compared = set(), 0
        for p in plan:
            case = build_case(seg, p["model"], p["xml"], variant=p["variant"], nenv=p["nenv"], seed=p["seed"],
                              group=p["group"], nstep=p["nstep"], opt=p["opt"])
            if case is None:
                continue
            applied.add(p["model"])
            label = case.label() + (f" [{p['label']}]" if p.get("label") else "")
            try:
                got, log = execute(adapter, case, dtype, device)
            except MissingPiece as e:
                if is_optional_gap(p, e):
                    rep.notes.append("not applicable (an extra model uses a feature this segment does not have "
                                     f"yet): {label}: {str(e)[:200]}")
                    continue
                raise
            except (adapters.EngineCrash, adapters.CapacityNA) as e:
                rep.cases.append(CaseReport(label, [], error=str(e)))
                continue
            except mjref.MujocoBlocked as e:
                rep.cases.append(CaseReport(label, [FieldResult("mujoco", False, kind="structure", msg=str(e))]))
                continue
            results = compare(case, got, tols, level, dtype, log)
            compared += compared_count(case, results)
            for chk in p.get("checks", ()):
                if chk == "permute" and case.nenv >= 2:
                    order = np.random.default_rng(case.seed).permutation(case.nenv)
                    got_p, _ = execute(adapter, case, dtype, device, env_order=order)
                    inv = np.argsort(order)
                    got_back = {k: (np.asarray(v)[inv] if np.ndim(v) >= 1 and np.shape(v)[0] == case.nenv else v)
                                for k, v in got_p.items()}
                    results += _agree_or_outcome(case, got_back, got, tols, level, dtype, "permute")
                if chk == "unbatched" and case.nenv >= 2:
                    singles = [execute(adapter, case, dtype, device, env_order=[i])[0] for i in range(case.nenv)]
                    if _by_outcome(case, dtype):
                        results += _singles_outcome(case, singles, tols, level, dtype, "unbatched")
                        continue
                    merged = {}
                    for f in case_writes(case):
                        if all(s.get(f) is not None for s in singles):
                            merged[f] = np.concatenate([np.asarray(s[f]) for s in singles], axis=0)
                    results += consistency(case, merged, got, tols, level, dtype, "unbatched")
            rep.cases.append(CaseReport(label, results))
            if on_case:
                on_case(case, got, results)
        missing_models = [m for m in models if m not in applied]
        if missing_models:
            raise MissingPiece(f"Models {', '.join(missing_models)} have nothing for segment {segment} to compute "
                               "(--models must name models the segment applies to).")
        if compared == 0 and all(c.ok for c in rep.cases):  # a failure is a failure, never "nothing to compare"
            raise MissingPiece(f"Segment {segment} compared nothing on these models and states (no contact, or no "
                               "row of this family); choose other models.")
    except MissingPiece as e:
        rep.missing = str(e)
    return rep
