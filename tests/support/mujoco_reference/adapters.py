"""Adapters: the ONE way the comparison code reaches an implementation.

  EngineAdapter   the real engine, through its loader and launcher:
                    neuron_sim.runtime.loader.put_model(mjm) -> Model
                    neuron_sim.runtime.loader.put_data(mjm, mjd_list, m, dtype) -> Data
                    neuron_sim.runtime.loader.get_data(m, d) -> dict[str, np.ndarray]
                    neuron_sim.runtime.launcher.run_segment(m, d, segment, *, device) -> Data
                    neuron_sim.runtime.launcher.run_plan(m, d, *, device, nstep) -> Data
                  Inputs that are not MjData fields (rays) are written with dataclasses.replace(d, ...).
                  Read as data, never run (found with neuron_sim.ops.locate(<segment>, "static")):
                    BINDING.writes      which fields a segment returns
                    KERNEL_WRITES       optional: the fields of the segment's declared_only set (the tendon
                        path) its kernel returns, when fewer than the NumPy reference's (runner.undeclared_writes)
                    make_contact_params(m) of the contact_params unit: per candidate slot geom, dim,
                        includemargin: how a candidate-only narrow phase is decoded (runner.decode_candidates)
  GoldenAdapter   MuJoCo C's own outputs dressed up as an engine: fixed slots, padded and shuffled contacts
                  and constraint rows, the requested dtype.  It is how the comparison code itself is checked
                  without an engine, and how tolerances are measured:
                    mode "exact"    MuJoCo as it is (for solver segments: MuJoCo's own CG / Newton at the
                                    operating point, which is NOT the converged reference)
                    mode "round"    a perfect float32 implementation: model constants and every input
                                    rounded to float32, outputs rounded to float32
                    mode "perturb"  every input nudged by one unit in the last place (float64): how much a
                                    differently ordered float64 implementation may differ
                    mode "chain"    as "round", and in a composite segment (run_plan) after each stage of the
                                    forward pass what the stage wrote is moved by up to 2 float32 units in
                                    the last place and every field is rounded to float32 again: a float32
                                    engine computes and stores every intermediate field in float32, and an
                                    ill-conditioned stage amplifies that (mjref.Float32Stages)
                    mode "arith"    as "round", and the factorisation of M and the two substitutions are
                                    carried out in float32 arithmetic (mjref.factor_arith, solve_arith):
                                    in factor_m / solve_m / acceleration (there with the sum of the
                                    forces too), and as two stages of "chain" in a composite (same random
                                    moves as "chain"); in solve_cg / solve_newton (and after the solver stage
                                    of a composite) efc_force and qfrc_constraint are recomputed from the
                                    rounded qacc in float32 arithmetic (mjref.constraint_force_arith).
                                    In constraint_assemble, constraint_limit* (and mj_makeConstraint's
                                    stage of a composite) the distance of every joint and tendon limit
                                    row is computed in float32 arithmetic (mjref.limit_pos_arith)
                    mode "converged"  MuJoCo with its iterative convex collision run to convergence
                                    (mjref.CCD_CONVERGED): how far MuJoCo's own answer at the default
                                    ccd_tolerance is from the answer its algorithm converges to
                    mode "lsexact"  MuJoCo's own solver with a line search that runs to the minimiser
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import os

import numpy as np

from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import segments as seglib
from tests.support.mujoco_reference.mjref import MissingPiece, mj

DENSE_EXPORT = (
    "qpos", "qvel", "act", "time", "qacc", "qacc_warmstart", "ctrl",
    "xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "geom_xpos", "geom_xmat", "site_xpos",
    "site_xmat", "subtree_com", "cinert", "cdof", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir",
    "ten_length", "ten_J", "crb", "M", "ten_velocity", "actuator_velocity", "cvel", "cdof_dot",
    "subtree_linvel", "subtree_angmom", "qfrc_bias", "qfrc_spring", "qfrc_damper", "qfrc_gravcomp", "qfrc_fluid",
    "qfrc_passive", "actuator_length", "actuator_moment", "act_dot", "actuator_force", "qfrc_actuator",
    "qfrc_smooth", "qacc_smooth", "qfrc_constraint", "cacc", "cfrc_int", "cfrc_ext", "sensordata", "qfrc_inverse",
)


CHIP_DEVICE = "/dev/neuron0"


def need_chip():
    """device="trn" needs the chip.  Raises MissingPiece on a machine without it."""
    if not os.path.exists(CHIP_DEVICE):
        raise MissingPiece(f"This machine has no Trainium chip ({CHIP_DEVICE} not found). device=trn and the "
                           "chip-level comparisons run on a machine with the chip.")


class EngineCrash(Exception):
    """The engine raised while running a segment.  Exit code 1."""


class CapacityNA(Exception):
    """A kernel's build declared that this model does not fit on the chip (the engine raised an exception
    whose class is named CapacityError).  The kernel is 'not applicable (capacity)' on that model."""


def _is_capacity(e):
    return any(c.__name__ == "CapacityError" for c in type(e).__mro__)


# --------------------------------------------------------------------------------------------------
# golden
# --------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class GoldenModel:
    """The model of a GoldenAdapter: the MjModel as given, and its rounded / re-optioned copies made on demand."""

    mjm: object          # as given (options already set by the caller)
    mjm32: object = None
    mjm_conv: object = None


@dataclasses.dataclass
class GoldenData:
    """The data of a GoldenAdapter: one MjData per environment, the requested dtype, extra inputs and outputs."""

    ds: list
    dtype: np.dtype
    extras: dict = dataclasses.field(default_factory=dict)
    aux: list = None

    def clone(self):
        return GoldenData([copy.copy(d) for d in self.ds], self.dtype, dict(self.extras),
                          [dict(a) for a in self.aux] if self.aux else None)


_GOLDEN_CHAIN = {
    "factor_m": lambda mjm, d, ctx: mj.mj_factorM(mjm, d),
    "solve_m": lambda mjm, d, ctx: _solve_only(mjm, d),
}


# segments with a step that loses more in float32 arithmetic than rounding its inputs shows: their "arith" form
_GOLDEN_ARITH = {
    "factor_m": lambda mjm, d, ctx: mjref.factor_arith(mjm, d),
    "solve_m": lambda mjm, d, ctx: mjref.solve_arith(mjm, d),
    "acceleration": lambda mjm, d, ctx: mjref.acceleration_arith(mjm, d),
    # the solver itself stays MuJoCo's (float64 from rounded inputs); the forces that belong to its rounded
    # qacc are recomputed in float32 arithmetic
    "solve_cg": lambda mjm, d, ctx: mjref._fwd_constraint_arith(mjm, d),
    "solve_newton": lambda mjm, d, ctx: mjref._fwd_constraint_arith(mjm, d),
}
# segments that assemble joint and tendon limit rows: efc_pos in float32 arithmetic (mjref.limit_pos_arith)
for _seg in ("constraint_assemble", "constraint_limit", "constraint_limit_joint", "constraint_limit_tendon"):
    _GOLDEN_ARITH[_seg] = mjref._constraint_rows_arith
ARITH_SEGMENTS = tuple(_GOLDEN_ARITH)
# GoldenAdapter("lsexact"): the line-search budget of the solver's reference answer (segments.REFERENCE_SOLVER)
LS_EXACT_ITERATIONS = seglib.REFERENCE_SOLVER["ls_iterations"]
# Only CG: its direction carries the previous ones, so where each line search stops changes the whole path.
# Newton built from the engine's own parts meets MuJoCo's own run to 1e-8 on every model; there "lsexact"
# would only move the gradient (quadruped: 1.4e6) and let a wrong Newton through.
LS_EXACT_SEGMENTS = frozenset({"solve_cg"})


def _solve_only(mjm, d):
    x = np.zeros((1, mjm.nv))
    mj.mj_solveM(mjm, d, x, np.ascontiguousarray(d.qfrc_smooth.reshape(1, -1)))
    d.qacc_smooth[:] = x[0]


class GoldenAdapter:
    """MuJoCo's own outputs behind the adapter interface, in one of the modes the module docstring lists."""

    def __init__(self, mode="round", pad=3, shuffle_seed=12345, perturb_ulps=1.0):
        assert mode in ("exact", "round", "perturb", "chain", "arith", "converged", "lsexact")
        self.mode = mode
        self.rounds = mode in ("round", "chain", "arith")
        self.pad = pad
        self.shuffle_seed = shuffle_seed
        self.perturb_ulps = perturb_ulps
        self.name = f"golden[{mode}]"

    # -- loader side ---------------------------------------------------------------------------------
    def put_model(self, mjm):
        return GoldenModel(copy.copy(mjm))

    def _model(self, m, dtype):
        if self.rounds and np.dtype(dtype) == np.float32:
            if m.mjm32 is None:
                m.mjm32 = mjref.round_model_f32(m.mjm)
            return m.mjm32
        if self.mode == "converged":
            if m.mjm_conv is None:
                m.mjm_conv = mjref.with_options(m.mjm, mjref.CCD_CONVERGED)
            return m.mjm_conv
        if self.mode == "lsexact":
            # MuJoCo's own solver with a line search that runs until it has the minimiser along the search
            # direction: a model may cap opt.ls_iterations (humanoid: 4) where MuJoCo's own search
            # (engine_solver.c PrimalSearch) has not got there yet.  Used at a fixed solver budget only.
            if m.mjm_conv is None:
                m.mjm_conv = mjref.with_options(m.mjm, {"ls_iterations": LS_EXACT_ITERATIONS})
            return m.mjm_conv
        return m.mjm

    def put_data(self, mjm, mjd_list, m, dtype):
        dtype = np.dtype(dtype)
        ds = [copy.copy(d) for d in mjd_list]
        if self.rounds and dtype == np.float32:
            for d in ds:
                mjref.round_data_f32(d)
        elif self.mode == "perturb":
            rng = np.random.default_rng(self.shuffle_seed + 7)
            for d in ds:
                mjref.perturb_data(d, rng, self.perturb_ulps)
        return GoldenData(ds, dtype)

    def set_inputs(self, m, d, **fields):
        d = d.clone()
        for k, v in fields.items():
            v = np.asarray(v, dtype=np.float64)
            if self.rounds and d.dtype == np.float32:
                v = v.astype(np.float32).astype(np.float64)
            d.extras[k] = v
        return d

    # -- launcher side -------------------------------------------------------------------------------
    def _ctx(self, d, env, nstep=1):
        ctx = {"nstep": nstep}
        for k, v in d.extras.items():
            ctx[k] = v[env]
        return ctx

    def run_segment(self, m, d, segment, *, device="reference"):
        out = d.clone()
        mjm = self._model(m, d.dtype)
        fn = _GOLDEN_CHAIN.get(segment) or seglib.get(segment).compute
        if self.mode == "arith" and d.dtype == np.float32:
            fn = _GOLDEN_ARITH.get(segment, fn)
        out.aux = out.aux or [dict() for _ in out.ds]
        with mjref.unblocked():
            for env, di in enumerate(out.ds):
                extra = fn(mjm, di, self._ctx(out, env))
                if extra:
                    out.aux[env].update(extra)
        return out

    def run_plan(self, m, d, *, device="reference", nstep=1):
        out = d.clone()
        mjm = self._model(m, d.dtype)
        f32 = self.rounds and d.dtype == np.float32
        rng = np.random.default_rng(self.shuffle_seed + 11)
        with mjref.unblocked():
            for di in out.ds:
                if self.mode in ("chain", "arith") and f32:
                    store, arith = mjref.Float32Stages(di, rng), self.mode == "arith"
                    if nstep == 0:
                        mjref.staged_forward(mjm, di, store, arith32=arith)
                        mj.mj_rnePostConstraint(mjm, di)
                        mj.mj_subtreeVel(mjm, di)
                    for _ in range(nstep):
                        mjref.staged_step(mjm, di, store, arith32=arith)
                    continue
                if nstep == 0:
                    mjref.finish_forward(mjm, di)
                for _ in range(nstep):
                    mj.mj_step(mjm, di)
                    if f32:  # a float32 engine keeps its state in float32 between steps
                        for n in ("qpos", "qvel", "act", "qacc_warmstart"):
                            a = getattr(di, n)
                            a[...] = a.astype(np.float32)
                        di.time = float(np.float32(di.time))
        return out

    # -- read back -----------------------------------------------------------------------------------
    def get_data(self, m, d):
        mjm = m.mjm
        fl = d.dtype
        out = {}
        for name in DENSE_EXPORT:
            out[name] = np.stack([mjref.dense(mjm, di, name) for di in d.ds]).astype(fl)
        for name in seglib.PATH_FIELDS:     # the tendon path as MjData holds it (segments.PATH_FIELDS)
            a = np.stack([np.array(getattr(di, name)) for di in d.ds])
            out[name] = a.astype(np.int32) if name in mjref.INT_FIELDS else a.astype(fl)
        rng = np.random.default_rng(self.shuffle_seed)
        cons = [mjref.contacts(mjm, di) for di in d.ds]
        nslot = max(len(c["dist"]) for c in cons) + self.pad
        nenv = len(d.ds)
        c_out = {
            "dist": np.ones((nenv, nslot)), "pos": np.zeros((nenv, nslot, 3)), "frame": np.zeros((nenv, nslot, 9)),
            "includemargin": np.zeros((nenv, nslot)), "friction": np.zeros((nenv, nslot, 5)),
            "solref": np.zeros((nenv, nslot, 2)), "solreffriction": np.zeros((nenv, nslot, 2)),
            "solimp": np.zeros((nenv, nslot, 5)),
        }
        c_geom = np.full((nenv, nslot, 2), -1, dtype=np.int32)
        c_dim = np.zeros((nenv, nslot), dtype=np.int32)
        slot_of = []
        for e, c in enumerate(cons):
            slots = rng.permutation(nslot)[: len(c["dist"])]
            slot_of.append({i: int(s) for i, s in enumerate(slots)})
            for i, s in enumerate(slots):
                for f in c_out:
                    c_out[f][e, s] = c[f][i]
                c_geom[e, s] = c["geom"][i]
                c_dim[e, s] = c["dim"][i]
        for f, a in c_out.items():
            out["contact_" + f] = a.astype(fl)
        out["contact_geom"], out["contact_dim"] = c_geom, c_dim
        efcs = [mjref.efc(mjm, di, carried=True) for di in d.ds]
        nrow = max(len(x["type"]) for x in efcs) + self.pad
        e_out = {f: np.zeros((nenv, nrow) + ((mjm.nv,) if f == "J" else ())) for f in mjref.EFC_FIELDS_CARRIED}
        e_type = np.full((nenv, nrow), -1, dtype=np.int32)
        e_id = np.full((nenv, nrow), -1, dtype=np.int32)
        e_act = np.zeros((nenv, nrow), dtype=bool)
        for e, x in enumerate(efcs):
            n = len(x["type"])
            if not n:
                continue
            # shuffle whole constraints, keep the order of rows inside one (type, id)
            groups, order = {}, []
            for r in range(n):
                k = (int(x["type"][r]), int(x["id"][r]))
                if k not in groups:
                    groups[k] = []
                    order.append(k)
                groups[k].append(r)
            perm = [order[i] for i in rng.permutation(len(order))]
            rows = [r for k in perm for r in groups[k]]
            dest = np.sort(rng.permutation(nrow)[:n])
            for r, s in zip(rows, dest, strict=True):
                for f in e_out:
                    e_out[f][e, s] = x[f][r]
                t = int(x["type"][r])
                e_type[e, s] = t
                e_id[e, s] = slot_of[e][int(x["id"][r])] if t in mjref.CONTACT_TYPES else int(x["id"][r])
                e_act[e, s] = True
        for f, a in e_out.items():
            out["efc_" + f] = a.astype(fl)
        out["efc_type"], out["efc_id"], out["efc_active"] = e_type, e_id, e_act
        if d.aux:
            keys = set().union(*[a.keys() for a in d.aux])
            for k in keys:
                vals = [a[k] for a in d.aux]
                if k == "broadphase_geom":
                    width = max(len(v) for v in vals) + self.pad
                    arr = np.full((nenv, width, 2), -1, dtype=np.int32)
                    for e, v in enumerate(vals):
                        arr[e, : len(v)] = v
                    out[k] = arr
                elif k in mjref.INT_FIELDS:
                    out[k] = np.stack(vals).astype(np.int32)
                else:
                    out[k] = np.stack(vals).astype(fl)
        return out


# --------------------------------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------------------------------

# The repository root, four folders above this file.
_REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_LOADER = "neuron_sim.runtime.loader"
_LAUNCHER = "neuron_sim.runtime.launcher"


class EngineAdapter:
    """neuron_sim, imported from the repository this file is in (or from `root`).  Nothing else in this
    package touches the engine.

    `root` must already be importable (the test configuration puts the repository root on the import path);
    the adapter checks that the neuron_sim it imports lives under `root` and refuses any other copy."""

    name = "neuron_sim"

    def __init__(self, root=None):
        root = os.path.abspath(root or _REPOSITORY)
        self.root = root
        if importlib.util.find_spec("neuron_sim") is None:
            raise MissingPiece(f"The package neuron_sim cannot be found (expected under {root}). Run the tests "
                               "from the root of the engine repository.")
        try:
            pkg = importlib.import_module("neuron_sim")
        except Exception as e:
            raise MissingPiece(f"Importing neuron_sim failed: {type(e).__name__}: {e}") from e
        pkg_file = os.path.abspath(getattr(pkg, "__file__", "") or "")
        if not pkg_file.startswith(root + os.sep):
            raise MissingPiece(f"The neuron_sim that was imported is at {pkg_file}, not under {root}.")
        self.loader = self._module(_LOADER, ("put_model", "put_data", "get_data"))
        self.launcher = self._module(_LAUNCHER, ("run_segment", "run_plan"))

    @staticmethod
    def _module(name, needs):
        if importlib.util.find_spec(name) is None:
            raise MissingPiece(f"The module {name} cannot be found.")
        try:
            mod = importlib.import_module(name)
        except Exception as e:
            raise MissingPiece(f"Importing {name} failed: {type(e).__name__}: {e}") from e
        for fn in needs:
            if not callable(getattr(mod, fn, None)):
                raise MissingPiece(f"{name} has no function {fn} (one of the entry points the adapter calls).")
        return mod

    @staticmethod
    def _static(segment):
        """The static role of a unit (neuron_sim.ops.locate(segment, "static")), or None when the engine has no
        unit of that name or the unit has no static role."""
        from neuron_sim import ops

        try:
            return ops.locate(segment, "static")
        except ops.MissingOperator:
            return None
        except Exception as e:
            raise MissingPiece(f"Importing the static role of {segment} failed: {type(e).__name__}: {e}") from e

    def binding_writes(self, segment):
        """BINDING.writes of the segment's static role (the fields the segment returns), or None when there is no
        such role or no BINDING."""
        mod = self._static(segment)
        if mod is None:
            return None
        writes = getattr(getattr(mod, "BINDING", None), "writes", None)
        return None if writes is None else tuple(str(f) for f in writes)

    def kernel_writes(self, segment):
        """KERNEL_WRITES of the segment's static role, or None when it does not declare one (the kernel then
        returns BINDING.writes, like the NumPy reference).  These are the fields of seg.declared_only the kernel
        returns while the NumPy reference already returns more (runner.undeclared_writes); read as data, never
        run."""
        mod = self._static(segment)
        if mod is None:
            return None
        writes = getattr(mod, "KERNEL_WRITES", None)
        return None if writes is None else tuple(str(f) for f in writes)

    def candidate_table(self, m):
        """Per candidate slot: geom (ncand, 2), dim (ncand,), includemargin (ncand,) -- the table the shared contact
        compaction reads (make_contact_params of the contact_params unit's static role)."""
        mod = self._static("contact_params")
        if mod is None:
            raise MissingPiece("The engine has no contact_params unit with a static role.")
        if not callable(getattr(mod, "make_contact_params", None)):
            raise MissingPiece("The static role of contact_params has no function make_contact_params.")
        try:
            p = mod.make_contact_params(m)
            return {f: np.asarray(getattr(p, f)) for f in ("geom", "dim", "includemargin")}
        except AttributeError as e:
            raise MissingPiece("The result of make_contact_params(m) lacks a field (geom, dim and includemargin "
                               f"are needed, per candidate slot): {e}") from e

    def require_segment(self, segment, device):
        """Raise MissingPiece (exit code 2, not 1) when the piece to be compared simply is not there."""
        role = "reference" if device == "reference" else "kernel"
        what = "NumPy reference" if device == "reference" else "kernel"
        from neuron_sim import ops

        try:
            present = bool(getattr(ops.get(segment), role))
        except ops.MissingOperator:
            present = False
        if not present:
            raise MissingPiece(f"Segment {segment} has no {what}: the engine has no unit {segment} with a "
                               f"{role} role.")

    def put_model(self, mjm):
        try:
            return self.loader.put_model(mjm)
        except NotImplementedError as e:
            raise MissingPiece(f"The engine's loader does not support this model: {e}") from e

    def put_data(self, mjm, mjd_list, m, dtype):
        try:
            return self.loader.put_data(mjm, list(mjd_list), m, np.dtype(dtype))
        except NotImplementedError as e:
            raise MissingPiece(f"The engine's loader does not support the data of this model: {e}") from e

    def get_data(self, m, d):
        out = self.loader.get_data(m, d)
        if not isinstance(out, dict):
            raise EngineCrash(f"get_data must return dict[str, np.ndarray], got {type(out).__name__}")
        return {str(k).replace(".", "_"): v for k, v in out.items()}

    def set_inputs(self, m, d, **fields):
        dtype = None
        for f in dataclasses.fields(d) if dataclasses.is_dataclass(d) else ():
            v = getattr(d, f.name, None)
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
                dtype = v.dtype
                break
        if not dataclasses.is_dataclass(d):
            raise MissingPiece("Data is not a dataclass, so extra inputs such as rays cannot be written with "
                               "dataclasses.replace.")
        names = {f.name for f in dataclasses.fields(d)}
        missing = [k for k in fields if k not in names]
        if missing:
            raise MissingPiece(f"Data has no field {', '.join(missing)} (the inputs of this segment are not MjData "
                               "fields; they must be in the field table).")
        return dataclasses.replace(d, **{k: np.asarray(v).astype(dtype or np.float64) for k, v in fields.items()})

    def run_segment(self, m, d, segment, *, device="reference"):
        try:
            return self.launcher.run_segment(m, d, segment, device=device)
        except Exception as e:
            if device != "reference" and _is_capacity(e):
                raise CapacityNA(f"The kernel of segment {segment} declares that this model does not fit: {e}") from e
            if isinstance(e, NotImplementedError):
                raise MissingPiece(f"Segment {segment} is not implemented for device={device}: {e}") from e
            raise

    def run_plan(self, m, d, *, device="reference", nstep=1):
        try:
            return self.launcher.run_plan(m, d, device=device, nstep=nstep)
        except NotImplementedError as e:
            raise MissingPiece(f"run_plan is not implemented for device={device}: {e}") from e
