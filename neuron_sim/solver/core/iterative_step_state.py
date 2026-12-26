"""Exchange at the assembled, pre-warm-start velocity boundary (not a solver).

Data and Model are borrowed unchanged for one frame. Solver arguments are
environment-first snapshots; exits belong to the caller. ``efc_force`` encodes
the caller's row forces (impulse / dt) in the assembled row layout. With
per-environment body records the bodies take the record mass, inertia and centre
of mass from ``cinert``, ``xipos`` and ``xpos``. Generalized and maximal velocities are alternative
free inputs, not successive updates. Only PGSHistory crosses a frame boundary:
replace it even on empty frames, reset recycled environments and discard it
on model or environment-order changes. TGS always starts a fresh local clock.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, ConeType, ConstraintType, JointType

OPERATOR = Operator(
    name="iterative_step_state",
    summary="Solver inputs and exits exchanged at the assembled, pre-warm-start velocity boundary.",
    reference=(),
    kernel=(),
    static=("STAGES", "BINDING", "PGSHistory", "TGSExit", "IterativeStepState"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ('mj_fwdPosition', 'mj_comVel', 'mj_referenceConstraint')
BINDING = Binding('iterative_step_state', (
    'efc_type', 'efc_id', 'efc_active', 'efc_J', 'efc_aref', 'efc_frictionloss', 'efc_pos', 'efc_margin',
    'qvel', 'cvel', 'subtree_com', 'xipos', 'ximat', 'xquat', 'xmat', 'xaxis',
    'contact_cand', 'contact_geom', 'contact_dim', 'contact_frame', 'contact_pos', 'contact_dist',
    'contact_includemargin', 'contact_friction',
), ())


@dataclass(frozen=True)
class PGSHistory:
    """Independent row and contact caches, never TGS traces."""

    mixed: tuple | None = None
    rigid: tuple | None = None

    def __post_init__(self):
        for cache, fields in ((self.mixed, ('efc_type', 'efc_id', 'direction', 'valid', 'impulse', 'timestep')),
                              (self.rigid, ('contact_id', 'valid', 'frame', 'impulse'))):
            if cache is not None and getattr(cache, '_fields', None) != fields:
                raise TypeError(f'expected PGS history fields {fields}')

    def previous(self, port, data):
        cache = getattr(self, port)
        if cache is not None and (cache.valid.shape[0] != data.nenv or cache.impulse.dtype != data.dtype):
            raise ValueError('PGS history batch or precision changed')
        return cache

    def reset(self, mask):
        def clear(cache):
            if cache is None:
                return None
            if mask.dtype != np.bool_ or mask.shape != cache.valid.shape[:1]:
                raise ValueError('expected one reset bit per environment')
            return cache._replace(valid=cache.valid & ~mask[:, None])

        return PGSHistory(clear(self.mixed), clear(self.rigid))


@dataclass(frozen=True)
class TGSExit:
    """Entry times and post-integration times (E,S); trace time axis is 2."""

    entry: np.ndarray
    end: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    cvel: np.ndarray
    trace: tuple


def _inverse(values, moving):
    return np.divide(1, values, out=np.zeros_like(values), where=moving & (values > 0))


def _inverse_tensor(tensor, moving):
    """Inverse of symmetric (..., 3, 3) inertia tensors over their positive principal moments, zero elsewhere.

    A tensor with a non-finite entry (a diverged environment) gets a NaN inverse instead of stopping the whole
    batch: the eigen solver never converges on NaN. The device inverse (an adjugate) gives NaN there too, so
    the diverged environment stays NaN in its own row and the other environments are unchanged.
    """
    finite = np.isfinite(tensor).all(axis=(-2, -1))[..., None, None]
    moments, axes = np.linalg.eigh(np.where(finite, tensor, 0))
    scale = _inverse(moments, np.broadcast_to(moving[..., None], moments.shape))
    return np.where(finite, (axes * scale[..., None, :]) @ axes.swapaxes(-1, -2), np.nan)


# Fields a host solve reads to follow per-environment body records: the record centre-of-mass pass
# writes ``cinert`` (and ``xipos``) from the records, and the body origins give the record centre of mass
# in the body frame.
_RECORD_READS = ('cinert', 'xpos')


def _records_declared(model):
    """True when ``model`` declares per-environment body records (a centre-of-mass pass that reads them)."""
    from neuron_sim.rigid.core.body_override_com_pos.static import body_records

    return body_records(model, strict=False) is not None


def _record_bodies(data):
    """``(mass, world inertia, centre of mass)`` of every body from the batch, for per-environment records.

    The records of ``ns.rigid.Options(body_override=...)`` or ``ns.randomize.Options(mass=..., com=...,
    shape=...)`` reach the step through their centre-of-mass pass, which writes ``xipos`` (the record
    centre of mass) and ``cinert`` (mass, mass times the offset from the subtree centre and the inertia
    about that centre, world axes). Returns mass (nenv, nbody), the inertia about each body's centre of
    mass in world axes (nenv, nbody, 3, 3) and the centre of mass in the body frame (nenv, nbody, 3).
    """
    missing = [name for name in (*_RECORD_READS, 'xipos', 'xmat') if not hasattr(data, name)]
    if missing:
        raise ValueError(f'the solve follows per-environment body records and needs the fields {missing}')
    cinert = data.cinert
    mass = cinert[..., 9]
    offset = np.divide(cinert[..., 6:9], mass[..., None], out=np.zeros_like(cinert[..., 6:9]),
                       where=mass[..., None] > 0)
    tensor = np.empty((*mass.shape, 3, 3), cinert.dtype)
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        tensor[..., i, j] = tensor[..., j, i] = cinert[..., k]
    eye = np.eye(3, dtype=cinert.dtype)
    shift = (np.sum(offset * offset, axis=-1)[..., None, None] * eye - offset[..., :, None] * offset[..., None, :])
    inertia = tensor - mass[..., None, None] * shift
    xmat = np.reshape(data.xmat, (*mass.shape, 3, 3))
    ipos = np.einsum('...ji,...j->...i', xmat, data.xipos - data.xpos)
    return mass, inertia, ipos


class IterativeStepState:
    """Fixed row addresses precede any solver permutation.

    A row key is (efc_type, source, direction). Noncontact source is the
    object id; contact efc_id is only a compact slot, source is the original
    candidate. Direction is component/edge ordinal or +1 lower, -1 upper.
    Inactive slots retain layout metadata but contribute no live history.
    """

    def __init__(self, model, data):
        self.model = model.cast(data.dtype)
        self.data = data
        self.dt = data.dtype.type(model.opt.timestep)
        layout = make_constraint_layout(model)
        if not (np.all(data.efc_type == layout.efc_type) and np.all(data.efc_id == layout.efc_id)):
            raise ValueError('row source differs from assembly layout')
        self.env = np.arange(data.nenv)[:, None]
        self.mixed_rows = np.flatnonzero(layout.efc_type < ConstraintType.CONTACT_FRICTIONLESS)
        self.joint_rows = np.flatnonzero(layout.efc_type == ConstraintType.LIMIT_JOINT)
        self.direction = np.empty(layout.nefc_max, np.int32)
        for row, (kind, obj) in enumerate(zip(layout.efc_type, layout.efc_id, strict=True)):
            component = row - layout.starts[kind, obj]
            if kind in (ConstraintType.LIMIT_JOINT, ConstraintType.LIMIT_TENDON):
                component = 1 if component == 0 else -1
                if kind == ConstraintType.LIMIT_JOINT and model.jnt_type[obj] == JointType.BALL:
                    component = -1
            self.direction[row] = component

        self.source = data.efc_id.copy()
        contacts = layout.efc_type >= ConstraintType.CONTACT_FRICTIONLESS
        slots = layout.efc_id[contacts]
        self.source[:, contacts] = data.contact_cand[:, slots]
        self.valid = np.zeros_like(data.contact_cand, dtype=bool)
        assigned = layout.contact_efc_address >= 0
        self.valid[:, assigned] = data.efc_active[:, layout.contact_efc_address[assigned]]
        if not np.array_equal(self.valid[:, slots], data.efc_active[:, contacts]):
            raise ValueError('partial contact block')
        params = make_contact_params(model)
        cand = data.contact_cand[self.valid]
        if (np.any((cand < 0) | (cand >= len(params.dim))) or np.any(params.dim[cand] != data.contact_dim[self.valid])
                or np.any(params.geom[cand] != data.contact_geom[self.valid])):
            raise ValueError('invalid contact source')

    def mixed(self, inv_mass, iterations, history=None, order=None):
        """Caller supplies dense generalized inverse mass, not body weights.

        Row target integrates assembly's reference acceleration from J qvel.
        order is an optional per-environment permutation of mixed row slots.
        """
        data = self.data
        if inv_mass.shape != (data.nenv, self.model.nv, self.model.nv) or inv_mass.dtype != data.dtype:
            raise ValueError('expected matching generalized inverse mass')
        rows = np.broadcast_to(self.mixed_rows, (data.nenv, len(self.mixed_rows)))
        if order is not None:
            if order.shape != rows.shape or not np.all(np.sort(order, axis=1) == np.arange(rows.shape[1])):
                raise ValueError('expected mixed row permutation')
            rows = self.mixed_rows[order]
        index = self.env, rows
        active = data.efc_active[index]
        jac = np.where(active[..., None], data.efc_J[index], 0)
        speed = (jac @ data.qvel[..., None])[..., 0]
        return dict(qvel=data.qvel.copy(), inv_mass=inv_mass.copy(), efc_J=jac,
                    target_vel=np.where(active, speed + self.dt * data.efc_aref[index], 0),
                    efc_type=data.efc_type[index], efc_id=self.source[index], direction=self.direction[rows],
                    efc_active=active, efc_frictionloss=np.where(active, data.efc_frictionloss[index], 0),
                    timestep=np.full(data.nenv, self.dt), iterations=iterations,
                    history=None if history is None else history.previous('mixed', data))

    def records(self):
        """``(mass, world inertia, centre of mass in the body frame)`` of the bodies, or None.

        None when the model uses its own body records; with per-environment records
        (``ns.rigid.Options(body_override=...)``, ``ns.randomize.Options``) see :func:`_record_bodies`.
        Looked up once.
        """
        if not hasattr(self, '_records'):
            self._records = _record_bodies(self.data) if _records_declared(self.model) else None
        return self._records

    def world_inertia(self):
        """Inertia (nenv, nbody, 3, 3) of every body about its centre of mass, in world axes."""
        found = self.records()
        if found is None:
            return (self.data.ximat * self.model.body_inertia[:, None, :]) @ self.data.ximat.swapaxes(-1, -2)
        return found[1]

    def _bodies(self):
        """COM twists, inverse masses and world inverse inertias of the bodies.

        With per-environment body records (``ns.rigid.Options(body_override=...)``,
        ``ns.randomize.Options``) their mass and inertia replace the model's.
        """
        model, data = self.model, self.data
        moving = model.body_treeid >= 0
        found = self.records()
        if found is None:
            mass = _inverse(model.body_mass, moving)
            inertia = _inverse(model.body_inertia, moving[:, None])
            world = (data.ximat * inertia[:, None, :]) @ data.ximat.swapaxes(-1, -2)
        else:
            mass = _inverse(found[0], moving)
            world = _inverse_tensor(found[1], moving)
        velocity = data.cvel.copy()
        velocity[..., 3:] += np.cross(velocity[..., :3], data.xipos - data.subtree_com[:, model.body_rootid])
        return velocity, np.broadcast_to(mass, data.xipos.shape[:2]).copy(), world

    def _contacts(self):
        data, valid = self.data, self.valid
        geom = np.where(valid[..., None], data.contact_geom, 0)
        body = self.model.geom_bodyid[geom]
        arm = np.where(valid[..., None, None], data.contact_pos[:, :, None] - data.xipos[self.env[..., None], body], 0)
        frame = np.where(valid[..., None, None], data.contact_frame, 0)
        friction = np.where(valid[..., None] & (data.contact_dim[..., None] > np.array([1, 3, 4, 5])),
                            data.contact_friction[..., [0, 2, 3, 4]], 0)
        return body, arm, frame, friction

    def rigid(self, iterations, history=None):
        """World COM arms; scalar sliding, twist and two rolling caps."""
        velocity, mass, inertia = self._bodies()
        body, arm, frame, friction = self._contacts()
        return dict(cvel=velocity, inv_mass=mass, inv_inertia=inertia, body_id=body, arm=arm, frame=frame,
                    contact_id=np.where(self.valid, self.data.contact_cand, -1), valid=self.valid.copy(),
                    friction=friction, iterations=iterations,
                    history=None if history is None else history.previous('rigid', self.data))

    def efc_force(self, mixed=None, contacts=None, joints=None):
        """Row forces (env, nefc) in the encoding of the assembled rows, zero on every other row.

        mixed      (env, R) forces of the mixed rows ``mixed_rows`` (equality, friction loss, limits).
        joints     (env, J) forces of the joint-limit rows ``joint_rows`` (nonnegative into the limit).
        contacts   (env, C, 6) contact forces of each contact slot in its contact frame: normal, two
                   tangents, spin and two rolling. An elliptic cone row takes each component directly; a
                   pyramidal cone splits each (normal, tangent) pair over the two edges of that
                   direction, f = (share +/- tangent / friction) / 2, where direction k takes the normal
                   share |t_k| / mu_k + (normal - sum_j |t_j| / mu_j) / (dim - 1): the edges sum to the
                   normal force, their difference times the friction gives the tangent force, and every
                   edge is nonnegative while the friction force lies in the pyramid (an edge is negative
                   only where it leaves the pyramid). Frictionless contacts take the normal force.
                   Inactive slots stay zero.
        """
        model, data = self.model, self.data
        force = np.zeros(data.efc_force.shape, data.dtype)
        if mixed is not None and len(self.mixed_rows):
            force[:, self.mixed_rows] = mixed
        if joints is not None and len(self.joint_rows):
            force[:, self.joint_rows] = joints
        if contacts is None or not self.valid.any():
            return force
        address = make_constraint_layout(model).contact_efc_address
        pyramidal = model.opt.cone == ConeType.PYRAMIDAL
        live = self.valid & (address >= 0)
        for dim in np.unique(data.contact_dim[live]):
            env, slot = np.nonzero(live & (data.contact_dim == dim))
            row = address[slot]
            value = contacts[env, slot].astype(data.dtype)
            if dim == 1 or not pyramidal:
                for k in range(int(dim)):
                    force[env, row + k] = value[:, k]
                continue
            friction = data.contact_friction[env, slot]
            tangents = [np.divide(value[:, k + 1], friction[:, k], out=np.zeros_like(value[:, 0]),
                                  where=friction[:, k] > 0) for k in range(int(dim) - 1)]
            slack = (value[:, 0] - sum(np.abs(tangent) for tangent in tangents)) / data.dtype.type(dim - 1)
            for k, tangent in enumerate(tangents):
                share = np.abs(tangent) + slack
                force[env, row + 2 * k] = (share + tangent) / 2
                force[env, row + 2 * k + 1] = (share - tangent) / 2
        return force

    def temporal(self, substeps, iterations, *, joints=False, restitution=0, threshold=0):
        """Fresh COM-local anchors, fixed frame, no seed.

        joints adds assembled slide limits only, not generalized friction or
        angular rows. Coincident anchors at the child COM give zero initial
        separation; signed distance to the margin determines the target.
        """
        data, model = self.data, self.model
        velocity, mass, inertia = self._bodies()
        body, arm, frame, friction = self._contacts()
        basis = data.xmat[self.env[..., None], body]
        args = dict(xpos=data.xipos.copy(), xquat=data.xquat.copy(),
                    linear=velocity[..., 3:], angular=velocity[..., :3],
                    inv_mass=mass, inv_inertia=inertia, body=body, anchor=np.einsum('...ij,...i->...j', basis, arm),
                    frame=frame, gap0=np.where(self.valid, data.contact_dist - data.contact_includemargin, 0),
                    friction=friction[..., 0], valid=self.valid.copy(), timestep=self.dt, substeps=substeps,
                    iterations=iterations, restitution=restitution, threshold=threshold)
        if joints:
            rows = self.joint_rows
            joint = make_constraint_layout(model).efc_id[rows]
            if np.any(model.jnt_type[joint] != JointType.SLIDE):
                raise ValueError('TGS linear joint port requires slide limits')
            child = model.jnt_bodyid[joint]
            parent = model.body_parentid[child]
            pair = np.stack((parent, child), axis=-1)
            valid = data.efc_active[:, rows]
            rotation = data.xmat[:, parent].swapaxes(-1, -2)
            offset = data.xipos[:, child] - data.xipos[:, parent]
            local = (rotation @ offset[..., None])[..., 0]
            axis = (rotation @ data.xaxis[:, joint, :, None])[..., 0]
            side = np.broadcast_to(self.direction[rows], valid.shape)
            args.update(joint_body=np.broadcast_to(pair, (*valid.shape, 2)).copy(), joint_valid=valid,
                        local_anchor=np.stack((local, np.zeros_like(local)), axis=2), local_axis=axis,
                        side=side, target=side.astype(data.dtype) * (data.efc_margin[:, rows] - data.efc_pos[:, rows]))
        return args

    def temporal_exit(self, trace):
        """Keep the full local trace, commit only the last integrated body state."""
        count = trace.linear.shape[2]
        clock = np.arange(count + 1, dtype=self.data.dtype) * (self.dt / self.data.dtype.type(count))
        times = np.broadcast_to(clock, (self.data.nenv, count + 1))
        velocity = np.concatenate((trace.angular[:, :, -1], trace.linear[:, :, -1]), axis=-1)
        return TGSExit(times[:, :-1], times[:, 1:], trace.xpos[:, :, -1].copy(), trace.xquat[:, :, -1].copy(),
                       velocity, trace)
